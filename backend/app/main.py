"""FastAPI backend, WebSocket telemetry stream, CSV upload, and benchmark API."""

from __future__ import annotations

import asyncio
import io
import json
import threading
from contextlib import asynccontextmanager
from typing import Any, Literal

import networkx as nx
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestRegressor

from app.causal_engine import CausalDiscoveryEngine
from app.counterfactual import CounterfactualEngine
from app.prewarm import CACHE_PATH, deserialize_discovery
from app.simulator import DOMAIN_SPECS, CausalTwinSimulator


class SwitchDomainRequest(BaseModel):
    domain: Literal["cloud_microservices", "nasa_turbofan"]


class InjectFaultRequest(BaseModel):
    fault_type: Literal["root_cause", "decoy_spike", "reset", "apply_fix"]


class WhatIfRequest(BaseModel):
    interventions: dict[str, float] = Field(default_factory=dict)
    baseline_row: dict[str, float] | None = None


def _infer_outcome_column(df: pd.DataFrame) -> str:
    for candidate in ("failure_probability", "failure", "target", "label", "outcome"):
        if candidate in df.columns:
            return candidate
    return str(df.columns[-1])


class TwinRuntime:
    """Thread-safe runtime state holding active simulator, telemetry buffer, DAG, and CF engine."""

    def __init__(self, initial_domain: str = "cloud_microservices") -> None:
        self._lock = threading.RLock()
        self._recompute_lock = threading.Lock()
        self._recomputing = False
        self._epoch = 0
        self.simulator = CausalTwinSimulator(domain=initial_domain, seed=42)
        self.discovery_engine = CausalDiscoveryEngine(edge_threshold=0.12, window_size=250)
        self.domain: str = initial_domain
        self.mode: str = "baseline"
        self.dataset_source: str = "simulator"
        self.outcome_var: str = "failure_probability"
        self.tick: int = 0
        self.active_interventions: dict[str, float] = {}
        self.buffer: pd.DataFrame = pd.DataFrame()
        self.discovery_result: dict[str, Any] = {}
        self.cf_engine: CounterfactualEngine | None = None
        self.recommendation: dict[str, Any] = {}
        self.refutation: dict[str, Any] = {}
        self.sensitivity_analysis: list[dict[str, Any]] = []
        self._cache_lock = threading.Lock()
        self._bench_cache_lock = threading.Lock()
        self._warmup_started = False
        self._domain_cache: dict[str, dict[str, Any]] = {}
        self._benchmark_cache: dict[str, dict[str, Any]] = {}
        self._load_prewarmed_caches()
        if initial_domain not in self._domain_cache:
            self._warm_domain_cache(initial_domain)
        self._restore_from_cache(initial_domain)

    def _load_prewarmed_caches(self) -> None:
        if not CACHE_PATH.exists():
            return
        try:
            payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return

        for domain, raw_entry in payload.get("domains", {}).items():
            if domain not in DOMAIN_SPECS:
                continue
            try:
                spec = DOMAIN_SPECS[domain]
                sim = CausalTwinSimulator(domain=domain, seed=42)
                df = sim.generate_batch(n_samples=250)
                disc = deserialize_discovery(raw_entry["discovery_result"])
                cf = CounterfactualEngine.from_discovery(
                    df,
                    disc,
                    outcome_var=spec.outcome_var,
                    actionable_levers=[spec.root_lever],
                )
                rec = cf.recommend_minimum_intervention(target_failure_prob=0.15)
                self._domain_cache[domain] = {
                    "discovery_result": disc,
                    "cf_engine": cf,
                    "recommendation": rec,
                    "refutation": raw_entry["refutation"],
                }
            except Exception:
                continue

        for domain, raw_entry in payload.get("benchmarks", {}).items():
            if domain not in DOMAIN_SPECS:
                continue
            try:
                disc = deserialize_discovery(raw_entry["discovery_result"])
                self._benchmark_cache[domain] = self._build_benchmark_entry(domain, disc=disc)
            except Exception:
                continue

    def start_background_warmup(self) -> None:
        if self._warmup_started:
            return
        self._warmup_started = True
        remaining_domains = [dom for dom in DOMAIN_SPECS if dom != self.domain]
        threading.Thread(
            target=self._warm_background_caches,
            args=(self.domain, remaining_domains),
            daemon=True,
        ).start()

    def _compute_models(
        self,
        df: pd.DataFrame,
        domain: str,
        outcome_var: str,
        run_refutation: bool = False,
        existing_refutation: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], CounterfactualEngine, dict[str, Any], dict[str, Any]]:
        levers = [DOMAIN_SPECS[domain].root_lever] if domain in DOMAIN_SPECS else None
        disc = self.discovery_engine.discover(
            df,
            actionable_levers=levers,
            outcome_var=outcome_var,
        )
        if levers is None:
            inferred_levers = [
                n
                for n, meta in disc["nodes"].items()
                if meta["node_role"] == "ROOT_CAUSE"
            ]
            if not inferred_levers:
                inferred_levers = [
                    n
                    for n, meta in sorted(
                        disc["nodes"].items(),
                        key=lambda kv: kv[1]["causal_path_strength"],
                        reverse=True,
                    )
                    if n != outcome_var and meta["causal_path_strength"] > 0.0
                ][:1]
            levers = inferred_levers or None

        cf = CounterfactualEngine.from_discovery(
            df,
            disc,
            outcome_var=outcome_var,
            actionable_levers=levers,
        )
        target_p = 0.15
        if outcome_var != "failure_probability":
            med = float(df[outcome_var].median())
            target_p = float(np.clip(med * 0.5, 0.05, 0.45))

        rec = cf.recommend_minimum_intervention(target_failure_prob=target_p)
        ref = existing_refutation or {}
        if run_refutation or not ref:
            try:
                ref = cf.run_causal_refutation(num_simulations=12)
            except Exception as exc:  # pragma: no cover - defensive fallback for degenerate custom CSVs
                ref = {
                    "treatment": cf.actionable_levers[0] if cf.actionable_levers else "",
                    "outcome": outcome_var,
                    "estimated_effect": 0.0,
                    "placebo_new_effect": 0.0,
                    "placebo_p_value": 0.0,
                    "placebo_passed": False,
                    "random_common_cause_new_effect": 0.0,
                    "random_common_cause_p_value": 0.0,
                    "random_common_cause_passed": False,
                    "causal_confidence_score": 0.0,
                    "error": str(exc),
                }
        return disc, cf, rec, ref

    def _warm_background_caches(self, initial_domain: str, remaining_domains: list[str]) -> None:
        self._warm_benchmark_models(initial_domain)
        for dom in remaining_domains:
            self._warm_domain_cache(dom)
        for dom in remaining_domains:
            self._warm_benchmark_models(dom)

    def _build_benchmark_entry(
        self, domain: str, disc: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        spec = DOMAIN_SPECS[domain]
        bench_sim = CausalTwinSimulator(domain=domain, seed=100)
        hist_base = bench_sim.generate_batch(n_samples=200)
        bench_sim.inject_decoy_spike()
        hist_decoy = bench_sim.generate_batch(n_samples=60)
        hist_df = pd.concat([hist_base, hist_decoy], ignore_index=True)

        resolved_disc = disc or self.discovery_engine.discover(
            hist_df, actionable_levers=[spec.root_lever]
        )
        cf_engine = CounterfactualEngine.from_discovery(
            hist_df, resolved_disc, actionable_levers=[spec.root_lever]
        )
        feature_cols = [c for c in spec.columns if c != spec.outcome_var]
        rf = RandomForestRegressor(n_estimators=25, max_depth=4, random_state=42)
        rf.fit(hist_df[feature_cols].to_numpy(), hist_df[spec.outcome_var].to_numpy())
        feat_means = hist_df[feature_cols].mean()
        feat_stds = hist_df[feature_cols].std().replace(0.0, 1.0)
        pearsons = {
            c: abs(float(hist_df[c].corr(hist_df[spec.outcome_var])))
            for c in feature_cols
        }
        return {
            "disc": resolved_disc,
            "cf_engine": cf_engine,
            "feature_cols": feature_cols,
            "rf": rf,
            "feat_means": feat_means,
            "feat_stds": feat_stds,
            "pearsons": pearsons,
        }

    def _warm_benchmark_models(self, domain: str) -> dict[str, Any]:
        with self._bench_cache_lock:
            if domain in self._benchmark_cache:
                return self._benchmark_cache[domain]
            entry = self._build_benchmark_entry(domain)
            self._benchmark_cache[domain] = entry
            return entry

    def _warm_domain_cache(self, domain: str) -> dict[str, Any]:
        with self._cache_lock:
            if domain in self._domain_cache:
                return self._domain_cache[domain]
            sim = CausalTwinSimulator(domain=domain, seed=42)
            df = sim.generate_batch(n_samples=250)
            disc, cf, rec, ref = self._compute_models(
                df,
                domain=domain,
                outcome_var=sim.spec.outcome_var,
                run_refutation=True,
            )
            entry = {
                "discovery_result": disc,
                "cf_engine": cf,
                "recommendation": rec,
                "refutation": ref,
            }
            self._domain_cache[domain] = entry
            return entry

    def _restore_from_cache(self, domain: str) -> None:
        self.simulator.switch_domain(domain)
        self.domain = domain
        self.mode = "baseline"
        self.dataset_source = "simulator"
        self.outcome_var = self.simulator.spec.outcome_var
        self.active_interventions = {}
        self.buffer = self.simulator.generate_batch(n_samples=250)
        cached = self._domain_cache.get(domain)
        if cached is None and domain in DOMAIN_SPECS:
            cached = self._warm_domain_cache(domain)
        if cached:
            self.discovery_result = cached["discovery_result"]
            self.cf_engine = cached["cf_engine"]
            self.refutation = cached["refutation"]
            latest_obs = {col: float(self.buffer[col].iloc[-1]) for col in self.buffer.columns}
            self.recommendation = self.cf_engine.recommend_minimum_intervention(
                target_failure_prob=0.15,
                baseline_row=latest_obs,
            )
        else:
            disc, cf, rec, ref = self._compute_models(
                self.buffer, domain=domain, outcome_var=self.outcome_var, run_refutation=True
            )
            self.discovery_result = disc
            self.cf_engine = cf
            self.recommendation = rec
            self.refutation = ref

    def _refresh_recommendation_fast(self) -> None:
        if self.cf_engine is None or self.buffer.empty:
            return
        latest_obs = {col: float(self.buffer[col].iloc[-1]) for col in self.buffer.columns}
        target_p = 0.15
        if self.outcome_var != "failure_probability":
            med = float(self.buffer[self.outcome_var].median())
            target_p = float(np.clip(med * 0.5, 0.05, 0.45))
        self.recommendation = self.cf_engine.recommend_minimum_intervention(
            target_failure_prob=target_p,
            baseline_row=latest_obs,
        )

    def _trigger_background_recompute(self) -> None:
        if (
            self._recomputing
            or self._cache_lock.locked()
            or self._bench_cache_lock.locked()
        ):
            return

        def worker() -> None:
            if not self._recompute_lock.acquire(blocking=False):
                return
            try:
                self._recomputing = True
                with self._lock:
                    epoch = self._epoch
                    df = self.buffer.tail(251).reset_index(drop=True).copy()
                    domain = self.domain
                    outcome_var = self.outcome_var
                    existing_ref = self.refutation
                disc, cf, rec, ref = self._compute_models(
                    df,
                    domain=domain,
                    outcome_var=outcome_var,
                    run_refutation=False,
                    existing_refutation=existing_ref,
                )
                with self._lock:
                    if self._epoch == epoch:
                        self.discovery_result = disc
                        self.cf_engine = cf
                        self.recommendation = rec
                        self.refutation = ref
            finally:
                self._recomputing = False
                self._recompute_lock.release()

        threading.Thread(target=worker, daemon=True).start()

    def get_state_payload(self, history_limit: int = 60) -> dict[str, Any]:
        with self._lock:
            latest = {
                col: round(float(self.buffer[col].iloc[-1]), 4)
                for col in self.buffer.columns
            }
            history_df = self.buffer.tail(history_limit)
            telemetry_window = [
                {col: round(float(row[col]), 4) for col in history_df.columns}
                for _, row in history_df.iterrows()
            ]

            nodes_payload = []
            for col in self.discovery_result["columns"]:
                meta = self.discovery_result["nodes"][col]
                nodes_payload.append(
                    {
                        "id": col,
                        "label": col,
                        "value": latest.get(col, 0.0),
                        **meta,
                    }
                )

            spec = DOMAIN_SPECS.get(self.domain)
            root_lever = (
                spec.root_lever
                if spec
                else self.recommendation.get("primary_lever", "")
            )
            decoy_var = (
                spec.decoy_var
                if spec
                else (self.recommendation.get("spurious_comparison") or {}).get("variable", "")
            )

            return {
                "domain": self.domain,
                "mode": self.mode,
                "dataset_source": self.dataset_source,
                "tick": self.tick,
                "outcome_var": self.outcome_var,
                "root_lever": root_lever,
                "decoy_var": decoy_var,
                "active_interventions": dict(self.active_interventions),
                "columns": list(self.buffer.columns),
                "latest_telemetry": latest,
                "telemetry_window": telemetry_window,
                "dag": {
                    "nodes": nodes_payload,
                    "edges": self.discovery_result["edges"],
                    "causal_order": self.discovery_result["causal_order"],
                    "is_dag": self.discovery_result["is_dag"],
                    "window_rows": self.discovery_result["window_rows"],
                    "edge_threshold": self.discovery_result["edge_threshold"],
                },
                "recommendation": self.recommendation,
                "refutation": self.refutation,
                "sensitivity_analysis": self.sensitivity_analysis,
            }

    def switch_domain(self, domain: str) -> dict[str, Any]:
        with self._lock:
            self._epoch += 1
            self.sensitivity_analysis = []
            self._restore_from_cache(domain)
            return self.get_state_payload()

    def inject_fault(self, fault_type: str) -> dict[str, Any]:
        with self._lock:
            if self.domain not in DOMAIN_SPECS:
                self._restore_from_cache("cloud_microservices")

            if fault_type == "root_cause":
                self.active_interventions = {}
                self.simulator.inject_root_cause_fault()
                self.mode = "root_cause_fault"
                burst = self.simulator.generate_batch(n_samples=25)
                self.buffer = pd.concat([self.buffer, burst], ignore_index=True).tail(250)
                self._refresh_recommendation_fast()
            elif fault_type == "decoy_spike":
                self.active_interventions = {}
                self.simulator.inject_decoy_spike()
                self.mode = "decoy_spike"
                burst = self.simulator.generate_batch(n_samples=25)
                self.buffer = pd.concat([self.buffer, burst], ignore_index=True).tail(250)
                self._refresh_recommendation_fast()
            elif fault_type == "reset":
                self._epoch += 1
                self._restore_from_cache(self.domain)
                return self.get_state_payload()
            elif fault_type == "apply_fix":
                rec = self.recommendation.get("recommended_interventions") or {
                    self.simulator.spec.root_lever: 90.0
                }
                self.active_interventions = {k: float(v) for k, v in rec.items()}
                self.mode = "fix_applied"
                burst = self.simulator.generate_batch(
                    n_samples=25, interventions=self.active_interventions
                )
                self.buffer = pd.concat([self.buffer, burst], ignore_index=True).tail(250)
                self._refresh_recommendation_fast()
            else:
                raise ValueError(f"Unsupported fault_type: {fault_type}")

            payload = self.get_state_payload()
        self._trigger_background_recompute()
        return payload

    def simulate_what_if(
        self,
        interventions: dict[str, float],
        baseline_row: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.cf_engine is None:
                raise RuntimeError("Counterfactual engine is not initialized.")
            return self.cf_engine.simulate_what_if(interventions, baseline_row=baseline_row)

    def load_custom_csv(self, df: pd.DataFrame, filename: str) -> dict[str, Any]:
        with self._lock:
            numeric_df = df.select_dtypes(include=[np.number]).dropna().reset_index(drop=True)
            if len(numeric_df) < 20 or len(numeric_df.columns) < 3:
                raise ValueError(
                    "Uploaded CSV must contain at least 20 clean numeric rows and 3 numeric columns."
                )

            self._epoch += 1
            self.domain = "custom_csv"
            self.mode = "custom_csv"
            self.dataset_source = filename
            self.active_interventions = {}
            self.outcome_var = _infer_outcome_column(numeric_df)
            self.buffer = numeric_df.tail(250).reset_index(drop=True)
            disc, cf, rec, ref = self._compute_models(
                self.buffer,
                domain="custom_csv",
                outcome_var=self.outcome_var,
                run_refutation=True,
            )
            self.discovery_result = disc
            self.cf_engine = cf
            self.recommendation = rec
            self.refutation = ref

            sensitivity: list[dict[str, Any]] = []
            if self.cf_engine is not None:
                obs = {col: float(self.buffer[col].iloc[-1]) for col in self.buffer.columns}
                for col in self.buffer.columns:
                    if col == self.outcome_var:
                        continue
                    base_val = obs[col]
                    target_val = base_val * 1.25 if abs(base_val) > 1e-6 else 1.0
                    res = self.cf_engine.simulate_what_if({col: target_val}, baseline_row=obs)
                    node_meta = self.discovery_result["nodes"][col]
                    sensitivity.append(
                        {
                            "variable": col,
                            "node_role": node_meta["node_role"],
                            "pearson_corr_with_failure": node_meta["pearson_corr_with_failure"],
                            "causal_path_strength": node_meta["causal_path_strength"],
                            "delta_on_25pct_increase": res["failure_prob_delta"],
                            "explanation": res["explanation"],
                        }
                    )
                sensitivity.sort(
                    key=lambda item: abs(item["delta_on_25pct_increase"]),
                    reverse=True,
                )
            self.sensitivity_analysis = sensitivity
            return self.get_state_payload()

    def advance_tick(self) -> dict[str, Any]:
        should_recompute = False
        with self._lock:
            self.tick += 1
            if self.domain in DOMAIN_SPECS:
                step_row = self.simulator.step(interventions=self.active_interventions or None)
                next_df = pd.DataFrame([step_row])
                self.buffer = pd.concat([self.buffer, next_df], ignore_index=True).tail(250)
                if self.mode != "baseline" and self.tick % 30 == 0:
                    should_recompute = True
            payload = self.get_state_payload()
        if should_recompute:
            self._trigger_background_recompute()
        return payload

    def run_benchmark(self, n_trials: int = 50) -> dict[str, Any]:
        domain = self.domain if self.domain in DOMAIN_SPECS else "cloud_microservices"
        spec = DOMAIN_SPECS[domain]
        n_decoy_trials = n_trials // 2
        n_fault_trials = n_trials - n_decoy_trials

        models = self._benchmark_cache.get(domain) or self._warm_benchmark_models(domain)
        disc = models["disc"]
        cf_engine = models["cf_engine"]
        feature_cols = models["feature_cols"]
        rf = models["rf"]
        feat_means = models["feat_means"]
        feat_stds = models["feat_stds"]
        pearsons = models["pearsons"]

        rf_false_alarms = 0
        causal_false_alarms = 0
        rf_preventions = 0
        causal_preventions = 0

        # Phase 1: 25 decoy-spike trials (spurious sensor spikes without active failure).
        for trial in range(n_decoy_trials):
            trial_sim = CausalTwinSimulator(domain=domain, seed=1000 + trial)
            trial_sim.inject_decoy_spike()
            obs = trial_sim.step()

            z_scores = {
                c: abs(obs[c] - float(feat_means[c])) / float(feat_stds[c])
                for c in feature_cols
            }
            rf_scores = {
                c: float(imp) * pearsons[c] * z_scores[c]
                for c, imp in zip(feature_cols, rf.feature_importances_)
            }
            rf_top_suspect = max(rf_scores, key=rf_scores.get)
            if rf_scores[rf_top_suspect] > 0.05 or z_scores[spec.decoy_var] > 2.0:
                rf_false_alarms += 1

            causal_suspects = [
                c
                for c in feature_cols
                if disc["nodes"][c]["causal_path_strength"] > 0.0
                and obs[spec.outcome_var] >= 0.50
                and z_scores[c] > 2.0
            ]
            if causal_suspects:
                causal_false_alarms += 1

        # Phase 2: 25 root-cause fault trials evaluating intervention prevention (< 15% SLA).
        control_candidates = [spec.root_lever, spec.decoy_var]
        for trial in range(n_fault_trials):
            trial_sim = CausalTwinSimulator(domain=domain, seed=2000 + trial)
            trial_sim.inject_root_cause_fault()
            obs = trial_sim.step()

            rf_scores = {
                c: float(rf.feature_importances_[feature_cols.index(c)]) * pearsons[c]
                for c in control_candidates
            }
            rf_target = max(rf_scores, key=rf_scores.get)
            rf_fix = {rf_target: float(feat_means[rf_target])}
            rf_after = trial_sim.step(interventions=rf_fix)
            if rf_after[spec.outcome_var] < 0.15:
                rf_preventions += 1

            # Target 0.08 safety margin so stochastic telemetry disturbances stay below the 0.15 SLA.
            rec = cf_engine.recommend_minimum_intervention(
                target_failure_prob=0.08,
                baseline_row=obs,
            )
            causal_after = trial_sim.step(interventions=rec["recommended_interventions"])
            if causal_after[spec.outcome_var] < 0.15:
                causal_preventions += 1

        return {
            "domain": domain,
            "total_trials": n_trials,
            "decoy_trials": n_decoy_trials,
            "fault_trials": n_fault_trials,
            "baseline_rf_correlation": {
                "name": "Random Forest + Pearson Correlation",
                "false_root_cause_alarm_rate_pct": round(
                    (rf_false_alarms / max(n_decoy_trials, 1)) * 100.0, 2
                ),
                "failure_prevention_success_rate_pct": round(
                    (rf_preventions / max(n_fault_trials, 1)) * 100.0, 2
                ),
                "false_alarms": rf_false_alarms,
                "prevented_failures": rf_preventions,
            },
            "causaltwin": {
                "name": "CausalTwin (DirectLiNGAM + DoWhy + Scipy)",
                "false_root_cause_alarm_rate_pct": round(
                    (causal_false_alarms / max(n_decoy_trials, 1)) * 100.0, 2
                ),
                "failure_prevention_success_rate_pct": round(
                    (causal_preventions / max(n_fault_trials, 1)) * 100.0, 2
                ),
                "false_alarms": causal_false_alarms,
                "prevented_failures": causal_preventions,
            },
        }


class ConnectionManager:
    """Tracks active WebSocket subscribers for telemetry broadcasts."""

    def __init__(self) -> None:
        self.active: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self.active.discard(websocket)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.active.discard(ws)


runtime = TwinRuntime()
ws_manager = ConnectionManager()


async def _telemetry_loop() -> None:
    while True:
        await asyncio.sleep(1.0)
        if ws_manager.active:
            try:
                payload = await asyncio.to_thread(runtime.advance_tick)
                await ws_manager.broadcast({"type": "telemetry_tick", **payload})
            except Exception:
                continue


@asynccontextmanager
async def lifespan(_: FastAPI):
    runtime.start_background_warmup()
    task = asyncio.create_task(_telemetry_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="CausalTwin API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service health and active domain metadata."""
    return {
        "status": "ok",
        "domain": runtime.domain,
        "mode": runtime.mode,
        "tick": runtime.tick,
        "dataset_source": runtime.dataset_source,
    }


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    """Return telemetry history, discovered DAG, recommendation, and refutation stats."""
    return runtime.get_state_payload()


@app.post("/api/switch-domain")
def switch_domain(req: SwitchDomainRequest) -> dict[str, Any]:
    """Switch active industrial domain and recompute causal graph."""
    return runtime.switch_domain(req.domain)


@app.post("/api/inject-fault")
def inject_fault(req: InjectFaultRequest) -> dict[str, Any]:
    """Inject a root-cause fault, decoy spike, system reset, or optimal fix."""
    return runtime.inject_fault(req.fault_type)


@app.post("/api/what-if")
def what_if(req: WhatIfRequest) -> dict[str, Any]:
    """Evaluate counterfactual downstream predictions for slider interventions."""
    if not req.interventions:
        raise HTTPException(status_code=400, detail="At least one intervention is required.")
    try:
        return runtime.simulate_what_if(req.interventions, baseline_row=req.baseline_row)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=f"Unknown variable: {exc}") from exc


@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    """Ingest a custom CSV file, discover its DAG, and analyze causal sensitivity."""
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    try:
        return await asyncio.to_thread(runtime.load_custom_csv, df, file.filename or "uploaded.csv")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/benchmark")
async def benchmark() -> dict[str, Any]:
    """Run 50-trial comparison between Random Forest/Correlation baseline and CausalTwin."""
    return await asyncio.to_thread(runtime.run_benchmark, 50)


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket) -> None:
    """Stream live 1-second telemetry ticks and periodic DAG updates over WebSocket."""
    await ws_manager.connect(websocket)
    try:
        await websocket.send_json({"type": "telemetry_snapshot", **runtime.get_state_payload()})
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)
