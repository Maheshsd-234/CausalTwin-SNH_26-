"""Counterfactual inference, minimum-intervention optimization, and DoWhy refutation."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from dowhy import CausalModel
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

from app.simulator import DOMAIN_SPECS


def _infer_actionable_levers(columns: list[str]) -> list[str]:
    col_set = set(columns)
    for spec in DOMAIN_SPECS.values():
        if set(spec.columns).issubset(col_set):
            return [spec.root_lever]
    return []


def _graph_to_dot(dag: nx.DiGraph) -> str:
    lines = ["digraph {"]
    for node in dag.nodes():
        lines.append(f"  {node};")
    for u, v in dag.edges():
        lines.append(f"  {u} -> {v};")
    lines.append("}")
    return "\n".join(lines)


class CounterfactualEngine:
    """Structural causal counterfactuals, optimization, and DoWhy refutation engine."""

    def __init__(
        self,
        df: pd.DataFrame,
        dag: nx.DiGraph,
        node_metadata: dict[str, dict[str, Any]] | None = None,
        outcome_var: str = "failure_probability",
        actionable_levers: Iterable[str] | None = None,
        model_type: str = "ridge",
    ) -> None:
        if df.empty:
            raise ValueError("Telemetry DataFrame cannot be empty.")
        if not nx.is_directed_acyclic_graph(dag):
            raise ValueError("Causal graph must be a directed acyclic graph.")
        if outcome_var not in dag.nodes:
            raise ValueError(f"Outcome '{outcome_var}' missing from causal DAG.")

        self.df = df.select_dtypes(include=[np.number]).dropna().reset_index(drop=True)
        self.dag = dag
        self.node_metadata = node_metadata or {}
        self.outcome_var = outcome_var
        self.model_type = model_type
        self.topo_order = list(nx.topological_sort(dag))

        inferred = _infer_actionable_levers(list(self.df.columns))
        if actionable_levers is not None:
            self.actionable_levers = [l for l in actionable_levers if l in dag.nodes]
        elif inferred:
            self.actionable_levers = [l for l in inferred if l in dag.nodes]
        else:
            self.actionable_levers = [
                n
                for n, meta in self.node_metadata.items()
                if meta.get("node_role") == "ROOT_CAUSE" and n in dag.nodes
            ]
        if not self.actionable_levers:
            self.actionable_levers = [
                n for n in self.topo_order if n != outcome_var and nx.has_path(dag, n, outcome_var)
            ][:1]

        self._parents: dict[str, list[str]] = {
            node: list(dag.predecessors(node)) for node in self.topo_order
        }
        self._mechanisms: dict[str, Any] = {}
        self._fit_structural_equations()

    @classmethod
    def from_discovery(
        cls,
        df: pd.DataFrame,
        discovery_result: dict[str, Any],
        outcome_var: str = "failure_probability",
        actionable_levers: Iterable[str] | None = None,
        model_type: str = "ridge",
    ) -> CounterfactualEngine:
        """Construct a CounterfactualEngine directly from CausalDiscoveryEngine output."""
        return cls(
            df=df,
            dag=discovery_result["graph"],
            node_metadata=discovery_result.get("nodes"),
            outcome_var=outcome_var,
            actionable_levers=actionable_levers,
            model_type=model_type,
        )

    def _make_regressor(self, is_outcome: bool) -> Any:
        if self.model_type == "gradient_boosting" and not is_outcome:
            return GradientBoostingRegressor(random_state=42, max_depth=3, n_estimators=60)
        return Ridge(alpha=1.0)

    def _fit_structural_equations(self) -> None:
        for node in self.topo_order:
            parents = self._parents[node]
            if not parents:
                continue
            X = self.df[parents].to_numpy(dtype=float)
            if node == self.outcome_var:
                probs = np.clip(self.df[node].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
                y = logit(probs)
                reg = self._make_regressor(is_outcome=True)
            else:
                y = self.df[node].to_numpy(dtype=float)
                reg = self._make_regressor(is_outcome=False)
            reg.fit(X, y)
            self._mechanisms[node] = reg

    def _resolve_baseline(self, baseline_row: dict[str, float] | None) -> dict[str, float]:
        if baseline_row is not None:
            return {node: float(baseline_row[node]) for node in self.topo_order}
        latest = self.df.iloc[-1]
        return {node: float(latest[node]) for node in self.topo_order}

    def _abduct_residuals(self, obs: dict[str, float]) -> dict[str, float]:
        residuals: dict[str, float] = {}
        for node in self.topo_order:
            parents = self._parents[node]
            if not parents:
                continue
            x_pa = np.array([[obs[p] for p in parents]], dtype=float)
            pred = float(self._mechanisms[node].predict(x_pa)[0])
            if node == self.outcome_var:
                obs_logit = float(logit(np.clip(obs[node], 1e-4, 1.0 - 1e-4)))
                residuals[node] = obs_logit - pred
            else:
                residuals[node] = obs[node] - pred
        return residuals

    def _propagate_do(
        self,
        interventions: dict[str, float],
        obs: dict[str, float],
        residuals: dict[str, float],
    ) -> tuple[dict[str, float], float]:
        cf: dict[str, float] = {}
        cf_outcome_logit = float(logit(np.clip(obs[self.outcome_var], 1e-4, 1.0 - 1e-4)))

        for node in self.topo_order:
            if node in interventions:
                val = float(interventions[node])
                if node == self.outcome_var:
                    val = float(np.clip(val, 0.0, 1.0))
                    cf_outcome_logit = float(logit(np.clip(val, 1e-4, 1.0 - 1e-4)))
                cf[node] = val
                continue

            parents = self._parents[node]
            if not parents:
                cf[node] = obs[node]
                continue

            x_pa = np.array([[cf[p] for p in parents]], dtype=float)
            pred = float(self._mechanisms[node].predict(x_pa)[0]) + residuals[node]
            if node == self.outcome_var:
                cf_outcome_logit = pred
                cf[node] = float(expit(np.clip(pred, -30.0, 30.0)))
            else:
                cf[node] = float(max(0.0, pred))

        return cf, cf_outcome_logit

    def _build_explanation(
        self,
        interventions: dict[str, float],
        baseline: dict[str, float],
        counterfactual: dict[str, float],
    ) -> str:
        base_fp = baseline[self.outcome_var]
        cf_fp = counterfactual[self.outcome_var]
        delta_fp = cf_fp - base_fp
        do_str = ", ".join(f"{k}={v:.2f}" for k, v in interventions.items())

        causal_vars = [
            k for k in interventions if k in self.dag and nx.has_path(self.dag, k, self.outcome_var)
        ]
        if not causal_vars:
            return (
                f"do({do_str}) has no directed causal path to {self.outcome_var} in the discovered DAG; "
                f"downstream mechanisms are unaffected and {self.outcome_var} changes by {delta_fp:+.4f} "
                f"({base_fp:.3f} -> {cf_fp:.3f})."
            )

        downstream_nodes: list[str] = []
        for src in causal_vars:
            for path in nx.all_simple_paths(self.dag, src, self.outcome_var):
                for node in path[1:-1]:
                    if node not in downstream_nodes:
                        downstream_nodes.append(node)

        mediator_trace = ", ".join(
            f"{m} ({counterfactual[m] - baseline[m]:+.2f})" for m in downstream_nodes[:4]
        )
        direction = "reduces" if delta_fp < 0 else "shifts"
        trace_part = f"propagating via {mediator_trace} and " if mediator_trace else ""
        return (
            f"do({do_str}) cuts incoming causal edges into {', '.join(causal_vars)}, "
            f"{trace_part}{direction} {self.outcome_var} from {base_fp:.3f} to {cf_fp:.3f} "
            f"(delta {delta_fp:+.4f})."
        )

    def simulate_what_if(
        self,
        interventions: dict[str, float],
        baseline_row: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Execute Pearl do-calculus counterfactual simulation for the given interventions."""
        obs = self._resolve_baseline(baseline_row)
        residuals = self._abduct_residuals(obs)
        cf, _ = self._propagate_do(interventions, obs, residuals)

        deltas = {node: round(cf[node] - obs[node], 6) for node in self.topo_order}
        base_fp = obs[self.outcome_var]
        cf_fp = cf[self.outcome_var]
        fp_delta = cf_fp - base_fp
        rel_reduction = ((base_fp - cf_fp) / max(base_fp, 1e-9)) * 100.0

        return {
            "interventions": {k: float(v) for k, v in interventions.items()},
            "baseline": {k: round(v, 6) for k, v in obs.items()},
            "counterfactual": {k: round(v, 6) for k, v in cf.items()},
            "deltas": deltas,
            "baseline_failure_prob": round(base_fp, 6),
            "counterfactual_failure_prob": round(cf_fp, 6),
            "failure_prob_delta": round(fp_delta, 6),
            "relative_failure_reduction_pct": round(rel_reduction, 2),
            "explanation": self._build_explanation(interventions, obs, cf),
        }

    def _top_spurious_variable(self) -> str:
        non_causal = [
            node
            for node in self.topo_order
            if node != self.outcome_var and not nx.has_path(self.dag, node, self.outcome_var)
        ]
        if not non_causal:
            return ""

        def corr_score(col: str) -> float:
            if col in self.node_metadata and "pearson_corr_with_failure" in self.node_metadata[col]:
                return abs(float(self.node_metadata[col]["pearson_corr_with_failure"]))
            val = float(self.df[col].corr(self.df[self.outcome_var]))
            return 0.0 if np.isnan(val) else abs(val)

        return max(non_causal, key=corr_score)

    def recommend_minimum_intervention(
        self,
        target_failure_prob: float = 0.15,
        baseline_row: dict[str, float] | None = None,
        lever_bounds: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, Any]:
        """Find minimum normalized lever adjustment driving failure below target_failure_prob."""
        if not (0.0 < target_failure_prob < 1.0):
            raise ValueError("target_failure_prob must be strictly between 0 and 1.")

        obs = self._resolve_baseline(baseline_row)
        residuals = self._abduct_residuals(obs)
        levers = list(self.actionable_levers)

        bounds: list[tuple[float, float]] = []
        for lever in levers:
            if lever_bounds and lever in lever_bounds:
                bounds.append(lever_bounds[lever])
            elif lever in ("cache_hit_rate", "coolant_flow"):
                bounds.append((20.0, 99.0))
            else:
                lo = float(self.df[lever].min())
                hi = float(self.df[lever].max())
                bounds.append((lo, hi if hi > lo else lo + 1.0))

        x0 = np.array([np.clip(obs[l], lo, hi) for l, (lo, hi) in zip(levers, bounds)], dtype=float)
        scales = np.array([max(hi - lo, 1e-3) for lo, hi in bounds], dtype=float)
        target_logit = float(logit(target_failure_prob))

        def objective(x: np.ndarray) -> float:
            return float(np.sum(((x - x0) / scales) ** 2))

        def safety_constraint(x: np.ndarray) -> float:
            inter = {l: float(val) for l, val in zip(levers, x)}
            _, cf_logit = self._propagate_do(inter, obs, residuals)
            return target_logit - cf_logit

        base_fp = obs[self.outcome_var]
        if base_fp <= target_failure_prob:
            opt_x = x0.copy()
        else:
            candidates = [x0, np.array([hi for _, hi in bounds], dtype=float), np.array([lo for lo, _ in bounds], dtype=float)]
            best_x = None
            best_obj = float("inf")
            for start in candidates:
                res = minimize(
                    objective,
                    start,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=[{"type": "ineq", "fun": safety_constraint}],
                    options={"ftol": 1e-8, "maxiter": 200},
                )
                if safety_constraint(res.x) >= -1e-4 and objective(res.x) < best_obj:
                    best_obj = objective(res.x)
                    best_x = res.x
            opt_x = best_x if best_x is not None else np.array([hi for _, hi in bounds], dtype=float)

        recommended = {l: round(float(val), 4) for l, val in zip(levers, opt_x)}
        what_if = self.simulate_what_if(recommended, baseline_row=obs)
        primary_lever = levers[0]
        base_lever_val = obs[primary_lever]
        opt_lever_val = recommended[primary_lever]
        lever_delta_abs = opt_lever_val - base_lever_val
        lever_change_pct = (lever_delta_abs / max(abs(base_lever_val), 1e-6)) * 100.0
        failure_reduction_pp = (base_fp - what_if["counterfactual_failure_prob"]) * 100.0

        spurious_var = self._top_spurious_variable()
        spurious_impact: dict[str, Any] | None = None
        if spurious_var:
            spurious_target = float(obs[spurious_var] * 1.25)
            spurious_res = self.simulate_what_if({spurious_var: spurious_target}, baseline_row=obs)
            spurious_delta_pp = abs(spurious_res["failure_prob_delta"]) * 100.0
            spurious_impact = {
                "variable": spurious_var,
                "baseline_value": round(obs[spurious_var], 4),
                "intervened_value": round(spurious_target, 4),
                "failure_prob_delta": spurious_res["failure_prob_delta"],
                "failure_change_pct": round(spurious_delta_pp, 2),
            }
            spurious_clause = (
                "<3%" if spurious_delta_pp < 3.0 else f"{spurious_delta_pp:.1f}%"
            )
            comparison_summary = (
                f"Changing {primary_lever} by {abs(lever_change_pct):.1f}% reduces failure by "
                f"{max(0.0, failure_reduction_pp):.1f}%, whereas changing {spurious_var} "
                f"changes failure by {spurious_clause}."
            )
        else:
            comparison_summary = (
                f"Changing {primary_lever} by {abs(lever_change_pct):.1f}% reduces failure by "
                f"{max(0.0, failure_reduction_pp):.1f}%."
            )

        return {
            "target_failure_prob": target_failure_prob,
            "recommended_interventions": recommended,
            "primary_lever": primary_lever,
            "primary_lever_baseline": round(base_lever_val, 4),
            "primary_lever_target": opt_lever_val,
            "primary_lever_delta": round(lever_delta_abs, 4),
            "primary_lever_change_pct": round(lever_change_pct, 2),
            "baseline_failure_prob": what_if["baseline_failure_prob"],
            "counterfactual_failure_prob": what_if["counterfactual_failure_prob"],
            "failure_reduction_pct": round(max(0.0, failure_reduction_pp), 2),
            "normalized_change_cost": round(float(objective(opt_x)), 6),
            "spurious_comparison": spurious_impact,
            "comparison_summary": comparison_summary,
            "counterfactual_result": what_if,
        }

    def run_causal_refutation(
        self,
        treatment: str | None = None,
        outcome: str | None = None,
        num_simulations: int = 20,
    ) -> dict[str, Any]:
        """Validate causal effect robustness using DoWhy identification, estimation, and refutation."""
        tx = treatment or self.actionable_levers[0]
        y = outcome or self.outcome_var
        if tx not in self.dag.nodes or y not in self.dag.nodes:
            raise ValueError(f"Treatment '{tx}' and outcome '{y}' must exist in the causal DAG.")

        dot_graph = _graph_to_dot(self.dag)
        model = CausalModel(data=self.df, treatment=tx, outcome=y, graph=dot_graph)
        identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            identified_estimand,
            method_name="backdoor.linear_regression",
        )
        est_value = float(estimate.value)

        placebo = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="placebo_treatment_refuter",
            placebo_type="permute",
            num_simulations=num_simulations,
        )
        rcc = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="random_common_cause",
            num_simulations=num_simulations,
        )

        placebo_res = getattr(placebo, "refutation_result", {}) or {}
        rcc_res = getattr(rcc, "refutation_result", {}) or {}
        placebo_p = float(placebo_res.get("p_value", 0.0))
        rcc_p = float(rcc_res.get("p_value", 0.0))
        placebo_new = float(placebo.new_effect)
        rcc_new = float(rcc.new_effect)

        placebo_passed = not bool(placebo_res.get("is_statistically_significant", False))
        rcc_passed = not bool(rcc_res.get("is_statistically_significant", False))

        if abs(est_value) <= 1e-8:
            confidence = 0.0
        else:
            attenuation = max(0.0, 1.0 - abs(placebo_new) / max(abs(est_value), 1e-8))
            stability = max(0.0, 1.0 - abs(rcc_new - est_value) / max(abs(est_value), 1e-8))
            confidence = 100.0 * (
                0.35 * attenuation
                + 0.35 * stability
                + 0.15 * float(placebo_passed)
                + 0.15 * float(rcc_passed)
            )
            confidence = float(np.clip(confidence, 0.0, 100.0))

        return {
            "treatment": tx,
            "outcome": y,
            "estimated_effect": round(est_value, 6),
            "placebo_new_effect": round(placebo_new, 6),
            "placebo_p_value": round(placebo_p, 4),
            "placebo_passed": placebo_passed,
            "random_common_cause_new_effect": round(rcc_new, 6),
            "random_common_cause_p_value": round(rcc_p, 4),
            "random_common_cause_passed": rcc_passed,
            "causal_confidence_score": round(confidence, 1),
        }
