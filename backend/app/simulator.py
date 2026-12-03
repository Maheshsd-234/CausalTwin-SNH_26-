"""Structural causal simulator for CausalTwin industrial domains."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DomainSpec:
    """Metadata and ground-truth causal schema for a simulated domain."""

    name: str
    columns: tuple[str, ...]
    exogenous_var: str
    root_lever: str
    decoy_var: str
    outcome_var: str
    csv_filename: str
    true_edges: tuple[tuple[str, str], ...]


DOMAIN_SPECS: dict[str, DomainSpec] = {
    "cloud_microservices": DomainSpec(
        name="cloud_microservices",
        columns=(
            "traffic_rps",
            "cache_hit_rate",
            "db_lock_wait_ms",
            "cpu_utilization",
            "memory_pressure",
            "api_latency_ms",
            "failure_probability",
        ),
        exogenous_var="traffic_rps",
        root_lever="cache_hit_rate",
        decoy_var="cpu_utilization",
        outcome_var="failure_probability",
        csv_filename="sample_cloud_telemetry.csv",
        true_edges=(
            ("traffic_rps", "db_lock_wait_ms"),
            ("traffic_rps", "cpu_utilization"),
            ("cache_hit_rate", "db_lock_wait_ms"),
            ("db_lock_wait_ms", "memory_pressure"),
            ("db_lock_wait_ms", "api_latency_ms"),
            ("memory_pressure", "api_latency_ms"),
            ("api_latency_ms", "failure_probability"),
            ("db_lock_wait_ms", "failure_probability"),
        ),
    ),
    "nasa_turbofan": DomainSpec(
        name="nasa_turbofan",
        columns=(
            "ambient_load",
            "coolant_flow",
            "core_temp",
            "vibration_decoy",
            "compressor_pressure",
            "exhaust_temp",
            "failure_probability",
        ),
        exogenous_var="ambient_load",
        root_lever="coolant_flow",
        decoy_var="vibration_decoy",
        outcome_var="failure_probability",
        csv_filename="sample_turbofan_telemetry.csv",
        true_edges=(
            ("ambient_load", "core_temp"),
            ("ambient_load", "vibration_decoy"),
            ("coolant_flow", "core_temp"),
            ("core_temp", "compressor_pressure"),
            ("core_temp", "exhaust_temp"),
            ("compressor_pressure", "exhaust_temp"),
            ("exhaust_temp", "failure_probability"),
            ("core_temp", "failure_probability"),
        ),
    ),
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class CausalTwinSimulator:
    """Structural causal model simulator with non-Gaussian noise and fault injection."""

    def __init__(self, domain: str = "cloud_microservices", seed: int | None = 42) -> None:
        self._rng = np.random.default_rng(seed)
        self._mode = "baseline"
        self.domain = ""
        self.switch_domain(domain)

    @property
    def spec(self) -> DomainSpec:
        """Return the DomainSpec for the active domain."""
        return DOMAIN_SPECS[self.domain]

    @property
    def mode(self) -> str:
        """Return the active operating mode."""
        return self._mode

    def switch_domain(self, domain: str) -> None:
        """Switch the active simulation domain and reset system state."""
        if domain not in DOMAIN_SPECS:
            supported = ", ".join(sorted(DOMAIN_SPECS))
            raise ValueError(f"Unsupported domain '{domain}'. Expected one of: {supported}")
        self.domain = domain
        self.reset_system()

    def inject_root_cause_fault(self) -> None:
        """Degrade the true root lever to induce high failure probability (> 0.75)."""
        self._mode = "root_cause_fault"

    def inject_decoy_spike(self) -> None:
        """Spike the non-causal decoy metric (> 92%) while keeping failure probability < 0.25."""
        self._mode = "decoy_spike"

    def reset_system(self) -> None:
        """Restore healthy baseline operating parameters."""
        self._mode = "baseline"

    def get_state(self) -> dict[str, Any]:
        """Return a summary of the current simulator configuration and mode."""
        spec = self.spec
        return {
            "domain": self.domain,
            "mode": self._mode,
            "root_lever": spec.root_lever,
            "decoy_var": spec.decoy_var,
            "outcome_var": spec.outcome_var,
            "columns": list(spec.columns),
            "true_edges": [list(edge) for edge in spec.true_edges],
        }

    def _sample_cloud(
        self,
        n: int,
        interventions: dict[str, float],
    ) -> pd.DataFrame:
        rng = self._rng
        if "traffic_rps" in interventions:
            traffic_rps = np.full(n, float(interventions["traffic_rps"]), dtype=float)
        else:
            if self._mode == "decoy_spike":
                raw_traffic = 145.0 + rng.exponential(scale=8.0, size=n)
                traffic_rps = np.clip(raw_traffic, 50.0, 180.0)
            else:
                traffic_rps = 100.0 + rng.exponential(scale=18.0, size=n)

        if "cache_hit_rate" in interventions:
            cache_hit_rate = np.full(
                n, np.clip(float(interventions["cache_hit_rate"]), 20.0, 99.0), dtype=float
            )
        else:
            raw_lever = (
                23.0 + rng.laplace(0.0, 1.2, size=n)
                if self._mode == "root_cause_fault"
                else 93.0 - rng.exponential(scale=3.0, size=n)
            )
            cache_hit_rate = np.clip(raw_lever, 20.0, 99.0)

        if "db_lock_wait_ms" in interventions:
            db_lock_wait_ms = np.full(n, float(interventions["db_lock_wait_ms"]), dtype=float)
        else:
            db_lock_wait_ms = np.maximum(
                1.0,
                0.65 * traffic_rps
                + 2.2 * (100.0 - cache_hit_rate)
                + rng.laplace(0.0, 3.5, size=n),
            )

        if "cpu_utilization" in interventions:
            cpu_utilization = np.full(n, float(interventions["cpu_utilization"]), dtype=float)
        elif self._mode == "decoy_spike":
            cpu_utilization = np.clip(
                44.0 + 0.36 * traffic_rps + rng.normal(0.0, 1.5, size=n),
                92.5,
                99.5,
            )
        else:
            cpu_utilization = np.clip(
                10.0 + 0.36 * traffic_rps + rng.normal(0.0, 4.0, size=n),
                5.0,
                99.5,
            )

        if "memory_pressure" in interventions:
            memory_pressure = np.full(n, float(interventions["memory_pressure"]), dtype=float)
        else:
            memory_pressure = np.clip(
                15.0 + 0.38 * db_lock_wait_ms + rng.laplace(0.0, 3.0, size=n),
                5.0,
                99.5,
            )

        if "api_latency_ms" in interventions:
            api_latency_ms = np.full(n, float(interventions["api_latency_ms"]), dtype=float)
        else:
            api_latency_ms = np.maximum(
                5.0,
                20.0
                + 1.4 * db_lock_wait_ms
                + 1.1 * memory_pressure
                + rng.laplace(0.0, 6.0, size=n),
            )

        if "failure_probability" in interventions:
            failure_probability = np.full(
                n, np.clip(float(interventions["failure_probability"]), 0.0, 1.0), dtype=float
            )
        else:
            logit = (
                -10.8
                + 0.017 * api_latency_ms
                + 0.024 * db_lock_wait_ms
                + rng.laplace(0.0, 0.10, size=n)
            )
            failure_probability = _sigmoid(logit)

        return pd.DataFrame(
            {
                "traffic_rps": np.round(traffic_rps, 3),
                "cache_hit_rate": np.round(cache_hit_rate, 3),
                "db_lock_wait_ms": np.round(db_lock_wait_ms, 3),
                "cpu_utilization": np.round(cpu_utilization, 3),
                "memory_pressure": np.round(memory_pressure, 3),
                "api_latency_ms": np.round(api_latency_ms, 3),
                "failure_probability": np.round(failure_probability, 6),
            }
        )

    def _sample_turbofan(
        self,
        n: int,
        interventions: dict[str, float],
    ) -> pd.DataFrame:
        rng = self._rng
        if "ambient_load" in interventions:
            ambient_load = np.full(n, float(interventions["ambient_load"]), dtype=float)
        else:
            if self._mode == "decoy_spike":
                raw_ambient = 158.0 + rng.exponential(scale=2.5, size=n)
                ambient_load = np.clip(raw_ambient, 156.0, 167.0)
            else:
                ambient_load = 88.0 + rng.exponential(scale=18.0, size=n)

        if "coolant_flow" in interventions:
            coolant_flow = np.full(
                n, np.clip(float(interventions["coolant_flow"]), 20.0, 99.0), dtype=float
            )
        else:
            if self._mode == "root_cause_fault":
                coolant_flow = np.clip(23.0 + rng.laplace(0.0, 1.2, size=n), 20.0, 99.0)
            elif self._mode == "decoy_spike":
                coolant_flow = np.clip(93.0 - rng.exponential(scale=2.2, size=n), 84.0, 99.0)
            else:
                coolant_flow = np.clip(93.0 - rng.exponential(scale=3.0, size=n), 20.0, 99.0)

        if "core_temp" in interventions:
            core_temp = np.full(n, float(interventions["core_temp"]), dtype=float)
        else:
            core_temp = np.maximum(
                200.0,
                270.0
                + 1.0 * ambient_load
                + 3.8 * (100.0 - coolant_flow)
                + rng.laplace(0.0, 5.5, size=n),
            )

        if "vibration_decoy" in interventions:
            vibration_decoy = np.full(n, float(interventions["vibration_decoy"]), dtype=float)
        elif self._mode == "decoy_spike":
            vibration_decoy = np.clip(
                30.0 + 0.40 * ambient_load + rng.normal(0.0, 1.2, size=n),
                92.5,
                99.5,
            )
        else:
            vibration_decoy = np.clip(
                27.0 + 0.40 * ambient_load + rng.normal(0.0, 4.0, size=n),
                5.0,
                99.5,
            )

        if "compressor_pressure" in interventions:
            compressor_pressure = np.full(
                n, float(interventions["compressor_pressure"]), dtype=float
            )
        else:
            compressor_pressure = np.maximum(
                10.0,
                0.30 * core_temp - 40.0 + rng.laplace(0.0, 6.0, size=n),
            )

        if "exhaust_temp" in interventions:
            exhaust_temp = np.full(n, float(interventions["exhaust_temp"]), dtype=float)
        else:
            exhaust_temp = np.maximum(
                250.0,
                110.0
                + 0.65 * core_temp
                + 2.0 * compressor_pressure
                + rng.laplace(0.0, 15.0, size=n),
            )

        if "failure_probability" in interventions:
            failure_probability = np.full(
                n, np.clip(float(interventions["failure_probability"]), 0.0, 1.0), dtype=float
            )
        else:
            logit = (
                -20.4
                + 0.020 * exhaust_temp
                + 0.010 * core_temp
                + rng.laplace(0.0, 0.10, size=n)
            )
            failure_probability = _sigmoid(logit)

        return pd.DataFrame(
            {
                "ambient_load": np.round(ambient_load, 3),
                "coolant_flow": np.round(coolant_flow, 3),
                "core_temp": np.round(core_temp, 3),
                "vibration_decoy": np.round(vibration_decoy, 3),
                "compressor_pressure": np.round(compressor_pressure, 3),
                "exhaust_temp": np.round(exhaust_temp, 3),
                "failure_probability": np.round(failure_probability, 6),
            }
        )

    def generate_batch(
        self,
        n_samples: int = 500,
        interventions: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        """Generate a batch of structural causal telemetry rows."""
        if n_samples <= 0:
            raise ValueError("n_samples must be a positive integer.")
        active_interventions = interventions or {}
        if self.domain == "cloud_microservices":
            return self._sample_cloud(n_samples, active_interventions)
        return self._sample_turbofan(n_samples, active_interventions)

    def step(self, interventions: dict[str, float] | None = None) -> dict[str, float]:
        """Generate a single real-time telemetry observation."""
        df = self.generate_batch(n_samples=1, interventions=interventions)
        return {col: float(df[col].iloc[0]) for col in df.columns}


def save_baseline_datasets(
    data_dir: Path | str | None = None,
    n_samples: int = 500,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate and persist 500-row baseline CSVs for all domains."""
    target_dir = (
        Path(data_dir)
        if data_dir is not None
        else Path(__file__).resolve().parent.parent / "data"
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}
    for domain_name, spec in DOMAIN_SPECS.items():
        sim = CausalTwinSimulator(domain=domain_name, seed=seed)
        df = sim.generate_batch(n_samples=n_samples)
        csv_path = target_dir / spec.csv_filename
        df.to_csv(csv_path, index=False)
        outputs[domain_name] = csv_path
    return outputs


if __name__ == "__main__":
    generated = save_baseline_datasets()
    for name, path in generated.items():
        print(f"Generated {name}: {path}")
