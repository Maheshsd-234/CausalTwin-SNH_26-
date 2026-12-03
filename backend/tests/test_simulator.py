"""Unit tests for the CausalTwin structural causal simulator."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis

from app.simulator import DOMAIN_SPECS, CausalTwinSimulator


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.mark.parametrize("domain", ["cloud_microservices", "nasa_turbofan"])
def test_baseline_dataframe_schema_and_bounds(domain: str) -> None:
    sim = CausalTwinSimulator(domain=domain, seed=123)
    df = sim.generate_batch(n_samples=500)

    expected_cols = list(DOMAIN_SPECS[domain].columns)
    assert list(df.columns) == expected_cols
    assert len(df) == 500
    assert not df.isna().any().any()
    assert np.isfinite(df.to_numpy()).all()

    lever_col = DOMAIN_SPECS[domain].root_lever
    assert (df[lever_col] >= 20.0).all()
    assert (df[lever_col] <= 99.0).all()
    assert (df["failure_probability"] >= 0.0).all()
    assert (df["failure_probability"] <= 1.0).all()
    assert df["failure_probability"].mean() < 0.25


@pytest.mark.parametrize("domain", ["cloud_microservices", "nasa_turbofan"])
def test_fault_injection_and_reset_modes(domain: str) -> None:
    sim = CausalTwinSimulator(domain=domain, seed=456)
    decoy_col = DOMAIN_SPECS[domain].decoy_var
    lever_col = DOMAIN_SPECS[domain].root_lever

    sim.inject_root_cause_fault()
    fault_df = sim.generate_batch(n_samples=200)
    assert fault_df["failure_probability"].mean() > 0.75
    assert (fault_df["failure_probability"] > 0.75).mean() > 0.90
    assert fault_df[lever_col].mean() < 35.0

    sim.inject_decoy_spike()
    decoy_df = sim.generate_batch(n_samples=200)
    assert (decoy_df[decoy_col] > 92.0).all()
    assert (decoy_df["failure_probability"] < 0.25).all()

    sim.reset_system()
    reset_df = sim.generate_batch(n_samples=200)
    assert sim.mode == "baseline"
    assert reset_df[decoy_col].mean() < 80.0
    assert reset_df["failure_probability"].mean() < 0.25


def test_step_and_causal_intervention_invariance() -> None:
    sim = CausalTwinSimulator(domain="cloud_microservices", seed=789)
    obs = sim.step()
    assert set(obs.keys()) == set(DOMAIN_SPECS["cloud_microservices"].columns)

    # Spiking decoy directly via do-intervention must not raise failure probability
    low_cpu = sim.generate_batch(
        n_samples=300,
        interventions={"traffic_rps": 130.0, "cache_hit_rate": 88.0, "cpu_utilization": 20.0},
    )
    high_cpu = sim.generate_batch(
        n_samples=300,
        interventions={"traffic_rps": 130.0, "cache_hit_rate": 88.0, "cpu_utilization": 98.0},
    )
    assert abs(low_cpu["failure_probability"].mean() - high_cpu["failure_probability"].mean()) < 0.02


def test_nongaussian_noise_residuals_for_lingam() -> None:
    sim = CausalTwinSimulator(domain="cloud_microservices", seed=101)
    df = sim.generate_batch(n_samples=500)
    # Exogenous traffic and lever residuals should exhibit positive excess kurtosis (Laplace/Exp)
    assert kurtosis(df["traffic_rps"], fisher=True) > 0.5
    residual = df["memory_pressure"] - (15.0 + 0.38 * df["db_lock_wait_ms"])
    assert kurtosis(residual, fisher=True) > 1.0


def test_baseline_csv_files_exist_and_are_valid() -> None:
    for domain, spec in DOMAIN_SPECS.items():
        csv_path = DATA_DIR / spec.csv_filename
        assert csv_path.exists(), f"Missing baseline CSV for {domain}: {csv_path}"
        df = pd.read_csv(csv_path)
        assert len(df) == 500
        assert list(df.columns) == list(spec.columns)
        assert not df.isna().any().any()
