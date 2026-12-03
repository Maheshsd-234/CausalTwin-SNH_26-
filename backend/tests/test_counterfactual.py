"""Unit tests for CounterfactualEngine, scipy optimization, and DoWhy refutation."""

import pandas as pd
import pytest

from app.causal_engine import CausalDiscoveryEngine
from app.counterfactual import CounterfactualEngine
from app.simulator import DOMAIN_SPECS, CausalTwinSimulator


@pytest.mark.parametrize("domain", ["cloud_microservices", "nasa_turbofan"])
def test_what_if_root_lever_vs_spurious_decoy(domain: str) -> None:
    sim = CausalTwinSimulator(domain=domain, seed=42)
    baseline_df = sim.generate_batch(n_samples=180)
    sim.inject_root_cause_fault()
    fault_df = sim.generate_batch(n_samples=70)
    df = pd.concat([baseline_df, fault_df], ignore_index=True)

    discovery = CausalDiscoveryEngine(edge_threshold=0.12, window_size=250)
    disc_res = discovery.discover(df)
    cf_engine = CounterfactualEngine.from_discovery(df, disc_res)

    spec = DOMAIN_SPECS[domain]
    faulted_obs = fault_df.iloc[-1].to_dict()
    assert faulted_obs["failure_probability"] > 0.75

    # Intervening on the true root lever should restore healthy failure probability
    fix_res = cf_engine.simulate_what_if(
        {spec.root_lever: 90.0},
        baseline_row=faulted_obs,
    )
    assert fix_res["baseline_failure_prob"] > 0.75
    assert fix_res["counterfactual_failure_prob"] < 0.15
    assert fix_res["failure_prob_delta"] < -0.60
    assert spec.root_lever in fix_res["explanation"]

    # Intervening on the spurious decoy variable must leave failure probability unchanged
    decoy_res = cf_engine.simulate_what_if(
        {spec.decoy_var: faulted_obs[spec.decoy_var] * 1.25},
        baseline_row=faulted_obs,
    )
    assert abs(decoy_res["failure_prob_delta"]) < 0.03
    assert "no directed causal path" in decoy_res["explanation"]


@pytest.mark.parametrize("domain", ["cloud_microservices", "nasa_turbofan"])
def test_minimum_intervention_optimizer_and_comparison_summary(domain: str) -> None:
    sim = CausalTwinSimulator(domain=domain, seed=42)
    baseline_df = sim.generate_batch(n_samples=200)
    sim.inject_decoy_spike()
    decoy_df = sim.generate_batch(n_samples=60)
    df = pd.concat([baseline_df, decoy_df], ignore_index=True)

    sim.inject_root_cause_fault()
    fault_df = sim.generate_batch(n_samples=10)

    disc_res = CausalDiscoveryEngine(edge_threshold=0.12, window_size=250).discover(df)
    cf_engine = CounterfactualEngine.from_discovery(df, disc_res)

    spec = DOMAIN_SPECS[domain]
    faulted_obs = fault_df.iloc[-1].to_dict()
    rec = cf_engine.recommend_minimum_intervention(
        target_failure_prob=0.15,
        baseline_row=faulted_obs,
    )

    assert rec["primary_lever"] == spec.root_lever
    assert rec["counterfactual_failure_prob"] <= 0.155
    assert 20.0 <= rec["primary_lever_target"] <= 99.0
    assert rec["primary_lever_target"] > rec["primary_lever_baseline"]
    assert rec["spurious_comparison"] is not None
    assert rec["spurious_comparison"]["variable"] == spec.decoy_var
    assert rec["spurious_comparison"]["failure_change_pct"] < 3.0
    assert "<3%" in rec["comparison_summary"]
    assert spec.root_lever in rec["comparison_summary"]
    assert spec.decoy_var in rec["comparison_summary"]


@pytest.mark.parametrize("domain", ["cloud_microservices", "nasa_turbofan"])
def test_dowhy_causal_refutation_confidence(domain: str) -> None:
    sim = CausalTwinSimulator(domain=domain, seed=42)
    baseline_df = sim.generate_batch(n_samples=200)
    sim.inject_root_cause_fault()
    fault_df = sim.generate_batch(n_samples=60)
    df = pd.concat([baseline_df, fault_df], ignore_index=True)

    disc_res = CausalDiscoveryEngine(edge_threshold=0.12, window_size=250).discover(df)
    cf_engine = CounterfactualEngine.from_discovery(df, disc_res)

    ref = cf_engine.run_causal_refutation(num_simulations=15)
    assert ref["treatment"] == DOMAIN_SPECS[domain].root_lever
    assert abs(ref["estimated_effect"]) > 1e-3
    assert ref["placebo_p_value"] > 0.05
    assert ref["random_common_cause_p_value"] > 0.05
    assert ref["placebo_passed"] is True
    assert ref["random_common_cause_passed"] is True
    assert ref["causal_confidence_score"] >= 75.0
