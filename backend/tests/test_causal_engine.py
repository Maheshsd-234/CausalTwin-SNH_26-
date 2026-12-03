"""Unit tests for the DirectLiNGAM CausalDiscoveryEngine."""

from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from app.causal_engine import CausalDiscoveryEngine
from app.simulator import DOMAIN_SPECS, CausalTwinSimulator


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.mark.parametrize(
    ("domain", "expected_root", "expected_decoy", "expected_mediator"),
    [
        ("cloud_microservices", "cache_hit_rate", "cpu_utilization", "api_latency_ms"),
        ("nasa_turbofan", "coolant_flow", "vibration_decoy", "exhaust_temp"),
    ],
)
def test_decoy_spike_causal_classification(
    domain: str,
    expected_root: str,
    expected_decoy: str,
    expected_mediator: str,
) -> None:
    sim = CausalTwinSimulator(domain=domain, seed=42)
    baseline_df = sim.generate_batch(n_samples=200)
    sim.inject_decoy_spike()
    decoy_df = sim.generate_batch(n_samples=60)
    df = pd.concat([baseline_df, decoy_df], ignore_index=True)

    engine = CausalDiscoveryEngine(edge_threshold=0.12, window_size=250)
    result = engine.discover(df)

    assert result["is_dag"] is True
    assert isinstance(result["graph"], nx.DiGraph)
    assert nx.is_directed_acyclic_graph(result["graph"])
    assert result["window_rows"] == 250
    assert all(edge["abs_weight"] >= 0.12 for edge in result["edges"])

    nodes = result["nodes"]
    assert nodes["failure_probability"]["node_role"] == "TARGET_OUTCOME"

    root_info = nodes[expected_root]
    assert root_info["node_role"] == "ROOT_CAUSE"
    assert root_info["causal_path_strength"] > 0.0

    mediator_info = nodes[expected_mediator]
    assert mediator_info["node_role"] == "INTERMEDIATE_MEDIATOR"
    assert mediator_info["causal_path_strength"] > 0.0

    decoy_info = nodes[expected_decoy]
    assert decoy_info["pearson_corr_with_failure"] > 0.50
    assert decoy_info["causal_path_strength"] == 0.0
    assert decoy_info["node_role"] == "SPURIOUS_CORRELATION"


@pytest.mark.parametrize("domain", ["cloud_microservices", "nasa_turbofan"])
def test_sliding_window_on_baseline_csv(domain: str) -> None:
    csv_path = DATA_DIR / DOMAIN_SPECS[domain].csv_filename
    df = pd.read_csv(csv_path)

    engine = CausalDiscoveryEngine(edge_threshold=0.12, window_size=250)
    result = engine.discover(df)

    spec = DOMAIN_SPECS[domain]
    assert result["window_rows"] == 250
    assert result["is_dag"] is True
    assert result["nodes"][spec.root_lever]["node_role"] == "ROOT_CAUSE"
    assert result["nodes"][spec.decoy_var]["causal_path_strength"] == 0.0
    assert result["nodes"][spec.decoy_var]["node_role"] == "SPURIOUS_CORRELATION"
    assert result["nodes"]["failure_probability"]["node_role"] == "TARGET_OUTCOME"
