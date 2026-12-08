"""Precompute genuine DirectLiNGAM and DoWhy baseline caches for fast container startup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from app.causal_engine import CausalDiscoveryEngine
from app.counterfactual import CounterfactualEngine
from app.simulator import DOMAIN_SPECS, CausalTwinSimulator

CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "warmup_cache.json"


def serialize_discovery(disc: dict[str, Any]) -> dict[str, Any]:
    """Convert a CausalDiscoveryEngine result into a JSON-serializable payload."""
    return {
        "adjacency_matrix": np.asarray(disc["adjacency_matrix"], dtype=float).tolist(),
        "columns": list(disc["columns"]),
        "nodes": disc["nodes"],
        "edges": list(disc["edges"]),
        "causal_order": list(disc["causal_order"]),
        "is_dag": bool(disc["is_dag"]),
        "window_rows": int(disc["window_rows"]),
        "edge_threshold": float(disc["edge_threshold"]),
    }


def deserialize_discovery(raw: dict[str, Any]) -> dict[str, Any]:
    """Rehydrate a NetworkX DiGraph and numpy adjacency matrix from cached JSON."""
    graph = nx.DiGraph()
    columns = list(raw["columns"])
    graph.add_nodes_from(columns)
    for edge in raw["edges"]:
        graph.add_edge(
            edge["source"],
            edge["target"],
            weight=float(edge["weight"]),
            abs_weight=float(edge["abs_weight"]),
        )
    return {
        "graph": graph,
        "adjacency_matrix": np.asarray(raw["adjacency_matrix"], dtype=float),
        "columns": columns,
        "nodes": raw["nodes"],
        "edges": list(raw["edges"]),
        "causal_order": list(raw["causal_order"]),
        "is_dag": bool(raw["is_dag"]),
        "window_rows": int(raw["window_rows"]),
        "edge_threshold": float(raw["edge_threshold"]),
    }


def build_warmup_cache(output_path: Path = CACHE_PATH) -> dict[str, Any]:
    """Run DirectLiNGAM and DoWhy refutation for built-in domains and write cache JSON."""
    engine = CausalDiscoveryEngine(edge_threshold=0.12, window_size=250)
    domains_payload: dict[str, Any] = {}
    benchmarks_payload: dict[str, Any] = {}

    for domain, spec in DOMAIN_SPECS.items():
        sim = CausalTwinSimulator(domain=domain, seed=42)
        df = sim.generate_batch(n_samples=250)
        disc = engine.discover(
            df,
            actionable_levers=[spec.root_lever],
            outcome_var=spec.outcome_var,
        )
        cf = CounterfactualEngine.from_discovery(
            df,
            disc,
            outcome_var=spec.outcome_var,
            actionable_levers=[spec.root_lever],
        )
        ref = cf.run_causal_refutation(num_simulations=12)
        domains_payload[domain] = {
            "discovery_result": serialize_discovery(disc),
            "refutation": ref,
        }

        bench_sim = CausalTwinSimulator(domain=domain, seed=100)
        hist_base = bench_sim.generate_batch(n_samples=200)
        bench_sim.inject_decoy_spike()
        hist_decoy = bench_sim.generate_batch(n_samples=60)
        hist_df = pd.concat([hist_base, hist_decoy], ignore_index=True)
        bench_disc = engine.discover(hist_df, actionable_levers=[spec.root_lever])
        benchmarks_payload[domain] = {
            "discovery_result": serialize_discovery(bench_disc),
        }

    payload = {
        "version": 1,
        "domains": domains_payload,
        "benchmarks": benchmarks_payload,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


if __name__ == "__main__":
    build_warmup_cache()
    print(f"Wrote warmup cache to {CACHE_PATH}")
