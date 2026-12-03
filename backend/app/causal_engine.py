"""Causal discovery engine using DirectLiNGAM and NetworkX DAG analysis."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from causallearn.search.FCMBased import lingam
from sklearn.linear_model import Ridge

from app.simulator import DOMAIN_SPECS


def _infer_actionable_levers(columns: list[str]) -> set[str] | None:
    col_set = set(columns)
    for spec in DOMAIN_SPECS.values():
        if set(spec.columns).issubset(col_set):
            return {spec.root_lever}
    return None


def _safe_standardize(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = np.mean(matrix, axis=0)
    stds = np.std(matrix, axis=0)
    non_const = stds > 1e-9
    scaled = np.zeros_like(matrix, dtype=float)
    scaled[:, non_const] = (matrix[:, non_const] - means[non_const]) / stds[non_const]
    return scaled, non_const


class CausalDiscoveryEngine:
    """Learns a pruned weighted causal DAG from sliding-window telemetry via DirectLiNGAM."""

    def __init__(
        self,
        edge_threshold: float = 0.12,
        window_size: int = 250,
        outcome_var: str = "failure_probability",
        pearson_spurious_threshold: float = 0.50,
        random_state: int | None = 42,
    ) -> None:
        self.edge_threshold = edge_threshold
        self.window_size = window_size
        self.outcome_var = outcome_var
        self.pearson_spurious_threshold = pearson_spurious_threshold
        self.random_state = random_state

    def _prepare_window(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            raise ValueError("Input telemetry DataFrame is empty.")
        numeric_df = df.select_dtypes(include=[np.number]).dropna()
        if len(numeric_df) < 10:
            raise ValueError("At least 10 clean numeric rows are required for causal discovery.")
        slice_len = min(len(numeric_df), self.window_size + 1)
        return numeric_df.tail(slice_len).reset_index(drop=True)

    def _fit_lingam_with_lags(
        self, window_df: pd.DataFrame, target: str
    ) -> np.ndarray:
        cols = list(window_df.columns)
        k = len(cols)
        if len(window_df) <= k + 2:
            raise ValueError("Insufficient rows in sliding window for lag-1 DirectLiNGAM.")

        curr_raw = window_df.iloc[1:].to_numpy(dtype=float)
        lag1_raw = window_df.iloc[:-1].to_numpy(dtype=float)

        curr_scaled, non_const_curr = _safe_standardize(curr_raw)
        lag1_scaled, non_const_lag = _safe_standardize(lag1_raw)

        # VAR-LiNGAM lag-1 residualization: condition out t-1 temporal dynamics before DirectLiNGAM.
        if np.any(non_const_lag):
            lag_reg = Ridge(alpha=1.0).fit(lag1_scaled, curr_scaled)
            residuals = curr_scaled - lag_reg.predict(lag1_scaled)
        else:
            residuals = curr_scaled

        residuals_scaled, non_const = _safe_standardize(residuals)
        active_idx = np.where(non_const & non_const_curr)[0]
        adj = np.zeros((k, k), dtype=float)
        if len(active_idx) < 2:
            return adj

        pk = -np.ones((k, k), dtype=int)
        target_idx = cols.index(target)
        for i in range(k):
            if i != target_idx:
                pk[i, target_idx] = 0

        sub_X = residuals_scaled[:, active_idx]
        sub_pk = pk[np.ix_(active_idx, active_idx)]
        model = lingam.DirectLiNGAM(
            random_state=self.random_state,
            prior_knowledge=sub_pk,
            measure="kernel",
        )
        model.fit(sub_X)

        sub_adj = np.asarray(model.adjacency_matrix_, dtype=float)
        adj[np.ix_(active_idx, active_idx)] = sub_adj
        return adj

    def _build_pruned_dag(
        self, columns: list[str], adj: np.ndarray
    ) -> nx.DiGraph:
        graph = nx.DiGraph()
        graph.add_nodes_from(columns)

        k = len(columns)
        for dst_idx in range(k):
            for src_idx in range(k):
                if src_idx == dst_idx:
                    continue
                weight = float(adj[dst_idx, src_idx])
                if abs(weight) >= self.edge_threshold:
                    graph.add_edge(
                        columns[src_idx],
                        columns[dst_idx],
                        weight=round(weight, 6),
                        abs_weight=round(abs(weight), 6),
                    )

        while not nx.is_directed_acyclic_graph(graph):
            cycle = nx.find_cycle(graph, orientation="original")
            weakest = min(
                cycle,
                key=lambda edge: graph[edge[0]][edge[1]]["abs_weight"],
            )
            graph.remove_edge(weakest[0], weakest[1])

        return graph

    @staticmethod
    def _pearson_with_target(window_df: pd.DataFrame, target: str) -> dict[str, float]:
        target_series = window_df[target]
        if float(target_series.std()) <= 1e-12:
            return {col: (1.0 if col == target else 0.0) for col in window_df.columns}

        corrs: dict[str, float] = {}
        for col in window_df.columns:
            if col == target:
                corrs[col] = 1.0
            elif float(window_df[col].std()) <= 1e-12:
                corrs[col] = 0.0
            else:
                val = float(window_df[col].corr(target_series))
                corrs[col] = 0.0 if np.isnan(val) else val
        return corrs

    @staticmethod
    def _total_directed_effect(
        graph: nx.DiGraph, source: str, target: str
    ) -> float:
        if source == target or not nx.has_path(graph, source, target):
            return 0.0
        total = 0.0
        for path in nx.all_simple_paths(graph, source, target):
            prod = 1.0
            for u, v in zip(path[:-1], path[1:]):
                prod *= float(graph[u][v]["weight"])
            total += prod
        return total

    def discover(
        self,
        df: pd.DataFrame,
        actionable_levers: Iterable[str] | None = None,
        outcome_var: str | None = None,
    ) -> dict[str, Any]:
        """Run DirectLiNGAM causal discovery and classify every variable's causal role."""
        target = outcome_var or self.outcome_var
        window_df = self._prepare_window(df)
        if target not in window_df.columns:
            raise ValueError(f"Outcome column '{target}' not found in telemetry DataFrame.")

        columns = list(window_df.columns)
        adj = self._fit_lingam_with_lags(window_df, target)
        graph = self._build_pruned_dag(columns, adj)
        pearsons = self._pearson_with_target(window_df, target)

        levers = (
            set(actionable_levers)
            if actionable_levers is not None
            else _infer_actionable_levers(columns)
        )

        nodes: dict[str, dict[str, Any]] = {}
        for node in columns:
            pearson_val = pearsons[node]
            signed_effect = self._total_directed_effect(graph, node, target)
            path_strength = abs(signed_effect)

            if node == target:
                role = "TARGET_OUTCOME"
            elif path_strength > 0.0:
                if levers is not None:
                    is_root = node in levers
                else:
                    is_root = graph.in_degree(node) == 0
                role = "ROOT_CAUSE" if is_root else "INTERMEDIATE_MEDIATOR"
            else:
                role = (
                    "SPURIOUS_CORRELATION"
                    if abs(pearson_val) > self.pearson_spurious_threshold
                    else "NON_CAUSAL"
                )

            nodes[node] = {
                "pearson_corr_with_failure": round(pearson_val, 4),
                "causal_path_strength": round(path_strength, 4),
                "signed_causal_effect": round(signed_effect, 4),
                "node_role": role,
                "in_degree": int(graph.in_degree(node)),
                "out_degree": int(graph.out_degree(node)),
            }

        edges = [
            {
                "source": u,
                "target": v,
                "weight": data["weight"],
                "abs_weight": data["abs_weight"],
            }
            for u, v, data in graph.edges(data=True)
        ]

        return {
            "graph": graph,
            "adjacency_matrix": np.round(adj, 6),
            "columns": columns,
            "nodes": nodes,
            "edges": edges,
            "causal_order": list(nx.topological_sort(graph)),
            "is_dag": nx.is_directed_acyclic_graph(graph),
            "window_rows": min(len(window_df) - 1, self.window_size),
            "edge_threshold": self.edge_threshold,
        }
