from __future__ import annotations

from typing import Dict
import json
import os
import pandas as pd
import networkx as nx


def build_cleaning_summary(data_all: pd.DataFrame,
                           graph_all: pd.DataFrame,
                           dp_diagnostics: Dict) -> Dict:
    """Compute a stable cleaning summary for given cleaned frames.

    The result is independent of scenario and expected to be the same across runs
    for a fixed dataset. Safe to compute once and persist to a separate JSON file.
    """
    summary = {
        "graph": dict(dp_diagnostics.get("graph", {})),
        "data_all": dict(dp_diagnostics.get("data_all", {})),
        "route_all": dict(dp_diagnostics.get("route_all", {})),
    }

                                                                                   
    graph_edges = set(graph_all['edge_name'].astype(int)) if not graph_all.empty else set()
    data_edge_cols = set(pd.Index(data_all.columns[:-9]).astype(int)) if not data_all.empty else set()
    missing_and_in_graph = sorted(graph_edges - data_edge_cols)
    summary["data_all"].update({
        "num_missing_cols_in_graph": int(len(missing_and_in_graph)),
    })

                                                      
    if not data_all.empty:
        n_rows = int(len(data_all))
        edge_cols_idx = list(range(0, data_all.shape[1] - 9))
        num_edge_cols = int(len(edge_cols_idx))
        speed_block = data_all.iloc[:, :-9]

        imputed_edges = set(map(int, summary.get("data_all", {}).get("missing_edge_cols_imputed", [])))
        all_edge_cols = set(map(int, pd.Index(data_all.columns[:-9]).astype(int)))
        existing_cols = sorted(all_edge_cols - imputed_edges)

        num_imputed_cols = int(summary.get("data_all", {}).get("num_missing_edge_cols_imputed", len(imputed_edges)))
        total_edge_cells = int(n_rows * num_edge_cols)
        cells_filled_by_row_median = int(n_rows * num_imputed_cols)
        share_cells_imputed = (cells_filled_by_row_median / total_edge_cells) if total_edge_cells else 0.0

        if existing_cols:
            existing_block = speed_block.loc[:, list(existing_cols)]
            nan_per_edge = existing_block.isna().sum(numeric_only=True)
            edges_with_any_nan = int((nan_per_edge > 0).sum())
            total_nan_cells_existing = int(nan_per_edge.sum())
            total_existing_cells = int(n_rows * len(existing_cols)) if existing_cols else 0
            share_nan_cells_existing = (total_nan_cells_existing / total_existing_cells) if total_existing_cells else 0.0
        else:
            edges_with_any_nan = 0
            total_nan_cells_existing = 0
            total_existing_cells = 0
            share_nan_cells_existing = 0.0

        summary["data_all"].update({
            "num_rows": n_rows,
            "num_edge_cols_after_standardization": num_edge_cols,
            "num_missing_edge_cols_imputed": num_imputed_cols,
            "cells_filled_by_row_median_imputation": cells_filled_by_row_median,
            "total_edge_cells": total_edge_cells,
            "share_cells_imputed": share_cells_imputed,
            "num_edges_with_any_nan_existing_cols": edges_with_any_nan,
            "total_nan_cells_existing_cols": total_nan_cells_existing,
            "share_nan_cells_existing_cols": share_nan_cells_existing
        })
    else:
        summary["data_all"].update({
            "num_rows": 0,
            "num_edge_cols_after_standardization": 0,
            "num_missing_edge_cols_imputed": 0,
            "cells_filled_by_row_median_imputation": 0,
            "total_edge_cells": 0,
            "share_cells_imputed": 0.0,
            "num_edges_with_any_nan_existing_cols": 0,
            "total_nan_cells_existing_cols": 0,
            "share_nan_cells_existing_cols": 0.0
        })

                                                                     
    G_tmp = nx.DiGraph()
    for _, r in graph_all.iterrows():
        G_tmp.add_edge(int(r["node_A"]), int(r["node_B"]))
    weak_cc = nx.number_weakly_connected_components(G_tmp) if G_tmp.number_of_nodes() else 0
    summary["graph"].update({
        "num_weakly_connected_components": int(weak_cc)
    })

    return summary


def write_json(obj: Dict, path: str) -> str:
    """Write dict as JSON to disk, creating parent dirs if necessary. Returns final path."""
    abspath = os.path.abspath(path)
    d = os.path.dirname(abspath)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)
    with open(abspath, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return abspath
