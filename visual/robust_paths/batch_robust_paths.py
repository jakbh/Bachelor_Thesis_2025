from __future__ import annotations
"""Batch robust path trainer & evaluator.

This script:
    1. Splits scenarios into train / test (or per time-group subsets).
    2. For each training scenario solves a robust shortest path MILP (Bertsimas–Sim).
    3. Counts frequency of distinct robust paths and keeps the top-N (configurable).
    4. Evaluates those candidate robust paths on every test scenario computing:
             * robust_minutes_on_test (cost of the robust path under the scenario's edge costs)
             * fastest_minutes_on_test (nominal shortest path cost for the scenario)
             * regret_minutes (robust - fastest)
             * ratio (robust / fastest)
             * edge_jaccard_overlap (overlap between edge sets)

Time-group modes:
    * When time-group filtering is enabled we restrict candidate subsets either to a
        specific temporal cluster or iterate across clusters.
    * Special modes (per-group-top1 / time-group-eval) derive a single representative
        path per group and evaluate it within or across that group.

Design choices:
    * Keep loops explicit for clarity rather than micro-optimizing.
    * Fail early on configuration conflicts (gamma & k sweeps simultaneously).
    * Output CSV rows labeled via 'record_type' so downstream aggregation is simple.
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
def _find_project_root():
    here = os.path.abspath(os.path.dirname(__file__))
    cand = here
    while True:
        if os.path.isdir(os.path.join(cand, 'Data')) and os.path.isdir(os.path.join(cand, 'visual')):
            return cand
        parent = os.path.dirname(cand)
        if parent == cand:
            break
        cand = parent
    # fallback: two levels up
    return os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))

ROOT_DIR = _find_project_root()
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from Data.data_preperation import Data_Preparator
from Data.dataset_creation import DataSetCreator
from features import speeds_to_times, compute_c_d, k_nearest_indices
from graph_helpers import build_graph_with_weights
from solver import solve_graph, solve_cplex_robust
from pipeline_utils import path_edges_from_nodes, split_indices_from_pool

@dataclass
class Config:
    data_all: str
    graph_all: str
    start: int
    goal: int
    gamma: float
    gammas: Optional[List[float]]
    ks: Optional[List[int]]
    k: int
    train_frac: float
    train_size: str | None
    test_size: str | None
    time_groups: Optional[List[str]]
    method: str
    use_time_groups: bool
    out_train_csv: str
    out_eval_csv: str
    out_topk_csv: str
    seed: int
    top_paths: int | None = None
    per_group_top1: bool = False
    eval_sample_size: int = 50
    time_group_eval: bool = False
    tg_eval_size: int = 50

def compute_robust_paths_train(times_all: pd.DataFrame, graph_all: pd.DataFrame, cfg: Config, train_idx: List[int], time_group: Optional[str]=None, out_csv: Optional[str]=None) -> pd.DataFrame:
    """Solve robust MILP for each training scenario and collect path + cost.

    Subset logic per scenario (priority order):
        1. Time-group mask (if time-group mode is active).
        2. k-NN subset (if k > 0 and not using time-group filtering).
        3. Whole dataset (fallback).
    Each subset yields c_e, d_e which parameterize the Bertsimas–Sim model.
    """
    dsc = DataSetCreator()
    train_records: List[Dict] = []
    n_instances = len(times_all)
    total_train = len(train_idx)
    if total_train > 0:
        print(f'[train] scenarios to compute: {total_train}')
    progress_every = max(1, total_train // 20) if total_train > 0 else 1
    for (i, scenario_idx) in enumerate(train_idx):
        if cfg.use_time_groups:
            tg = time_group if time_group else dsc.find_group_for_scenario(times_all, scenario_idx)
            mask = dsc.mask(times_all, tg)
        else:
            mask = None
        if cfg.use_time_groups:
            subset = times_all.loc[mask]
        elif cfg.k and cfg.k > 0:
            idxs = k_nearest_indices(times_all, scenario_idx, cfg.k, mask=None)
            subset = times_all.iloc[idxs]
        else:
            subset = times_all
        (c_e, d_e) = compute_c_d(subset)
        (start, goal) = (94, 162)
        t0 = time.perf_counter()
        (path_nodes, total_val, _nom, _surch) = solve_cplex_robust(graph_all, c_e, d_e, start, goal, float(cfg.gamma))
        dt = time.perf_counter() - t0
        robust_edges = path_edges_from_nodes(path_nodes, graph_all)
        train_records.append({'scenario': int(scenario_idx), 'gamma': float(cfg.gamma), 'k': int(cfg.k), 'start': 94, 'goal': 162, 'method': cfg.method, 'use_time_groups': bool(cfg.use_time_groups), 'time_group': str(tg) if cfg.use_time_groups else 'none', 'robust_total_minutes': float(total_val), 'robust_path_edges': json.dumps([int(e) for e in robust_edges])})
        print(f'[train] scenario {int(scenario_idx)} took {dt:.3f}s')
    df_train = pd.DataFrame.from_records(train_records)
    if out_csv:
        df_train.to_csv(out_csv, index=False)
    return df_train

def evaluate_on_test(times_all: pd.DataFrame, graph_all: pd.DataFrame, top_paths: List[Tuple[List[int], int]], cfg: Config, test_idx: List[int], time_group: Optional[str]=None, out_csv: Optional[str]=None) -> pd.DataFrame:
    """Evaluate each frequent robust path on every test scenario.

    Steps:
        * Pre-compute fastest nominal path per scenario (graph solve).
        * For each robust path candidate compute realized cost, regret, ratio, Jaccard.
    """
    G_nom = build_graph_with_weights(times_all, graph_all)
    total_test = len(test_idx)
    if total_test > 0:
        print(f'[eval] test scenarios to compute fastest path: {total_test}')
    progress_every_test = max(1, total_test // 20) if total_test > 0 else 1
    fastest_cost_by_scenario: Dict[int, float] = {}
    fastest_edges_by_scenario: Dict[int, List[int]] = {}
    (start, goal) = (94, 162)
    for (j, t) in enumerate(test_idx):
        t0 = time.perf_counter()
        (p, c) = solve_graph(G_nom, start, goal, t, method=cfg.method)
        dt = time.perf_counter() - t0
        fastest_cost_by_scenario[int(t)] = float(c)
        fastest_edges_by_scenario[int(t)] = [int(e) for e in path_edges_from_nodes(p, graph_all)]
        print(f'[eval] scenario {int(t)} fastest path took {dt:.3f}s')
        if j == 0 or (j + 1) % progress_every_test == 0 or j + 1 == total_test:
            pct = int(round((j + 1) * 100.0 / max(1, total_test)))
            print(f'[eval] fastest paths computed {j + 1}/{total_test} ({pct}%)')
    eval_records: List[Dict] = []
    for (rank, (edges, freq)) in enumerate(top_paths, start=1):
        for t in test_idx:
            scenario_c = times_all.iloc[int(t), :-9].astype(float)
            scenario_c.index = scenario_c.index.astype(int)
            robust_cost = float(sum((float(scenario_c[int(e)]) for e in edges)))
            best_cost = fastest_cost_by_scenario[int(t)]
            regret = float(robust_cost - best_cost) if math.isfinite(robust_cost) and math.isfinite(best_cost) else float('nan')
            ratio = float(robust_cost / best_cost) if math.isfinite(robust_cost) and best_cost > 0 else float('nan')
            robust_set = set((int(e) for e in edges))
            fastest_set = set(fastest_edges_by_scenario.get(int(t), []))
            union_sz = len(robust_set | fastest_set)
            jaccard = float(len(robust_set & fastest_set) / union_sz) if union_sz > 0 else float('nan')
            eval_records.append({'time_group': str(time_group) if time_group is not None and cfg.use_time_groups else 'none' if not cfg.use_time_groups else 'mixed', 'top_rank': int(rank), 'path_frequency': int(freq), 'path_edges': json.dumps([int(e) for e in edges]), 'test_scenario': int(t), 'gamma': float(cfg.gamma), 'k': int(cfg.k), 'robust_minutes_on_test': float(robust_cost), 'fastest_minutes_on_test': float(best_cost), 'regret_minutes': regret, 'ratio': ratio, 'edge_jaccard_overlap': jaccard})
    df_eval = pd.DataFrame.from_records(eval_records)
    if out_csv:
        df_eval.to_csv(out_csv, index=False)
    return df_eval

def select_top_k_paths(df_train: pd.DataFrame, k: int=5) -> List[Tuple[List[int], int]]:
    """Return k most frequent robust paths (edge list + frequency)."""
    if df_train.empty or 'robust_path_edges' not in df_train:
        return []
    counts = df_train['robust_path_edges'].value_counts()
    top = counts.head(k)
    result: List[Tuple[List[int], int]] = []
    for (path_str, cnt) in top.items():
        edges = [int(e) for e in json.loads(path_str)]
        result.append((edges, int(cnt)))
    return result

def parse_args() -> Config:
    """Parse CLI arguments into a Config.

    Notable rules:
        * --gammas and --ks cannot both specify multiple values simultaneously.
        * Time-group usage forces k=0 (k-NN disabled) to avoid mixing selection strategies.
        * train-size / test-size accept absolute counts or percentages (e.g. '66%').
    """
    ap = argparse.ArgumentParser(description='Batch robust shortest path with CPLEX: train robust on train set, pick top-5 paths, evaluate on test. Supports gamma sweeps and time-group filtering.')
    ap.add_argument('--data-all', dest='data_all', default='Data/data-all.csv')
    ap.add_argument('--graph-all', dest='graph_all', default='Data/graph.csv')
    ap.add_argument('--start', type=int, default=94)
    ap.add_argument('--goal', type=int, default=162)
    ap.add_argument('--gamma', type=float, default=5.0)
    ap.add_argument('--gammas', type=str, default=None, help="Comma-separated list of gammas, e.g. '5,10,20'. When provided, K must be a single value.")
    ap.add_argument('--k', type=int, default=50, help='Single k for k-NN subset; ignored when time-based scenarios are used (mutually exclusive with --ks)')
    ap.add_argument('--ks', type=str, default=None, help="Comma-separated list of k values to sweep (e.g. '10,20,50'). Cannot be combined with --gammas sweeps or --time-groups.")
    ap.add_argument('--top-paths', type=int, default=5, help='(Standard mode) number of most frequent robust paths from training to keep & evaluate (default 5). Use 0 to skip eval.')
    ap.add_argument('--per-group-top1', action='store_true', help='Enable single robust path per time-group mode: derive one robust path per group using training subset (group minus eval sample) and evaluate on a fixed sample.')
    ap.add_argument('--eval-sample-size', type=int, default=50, help='In --per-group-top1 mode: number of scenarios per time-group reserved for evaluation (default 50).')
    ap.add_argument('--time-group-eval', action='store_true', help='for each time-group compute robust path per scenario, select most frequent path (top1)')
    ap.add_argument('--tg-eval-size', type=int, default=50, help='Evaluation subset size per time-group in --time-group-eval mode (default 50; use 0 or negative for all scenarios).')
    ap.add_argument('--train-size', type=str, default='66%', help='Train size: count (100) or percent (66%)')
    ap.add_argument('--test-size', type=str, default=None, help='Test size: count (100) or percent (34%); if omitted, uses the remainder')
    ap.add_argument('--train-frac', type=float, default=2.0 / 3.0, help='Fallback only if sizes are not provided; normally ignored')
    ap.add_argument('--method', type=str, default='astar', choices=['astar', 'dijkstra'])
    ap.add_argument('--time-groups', type=str, default=None, help="Comma-separated list of time-group keys or 'all' to sweep all groups.")
    ap.add_argument('--use-time-groups', action='store_true', help='Use time-based scenarios only; K is ignored in this mode')
    ap.add_argument('--out-train-csv', type=str, default='visual/robust_paths_train.csv')
    ap.add_argument('--out-eval-csv', type=str, default='visual/robust_paths_eval_on_test.csv')
    ap.add_argument('--out-topk-csv', type=str, default='visual/robust_paths_top5.csv')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    def _parse_float_list(s: Optional[str]) -> Optional[List[float]]:
        if not s:
            return None
        vals: List[float] = []
        for part in s.replace(';', ',').split(','):
            p = part.strip()
            if not p:
                continue
            vals.append(float(p))
        return vals or None

    def _parse_int_list(s: Optional[str]) -> Optional[List[int]]:
        if not s:
            return None
        vals: List[int] = []
        for part in s.replace(';', ',').split(','):
            p = part.strip()
            if not p:
                continue
            vals.append(int(p))
        return vals or None
    gammas = _parse_float_list(args.gammas)
    ks_list = _parse_int_list(args.ks)

    def _parse_str_list(s: Optional[str]) -> Optional[List[str]]:
        if not s:
            return None
        if s.strip().lower() == 'all':
            return ['__ALL__']
        vals: List[str] = []
        for part in s.replace(';', ',').split(','):
            p = part.strip()
            if not p:
                continue
            vals.append(p)
        return vals or None
    tgroups = _parse_str_list(args.time_groups)
    return Config(data_all=args.data_all, graph_all=args.graph_all, start=args.start, goal=args.goal, gamma=args.gamma, gammas=gammas, ks=ks_list, k=args.k, top_paths=int(max(0, args.top_paths)), per_group_top1=bool(args.per_group_top1), eval_sample_size=int(max(1, args.eval_sample_size)), time_group_eval=bool(args.time_group_eval), tg_eval_size=int(args.tg_eval_size), train_frac=args.train_frac, train_size=args.train_size, test_size=args.test_size, time_groups=tgroups, method=args.method, use_time_groups=bool(args.use_time_groups), out_train_csv=args.out_train_csv, out_eval_csv=args.out_eval_csv, out_topk_csv=args.out_topk_csv, seed=args.seed)

def main():
    cfg = parse_args()  # Consolidate arguments into Config dataclass.
    dp = Data_Preparator()
    data_all = dp.get_cleaned_data_all_df(cfg.data_all)
    graph_all = dp.get_cleaned_graph_df(cfg.graph_all, data_all)
    times_all = speeds_to_times(data_all, graph_all)
    dsc_for_groups = DataSetCreator()
    if cfg.time_groups is None:
        tg_list: List[Optional[str]] = [None]
    elif cfg.time_groups == ['__ALL__']:
        tg_list = dsc_for_groups.group_keys()
    else:
        valid = set(dsc_for_groups.group_keys())
        missing = [g for g in cfg.time_groups if g not in valid]
        if missing:
            raise SystemExit(f'Unknown time-groups: {missing}. Valid: {sorted(valid)}')
        tg_list = cfg.time_groups
    if tg_list != [None]:
        cfg.use_time_groups = True
    if cfg.time_group_eval:
        if tg_list == [None]:
            raise SystemExit('--time-group-eval requires --time-groups (e.g. --time-groups all)')
        base_dir = os.path.dirname(cfg.out_topk_csv) or 'visual'
        os.makedirs(base_dir, exist_ok=True)
        rng = np.random.default_rng(cfg.seed)
        for group_key in tg_list:
            mask = dsc_for_groups.mask(times_all, group_key)
            scen_idxs = np.flatnonzero(mask.values if hasattr(mask, 'values') else mask).tolist()
            if not scen_idxs:
                print(f"[skip] time-group '{group_key}' empty")
                continue
            df_train_group = compute_robust_paths_train(times_all, graph_all, cfg, train_idx=scen_idxs, time_group=str(group_key), out_csv=None)
            top_candidates = select_top_k_paths(df_train_group, k=1)
            if not top_candidates:
                print(f'[warn] No robust paths computed for group {group_key}')
                continue
            (top_edges, freq) = top_candidates[0]
            if cfg.tg_eval_size is not None and cfg.tg_eval_size > 0 and (cfg.tg_eval_size < len(scen_idxs)):
                eval_subset = rng.choice(np.array(scen_idxs, dtype=int), size=cfg.tg_eval_size, replace=False).tolist()
            else:
                eval_subset = scen_idxs
            df_eval = evaluate_on_test(times_all, graph_all, [(top_edges, freq)], cfg, test_idx=eval_subset, time_group=str(group_key))
            df_eval.insert(0, 'record_type', 'eval')
            df_eval['subset_method'] = 'time-group-eval'
            top_row = pd.DataFrame([{'record_type': 'top1', 'gamma': float(cfg.gamma), 'k': int(cfg.k), 'time_group': str(group_key), 'subset_method': 'time-group-eval', 'path_edges': json.dumps([int(e) for e in top_edges]), 'path_frequency': int(freq), 'top_rank': 1, 'n_group_scenarios': int(len(scen_idxs)), 'n_eval_scenarios': int(len(eval_subset))}])
            combined = pd.concat([top_row, df_eval], ignore_index=True)
            safe_group = ''.join((ch if ch.isalnum() or ch in ('-', '_') else '-' for ch in str(group_key)))
            out_path = os.path.join(base_dir, f'robust_paths_group_{safe_group}_gamma_{(int(cfg.gamma) if float(cfg.gamma).is_integer() else cfg.gamma)}_time_group_eval.csv')
            combined.to_csv(out_path, index=False)
            print(f'[output] wrote time-group-eval CSV: {out_path} | top path freq={freq} len={len(top_edges)} eval_size={len(eval_subset)}')
        return

    def sanitize_group(g: Optional[str]) -> str:
        if not g:
            return 'all'
        return ''.join((ch if ch.isalnum() or ch in ('-', '_') else '-' for ch in g))
    sweep_gammas: List[float] = cfg.gammas if cfg.gammas else [cfg.gamma]
    sweep_ks: List[int] = cfg.ks if cfg.ks and len(cfg.ks) > 0 else [cfg.k]
    if (cfg.gammas and len(sweep_gammas) > 1) and (cfg.ks and len(sweep_ks) > 1):
        raise SystemExit('Cannot sweep both gamma and k simultaneously. Provide either --gammas or --ks, not both.')
    time_groups_active = tg_list != [None] or cfg.use_time_groups
    if time_groups_active:
        sweep_ks = [0]
        if cfg.ks and len(cfg.ks) > 1:
            print('[warn] Ignoring provided --ks sweep because --time-groups mode forces k=0.')
    vary_gamma = len(sweep_gammas) > 1
    vary_k = len(sweep_ks) > 1
    base_dir = os.path.dirname(cfg.out_topk_csv) or 'visual'
    os.makedirs(base_dir, exist_ok=True)

    def run_once(cur_gamma: float, cur_k: int, time_group: Optional[str], train_idx: List[int], test_idx: List[int]) -> str:
        cfg.gamma = float(cur_gamma)
        cfg.k = int(cur_k)
        subset_method = 'time-group' if time_groups_active else 'k-NN' if cfg.k and cfg.k > 0 else 'all'
        df_train = compute_robust_paths_train(times_all, graph_all, cfg, train_idx, time_group=time_group)
        top_n = cfg.top_paths if cfg.top_paths is not None else 5
        top_paths = select_top_k_paths(df_train, k=top_n)
        top_rows = [{'record_type': f'top{top_n}', 'top_rank': i + 1, 'path_frequency': freq, 'path_edges': json.dumps([int(e) for e in edges]), 'gamma': float(cur_gamma), 'k': int(cur_k), 'time_group': str(time_group) if time_group else 'all', 'subset_method': subset_method, 'top_n_total': int(top_n)} for (i, (edges, freq)) in enumerate(top_paths)]
        df_top = pd.DataFrame(top_rows)
        df_eval = evaluate_on_test(times_all, graph_all, top_paths, cfg, test_idx, time_group=time_group)
        df_eval.insert(0, 'record_type', 'eval')
        df_eval['subset_method'] = subset_method
        df_combined = pd.concat([df_top, df_eval], ignore_index=True)
        gtag = sanitize_group(time_group)

        def fmt_gamma(val: float) -> str:
            return str(int(val)) if float(val).is_integer() else str(val)
        if time_groups_active:
            out_path = os.path.join(base_dir, f'robust_paths_group_{gtag}_gamma_{fmt_gamma(cur_gamma)}.csv')
        elif vary_gamma:
            out_path = os.path.join(base_dir, f'robust_paths_group_{gtag}_gamma_{fmt_gamma(cur_gamma)}_k{cur_k}.csv')
        elif vary_k:
            out_path = os.path.join(base_dir, f'robust_paths_group_{gtag}_k_{cur_k}_gamma_{fmt_gamma(cur_gamma)}.csv')
        else:
            out_path = os.path.join(base_dir, f'robust_paths_group_{gtag}_gamma_{fmt_gamma(cur_gamma)}_k{cur_k}.csv')
        df_combined.to_csv(out_path, index=False)
        print(f'[output] wrote combined CSV: {out_path}')
        return out_path
    for tg in tg_list:
        if tg is None:
            pool = list(range(len(times_all)))
        else:
            mask = dsc_for_groups.mask(times_all, tg)
            pool = np.flatnonzero(mask.values if hasattr(mask, 'values') else mask).tolist()
        if not pool:
            print(f"[skip] time-group '{tg}' has no scenarios; skipping")
            continue
        (train_idx, test_idx) = split_indices_from_pool(pool, cfg.seed, cfg.train_size, cfg.test_size, cfg.train_frac)
        if vary_gamma:
            for g in sweep_gammas:
                run_once(g, sweep_ks[0], tg, train_idx, test_idx)
        elif vary_k:
            for k_val in sweep_ks:
                run_once(sweep_gammas[0], k_val, tg, train_idx, test_idx)
        else:
            run_once(sweep_gammas[0], sweep_ks[0], tg, train_idx, test_idx)
if __name__ == '__main__':
    main()
