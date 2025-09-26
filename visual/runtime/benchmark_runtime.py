from __future__ import annotations
import math
import random
import time
from dataclasses import dataclass
import os
import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from typing import List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from solver import solve_cplex_robust, solve_nplus1_graph, solve_graph
from graph_helpers import build_graph_template, build_graph_with_scalar_weights

@dataclass
class BenchConfig:
    num_nodes_list: List[int]
    avg_out_degree: int = 3
    coord_min: float = 0.0
    coord_max: float = 10.0
    c_min: float = 1.0
    c_max: float = 10.0
    d_min: float = 0.0
    d_max: float = 5.0
    gamma: float = 5.0
    seed: int = 42
    repeats: int = 3

def _make_random_graph_df(N: int, avg_out: int, coord_min: float, coord_max: float, rng: random.Random) -> pd.DataFrame:
    nodes = list(range(N))
    xs = [rng.uniform(coord_min, coord_max) for _ in nodes]
    ys = [rng.uniform(coord_min, coord_max) for _ in nodes]
    rows = []
    edge_id = 0

    def add_edge(a: int, b: int):
        nonlocal edge_id
        rows.append({'edge_name': edge_id, 'node_A': a, 'node_B': b, 'x_coordinate_A': xs[a], 'y_coordinate_A': ys[a], 'x_coordinate_B': xs[b], 'y_coordinate_B': ys[b]})
        edge_id += 1
    for i in range(N - 1):
        add_edge(i, i + 1)
        add_edge(i + 1, i)
    for a in nodes:
        choices = [b for b in nodes if b != a]
        rng.shuffle(choices)
        for b in choices[:max(0, avg_out)]:
            add_edge(a, b)
    return pd.DataFrame(rows)

def _make_random_costs(graph_all: pd.DataFrame, c_min: float, c_max: float, d_min: float, d_max: float, rng: random.Random) -> Tuple[pd.Series, pd.Series]:
    eids = graph_all['edge_name'].astype(int)
    c_vals = [rng.uniform(c_min, c_max) for _ in eids]
    if d_max < d_min:
        (d_min, d_max) = (d_max, d_min)
    d_candidates = [float(v) for v in np.linspace(d_min, d_max, 5)]
    d_vals = [rng.choice(d_candidates) for _ in eids]
    c_e = pd.Series(c_vals, index=eids.values)
    d_e = pd.Series(d_vals, index=eids.values)
    return (c_e, d_e)

def _pick_start_goal(N: int, rng: random.Random) -> Tuple[int, int]:
    s = rng.randrange(0, N)
    t = rng.randrange(0, N)
    while t == s:
        t = rng.randrange(0, N)
    return (s, t)

def benchmark(config: BenchConfig) -> pd.DataFrame:
    rng = random.Random(config.seed)
    records = []
    for N in config.num_nodes_list:
        graph_all = _make_random_graph_df(N, config.avg_out_degree, config.coord_min, config.coord_max, rng)
        (c_e, d_e) = _make_random_costs(graph_all, config.c_min, config.c_max, config.d_min, config.d_max, rng)
        (start, goal) = _pick_start_goal(N, rng)
        _ = build_graph_template(graph_all)
        times_cplex = []
        times_n1 = []
        times_nominal = []
        extra_counts = [50, 200, 500]
        extra_times = {k: [] for k in extra_counts}
        eids = graph_all['edge_name'].astype(int)
        d_candidates_map = {}
        for k in extra_counts:
            (d0, d1) = (config.d_max, config.d_min) if config.d_max < config.d_min else (config.d_min, config.d_max)
            k_eff = max(1, int(k))
            d_candidates_map[k] = [float(v) for v in np.linspace(d0, d1, k_eff)]
        d_e_map = {}
        for k in extra_counts:
            rng_d = random.Random(config.seed + int(N) + int(k) * 1000)
            d_vals_k = [rng_d.choice(d_candidates_map[k]) for _ in eids]
            d_e_map[k] = pd.Series(d_vals_k, index=eids.values)
        G_nominal = build_graph_with_scalar_weights(graph_all, {int(e): float(v) for (e, v) in c_e.items()})
        for _rep in range(config.repeats):
            t_nom0 = time.perf_counter()
            (_p_nom, _c_nom) = solve_graph(G_nominal, start, goal, scenario_idx=0, method='dijkstra')
            dt_nom = time.perf_counter() - t_nom0
            times_nominal.append(dt_nom)
            t0 = time.perf_counter()
            _ = solve_nplus1_graph(graph_all, c_e, d_e, start, goal, config.gamma, sp_method='astar')
            dt_n1 = time.perf_counter() - t0
            times_n1.append(dt_n1)
            # CPLEX robust solve (let errors propagate instead of silently swallowing all Exceptions)
            t1 = time.perf_counter()
            _ = solve_cplex_robust(graph_all, c_e, d_e, start, goal, config.gamma)
            dt_cplex = time.perf_counter() - t1
            times_cplex.append(dt_cplex)
            for k in extra_counts:
                t_ex = time.perf_counter()
                _ = solve_nplus1_graph(graph_all, c_e, d_e_map[k], start, goal, config.gamma, sp_method='astar')
                dt_ex = time.perf_counter() - t_ex
                extra_times[k].append(dt_ex)
        E = int(graph_all.shape[0])
        rec = {'N': N, 'E': E, 'avg_out_degree': config.avg_out_degree, 'gamma': config.gamma, 'time_nominal_median': float(np.nanmedian(times_nominal)), 'time_nominal_min': float(np.nanmin(times_nominal)), 'time_nominal_max': float(np.nanmax(times_nominal)), 'time_nplus1_median': float(np.nanmedian(times_n1)), 'time_nplus1_min': float(np.nanmin(times_n1)), 'time_nplus1_max': float(np.nanmax(times_n1)), 'time_cplex_median': float(np.nanmedian(times_cplex)), 'time_cplex_min': float(np.nanmin(times_cplex)), 'time_cplex_max': float(np.nanmax(times_cplex))}
        for k in extra_counts:
            rec[f'time_nplus1_k{k}_median'] = float(np.nanmedian(extra_times[k]))
        records.append(rec)
    return pd.DataFrame.from_records(records)

def main():
    cfg = BenchConfig(num_nodes_list=[50, 400, 750, 1000, 2000], avg_out_degree=3, repeats=3, gamma=5.0)
    df = benchmark(cfg)
    out_csv = 'visual/benchmark_runtime_results.csv'
    df.to_csv(out_csv, index=False)
    print(df)
    print(f'Wrote: {out_csv}') 
    x = df['E'].values
    (fig1, ax1) = plt.subplots(figsize=(7, 4))
    if 'time_nplus1_median' in df:
        ax1.plot(x, df['time_nplus1_median'].values, marker='o', label='n+1 (d=5)')
    if 'time_cplex_median' in df:
        ax1.plot(x, df['time_cplex_median'].values, marker='s', label='CPLEX')
    for (k, marker) in zip([5, 50, 200, 500], ['^', 'v', 'D', 'P']):
        col = f'time_nplus1_k{k}_median'
        if col in df:
            ax1.plot(x, df[col].values, marker=marker, label=f'n+1 (d={k})')
    ax1.set_xlabel('Edges E')
    ax1.set_ylabel('Runtime (s)')
    ax1.set_title('Runtime: n+1 vs CPLEX (varying number of d values)')
    n1 = df['time_nplus1_median'].replace(0, np.nan).median() if 'time_nplus1_median' in df else np.nan
    cx = df['time_cplex_median'].replace(0, np.nan).median() if 'time_cplex_median' in df else np.nan
    if (isinstance(n1, (int, float)) and isinstance(cx, (int, float)) and not math.isnan(n1) and not math.isnan(cx) and max(n1, cx) / max(min(n1, cx), 1e-12) > 8):
        ax1.set_yscale('log')
        ax1.set_ylabel('Runtime (s, log scale)')
    ax1.grid(True, which='both', alpha=0.3)
    ax1.legend()
    out_png1 = 'visual/benchmark_runtime_nplus1_vs_cplex.png'
    fig1.tight_layout()
    fig1.savefig(out_png1, dpi=150)
    print(f'Wrote: {out_png1}')
    (fig2, ax2) = plt.subplots(figsize=(7, 4))
    if 'time_cplex_median' in df:
        ax2.plot(x, df['time_cplex_median'].values, marker='s', label='CPLEX (median)')
    if 'time_nominal_median' in df:
        ax2.plot(x, df['time_nominal_median'].values, marker='^', label='Nominal Dijkstra (median)')
    ax2.set_xlabel('Edges E')
    ax2.set_ylabel('Runtime (s)')
    ax2.set_title('Runtime: CPLEX vs Nominal Dijkstra')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    out_png2 = 'visual/benchmark_runtime_cplex_vs_nominal.png'
    fig2.tight_layout()
    fig2.savefig(out_png2, dpi=150)
    print(f'Wrote: {out_png2}')
if __name__ == '__main__':
    main()
