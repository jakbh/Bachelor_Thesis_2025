from __future__ import annotations
from typing import Dict, List, Optional
import math
import copy
import json
from time import perf_counter
import logging
import pandas as pd
from Data.data_preperation import Data_Preparator
from Data.dataset_creation import DataSetCreator
from pipeline_utils import path_cost_minutes, edge_jaccard
from graph_helpers import build_graph_with_weights
from solver import solve_graph, solve_cplex_robust, solve_nplus1_graph
from features import speeds_to_times, compute_c_d, k_nearest_indices
from visualize import render_run_plot
from diagnostics import build_cleaning_summary, write_json
from common.logging_utils import Timer, setup_logging
from cli import get_argparser
from common.io_utils import append_jsonl, resolve_output_path
try:
    from docplex.mp.model import Model as CpxModel
except Exception:
    CpxModel = None
logger = logging.getLogger(__name__)

def run_instance(path_data_all: str, path_graph_all: str, scenario_idx: int, start: int=94, goal: int=162, k_similar: int=50, gamma: int=5, graph_method: str='astar', graph_costs: str='nominal', skip_cplex: bool=False) -> Dict[str, Dict]:
    logger.info('run_instance start', extra={'phase': 'start', 'scenario': int(scenario_idx), 'start': int(start), 'goal': int(goal), 'k': int(k_similar), 'gamma': float(gamma), 'graph_method': str(graph_method), 'graph_costs': str(graph_costs), 'skip_cplex': bool(skip_cplex)})
    prep_t0 = perf_counter()
    dp = Data_Preparator()
    with Timer('data_preparation', extra={'phase': 'prep'}):
        data_all = dp.get_cleaned_data_all_df(path_data_all)
        graph_all = dp.get_cleaned_graph_df(path_graph_all, data_all)
    with Timer('speeds_to_times', extra={'phase': 'prep'}):
        times_all = speeds_to_times(data_all, graph_all)
    dsc = DataSetCreator()
    tg_key = dsc.find_group_for_scenario(times_all, scenario_idx)
    mask = dsc.mask(times_all, tg_key)
    if isinstance(mask, pd.Series):
        logger.info('scenario-derived time_group mask applied', extra={'phase': 'prep', 'scenario_time_group': str(tg_key), 'mask_true': int(mask.sum()), 'mask_len': int(mask.shape[0])})
    if k_similar and k_similar > 0:
        with Timer('select_knn', extra={'phase': 'prep', 'k': int(k_similar)}):
            idxs = k_nearest_indices(times_all, scenario_idx, k_similar, mask=mask)
            subset = times_all.iloc[idxs]
    else:
        subset = times_all
    with Timer('compute_c_d', extra={'phase': 'prep'}):
        (c_e, d_e) = compute_c_d(subset)
    prep_runtime = perf_counter() - prep_t0
    with Timer('build_graph_with_weights', extra={'phase': 'graph'}):
        G_nom = build_graph_with_weights(times_all, graph_all)
    results: Dict[str, Dict] = {}
    results['prep_runtime'] = prep_runtime
    graph_t0 = perf_counter()
    #upper_bound legacy
    if graph_costs == 'upper_bound':
        with Timer('graph_prepare_upper_bound', extra={'phase': 'graph'}):
            G = copy.deepcopy(G_nom)
            for (_, _, d) in G.edges(data=True):
                eid = int(d['name'])
                d['weight'] = float(c_e.get(eid, math.nan) + d_e.get(eid, 0.0))
        with Timer('graph_solve_upper_bound', extra={'phase': 'graph', 'method': graph_method}):
            (g_path, g_cost) = solve_graph(G, start, goal, scenario_idx, method=graph_method)
        graph_runtime = perf_counter() - graph_t0
        results['graph'] = {'method': graph_method, 'costs': 'upper_bound(c+d)', 'path': g_path, 'total_minutes': g_cost, 'runtime_seconds': graph_runtime}
    elif graph_costs == 'robust':
        spm = 'astar' if graph_method.endswith('astar') else 'dijkstra'
        with Timer('graph_solve_robust_nplus1', extra={'phase': 'graph', 'method': spm, 'gamma': float(gamma)}):
            (n1_path, n1_val, n1_pi) = solve_nplus1_graph(graph_all, c_e, d_e, start, goal, float(gamma), sp_method=spm)
        graph_runtime = perf_counter() - graph_t0
        results['graph'] = {'method': spm, 'costs': 'robust(n+1)', 'pi': n1_pi, 'path': n1_path, 'total_minutes': n1_val, 'runtime_seconds': graph_runtime, 'pi_candidates_evaluated': int(1 + d_e.nunique())}
    else:
        with Timer('graph_solve_nominal', extra={'phase': 'graph', 'method': graph_method}):
            (g_path, g_cost) = solve_graph(G_nom, start, goal, scenario_idx, method=graph_method)
        graph_runtime = perf_counter() - graph_t0
        results['graph'] = {'method': graph_method, 'costs': 'nominal', 'path': g_path, 'total_minutes': g_cost, 'runtime_seconds': graph_runtime}
    if skip_cplex or CpxModel is None:
        reason = 'skip flag' if skip_cplex else 'docplex/cplex not available'
        results['cplex'] = {'skipped': True, 'reason': reason}
        logger.info('cplex skipped', extra={'phase': 'cplex', 'reason': reason})
    else:
        cplex_t0 = perf_counter()
        with Timer('cplex_solve_robust', extra={'phase': 'cplex', 'gamma': float(gamma)}):
            (cplex_path, cplex_total, cplex_nom, cplex_surch) = solve_cplex_robust(graph_all, c_e, d_e, start, goal, float(gamma))
        cplex_runtime = perf_counter() - cplex_t0
        results['cplex'] = {'gamma': float(gamma), 'path': cplex_path, 'total_minutes': cplex_total, 'nominal_minutes': cplex_nom, 'robust_surcharge_minutes': cplex_surch, 'runtime_seconds': cplex_runtime}
    scenario_c = times_all.iloc[scenario_idx, :-9].astype(float)
    scenario_c.index = scenario_c.index.astype(int)
    c_e.index = c_e.index.astype(int)
    d_e.index = d_e.index.astype(int)
    g_path = results['graph']['path']
    c_path = results['cplex']['path']
    eval_block = {'graph_path_minutes_on_knn_mean': path_cost_minutes(g_path, c_e, graph_all), 'graph_path_minutes_on_scenario': path_cost_minutes(g_path, scenario_c, graph_all), 'cplex_path_minutes_on_knn_mean': path_cost_minutes(c_path, c_e, graph_all), 'cplex_path_minutes_on_scenario': path_cost_minutes(c_path, scenario_c, graph_all), 'edge_jaccard_overlap': edge_jaccard(g_path, c_path, graph_all)}
    results['evaluation'] = eval_block
    logger.info('run_instance done', extra={'phase': 'done', 'graph_minutes': float(results.get('graph', {}).get('total_minutes', float('nan'))), 'cplex_minutes': float(results.get('cplex', {}).get('total_minutes', float('nan'))) if not results.get('cplex', {}).get('skipped', False) else None})
    return results
if __name__ == '__main__':
    ap = get_argparser()
    args = ap.parse_args()
    setup_logging(args.log_file)
    logger.info('CLI arguments parsed', extra={'phase': 'cli'})
    if args.cleaning_summary:
        dp = Data_Preparator()
        data_all = dp.get_cleaned_data_all_df(args.data_all)
        graph_all = dp.get_cleaned_graph_df(args.graph_all, data_all)
        summary = build_cleaning_summary(data_all, graph_all, dp.diagnostics)
        out_path = resolve_output_path(args.cleaning_summary, default_filename='cleaning_summary.json')
        final_path = write_json(summary, out_path)
        logger.info('wrote cleaning summary', extra={'phase': 'cli', 'path': final_path})
        print(json.dumps(summary, indent=2))
        raise SystemExit(0)
    res = run_instance(path_data_all=args.data_all, path_graph_all=args.graph_all, scenario_idx=args.scenario, start=args.start, goal=args.goal, k_similar=args.k, gamma=args.gamma, graph_method=args.graph_method, graph_costs=args.graph_costs, skip_cplex=args.skip_cplex)
    print(json.dumps(res, indent=2))
    if args.jsonl:
        written = append_jsonl(res, args.jsonl)
        logger.info('appended results to JSONL', extra={'phase': 'cli', 'jsonl': written})
    if args.plot:
        render_run_plot(res=res, data_all_path=args.data_all, graph_all_path=args.graph_all, scenario=args.scenario, start=args.start, goal=args.goal, plot=args.plot, plot_historic=args.plot_historic)
