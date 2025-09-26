from __future__ import annotations
import argparse

def get_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='Compare Graph vs. CPLEX on the same scenario')
    ap.add_argument('--data_all', required=True)
    ap.add_argument('--graph_all', required=True)
    ap.add_argument('--scenario', type=int, required=True)
    ap.add_argument('--start', type=int, default=94)
    ap.add_argument('--goal', type=int, default=162)
    ap.add_argument('--k', type=int, default=50)
    ap.add_argument('--gamma', type=float, default=5.0)
    ap.add_argument('--graph_method', choices=['astar', 'dijkstra'], default='astar')
    ap.add_argument('--graph_costs', choices=['nominal', 'upper_bound', 'robust'], default='nominal', help='upper_bound legacy: robust: n+1')
    ap.add_argument('--plot', help="File path to save the figure, or 'show' to display.", default=None)
    ap.add_argument('--plot_historic', action='store_true', help='Overlay historic route if available.')
    ap.add_argument('--skip_cplex', action='store_true', help='Skip CPLEX MILP (useful on Python 3.13 or CPLEX not installed).')
    ap.add_argument('--cleaning-summary', default=None, help='Optional path to write the (constant) cleaning summary JSON once and exit.')
    ap.add_argument('--jsonl', default=None)
    ap.add_argument('--log-file', default=None)
    return ap
