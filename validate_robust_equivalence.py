from __future__ import annotations

import argparse
import os
import random
import sys
from typing import List, Tuple

                                                   
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd

from Data.data_preperation import Data_Preparator
from pipeline import run_instance


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Validate N+1 vs CPLEX path equivalence across random scenarios and gammas.")
    ap.add_argument("--data-all", default="Data/data-all.csv")
    ap.add_argument("--graph", default="Data/graph.csv")
    ap.add_argument("--num-runs", type=int, default=100)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--gamma-min", type=int, default=1)
    ap.add_argument("--gamma-max", type=int, default=50)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--verbose", action="store_true", help="Print per-run results")
                                                                     
    return ap.parse_args()


def sample_scenarios(n: int, num_runs: int, rng: random.Random) -> List[int]:
    return [rng.randrange(0, n) for _ in range(num_runs)]


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

                                      
    dp = Data_Preparator()
    data_all = dp.get_cleaned_data_all_df(args.data_all)
    num_scenarios = int(len(data_all))

    scen_idxs = sample_scenarios(num_scenarios, args.num_runs, rng)

    all_equal = True
    matches = 0
    mismatches: List[Tuple[int, int]] = []                           

    for i, sc in enumerate(scen_idxs, start=1):
        gamma = rng.randint(int(args.gamma_min), int(args.gamma_max))
        res = run_instance(
            path_data_all=args.data_all,
            path_graph_all=args.graph,
            scenario_idx=int(sc),
            k_similar=int(args.k),
            gamma=float(gamma),
            graph_method="astar",
            graph_costs="robust",
            skip_cplex=False,
        )

        n1_path = list(res.get("graph", {}).get("path", []))
        cx_path = list(res.get("cplex", {}).get("path", []))
        equal = n1_path == cx_path
        matches += 1 if equal else 0
        if not equal:
            all_equal = False
            mismatches.append((i, sc))
        if args.verbose:
            print(f"run {i:03d}: scenario={sc}, gamma={gamma} -> equal={equal}")

    print(all_equal)
    print(f"summary: matches={matches}/{args.num_runs}, mismatches={args.num_runs - matches}")
    if mismatches:
        print("first 5 mismatches:", mismatches[:5])


if __name__ == "__main__":
    main()
