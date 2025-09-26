from __future__ import annotations
import os
import sys
import logging
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from Data.data_preperation import Data_Preparator
from Data.dataset_creation import DataSetCreator
from features import speeds_to_times, compute_c_d
from solver import solve_cplex_robust
logger = logging.getLogger(__name__)
plt.style.use('seaborn-v0_8-whitegrid')

@dataclass
class SweepConfig:
    gammas: List[int]
    n_instances: int
    k_similar: int
    start: int
    goal: int
    seed: Optional[int]
    outdir: Optional[str]
    fmt: str
    show: bool

def _ensure_outdir(outdir: Optional[str]) -> Optional[str]:
    if not outdir:
        return None
    os.makedirs(outdir, exist_ok=True)
    return outdir

def _sample_scenarios(times_all: pd.DataFrame, n: int, seed: Optional[int]) -> List[int]:
    total = len(times_all)
    if n is None or n <= 0 or n >= total:
        return list(range(total))
    rng = np.random.default_rng(seed)
    return [int(i) for i in rng.choice(np.arange(total), size=int(n), replace=False)]

def _compute_subset_cd(times_all: pd.DataFrame, dsc: DataSetCreator, scenario_idx: int, k: int) -> Tuple[pd.Series, pd.Series]:
    tg_key = dsc.find_group_for_scenario(times_all, int(scenario_idx))
    mask = dsc.mask(times_all, tg_key)
    subset = times_all.loc[mask]
    (c_e, d_e) = compute_c_d(subset)
    c_e.index = c_e.index.astype(int)
    d_e.index = d_e.index.astype(int)
    return (c_e, d_e)

def run_gamma_sweep(data_all_path: str, graph_all_path: str, config: SweepConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    outdir = _ensure_outdir(config.outdir)
    dp = Data_Preparator()
    data_all = dp.get_cleaned_data_all_df(data_all_path)
    graph_all = dp.get_cleaned_graph_df(graph_all_path, data_all)
    times_all = speeds_to_times(data_all, graph_all)
    dsc = DataSetCreator()
    scen_list = _sample_scenarios(times_all, config.n_instances, config.seed)
    if len(scen_list) == 0:
        raise SystemExit('No scenarios to run (n_instances resulted in empty selection).')
    if outdir:
        scen_csv = os.path.join(outdir, 'gamma_sweep_scenarios.csv')
        pd.DataFrame({'scenario_idx': [int(s) for s in scen_list]}).to_csv(scen_csv, index=False)
        logger.info('Wrote %s', scen_csv)
    rows_points: List[Dict] = []
    for gamma in config.gammas:
        logger.info('Gamma sweep: Γ=%s with %d instances', str(gamma), len(scen_list))
        for sidx in scen_list:
            try:
                (c_e, d_e) = _compute_subset_cd(times_all, dsc, sidx, config.k_similar)
                (path, total, nominal, surcharge) = solve_cplex_robust(graph_all, c_e, d_e, config.start, config.goal, float(gamma))
                if nominal <= 0 or not np.isfinite(nominal):
                    rel_pct = np.nan
                else:
                    rel_pct = (total / nominal - 1.0) * 100.0
                rows_points.append({'gamma': int(gamma), 'scenario_idx': int(sidx), 'total_minutes': float(total), 'nominal_minutes': float(nominal), 'surcharge_minutes': float(surcharge), 'rel_increase_pct': float(rel_pct)})
            except Exception as e:
                logger.warning('Gamma=%s scenario=%s failed: %s', str(gamma), str(sidx), str(e))
                rows_points.append({'gamma': int(gamma), 'scenario_idx': int(sidx), 'total_minutes': np.nan, 'nominal_minutes': np.nan, 'surcharge_minutes': np.nan, 'rel_increase_pct': np.nan, 'error': str(e)})
    points_df = pd.DataFrame(rows_points)

    def _summ(arr: np.ndarray) -> Dict[str, float]:
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return {'n': 0, 'median': np.nan, 'q1': np.nan, 'q3': np.nan, 'iqr': np.nan}
        q1 = float(np.percentile(arr, 25))
        med = float(np.median(arr))
        q3 = float(np.percentile(arr, 75))
        return {'n': int(arr.size), 'median': med, 'q1': q1, 'q3': q3, 'iqr': q3 - q1}
    summaries: List[Dict] = []
    for (g, grp) in points_df.groupby('gamma'):
        s = _summ(grp['rel_increase_pct'].to_numpy())
        s.update({'gamma': int(g)})
        summaries.append(s)
    summary_df = pd.DataFrame(summaries).sort_values('gamma').reset_index(drop=True)
    if outdir:
        points_csv = os.path.join(outdir, 'gamma_sweep_points.csv')
        summary_csv = os.path.join(outdir, 'gamma_sweep_summary.csv')
        points_df.to_csv(points_csv, index=False)
        logger.info('Wrote %s', points_csv)
        summary_df.to_csv(summary_csv, index=False)
        logger.info('Wrote %s', summary_csv)
    return (points_df, summary_df)

def plot_gamma_summary(summary_df: pd.DataFrame, *, outdir: Optional[str], fmt: str, show: bool) -> Optional[str]:
    (fig, ax) = plt.subplots(figsize=(8.0, 4.8))
    x = summary_df['gamma'].to_numpy(dtype=float)
    y = summary_df['median'].to_numpy(dtype=float)
    q1 = summary_df.get('q1', pd.Series(np.nan, index=summary_df.index)).to_numpy(dtype=float)
    q3 = summary_df.get('q3', pd.Series(np.nan, index=summary_df.index)).to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    iqr_mask = mask & np.isfinite(q1) & np.isfinite(q3)
    if np.any(iqr_mask):
        ax.fill_between(x[iqr_mask], q1[iqr_mask], q3[iqr_mask], color='#1f77b4', alpha=0.2, label='IQR (Q1–Q3)')
    ax.plot(x[mask], y[mask], marker='o', lw=2.0, color='#1f77b4', label='Median')
    ax.set_xlabel('Robustness budget Γ')
    ax.set_ylabel('Relative increase (%)')
    ax.set_title('Robust cost increase vs Γ (Median and IQR)')
    ax.legend(loc='best')
    ax.grid(True, linestyle=':', linewidth=0.8)
    fig.tight_layout()
    out_path = None
    if outdir:
        out_path = os.path.join(outdir, f'gamma_sweep_median.{fmt}')
        fig.savefig(out_path, dpi=200)
        logger.info('Wrote plot %s', out_path)
    if show:
        plt.show()
    plt.close(fig)
    return out_path

def parse_gammas(s: Optional[str]) -> List[int]:
    if not s or s.strip().lower() in {'default', 'auto'}:
        return [0, 5, 10, 15, 20, 25, 30, 35, 40, 46]
    parts = [p.strip() for p in s.split(',') if p.strip()]
    vals: List[int] = []
    for p in parts:
        vals.append(int(float(p)))
    return sorted(set(vals))

def main():
    import argparse
    ap = argparse.ArgumentParser(description='Gamma sweep for robust shortest path (CPLEX)')
    ap.add_argument('--data_all', required=True)
    ap.add_argument('--graph_all', required=True)
    ap.add_argument('--gammas', default='default', help="Comma separated gammas or 'default' for 0,5,10,15,20,25,30,35,40,46")
    ap.add_argument('--n_instances', type=int, default=100, help='Number of scenarios to run per gamma (0 or negative = all)')
    ap.add_argument('--k', type=int, default=0, help='(ignored) k for kNN; the sweep always uses the time-based subset')
    ap.add_argument('--start', type=int, default=94)
    ap.add_argument('--goal', type=int, default=162)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--format', default='png', choices=['png', 'pdf', 'svg'])
    ap.add_argument('--show', action='store_true')
    args = ap.parse_args()
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    gammas = parse_gammas(args.gammas)
    cfg = SweepConfig(gammas=gammas, n_instances=int(args.n_instances), k_similar=int(args.k), start=int(args.start), goal=int(args.goal), seed=args.seed, outdir=args.outdir, fmt=args.format, show=args.show)
    (points_df, summary_df) = run_gamma_sweep(args.data_all, args.graph_all, cfg)
    plot_gamma_summary(summary_df, outdir=args.outdir, fmt=args.format, show=args.show)
if __name__ == '__main__':
    main()
