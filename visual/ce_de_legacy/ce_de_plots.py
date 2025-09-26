from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import sys
from pathlib import Path
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Data.data_preperation import Data_Preparator
from Data.dataset_creation import DataSetCreator
from features import speeds_to_times
logger = logging.getLogger(__name__)
plt.style.use('seaborn-v0_8-whitegrid')

def friendly_time_group_label(raw: str) -> str:
    return DataSetCreator().friendly_label(raw)

def _build_time_group_mask(times_all: pd.DataFrame, dsc: DataSetCreator, group: str) -> pd.Series:
    return dsc.mask(times_all, group)

def _find_scenario_time_group(times_all: pd.DataFrame, scenario_idx: int, dsc: DataSetCreator) -> str:
    return dsc.find_group_for_scenario(times_all, scenario_idx)

def compute_ce_de_sets(times_all: pd.DataFrame, scenario_idx: int) -> Dict[str, Tuple[pd.Series, pd.Series]]:
    out: Dict[str, Tuple[pd.Series, pd.Series]] = {}
    edge_cols = times_all.columns[:-9]
    dsc = DataSetCreator()
    grp = _find_scenario_time_group(times_all, scenario_idx, dsc)
    ts_val = pd.to_datetime(times_all.iloc[int(scenario_idx)]['timestamp'])
    logger.info('Scenario %s: time-group=%s, timestamp=%s', str(int(scenario_idx)), grp, str(ts_val))
    tg_mask = _build_time_group_mask(times_all, dsc, grp)
    if not tg_mask.any():
        logger.warning("Scenario time-group '%s' is empty; falling back to ALL for tg subset.", grp)
        subset_tg = times_all
    else:
        subset_tg = times_all.loc[tg_mask]
    c_tg = subset_tg.loc[:, edge_cols].mean(axis=0)
    q95_tg = subset_tg.loc[:, edge_cols].quantile(0.95, axis=0)
    d_tg = (q95_tg - c_tg).clip(lower=0.0)
    tg_key = f'tg_{grp}'
    out[tg_key] = (c_tg, d_tg)
    return out

def _ensure_outdir(outdir: str | None) -> str | None:
    if not outdir:
        return None
    os.makedirs(outdir, exist_ok=True)
    return outdir

def _boxplot_pretty(ax: plt.Axes, data: List[np.ndarray], labels: List[str], *, xlabel: str, ylabel: str, title: str, vertical: bool=True) -> None:
    bp = ax.boxplot(data, vert=vertical, tick_labels=labels, notch=True, showmeans=True, showfliers=False, patch_artist=True, meanprops={'marker': 'D', 'markerfacecolor': 'white', 'markeredgecolor': '#333333', 'markersize': 5}, whiskerprops={'color': '#555555', 'linewidth': 1.25}, capprops={'color': '#555555', 'linewidth': 1.25}, medianprops={'color': '#D62728', 'linewidth': 1.6}, boxprops={'linewidth': 1.0, 'edgecolor': '#666666'})
    import itertools
    cmap = plt.get_cmap('tab10')
    colors = [cmap(i % 10) for i in range(len(labels))]
    for (box, color) in itertools.zip_longest(bp['boxes'], colors, fillvalue=colors[-1]):
        box.set_facecolor(color)
        box.set_alpha(0.55)
    if vertical:
        ax.grid(True, axis='y', linestyle=':', linewidth=0.8)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
    else:
        ax.grid(True, axis='x', linestyle=':', linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.invert_yaxis()
    ax.set_title(title)
    ax.tick_params(axis='y', labelsize=9)

def plot_boxplots(sets: Dict[str, Tuple[pd.Series, pd.Series]], *, outdir: str | None=None, show: bool=False, fmt: str='png', scenario_idx: Optional[int]=None, time_group_label: Optional[str]=None, scenario_timestamp: Optional[str]=None) -> None:
    outdir = _ensure_outdir(outdir)
    tg_key = next((k for k in sets.keys() if k.startswith('tg_')), None)
    if not tg_key:
        logger.warning('No time-group subset found to plot.')
        return
    ce_data = [sets[tg_key][0].dropna().to_numpy(dtype=float)]
    de_data = [sets[tg_key][1].dropna().to_numpy(dtype=float)]
    ced_data = [(sets[tg_key][0] + sets[tg_key][1]).dropna().to_numpy(dtype=float)]
    labels_friendly = ['Time-based']
    height = 8.0
    (fig, axes) = plt.subplots(nrows=3, ncols=1, figsize=(10.5, height), sharex=False)
    _boxplot_pretty(axes[0], ce_data, labels_friendly, xlabel='', ylabel='$c_e$ (minutes)', title='Distribution of mean travel times $c_e$ (time-group)', vertical=True)
    _boxplot_pretty(axes[1], de_data, labels_friendly, xlabel='', ylabel='$d_e$ (minutes)', title='Distribution of deviations $d_e$ (95th percentile − mean) (time-group)', vertical=True)
    _boxplot_pretty(axes[2], ced_data, labels_friendly, xlabel='', ylabel='$c_e + d_e$ (minutes)', title='Distribution of conservative edge travel time $c_e + d_e$ (time-group)', vertical=True)
    x_parts: List[str] = ['c_e + d_e (minutes)']
    if scenario_idx is not None:
        desc_parts: List[str] = [f'Scenario {int(scenario_idx)}']
        if time_group_label:
            desc_parts.append(friendly_time_group_label(time_group_label))
        if scenario_timestamp:
            desc_parts.append(str(scenario_timestamp))
        x_parts.append(' \x7f '.join(desc_parts))
    fig.supxlabel('c_e + d_e (minutes)')
    title_parts: List[str] = []
    if scenario_idx is not None:
        title_parts.append(f'Scenario {int(scenario_idx)}')
    if time_group_label:
        title_parts.append(friendly_time_group_label(time_group_label))
    if scenario_timestamp:
        title_parts.append(str(scenario_timestamp))
    if title_parts:
        fig.suptitle(' • '.join(title_parts))
        fig.tight_layout(h_pad=1.2, rect=[0, 0, 1, 0.965])
    else:
        fig.tight_layout(h_pad=1.2)
    if outdir:
        base = 'ce_de_combined'
        suffix_parts: List[str] = []
        if scenario_idx is not None:
            suffix_parts.append(f's{int(scenario_idx)}')
        if time_group_label:
            safe_tg = ''.join((ch if ch.isalnum() or ch in ['-', '_'] else '-' for ch in time_group_label))
            suffix_parts.append(f'tg-{safe_tg}')
        suffix = '_' + '_'.join(suffix_parts) if suffix_parts else ''
        fig.savefig(os.path.join(outdir, f'{base}{suffix}.{fmt}'), dpi=200)
    if show:
        plt.show()
    plt.close(fig)

def _sample_scenarios_for_group(times_all: pd.DataFrame, group_key: str, *, n_samples: int, seed: Optional[int]=None) -> List[int]:
    dsc = DataSetCreator()
    mask = _build_time_group_mask(times_all, dsc, group_key)
    idxs = np.where(mask.to_numpy())[0]
    if len(idxs) == 0:
        return []
    if n_samples is None or n_samples <= 0 or n_samples >= len(idxs):
        return [int(i) for i in idxs.tolist()]
    n = int(min(n_samples, len(idxs)))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(idxs, size=n, replace=False)
    return [int(i) for i in chosen]

def compare_subsets_over_group(times_all: pd.DataFrame, group_key: str, *, n_samples: int, outdir: Optional[str]=None, show: bool=False, fmt: str='png', seed: Optional[int]=None) -> None:
    outdir = _ensure_outdir(outdir)
    scen_idxs = _sample_scenarios_for_group(times_all, group_key, n_samples=n_samples, seed=seed)
    if not scen_idxs:
        logger.warning("No scenarios found for group '%s'", group_key)
        return
    ce_tg_vals: List[float] = []
    de_tg_vals: List[float] = []
    for sidx in scen_idxs:
        sets = compute_ce_de_sets(times_all, scenario_idx=int(sidx))
        key_tg = next((k for k in sets.keys() if k.startswith('tg_')), None)
        if key_tg:
            (c_tg, d_tg) = sets[key_tg]
            ce_tg_vals.extend(c_tg.dropna().to_numpy(dtype=float))
            de_tg_vals.extend(d_tg.dropna().to_numpy(dtype=float))
    ce_data = [np.asarray(ce_tg_vals, dtype=float)]
    de_data = [np.asarray(de_tg_vals, dtype=float)]
    labels = ['Time based scenarios']
    (fig, axes) = plt.subplots(nrows=2, ncols=1, figsize=(11.5, 7.2), sharex=True)
    y_ce_label = 'Per-edge mean travel time $c_e$ (minutes)'
    y_de_label = 'Per-edge mean deviation $d_e$ (minutes)'
    _boxplot_pretty(axes[0], ce_data, labels, xlabel='', ylabel=y_ce_label, title='', vertical=True)
    _boxplot_pretty(axes[1], de_data, labels, xlabel='', ylabel=y_de_label, title='', vertical=True)
    positions = np.arange(1, len(labels) + 1)
    for ax in axes:
        ax.set_xticks(positions, labels)
    axes[0].tick_params(axis='x', labelbottom=True)
    axes[1].tick_params(axis='x', labelbottom=True)
    group_title = friendly_time_group_label(group_key)
    group_title = group_title.replace('—', '---').replace('–', '--')
    fig_title = 'Distribution of per-edge mean travel time $c_e$ and deviation $d_e$ over n = ' + str(len(scen_idxs)) + ' sampled scenarios for time group ' + group_title
    fig.suptitle(fig_title)
    fig.tight_layout(h_pad=1.2, rect=[0, 0, 1, 0.96])
    if outdir:

        def _stats(arr: np.ndarray) -> dict:
            arr = np.asarray(arr, dtype=float)
            arr = arr[~np.isnan(arr)]
            if arr.size == 0:
                return {'n_values': 0, 'median': np.nan, 'q1': np.nan, 'q3': np.nan, 'iqr': np.nan}
            q1 = np.percentile(arr, 25)
            med = np.median(arr)
            q3 = np.percentile(arr, 75)
            return {'n_values': int(arr.size), 'median': float(med), 'q1': float(q1), 'q3': float(q3), 'iqr': float(q3 - q1)}
        rows: List[dict] = []
        for (metric_name, arr) in [('c_e', ce_data[0]), ('d_e', de_data[0])]:
            s = _stats(arr)
            rows.append({'group_key': group_key, 'group_label': friendly_time_group_label(group_key), 'metric': metric_name, 'n_scenarios': int(len(scen_idxs)), **s})
        df_summary = pd.DataFrame(rows)
        safe_group = ''.join((ch if ch.isalnum() or ch in ['-', '_'] else '-' for ch in group_key))
        csv_path = os.path.join(outdir, f'group_compare_{safe_group}_summary_n{len(scen_idxs)}.csv')
        df_summary.to_csv(csv_path, index=False)
        logger.info('Wrote group summary CSV: %s', csv_path)
    if outdir:
        safe_group = ''.join((ch if ch.isalnum() or ch in ['-', '_'] else '-' for ch in group_key))
        fig.savefig(os.path.join(outdir, f'group_compare_{safe_group}_n{len(scen_idxs)}.{fmt}'), dpi=200)
    if show:
        plt.show()
    plt.close(fig)

def main():
    import argparse
    ap = argparse.ArgumentParser(description='Compute and plot c_e, d_e for time-groups or a single scenario (time-group only)')
    ap.add_argument('--data_all', required=True)
    ap.add_argument('--graph_all', required=True)
    ap.add_argument('--scenario', type=int, default=None)
    ap.add_argument('--groups', nargs='+', default=None, help="Time-group keys to compare. Use 'all' to run for all configured groups.")
    ap.add_argument('--n_samples', type=int, default=200, help='use 0 to include ALL scenarios in the group')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--show', action='store_true')
    ap.add_argument('--format', default='png', choices=['png', 'pdf', 'svg'])
    args = ap.parse_args()
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    dp = Data_Preparator()
    data_all = dp.get_cleaned_data_all_df(args.data_all)
    graph_all = dp.get_cleaned_graph_df(args.graph_all, data_all)
    times_all = speeds_to_times(data_all, graph_all)
    if args.groups:
        if len(args.groups) == 1 and str(args.groups[0]).lower() in {'all', '*'}:
            dsc = DataSetCreator()
            groups_to_run = dsc.group_keys()
        else:
            groups_to_run = [str(g) for g in args.groups]
        for g in groups_to_run:
            compare_subsets_over_group(times_all, group_key=str(g), n_samples=int(args.n_samples), outdir=args.outdir, show=args.show, fmt=args.format, seed=args.seed)
    else:
        if args.scenario is None:
            raise SystemExit('Please provide either --scenario or --groups.')
        sets = compute_ce_de_sets(times_all, scenario_idx=args.scenario)
        tg_keys = [k for k in sets.keys() if k.startswith('tg_')]
        tg_label = tg_keys[0][3:] if tg_keys else None
        ts_val = pd.to_datetime(times_all.iloc[int(args.scenario)]['timestamp'])
        plot_boxplots(sets, outdir=args.outdir, show=args.show, fmt=args.format, scenario_idx=int(args.scenario), time_group_label=tg_label, scenario_timestamp=str(ts_val) if ts_val is not None else None)
if __name__ == '__main__':
    main()
