from __future__ import annotations
"Create a single figure with one boxplot per Γ (gamma) showing the distribution\nof robust path overhead as a percentage: 100 * (ratio - 1), where\nratio = robust_minutes_on_test / fastest_minutes_on_test.\n\nInput files: robust_paths_group_all_gamma_<gamma>.csv (produced by batch runs),\nexpected to contain rows with record_type == 'eval'.\n\nUsage (examples):\n  python visual/gamma_ratio_boxplot.py --dir visual --show\n  python visual/gamma_ratio_boxplot.py --dir visual --gammas 5,10,15,20,25,30,35,40 --outfile visual/gamma_overhead_boxplot.png\n\nIf --gammas is omitted the script auto-detects all matching files and sorts them numerically.\n"
import argparse
import re
from pathlib import Path
from typing import Dict, List, Sequence
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8-whitegrid')

def _detect_gamma_from_filename(p: Path) -> int | None:
    m = re.search('gamma_(\\d+)(?:\\.\\w+)?$', p.name)
    if m:
        return int(m.group(1))
    return None

def _load_overheads(csv_path: Path) -> np.ndarray:
    df = pd.read_csv(csv_path)
    if 'record_type' not in df.columns or 'ratio' not in df.columns:
        return np.asarray([], dtype=float)
    eval_df = df[df['record_type'] == 'eval']
    ratios = pd.to_numeric(eval_df['ratio'], errors='coerce')
    ratios = ratios[np.isfinite(ratios.to_numpy())]
    overhead = (ratios - 1.0) * 100.0
    return overhead.to_numpy(dtype=float)

def _boxplot(ax: plt.Axes, data: List[np.ndarray], labels: Sequence[str]) -> None:
    bp = ax.boxplot(data, vert=True, tick_labels=labels, notch=True, showmeans=True, showfliers=False, patch_artist=True, meanprops={'marker': 'D', 'markerfacecolor': 'white', 'markeredgecolor': '#333333', 'markersize': 5}, whiskerprops={'color': '#555555', 'linewidth': 1.25}, capprops={'color': '#555555', 'linewidth': 1.25}, medianprops={'color': '#D62728', 'linewidth': 1.6}, boxprops={'linewidth': 1.0, 'edgecolor': '#666666'})
    cmap = plt.get_cmap('tab10')
    for (i, box) in enumerate(bp['boxes']):
        box.set_facecolor(cmap(i % 10))
        box.set_alpha(0.55)
    ax.grid(True, axis='y', linestyle=':', linewidth=0.8)
    ax.set_ylabel('Relative increase (%)')
    ax.set_xlabel('Gamma (Γ)')

def build_gamma_overhead_boxplot(dir_path: Path, gammas: List[int] | None, outfile: Path | None, show: bool) -> Path | None:
    all_files = list(dir_path.glob('robust_paths_group_all_gamma_*.csv'))
    file_map: Dict[int, Path] = {}
    for f in all_files:
        g = _detect_gamma_from_filename(f)
        if g is not None:
            file_map[g] = f
    if not file_map:
        raise SystemExit(f'No matching gamma CSV files found in {dir_path}')
    if gammas is None:
        gamma_list = sorted(file_map.keys())
    else:
        gamma_list = [g for g in gammas if g in file_map]
        missing = [g for g in gammas if g not in file_map]
        if missing:
            print(f'[warn] Missing gamma files for: {missing}')
    data: List[np.ndarray] = []
    labels: List[str] = []
    for g in gamma_list:
        arr = _load_overheads(file_map[g])
        if arr.size == 0:
            print(f'[warn] No eval ratio data for gamma {g} in {file_map[g].name}')
        data.append(arr)
        labels.append(str(g))
    fig_width = max(8.5, 0.6 * len(labels) + 2.0)
    fig_height = 6.0
    (fig, ax) = plt.subplots(figsize=(fig_width, fig_height))
    _boxplot(ax, data, labels)
    ax.set_title('Distribution of robust path relative increase vs fastest path')
    for (i, arr) in enumerate(data, start=1):
        finite = arr[np.isfinite(arr)]
        if finite.size:
            med = np.median(finite)
            ax.text(i, med, f'{med:.1f}%', ha='center', va='bottom', fontsize=8, color='#222222')
    fig.tight_layout()
    if outfile:
        outfile.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outfile, dpi=180)
        print(f'[output] Saved: {outfile}')
    if show:
        plt.show()
    plt.close(fig)
    return outfile

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Boxplot of robust overhead (%) per gamma from robust_paths CSVs')
    ap.add_argument('--dir', default='visual', help='Directory containing robust_paths_group_all_gamma_*.csv files')
    ap.add_argument('--gammas', default=None, help='Comma-separated list of gamma values (default: auto-detect all)')
    ap.add_argument('--outfile', default='visual/gamma_overhead_boxplot.png')
    ap.add_argument('--show', action='store_true')
    return ap.parse_args()

def main() -> None:
    args = parse_args()
    if args.gammas:
        gammas = [int(x.strip()) for x in args.gammas.replace(';', ',').split(',') if x.strip()]
    else:
        gammas = None
    outfile = Path(args.outfile) if args.outfile else None
    build_gamma_overhead_boxplot(Path(args.dir), gammas, outfile, show=args.show)
if __name__ == '__main__':
    main()
