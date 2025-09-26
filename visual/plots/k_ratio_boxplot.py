from __future__ import annotations
"Create a single figure with one boxplot per k (k-NN subset size) showing the\ndistribution of robust path overhead as a percentage: 100 * (ratio - 1), where\nratio = robust_minutes_on_test / fastest_minutes_on_test.\n\nExpected input file pattern (produced by k sweeps in batch_robust_paths):\n  robust_paths_group_all_k_<k>_gamma_<gamma>.csv\n\nThe file(s) must contain rows with record_type == 'eval' and a 'ratio' column.\n\nUsage examples:\n  python visual/k_ratio_boxplot.py --dir visual --gamma 20 --show\n  python visual/k_ratio_boxplot.py --dir visual --gamma 20 --ks 10,20,30,50,75,100       --outfile visual/k_overhead_boxplot_gamma20.png\n\nIf --ks is omitted the script auto-detects all matching k files for the (single) gamma.\nIf --gamma is omitted and multiple gammas are found among the files, an error is raised.\n"
import argparse
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8-whitegrid')
_FILE_RE = re.compile('robust_paths_group_all_k_(\\d+)_gamma_([0-9]+(?:\\.[0-9]+)?)\\.csv$')

def _scan_files(dir_path: Path) -> Dict[int, Tuple[float, Path]]:
    mapping: Dict[int, Tuple[float, Path]] = {}
    for f in dir_path.glob('robust_paths_group_all_k_*_gamma_*.csv'):
        m = _FILE_RE.match(f.name)
        if not m:
            continue
        k_val = int(m.group(1))
        gamma_val = float(m.group(2))
        mapping[k_val] = (gamma_val, f)
    return mapping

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
    bp = ax.boxplot(data, vert=True, tick_labels=labels, notch=True, showmeans=False, showfliers=False, patch_artist=True, whiskerprops={'color': '#555555', 'linewidth': 1.25}, capprops={'color': '#555555', 'linewidth': 1.25}, medianprops={'color': '#D62728', 'linewidth': 1.6}, boxprops={'linewidth': 1.0, 'edgecolor': '#666666'})
    cmap = plt.get_cmap('tab10')
    for (i, box) in enumerate(bp['boxes']):
        box.set_facecolor(cmap(i % 10))
        box.set_alpha(0.55)
    ax.grid(True, axis='y', linestyle=':', linewidth=0.8)
    ax.set_ylabel('Relative increase(%)')
    ax.set_xlabel('k (k-NN subset size)')

def build_k_overhead_boxplot(dir_path: Path, ks: List[int] | None, gamma: float | None, outfile: Path | None, show: bool, summary_csv: Path | None=None) -> Path | None:
    mapping = _scan_files(dir_path)
    if not mapping:
        raise SystemExit(f'No matching k/gamma CSV files found in {dir_path}')
    gammas_in_files = {g for (_k, (g, _p)) in mapping.items()}
    if gamma is None:
        if len(gammas_in_files) == 1:
            gamma = next(iter(gammas_in_files))
        else:
            raise SystemExit(f'Multiple gammas found {sorted(gammas_in_files)}; please specify --gamma')
    else:
        mapping = {k: (g, p) for (k, (g, p)) in mapping.items() if abs(g - gamma) < 1e-09}
        if not mapping:
            raise SystemExit(f'No files found for gamma={gamma}')
    if ks is None:
        k_list = sorted(mapping.keys())
    else:
        k_list = [k for k in ks if k in mapping]
        missing = [k for k in ks if k not in mapping]
        if missing:
            print(f'[warn] Missing k files for: {missing}')
    data: List[np.ndarray] = []
    labels: List[str] = []
    stats_rows: List[dict] = []
    for k_val in k_list:
        (g_val, path) = mapping[k_val]
        arr = _load_overheads(path)
        data.append(arr)
        labels.append(str(k_val))
        finite = arr[np.isfinite(arr)]
        if finite.size:
            q1 = np.percentile(finite, 25)
            med = np.median(finite)
            q3 = np.percentile(finite, 75)
            stats_rows.append({'gamma': g_val, 'k': k_val, 'n': int(finite.size), 'median': float(med), 'q1': float(q1), 'q3': float(q3), 'iqr': float(q3 - q1)})
        else:
            stats_rows.append({'gamma': g_val, 'k': k_val, 'n': 0, 'median': float('nan'), 'q1': float('nan'), 'q3': float('nan'), 'iqr': float('nan')})
    fig_width = max(8.5, 0.6 * len(labels) + 2.0)
    fig_height = 6.0
    (fig, ax) = plt.subplots(figsize=(fig_width, fig_height))
    _boxplot(ax, data, labels)
    ax.set_title(f'Distribution of relative time increase (%)')
    for (i, arr) in enumerate(data, start=1):
        finite = arr[np.isfinite(arr)]
        if finite.size:
            med = np.median(finite)
            ax.text(i, med, f'{med:.1f}%', ha='center', va='bottom', fontsize=8, color='#222222')
    fig.tight_layout()
    if outfile:
        outfile.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outfile, dpi=180)
        print(f'[output] Saved figure: {outfile}')
    if summary_csv:
        pd.DataFrame(stats_rows).to_csv(summary_csv, index=False)
        print(f'[output] Saved summary CSV: {summary_csv}')
    if show:
        plt.show()
    plt.close(fig)
    return outfile

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Boxplot of robust overhead (%) per k from robust_paths k-sweep CSVs')
    ap.add_argument('--dir', default='visual', help='Directory containing robust_paths_group_all_k_<k>_gamma_<gamma>.csv files')
    ap.add_argument('--ks', default=None, help='Comma-separated list of k values (default: auto-detect all)')
    ap.add_argument('--gamma', type=float, default=None, help='Gamma value')
    ap.add_argument('--outfile', default='visual/k_overhead_boxplot.png')
    ap.add_argument('--summary-csv', default=None)
    ap.add_argument('--show', action='store_true')
    return ap.parse_args()

def main() -> None:
    args = parse_args()
    if args.ks:
        ks = [int(x.strip()) for x in args.ks.replace(';', ',').split(',') if x.strip()]
    else:
        ks = None
    outfile = Path(args.outfile) if args.outfile else None
    summary_csv = Path(args.summary_csv) if args.summary_csv else None
    build_k_overhead_boxplot(Path(args.dir), ks=ks, gamma=args.gamma, outfile=outfile, show=args.show, summary_csv=summary_csv)
if __name__ == '__main__':
    main()
