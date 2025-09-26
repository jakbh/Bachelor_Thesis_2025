from __future__ import annotations
'Create a figure with one boxplot per time-group showing distribution of\nrobust path overhead as percentage: 100 * (ratio - 1), where ratio = robust_minutes_on_test / fastest_minutes_on_test.\n\nExpected input files: robust_paths_group_<time_group>_gamma_<gamma>_time_group_eval.csv\nThese are produced by the --time-group-eval mode and contain rows with record_type == \'eval\'.\n\nUsage examples:\n  python visual/timegroup_ratio_boxplot.py --dir visual --gamma 20 --outfile visual/timegroup_overhead_boxplot_gamma20.png\n  python visual/timegroup_ratio_boxplot.py --dir visual --gamma 20 --include "weekday_*" --show\n\nOptions:\n  --dir       Directory containing the time-group evaluation CSV files.\n  --gamma     Gamma value (single) to filter files (required).\n  --include   Comma separated glob-like patterns to filter time-group names (optional).\n  --exclude   Comma separated glob-like patterns to exclude (applied after include).\n  --min-size  Minimum number of eval rows required to include a time-group (default 5).\n  --outfile   Output PNG path (omit or set empty to skip saving).\n  --show      Show interactive window.\n\nThe script auto-parses time_group from filenames of the form:\n  robust_paths_group_<time_group>_gamma_<gamma>_time_group_eval.csv\nNon-alphanumeric characters in <time_group> are preserved except path separators.\n'
import argparse
import re
import fnmatch
from pathlib import Path
from typing import Dict, List, Sequence
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from Data.dataset_creation import DataSetCreator
plt.style.use('seaborn-v0_8-whitegrid')
FNAME_RE = re.compile('^robust_paths_group_(.+?)_gamma_(\\d+(?:\\.\\d+)?)_time_group_eval\\.csv$')

def _match_patterns(name: str, patterns: List[str]) -> bool:
    return any((fnmatch.fnmatch(name, p) for p in patterns))

def _load_overhead_from_file(csv_path: Path) -> np.ndarray:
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
    ax.set_ylabel('Relative increase (%)')
    ax.set_xlabel('Time-group')

def build_timegroup_overhead_boxplot(dir_path: Path, gamma: float, include_patterns: List[str] | None, exclude_patterns: List[str] | None, min_size: int, outfile: Path | None, show: bool) -> Path | None:
    all_files = list(dir_path.glob(f'robust_paths_group_*_gamma_{(int(gamma) if float(gamma).is_integer() else gamma)}_time_group_eval.csv'))
    tg_to_file: Dict[str, Path] = {}
    for f in all_files:
        m = FNAME_RE.match(f.name)
        if not m:
            continue
        tg = m.group(1)
        tg_to_file[tg] = f
    if not tg_to_file:
        raise SystemExit(f'No matching time-group eval CSV files for gamma={gamma} in {dir_path}')
    tgnames = list(tg_to_file.keys())
    if include_patterns:
        tgnames = [t for t in tgnames if _match_patterns(t, include_patterns)]
    if exclude_patterns:
        tgnames = [t for t in tgnames if not _match_patterns(t, exclude_patterns)]
    tgnames.sort()
    if not tgnames:
        raise SystemExit('After applying include/exclude filters, no time-groups remain.')
    data: List[np.ndarray] = []
    labels: List[str] = []
    dsc = DataSetCreator()
    removed = []
    for tg in tgnames:
        arr = _load_overhead_from_file(tg_to_file[tg])
        if arr.size < min_size:
            removed.append(tg)
            continue
        data.append(arr)
        labels.append(dsc.friendly_label(tg))
    if not data:
        raise SystemExit('No time-groups have sufficient eval data for boxplots.')
    if removed:
        print(f'[info] Skipped time-groups (insufficient eval rows < {min_size}): {removed}')
    fig_width = max(10.0, 0.75 * len(labels) + 2.0)
    fig_height = 6.0
    (fig, ax) = plt.subplots(figsize=(fig_width, fig_height))
    _boxplot(ax, data, labels)
    ax.set_title(f'Distribution of relative increase by time-group ($\\Gamma$={gamma})')
    for (i, arr) in enumerate(data, start=1):
        finite = arr[np.isfinite(arr)]
        if finite.size:
            med = float(np.median(finite))
            ax.text(i, med, f'{med:.1f}%', ha='center', va='bottom', fontsize=8, color='#222222')
    fig.autofmt_xdate(rotation=30)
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
    ap = argparse.ArgumentParser(description='Boxplot of robust overhead (%) per time-group from time-group eval CSVs')
    ap.add_argument('--dir', default='visual', help='Directory containing robust_paths_group_*_time_group_eval.csv files')
    ap.add_argument('--gamma', type=float, required=True, help='Gamma value (single) to select files')
    ap.add_argument('--include', default=None, help='Comma-separated glob patterns to include (e.g. weekday_*,weekend_*)')
    ap.add_argument('--exclude', default=None, help='Comma-separated glob patterns to exclude')
    ap.add_argument('--min-size', type=int, default=5)
    ap.add_argument('--outfile', default='visual/timegroup_overhead_boxplot.png')
    ap.add_argument('--show', action='store_true')
    return ap.parse_args()

def main() -> None:
    args = parse_args()
    include = [p.strip() for p in args.include.replace(';', ',').split(',') if p.strip()] if args.include else None
    exclude = [p.strip() for p in args.exclude.replace(';', ',').split(',') if p.strip()] if args.exclude else None
    outfile = Path(args.outfile) if args.outfile else None
    build_timegroup_overhead_boxplot(Path(args.dir), gamma=args.gamma, include_patterns=include, exclude_patterns=exclude, min_size=args.min_size, outfile=outfile, show=args.show)
if __name__ == '__main__':
    main()
