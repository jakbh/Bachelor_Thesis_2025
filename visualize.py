from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
from pipeline_utils import _node_positions_from_graph_all, _draw_polyline

def visualize_paths(graph_all: pd.DataFrame, paths: Dict[str, List[int]], start: int, goal: int, outfile: Optional[str]=None, show: bool=False, title: Optional[str]=None, draw_arrows: bool=False, minutes: Optional[Dict[str, float]]=None, return_figure: bool=False, background_arrows: bool=False) -> Optional[Tuple[plt.Figure, plt.Axes]]:
    pos = _node_positions_from_graph_all(graph_all, average=False)
    (fig, ax) = plt.subplots(figsize=(9, 9))
    ax.set_aspect('equal', adjustable='datalim')
    ax.axis('off')
    for (_, r) in graph_all.iterrows():
        a = int(r['node_A'])
        b = int(r['node_B'])
        if a in pos and b in pos:
            ((xa, ya), (xb, yb)) = (pos[a], pos[b])
            ax.plot([xa, xb], [ya, yb], linewidth=0.7, alpha=0.25, color='#4d4d4d', zorder=0)
            if background_arrows:
                ax.annotate('', xy=(xb, yb), xytext=(xa, ya), arrowprops=dict(arrowstyle='-|>', color='#4d4d4d', lw=0.6, alpha=0.65, mutation_scale=6), zorder=1)
    palette = {'graph': '#1f77b4', 'cplex': '#ff7f0e', 'historic': '#2ca02c'}
    styles = {'graph': dict(lw=3.0, ls='-', z=8), 'cplex': dict(lw=2.4, ls='--', z=7), 'historic': dict(lw=2.4, ls=':', z=6)}
    legend_handles = []
    for key in ['graph', 'cplex', 'historic']:
        nodes = paths.get(key, [])
        if nodes:
            _draw_polyline(ax, nodes, pos, color=palette.get(key, 'k'), lw=styles[key]['lw'], ls=styles[key]['ls'], halo=True, zorder=styles[key]['z'], arrows_every=6 if draw_arrows else 0)
            label_txt = key
            if minutes and key in minutes and (minutes[key] is not None):
                label_txt = f'{key} ({minutes[key]:.1f} min)'
            elif minutes and key in minutes and (minutes[key] is None):
                label_txt = f'{key} (n/a)'
            legend_handles.append(Line2D([0], [0], color=palette.get(key, 'k'), lw=styles[key]['lw'], linestyle=styles[key]['ls'], label=label_txt))
            xs = [pos[n][0] for n in nodes if n in pos]
            ys = [pos[n][1] for n in nodes if n in pos]
            ax.scatter(xs, ys, s=8, color=palette.get(key, 'k'), alpha=0.8, zorder=styles[key]['z'] + 1)
    if start in pos:
        ax.scatter(*pos[start], s=80, marker='o', facecolor='#2b9348', edgecolor='black', linewidths=0.8, zorder=10)
        ax.annotate('Start', pos[start], xytext=(6, 6), textcoords='offset points', fontsize=9, bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.9), zorder=11)
    if goal in pos:
        ax.scatter(*pos[goal], s=110, marker='*', facecolor='#d00000', edgecolor='black', linewidths=0.8, zorder=10)
        ax.annotate('Ziel', pos[goal], xytext=(6, -10), textcoords='offset points', fontsize=9, bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.9), zorder=11)
    if legend_handles:
        ax.legend(handles=legend_handles, loc='upper right', frameon=False)
    if title:
        ax.set_title(title)
    ax.margins(0.03)
    plt.tight_layout()
    if return_figure:
        return (fig, ax)
    else:
        if outfile:
            fig.savefig(outfile, dpi=200, bbox_inches='tight')
        if show:
            plt.show()
        plt.close(fig)
        return None

def render_run_plot(*, res: Dict, data_all_path: str, graph_all_path: str, scenario: int, start: int, goal: int, plot: str, plot_historic: bool) -> None:
    from Data.data_preperation import Data_Preparator
    from features import speeds_to_times
    from pipeline_utils import path_cost_minutes_safe
    import numpy as np
    import logging
    logger = logging.getLogger(__name__)
    dp = Data_Preparator()
    data_all_clean = dp.get_cleaned_data_all_df(data_all_path)
    graph_all = dp.get_cleaned_graph_df(graph_all_path, data_all_clean)
    times_all = speeds_to_times(data_all_clean, graph_all)
    scenario_c = times_all.iloc[scenario, :-9].astype(float)
    scenario_c.index = scenario_c.index.astype(int)
    paths = {'graph': res.get('graph', {}).get('path', []), 'cplex': res.get('cplex', {}).get('path', [])}
    minutes = {}
    for (k, nodes) in paths.items():
        if nodes:
            (val, miss) = path_cost_minutes_safe(nodes, scenario_c, graph_all, allow_reverse=True)
            if np.isfinite(val):
                minutes[k] = val
            else:
                minutes[k] = None
                logger.warning("Time unavailable for '%s' (%d missing node-pairs not in graph).", k, miss, extra={'phase': 'plot'})
    show = str(plot).lower() == 'show'
    outfile = None if show else str(plot)
    logger.info('rendering visualization', extra={'phase': 'plot', 'outfile': outfile or 'show'})
    visualize_paths(graph_all=graph_all, paths=paths, start=start, goal=goal, outfile=outfile, show=show, title=f'Szenario {scenario} — Start {start} → Ziel {goal}', draw_arrows=False, minutes=minutes)
