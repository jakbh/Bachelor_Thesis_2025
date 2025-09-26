from __future__ import annotations
import argparse
import os
from Data.data_preperation import Data_Preparator
from visualize import visualize_paths
import pandas as pd

def main() -> None:
    ap = argparse.ArgumentParser(description='Render the Chicago bus network with start and goal markers.')
    ap.add_argument('--data_all', required=True)
    ap.add_argument('--route_all', required=True)
    ap.add_argument('--graph_all', required=True)
    ap.add_argument('--start', type=int, default=94)
    ap.add_argument('--goal', type=int, default=162)
    ap.add_argument('--outfile', default=os.path.join('Data', 'network_chicago.png'))
    ap.add_argument('--highlight_missing', action='store_true')
    args = ap.parse_args()
    dp = Data_Preparator()
    route_all = dp.get_cleaned_route_all_df(args.route_all)
    data_all = dp.get_cleaned_data_all_df(args.data_all, route_all)
    graph_all = dp.get_cleaned_graph_df(args.graph_all, data_all)
    outdir = os.path.dirname(args.outfile)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    if args.highlight_missing:
        missing_cols = set(dp.diagnostics.get('data_all', {}).get('missing_edge_cols_imputed', []))
        graph_all = graph_all.copy()
        graph_all['__missing'] = graph_all['edge_name'].astype(int).isin(missing_cols)
        fig_ax = visualize_paths(graph_all=graph_all, paths={}, start=int(args.start), goal=int(args.goal), outfile=None, show=False, title=f'Chicago bus network — Start {int(args.start)} → Goal {int(args.goal)}', draw_arrows=False, minutes=None, return_figure=True, background_arrows=True)
        assert fig_ax is not None
        (fig, ax) = fig_ax
        from pipeline_utils import _node_positions_from_graph_all
        pos = _node_positions_from_graph_all(graph_all)
        for (_, r) in graph_all.iterrows():
            if bool(r.get('__missing', False)):
                a = int(r['node_A'])
                b = int(r['node_B'])
                if a in pos and b in pos:
                    ((xa, ya), (xb, yb)) = (pos[a], pos[b])
                    ax.plot([xa, xb], [ya, yb], linewidth=1.2, alpha=0.9, color='#d62728', zorder=5)
        fig.savefig(str(args.outfile), dpi=200, bbox_inches='tight')
        import matplotlib.pyplot as plt
        plt.close(fig)
    else:
        visualize_paths(graph_all=graph_all, paths={}, start=int(args.start), goal=int(args.goal), outfile=str(args.outfile), show=False, title=f'Chicago bus network — Start {int(args.start)} → Goal {int(args.goal)}', draw_arrows=False, minutes=None, background_arrows=True)
if __name__ == '__main__':
    main()
