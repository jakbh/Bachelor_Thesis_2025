from typing import Dict, Tuple, List
import pandas as pd
import numpy as np

def path_edges_from_nodes(path_nodes: List[int], graph_all: pd.DataFrame) -> List[int]:
    edge_by_pair = graph_all[['node_A', 'node_B', 'edge_name']].astype(int).set_index(['node_A', 'node_B'])['edge_name'].to_dict()
    return [int(edge_by_pair[u, v]) for (u, v) in zip(path_nodes, path_nodes[1:])]

def path_cost_minutes(path_nodes: List[int], cost_series: pd.Series, graph_all: pd.DataFrame) -> float:
    eids = path_edges_from_nodes(path_nodes, graph_all)
    return float(sum((float(cost_series[int(e)]) for e in eids)))

def edge_jaccard(a_nodes: List[int], b_nodes: List[int], graph_all: pd.DataFrame) -> float:
    A = set(path_edges_from_nodes(a_nodes, graph_all))
    B = set(path_edges_from_nodes(b_nodes, graph_all))
    return len(A & B) / len(A | B) if A or B else 1.0

def _node_positions_from_graph_all(graph_all: pd.DataFrame, *, average: bool=False) -> Dict[int, Tuple[float, float]]:
    if graph_all.empty:
        return {}
    if not average:
        pos: Dict[int, Tuple[float, float]] = {}
        for (_, r) in graph_all.iterrows():
            a = int(r['node_A'])
            b = int(r['node_B'])
            pos[a] = (float(r['x_coordinate_A']), float(r['y_coordinate_A']))
            pos[b] = (float(r['x_coordinate_B']), float(r['y_coordinate_B']))
        return pos
    a_df = graph_all[['node_A', 'x_coordinate_A', 'y_coordinate_A']].rename(columns={'node_A': 'node', 'x_coordinate_A': 'x', 'y_coordinate_A': 'y'})
    b_df = graph_all[['node_B', 'x_coordinate_B', 'y_coordinate_B']].rename(columns={'node_B': 'node', 'x_coordinate_B': 'x', 'y_coordinate_B': 'y'})
    nodes_df = pd.concat([a_df, b_df], axis=0, ignore_index=True)
    nodes_df['node'] = nodes_df['node'].astype(int)
    nodes_df['x'] = nodes_df['x'].astype(float)
    nodes_df['y'] = nodes_df['y'].astype(float)
    agg = nodes_df.groupby('node', as_index=True).agg({'x': 'mean', 'y': 'mean'})
    return {int(idx): (float(row['x']), float(row['y'])) for (idx, row) in agg.iterrows()}

def _nodes_from_route_row(row: pd.Series) -> List[int]:
    vals = [int(v) for v in list(row.iloc[:-9]) if pd.notna(v)]
    vals = [v for v in vals if v > 0 and v != -1]
    if not vals:
        return []
    dedup = [vals[0]]
    for v in vals[1:]:
        if v != dedup[-1]:
            dedup.append(v)
    return dedup

def _draw_polyline(ax, nodes: List[int], pos, *, color: str, lw: float, ls: str='-', halo: bool=True, zorder: int=5, arrows_every: int=0):
    if halo:
        for (u, v) in zip(nodes, nodes[1:]):
            if u in pos and v in pos:
                ((xa, ya), (xb, yb)) = (pos[u], pos[v])
                ax.plot([xa, xb], [ya, yb], linewidth=lw + 2.4, linestyle=ls, color='white', alpha=1.0, solid_capstyle='round', solid_joinstyle='round', zorder=zorder - 1)
    for (idx, (u, v)) in enumerate(zip(nodes, nodes[1:])):
        if u in pos and v in pos:
            ((xa, ya), (xb, yb)) = (pos[u], pos[v])
            ax.plot([xa, xb], [ya, yb], linewidth=lw, linestyle=ls, color=color, alpha=0.95, solid_capstyle='round', solid_joinstyle='round', zorder=zorder)
            if arrows_every and idx % arrows_every == 0:
                from matplotlib.patches import FancyArrowPatch
                arrow = FancyArrowPatch((xa, ya), (xb, yb), arrowstyle='-|>', mutation_scale=8, lw=0.8, color=color, alpha=0.9, zorder=zorder + 1)
                ax.add_patch(arrow)

def path_cost_minutes_safe(path_nodes: List[int], cost_series: pd.Series, graph_all: pd.DataFrame, allow_reverse: bool=True) -> Tuple[float, int]:
    edge_by_pair = graph_all[['node_A', 'node_B', 'edge_name']].astype(int).set_index(['node_A', 'node_B']).to_dict()['edge_name'] if not graph_all.empty else {}
    total = 0.0
    missing = 0
    used_any = False
    for (u, v) in zip(path_nodes, path_nodes[1:]):
        u = int(u)
        v = int(v)
        eid = edge_by_pair.get((u, v))
        if eid is None and allow_reverse:
            eid = edge_by_pair.get((v, u))
        if eid is None:
            missing += 1
            continue
        total += float(cost_series[int(eid)])
        used_any = True
    if not used_any:
        return (float('nan'), missing)
    return (total, missing)

def parse_size_to_count(spec: str, total: int) -> int:
    s = spec.strip()
    if s.endswith('%'):
        pct = float(s[:-1]) / 100.0
        return int(round(total * pct))
    return int(s)

def split_indices_from_pool(pool_indices: List[int], seed: int, train_size: str | None=None, test_size: str | None=None, fallback_train_frac: float | None=None) -> Tuple[List[int], List[int]]:
    n = len(pool_indices)
    rng = np.random.default_rng(seed)
    shuffled = list(pool_indices)
    rng.shuffle(shuffled)
    if train_size or test_size:
        train_count = parse_size_to_count(train_size, n) if train_size else None
        test_count = parse_size_to_count(test_size, n) if test_size else None
        if train_count is None and test_count is None:
            frac = fallback_train_frac if fallback_train_frac is not None else 2.0 / 3.0
            train_count = int(round(n * frac))
            test_count = n - train_count
        elif train_count is None:
            train_count = max(0, n - int(test_count))
        elif test_count is None:
            test_count = max(0, n - int(train_count))
    else:
        frac = fallback_train_frac if fallback_train_frac is not None else 2.0 / 3.0
        train_count = int(round(n * frac))
        test_count = n - train_count
    train_count = max(0, min(n, int(train_count)))
    test_count = max(0, min(n - train_count, int(test_count)))
    train_idx = shuffled[:train_count]
    test_idx = shuffled[train_count:train_count + test_count]
    return (train_idx, test_idx)
