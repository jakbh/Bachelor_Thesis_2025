import networkx as nx
import pandas as pd
import math
from typing import Dict, Tuple
import numpy as np
from features import haversine_miles

def build_graph_with_weights(times_df: pd.DataFrame, graph_all: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    for (_, r) in graph_all.iterrows():
        a = int(r['node_A'])
        b = int(r['node_B'])
        eid = int(r['edge_name'])
        (ax, ay) = (float(r['x_coordinate_A']), float(r['y_coordinate_A']))
        (bx, by) = (float(r['x_coordinate_B']), float(r['y_coordinate_B']))
        if a not in G:
            G.add_node(a, pos=(ax, ay))
        if b not in G:
            G.add_node(b, pos=(bx, by))
        w_series = times_df.get(eid)
        length_miles = haversine_miles(ax, ay, bx, by)
        G.add_edge(a, b, name=eid, length_miles=length_miles, weight=w_series)
    return G

def build_graph_with_scalar_weights(graph_all: pd.DataFrame, weight_map: Dict[int, float]) -> nx.DiGraph:
    G = nx.DiGraph()
    for (_, r) in graph_all.iterrows():
        a = int(r['node_A'])
        b = int(r['node_B'])
        eid = int(r['edge_name'])
        (ax, ay) = (float(r['x_coordinate_A']), float(r['y_coordinate_A']))
        (bx, by) = (float(r['x_coordinate_B']), float(r['y_coordinate_B']))
        if a not in G:
            G.add_node(a, pos=(ax, ay))
        if b not in G:
            G.add_node(b, pos=(bx, by))
        w = float(weight_map.get(eid, math.inf))
        length_miles = haversine_miles(ax, ay, bx, by)
        G.add_edge(a, b, name=eid, length_miles=length_miles, weight=w)
    return G

def build_graph_template(graph_all: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    for (_, r) in graph_all.iterrows():
        a = int(r['node_A'])
        b = int(r['node_B'])
        ax = float(r['x_coordinate_A'])
        ay = float(r['y_coordinate_A'])
        bx = float(r['x_coordinate_B'])
        by = float(r['y_coordinate_B'])
        if a not in G:
            G.add_node(a, pos=(ax, ay))
        if b not in G:
            G.add_node(b, pos=(bx, by))
    idx = 0
    idx_to_name = []
    lengths = []
    for (_, r) in graph_all.iterrows():
        a = int(r['node_A'])
        b = int(r['node_B'])
        eid = int(r['edge_name'])
        (ax, ay) = (float(r['x_coordinate_A']), float(r['y_coordinate_A']))
        (bx, by) = (float(r['x_coordinate_B']), float(r['y_coordinate_B']))
        length_miles = haversine_miles(ax, ay, bx, by)
        G.add_edge(a, b, name=eid, length_miles=length_miles, idx=idx)
        idx_to_name.append(eid)
        lengths.append(length_miles)
        idx += 1
    idx_to_name_arr = np.asarray(idx_to_name, dtype=np.int64)
    lengths_arr = np.asarray(lengths, dtype=float)
    name_to_idx = {int(n): int(i) for (i, n) in enumerate(idx_to_name_arr)}
    G.graph['idx_to_name'] = idx_to_name_arr
    G.graph['lengths_by_idx'] = lengths_arr
    G.graph['name_to_idx'] = name_to_idx
    return G
