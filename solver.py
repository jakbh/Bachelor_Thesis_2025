from typing import Dict, Tuple, List
import math
import networkx as nx
import pandas as pd

from features import haversine_miles
from graph_helpers import build_graph_with_scalar_weights, build_graph_template
import numpy as np

try:
    from docplex.mp.model import Model as CpxModel
except Exception:
    CpxModel = None


def solve_graph(G: nx.DiGraph, start: int, goal: int, scenario_idx: int, method: str = "astar", *, weights_by_idx: np.ndarray | None = None):
    def weight(u, v, d):
        if weights_by_idx is not None:
            idx = d.get("idx")
            if idx is not None:
                i = int(idx)
                if 0 <= i < len(weights_by_idx):
                    return float(weights_by_idx[i])
                return float("inf")

        w = d.get("weight")
        if isinstance(w, (float, int)):
            return float(w)
        if hasattr(w, "iloc"):
            return float(w.iloc[scenario_idx])
        return float(w[scenario_idx])
                                                        
    min_min_per_mile = math.inf
    if weights_by_idx is not None and "lengths_by_idx" in G.graph:
        lengths = np.asarray(G.graph.get("lengths_by_idx"), dtype=float)
        valid = (lengths > 0) & np.isfinite(lengths)
        if weights_by_idx.shape[0] == lengths.shape[0]:
            ratios = np.divide(weights_by_idx, lengths, out=np.full_like(weights_by_idx, np.inf, dtype=float), where=valid)
            valid_ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
            if valid_ratios.size > 0:
                rmin = float(np.min(valid_ratios))
                if math.isfinite(rmin):
                    min_min_per_mile = rmin
    if not math.isfinite(min_min_per_mile):
                              
        for u, v, d in G.edges(data=True):
            miles = d.get("length_miles")
            if miles is None:
                ax, ay = G.nodes[u]["pos"]; bx, by = G.nodes[v]["pos"]
                miles = haversine_miles(ax, ay, bx, by)
            miles = float(miles)
            if miles <= 0:
                continue
            w = weight(u, v, d)           
            if w > 0:
                min_min_per_mile = min(min_min_per_mile, w / miles)
        if not math.isfinite(min_min_per_mile):
            min_min_per_mile = 0.0

                                                                                          
    goal_pos = G.nodes[goal]["pos"]  # Needed once: pre-compute straight-line distance to goal for all nodes.
    straight_miles_to_goal = {}
    for n, nd in G.nodes(data=True):
        x1, y1 = nd.get("pos", (None, None))
        if x1 is None:
            straight_miles_to_goal[n] = 0.0
        else:
            straight_miles_to_goal[n] = haversine_miles(x1, y1, goal_pos[0], goal_pos[1])

    def heuristic(n1, n2):
        return float(straight_miles_to_goal.get(n1, 0.0) * min_min_per_mile)


    if method == "dijkstra":
        return _astar_path(G, start, goal, weight, lambda a, b: 0.0)
    else:
        return _astar_path(G, start, goal, weight, heuristic)


def _astar_path(G: nx.DiGraph,
                start: int,
                goal: int,
                weight_fn,
                heuristic_fn) -> Tuple[List[int], float]:
    """Simple A*."""
    from heapq import heappush, heappop
    INF = float("inf")
    open_heap = []  # heap entries: (f = g + h, g, node)
    heappush(open_heap, (heuristic_fn(start, goal), 0.0, start))
    came_from: Dict[int, int] = {}
    g = {start: 0.0}

    while open_heap:
        f_curr, g_curr, u = heappop(open_heap)
        if g_curr != g.get(u, INF):
            continue
        if u == goal:
            # Reconstruct path via predecessor map.
            path = [u]
            while u in came_from:
                u = came_from[u]
                path.append(u)
            path.reverse()
            return path, g_curr
        for v in G.successors(u):
            w = weight_fn(u, v, G[u][v])
            if w is None or w < 0 or math.isinf(w):
                continue
            ng = g_curr + w
            if ng < g.get(v, INF):
                came_from[v] = u
                g[v] = ng
                heappush(open_heap, (ng + heuristic_fn(v, goal), ng, v))
    return [], float("inf")


def solve_cplex_robust(graph_all: pd.DataFrame,
                       c_e: pd.Series,
                       d_e: pd.Series,
                       start: int,
                       goal: int,
                       gamma: float = 5.0) -> Tuple[List[int], float, float, float]:
    if CpxModel is None:
        raise ImportError("docplex/cplex not available. Please install.")

                              
    nodes = sorted(set(graph_all["node_A"]) | set(graph_all["node_B"]))
    outgoing = {v: [] for v in nodes}
    incoming = {v: [] for v in nodes}
    for _, r in graph_all.iterrows():
        e = int(r["edge_name"]) 
        u = int(r["node_A"]); w = int(r["node_B"])
        outgoing[u].append(e)
        incoming[w].append(e)

    mdl = CpxModel(name="RobustShortestPath_BS")
    x  = mdl.binary_var_dict(list(c_e.index), name="x")      # x[e] = 1 if edge e chosen.
    theta = mdl.continuous_var(lb=0, name="theta")            # Dual budget variable (Γ * theta term).
    y  = mdl.continuous_var_dict(list(c_e.index), lb=0, name="y")  

    # Objective: nominal cost + Γ*theta + sum y[e] (Bertsimas–Sim linearization).
    mdl.minimize(mdl.sum(float(c_e[e]) * x[e] for e in x) + float(gamma) * theta + mdl.sum(y[e] for e in y))

    for e in x:
        # y[e] >= d_e[e]*x[e] - theta (captures max(0, d_e[e] - pi) representation)
        mdl.add_constraint(y[e] >= float(d_e[e]) * x[e] - theta, ctname=f"y_ge_dxe_minus_theta_{e}")

    for v in nodes:
        out_sum = mdl.sum(x[e] for e in outgoing.get(v, []))
        in_sum  = mdl.sum(x[e] for e in incoming.get(v, []))
        if v == start:
            mdl.add_constraint(out_sum - in_sum == 1, ctname=f"flow_{v}")
        elif v == goal:
            mdl.add_constraint(in_sum - out_sum == 1, ctname=f"flow_{v}")
        else:
            mdl.add_constraint(out_sum - in_sum == 0, ctname=f"flow_{v}")  # Flow conservation.

    try:
        p = mdl.parameters
        p.timelimit = 600
        p.threads = 8
        p.emphasis.mip = 1
    except Exception:
        pass

    sol = mdl.solve(log_output=False)
    if sol is None:
        raise RuntimeError("CPLEX: no solution found.")

    chosen = [int(e) for e in x if sol.get_value(x[e]) > 0.5]

    edge_to_nodes = graph_all.set_index("edge_name")[ ["node_A","node_B"] ].to_dict("index")
    path_nodes = [start]
    cur = start
    visited_edges = set()
    while cur != goal:
        outs = [e for e in chosen if int(edge_to_nodes[e]["node_A"]) == cur]
        if not outs:
            raise RuntimeError(f"Reconstruction: no outgoing edge from {cur}")
        e_next = outs[0]
        if e_next in visited_edges:
            raise RuntimeError("MILP solution contains cycle or repeated edge.")
        visited_edges.add(e_next)
        cur = int(edge_to_nodes[e_next]["node_B"])
        path_nodes.append(cur)

    nominal   = sum(float(c_e[e]) * sol.get_value(x[e]) for e in x)
    surcharge = float(gamma) * sol.get_value(theta) + sum(sol.get_value(y[e]) for e in y)
    total     = nominal + surcharge
    return path_nodes, float(total), float(nominal), float(surcharge)


def solve_nplus1_graph(graph_all: pd.DataFrame,
                       c_e: pd.Series,
                       d_e: pd.Series,
                       start: int,
                       goal: int,
                       gamma: float = 5.0,
                       sp_method: str = "astar") -> Tuple[List[int], float, float]:
    """N+1 evaluation using a reusable graph and NumPy weight lookups. For notation convenience, use pi instead of d_(l)
    Speeds up from 120 seconds per scenario to < 10 seconds by:
    - using numpy arrays instead of pandas series for weights
    - Building a graph template once (edge attribute 'idx', arrays in G.graph)
    - Vectorizing w(pi) = c + max(0, d - pi) over edges
    - Reusing the same graph for each candidate pi 
    """
                                               
    c_e = c_e.astype(float)
    d_e = d_e.astype(float)
    c_e.index = c_e.index.astype(int)
    d_e.index = d_e.index.astype(int)

                                  
    G = build_graph_template(graph_all)  # Reusable template (edges carry integer idx).
    idx_to_name: np.ndarray = G.graph["idx_to_name"]
                                                  
                                                                                     
    c_arr = np.array([float(c_e.get(int(n), math.inf)) for n in idx_to_name], dtype=float)
    d_arr = np.array([float(d_e.get(int(n), 0.0)) for n in idx_to_name], dtype=float)

                                    
    pi_candidates = np.unique(np.concatenate(([0.0], d_arr[np.isfinite(d_arr)]))).tolist()  # Candidate π from distinct d-values + 0.
    pi_candidates.sort()

    best_val = math.inf
    best_path: List[int] = []
    best_pi = 0.0

    for pi in pi_candidates:
        # For each π evaluate path under modified weights w(π) = c + max(0, d - π).
        w = c_arr + np.maximum(0.0, d_arr - float(pi))
        path, sp_cost = solve_graph(G, start, goal, scenario_idx=0, method=sp_method, weights_by_idx=w)
        val = float(gamma) * float(pi) + float(sp_cost)
        if val < best_val:
            best_val = val
            best_path = path
            best_pi = float(pi)

    return best_path, float(best_val), float(best_pi)
