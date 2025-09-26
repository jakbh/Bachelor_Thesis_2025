import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Tuple
DIST_PER_MILE = 1609.344
MINUTES_PER_HOUR = 60.0
R_EARTH_MI = 3958.7613

def speeds_to_times(data_all: pd.DataFrame, graph_all: pd.DataFrame) -> pd.DataFrame:
    edge_cols = list(data_all.columns[:-9])
    times_df = data_all.copy()
    L_miles = build_edge_length_map(graph_all)
    for col in edge_cols:
        miles = float(L_miles.get(int(col), 0.0))
        mph = times_df[col].astype(float).to_numpy()
        mph = np.clip(mph, 3.0, None)
        times_df[col] = miles / mph * MINUTES_PER_HOUR
    return times_df

def build_edge_length_map(graph_all: pd.DataFrame) -> Dict[int, float]:
    L: Dict[int, float] = {}
    for (_, r) in graph_all.iterrows():
        eid = int(r['edge_name'])
        L[eid] = haversine_miles(float(r['x_coordinate_A']), float(r['y_coordinate_A']), float(r['x_coordinate_B']), float(r['y_coordinate_B']))
    return L

def k_nearest_indices(times_df: pd.DataFrame, scenario_idx: int, k: int, mask: Optional[pd.Series]=None) -> List[int]:
    X = times_df.iloc[:, :-9].to_numpy(dtype=float)
    xq = X[scenario_idx]
    if mask is not None:
        valid_idx = np.where(mask.to_numpy())[0]
    else:
        valid_idx = np.arange(len(times_df))
    d = np.linalg.norm(X[valid_idx] - xq[None, :], axis=1)
    order = np.argsort(d)
    order = [int(valid_idx[i]) for i in order if int(valid_idx[i]) != int(scenario_idx)]
    return order[:k]

def haversine_miles(lon1, lat1, lon2, lat2):
    (φ1, λ1, φ2, λ2) = map(np.radians, [lat1, lon1, lat2, lon2])
    dφ = φ2 - φ1
    dλ = λ2 - λ1
    a = np.sin(dφ / 2) ** 2 + np.cos(φ1) * np.cos(φ2) * np.sin(dλ / 2) ** 2
    return float(2 * R_EARTH_MI * np.arcsin(np.sqrt(a)))

def compute_c_d(times_df_subset: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    cols = times_df_subset.columns[:-9]
    c_e = times_df_subset.loc[:, cols].mean(axis=0)
    max_e = times_df_subset.loc[:, cols].max(axis=0)
    d_e = (max_e - c_e).clip(lower=0.0)
    return (c_e, d_e)
