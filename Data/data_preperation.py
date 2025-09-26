from math import ceil
import pandas as pd
import csv
import numpy as np

class Data_Preparator(object):

    def __init__(self) -> None:
        self.diagnostics = {'graph': {}, 'data_all': {}}

    def get_max_len(self, path: str) -> int:
        with open(path, 'r') as file:
            reader = csv.reader(file)
            max_len = max((len(row) for row in reader))
        return max_len

    def convert_first_n_columns_to_float(self, df: pd.DataFrame, N: int) -> pd.DataFrame:
        cols = df.columns[:N]
        df.loc[:, cols] = df.loc[:, cols].to_numpy(dtype=np.float64, copy=False)
        return df

    def split_times(self, df: pd.DataFrame) -> pd.DataFrame:
        time_split = df['hh_mm_ss'].str.split('_', expand=True)
        df['hours'] = time_split[0].astype(int)
        df['hours'] = (df['hours'] - 7) % 24
        df['minutes'] = time_split[1].astype(int)
        df['seconds'] = time_split[2].str.strip().astype(int)
        df.drop(columns='hh_mm_ss', inplace=True)
        return df

    def create_weekday(self, df: pd.DataFrame) -> pd.DataFrame:
        df['month'] = df['month'].str.strip()
        month_map = {'Mr': 3, 'Apr': 4, 'Mai': 5}
        df['month'] = df['month'].map(month_map)
        df['year'] = 2017
        df['date'] = pd.to_datetime(df[['year', 'month', 'day']])
        df['weekday'] = df['date'].dt.weekday
        return df

    def create_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        df['timestamp'] = pd.to_datetime(df[['year', 'month', 'day', 'hours', 'minutes', 'seconds']])
        return df

    def set_min_value(self, df: pd.DataFrame, V: float) -> pd.DataFrame:
        condition = df < V
        return df.where(~condition, V)

    def get_cleaned_data_all_df(self, path: str) -> pd.DataFrame:
        data_all = pd.read_csv(path)
        data_all = data_all.rename(columns={'Unnamed: 1045': 'day', 'Unnamed: 1046': 'month', 'Unnamed: 1047': 'hh_mm_ss'})
        N = len(data_all.columns) - 3
        data_all = self.convert_first_n_columns_to_float(data_all, N)
        data_all.iloc[:, :N] = self.set_min_value(data_all.iloc[:, :N], 3.0)
        data_all = self.split_times(data_all)
        data_all = self.create_weekday(data_all)
        data_all = self.create_timestamp(data_all)
        data_all_org = data_all.copy()
        int_columns = data_all.columns[:-9].astype(int)
        new_columns = list(int_columns) + list(data_all.columns[-9:])
        data_all.columns = new_columns
        desired_columns = list(range(1, 1309 + 1))
        existing_columns = set(data_all.columns[:-9].astype(int))
        missing_columns = [col for col in desired_columns if col not in existing_columns]
        row_median = data_all.iloc[:, :-9].median(axis=1)
        row_median = row_median.fillna(24.0).clip(lower=3.0)
        if missing_columns:
            missing_data = pd.DataFrame({col: row_median for col in missing_columns}, index=data_all.index)
            data_all = pd.concat([data_all, missing_data], axis=1)
        data_all = data_all[desired_columns]
        data_all = pd.concat([data_all, data_all_org.iloc[:, -9:]], axis=1)
        speed_block = data_all.iloc[:, :-9]
        floored_share = float((speed_block == 3.0).sum().sum()) / float(speed_block.size)
        self.diagnostics['data_all'].update({'num_edge_cols': int(len(desired_columns)), 'num_missing_edge_cols_imputed': int(len(missing_columns)), 'floored_share_at_3mph': floored_share, 'missing_edge_cols_imputed': [int(c) for c in missing_columns]})
        return data_all

    def get_cleaned_graph_df_for_plotting(self, path: str) -> pd.DataFrame:
        graph = pd.read_csv(path)
        graph.columns = ['edge_number', 'edge_name', 'node_A', 'node_B', 'x_coordinate_A', 'y_coordinate_A', 'x_coordinate_B', 'y_coordinate_B']
        graph = graph.drop_duplicates(subset=['node_A', 'node_B'], keep='first')
        graph = graph.drop_duplicates(subset='edge_name', keep='first')
        graph.index = pd.RangeIndex(len(graph))
        graph = graph.copy()
        graph.edge_number = pd.RangeIndex(1, len(graph) + 1)
        return graph

    def get_cleaned_graph_df(self, path: str, data_all: pd.DataFrame) -> pd.DataFrame:
        graph_df = self.get_cleaned_graph_df_for_plotting(path)
        num_edges = int(len(graph_df))
        num_nodes = int(pd.unique(pd.concat([graph_df['node_A'], graph_df['node_B']])).size)
        dup_pairs = int(graph_df.duplicated(['node_A', 'node_B']).sum())
        self.diagnostics['graph'].update({'num_edges': num_edges, 'num_nodes': num_nodes, 'duplicated_node_pairs_after_agg': dup_pairs})
        return graph_df
