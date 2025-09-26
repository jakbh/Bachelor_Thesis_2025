import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

class DataSetCreator(object):

    def __init__(self, seasonal_similarities: dict=None) -> None:
        if seasonal_similarities is None:
            seasonal_similarities = {'weekdays_night': {'hours': list(range(0, 6)) + [23], 'weekdays': [0, 1, 2, 3, 4]}, 'weekday_midday': {'hours': list(range(10, 15)), 'weekdays': [0, 1, 2, 3, 4]}, 'weekday_morning_rh': {'hours': [7, 8, 9], 'weekdays': [0, 1, 2, 3, 4]}, 'weekday_evening_rh': {'hours': [15, 16, 17, 18], 'weekdays': [0, 1, 2, 3, 4]}, 'weekday_evening': {'hours': [20, 21, 22], 'weekdays': [0, 1, 2, 3, 4]}, 'weekend_day': {'hours': list(range(10, 19)), 'weekdays': [5, 6]}, 'weekend_night': {'hours': list(range(20, 23)) + list(range(0, 9)), 'weekdays': [5, 6]}}
        self.groups = seasonal_similarities
        self.no_rh_night_hours = seasonal_similarities.get('no_rh_night', {}).get('hours', [])
        self.no_rh_night_weekdays = seasonal_similarities.get('no_rh_night', {}).get('weekdays', [])
        self.no_rh_day_hours = seasonal_similarities.get('no_rh_day', {}).get('hours', [])
        self.no_rh_day_weekdays = seasonal_similarities.get('no_rh_day', {}).get('weekdays', [])
        self.morning_rh_hours = seasonal_similarities.get('morning_rh', {}).get('hours', [])
        self.morning_rh_weekdays = seasonal_similarities.get('morning_rh', {}).get('weekdays', [])
        self.evening_rh_hours = seasonal_similarities.get('evening_rh', {}).get('hours', [])
        self.evening_rh_weekdays = seasonal_similarities.get('evening_rh', {}).get('weekdays', [])
        self.weekend_hours = seasonal_similarities.get('weekend', {}).get('hours', [])
        self.weekend_weekdays = seasonal_similarities.get('weekend', {}).get('weekdays', [])

    def group_keys(self) -> list:
        return list(self.groups.keys())

    def mask(self, times_df: pd.DataFrame, group: str):
        if group in (None, '', 'none'):
            return None
        if group not in self.groups:
            raise ValueError(f'Unknown time group: {group}')
        spec = self.groups[group]
        return times_df['hours'].isin(spec['hours']) & times_df['weekday'].isin(spec['weekdays'])

    def friendly_label(self, raw: str) -> str:
        mapping = {'morning_rh': 'Morning rush hour', 'no_rh_day': 'Daytime (non rush hour)', 'evening_rh': 'Evening rush hour', 'no_rh_night': 'Night (non rush hour)', 'weekend': 'Weekend', 'weekdays_night': 'Weekday night', 'weekday_midday': 'Weekday midday', 'weekday_morning_rh': 'Weekday morning rush hour', 'weekday_evening_rh': 'Weekday evening rush hour', 'weekday_evening': 'Weekday evening', 'weekend_day': 'Weekend daytime', 'weekend_night': 'Weekend night'}
        key = str(raw)
        if key in mapping:
            return mapping[key]
        return key.replace('_', ' ').strip().title()

    def find_group_for_scenario(self, times_df: pd.DataFrame, scenario_idx: int) -> str:
        row = times_df.iloc[int(scenario_idx)]
        h = int(row['hours'])
        wd = int(row['weekday'])
        for (g, spec) in self.groups.items():
            hrs = spec.get('hours', [])
            wds = spec.get('weekdays', [])
            if h in hrs and wd in wds:
                return g
        return next(iter(self.groups.keys()), 'none')
