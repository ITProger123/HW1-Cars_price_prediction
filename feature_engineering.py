import pandas as pd
import re
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

# ============================================================
# 1. Кастомные трансформеры
# ============================================================

class CarFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, max_year=2020):
        self.max_year = max_year
        self.eps = 1e-3

    def fit(self, X, y=None):
        if 'year' in X.columns:
            self.max_year_ = X['year'].max()
        else:
            self.max_year_ = self.max_year
        return self

    def _parse_number(self, x):
        if pd.isna(x):
            return np.nan
        m = re.search(r'(\d+(?:\.\d+)?)', str(x))
        return float(m.group(1)) if m else np.nan

    def _parse_torque(self, x):
        if pd.isna(x):
            return np.nan, np.nan
        s = str(x).lower().replace(',', '.')
        if '@' in s:
            left, right = s.split('@', 1)
        else:
            nums = re.findall(r'(\d+(?:\.\d+)?)', s)
            if len(nums) >= 2:
                left, right = nums[0], nums[1]
            elif len(nums) == 1:
                left, right = nums[0], nums[0]
            else:
                return np.nan, np.nan
        m = re.search(r'(\d+(?:\.\d+)?)', left)
        torque = float(m.group(1)) if m else np.nan
        rpms = [float(v) for v in re.findall(r'(\d+(?:\.\d+)?)', right)]
        rpm = np.nan if not rpms else max(rpms)
        return torque, rpm

    def _prepare_features(self, X):
        X['mileage'] = X['mileage'].apply(self._parse_number)
        X['engine'] = X['engine'].apply(self._parse_number)
        X['max_power'] = X['max_power'].apply(self._parse_number)
        tq = X['torque'].apply(self._parse_torque)
        X['torque'] = [t[0] for t in tq]
        X['max_torque_rpm'] = [t[1] for t in tq]
        return X

    def transform(self, X):
        X_out = X.copy()
        X_out = self._prepare_features(X_out)
        X_out['year_sq'] = X_out['year'] ** 2
        X_out['age'] = self.max_year_ - X_out['year']
        engine_safe = X_out['engine'].replace(0, self.eps)
        X_out['power_per_liter'] = X_out['max_power'] / engine_safe
        age_safe = X_out['age'].replace(0, 1)
        X_out['km_per_year'] = X_out['km_driven'] / age_safe
        km_safe = X_out['km_driven'].replace(0, self.eps)
        X_out['inverse_km'] = 1.0 / km_safe
        X_out['brand'] = X_out['name'].apply(lambda s: str(s).strip().split()[0].lower())
        return X_out.drop(columns='age')


class ColumnTypeSelector(BaseEstimator, TransformerMixin):
    def __init__(self, cat_threshold=20):
        self.cat_threshold = cat_threshold
        self.num_cols_ = []
        self.cat_cols_ = []

    def fit(self, X, y=None):
        self.num_cols_, self.cat_cols_ = [], []
        for col in X.columns:
            if col == 'name':
                continue
            if X[col].dtype == 'object' or isinstance(X[col].dtype, pd.CategoricalDtype):
                self.cat_cols_.append(col)
            elif X[col].nunique() <= self.cat_threshold:
                self.cat_cols_.append(col)
            else:
                self.num_cols_.append(col)
        return self

    def transform(self, X):
        return X

    def get_feature_names_out(self, input_features=None):
        return input_features


class ToStringTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.astype(str)
        return X.astype(str)
    def get_feature_names_out(self, input_features=None):
        return input_features