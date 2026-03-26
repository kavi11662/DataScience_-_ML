"""
features/engineer.py
────────────────────
Builds the full 120+ feature set from raw C-MAPSS sensor readings.

Features generated:
  - Rolling statistics    : mean, std, min, max  (windows: 5, 10, 20, 30 cycles)
  - Lag features          : lag-1 through lag-12
  - FFT amplitudes        : top-5 frequency components per sensor
  - Cross-sensor ratios   : key physically meaningful pairs
  - Exponential smoothing : alpha = 0.1, 0.3
  - Trend features        : linear slope over rolling window
  - Operating-condition   : cluster-normalised values (for FD002/FD004)

Usage:
    from src.features.engineer import FeatureEngineer
    fe = FeatureEngineer(config_path='config/eda_config.yaml')
    X_train = fe.fit_transform(train_df)
    X_test  = fe.transform(test_df)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import yaml
from scipy.fft import fft
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that produces the full feature matrix
    from raw C-MAPSS DataFrames.

    Parameters
    ----------
    config_path : str or Path
        Path to eda_config.yaml (output of EDA notebook).
    rolling_windows : list[int]
        Cycle windows for rolling statistics.
    lag_steps : int
        Number of lag features per sensor.
    fft_top_n : int
        Number of top FFT frequency amplitudes to retain.
    include_cross_ratios : bool
        Whether to compute cross-sensor ratio features.
    normalize_by_op_condition : bool
        Cluster-normalise sensors (required for FD002/FD004).
    """

    SETTING_COLS = ["setting_1", "setting_2", "setting_3"]

    def __init__(
        self,
        config_path: str | Path = "config/eda_config.yaml",
        rolling_windows: List[int] = [5, 10, 20, 30],
        lag_steps: int = 12,
        fft_top_n: int = 5,
        include_cross_ratios: bool = True,
        normalize_by_op_condition: bool = True,
    ):
        self.config_path = Path(config_path)
        self.rolling_windows = rolling_windows
        self.lag_steps = lag_steps
        self.fft_top_n = fft_top_n
        self.include_cross_ratios = include_cross_ratios
        self.normalize_by_op_condition = normalize_by_op_condition

        self._config: dict = {}
        self._useful_sensors: List[str] = []
        self._scaler: Optional[StandardScaler] = None
        self._kmeans: Optional[KMeans] = None
        self._feature_names: List[str] = []
        self._fitted = False

    # ── Public API ──────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame, y=None) -> "FeatureEngineer":
        """Fit scalers and clustering on training data."""
        self._load_config()
        self._fit_op_condition_cluster(df)
        # Dry-run transform to capture feature names
        sample = self._build_features(df.copy())
        self._feature_names = sample.columns.tolist()
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        return self._build_features(df.copy())

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(df).transform(df)

    @property
    def feature_names(self) -> List[str]:
        return self._feature_names

    @property
    def n_features(self) -> int:
        return len(self._feature_names)

    # ── Internal ─────────────────────────────────────────────────────────────

    def _load_config(self):
        if self.config_path.exists():
            with open(self.config_path) as f:
                self._config = yaml.safe_load(f)
            self._useful_sensors = self._config.get("sensors", {}).get(
                "useful",
                [f"s_{i}" for i in range(1, 22)],
            )
        else:
            # Fallback: use all sensors
            self._useful_sensors = [f"s_{i}" for i in range(1, 22)]

    def _fit_op_condition_cluster(self, df: pd.DataFrame):
        """Fit K-Means on operational settings for cluster normalisation."""
        if self.normalize_by_op_condition:
            self._scaler = StandardScaler()
            settings_scaled = self._scaler.fit_transform(df[self.SETTING_COLS])
            self._kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
            self._kmeans.fit(settings_scaled)

    def _add_op_condition(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign operating condition cluster label."""
        if self.normalize_by_op_condition and self._kmeans is not None:
            settings_scaled = self._scaler.transform(df[self.SETTING_COLS])
            df["op_condition"] = self._kmeans.predict(settings_scaled)
        return df

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Main feature construction pipeline."""
        df = self._add_op_condition(df)
        result_frames = []

        for unit_id, unit_df in df.groupby("unit_id"):
            unit_df = unit_df.sort_values("cycle").copy()
            feat = pd.DataFrame(index=unit_df.index)
            feat["unit_id"] = unit_id
            feat["cycle"] = unit_df["cycle"]

            # Raw sensor values
            for s in self._useful_sensors:
                feat[s] = unit_df[s].values

            # Rolling statistics
            for win in self.rolling_windows:
                for s in self._useful_sensors:
                    rolled = unit_df[s].rolling(win, min_periods=1)
                    feat[f"{s}_roll{win}_mean"] = rolled.mean().values
                    feat[f"{s}_roll{win}_std"]  = rolled.std().fillna(0).values
                    feat[f"{s}_roll{win}_min"]  = rolled.min().values
                    feat[f"{s}_roll{win}_max"]  = rolled.max().values

            # Lag features
            for lag in range(1, self.lag_steps + 1):
                for s in self._useful_sensors:
                    feat[f"{s}_lag{lag}"] = unit_df[s].shift(lag).fillna(method="bfill").values

            # Exponential smoothing
            for alpha in [0.1, 0.3]:
                for s in self._useful_sensors:
                    alpha_str = str(alpha).replace(".", "")
                    feat[f"{s}_ewm{alpha_str}"] = (
                        unit_df[s].ewm(alpha=alpha, adjust=False).mean().values
                    )

            # Linear trend slope (rolling 20-cycle window)
            for s in self._useful_sensors:
                slopes = []
                vals = unit_df[s].values
                for idx in range(len(vals)):
                    start = max(0, idx - 20)
                    window = vals[start : idx + 1]
                    if len(window) > 1:
                        slope = np.polyfit(range(len(window)), window, 1)[0]
                    else:
                        slope = 0.0
                    slopes.append(slope)
                feat[f"{s}_slope20"] = slopes

            # FFT amplitudes (computed over full unit trajectory)
            for s in self._useful_sensors:
                series = unit_df[s].values - unit_df[s].mean()
                n = len(series)
                amps = (2.0 / n) * np.abs(fft(series))[: n // 2]
                top_idx = np.argsort(amps)[-self.fft_top_n :][::-1]
                for k, fi in enumerate(top_idx):
                    feat[f"{s}_fft_amp{k+1}"] = amps[fi]

            # Cross-sensor ratios (physically meaningful pairs from literature)
            if self.include_cross_ratios:
                _safe_div = lambda a, b: a / (b + 1e-8)
                if "s_2" in self._useful_sensors and "s_3" in self._useful_sensors:
                    feat["s2_s3_ratio"] = _safe_div(unit_df["s_2"].values, unit_df["s_3"].values)
                if "s_7" in self._useful_sensors and "s_8" in self._useful_sensors:
                    feat["s7_s8_ratio"] = _safe_div(unit_df["s_7"].values, unit_df["s_8"].values)
                if "s_11" in self._useful_sensors and "s_12" in self._useful_sensors:
                    feat["s11_s12_ratio"] = _safe_div(unit_df["s_11"].values, unit_df["s_12"].values)
                if "s_9" in self._useful_sensors and "s_14" in self._useful_sensors:
                    feat["s9_s14_ratio"] = _safe_div(unit_df["s_9"].values, unit_df["s_14"].values)

            # Operating condition one-hot (if available)
            if "op_condition" in unit_df.columns:
                feat["op_condition"] = unit_df["op_condition"].values

            result_frames.append(feat)

        out = pd.concat(result_frames, ignore_index=True)

        # Drop any all-NaN columns that might arise
        out.dropna(axis=1, how="all", inplace=True)
        out.fillna(0, inplace=True)

        return out
