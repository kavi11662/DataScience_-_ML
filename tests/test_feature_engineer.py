"""
tests/test_feature_engineer.py
──────────────────────────────
Unit tests for the FeatureEngineer transformer.
Run: pytest tests/ -v --cov=src
"""

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import FeatureEngineer


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """
    Minimal synthetic C-MAPSS-like DataFrame for testing.
    2 engines × 50 cycles, 21 sensors + 3 settings.
    """
    rng = np.random.default_rng(42)
    rows = []
    for unit_id in [1, 2]:
        for cycle in range(1, 51):
            row = {
                "unit_id": unit_id,
                "cycle": cycle,
                "setting_1": rng.uniform(0, 1),
                "setting_2": rng.uniform(0, 1),
                "setting_3": rng.uniform(0, 1),
            }
            for i in range(1, 22):
                # Simulate gentle degradation trend
                row[f"s_{i}"] = rng.normal(loc=float(i), scale=0.2) + cycle * 0.01
            rows.append(row)
    return pd.DataFrame(rows)


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestFeatureEngineer:

    def test_fit_transform_returns_dataframe(self, synthetic_df):
        fe = FeatureEngineer(
            config_path="nonexistent_config.yaml",   # Falls back to defaults
            rolling_windows=[5, 10],
            lag_steps=3,
            fft_top_n=3,
        )
        result = fe.fit_transform(synthetic_df)
        assert isinstance(result, pd.DataFrame), "Output should be a DataFrame"

    def test_output_row_count_matches_input(self, synthetic_df):
        fe = FeatureEngineer(
            config_path="nonexistent_config.yaml",
            rolling_windows=[5],
            lag_steps=2,
            fft_top_n=2,
        )
        result = fe.fit_transform(synthetic_df)
        assert len(result) == len(synthetic_df), "Row count should be preserved"

    def test_no_nans_in_output(self, synthetic_df):
        fe = FeatureEngineer(
            config_path="nonexistent_config.yaml",
            rolling_windows=[5, 10],
            lag_steps=3,
            fft_top_n=3,
        )
        result = fe.fit_transform(synthetic_df)
        nan_cols = result.columns[result.isnull().any()].tolist()
        assert len(nan_cols) == 0, f"NaN values found in columns: {nan_cols}"

    def test_feature_count_above_minimum(self, synthetic_df):
        fe = FeatureEngineer(
            config_path="nonexistent_config.yaml",
            rolling_windows=[5, 10, 20, 30],
            lag_steps=12,
            fft_top_n=5,
        )
        result = fe.fit_transform(synthetic_df)
        # Should produce well above 120 features
        assert result.shape[1] > 120, f"Expected >120 features, got {result.shape[1]}"

    def test_transform_without_fit_raises(self, synthetic_df):
        fe = FeatureEngineer(config_path="nonexistent_config.yaml")
        with pytest.raises(RuntimeError, match="fit"):
            fe.transform(synthetic_df)

    def test_feature_names_populated_after_fit(self, synthetic_df):
        fe = FeatureEngineer(
            config_path="nonexistent_config.yaml",
            rolling_windows=[5],
            lag_steps=2,
            fft_top_n=2,
        )
        fe.fit(synthetic_df)
        assert len(fe.feature_names) > 0
        assert fe.n_features == len(fe.feature_names)

    def test_rolling_feature_present(self, synthetic_df):
        fe = FeatureEngineer(
            config_path="nonexistent_config.yaml",
            rolling_windows=[10],
            lag_steps=1,
            fft_top_n=1,
        )
        result = fe.fit_transform(synthetic_df)
        roll_cols = [c for c in result.columns if "roll10" in c]
        assert len(roll_cols) > 0, "Rolling features should be present"

    def test_lag_feature_present(self, synthetic_df):
        fe = FeatureEngineer(
            config_path="nonexistent_config.yaml",
            rolling_windows=[5],
            lag_steps=5,
            fft_top_n=1,
        )
        result = fe.fit_transform(synthetic_df)
        lag_cols = [c for c in result.columns if "_lag" in c]
        assert len(lag_cols) > 0, "Lag features should be present"

    def test_fft_feature_present(self, synthetic_df):
        fe = FeatureEngineer(
            config_path="nonexistent_config.yaml",
            rolling_windows=[5],
            lag_steps=1,
            fft_top_n=3,
        )
        result = fe.fit_transform(synthetic_df)
        fft_cols = [c for c in result.columns if "_fft_amp" in c]
        assert len(fft_cols) > 0, "FFT amplitude features should be present"

    def test_cross_ratio_features_present(self, synthetic_df):
        fe = FeatureEngineer(
            config_path="nonexistent_config.yaml",
            rolling_windows=[5],
            lag_steps=1,
            fft_top_n=1,
            include_cross_ratios=True,
        )
        result = fe.fit_transform(synthetic_df)
        ratio_cols = [c for c in result.columns if "_ratio" in c]
        assert len(ratio_cols) > 0, "Cross-sensor ratio features should be present"

    def test_deterministic_output(self, synthetic_df):
        """Same input should produce identical output."""
        fe1 = FeatureEngineer(config_path="nonexistent_config.yaml",
                               rolling_windows=[5], lag_steps=2, fft_top_n=2)
        fe2 = FeatureEngineer(config_path="nonexistent_config.yaml",
                               rolling_windows=[5], lag_steps=2, fft_top_n=2)
        r1 = fe1.fit_transform(synthetic_df)
        r2 = fe2.fit_transform(synthetic_df)
        pd.testing.assert_frame_equal(r1.reset_index(drop=True),
                                       r2.reset_index(drop=True))
