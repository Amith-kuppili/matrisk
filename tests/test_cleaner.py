import pytest
import pandas as pd
import numpy as np
from src.data_validation.cleaner import (
    clean_dataset,
    _drop_duplicate_rows,
    _drop_key_duplicates,
    _drop_missing_required,
    _drop_all_null_columns,
    _fill_time_series_nulls,
)


class TestDuplicateHandling:
    def test_drop_exact_duplicates(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
        out = _drop_duplicate_rows(df, "DS2_commodity_prices_10yr")
        assert len(out) == 2

    def test_drop_key_duplicates(self):
        df = pd.DataFrame({"date": ["2020-01-01", "2020-01-01"], "commodity": ["Cu", "Cu"], "close": [1, 2]})
        out = _drop_key_duplicates(df, "DS2_commodity_prices_10yr")
        assert len(out) == 1
        assert out.iloc[0]["close"] == 1


class TestNullHandling:
    def test_drop_missing_required(self):
        df = pd.DataFrame({"material_id": ["mp-1", None, "mp-3"]})
        out = _drop_missing_required(df, "DS1_material_properties")
        assert len(out) == 2

    def test_drop_all_null_columns(self):
        df = pd.DataFrame({"keep": [1, 2], "empty": [np.nan, np.nan]})
        out = _drop_all_null_columns(df, "DS1_material_properties")
        assert "empty" not in out.columns

    def test_fill_time_series_nulls(self):
        df = pd.DataFrame({
            "commodity": ["Cu"] * 3 + ["Al"] * 3,
            "close": [1.0, 2.0, 3.0] * 2,
            "sma_21": [np.nan, np.nan, 1.5] + [np.nan, 2.5, np.nan],
        })
        out = _fill_time_series_nulls(df, "DS2_commodity_prices_10yr")
        assert out["sma_21"].isna().sum() == 0
        assert out.loc[0, "sma_21"] == 1.5  # warm-up NaNs backfilled within group


class TestCleanDataset:
    def test_ds5_removes_duplicate_date_element(self):
        df = pd.DataFrame({
            "date": ["2020-01-01", "2020-01-01", "2020-02-01"],
            "element": ["Fe", "Fe", "Fe"],
            "price_usd_per_kg": [0.1, 0.2, 0.3],
            "base_price": [0.12, 0.6, 0.12],
            "monthly_return": [0.0, 0.0, 0.1],
        })
        out = clean_dataset("DS5_element_prices_monthly", df)
        assert len(out) == 2
        assert out["price_usd_per_kg"].tolist() == [0.1, 0.3]

    def test_ds2_fills_warmup_nulls(self):
        df = pd.DataFrame({
            "date": pd.date_range("2020-01-01", periods=3),
            "commodity": ["Cu", "Cu", "Cu"],
            "open": [1.0, 1.1, 1.2],
            "close": [1.0, 1.1, 1.2],
            "daily_return": [np.nan, 0.1, 0.09],
            "sma_21": [np.nan, np.nan, 1.1],
            "volume": [10, 20, 30],
        })
        out = clean_dataset("DS2_commodity_prices_10yr", df)
        assert len(out) == 3
        assert out["daily_return"].isna().sum() == 0
        assert out["sma_21"].isna().sum() == 0
        assert out["sma_21"].iloc[0] == 1.1
