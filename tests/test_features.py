import pytest
import pandas as pd
import numpy as np
from src.features.engineering import (
    build_ds2, build_ds3, build_ds4, build_ds5, build_ds6,
    _compute_rsi,
)


class TestDS2:
    def test_build_ds2_loads_from_sample(self):
        df = build_ds2()
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert "date" in df.columns
            assert "commodity" in df.columns
            assert "close" in df.columns

    def test_rsi_calculation(self):
        prices = pd.Series([100 + i * 2 for i in range(30)])
        rsi = _compute_rsi(prices, 14)
        assert len(rsi) == 30
        assert rsi.iloc[-1] > 50


class TestDS3:
    def test_build_ds3_loads(self):
        df = build_ds3()
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert "bridge_id" in df.columns
            assert "material" in df.columns
            assert "condition_rating" in df.columns


class TestDS4:
    def test_build_ds4_creates_features(self):
        ds2 = pd.DataFrame({
            "date": pd.date_range("2020-01-01", periods=100),
            "commodity": ["Copper"] * 100,
        })
        ds1 = pd.DataFrame()
        ds3 = pd.DataFrame()
        df = build_ds4(ds2, ds1, ds3)
        assert not df.empty
        assert "mqi" in df.columns
        assert "supply_disruption_prob" in df.columns
        assert "herfindahl_index" in df.columns


class TestDS5:
    def test_build_ds5_with_empty_ds2(self):
        df = build_ds5(pd.DataFrame())
        assert isinstance(df, pd.DataFrame)


class TestDS6:
    def test_build_ds6_with_empty_ds3(self):
        df = build_ds6(pd.DataFrame())
        assert isinstance(df, pd.DataFrame)
