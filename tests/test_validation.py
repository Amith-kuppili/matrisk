import pytest
import pandas as pd
import numpy as np
from src.data_validation.validator import (
    _validate_numeric_column,
    _validate_ds1,
    _validate_ds2,
)


class TestNumericValidation:
    def test_valid_column(self):
        df = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
        result = _validate_numeric_column(df, "value", 0, 10)
        assert result["status"] == "PASS"
        assert result["count"] == 3
        assert result["missing"] == 0

    def test_missing_values(self):
        df = pd.DataFrame({"value": [1.0, None, 3.0]})
        result = _validate_numeric_column(df, "value")
        assert result["missing"] == 1

    def test_missing_column(self):
        df = pd.DataFrame({"a": [1, 2]})
        result = _validate_numeric_column(df, "missing")
        assert result["status"] == "MISSING"

    def test_out_of_range(self):
        df = pd.DataFrame({"value": [0.001, 0.5, 100.0]})
        result = _validate_numeric_column(df, "value", 0.01, 50)
        assert result["status"] == "WARN"


class TestDS1Validation:
    def test_validate_empty(self):
        df = pd.DataFrame()
        result = _validate_ds1(df)
        assert result["row_count"]["status"] == "FAIL"

    def test_validate_with_data(self):
        df = pd.DataFrame({
            "material_id": ["mp-1", "mp-2"],
            "formula": ["Fe2O3", "Al2O3"],
            "crystal_system": ["cubic", "hexagonal"],
            "formation_energy_per_atom_eV": [-1.5, -2.0],
            "band_gap_eV": [2.1, 0.0],
            "density": [5.2, 3.9],
            "is_metal": [0, 1],
        })
        result = _validate_ds1(df)
        assert result["row_count"]["status"] == "PASS"
        assert "formation_energy_per_atom_eV" in result["numeric_fields"]


class TestDS2Validation:
    def test_validate_with_data(self):
        df = pd.DataFrame({
            "date": ["2020-01-01", "2020-01-02"],
            "commodity": ["Copper", "Copper"],
            "close": [8500, 8600],
            "volume": [1000, 2000],
            "daily_return": [0.0, 0.0117],
        })
        result = _validate_ds2(df)
        assert result["row_count"]["status"] == "PASS"
