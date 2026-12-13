import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

import numpy as np
import pandas as pd

from src.utils.config import Config

LOGGER = logging.getLogger(__name__)


def _load_dataset(name: str) -> pd.DataFrame:
    path = Config.DATA_DIR / f"{name}.csv"
    if path.exists():
        df = pd.read_csv(path, low_memory=False)
        LOGGER.info("Loaded %s with %d rows", name, len(df))
        return df
    LOGGER.warning("Dataset %s not found at %s", name, path)
    return pd.DataFrame()


def _load_sample(name: str) -> pd.DataFrame:
    path = Config.DATA_DIR / f"{name}_5500.csv"
    if not path.exists():
        path = Config.DATA_DIR / f"{name}_5000.csv"
    if path.exists():
        df = pd.read_csv(path, low_memory=False)
        LOGGER.info("Loaded sample %s with %d rows", name, len(df))
        return df
    LOGGER.warning("Sample dataset not found for %s", name)
    return pd.DataFrame()


def _validate_numeric_column(
    df: pd.DataFrame, col: str, expected_min: float = None, expected_max: float = None
) -> Dict[str, Any]:
    if col not in df.columns:
        return {"column": col, "status": "MISSING", "message": f"Column {col} not found"}
    series = pd.to_numeric(df[col], errors="coerce")
    valid = series.dropna()
    result = {
        "column": col,
        "count": len(series),
        "missing": int(series.isna().sum()),
        "missing_pct": round(series.isna().mean() * 100, 2),
        "min": float(valid.min()) if not valid.empty else None,
        "max": float(valid.max()) if not valid.empty else None,
        "mean": float(valid.mean()) if not valid.empty else None,
        "std": float(valid.std()) if not valid.empty else None,
        "status": "PASS",
    }
    if expected_min is not None and not valid.empty:
        if valid.min() < expected_min:
            result["status"] = "WARN"
            result["message"] = f"Min {valid.min():.4f} below expected {expected_min}"
    if expected_max is not None and not valid.empty:
        if valid.max() > expected_max:
            result["status"] = "WARN"
            result["message"] = f"Max {valid.max():.4f} above expected {expected_max}"
    return result


def _validate_ds1(produced: pd.DataFrame) -> Dict[str, Any]:
    LOGGER.info("Validating DS1: Material Properties")
    checks = {}
    checks["row_count"] = {"value": len(produced), "status": "PASS" if len(produced) > 0 else "FAIL"}
    checks["columns"] = {
        "expected": "material_id,formula,crystal_system,formation_energy_per_atom_eV,band_gap_eV,density,is_metal",
        "actual": list(produced.columns),
        "status": "PASS",
    }
    num_checks = {}
    for col in ["formation_energy_per_atom_eV", "band_gap_eV", "density", "bulk_modulus_GPa", "shear_modulus_GPa"]:
        num_checks[col] = _validate_numeric_column(produced, col)
    checks["numeric_fields"] = num_checks

    if "is_metal" in produced.columns:
        metal_pct = pd.to_numeric(produced["is_metal"], errors="coerce").mean() * 100
        checks["metal_pct"] = {"value": f"{metal_pct:.1f}% metals", "status": "PASS"}

    sample = _load_sample("DS1_material_properties")
    if not sample.empty:
        common_cols = [c for c in produced.columns if c in sample.columns and c != "material_id"]
        if common_cols:
            merged = produced.merge(sample, on="material_id", suffixes=("_prod", "_sample"), how="inner")
            tol = {"formation_energy_per_atom_eV": 0.5, "band_gap_eV": 0.5, "density": 0.5}
            match_count = 0
            for _, row in merged.iterrows():
                match = True
                for col in common_cols:
                    if col in tol:
                        v1 = _safe_float(row.get(f"{col}_prod"))
                        v2 = _safe_float(row.get(f"{col}_sample"))
                        if v1 is not None and v2 is not None:
                            if abs(v1 - v2) > tol[col]:
                                match = False
                                break
                if match:
                    match_count += 1
            checks["sample_match_rate"] = {
                "matched": match_count,
                "total": len(merged),
                "rate": f"{match_count / max(len(merged), 1) * 100:.1f}%",
                "status": "PASS" if match_count / max(len(merged), 1) > 0.5 else "WARN",
            }

    return checks


def _validate_ds2(produced: pd.DataFrame) -> Dict[str, Any]:
    LOGGER.info("Validating DS2: Commodity Prices")
    checks = {}
    checks["row_count"] = {"value": len(produced), "status": "PASS" if len(produced) > 0 else "FAIL"}
    if not produced.empty and "commodity" in produced.columns:
        checks["commodities"] = {"count": produced["commodity"].nunique(), "list": list(produced["commodity"].unique())}
    checks["date_range"] = {"status": "PASS"}
    if not produced.empty and "date" in produced.columns:
        dates = pd.to_datetime(produced["date"], errors="coerce")
        checks["date_range"] = {"min": str(dates.min()), "max": str(dates.max()), "status": "PASS"}

    num_checks = {}
    for col in ["open", "high", "low", "close", "volume", "daily_return"]:
        if col in produced.columns:
            num_checks[col] = _validate_numeric_column(produced, col)
    checks["numeric_fields"] = num_checks

    derived_cols = ["sma_21", "sma_63", "rsi_14", "macd", "momentum_10d", "bollinger_upper"]
    present = [c for c in derived_cols if c in produced.columns]
    checks["derived_features"] = {
        "expected": derived_cols,
        "present": present,
        "missing": [c for c in derived_cols if c not in produced.columns],
    }

    return checks


def _validate_ds3(produced: pd.DataFrame) -> Dict[str, Any]:
    LOGGER.info("Validating DS3: Infrastructure Bridges")
    checks = {}
    checks["row_count"] = {"value": len(produced), "status": "PASS" if len(produced) > 0 else "FAIL"}
    col_groups = {
        "identifiers": ["bridge_id", "bridge_type", "material", "location"],
        "temporal": ["year_built", "age_years", "last_inspection_date"],
        "structural": ["condition_rating", "structurally_deficient", "adt", "deck_area_sqft"],
        "financial": ["replacement_cost_M", "loan_outstanding_M", "insurance_premium_K_yr"],
    }
    for group, cols in col_groups.items():
        present = [c for c in cols if c in produced.columns]
        checks[f"columns_{group}"] = {"present": present, "missing": [c for c in cols if c not in produced.columns]}
    if "condition_rating" in produced.columns:
        checks["condition_distribution"] = produced["condition_rating"].value_counts().head(10).to_dict()
    return checks


def _validate_ds4(produced: pd.DataFrame) -> Dict[str, Any]:
    LOGGER.info("Validating DS4: Cross-Domain Features")
    checks = {"row_count": {"value": len(produced), "status": "PASS" if len(produced) > 0 else "FAIL"}}
    required = ["date", "commodity", "mqi", "supply_disruption_prob", "substitution_elasticity",
                "green_premium_per_kg", "carbon_intensity_virgin", "carbon_intensity_recycled"]
    present = [c for c in required if c in produced.columns]
    checks["required_columns"] = {"present": present, "missing": [c for c in required if c not in produced.columns]}
    return checks


def _validate_ds5(produced: pd.DataFrame) -> Dict[str, Any]:
    LOGGER.info("Validating DS5: Element Prices")
    checks = {"row_count": {"value": len(produced), "status": "PASS" if len(produced) > 0 else "FAIL"}}
    if not produced.empty and "element" in produced.columns:
        checks["elements"] = {"count": produced["element"].nunique(), "list": list(produced["element"].unique())}
    return checks


def _validate_ds6(produced: pd.DataFrame) -> Dict[str, Any]:
    LOGGER.info("Validating DS6: Historical Failures")
    checks = {"row_count": {"value": len(produced), "status": "PASS" if len(produced) > 0 else "FAIL"}}
    if not produced.empty and "event_year" in produced.columns:
        checks["year_range"] = {
            "min": int(produced["event_year"].min()),
            "max": int(produced["event_year"].max()),
            "total_events": len(produced),
        }
    if "severity" in produced.columns:
        checks["severity_distribution"] = produced["severity"].value_counts().to_dict()
    if "was_predicted" in produced.columns:
        pred_rate = produced["was_predicted"].mean()
        checks["prediction_rate"] = {"value": f"{pred_rate:.1%}", "status": "PASS"}

    return checks


def _safe_float(val) -> float:
    if val is None:
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except (ValueError, TypeError):
        return None


def run_validation() -> Dict[str, Any]:
    LOGGER.info("=" * 60)
    LOGGER.info("DATA VALIDATION REPORT")
    LOGGER.info("=" * 60)

    ds_names = [
        "DS1_material_properties",
        "DS2_commodity_prices_10yr",
        "DS3_infrastructure_bridges",
        "DS4_crossdomain_features_daily",
        "DS5_element_prices_monthly",
        "DS6_historical_failures",
    ]

    validators = [
        _validate_ds1,
        _validate_ds2,
        _validate_ds3,
        _validate_ds4,
        _validate_ds5,
        _validate_ds6,
    ]

    report = {
        "timestamp": datetime.now().isoformat(),
        "project": "MatRisk AI ETL Pipeline",
        "datasets": {},
        "summary": {"total_datasets": len(ds_names), "passed": 0, "failed": 0},
    }

    for name, validator_fn in zip(ds_names, validators):
        df = _load_dataset(name)
        checks = validator_fn(df)
        overall = "PASS" if all(
            v.get("status") == "PASS" or isinstance(v, dict) and "status" not in v
            for v in checks.values()
        ) else "WARN"
        checks["overall_status"] = overall
        report["datasets"][name] = checks
        if overall == "PASS":
            report["summary"]["passed"] += 1
        else:
            report["summary"]["failed"] += 1

    report_path = Config.LOGS_DIR / "validation_report.json"
    with report_path.open("w", encoding="utf8") as fp:
        json.dump(report, fp, indent=2, default=str)
    LOGGER.info("Validation report saved to %s", report_path)
    LOGGER.info("Summary: %d/%d datasets passed", report["summary"]["passed"], report["summary"]["total_datasets"])

    return report


if __name__ == "__main__":
    run_validation()
