"""Data cleaning: duplicates and null-value handling for extracted datasets.

Reads raw extracted CSV files from ``data/extracted_data/``, applies a
per-dataset cleaning strategy (duplicate removal + null imputation) and
writes the cleaned result to ``data/cleaned/`` along with a cleaning report.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.utils.config import Config

LOGGER = logging.getLogger(__name__)

EXTRACTED_DIR = Config.DATA_DIR / "extracted_data"
CLEANED_DIR = Config.DATA_DIR / "cleaned"

# Columns that act as natural keys for each dataset (duplicate detection).
DATASET_KEYS: Dict[str, List[str]] = {
    "DS1_material_properties": ["material_id"],
    "DS2_commodity_prices_10yr": ["date", "commodity"],
    "DS3_infrastructure_bridges": ["bridge_id"],
    "DS4_crossdomain_features_daily": ["date", "commodity"],
    "DS5_element_prices_monthly": ["date", "element"],
    "DS6_historical_failures": ["event_id"],
}

# Columns that must not be null for a row to be usable.
REQUIRED_COLUMNS: Dict[str, List[str]] = {
    "DS1_material_properties": ["material_id"],
    "DS2_commodity_prices_10yr": ["date", "commodity", "open", "close"],
    "DS3_infrastructure_bridges": ["bridge_id"],
    "DS4_crossdomain_features_daily": ["date", "commodity"],
    "DS5_element_prices_monthly": ["date", "element", "price_usd_per_kg"],
    "DS6_historical_failures": ["event_id", "event_year"],
}

# Grouping columns for forward/backward fill of warm-up NaNs in time series.
FFILL_GROUPS: Dict[str, str] = {
    "DS2_commodity_prices_10yr": "commodity",
    "DS4_crossdomain_features_daily": "commodity",
    "DS5_element_prices_monthly": "element",
}

DATASETS = list(DATASET_KEYS.keys())


def _load_dataset(name: str) -> pd.DataFrame:
    path = EXTRACTED_DIR / f"{name}.csv"
    if not path.exists():
        LOGGER.warning("Extracted dataset %s not found at %s", name, path)
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    LOGGER.info("Loaded %s with %d rows", name, len(df))
    return df


def _drop_all_null_columns(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Drop columns that are entirely null (carry no information)."""
    all_null = df.columns[df.isna().all()]
    if len(all_null) > 0:
        LOGGER.warning("%s: dropping %d fully-null columns: %s", name, len(all_null), list(all_null))
        df = df.drop(columns=list(all_null))
    return df


def _drop_duplicate_rows(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Drop exact duplicate rows."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    if removed:
        LOGGER.info("%s: removed %d exact duplicate rows", name, removed)
    return df


def _drop_key_duplicates(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Drop rows that share the same natural key (keep first occurrence)."""
    keys = DATASET_KEYS[name]
    keys = [k for k in keys if k in df.columns]
    if not keys:
        return df
    before = len(df)
    df = df.drop_duplicates(subset=keys, keep="first").reset_index(drop=True)
    removed = before - len(df)
    if removed:
        LOGGER.warning("%s: removed %d duplicate rows on key %s", name, removed, keys)
    return df


def _drop_missing_required(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Drop rows where any required/identifier column is null."""
    required = [c for c in REQUIRED_COLUMNS.get(name, []) if c in df.columns]
    if not required:
        return df
    before = len(df)
    df = df.dropna(subset=required).reset_index(drop=True)
    removed = before - len(df)
    if removed:
        LOGGER.warning("%s: dropped %d rows with null required fields %s", name, removed, required)
    return df


def _fill_time_series_nulls(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Forward/backward fill warm-up NaNs within each group, then fill residual with 0."""
    group = FFILL_GROUPS.get(name)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if group not in df.columns:
        group = None
    for col in numeric_cols:
        if df[col].isna().any():
            if group is not None:
                df[col] = df.groupby(group)[col].transform(lambda s: s.ffill().bfill())
            df[col] = df[col].fillna(0)
    return df


def _fill_generic_nulls(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Fill remaining numeric nulls with median, categorical with mode."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            med = df[col].median()
            df[col] = df[col].fillna(med if not np.isnan(med) else 0)
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if df[col].isna().any():
            mode = df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown"
            df[col] = df[col].fillna(mode)
    return df


def clean_dataset(name: str, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Apply the full cleaning pipeline to a single extracted dataset.

    If ``df`` is provided it is cleaned in-memory (useful for tests);
    otherwise the dataset is loaded from the extracted-data directory.
    """
    if df is None:
        df = _load_dataset(name)
    if df is None or df.empty:
        return df

    df = _drop_duplicate_rows(df, name)
    df = _drop_key_duplicates(df, name)
    df = _drop_missing_required(df, name)
    df = _drop_all_null_columns(df, name)
    df = _fill_time_series_nulls(df, name)
    df = _fill_generic_nulls(df, name)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).reset_index(drop=True)

    return df


def _stats(df: pd.DataFrame) -> Dict[str, Any]:
    nulls = df.isna().sum()
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(nulls.sum()),
        "missing_pct": round(df.isna().mean().mean() * 100, 2),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def run_cleaning() -> Dict[str, Any]:
    LOGGER.info("=" * 60)
    LOGGER.info("DATA CLEANING (DUPLICATES & NULLS)")
    LOGGER.info("=" * 60)

    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "source_dir": str(EXTRACTED_DIR),
        "output_dir": str(CLEANED_DIR),
        "datasets": {},
    }

    for name in DATASETS:
        raw = _load_dataset(name)
        before_rows = len(raw)
        cleaned = clean_dataset(name)
        after_rows = len(cleaned)

        out_path = CLEANED_DIR / f"{name}.csv"
        cleaned.to_csv(out_path, index=False)

        before_missing = int(raw.isna().sum().sum()) if not raw.empty else 0
        before_dups = int(raw.duplicated().sum()) if not raw.empty else 0
        report["datasets"][name] = {
            "rows_before": before_rows,
            "rows_after": after_rows,
            "rows_removed": before_rows - after_rows,
            "missing_before": before_missing,
            "missing_after": int(cleaned.isna().sum().sum()),
            "duplicates_before": before_dups,
            "duplicates_after": int(cleaned.duplicated().sum()),
            "output": str(out_path),
            "stats": _stats(cleaned),
        }
        LOGGER.info("%s cleaned: %d → %d rows (removed %d)", name, before_rows, after_rows, before_rows - after_rows)

    report_path = Config.LOGS_DIR / "cleaning_report.json"
    with report_path.open("w", encoding="utf8") as fp:
        json.dump(report, fp, indent=2, default=str)
    LOGGER.info("Cleaning report saved to %s", report_path)

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_cleaning()
