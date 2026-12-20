"""Read-only dataset preview endpoints used by the project UI.

These endpoints are public (no JWT) because they only expose a few rows of
the local datasets for the demonstration pages.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Query

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

router = APIRouter()

# key -> (file name, title, short description, columns shown in the UI)
CATALOG: Dict[str, Dict[str, Any]] = {
    "DS1": {
        "file": "DS1_material_properties.csv",
        "title": "DS1 — Material properties",
        "description": (
            "Crystal structure, chemistry and mechanical properties of "
            "inorganic materials from the Materials Project."
        ),
        "columns": [
            "material_id", "formula", "crystal_system",
            "formation_energy_per_atom_eV", "band_gap_eV", "density",
        ],
    },
    "DS2": {
        "file": "DS2_commodity_prices_10yr.csv",
        "title": "DS2 — Commodity prices (10 years)",
        "description": (
            "Daily open, close and volume for industrial commodities, "
            "with derived returns and volatility."
        ),
        "columns": [
            "date", "commodity", "close", "daily_return",
            "volatility_21d_ann",
        ],
    },
    "DS3": {
        "file": "DS3_infrastructure_bridges.csv",
        "title": "DS3 — Infrastructure bridges",
        "description": (
            "Bridge inventory with age, corrosion, condition rating and "
            "financial exposure."
        ),
        "columns": [
            "bridge_id", "material", "year_built", "condition_rating",
            "corrosion_rate_mm_yr",
        ],
    },
    "DS4": {
        "file": "DS4_crossdomain_features_daily.csv",
        "title": "DS4 — Cross-domain features",
        "description": (
            "Daily material quality index, supply disruption risk, "
            "substitution elasticity and carbon metrics."
        ),
        "columns": [
            "date", "commodity", "mqi", "supply_disruption_prob",
            "green_premium_per_kg",
        ],
    },
    "DS5": {
        "file": "DS5_element_prices_monthly.csv",
        "title": "DS5 — Element prices (monthly)",
        "description": (
            "Monthly price per kilogram for chemical elements, with "
            "base price and return."
        ),
        "columns": [
            "date", "element", "price_usd_per_kg", "monthly_return",
        ],
    },
    "DS6": {
        "file": "DS6_historical_failures.csv",
        "title": "DS6 — Historical failures",
        "description": (
            "Past structural failures with material, failure mode, "
            "severity and loss ratio."
        ),
        "columns": [
            "event_id", "event_year", "structure_type", "failure_mode",
            "severity", "loss_ratio",
        ],
    },
}


def _dataset_file(key: str) -> Path:
    entry = CATALOG.get(key.upper())
    if entry is None:
        raise HTTPException(status_code=404, detail="Unknown dataset")
    path = DATA_DIR / entry["file"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset file not found")
    return path


def _row_count(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        return max(sum(1 for _ in fp) - 1, 0)


@router.get("/catalog")
async def catalog() -> List[Dict[str, Any]]:
    """List datasets with row counts and the columns shown in the UI."""
    items = []
    for key, entry in CATALOG.items():
        path = DATA_DIR / entry["file"]
        items.append({
            "key": key,
            "title": entry["title"],
            "description": entry["description"],
            "columns": entry["columns"],
            "rows": _row_count(path) if path.exists() else 0,
        })
    return items


@router.get("/preview/{dataset}")
async def preview(
    dataset: str,
    limit: int = Query(8, ge=1, le=25),
    columns: str | None = Query(
        None, description="Comma-separated column names; defaults to the catalog columns"
    ),
) -> Dict[str, Any]:
    """Return the first rows of a dataset for a small preview table."""
    path = _dataset_file(dataset)
    entry = CATALOG[dataset.upper()]

    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        header = reader.fieldnames or []

        wanted = entry["columns"]
        if columns:
            requested = [c.strip() for c in columns.split(",") if c.strip()]
            wanted = [c for c in requested if c in header]

        rows: List[Dict[str, Any]] = []
        for record in reader:
            rows.append({c: record.get(c) for c in wanted})
            if len(rows) >= limit:
                break

    return {
        "key": dataset.upper(),
        "title": entry["title"],
        "total_columns": len(header),
        "columns": wanted,
        "rows": rows,
    }


@router.get("/charts")
async def charts() -> Dict[str, Any]:
    """Return chart-ready summaries from existing dataset and OOF files."""
    datasets = []
    for key, entry in CATALOG.items():
        path = DATA_DIR / entry["file"]
        datasets.append({
            "key": key,
            "label": entry["title"],
            "rows": _row_count(path) if path.exists() else 0,
        })

    model_metrics = []
    for name, filename in (
        ("XGBoost", "xgboost_metrics.json"),
        ("LightGBM", "lightgbm_metrics.json"),
    ):
        path = MODEL_DIR / filename
        if path.exists():
            data = json.loads(path.read_text(encoding="utf8"))
            model_metrics.append({
                "name": name,
                "rmse": round(data.get("rmse", 0), 4),
                "mae": round(data.get("mae", 0), 4),
                "r2": round(data.get("r2", 0), 4),
            })

    meta_path = MODEL_DIR / "meta_optuna_summary.json"
    if meta_path.exists():
        data = json.loads(meta_path.read_text(encoding="utf8"))
        model_metrics.append({
            "name": "Meta Ridge",
            "rmse": round(data.get("final_rmse", 0), 4),
            "mae": round(data.get("final_mae", 0), 4),
            "r2": round(data.get("final_r2", 0), 4),
        })

    predictions = []
    oof_path = MODEL_DIR / "meta_oof.csv"
    if oof_path.exists():
        with oof_path.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            for index, row in enumerate(reader):
                if index >= 250:
                    break
                try:
                    predictions.append({
                        "target": float(row["target"]),
                        "predicted": float(row["pred"]),
                    })
                except (KeyError, TypeError, ValueError):
                    continue

    return {
        "datasets": datasets,
        "model_metrics": model_metrics,
        "predictions": predictions,
    }


@router.get("/metrics")
async def metrics() -> Dict[str, Any]:
    """Model evaluation metrics from the training runs."""
    result: Dict[str, Any] = {"models": []}
    files = {
        "XGBoost": MODEL_DIR / "xgboost_metrics.json",
        "LightGBM": MODEL_DIR / "lightgbm_metrics.json",
    }
    for name, path in files.items():
        if path.exists():
            data = json.loads(path.read_text(encoding="utf8"))
            result["models"].append({
                "name": name,
                "rmse": round(data.get("rmse", 0), 4),
                "mae": round(data.get("mae", 0), 4),
                "r2": round(data.get("r2", 0), 4),
            })

    meta_path = MODEL_DIR / "meta_optuna_summary.json"
    if meta_path.exists():
        data = json.loads(meta_path.read_text(encoding="utf8"))
        result["models"].append({
            "name": "Meta Ridge",
            "rmse": round(data.get("final_rmse", 0), 4),
            "mae": round(data.get("final_mae", 0), 4),
            "r2": round(data.get("final_r2", 0), 4),
        })
        result["meta_trials"] = data.get("n_trials", 0)

    return result
