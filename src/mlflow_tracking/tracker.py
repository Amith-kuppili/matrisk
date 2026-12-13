import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import pandas as pd

from src.utils.config import Config

LOGGER = logging.getLogger(__name__)


def _safe_import_mlflow():
    try:
        import mlflow
        return mlflow
    except ImportError:
        return None


def _compute_stats(df: pd.DataFrame) -> Dict[str, Any]:
    stats = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "missing_pct": round(df.isna().mean().mean() * 100, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_cols": int(len(df.select_dtypes(include=["number"]).columns)),
        "categorical_cols": int(len(df.select_dtypes(exclude=["number"]).columns)),
    }
    return stats


def _get_dataset_version() -> str:
    return datetime.now().strftime("v%Y%m%d_%H%M%S")


def _write_metadata(datasets: Dict[str, pd.DataFrame]) -> str:
    version = _get_dataset_version()
    metadata = {
        "version": version,
        "timestamp": datetime.now().isoformat(),
        "pipeline": "MatRisk AI ETL",
        "datasets": {},
    }
    for name, df in datasets.items():
        metadata["datasets"][name] = _compute_stats(df)

    meta_path = Config.FEATURES_DIR / f"dataset_metadata_{version}.json"
    with meta_path.open("w", encoding="utf8") as fp:
        json.dump(metadata, fp, indent=2)
    LOGGER.info("Dataset metadata written to %s", meta_path)
    return version


LOADED_DATASETS: Dict[str, pd.DataFrame] = {}


def _load_datasets() -> Dict[str, pd.DataFrame]:
    if LOADED_DATASETS:
        return LOADED_DATASETS

    dataset_names = [
        "DS1_material_properties",
        "DS2_commodity_prices_10yr",
        "DS3_infrastructure_bridges",
        "DS4_crossdomain_features_daily",
        "DS5_element_prices_monthly",
        "DS6_historical_failures",
    ]

    for name in dataset_names:
        path = Config.DATA_DIR / f"{name}.csv"
        if path.exists():
            LOADED_DATASETS[name] = pd.read_csv(path, low_memory=False)
            LOGGER.info("Loaded %s for MLflow tracking: %d rows", name, len(LOADED_DATASETS[name]))
    return LOADED_DATASETS


def run_mlflow() -> Dict[str, Any]:
    LOGGER.info("=" * 60)
    LOGGER.info("MLFLOW TRACKING")
    LOGGER.info("=" * 60)

    datasets = _load_datasets()
    if not datasets:
        LOGGER.warning("No datasets found for MLflow tracking")
        return {"status": "no_datasets"}

    version = _write_metadata(datasets)

    mlflow = _safe_import_mlflow()
    if mlflow is None:
        LOGGER.info("MLflow not installed — writing metadata file only")
        summary = {"version": version, "datasets": {n: _compute_stats(df) for n, df in datasets.items()}}
        summary_path = Config.FEATURES_DIR / "mlflow_summary.json"
        with summary_path.open("w", encoding="utf8") as fp:
            json.dump(summary, fp, indent=2)
        return summary

    try:
        mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
        experiment_name = "matrisk_etl"
        try:
            mlflow.create_experiment(experiment_name)
        except Exception:
            pass
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name=f"etl_{version}") as run:
            mlflow.log_param("dataset_version", version)
            mlflow.log_param("pipeline_timestamp", datetime.now().isoformat())

            for name, df in datasets.items():
                stats = _compute_stats(df)
                mlflow.log_metric(f"{name}_rows", stats["rows"])
                mlflow.log_metric(f"{name}_columns", stats["columns"])
                mlflow.log_metric(f"{name}_missing_pct", stats["missing_pct"])

            total_rows = sum(len(df) for df in datasets.values())
            total_cols = sum(len(df.columns) for df in datasets.values())
            mlflow.log_metric("total_rows", total_rows)
            mlflow.log_metric("total_columns", total_cols)
            mlflow.log_metric("dataset_count", len(datasets))

            for name, df in datasets.items():
                csv_path = Config.FEATURES_DIR / f"{name}.csv"
                df.to_csv(csv_path, index=False)
                mlflow.log_artifact(str(csv_path), artifact_path="datasets")

            LOGGER.info("MLflow run %s complete: %s", run.info.run_id, version)
            return {"run_id": run.info.run_id, "version": version, "status": "logged"}

    except Exception as exc:
        LOGGER.warning("MLflow tracking failed: %s — metadata saved to JSON", exc)
        summary = {"version": version, "status": "metadata_only", "datasets": {n: _compute_stats(df) for n, df in datasets.items()}}
        return summary
