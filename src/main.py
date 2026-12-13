from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from src.utils.config import Config
from src.utils.logging import setup_logging

load_dotenv()

LOGGER = setup_logging(Config.LOGS_DIR, Config.LOG_LEVEL)


def _safe_run(stage_name: str, module_path: str) -> bool:
    LOGGER.info("=" * 60)
    LOGGER.info("STAGE: %s", stage_name)
    LOGGER.info("=" * 60)
    try:
        mod = __import__(module_path, fromlist=["run"])
        run_func = getattr(mod, "run", None)
        if callable(run_func):
            LOGGER.info("Executing %s.run()", module_path)
            t0 = time.time()
            run_func()
            elapsed = time.time() - t0
            LOGGER.info("Stage '%s' completed in %.2fs", stage_name, elapsed)
            return True
        else:
            LOGGER.warning("Module %s has no run() — skipping", module_path)
            return True
    except Exception as exc:
        LOGGER.error("Stage '%s' FAILED: %s — continuing pipeline", stage_name, exc)
        return False


def main():
    LOGGER.info("=" * 60)
    LOGGER.info("MATRISK AI ETL PIPELINE")
    LOGGER.info("Started at: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
    LOGGER.info("=" * 60)

    pipeline = [
        ("Extract raw data from APIs", "src.api_clients"),
        ("Parse FHWA bridge inventory", "src.data_extraction"),
        ("Feature engineering & dataset production", "src.features"),
        ("Data validation & quality report", "src.data_validation"),
        ("Load to PostgreSQL", "src.db_loader"),
        ("MLflow tracking & versioning", "src.mlflow_tracking"),
    ]

    results = {}
    for stage_name, module_path in pipeline:
        success = _safe_run(stage_name, module_path)
        results[stage_name] = "PASS" if success else "SKIP/FAIL"

    LOGGER.info("=" * 60)
    LOGGER.info("PIPELINE SUMMARY")
    LOGGER.info("=" * 60)
    all_pass = True
    for stage, status in results.items():
        LOGGER.info("  %-40s [%s]", stage, status)
        if status != "PASS":
            all_pass = False

    LOGGER.info("-" * 60)
    datasets = [
        "DS1_material_properties.csv",
        "DS2_commodity_prices_10yr.csv",
        "DS3_infrastructure_bridges.csv",
        "DS4_crossdomain_features_daily.csv",
        "DS5_element_prices_monthly.csv",
        "DS6_historical_failures.csv",
    ]
    for ds in datasets:
        path = Config.DATA_DIR / ds
        if path.exists():
            size_kb = path.stat().st_size / 1024
            LOGGER.info("  %-45s %8.1f KB", ds, size_kb)
        else:
            LOGGER.warning("  %-45s NOT FOUND", ds)

    LOGGER.info("=" * 60)
    LOGGER.info("Pipeline finished at: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
    LOGGER.info("Overall: %s", "ALL STAGES COMPLETED" if all_pass else "COMPLETED WITH WARNINGS")
    LOGGER.info("=" * 60)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
