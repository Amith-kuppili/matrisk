import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from sqlalchemy import create_engine, text, inspect

from src.utils.config import Config

LOGGER = logging.getLogger(__name__)


def _get_engine():
    db_url = Config.DB_URL
    if not db_url or "postgresql" not in db_url:
        LOGGER.warning("No valid DB_URL configured — skipping DB load")
        return None
    try:
        engine = create_engine(db_url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        LOGGER.info("Connected to database successfully")
        return engine
    except Exception as exc:
        LOGGER.warning("Could not connect to database: %s", exc)
        return None


DATASET_TABLES = {
    "DS1_material_properties": "matrisk.material_properties",
    "DS2_commodity_prices_10yr": "matrisk.commodity_prices",
    "DS3_infrastructure_bridges": "matrisk.infrastructure_bridges",
    "DS4_crossdomain_features_daily": "matrisk.crossdomain_features",
    "DS5_element_prices_monthly": "matrisk.element_prices",
    "DS6_historical_failures": "matrisk.historical_failures",
}


def _ensure_schema(engine) -> None:
    try:
        with engine.connect() as conn:
            conn.execute(text("CREATE SCHEMA IF NOT EXISTS matrisk"))
            conn.commit()
        LOGGER.info("Ensured schema 'matrisk' exists")
    except Exception as exc:
        LOGGER.warning("Could not create schema: %s", exc)


def _load_csv(dataset_name: str) -> Optional[pd.DataFrame]:
    path = Config.DATA_DIR / f"{dataset_name}.csv"
    if path.exists():
        df = pd.read_csv(path, low_memory=False)
        LOGGER.info("Loaded %s: %d rows", dataset_name, len(df))
        return df
    LOGGER.warning("Dataset %s not found at %s", dataset_name, path)
    return None


def run_db_load() -> Dict[str, int]:
    LOGGER.info("=" * 60)
    LOGGER.info("DATABASE LOADER")
    LOGGER.info("=" * 60)

    engine = _get_engine()
    if engine is None:
        LOGGER.info("Database not available — writing SQL files instead")
        return _write_sql_files()

    _ensure_schema(engine)
    results = {}

    for dataset_name, table_name in DATASET_TABLES.items():
        df = _load_csv(dataset_name)
        if df is None or df.empty:
            results[dataset_name] = 0
            continue
        try:
            df.to_sql(
                table_name.split(".")[-1],
                engine,
                schema="matrisk",
                if_exists="replace",
                index=False,
                method="multi",
                chunksize=1000,
            )
            results[dataset_name] = len(df)
            LOGGER.info("Loaded %d rows into %s", len(df), table_name)
        except Exception as exc:
            LOGGER.warning("Failed to load %s into %s: %s", dataset_name, table_name, exc)
            results[dataset_name] = -1

    LOGGER.info("DB load complete: %s", results)
    return results


def _write_sql_files() -> Dict[str, int]:
    LOGGER.info("Writing SQL insertion scripts as DB is unavailable")
    results = {}
    for dataset_name, table_name in DATASET_TABLES.items():
        df = _load_csv(dataset_name)
        if df is None or df.empty:
            results[dataset_name] = 0
            continue
        sql_path = Config.PROCESSED_DIR / f"{dataset_name}_insert.sql"
        try:
            with sql_path.open("w", encoding="utf8") as fp:
                fp.write(f"-- Insert script for {table_name}\n")
                fp.write(f"INSERT INTO {table_name} ({', '.join(df.columns)}) VALUES\n")
                for _, row in df.iterrows():
                    vals = []
                    for v in row:
                        if pd.isna(v):
                            vals.append("NULL")
                        elif isinstance(v, (int, float)):
                            vals.append(str(v))
                        else:
                            vals.append(f"'{str(v).replace(chr(39), chr(39)+chr(39))}'")
                    fp.write(f"({', '.join(vals)}),\n")
                fp.write(";\n")
            LOGGER.info("SQL script written to %s", sql_path)
            results[dataset_name] = len(df)
        except Exception as exc:
            LOGGER.warning("Failed to write SQL for %s: %s", dataset_name, exc)
            results[dataset_name] = -1
    return results


if __name__ == "__main__":
    run_db_load()
