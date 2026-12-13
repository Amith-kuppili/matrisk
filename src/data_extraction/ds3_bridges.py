import logging
from pathlib import Path

from src.utils.config import Config
from src.data_extraction.fhwa_parser import run as fhwa_run

LOGGER = logging.getLogger(__name__)
DATA_DIR = Config.RAW_DIR


def run() -> None:
    LOGGER.info("=== DS3: Infrastructure Bridges Extraction ===")
    try:
        records = fhwa_run()
        LOGGER.info("DS3 extracted %d bridge records", len(records))
    except Exception as exc:
        LOGGER.error("DS3 bridge extraction failed: %s", exc)


if __name__ == "__main__":
    run()
