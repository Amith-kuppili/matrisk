import logging
from pathlib import Path

from src.utils.config import Config
from src.data_extraction.munich_re_parser import run as munich_re_run

LOGGER = logging.getLogger(__name__)
DATA_DIR = Config.RAW_DIR


def run() -> None:
    LOGGER.info("=== DS6: Historical Failures Extraction ===")
    try:
        records = munich_re_run()
        LOGGER.info("DS6 extracted %d failure records", len(records))
    except Exception as exc:
        LOGGER.error("DS6 historical failures extraction failed: %s", exc)


if __name__ == "__main__":
    run()
