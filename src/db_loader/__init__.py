import logging

LOGGER = logging.getLogger(__name__)


def run() -> None:
    LOGGER.info("Starting DB loader")
    from src.db_loader.loader import run_db_load
    run_db_load()
