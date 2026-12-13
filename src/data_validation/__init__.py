import logging

LOGGER = logging.getLogger(__name__)


def run() -> None:
    LOGGER.info("Starting data cleaning (duplicates & nulls)")
    from src.data_validation.cleaner import run_cleaning
    run_cleaning()

    LOGGER.info("Starting data validation")
    from src.data_validation.validator import run_validation
    results = run_validation()
    LOGGER.info("Validation complete — %s", results)
