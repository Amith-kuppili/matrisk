import logging

LOGGER = logging.getLogger(__name__)


def run() -> None:
    LOGGER.info("Starting feature engineering pipeline")
    from src.features.engineering import run_feature_engineering
    run_feature_engineering()
    LOGGER.info("Feature engineering pipeline complete")
