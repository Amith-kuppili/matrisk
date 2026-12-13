import logging

LOGGER = logging.getLogger(__name__)


def run() -> None:
    LOGGER.info("Starting MLflow tracking")
    from src.mlflow_tracking.tracker import run_mlflow
    run_mlflow()
