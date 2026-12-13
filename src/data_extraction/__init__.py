import logging

LOGGER = logging.getLogger(__name__)

_SUBMODULES = [
    "ds1_materials",
    "ds2_commodities",
    "ds3_bridges",
    "ds4_crossdomain",
    "ds5_element_prices",
    "ds6_historical_failures",
]


def run() -> None:
    LOGGER.info("Running all data extraction modules")
    for module in _SUBMODULES:
        full_path = f"src.data_extraction.{module}"
        try:
            LOGGER.info("Starting %s", full_path)
            mod = __import__(full_path, fromlist=["run"])
            mod.run()
            LOGGER.info("Completed %s", full_path)
        except Exception as exc:
            LOGGER.error("Extraction %s failed: %s — continuing pipeline", full_path, exc)
    LOGGER.info("All data extraction modules complete")


if __name__ == "__main__":
    run()
