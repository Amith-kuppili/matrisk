import logging

LOGGER = logging.getLogger(__name__)

EXTRACTION_MODULES = [
    "src.api_clients.mp_client",
    "src.api_clients.aflow_client",
    "src.api_clients.oqmd_client",
    "src.api_clients.jarvis_client",
    "src.api_clients.yahoo_finance",
]


def run() -> None:
    LOGGER.info("Running all API client extractions")
    for mod_path in EXTRACTION_MODULES:
        try:
            mod = __import__(mod_path, fromlist=["run"])
            if hasattr(mod, "run") and callable(mod.run):
                LOGGER.info("Extracting via %s", mod_path)
                mod.run()
            else:
                LOGGER.warning("%s has no run() function, skipping", mod_path)
        except Exception as exc:
            LOGGER.error("Failed to run %s: %s — skipping source", mod_path, exc)
    LOGGER.info("API client extractions complete")
