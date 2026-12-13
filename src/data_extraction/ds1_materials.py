import json
import logging
from pathlib import Path
from typing import List, Dict, Any

from src.utils.config import Config
from src.api_clients import mp_client, aflow_client, jarvis_client, oqmd_client

LOGGER = logging.getLogger(__name__)
DATA_DIR = Config.RAW_DIR


def _load_json(file: Path) -> List[Dict[str, Any]]:
    if file.exists() and file.stat().st_size > 0:
        with file.open("r", encoding="utf8") as fp:
            return json.load(fp)
    return []


def run() -> None:
    LOGGER.info("=== DS1: Material Properties Extraction ===")
    sources = [
        ("MP", mp_client),
        ("AFLOW", aflow_client),
        ("JARVIS", jarvis_client),
        ("OQMD", oqmd_client),
    ]

    for name, client_mod in sources:
        try:
            LOGGER.info("Extracting from %s", name)
            client_mod.run()
        except Exception as exc:
            LOGGER.error("%s extraction failed: %s — continuing", name, exc)

    aggregated = []
    for fname in ["MP_raw.json", "aflow_raw.json", "jarvis_raw.json", "oqmd_raw.json"]:
        fpath = DATA_DIR / fname
        data = _load_json(fpath)
        LOGGER.info("Loaded %d records from %s", len(data), fname)
        aggregated.extend(data)

    out_path = DATA_DIR / "DS1_materials_aggregated.json"
    with out_path.open("w", encoding="utf8") as fp:
        json.dump(aggregated, fp, indent=2)
    LOGGER.info("DS1 aggregated: %d total records saved to %s", len(aggregated), out_path)


if __name__ == "__main__":
    run()
