import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests

from src.utils.config import Config
from src.utils.retry import retry

LOGGER = logging.getLogger(__name__)
DATA_DIR = Config.RAW_DIR
BASE_URL = "https://oqmd.org/api/v1/materials"

SAMPLE_IDS = ["oqmd-173", "oqmd-74", "oqmd-219"]


def _safe_request(url: str) -> Optional[dict]:
    try:
        resp = requests.get(url, timeout=Config.REQUEST_TIMEOUT)
        if resp.status_code == 404:
            LOGGER.warning("OQMD 404: %s", url)
            return None
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError as exc:
        LOGGER.warning("OQMD connection error: %s", exc)
        return None
    except requests.Timeout as exc:
        LOGGER.warning("OQMD timeout: %s", exc)
        return None
    except requests.HTTPError as exc:
        LOGGER.warning("OQMD HTTP error: %s", exc)
        return None


def _fetch_by_id(oqmd_id: str) -> Dict[str, Any]:
    url = f"{BASE_URL}/{oqmd_id}"
    item = _safe_request(url)
    if item is None:
        return {"source": "OQMD", "material_id": oqmd_id}
    return {
        "source": "OQMD",
        "material_id": item.get("id", item.get("oqmd_id", oqmd_id)),
        "formula": item.get("formula", item.get("name", "")),
        "crystal_system": item.get("crystal_system", ""),
        "space_group": item.get("space_group", ""),
        "spacegroup_number": item.get("spacegroup_number", None),
        "formation_energy_per_atom_eV": item.get("formation_energy", item.get("delta_e", None)),
        "band_gap_eV": item.get("band_gap", None),
        "density": item.get("density", None),
        "volume": item.get("volume", None),
        "num_sites": item.get("nsites", None),
        "is_metal": item.get("is_metal", item.get("band_gap", 1) == 0.0) if item.get("band_gap") is not None else None,
        "stability": item.get("stability", ""),
        "composition": item.get("composition", ""),
    }


def run() -> List[Dict[str, Any]]:
    LOGGER.info("Fetching OQMD data")
    data = []
    for oid in SAMPLE_IDS:
        record = _fetch_by_id(oid)
        data.append(record)

    out_path = DATA_DIR / "oqmd_raw.json"
    with out_path.open("w", encoding="utf8") as fp:
        json.dump(data, fp, indent=2)
    LOGGER.info("Saved %d OQMD records to %s", len(data), out_path)
    return data


if __name__ == "__main__":
    run()
