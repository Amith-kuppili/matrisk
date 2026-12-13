import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests

from src.utils.config import Config
from src.utils.retry import retry

LOGGER = logging.getLogger(__name__)
DATA_DIR = Config.RAW_DIR
BASE_URL = "https://aflowlib.duke.edu/api/"

SAMPLE_IDS = ["A15nwfbf", "AP5yemiB"]
SAMPLE_COMPOSITIONS = ["Fe", "Si", "Al2O3"]


def _safe_request(url: str, params: dict = None) -> Optional[dict]:
    try:
        resp = requests.get(url, params=params, timeout=Config.REQUEST_TIMEOUT)
        if resp.status_code == 404:
            LOGGER.warning("AFLOW 404: %s", url)
            return None
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError as exc:
        LOGGER.warning("AFLOW connection error: %s", exc)
        return None
    except requests.Timeout as exc:
        LOGGER.warning("AFLOW timeout: %s", exc)
        return None
    except requests.HTTPError as exc:
        LOGGER.warning("AFLOW HTTP error: %s", exc)
        return None


def _fetch_by_id(aflow_id: str) -> Dict[str, Any]:
    url = f"{BASE_URL}material/{aflow_id}"
    data = _safe_request(url)
    if data is None:
        return {"source": "AFLOW", "aflow_id": aflow_id}
    return {"source": "AFLOW", "aflow_id": aflow_id, **(data if isinstance(data, dict) else {})}


def _search_by_composition(comp: str) -> List[Dict[str, Any]]:
    url = f"{BASE_URL}search"
    data = _safe_request(url, {"composition": comp, "limit": 3})
    if data is None:
        return []
    items = data if isinstance(data, list) else data.get("results", [])
    results = []
    for item in items:
        results.append({
            "source": "AFLOW",
            "material_id": item.get("auid", item.get("id", comp)),
            "formula": item.get("compound", item.get("formula", comp)),
            "crystal_system": item.get("crystal_system", ""),
            "space_group": item.get("space_group", ""),
            "spacegroup_number": item.get("spacegroup_number", None),
            "formation_energy_per_atom_eV": item.get("enthalpy_formation_per_atom", item.get("formation_energy", None)),
            "band_gap_eV": item.get("band_gap", None),
            "density": item.get("density", None),
            "bulk_modulus_GPa": item.get("bulk_modulus", None),
            "shear_modulus_GPa": item.get("shear_modulus", None),
            "is_metal": item.get("is_metal", None),
            "magnetic_ordering": item.get("magnetic_ordering", item.get("magnetic_type", "")),
            "volume": item.get("volume", None),
            "num_sites": item.get("nsites", None),
            "energy_above_hull_eV": item.get("energy_above_hull", None),
        })
    return results


def run() -> List[Dict[str, Any]]:
    LOGGER.info("Fetching AFLOW data")
    data = []

    for aid in SAMPLE_IDS:
        record = _fetch_by_id(aid)
        if record:
            data.append(record)

    for comp in SAMPLE_COMPOSITIONS:
        data.extend(_search_by_composition(comp))

    out_path = DATA_DIR / "aflow_raw.json"
    with out_path.open("w", encoding="utf8") as fp:
        json.dump(data, fp, indent=2)
    LOGGER.info("Saved %d AFLOW records to %s", len(data), out_path)
    return data


if __name__ == "__main__":
    run()
