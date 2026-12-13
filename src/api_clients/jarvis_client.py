import json
import logging
from pathlib import Path
from typing import List, Dict, Any

from src.utils.config import Config
from src.utils.retry import retry

LOGGER = logging.getLogger(__name__)
DATA_DIR = Config.RAW_DIR

SAMPLE_IDS = ["JVASP-1002", "JVASP-816", "JVASP-30", "JVASP-250", "JVASP-667"]


@retry()
def _fetch_by_id(jid: str) -> Dict[str, Any]:
    try:
        from jarvis.db.figshare import get_jid_data
        from jarvis.io.vasp.outputs import ElasticModulus

        data = get_jid_data(jid=jid, dataset="dft_3d")
        if not data:
            return {"source": "JARVIS", "jarvis_id": jid}

        elastic = ElasticModulus()
        result = {
            "source": "JARVIS",
            "material_id": jid,
            "formula": data.get("formula", ""),
            "crystal_system": data.get("crystal_system", ""),
            "space_group": data.get("space_group", ""),
            "spacegroup_number": data.get("spacegroup_number", None),
            "band_gap_eV": data.get("band_gap", None),
            "formation_energy_per_atom_eV": data.get("formation_energy_per_atom", None),
            "density": data.get("density", None),
            "bulk_modulus_GPa": data.get("bulk_modulus", None),
            "shear_modulus_GPa": data.get("shear_modulus", None),
            "youngs_modulus_GPa": data.get("youngs_modulus", None),
            "poisson_ratio": data.get("poisson_ratio", None),
            "thermal_conductivity_WmK": data.get("thermal_conductivity", None),
            "is_metal": data.get("is_metal", None),
            "magnetic_ordering": data.get("magnetic_ordering", ""),
            "volume": data.get("volume", None),
            "num_sites": data.get("nsites", None),
        }
        return result
    except ImportError:
        LOGGER.warning("jarvis-tools not installed, returning stub for %s", jid)
        return {"source": "JARVIS", "jarvis_id": jid}
    except Exception as exc:
        LOGGER.warning("JARVIS fetch error for %s: %s", jid, exc)
        return {"source": "JARVIS", "jarvis_id": jid}


def run() -> List[Dict[str, Any]]:
    LOGGER.info("Fetching JARVIS data")
    data = []
    for jid in SAMPLE_IDS:
        try:
            record = _fetch_by_id(jid)
            data.append(record)
        except Exception as exc:
            LOGGER.warning("Skipping JARVIS ID %s: %s", jid, exc)

    out_path = DATA_DIR / "jarvis_raw.json"
    with out_path.open("w", encoding="utf8") as fp:
        json.dump(data, fp, indent=2)
    LOGGER.info("Saved %d JARVIS records to %s", len(data), out_path)
    return data


if __name__ == "__main__":
    run()
