import json
import logging
import os
from pathlib import Path
from typing import List, Dict, Any

from src.utils.config import Config
from src.utils.retry import retry

LOGGER = logging.getLogger(__name__)
DATA_DIR = Config.RAW_DIR

SAMPLE_MATERIALS = [
    "mp-219", "mp-206", "mp-74", "mp-121959", "mp-23248",
    "mp-526982", "mp-984775", "mp-540", "mp-123", "mp-100",
]


def _fetch_material(material_id: str) -> Dict[str, Any]:
    try:
        api_key = os.getenv("MP_API_KEY", "")
        from mp_api.client import MPRester

        fields = [
            "formula_pretty", "symmetry", "formation_energy_per_atom",
            "energy_above_hull", "band_gap", "is_metal", "density",
            "bulk_modulus", "shear_modulus", "homogeneous_poisson",
            "ordering", "nsites", "volume",
        ]
        with MPRester(api_key=api_key) as rester:
            docs = rester.materials.summary.search(
                material_ids=[material_id], fields=fields
            )
        if docs:
            doc = docs[0]
            symmetry = getattr(doc, "symmetry", None)
            return {
                "source": "MP",
                "material_id": material_id,
                "formula": getattr(doc, "formula_pretty", ""),
                "crystal_system": getattr(getattr(symmetry, "crystal_system", ""), "value", str(getattr(symmetry, "crystal_system", ""))).strip(),
                "space_group": getattr(symmetry, "symbol", ""),
                "spacegroup_number": getattr(symmetry, "number", None),
                "formation_energy_per_atom_eV": getattr(doc, "formation_energy_per_atom", None),
                "energy_above_hull_eV": getattr(doc, "energy_above_hull", None),
                "band_gap_eV": getattr(doc, "band_gap", None),
                "is_metal": getattr(doc, "is_metal", None),
                "density": getattr(doc, "density", None),
                "bulk_modulus_GPa": getattr(doc, "bulk_modulus", None),
                "shear_modulus_GPa": getattr(doc, "shear_modulus", None),
                "youngs_modulus_GPa": None,
                "poisson_ratio": getattr(doc, "homogeneous_poisson", None),
                "magnetic_ordering": getattr(getattr(doc, "ordering", ""), "value", str(getattr(doc, "ordering", ""))),
                "thermal_conductivity_WmK": None,
                "num_sites": getattr(doc, "nsites", None),
                "volume": getattr(doc, "volume", None),
            }
    except Exception as exc:
        LOGGER.warning("MP fetch error for %s: %s", material_id, exc)
    return {"source": "MP", "material_id": material_id}


@retry()
def _fetch_batch() -> List[Dict[str, Any]]:
    results = []
    for mat_id in SAMPLE_MATERIALS:
        try:
            data = _fetch_material(mat_id)
            results.append(data)
        except Exception as exc:
            LOGGER.warning("Skipping MP material %s: %s", mat_id, exc)
    return results


def run() -> List[Dict[str, Any]]:
    LOGGER.info("Fetching Materials Project data")
    data = _fetch_batch()
    out_path = DATA_DIR / "MP_raw.json"
    with out_path.open("w", encoding="utf8") as fp:
        json.dump(data, fp, indent=2)
    LOGGER.info("Saved %d MP records to %s", len(data), out_path)
    return data


if __name__ == "__main__":
    run()
