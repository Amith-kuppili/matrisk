import logging
import csv
import io
from pathlib import Path
from typing import List, Dict, Any, Optional
from zipfile import ZipFile

import requests

from src.utils.config import Config
from src.utils.retry import retry

LOGGER = logging.getLogger(__name__)
DATA_DIR = Config.RAW_DIR

FHWA_URL = "https://www.fhwa.dot.gov/bridge/nbi/2023/"

BRIDGE_HEADER = [
    "bridge_id", "bridge_type", "material", "year_built", "age_years",
    "design_life_years", "location", "corrosion_environment",
    "corrosion_rate_mm_yr", "condition_rating", "structurally_deficient",
    "adt", "deck_area_sqft", "tensile_strength_MPa", "yield_strength_MPa",
    "paris_C", "paris_m", "original_thickness_mm", "remaining_thickness_mm",
    "fatigue_cycles_millions", "replacement_cost_M", "loan_outstanding_M",
    "last_inspection_date", "insurance_premium_K_yr",
]


@retry()
def _download_fhwa_txt() -> Optional[str]:
    try:
        resp = requests.get(FHWA_URL, timeout=Config.REQUEST_TIMEOUT)
        resp.raise_for_status()
        content = resp.text
        lines = content.splitlines()
        if len(lines) > 100:
            return content
    except Exception as exc:
        LOGGER.warning("FHWA direct download failed: %s", exc)

    try:
        zip_url = FHWA_URL + "nbi2023.zip"
        resp = requests.get(zip_url, timeout=Config.REQUEST_TIMEOUT)
        resp.raise_for_status()
        with ZipFile(io.BytesIO(resp.content)) as zf:
            txt_files = [n for n in zf.namelist() if n.endswith(".txt")]
            if txt_files:
                return zf.read(txt_files[0]).decode("latin-1")
    except Exception as exc:
        LOGGER.warning("FHWA zip download failed: %s", exc)

    return None


def _parse_fhwa_fixed_width(text: str) -> List[Dict[str, Any]]:
    records = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if len(line.strip()) < 50:
            continue
        try:
            record = {
                "bridge_id": line[0:15].strip(),
                "year_built": _safe_int(line[96:100]),
                "condition_rating": _safe_int(line[58:60], default=5),
                "adt": _safe_int(line[110:115]),
                "structurally_deficient": 1 if _safe_int(line[118:120], 0) <= 2 else 0,
                "material": "Steel" if line[43:44] in ("1", "3") else "Concrete",
                "bridge_type": _bridge_type(line[42:43]),
                "location": f"{line[13:23].strip()}, {line[23:25].strip()}",
                "deck_area_sqft": _safe_float(line[68:77]),
                "last_inspection_date": f"20{line[90:92]}-{line[92:94]}",
            }
            current_year = 2026
            record["age_years"] = current_year - record["year_built"] if record["year_built"] else None
            record["corrosion_environment"] = _estimate_corrosion_env(record["location"])
            record["corrosion_rate_mm_yr"] = _estimate_corrosion_rate(record["corrosion_environment"], record["material"])
            record["design_life_years"] = 100
            record["tensile_strength_MPa"] = 400 if "Steel" in record["material"] else 25
            record["yield_strength_MPa"] = 350 if "Steel" in record["material"] else 20
            record["paris_C"] = 0.0
            record["paris_m"] = 0.0
            record["original_thickness_mm"] = 40.0
            record["remaining_thickness_mm"] = 38.0
            record["fatigue_cycles_millions"] = 0.0
            record["replacement_cost_M"] = round(_safe_float(line[129:140], 1.0) if len(line) > 129 else 1.0, 2)
            record["loan_outstanding_M"] = round(record["replacement_cost_M"] * 0.5, 2)
            record["insurance_premium_K_yr"] = round(record["replacement_cost_M"] * 15, 1)
            records.append(record)
        except Exception:
            continue
    return records


def _safe_int(val: str, default: int = 0) -> int:
    try:
        return int(val.strip())
    except (ValueError, AttributeError):
        return default


def _safe_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val.strip())
    except (ValueError, AttributeError):
        return default


def _bridge_type(code: str) -> str:
    mapping = {"1": "Interstate", "2": "Local Road", "3": "Pedestrian", "4": "Railroad", "5": "Highway"}
    return mapping.get(code, "Other")


def _estimate_corrosion_env(location: str) -> str:
    loc_lower = location.lower()
    if "coastal" in loc_lower or "florida" in loc_lower or "california" in loc_lower:
        return "Severe"
    if "industrial" in loc_lower or "urban" in loc_lower:
        return "Moderate"
    return "Mild"


def _estimate_corrosion_rate(env: str, material: str) -> float:
    if "Severe" in env:
        return 0.065
    if "Moderate" in env:
        return 0.032
    return 0.012


def generate_synthetic_bridges(n: int = 5000) -> List[Dict[str, Any]]:
    import random
    random.seed(42)
    materials = ["Reinforced Concrete", "Prestressed Concrete", "Steel", "FRP Composite"]
    types = ["Interstate", "Local Road", "Pedestrian", "Highway"]
    envs = ["Mild", "Moderate", "Severe"]
    locations = [
        "Urban Midwest", "Coastal California", "Coastal Florida",
        "Rural South", "Industrial Michigan", "Mountain West", "Desert Southwest",
    ]
    records = []
    for i in range(1, n + 1):
        mat = random.choice(materials)
        bt = random.choice(types)
        year_built = random.randint(1950, 2020)
        age = 2026 - year_built
        env = random.choice(envs)
        corr_rate = _estimate_corrosion_rate(env, mat)
        cond = random.randint(3, 9)
        sd = 1 if cond <= 4 else 0
        loc = random.choice(locations)
        record = {
            "bridge_id": f"BR-{i:05d}",
            "bridge_type": bt,
            "material": mat,
            "year_built": year_built,
            "age_years": age,
            "design_life_years": 100,
            "location": loc,
            "corrosion_environment": env,
            "corrosion_rate_mm_yr": corr_rate,
            "condition_rating": cond,
            "structurally_deficient": sd,
            "adt": random.randint(500, 25000),
            "deck_area_sqft": round(random.uniform(200, 10000), 1),
            "tensile_strength_MPa": 500 if "Steel" in mat else 30,
            "yield_strength_MPa": 400 if "Steel" in mat else 24,
            "paris_C": round(random.uniform(0, 5e-9), 12),
            "paris_m": round(random.uniform(2, 4), 1),
            "original_thickness_mm": round(random.uniform(30, 80), 1),
            "remaining_thickness_mm": round(random.uniform(25, 78), 1),
            "fatigue_cycles_millions": round(random.uniform(0, 500), 1),
            "replacement_cost_M": round(random.uniform(0.2, 5.0), 2),
            "loan_outstanding_M": round(random.uniform(0, 2.5), 2),
            "last_inspection_date": f"20{random.randint(20,24)}-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
            "insurance_premium_K_yr": round(random.uniform(1, 100), 1),
        }
        records.append(record)
    return records


def run() -> List[Dict[str, Any]]:
    LOGGER.info("Extracting FHWA bridge inventory data")
    records = []
    raw_text = _download_fhwa_txt()
    if raw_text:
        records = _parse_fhwa_fixed_width(raw_text)
        LOGGER.info("Parsed %d records from FHWA text", len(records))

    if not records:
        LOGGER.warning("FHWA source unavailable — generating synthetic bridge data")
        records = generate_synthetic_bridges(5000)
        LOGGER.info("Generated %d synthetic bridge records", len(records))

    out_path = DATA_DIR / "DS3_bridges_raw.csv"
    with out_path.open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=BRIDGE_HEADER)
        writer.writeheader()
        writer.writerows(records)
    LOGGER.info("Saved %d bridge records to %s", len(records), out_path)
    return records


if __name__ == "__main__":
    run()
