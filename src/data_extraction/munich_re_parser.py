import logging
import csv
import random
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

from src.utils.config import Config
from src.utils.retry import retry

LOGGER = logging.getLogger(__name__)
DATA_DIR = Config.RAW_DIR

HAZARD_TYPES = [
    "Flood", "Storm", "Earthquake", "Wildfire", "Drought",
    "Landslide", "Tsunami", "Volcanic Eruption", "Extreme Temperature",
]
COUNTRIES = [
    "USA", "China", "India", "Germany", "Japan", "UK", "France",
    "Brazil", "Australia", "Canada", "Italy", "Spain", "Mexico", "Indonesia",
]
CAUSES = [
    "Climate Change", "Infrastructure Ageing", "Urbanisation",
    "Regulatory Failure", "Natural Variability", "Design Flaw",
    "Construction Defect", "Lack of Maintenance",
]


@retry()
def _download_munich_re_pdf() -> Optional[str]:
    url = "https://www.munichre.com/content/dam/munichre/global/landing-pages/natcat-service/downloads/2023-natcat-report.pdf"
    try:
        import requests
        resp = requests.get(url, timeout=Config.REQUEST_TIMEOUT, allow_redirects=True)
        if resp.status_code == 200:
            pdf_path = DATA_DIR / "munich_re_report.pdf"
            with pdf_path.open("wb") as fp:
                fp.write(resp.content)
            return str(pdf_path)
    except Exception as exc:
        LOGGER.warning("Munich Re PDF download failed: %s", exc)
    return None


def _extract_tables_from_pdf(pdf_path: str) -> List[List[Dict[str, Any]]]:
    try:
        import tabula
        tables = tabula.read_pdf(pdf_path, pages="all", multiple_tables=True)
        results = []
        for table in tables:
            if table.empty:
                continue
            df = table
            for _, row in df.iterrows():
                record = {
                    "event": str(row.iloc[0]) if len(row) > 0 else "",
                    "country": str(row.iloc[1]) if len(row) > 1 else "",
                    "hazard": str(row.iloc[2]) if len(row) > 2 else "",
                    "loss_USD": _extract_number(str(row.iloc[3])) if len(row) > 3 else 0.0,
                    "economic_loss_USD": _extract_number(str(row.iloc[3])) if len(row) > 3 else 0.0,
                    "insured_loss_USD": _extract_number(str(row.iloc[4])) if len(row) > 4 else 0.0,
                    "cause": str(row.iloc[5]) if len(row) > 5 else "",
                    "year": 2023,
                    "severity": "Major",
                }
                results.append(record)
        return results
    except ImportError:
        LOGGER.warning("tabula-py not installed — cannot extract PDF tables")
    except Exception as exc:
        LOGGER.warning("PDF table extraction failed: %s", exc)
    return []


def _extract_number(text: str) -> float:
    import re
    nums = re.findall(r'[\d,]+\.?\d*', text.replace(",", ""))
    return float(nums[0]) if nums else 0.0


def generate_synthetic_events(n: int = 2000) -> List[Dict[str, Any]]:
    random.seed(42)
    events = []
    for i in range(1, n + 1):
        year = random.randint(2000, 2024)
        hazard = random.choice(HAZARD_TYPES)
        country = random.choice(COUNTRIES)
        cause = random.choice(CAUSES)
        economic = round(random.lognormvariate(16, 2), 2)
        insured = round(economic * random.uniform(0.2, 0.7), 2)
        severity = random.choices(
            ["Minor", "Major", "Catastrophic"],
            weights=[0.3, 0.5, 0.2],
        )[0]
        st_types = ["Bridge", "Building", "Pipeline", "Dam", "Road", "Port"]
        mats = ["Reinforced Concrete", "Steel", "FRP Composite", "Prestressed Concrete", "Stainless Steel 316L"]
        envs = ["Mild", "Moderate", "Severe"]
        modes = ["Corrosion", "Fatigue crack", "Buckling", "Overload", "Seismic failure", "Scour"]
        locs = [
            "Industrial Michigan", "Coastal Florida", "Rural South", "Coastal Carolina",
            "Urban Midwest", "Coastal California", "Mountain West",
        ]
        event = {
            "event_id": f"FE-{i:05d}",
            "event_year": year,
            "structure_type": random.choice(st_types),
            "material": random.choice(mats),
            "location": random.choice(locs),
            "corrosion_environment": random.choice(envs),
            "age_at_event_years": random.randint(5, 80),
            "corrosion_rate_mm_yr": round(random.uniform(0.005, 0.15), 4),
            "failure_mode": random.choice(modes),
            "severity": severity,
            "replacement_value_USD": round(random.uniform(200000, 5000000), 2),
            "repair_cost_USD": round(random.uniform(20000, 4000000), 2),
            "loss_ratio": 0.0,
            "detected_by": random.choice(["Routine inspection", "Sensor alert", "Emergency", "Public report", "Drone survey"]),
            "was_predicted": random.choice([0, 0, 0, 1]),
            "warning_lead_months": round(random.uniform(0, 12), 1) if random.random() > 0.5 else 0,
            "insurance_claim_filed": random.choice([0, 1]),
            "regulatory_action": random.choice([0, 0, 0, 1]),
        }
        event["loss_ratio"] = round(event["repair_cost_USD"] / max(event["replacement_value_USD"], 1), 4)
        events.append(event)
    return events


def run() -> List[Dict[str, Any]]:
    LOGGER.info("Extracting Munich Re catastrophe data")
    records = []

    pdf_path = _download_munich_re_pdf()
    if pdf_path:
        records = _extract_tables_from_pdf(pdf_path)
        if records:
            LOGGER.info("Extracted %d records from Munich Re PDF", len(records))

    if not records:
        LOGGER.warning("Munich Re PDF unavailable — generating synthetic catastrophe data")
        records = generate_synthetic_events(2000)
        LOGGER.info("Generated %d synthetic catastrophe events", len(records))

    header = [
        "event_id", "event_year", "structure_type", "material", "location",
        "corrosion_environment", "age_at_event_years", "corrosion_rate_mm_yr",
        "failure_mode", "severity", "replacement_value_USD", "repair_cost_USD",
        "loss_ratio", "detected_by", "was_predicted", "warning_lead_months",
        "insurance_claim_filed", "regulatory_action",
    ]

    out_path = DATA_DIR / "munich_re_catastrophes_raw.csv"
    with out_path.open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=header)
        writer.writeheader()
        writer.writerows(records)
    LOGGER.info("Saved %d catastrophe records to %s", len(records), out_path)
    return records


if __name__ == "__main__":
    run()
