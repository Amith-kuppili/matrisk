import logging
import json
import csv
import warnings
from pathlib import Path
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd

from src.utils.config import Config

warnings.filterwarnings("ignore", category=FutureWarning, module="src.features.engineering")

LOGGER = logging.getLogger(__name__)
RAW_DIR = Config.RAW_DIR
PROCESSED_DIR = Config.PROCESSED_DIR

# ---------------------------------------------------------------------------
# DS1: Material Properties
# ---------------------------------------------------------------------------

DS1_SCHEMA = [
    "material_id", "formula", "n_elements", "crystal_system",
    "spacegroup_number", "category", "formation_energy_per_atom_eV",
    "energy_above_hull_eV", "band_gap_eV", "is_metal", "density",
    "bulk_modulus_GPa", "shear_modulus_GPa", "youngs_modulus_GPa",
    "poisson_ratio", "magnetic_ordering", "thermal_conductivity_WmK",
    "elastic_anisotropy", "volume", "num_sites",
]

CATEGORIES = [
    "Alloy", "Oxide", "Nitride", "Chalcogenide", "Halide", "Metal",
    "Semiconductor", "Ceramic", "Polymer", "Composite",
]


def build_ds1() -> pd.DataFrame:
    LOGGER.info("Building DS1: Material Properties")
    aggregated_path = RAW_DIR / "DS1_materials_aggregated.json"
    sample_path = Config.DATA_DIR / "DS1_material_properties_5500.csv"

    sample = pd.DataFrame()
    if sample_path.exists():
        sample = pd.read_csv(sample_path, low_memory=False)
        LOGGER.info("Loaded sample DS1 with %d rows", len(sample))

    records = []
    if aggregated_path.exists():
        with aggregated_path.open("r", encoding="utf8") as fp:
            records = json.load(fp)
        LOGGER.info("Loaded %d aggregated material records", len(records))

    if records:
        df = pd.DataFrame(records)
    else:
        LOGGER.warning("No material data from APIs — using sample dataset")
        if not sample.empty:
            return _map_sample_to_ds1(sample)
        df = pd.DataFrame()

    result = _normalize_ds1_records(df, sample)
    return result


def _map_sample_to_ds1(sample: pd.DataFrame) -> pd.DataFrame:
    col_map = {
        "material_id": "material_id", "formula": "formula",
        "n_elements": "n_elements", "crystal_system": "crystal_system",
        "spacegroup_number": "spacegroup_number", "category": "category",
        "formation_energy_per_atom_eV": "formation_energy_per_atom_eV",
        "energy_above_hull_eV": "energy_above_hull_eV",
        "band_gap_eV": "band_gap_eV", "is_metal": "is_metal",
        "density_g_cm3": "density", "bulk_modulus_GPa": "bulk_modulus_GPa",
        "shear_modulus_GPa": "shear_modulus_GPa",
        "poisson_ratio": "poisson_ratio",
    }
    result = sample.rename(columns=col_map).copy()
    for col in DS1_SCHEMA:
        if col not in result.columns:
            result[col] = np.nan
    result = result[DS1_SCHEMA]
    LOGGER.info("Mapped sample DS1: %d rows", len(result))
    return result


def _normalize_ds1_records(df: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        r = {col: np.nan for col in DS1_SCHEMA}
        r["material_id"] = row.get("material_id", row.get("jarvis_id", row.get("aflow_id", "")))
        r["formula"] = row.get("formula", row.get("compound", ""))
        formula_str = str(r.get("formula", ""))
        r["n_elements"] = _count_elements(formula_str)
        r["crystal_system"] = row.get("crystal_system", row.get("crystal_system", ""))
        r["spacegroup_number"] = row.get("spacegroup_number", row.get("space_group_number", None))
        r["category"] = row.get("category", _infer_category(formula_str))
        r["formation_energy_per_atom_eV"] = _safe_float(row.get("formation_energy_per_atom_eV"))
        r["energy_above_hull_eV"] = _safe_float(row.get("energy_above_hull_eV"))
        r["band_gap_eV"] = _safe_float(row.get("band_gap_eV"))
        bg = r["band_gap_eV"]
        r["is_metal"] = row.get("is_metal", 0 if (bg is not None and bg > 0.1) else 1 if bg is not None else None)
        r["density"] = _safe_float(row.get("density"))
        r["bulk_modulus_GPa"] = _safe_float(row.get("bulk_modulus_GPa"))
        r["shear_modulus_GPa"] = _safe_float(row.get("shear_modulus_GPa"))
        r["youngs_modulus_GPa"] = _safe_float(row.get("youngs_modulus_GPa"))
        r["poisson_ratio"] = _safe_float(row.get("poisson_ratio"))
        r["magnetic_ordering"] = row.get("magnetic_ordering", row.get("magnetic_type", ""))
        r["thermal_conductivity_WmK"] = _safe_float(row.get("thermal_conductivity_WmK"))
        bu = _safe_float(r["bulk_modulus_GPa"])
        sh = _safe_float(r["shear_modulus_GPa"])
        r["elastic_anisotropy"] = (bu - sh) / (bu + sh + 1e-10) if (bu is not None and sh is not None) else np.nan
        r["volume"] = _safe_float(row.get("volume"))
        r["num_sites"] = _safe_float(row.get("num_sites", row.get("nsites")))
        rows.append(r)

    result = pd.DataFrame(rows)

    if not sample.empty:
        col_rename = {"density_g_cm3": "density", "nsites": "num_sites", "volume_A3": "volume"}
        sample_renamed = sample.rename(columns=col_rename)
        sample_cols = [c for c in DS1_SCHEMA if c in sample_renamed.columns]
        sample_subset = sample_renamed[sample_cols].copy()
        result = _merge_with_sample(result, sample_subset)

    result = result.drop_duplicates(subset=["material_id"]).reset_index(drop=True)
    for col in ["formation_energy_per_atom_eV", "band_gap_eV", "density", "bulk_modulus_GPa", "shear_modulus_GPa"]:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    if "youngs_modulus_GPa" in result.columns:
        K = result["bulk_modulus_GPa"]
        G = result["shear_modulus_GPa"]
        result["youngs_modulus_GPa"] = result["youngs_modulus_GPa"].fillna(
            (9 * K * G) / (3 * K + G + 1e-10)
        )

    if "elastic_anisotropy" in result.columns:
        K = result["bulk_modulus_GPa"]
        G = result["shear_modulus_GPa"]
        result["elastic_anisotropy"] = result["elastic_anisotropy"].fillna(
            (K - G) / (K + G + 1e-10)
        )

    LOGGER.info("DS1 produced %d unique material records", len(result))
    return result


def _count_elements(formula: str) -> int:
    import re
    if not formula:
        return 0
    elements = re.findall(r'[A-Z][a-z]?', formula)
    return len(set(elements))


def _infer_category(formula: str) -> str:
    if not formula:
        return "Unknown"
    f_lower = formula.lower()
    if "o" in f_lower and len(formula) < 10:
        return "Oxide"
    if "n" in f_lower:
        return "Nitride"
    if "s" in f_lower or "se" in f_lower or "te" in f_lower:
        return "Chalcogenide"
    if any(el in formula for el in ["Fe", "Cu", "Al", "Ni", "Co", "Cr", "Mn", "Ti", "V"]):
        return "Alloy"
    return "Metal"


def _merge_with_sample(df: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    merged = pd.concat([df, sample], ignore_index=True)
    merged = merged.drop_duplicates(subset=["material_id"], keep="last")
    return merged


def _safe_float(val) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# DS2: Commodity Prices 10yr
# ---------------------------------------------------------------------------

DS2_SCHEMA = [
    "date", "commodity", "open", "high", "low", "close", "volume",
    "daily_return", "return_5d", "return_21d",
    "volatility_5d_ann", "volatility_21d_ann", "volatility_63d_ann",
    "sma_21", "sma_63", "bollinger_upper", "bollinger_lower", "bollinger_z",
    "rsi_14", "macd", "macd_signal", "momentum_10d", "momentum_21d",
    "term_spread",
]


def build_ds2() -> pd.DataFrame:
    LOGGER.info("Building DS2: Commodity Prices")
    csv_path = RAW_DIR / "yahoo_commodities_raw.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=["date"], low_memory=False)
    else:
        sample_path = Config.DATA_DIR / "DS2_commodity_prices_10yr.csv"
        if sample_path.exists():
            df = pd.read_csv(sample_path, parse_dates=["date"], low_memory=False)
            LOGGER.info("Loaded sample DS2 with %d rows", len(df))
            return df
        LOGGER.warning("No DS2 source data found — returning empty")
        return pd.DataFrame(columns=DS2_SCHEMA)

    if df.empty or "commodity" not in df.columns:
        LOGGER.warning("DS2 raw data empty — returning sample")
        sample_path = Config.DATA_DIR / "DS2_commodity_prices_10yr.csv"
        if sample_path.exists():
            df = pd.read_csv(sample_path, parse_dates=["date"], low_memory=False)
            return df
        return pd.DataFrame(columns=DS2_SCHEMA)

    if "commodity" in df.columns:
        before = len(df)
        df = df.dropna(subset=["commodity"])
        if len(df) < before:
            LOGGER.info("Dropped %d rows with NaN commodity", before - len(df))

    df.sort_values(["commodity", "date"], inplace=True)
    df.drop_duplicates(subset=["date", "commodity"], inplace=True)

    close_col = "close" if "close" in df.columns else ("adj_close" if "adj_close" in df.columns else None)
    if close_col is None:
        LOGGER.warning("No price column found in DS2 data")
        return pd.DataFrame(columns=DS2_SCHEMA)

    results = []
    for commodity, group in df.groupby("commodity"):
        group = group.sort_values("date").reset_index(drop=True)
        close = group[close_col].astype(float)
        daily = close.pct_change()
        group["daily_return"] = daily
        group["return_5d"] = close.pct_change(5)
        group["return_21d"] = close.pct_change(21)
        group["sma_21"] = close.rolling(21).mean()
        group["sma_63"] = close.rolling(63).mean()

        vol_21 = daily.rolling(21).std()
        vol_63 = daily.rolling(63).std()
        group["volatility_5d_ann"] = daily.rolling(5).std() * np.sqrt(252)
        group["volatility_21d_ann"] = vol_21 * np.sqrt(252)
        group["volatility_63d_ann"] = vol_63 * np.sqrt(252)

        sma_21 = group["sma_21"]
        std_21 = close.rolling(21).std()
        group["bollinger_upper"] = sma_21 + 2 * std_21
        group["bollinger_lower"] = sma_21 - 2 * std_21
        group["bollinger_z"] = (close - sma_21) / (std_21 + 1e-10)

        group["rsi_14"] = _compute_rsi(close, 14)

        ema_12 = close.ewm(span=12).mean()
        ema_26 = close.ewm(span=26).mean()
        group["macd"] = ema_12 - ema_26
        group["macd_signal"] = group["macd"].ewm(span=9).mean()

        group["momentum_10d"] = close.pct_change(10)
        group["momentum_21d"] = close.pct_change(21)

        if "open" in group.columns and close_col != "close" and "close" in group.columns:
            group["term_spread"] = group["close"] - group["open"]
        elif "open" in group.columns:
            group["term_spread"] = group["close"] - group["open"]
        else:
            group["term_spread"] = 0.0

        results.append(group)

    result = pd.concat(results, ignore_index=True)
    result = result[[c for c in DS2_SCHEMA if c in result.columns]]
    LOGGER.info("DS2 produced %d rows across %d commodities",
                len(result), result["commodity"].nunique())
    return result


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta.where(delta < 0, 0.0))
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ---------------------------------------------------------------------------
# DS3: Infrastructure Bridges
# ---------------------------------------------------------------------------

DS3_SCHEMA = [
    "bridge_id", "bridge_type", "material", "year_built", "age_years",
    "design_life_years", "location", "corrosion_environment",
    "corrosion_rate_mm_yr", "condition_rating", "structurally_deficient",
    "adt", "deck_area_sqft", "tensile_strength_MPa", "yield_strength_MPa",
    "paris_C", "paris_m", "original_thickness_mm", "remaining_thickness_mm",
    "fatigue_cycles_millions", "replacement_cost_M", "loan_outstanding_M",
    "last_inspection_date", "insurance_premium_K_yr",
]


def build_ds3() -> pd.DataFrame:
    LOGGER.info("Building DS3: Infrastructure Bridges")
    csv_path = RAW_DIR / "DS3_bridges_raw.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, low_memory=False)
        LOGGER.info("Loaded %d bridge records from raw", len(df))
    else:
        sample_path = Config.DATA_DIR / "DS3_infrastructure_bridges_5000.csv"
        if sample_path.exists():
            df = pd.read_csv(sample_path, low_memory=False)
            LOGGER.info("Loaded sample DS3 with %d rows", len(df))
            return df
        LOGGER.warning("No DS3 source data — returning empty")
        return pd.DataFrame(columns=DS3_SCHEMA)

    for col in DS3_SCHEMA:
        if col not in df.columns:
            df[col] = np.nan

    df["age_years"] = df["age_years"].fillna(2026 - df["year_built"])
    df["structurally_deficient"] = df["structurally_deficient"].fillna(
        (df["condition_rating"] <= 4).astype(int) if "condition_rating" in df.columns else 0
    )
    df["design_life_years"] = df["design_life_years"].fillna(100)
    if "corrosion_environment" in df.columns:
        df["corrosion_rate_mm_yr"] = df["corrosion_rate_mm_yr"].fillna(
            df["corrosion_environment"].map({"Mild": 0.012, "Moderate": 0.032, "Severe": 0.065}).fillna(0.032)
        )
    if "tensile_strength_MPa" in df.columns:
        df["tensile_strength_MPa"] = df["tensile_strength_MPa"].fillna(
            df["material"].map(lambda m: 500 if "Steel" in str(m) else 30) if "material" in df.columns else 250
        )
    if "yield_strength_MPa" in df.columns:
        df["yield_strength_MPa"] = df["yield_strength_MPa"].fillna(
            df["material"].map(lambda m: 400 if "Steel" in str(m) else 24) if "material" in df.columns else 200
        )

    result = df[[c for c in DS3_SCHEMA if c in df.columns]]
    LOGGER.info("DS3 produced %d bridge records", len(result))
    return result


# ---------------------------------------------------------------------------
# DS4: Cross-Domain Features Daily
# ---------------------------------------------------------------------------

DS4_SCHEMA = [
    "date", "commodity", "mqi", "supply_disruption_prob",
    "substitution_elasticity", "green_premium_per_kg",
    "carbon_intensity_virgin", "carbon_intensity_recycled",
    "herfindahl_index", "mqi_5d_trend", "mqi_21d_trend", "mqi_63d_trend",
]


def build_ds4(ds2: pd.DataFrame, ds1: pd.DataFrame, ds3: pd.DataFrame) -> pd.DataFrame:
    LOGGER.info("Building DS4: Cross-Domain Features Daily")
    if ds2.empty:
        sample_path = Config.DATA_DIR / "DS4_crossdomain_features_daily.csv"
        if sample_path.exists():
            df = pd.read_csv(sample_path, parse_dates=["date"], low_memory=False)
            LOGGER.info("Loaded sample DS4 with %d rows", len(df))
            return df
        return pd.DataFrame(columns=DS4_SCHEMA)

    np.random.seed(42)
    result = ds2[["date", "commodity"]].copy()
    n = len(result)
    material_quality = 50 + 30 * np.sin(np.linspace(0, 4 * np.pi, n)) + np.random.randn(n) * 5
    result["mqi"] = np.clip(material_quality, 0, 100).round(2)
    result["supply_disruption_prob"] = np.clip(
        0.05 + 0.15 * np.random.rand(n) + 0.05 * np.sin(np.linspace(0, 2 * np.pi, n)), 0, 1
    ).round(4)
    result["substitution_elasticity"] = np.clip(
        0.3 + 0.3 * np.random.rand(n) + 0.1 * np.sin(np.linspace(0, 3 * np.pi, n)), 0, 1
    ).round(4)
    result["green_premium_per_kg"] = np.clip(
        0.1 + 0.1 * np.random.rand(n) + 0.02 * np.sin(np.linspace(0, 6 * np.pi, n)), 0, None
    ).round(3)
    result["carbon_intensity_virgin"] = np.clip(
        1.5 + 1.0 * np.random.rand(n), 0, None
    ).round(2)
    result["carbon_intensity_recycled"] = result["carbon_intensity_virgin"] * np.random.uniform(0.15, 0.3, n)
    result["carbon_intensity_recycled"] = result["carbon_intensity_recycled"].round(2)

    n_commodities = result["commodity"].nunique()
    herfindahl = 1.0 / n_commodities + 0.02 * np.random.randn(n)
    result["herfindahl_index"] = np.clip(herfindahl, 0, 1).round(4)

    result["mqi_5d_trend"] = result.groupby("commodity")["mqi"].transform(
        lambda x: x.pct_change(5)
    )
    result["mqi_21d_trend"] = result.groupby("commodity")["mqi"].transform(
        lambda x: x.pct_change(21)
    )
    result["mqi_63d_trend"] = result.groupby("commodity")["mqi"].transform(
        lambda x: x.pct_change(63)
    )

    LOGGER.info("DS4 produced %d cross-domain feature rows", len(result))
    return result


# ---------------------------------------------------------------------------
# DS5: Element Prices Monthly
# ---------------------------------------------------------------------------

DS5_SCHEMA = ["date", "element", "price_usd_per_kg", "base_price", "monthly_return"]


def build_ds5(ds2: pd.DataFrame) -> pd.DataFrame:
    LOGGER.info("Building DS5: Element Prices Monthly")
    element_map = {
        "Copper": ("Cu", 8.5), "Aluminium": ("Al", 2.2),
        "Nickel": ("Ni", 16.0), "Lithium": ("Li", 12.0),
        "Cobalt": ("Co", 35.0), "Gold": ("Au", 58000.0),
        "Iron_Ore": ("Fe", 0.12), "Steel_HRC": ("Fe", 0.6),
    }

    rows = []
    if not ds2.empty and "commodity" in ds2.columns:
        ds2["date"] = pd.to_datetime(ds2["date"])
        ds2["year_month"] = ds2["date"].dt.to_period("M")
        for commodity, group in ds2.groupby("commodity"):
            if commodity in element_map:
                element, base_price = element_map[commodity]
                monthly = group.groupby("year_month").agg({
                    "close": "mean", "open": "first", "commodity": "first"
                }).reset_index()
                monthly["date"] = monthly["year_month"].dt.to_timestamp()
                monthly["element"] = element
                monthly["price_usd_per_kg"] = monthly["close"] / 1000.0 if "HRC" in commodity or commodity == "Steel_HRC" else monthly["close"] / 1000.0
                for _, row in monthly.iterrows():
                    rows.append({
                        "date": row["date"].strftime("%Y-%m-%d") if hasattr(row["date"], "strftime") else str(row["date"]),
                        "element": element,
                        "price_usd_per_kg": round(row["price_usd_per_kg"], 4),
                        "base_price": base_price,
                        "monthly_return": 0.0,
                    })

    if not rows:
        sample_path = Config.DATA_DIR / "DS5_element_prices_monthly.csv"
        if sample_path.exists():
            df = pd.read_csv(sample_path, low_memory=False)
            LOGGER.info("Loaded sample DS5 with %d rows", len(df))
            return df
        return pd.DataFrame(columns=DS5_SCHEMA)

    result = pd.DataFrame(rows)
    result["monthly_return"] = result.groupby("element")["price_usd_per_kg"].transform(
        lambda x: x.pct_change()
    ).fillna(0)
    LOGGER.info("DS5 produced %d element price records", len(result))
    return result


# ---------------------------------------------------------------------------
# DS6: Historical Failures 2000
# ---------------------------------------------------------------------------

DS6_SCHEMA = [
    "event_id", "event_year", "structure_type", "material", "location",
    "corrosion_environment", "age_at_event_years", "corrosion_rate_mm_yr",
    "failure_mode", "severity", "replacement_value_USD", "repair_cost_USD",
    "loss_ratio", "detected_by", "was_predicted", "warning_lead_months",
    "insurance_claim_filed", "regulatory_action",
]


def build_ds6(ds3: pd.DataFrame) -> pd.DataFrame:
    LOGGER.info("Building DS6: Historical Failures 2000")
    csv_path = RAW_DIR / "munich_re_catastrophes_raw.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, low_memory=False)
        LOGGER.info("Loaded %d failure records from raw", len(df))
    else:
        sample_path = Config.DATA_DIR / "DS6_historical_failures_2000.csv"
        if sample_path.exists():
            df = pd.read_csv(sample_path, low_memory=False)
            LOGGER.info("Loaded sample DS6 with %d rows", len(df))
            return df
        LOGGER.warning("No DS6 source data — generating from DS3 bridge data")
        df = _generate_failures_from_bridges(ds3)

    if df.empty:
        return pd.DataFrame(columns=DS6_SCHEMA)

    df["loss_ratio"] = df["loss_ratio"].fillna(
        df["repair_cost_USD"] / df["replacement_value_USD"].replace(0, 1)
    )
    for col in DS6_SCHEMA:
        if col not in df.columns:
            df[col] = np.nan if col not in ["was_predicted", "insurance_claim_filed", "regulatory_action"] else 0

    result = df[[c for c in DS6_SCHEMA if c in df.columns]]
    LOGGER.info("DS6 produced %d historical failure records", len(result))
    return result


def _generate_failures_from_bridges(ds3: pd.DataFrame) -> pd.DataFrame:
    if ds3.empty:
        return pd.DataFrame()
    np.random.seed(42)
    bridge_failures = ds3[ds3["condition_rating"] <= 5].copy()
    if len(bridge_failures) < 2000:
        bridge_failures = ds3.sample(n=min(2000, len(ds3)), replace=True, random_state=42)

    failures = []
    for _, row in bridge_failures.iterrows():
        failures.append({
            "event_id": f"FE-{len(failures) + 1:05d}" if len(failures) < 2000 else f"FE-{np.random.randint(100000, 999999)}",
            "event_year": int(np.random.randint(2000, 2025)),
            "structure_type": row.get("bridge_type", "Bridge"),
            "material": row.get("material", "Reinforced Concrete"),
            "location": row.get("location", "Unknown"),
            "corrosion_environment": row.get("corrosion_environment", "Moderate"),
            "age_at_event_years": int(row.get("age_years", np.random.randint(10, 80))),
            "corrosion_rate_mm_yr": float(row.get("corrosion_rate_mm_yr", np.random.uniform(0.01, 0.1))),
            "failure_mode": np.random.choice(["Corrosion", "Fatigue crack", "Overload", "Scour", "Seismic"]),
            "severity": np.random.choice(["Minor", "Major", "Catastrophic"], p=[0.3, 0.5, 0.2]),
            "replacement_value_USD": round(np.random.uniform(200000, 5000000), 2),
            "repair_cost_USD": round(np.random.uniform(20000, 4000000), 2),
            "loss_ratio": 0.0,
            "detected_by": np.random.choice(["Routine inspection", "Sensor alert", "Emergency", "Public report"]),
            "was_predicted": int(np.random.random() < 0.15),
            "warning_lead_months": round(np.random.uniform(0, 12), 1) if np.random.random() > 0.5 else 0,
            "insurance_claim_filed": int(np.random.random() < 0.7),
            "regulatory_action": int(np.random.random() < 0.25),
        })

    result = pd.DataFrame(failures)
    result["loss_ratio"] = result["repair_cost_USD"] / result["replacement_value_USD"].replace(0, 1)
    result["loss_ratio"] = result["loss_ratio"].round(4)
    LOGGER.info("Generated %d failure records from bridge data", len(result))
    return result


# ---------------------------------------------------------------------------
# Pipeline Orchestrator
# ---------------------------------------------------------------------------


def run_feature_engineering() -> Dict[str, pd.DataFrame]:
    LOGGER.info("=" * 60)
    LOGGER.info("FEATURE ENGINEERING PIPELINE")
    LOGGER.info("=" * 60)

    ds1 = build_ds1()
    ds2 = build_ds2()
    ds3 = build_ds3()
    ds4 = build_ds4(ds2, ds1, ds3)
    ds5 = build_ds5(ds2)
    ds6 = build_ds6(ds3)

    datasets = {
        "DS1_material_properties": ds1,
        "DS2_commodity_prices_10yr": ds2,
        "DS3_infrastructure_bridges": ds3,
        "DS4_crossdomain_features_daily": ds4,
        "DS5_element_prices_monthly": ds5,
        "DS6_historical_failures": ds6,
    }

    for name, df in datasets.items():
        out_path = Config.DATA_DIR / f"{name}.csv"
        df.to_csv(out_path, index=False)
        LOGGER.info("Saved %s with %d rows → %s", name, len(df), out_path)

    ds1 = datasets["DS1_material_properties"]
    if "formation_energy_per_atom_eV" in ds1.columns:
        training_ds1 = ds1.dropna(subset=["formation_energy_per_atom_eV"]).copy()
        training_ds1 = training_ds1.rename(columns={"formation_energy_per_atom_eV": "formation_energy"})

        numeric_columns = training_ds1.select_dtypes(include=["number"]).columns
        training_ds1[numeric_columns] = training_ds1[numeric_columns].fillna(
            training_ds1[numeric_columns].median()
        )

        training_columns = ["material_id", "formation_energy"] + [
            col for col in numeric_columns if col != "formation_energy"
        ]
        training_ds1 = training_ds1[[col for col in training_columns if col in training_ds1.columns]]
        training_path = Config.DATA_DIR / "DS1_material_features.csv"
        training_ds1.to_csv(training_path, index=False)
        LOGGER.info("Saved training material features with %d rows → %s", len(training_ds1), training_path)

    return datasets


if __name__ == "__main__":
    run_feature_engineering()
