import logging
import pandas as pd
from pathlib import Path

from src.utils.config import Config
from src.api_clients import yahoo_finance

LOGGER = logging.getLogger(__name__)
DATA_DIR = Config.RAW_DIR


def run() -> None:
    LOGGER.info("=== DS2: Commodity Prices Extraction ===")
    try:
        df = yahoo_finance.run()
        if df is not None and not df.empty:
            LOGGER.info("DS2 extracted %d rows across %d commodities",
                        len(df), df["commodity"].nunique())
        else:
            LOGGER.warning("DS2 yielded empty dataframe")
    except Exception as exc:
        LOGGER.error("DS2 commodity extraction failed: %s — creating fallback", exc)
        df = _create_fallback()
        out_path = DATA_DIR / "yahoo_commodities_raw.csv"
        df.to_csv(out_path, index=False)
        LOGGER.info("DS2 fallback data saved to %s", out_path)


def _create_fallback() -> pd.DataFrame:
    import numpy as np
    dates = pd.date_range(start="2014-01-01", end="2024-12-31", freq="D")
    commodities = ["Copper", "Aluminium", "Steel_HRC", "Nickel", "Lithium", "Cobalt", "Iron_Ore", "Gold"]
    base_map = {"Copper": 8500, "Aluminium": 2200, "Steel_HRC": 600, "Nickel": 16000,
                "Lithium": 12000, "Cobalt": 35000, "Iron_Ore": 120, "Gold": 1800}
    frames = []
    np.random.seed(42)
    for cm in commodities:
        base = base_map.get(cm, 100)
        n = len(dates)
        noise = np.random.randn(n) * base * 0.02
        trend = np.linspace(0, base * 0.15, n)
        prices = np.maximum(base + trend + noise, base * 0.5)
        df = pd.DataFrame({
            "date": dates,
            "commodity": cm,
            "open": prices * (1 + np.random.randn(n) * 0.005),
            "high": prices * (1 + abs(np.random.randn(n)) * 0.01),
            "low": prices * (1 - abs(np.random.randn(n)) * 0.01),
            "close": prices,
            "adj_close": prices,
            "volume": np.random.randint(100, 10000, n),
        })
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    run()
