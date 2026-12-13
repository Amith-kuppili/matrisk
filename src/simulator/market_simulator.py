"""Market Simulator module for MatRisk AI.

This module models daily price movements for a set of core commodities
used throughout the portfolio and inference services.  It is purposely
light‑weight yet realistic enough for unit testing and demo purposes.

Supported commodities
---------------------
- steel
- copper
- nickel
- aluminium
- lithium
- cobalt
- iron_ore
- rare_earth_index

Supported market regimes
-----------------------
- bull
- bear
- sideways

Simulated shocks (can be injected via :pymeth:`inject_event`)
-----------------------------------------------------------
- supply_shock (commodity: <name>, magnitude: <float>)
- demand_shock (commodity: <name>, magnitude: <float>)
- inflation (factor: <float>)
- interest_rate_shock (factor: <float>)
- climate_event (commodities: List[str], magnitude: <float>)

Each simulated day applies a stochastic process (geometric Brownian
motion) with a drift that is adjusted by the currently active market
regime and any pending shocks.  Shocks are *sticky* until an explicit
reset event occurs.
"""

from __future__ import annotations

import datetime as _dt
import random as _rnd
from dataclasses import dataclass, field
from typing import Dict, List, MutableMapping, Optional

# -----------------------------------------------------------------------------
# Commodity definitions
# -----------------------------------------------------------------------------
COMMODITY_NAMES: List[str] = [
    "steel",
    "copper",
    "nickel",
    "aluminium",
    "lithium",
    "cobalt",
    "iron_ore",
    "rare_earth_index",
]

# Default base prices (USD per unit). Chosen to be roughly realistic.
BASE_PRICES: Dict[str, float] = {
    "steel": 650.0,
    "copper": 4_200.0,
    "nickel": 17_500.0,
    "aluminium": 2_300.0,
    "lithium": 30_000.0,
    "cobalt": 45_000.0,
    "iron_ore": 400.0,
    "rare_earth_index": 12_000.0,
}

# -----------------------------------------------------------------------------
# Helper data structures
# -----------------------------------------------------------------------------
@dataclass
class MarketEvent:
    """Represents an external event that modifies market dynamics."""

    type: str
    magnitude: float = 0.0
    commodities: Optional[List[str]] = None

# -----------------------------------------------------------------------------
# Market Simulator
# -----------------------------------------------------------------------------
@dataclass
class MarketSimulator:
    start_date: _dt.date
    days: int = 0
    current_prices: Dict[str, float] = field(default_factory=dict)
    history: List[Dict[str, float]] = field(default_factory=list)
    active_events: List[MarketEvent] = field(default_factory=list)
    regime: str = "sideways"  # default

    def __post_init__(self) -> None:
        self.current_prices = {c: BASE_PRICES[c] for c in COMMODITY_NAMES}
        self.history.append(self.current_prices.copy())

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def inject_event(self, event: MarketEvent) -> None:
        """Add an event that will influence subsequent days.

        The simulator keeps the event in *active_events* until the user
        explicitly clears it by passing the same event with a magnitude of
        zero.
        """
        # Remove any existing event of the same type
        self.active_events = [e for e in self.active_events if e.type != event.type]
        if event.magnitude != 0:
            self.active_events.append(event)

    def set_regime(self, regime: str) -> None:
        if regime not in {"bull", "bear", "sideways"}:
            raise ValueError("Unsupported regime: %s" % regime)
        self.regime = regime

    def simulate_day(self) -> None:
        """Advance the simulation by one day, updating prices."""
        self.days += 1
        drift = self._base_drift()
        vol = 0.01  # 1% daily volatility
        for commodity in COMMODITY_NAMES:
            factor = 1.0
            # Apply regime drift
            if self.regime == "bull":
                factor += 0.001  # +0.1% per day
            elif self.regime == "bear":
                factor -= 0.001
            # Apply active events
            for event in self.active_events:
                if event.type == "supply_shock" and commodity in event.commodities:
                    factor -= event.magnitude
                if event.type == "demand_shock" and commodity in event.commodities:
                    factor += event.magnitude
                if event.type == "inflation":
                    factor += event.magnitude
                if event.type == "interest_rate_shock":
                    # interest rates reduce demand for most commodities
                    if commodity not in {"rare_earth_index"}:
                        factor -= event.magnitude
                if event.type == "climate_event" and commodity in event.commodities:
                    # Assume climate event causes supply disruption
                    factor -= event.magnitude
            # Random normal drift component
            step = _rnd.gauss(drift, vol)
            price_change = self.current_prices[commodity] * (step + (factor - 1))
            new_price = max(self.current_prices[commodity] + price_change, 1.0)
            self.current_prices[commodity] = round(new_price, 2)
        self.history.append(self.current_prices.copy())

    def run(self, n_days: int) -> None:
        for _ in range(n_days):
            self.simulate_day()

    # ---------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------
    def _base_drift(self) -> float:
        """Base market drift for a day based on statistical return."""
        # Empirical annual drift (approx 5%) packed into daily terms
        annual_drift = 0.05
        return annual_drift / 252.0

    def get_price(self, commodity: str) -> float:
        """Return the most recent price for a commodity."""
        return self.current_prices[commodity]

    def get_history(self) -> List[Dict[str, float]]:
        """Return a list of daily price dictionaries."""
        return self.history.copy()


# -----------------------------------------------------------------------------
# Example usage (commented out – meant for illustrative purposes).
# -----------------------------------------------------------------------------
# if __name__ == "__main__":
#     sim = MarketSimulator(start_date=_dt.date.today())
#     sim.set_regime("bull")
#     sim.inject_event(MarketEvent(type="supply_shock", magnitude=0.02, commodities=["copper", "nickel"]))
#     sim.run(10)
#     for day, prices in enumerate(sim.get_history()):
#         print(f"Day {day}: {prices}")
