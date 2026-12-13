"""Portfolio manager for MatRisk AI project.

This module keeps track of infrastructure assets and commodity positions, cash, NAV, insurance and ESG score.  It uses :class:`src.inference.inference_service.InferenceService` to get a failure‐probability estimate for each asset based on its material properties.

Constraints
-----------
* Total infrastructure assets  = 10
* Total commodity positions    = 8
* Each asset has:
    * asset_id   (unique string)
    * material   (string description)
    * current_value (float)
    * remaining_life (float, years)
    * failure_probability (float, 0‑1)
    * insurance_coverage (float)
    * risk_score (float – derived)

All portfolio state changes trigger automatic recalculation of
NAV, insurance, and ESG score.

The implementation is intentionally lightweight—just enough logic to be unit‑testable and usable by higher‑level services.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List
import math
import logging

from src.inference.inference_service import InferenceService

LOGGER = logging.getLogger(__name__)


@dataclass
class Asset:
    asset_id: str
    material: str
    current_value: float
    remaining_life: float
    failure_probability: float
    insurance_coverage: float
    risk_score: float = field(init=False)

    def __post_init__(self):
        self.update_risk_score()

    def update_risk_score(self):
        """Update the risk score.

        A simplistic risk score is used here.
        In a real system this would be a more complex function of
        failure probability, remaining life, insurance coverage, ESG and
        market volatility.
        """
        # risk_score is higher for higher failure probability and
        # lower remaining life.
        base = self.failure_probability * (1 + self.remaining_life)
        # Protect against division by zero.
        risk = base / (self.insurance_coverage + 1e-6)
        self.risk_score = round(risk, 4)

    def update(self, current_value: float | None = None, remaining_life: float | None = None,
                failure_probability: float | None = None, insurance_coverage: float | None = None):
        if current_value is not None:
            self.current_value = current_value
        if remaining_life is not None:
            self.remaining_life = remaining_life
        if failure_probability is not None:
            self.failure_probability = failure_probability
        if insurance_coverage is not None:
            self.insurance_coverage = insurance_coverage
        self.update_risk_score()


class PortfolioManager:
    """Maintain the portfolio state.

    The portfolio is split into infrastructure assets, commodity positions
    and a cash balance.  All public actions automatically update
    derived metrics.
    """

    def __init__(self, initial_cash: float = 0.0, initial_insurance: float = 0.0):
        self.infrastructure: Dict[str, Asset] = {}
        self.commodities: Dict[str, Asset] = {}
        self.cash: float = initial_cash
        self.insurance: float = initial_insurance
        self.esg_score: float = 0.0
        self.inference = InferenceService()

    # ---------------------------------------------------------------------
    # Asset management helpers
    # ---------------------------------------------------------------------
    def add_infrastructure(self, asset: Asset):
        if len(self.infrastructure) >= 10:
            raise ValueError("Maximum of 10 infrastructure assets reached")
        if asset.asset_id in self.infrastructure:
            raise ValueError(f"Asset {asset.asset_id} already exists")
        self.infrastructure[asset.asset_id] = asset
        self._recalculate()

    def add_commodity(self, asset: Asset):
        if len(self.commodities) >= 8:
            raise ValueError("Maximum of 8 commodity positions reached")
        if asset.asset_id in self.commodities:
            raise ValueError(f"Asset {asset.asset_id} already exists")
        self.commodities[asset.asset_id] = asset
        self._recalculate()

    def remove_infrastructure(self, asset_id: str):
        asset = self.infrastructure.pop(asset_id, None)
        if asset is None:
            raise KeyError(f"Asset {asset_id} not found in infrastructure")
        self.cash += asset.current_value
        self._recalculate()

    def remove_commodity(self, asset_id: str):
        asset = self.commodities.pop(asset_id, None)
        if asset is None:
            raise KeyError(f"Asset {asset_id} not found in commodities")
        self.cash += asset.current_value
        self._recalculate()

    # ---------------------------------------------------------------------
    # Portfolio state updates
    # ---------------------------------------------------------------------
    def update_asset(self, asset_id: str, *, is_infrastructure: bool, **kwargs):
        """Update an existing asset.  Keyword arguments are forwarded to Asset.update.
        """
        target = self.infrastructure if is_infrastructure else self.commodities
        asset = target.get(asset_id)
        if asset is None:
            raise KeyError(f"Asset {asset_id} not found")
        asset.update(**kwargs)
        self._recalculate()

    def _recalculate(self):
        """Recalculate derived metrics after any state change."""
        self._compute_nav()
        self._compute_insurance()
        self._compute_esg()

    # ---------------------------------------------------------------------
    # Derived metrics
    # ---------------------------------------------------------------------
    def _compute_nav(self):
        # NAV = sum of asset values + cash - insurance premiums paid
        assets_value = sum(a.current_value for a in self.infrastructure.values())
        assets_value += sum(a.current_value for a in self.commodities.values())
        self.nav = round(assets_value + self.cash - self.insurance, 2)

    def _compute_insurance(self):
        # Insurance is a simple guard: sum of coverages capped by a % of NAV
        total_coverage = sum(a.insurance_coverage for a in self.infrastructure.values())
        total_coverage += sum(a.insurance_coverage for a in self.commodities.values())
        self.insurance = round(min(total_coverage, self.nav * 0.2), 2)  # 20% of NAV max

    def _compute_esg(self):
        # ESG score is 0‑1; higher value indicates better ESG.
        # Here we use a dummy formula: average (1 - failure_probability) weighted
        all_assets = list(self.infrastructure.values()) + list(self.commodities.values())
        if not all_assets:
            self.esg_score = 0.0
            return
        score = sum(1 - a.failure_probability for a in all_assets) / len(all_assets)
        self.esg_score = round(min(max(score, 0), 1), 4)

    # ---------------------------------------------------------------------
    # Integration helpers
    # ---------------------------------------------------------------------
    def predict_failure(self, material_features: Dict[str, any]) -> float:
        """Return a failure probability estimate for a set of material features.

        The inference service expects the same format as the material
        endpoint.  We reuse :pymeth:`InferenceService.predict_material` and
        extract the ``failure_probability`` field from the returned
        prediction dict.
        """
        result = self.inference.predict_material(material_features)
        # Assume the prediction dict contains a key ``failure_probability``.
        # If not present fall back to a default probability.
        return result.get("prediction", {}).get("failure_probability", 0.05)

    # ---------------------------------------------------------------------
    # Convenience getters
    # ---------------------------------------------------------------------
    def get_summary(self) -> Dict[str, any]:
        """Return a concise overview of the portfolio state."""
        return {
            "nav": self.nav,
            "cash": round(self.cash, 2),
            "insurance": self.insurance,
            "esg_score": self.esg_score,
            "infrastructure_assets": len(self.infrastructure),
            "commodity_positions": len(self.commodities),
        }

    def list_assets(self, *, infrastructure: bool = True, commodities: bool = True):
        assets = []
        if infrastructure:
            assets += list(self.infrastructure.values())
        if commodities:
            assets += list(self.commodities.values())
        return assets

# -------------------------------------------------------------------------
# Example usage (commented out – for illustration only)
# -------------------------------------------------------------------------
# if __name__ == "__main__":
#     pm = PortfolioManager(initial_cash=1_000_000)
#     # Add an infrastructure asset
#     mat_features = {"material_id": "mat_001", "composition": "SiO2", "lattice_params": {"a": 5.0}}
#     fail_prob = pm.predict_failure(mat_features)
#     asset = Asset(asset_id="inst_001", material="Silicon Dioxide", current_value=200_000,
#                    remaining_life=30, failure_probability=fail_prob, insurance_coverage=50_000)
#     pm.add_infrastructure(asset)
#     print(pm.get_summary())
"""
