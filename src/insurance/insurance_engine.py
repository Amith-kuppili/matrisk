"""Insurance Engine for MatRisk AI.

This module uses the material intelligence inference service to estimate
failure probabilities for assets, and then builds a simple financial
model to compute insurance premiums, claim probability, expected loss,
reserve requirements and loss ratios. The engine updates the
portfolio's insurance pool after any scenario injection or portfolio
action.

The assumptions made are intentionally simple so that the code is
readable and unit‑testable:

* Premium is computed as the product of the asset's market value, its
  risk score (derived from the inference engine) and its failure
  probability.
* Claim probability is the failure probability returned by the
  inference model.
* Expected loss is simply *price × failure probability*.
* Reserve requirement is a fixed fraction (30 %) of the expected loss.
* Loss ratio is *expected loss / premium*; a ratio greater than 1
  indicates that the insurance is under‑priced.

The engine stores the computed premiums as a dynamic attribute on
``Asset`` so that downstream components (e.g. the portfolio manager)
can query the most recent data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from src.portfolio.portfolio_manager import Asset, PortfolioManager
from src.inference.inference_service import InferenceService

# Default reserve factor
RESERVE_FACTOR = 0.3


@dataclass
class AssetInsurance:
    """Container for insurance metrics of a single asset."""

    premium: float
    claim_probability: float
    expected_loss: float
    reserve_requirement: float
    loss_ratio: float


class InsuranceEngine:
    """Orchestrates premium calculation and pool updates.

    Parameters
    ----------
    portfolio_manager:
        The :class:`PortfolioManager` holding the current asset
        collection.
    inference_service:
        Instance of :class:`InferenceService` used to fetch failure
        probabilities.
    """

    def __init__(self, portfolio_manager: PortfolioManager, inference_service: InferenceService):
        self.portfolio_manager = portfolio_manager
        self.inference = inference_service

    # ---------------------------------------------------------------------
    # Core calculation
    # ---------------------------------------------------------------------
    def _calculate_for_asset(self, asset: Asset) -> AssetInsurance:
        """Return insurance metrics for ``asset``.

        The method interacts with :class:`InferenceService` to obtain
        the latest failure probability and then derives the other
        metrics.
        """

        # Obtain latest failure probability – the inference service
        # returns a dict with ``failure_probability`` in its prediction.
        result = self.inference.predict_material(
            {
                "material_id": asset.asset_id,
                "composition": asset.material,
            }
        )
        fp = result.get("prediction", {}).get("failure_probability", asset.failure_probability)

        # Ensure fp is a float in [0,1]
        fp = max(0.0, min(1.0, fp))
        value = asset.current_value

        # Simple premium model: value × risk_score × failure probability
        premium = value * asset.risk_score * fp
        expected_loss = value * fp
        reserve_requirement = expected_loss * RESERVE_FACTOR
        loss_ratio = expected_loss / premium if premium > 0 else float("inf")

        return AssetInsurance(
            premium=premium,
            claim_probability=fp,
            expected_loss=expected_loss,
            reserve_requirement=reserve_requirement,
            loss_ratio=loss_ratio,
        )

    # ---------------------------------------------------------------------
    # Portfolio‑level updates
    # ---------------------------------------------------------------------
    def update_all_premiums(self) -> Dict[str, AssetInsurance]:
        """Recalculate insurance for every asset and store the results.

        Returns:
            Mapping of ``asset_id`` to :class:`AssetInsurance`.
        """

        insurance_map: Dict[str, AssetInsurance] = {}
        total_premium = 0.0
        for asset in self._iter_assets():
            ins = self._calculate_for_asset(asset)
            # Dynamically attach premium to the asset for downstream
            # consumers.  The attribute name is chosen to avoid
            # conflicts with the dataclass definition.
            setattr(asset, "current_premium", ins.premium)
            insurance_map[asset.asset_id] = ins
            total_premium += ins.premium

        # Store the total premium in the portfolio for quick
        # reference.  If the attribute did not exist before it will be
        # created lazily.
        self.portfolio_manager.total_premium = total_premium

        return insurance_map

    def _iter_assets(self):
        for asset in self.portfolio_manager.infrastructure.values():
            yield asset
        for asset in self.portfolio_manager.commodities.values():
            yield asset

    # ---------------------------------------------------------------------
    # Integration helper – call after scenario injection
    # ---------------------------------------------------------------------
    def refresh_after_scenario(self) -> None:
        """Convenience wrapper that re‑calculates premiums.

        This method should be invoked by the scenario engine once a
        scenario has been applied.  It keeps the portfolio's
        ``total_premium`` attribute in sync with the current asset
        state.
        """

        self.update_all_premiums()

    # ---------------------------------------------------------------------
    # Summary extraction – useful for unit tests or analytics
    # ---------------------------------------------------------------------
    def summary(self) -> Dict[str, float]:
        """Return aggregate premium statistics for the portfolio.

        The returned dictionary contains:

        * ``total_premium`` – sum of all per‑asset premiums.
        * ``average_loss_ratio`` – mean loss ratio across assets.
        """

        if not hasattr(self.portfolio_manager, "total_premium"):
            self.update_all_premiums()

        total_premium = self.portfolio_manager.total_premium
        assets = list(self._iter_assets())
        loss_ratios = [
            getattr(a, "current_premium", 0.0) / (a.current_premium or 1)
            for a in assets
        ]
        avg_loss_ratio = sum(loss_ratios) / len(loss_ratios) if assets else 0.0

        return {
            "total_premium": total_premium,
            "average_loss_ratio": avg_loss_ratio,
        }

# End of file
