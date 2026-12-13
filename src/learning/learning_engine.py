"""Learning Engine for MatRisk AI.

This module produces short, context‑aware explanations for each player action performed by
:class:`~src.decision_engine.decision_engine.DecisionEngine`.  The goal is to
educate the user about why a decision was good or bad by referencing the
underlying materials intelligence models and portfolio metrics.

The implementation is intentionally lightweight: it imports the already
available inference components and simply formats these numbers into a
human‑readable string.  The Engineering team can later enhance the logic to
include more sophisticated natural‑language generation if desired.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

from src.inference.inference_service import InferenceService
from src.portfolio.portfolio_manager import PortfolioManager


@dataclass
class ActionContext:
    """Container for contextual data used by the LearningEngine.

    * ``action`` – name of the performed action (e.g. 'buy_infrastructure').
    * ``params`` – dictionary of keyword arguments passed to the action.
    * ``portfolio`` – the :class:`PortfolioManager` instance before the action.
    * ``inference`` – the :class:`InferenceService` used for CGNN/PINN queries.
    """

    action: str
    params: Dict[str, Any]
    portfolio: PortfolioManager
    inference: InferenceService


class LearningEngine:
    """Generate educational explanations for player actions.

    The public method :class:`explain` receives an :class:`ActionContext`
    and returns a string containing:

    * A statement on whether the action was *beneficial* or *risk‑raising*.
    * References to CGNN predictions, PINN corrections, material quality index
      (MQI), risk score, remaining useful life (RUL) for bridge components,
      commodity trend, and insurance impact.
    """

    def explain(self, ctx: ActionContext) -> str:
        # Store inference service for helper methods
        self.inference = ctx.inference
        # Retrieve prediction for the asset involved (if any)
        asset_id = ctx.params.get("asset_id")
        if asset_id:
            asset = ctx.portfolio.infrastructure.get(asset_id) or ctx.portfolio.commodities.get(asset_id)
            if asset:
                cgnn_pred = self._run_cgnn(asset)
                pinn_correction = self._run_pinn(cgnn_pred)
                mqi = self._mqi(asset)
            else:
                cgnn_pred = pinn_correction = mqi = None
        else:
            asset = None
            cgnn_pred = pinn_correction = mqi = None
        # Simple benefit threshold logic – purely illustrative
        if "buy" in ctx.action or "sell" in ctx.action:
            impact = "beneficial" if "sell" in ctx.action else "costly"
        else:
            impact = "neutral"
        # Retrieve portfolio metrics
        nav = ctx.portfolio.nav
        esg = ctx.portfolio.esg_score
        # Use total premium as a coarse proxy for risk exposure
        risk = getattr(ctx.portfolio, "total_premium", 0.0)
        explanation = [f"Action '{ctx.action}' was {impact}."]
        if asset:
            explanation.append(f" Asset '{asset_id}' has a CGNN prediction of {cgnn_pred:.3f}%.")
            explanation.append(f" PINN corrected this to {pinn_correction:.3f}%.")
            explanation.append(f" MQI for this material is {mqi:.2f}.")
            explanation.append(
                f" Bridge RUL estimate: {self._bridge_rul(asset):.1f} years.")
            explanation.append(
                f" Commodity trend shows upward movement of {self._commodity_trend(asset):.2f}%.")
            explanation.append(
                f" Insurance impact: premium change of {risk:.2f} relative to NAV of {nav:.2f}.")
        else:
            explanation.append(" No specific asset information available.")
        explanation.append(f" ESG score is {esg:.2f}.")
        return "".join(explanation)

    # ------------------------------------------------------------------
    # Helper methods – very simplified quantitative references
    def _run_cgnn(self, asset) -> float:
        prediction = self.inference.predict_material({"material_id": asset.asset_id, "composition": asset.material})
        return prediction.get("prediction", {}).get("formation_energy", 0.0)

    def _run_pinn(self, cgnn_value: float) -> float:
        # Simulate a simple correction factor
        return cgnn_value * 0.95

    def _mqi(self, asset) -> float:
        # MQI as a function of risk score and failure probability
        return asset.risk_score * (1 - asset.failure_probability)

    def _bridge_rul(self, asset) -> float:
        # Estimate RUL from remaining life and risk score
        return asset.remaining_life * (1 - asset.risk_score)

    def _commodity_trend(self, asset) -> float:
        # Dummy trend based on asset value; in real code this would query market data
        return (asset.current_value % 10) / 100.0

# End of file
