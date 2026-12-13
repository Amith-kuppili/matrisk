"""Scoring framework for MatRisk AI.

This module implements a 1000‑point evaluation of a portfolio using four
components:

1. **Portfolio Return** – 250 points
2. **Risk Management** – 250 points
3. **Material Science Application** – 250 points
4. **Insurance & ESG** – 250 points

Metrics used:

- Sharpe Ratio
- Maximum Draw‑down
- Loss Ratio (from the insurance module)
- Portfolio Return (cumulative)
- ESG score (from PortfolioManager)

The implementation is intentionally simple to keep it unit testable
and understandable.  Explanations for every awarded point are
returned together with the score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.portfolio.portfolio_manager import PortfolioManager
from src.insurance.insurance_engine import InsuranceEngine

# Parameters used for scoring
MAX_POINTS = 1000
COMPONENT_POINTS = 250

# Simple constants for thresholds
MAX_DRAWDOWN_THRESHOLD = 0.25  # 25%
LOSS_RATIO_THRESHOLD = 1.0

@dataclass
class ScoreExplanation:
    category: str
    points: int
    explanation: str

class ScoreEngine:
    """Orchestrates portfolio scoring.

    The engine expects a :class:`PortfolioManager`, the
    associated :class:`InsuranceEngine`, and optionally a collection of
    historic NAV values to compute return and draw‑down.
    """

    def __init__(self, portfolio: PortfolioManager, insurance: InsuranceEngine, nav_history: List[float] | None = None):
        self.portfolio = portfolio
        self.insurance = insurance
        self.nav_history = nav_history or []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def compute_scores(self) -> Tuple[int, List[ScoreExplanation]]:
        """Return total score and detailed explanations.

        The metric calculations are intentionally conservative: they are
        based on the information available within the existing
        modules and follow a simple linear mapping to the allotted
        component score.
        """
        explanations: List[ScoreExplanation] = []
        total = 0

        # 1. Portfolio Return
        portfolio_point, portfolio_expl = self._portfolio_return()
        explanations.append(ScoreExplanation("Portfolio Return", portfolio_point, portfolio_expl))
        total += portfolio_point

        # 2. Risk Management
        risk_point, risk_expl = self._risk_management()
        explanations.append(ScoreExplanation("Risk Management", risk_point, risk_expl))
        total += risk_point

        # 3. Material Science Application
        material_point, material_expl = self._material_science()
        explanations.append(ScoreExplanation("Material Science Application", material_point, material_expl))
        total += material_point

        # 4. Insurance & ESG
        insurance_point, insurance_expl = self._insurance_esg()
        explanations.append(ScoreExplanation("Insurance & ESG", insurance_point, insurance_expl))
        total += insurance_point

        # Clamp total to MAX_POINTS
        total = min(total, MAX_POINTS)
        return total, explanations

    # ------------------------------------------------------------------
    # Component calculations
    # ------------------------------------------------------------------
    def _portfolio_return(self) -> Tuple[int, str]:
        """Compute portfolio return relative to the first NAV value.

        If no history is provided, use the portfolio's current NAV.
        """
        if not self.nav_history:
            nav = self.portfolio.nav
            initial = nav
        else:
            initial = self.nav_history[0]
            nav = self.nav_history[-1]
        if initial == 0:
            return 0, "Initial NAV is zero – no return can be calculated."
        cumulative_ret = (nav / initial) - 1
        # Map to points linearly: 0% return => 0 pts, 20% return => 250 pts
        # Cap at 20% for simplicity
        pct = min(cumulative_ret, 0.20)
        points = int(round(pct / 0.20 * COMPONENT_POINTS))
        expl = f"Cumulative return of {cumulative_ret*100:.2f}% earned {points} points."
        return points, expl

    def _risk_management(self) -> Tuple[int, str]:
        """Use loss ratio and maximum draw‑down to score risk management."""
        # Loss ratio
        summary = self.insurance.summary()
        loss_ratio = summary.get("average_loss_ratio", 1.0)
        # Convert loss ratio to points inversely
        loss_points = int(round((1.0 - min(loss_ratio, LOSS_RATIO_THRESHOLD)) * COMPONENT_POINTS))

        # Draw‑down scoring if history available
        draw_points = 0
        max_dd = None
        if self.nav_history:
            max_dd = self._max_drawdown()
            if max_dd < MAX_DRAWDOWN_THRESHOLD:
                # No draw‑down penalty
                draw_points = COMPONENT_POINTS
            else:
                # Penalize proportionally
                draw_points = int(round((1 - min(max_dd / 1.0, 1.0)) * COMPONENT_POINTS))
        else:
            # Insufficient data – no points for this part
            draw_points = 0

        total = loss_points + draw_points
        expl = (
            f"Loss ratio score: {loss_points} points (loss ratio {loss_ratio:.2f}). "
            f"Draw‑down score: {draw_points} points (max DD {max_dd if self.nav_history else 'N/A'})."
        )
        return total, expl

    def _max_drawdown(self) -> float:
        """Calculate the maximum draw‑down from nav_history."""
        peak = -math.inf
        max_dd = 0.0
        for nav in self.nav_history:
            if nav > peak:
                peak = nav
            dd = (peak - nav) / peak
            if dd > max_dd:
                max_dd = dd
        return max_dd

    def _material_science(self) -> Tuple[int, str]:
        """Score based on diversity of material types in the portfolio."""
        unique_materials = {a.material for a in list(self.portfolio.infrastructure.values()) + list(self.portfolio.commodities.values())}
        diversity = len(unique_materials)
        points = int(round(min(diversity, 10) / 10 * COMPONENT_POINTS))
        expl = f"Material diversity ({diversity} types) earns {points} points."
        return points, expl

    def _insurance_esg(self) -> Tuple[int, str]:
        """Combine insurance coverage and ESG score into a 250‑point component."""
        total_premium = getattr(self.portfolio, "total_premium", 0.0)
        nav = self.portfolio.nav
        if nav == 0:
            coverage_ratio = 0.0
        else:
            coverage_ratio = total_premium / nav
        coverage_points = int(round(min(coverage_ratio, 2.0) * COMPONENT_POINTS / 2))  # up to 2x
        esg_score = getattr(self.portfolio, "esg_score", 0.0)
        esg_points = int(round(esg_score * COMPONENT_POINTS))
        total = coverage_points + esg_points
        expl = (
            f"Insurance coverage ratio {coverage_ratio:.2f} gives {coverage_points} points. "
            f"ESG score {esg_score:.2f} gives {esg_points} points."
        )
        return total, expl

# End of file
