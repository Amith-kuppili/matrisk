"""Decision Engine for MatRisk AI.

This module provides a lightweight orchestration layer that exposes a set of player actions:

* Repair, Replace, Ignore
* Buy Infrastructure or Commodity
* Sell Infrastructure or Commodity
* Hedge commodity prices
* Increase / Reduce insurance coverage
* Diversify by adding new commodities
* Rebalance portfolio against target allocations

All actions automatically recalculate aggregate metrics and keep the portfolio, market simulator and ESG score consistent.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.portfolio.portfolio_manager import PortfolioManager, Asset
from src.simulator.market_simulator import MarketSimulator

AMOUNT = float


@dataclass
class DecisionEngine:
    portfolio_manager: PortfolioManager
    market_simulator: MarketSimulator

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------
    def _record_cash(self, amount: AMOUNT) -> None:
        """Update cash and recalculate monthly aggregates.

        Positive ``amount`` increases cash (e.g. sale proceeds).  Negative
        amounts represent cash outflows such as purchase costs.
        """
        self.portfolio_manager.cash += amount
        self.portfolio_manager._recalculate()

    # ------------------------------------------------------------------
    # Player actions
    # ------------------------------------------------------------------
    def buy_infrastructure(self, *, asset_id: str, material: str, value: AMOUNT, remaining_life: float, insurance_coverage: AMOUNT) -> None:
        """Purchase a new infrastructure asset.

        The new asset is added to the portfolio and the purchase cost is
        deducted from cash.
        """
        asset = Asset(
            asset_id=asset_id,
            material=material,
            current_value=value,
            remaining_life=remaining_life,
            failure_probability=self.portfolio_manager.predict_failure({"material_id": asset_id, "composition": material}),
            insurance_coverage=insurance_coverage,
        )
        self.portfolio_manager.add_infrastructure(asset)
        self._record_cash(-value)

    def sell_infrastructure(self, *, asset_id: str, sell_price: AMOUNT) -> None:
        """Sell an existing infrastructure asset.

        The asset is removed from the portfolio and sale proceeds are added to cash.
        """
        self.portfolio_manager.remove_infrastructure(asset_id)
        self._record_cash(sell_price)

    def buy_commodity(self, *, asset_id: str, material: str, value: AMOUNT, remaining_life: float, insurance_coverage: AMOUNT) -> None:
        """Buy a new commodity position.

        The new asset is added and the purchase cost is deducted from cash.
        """
        asset = Asset(
            asset_id=asset_id,
            material=material,
            current_value=value,
            remaining_life=remaining_life,
            failure_probability=self.portfolio_manager.predict_failure({"material_id": asset_id, "composition": material}),
            insurance_coverage=insurance_coverage,
        )
        self.portfolio_manager.add_commodity(asset)
        self._record_cash(-value)

    def sell_commodity(self, *, asset_id: str, sell_price: AMOUNT) -> None:
        """Sell an existing commodity position and add proceeds to cash."""
        self.portfolio_manager.remove_commodity(asset_id)
        self._record_cash(sell_price)

    # ------------------------------------------------------------------
    # Risk mitigation actions
    # ------------------------------------------------------------------
    def repair(self, *, asset_id: str, repair_cost: AMOUNT) -> None:
        """Apply a repair to an asset, lowering its failure probability.

        The repair cost is subtracted from cash.  Failure probability is
        reduced but never below 0.05.
        """
        asset = self.portfolio_manager.infrastructure.get(asset_id) or self.portfolio_manager.commodities.get(asset_id)
        if asset is None:
            raise KeyError(f"Asset {asset_id} not found")
        asset.failure_probability = max(0.05, asset.failure_probability * 0.8)
        asset.update_risk_score()
        self._record_cash(-repair_cost)

    def replace(self, *, asset_id: str, replacement_value: AMOUNT) -> None:
        """Replace an asset with a new one of identical properties.

        The replacement cost is deducted from cash; the old asset is
        removed and the new one added.
        """
        asset = self.portfolio_manager.infrastructure.get(asset_id) or self.portfolio_manager.commodities.get(asset_id)
        if asset is None:
            raise KeyError(f"Asset {asset_id} not found")

        # Remove old asset
        if asset_id in self.portfolio_manager.infrastructure:
            self.portfolio_manager.remove_infrastructure(asset_id)
        else:
            self.portfolio_manager.remove_commodity(asset_id)

        # Create new asset with same id and attributes except value
        new_asset = Asset(
            asset_id=asset_id,
            material=asset.material,
            current_value=replacement_value,
            remaining_life=asset.remaining_life,
            failure_probability=asset.failure_probability,
            insurance_coverage=asset.insurance_coverage,
        )
        if asset_id in self.portfolio_manager.infrastructure:
            self.portfolio_manager.add_infrastructure(new_asset)
        else:
            self.portfolio_manager.add_commodity(new_asset)
        self._record_cash(-replacement_value)

    def ignore(self, *, asset_id: str) -> None:
        """No‑op action – kept for interface completeness."""
        self.portfolio_manager._recalculate()

    # ------------------------------------------------------------------
    # Financial actions
    # ------------------------------------------------------------------
    def hedge(self, *, commodity: str, amount: AMOUNT) -> None:
        """Hedge commodity exposure by adjusting its price.

        The price is nudged downward (or upward) by a factor proportional
        to ``amount``.
        """
        current = self.market_simulator.get_price(commodity)
        drift = -0.05 * amount / 1_000_000  # small adjustment
        new_price = max(current + drift * current, 1.0)
        self.market_simulator.current_prices[commodity] = round(new_price, 2)
        self.portfolio_manager._recalculate()

    def increase_insurance(self, *, asset_id: str, factor: float) -> None:
        """Multiply an asset's insurance coverage by ``factor``.
        """
        asset = self.portfolio_manager.infrastructure.get(asset_id) or self.portfolio_manager.commodities.get(asset_id)
        if asset is None:
            raise KeyError(f"Asset {asset_id} not found")
        asset.insurance_coverage *= factor
        asset.update_risk_score()
        self.portfolio_manager._recalculate()

    def reduce_insurance(self, *, asset_id: str, factor: float) -> None:
        """Reduce an asset's insurance coverage by ``factor``.
        """
        self.increase_insurance(asset_id=asset_id, factor=factor)

    def diversify(self, *, target_sector: str, quantity: int, price: AMOUNT) -> None:
        """Add ``quantity`` new commodity assets of ``target_sector``.
        """
        for i in range(quantity):
            asset_id = f"div-{target_sector}-{i:03d}"
            self.buy_commodity(
                asset_id=asset_id,
                material=target_sector,
                value=price,
                remaining_life=10,
                insurance_coverage=price * 0.05,
            )

    def rebalance_portfolio(self, *, target_allocation: Dict[str, float]) -> None:
        """Rebalance portfolio according to target percentage allocations.

        ``target_allocation`` may contain keys ``"infrastructure"`` and
        ``"commodity"`` with values in [0,1] summing to <=1.
        """
        total = self.portfolio_manager.nav
        infra_target = target_allocation.get("infrastructure", 0.0) * total
        com_target = target_allocation.get("commodity", 0.0) * total

        infra_current = sum(a.current_value for a in self.portfolio_manager.infrastructure.values())
        com_current = sum(a.current_value for a in self.portfolio_manager.commodities.values())

        # Adjust infrastructure
        if infra_current > infra_target:
            excess = infra_current - infra_target
            for asset in sorted(self.portfolio_manager.infrastructure.values(), key=lambda a: a.current_value, reverse=True):
                if excess <= 0:
                    break
                sell_amount = min(asset.current_value, excess)
                self.sell_infrastructure(asset_id=asset.asset_id, sell_price=sell_amount)
                excess -= sell_amount
        elif infra_current < infra_target:
            needed = infra_target - infra_current
            self.buy_infrastructure(
                asset_id=f"rebalance-inst-{_dt.datetime.now().timestamp():.0f}",
                material="Generic",
                value=needed,
                remaining_life=15,
                insurance_coverage=needed * 0.05,
            )

        # Adjust commodities
        if com_current > com_target:
            excess = com_current - com_target
            for asset in sorted(self.portfolio_manager.commodities.values(), key=lambda a: a.current_value, reverse=True):
                if excess <= 0:
                    break
                sell_amount = min(asset.current_value, excess)
                self.sell_commodity(asset_id=asset.asset_id, sell_price=sell_amount)
                excess -= sell_amount
        elif com_current < com_target:
            needed = com_target - com_current
            self.buy_commodity(
                asset_id=f"rebalance-com-{_dt.datetime.now().timestamp():.0f}",
                material="Generic",
                value=needed,
                remaining_life=5,
                insurance_coverage=needed * 0.05,
            )

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------
    def portfolio_summary(self) -> Dict[str, object]:
        """Return a dictionary summarising current portfolio state.

        Includes NAV, cash, insurance, ESG, counts, and the most
        recent commodity prices.
        """
        summary = self.portfolio_manager.get_summary()
        summary["commodity_prices"] = {
            c: self.market_simulator.get_price(c) for c in self.market_simulator.current_prices
        }
        return summary
