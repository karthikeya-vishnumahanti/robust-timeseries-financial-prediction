"""Realistic transaction cost and market-impact slippage model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TransactionCostModel:
    """Models brokerage/spread fees (10 bps) plus execution slippage (5 bps) = 15 bps."""

    transaction_cost_bps: float = 10.0
    slippage_bps: float = 5.0

    @property
    def total_bps(self) -> float:
        """Combined one-way cost in basis points."""
        return float(self.transaction_cost_bps + self.slippage_bps)

    @property
    def total_rate(self) -> float:
        """Combined cost as a decimal fraction (15 bps = 0.0015)."""
        return self.total_bps * 1e-4

    def compute_cost(self, turnover: float) -> float:
        """Compute cost deducted for a given portfolio turnover fraction."""
        return float(turnover) * self.total_rate
