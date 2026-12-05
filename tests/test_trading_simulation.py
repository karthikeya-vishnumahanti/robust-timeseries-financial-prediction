"""Tests for directional signal generation, transaction cost model, and backtester."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rtfp.simulation.backtester import TradingBacktester
from rtfp.simulation.cost_model import TransactionCostModel
from rtfp.simulation.signals import generate_directional_signals


def test_directional_signals_and_cost_model() -> None:
    sigs = generate_directional_signals(np.array([0.002, -0.001, 0.0]))
    assert np.array_equal(sigs, np.array([1.0, -1.0, 0.0]))

    cost_model = TransactionCostModel(transaction_cost_bps=10.0, slippage_bps=5.0)
    assert pytest.approx(cost_model.total_bps) == 15.0
    assert pytest.approx(cost_model.total_rate) == 0.0015
    assert pytest.approx(cost_model.compute_cost(0.20)) == 0.0003


def test_trading_backtester_pnl_and_turnover() -> None:
    df = pd.DataFrame(
        {
            "symbol_id": [0, 0, 0],
            "date_id": [1, 2, 3],
            "time_id": [1, 1, 1],
            "y": [0.01, -0.01, 0.02],
            "y_pred": [0.001, -0.001, 0.001],  # signals: +1, -1, +1 -> always right
        }
    )
    bt = TradingBacktester(cost_model=TransactionCostModel(10.0, 5.0), trading_days_per_year=252)
    res = bt.run(df)

    # Gross returns are +0.01, +0.01, +0.02 => total gross PnL = 0.04
    assert pytest.approx(res.total_gross_pnl) == 0.04
    assert res.total_net_pnl < res.total_gross_pnl
    assert res.avg_daily_turnover > 0.0
