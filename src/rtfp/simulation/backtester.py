"""Equal-weight long/short portfolio backtester with turnover & cost accounting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rtfp.evaluation.metrics import compute_sharpe_ratio
from rtfp.simulation.cost_model import TransactionCostModel
from rtfp.simulation.signals import generate_directional_signals
from rtfp.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Aggregated portfolio statistics and daily PnL series."""

    daily_df: pd.DataFrame
    mean_gross_return: float
    mean_net_return: float
    gross_sharpe: float
    net_sharpe: float
    total_gross_pnl: float
    total_net_pnl: float
    avg_daily_turnover: float


class TradingBacktester:
    """Evaluates out-of-fold directional forecasts under transaction costs & slippage."""

    def __init__(
        self,
        cost_model: TransactionCostModel | None = None,
        trading_days_per_year: int = 252,
        signal_threshold: float = 0.0,
    ) -> None:
        self.cost_model = cost_model or TransactionCostModel()
        self.trading_days_per_year = trading_days_per_year
        self.signal_threshold = signal_threshold

    def run(
        self,
        df: pd.DataFrame,
        y_true_col: str = "y",
        y_pred_col: str = "y_pred",
        symbol_col: str = "symbol_id",
        date_col: str = "date_id",
        time_col: str = "time_id",
    ) -> BacktestResult:
        """Simulate equal-weight directional long/short positions across symbols over time."""
        work = df[[symbol_col, date_col, time_col, y_true_col, y_pred_col]].copy()
        work = work.sort_values([symbol_col, date_col, time_col], kind="mergesort")
        work["signal"] = generate_directional_signals(
            work[y_pred_col].to_numpy(), threshold=self.signal_threshold
        )

        # Position change per symbol across consecutive observations (entry from 0 on first step)
        prev_signal = work.groupby(symbol_col, sort=False)["signal"].shift(1).fillna(0.0)
        work["abs_pos_change"] = np.abs(work["signal"] - prev_signal)
        work["gross_pnl_row"] = work["signal"] * work[y_true_col]

        # Aggregate equally weighted per date_id (mean across all symbol-slot observations in that day)
        daily = (
            work.groupby(date_col, sort=True)
            .agg(
                gross_return=("gross_pnl_row", "mean"),
                turnover=("abs_pos_change", "mean"),
            )
            .reset_index()
        )
        # Scale turnover so flipping +1 <-> -1 on 100% of book corresponds to 1.0 (or 0.5 normalized)
        # Here abs_pos_change / 2 measures fraction of portfolio rebalanced each step
        daily["turnover"] = daily["turnover"] * 0.5
        daily["cost"] = daily["turnover"] * self.cost_model.total_rate
        daily["net_return"] = daily["gross_return"] - daily["cost"]
        daily["cum_gross_pnl"] = daily["gross_return"].cumsum()
        daily["cum_net_pnl"] = daily["net_return"].cumsum()

        gross_sharpe = compute_sharpe_ratio(
            daily["gross_return"].to_numpy(), periods_per_year=self.trading_days_per_year
        )
        net_sharpe = compute_sharpe_ratio(
            daily["net_return"].to_numpy(), periods_per_year=self.trading_days_per_year
        )

        res = BacktestResult(
            daily_df=daily,
            mean_gross_return=float(daily["gross_return"].mean()),
            mean_net_return=float(daily["net_return"].mean()),
            gross_sharpe=gross_sharpe,
            net_sharpe=net_sharpe,
            total_gross_pnl=float(daily["cum_gross_pnl"].iloc[-1]),
            total_net_pnl=float(daily["cum_net_pnl"].iloc[-1]),
            avg_daily_turnover=float(daily["turnover"].mean()),
        )
        logger.info(
            "Backtest | Gross Sharpe=%.3f (Total PnL=%.5f) | Net Sharpe=%.3f (Total PnL=%.5f) | Avg Turnover=%.2f%%",
            res.gross_sharpe,
            res.total_gross_pnl,
            res.net_sharpe,
            res.total_net_pnl,
            res.avg_daily_turnover * 100.0,
        )
        return res
