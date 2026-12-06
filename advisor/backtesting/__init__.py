"""Backtesting simulation and performance evaluation package."""

from advisor.backtesting.engine import BacktestEngine, backtest_strategy
from advisor.backtesting.fees import (
    FEE_PRESETS,
    FeeSchedule,
    flat_bps,
    get_fee_schedule,
    j2t_crypto,
    j2t_eu_stocks,
    j2t_eu_tradegate,
    j2t_forex,
    j2t_us_stocks,
)
from advisor.backtesting.metrics import calculate_metrics
from advisor.backtesting.models import BacktestConfig, BacktestResult, Trade

__all__ = [
    "BacktestConfig",
    "Trade",
    "BacktestResult",
    "BacktestEngine",
    "calculate_metrics",
    "backtest_strategy",
    "FeeSchedule",
    "FEE_PRESETS",
    "get_fee_schedule",
    "flat_bps",
    "j2t_us_stocks",
    "j2t_eu_stocks",
    "j2t_eu_tradegate",
    "j2t_forex",
    "j2t_crypto",
]
