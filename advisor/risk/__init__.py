"""Risk management, market regime classification, position sizing, and Monte Carlo odds."""

from advisor.risk.gate import RiskCheckItem, RiskGateResult, RiskLimits, check_risk_gate
from advisor.risk.monte_carlo import (
    SetupOddsResult,
    TradeMonteCarloResult,
    estimate_setup_odds,
    simulate_trade_paths,
)
from advisor.risk.position_manager import PositionManagementResult, evaluate_open_position
from advisor.risk.regime import (
    MarketRegimeResult,
    classify_market_regime,
    compute_regime_exposure_series,
)
from advisor.risk.sizing import PositionSizeResult, calculate_position_size, kelly_fraction

__all__ = [
    "MarketRegimeResult",
    "classify_market_regime",
    "compute_regime_exposure_series",
    "PositionSizeResult",
    "calculate_position_size",
    "kelly_fraction",
    "RiskLimits",
    "RiskCheckItem",
    "RiskGateResult",
    "check_risk_gate",
    "SetupOddsResult",
    "TradeMonteCarloResult",
    "estimate_setup_odds",
    "simulate_trade_paths",
    "PositionManagementResult",
    "evaluate_open_position",
]
