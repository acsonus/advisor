"""Data models and configuration for the backtesting engine."""

from dataclasses import dataclass, field
from typing import Any

from advisor.backtesting.fees import FeeSchedule, get_fee_schedule


@dataclass
class BacktestConfig:
    """Configuration options and risk management parameters for a backtest."""

    signal_col: str = 'Signal'
    close_col: str = 'Close'
    fee_bps: float = 0.0
    slippage_bps: float = 0.0
    fee_schedule: FeeSchedule | str | None = None
    min_commission: float = 0.0
    per_share_fee: float = 0.0
    fixed_fee: float = 0.0
    max_commission: float | None = None
    initial_cash: float | None = None
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    max_hold_bars: int | None = None
    trailing_stop: bool = False
    trailing_stop_pct: float | None = None
    stop_loss_atr_mult: float | None = None
    take_profit_atr_mult: float | None = None
    atr_col: str | None = None
    execution_mode: str = 'close'  # 'close' | 'next_open'
    risk_per_trade_pct: float | None = None

    def validate(self) -> None:
        """
        Validate backtesting constraints and friction parameters.

        Goal:
        -----
        Prevent invalid execution parameters (such as negative costs or zero initial cash)
        from causing mathematical domain errors or unphysical simulation results.

        Execution Principle:
        --------------------
        1. Verifies that transaction fees (`fee_bps`) and slippage (`slippage_bps`) are non-negative.
        2. If `initial_cash` is specified, ensures capital > 0.
        3. If risk boundaries (`stop_loss_pct`, `take_profit_pct`) are specified, ensures percentages > 0.
        4. If `max_hold_bars` is specified, verifies it is a positive integer (> 0).
        5. If trailing stop or ATR multiplier limits are specified, ensures they are positive.
        6. Raises `ValueError` with informative message if any constraint is violated.

        Raises:
        -------
        ValueError
            If any parameter value is out of bounds.
        """
        if self.fee_bps < 0 or self.slippage_bps < 0:
            raise ValueError("fee_bps and slippage_bps must be non-negative")
        if self.min_commission < 0 or self.per_share_fee < 0 or self.fixed_fee < 0:
            raise ValueError("min_commission, per_share_fee, and fixed_fee must be non-negative")
        if self.max_commission is not None:
            if self.max_commission < 0:
                raise ValueError("max_commission must be non-negative when provided")
            if self.max_commission < self.min_commission:
                raise ValueError("max_commission must be >= min_commission")
        if self.fee_schedule is not None:
            if isinstance(self.fee_schedule, str):
                get_fee_schedule(self.fee_schedule)
            elif isinstance(self.fee_schedule, FeeSchedule):
                self.fee_schedule.validate()
            else:
                raise TypeError("fee_schedule must be a FeeSchedule instance, preset name string, or None")
        if self.initial_cash is not None and self.initial_cash <= 0:
            raise ValueError("initial_cash must be positive when provided")
        if self.stop_loss_pct is not None and self.stop_loss_pct <= 0:
            raise ValueError("stop_loss_pct must be positive when provided")
        if self.take_profit_pct is not None and self.take_profit_pct <= 0:
            raise ValueError("take_profit_pct must be positive when provided")
        if self.max_hold_bars is not None and self.max_hold_bars <= 0:
            raise ValueError("max_hold_bars must be a positive integer when provided")
        if self.trailing_stop_pct is not None and self.trailing_stop_pct <= 0:
            raise ValueError("trailing_stop_pct must be positive when provided")
        if self.stop_loss_atr_mult is not None and self.stop_loss_atr_mult <= 0:
            raise ValueError("stop_loss_atr_mult must be positive when provided")
        if self.take_profit_atr_mult is not None and self.take_profit_atr_mult <= 0:
            raise ValueError("take_profit_atr_mult must be positive when provided")
        if self.execution_mode not in ('close', 'next_open'):
            raise ValueError("execution_mode must be 'close' or 'next_open'")
        if self.risk_per_trade_pct is not None and not (0 < self.risk_per_trade_pct <= 100):
            raise ValueError("risk_per_trade_pct must be in (0, 100] when provided")

    def resolve_fee_schedule(self) -> FeeSchedule:
        """Resolve the active FeeSchedule from `fee_schedule` or flat/per-share fields."""
        if isinstance(self.fee_schedule, FeeSchedule):
            return self.fee_schedule
        if isinstance(self.fee_schedule, str):
            return get_fee_schedule(self.fee_schedule)
        return FeeSchedule(
            name="flat_bps",
            fee_bps=self.fee_bps,
            per_share_fee=self.per_share_fee,
            fixed_fee=self.fixed_fee,
            min_commission=self.min_commission,
            max_commission=self.max_commission,
        )


@dataclass
class Trade:
    """Record of a single completed trade."""

    entry_index: int
    exit_index: int
    entry_price: float
    exit_price: float
    trade_return: float
    shares: float = 1.0
    exit_reason: str = "signal"


@dataclass
class BacktestResult:
    """Comprehensive performance metrics returned by a backtest run."""

    total_return_pct: float
    annualized_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    profit_factor: float
    expectancy_pct: float
    n_trades: int
    trade_returns: list[float] = field(default_factory=list)
    skipped_buys_due_to_cash: int = 0
    total_fees_paid: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """
        Convert performance metrics to a standard Python dictionary.

        Goal:
        -----
        Maintain backward-compatible format parity with existing reporting engines,
        JSON API endpoints, and assertions in test suites.

        Execution Principle:
        --------------------
        Extracts all metric attributes into key-value pairs matching the classical
        `backtest_strategy()` dictionary schema.

        Returns:
        --------
        dict[str, Any]
            Dictionary containing metrics including total return, Sharpe ratio, drawdown,
            win rate, trade counts, and trade return arrays.
        """
        return {
            'total_return_pct': self.total_return_pct,
            'annualized_return_pct': self.annualized_return_pct,
            'sharpe_ratio': self.sharpe_ratio,
            'max_drawdown_pct': self.max_drawdown_pct,
            'win_rate_pct': self.win_rate_pct,
            'profit_factor': self.profit_factor,
            'expectancy_pct': self.expectancy_pct,
            'n_trades': self.n_trades,
            'trade_returns': self.trade_returns,
            'skipped_buys_due_to_cash': self.skipped_buys_due_to_cash,
            'total_fees_paid': self.total_fees_paid,
        }
