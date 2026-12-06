"""Base strategy class and signal definitions."""

from abc import ABC, abstractmethod
from typing import ClassVar
import pandas as pd


class SignalType:
    """Canonical strategy signal constants."""
    BUY = "Buy"
    SELL = "Sell"
    HOLD = "Hold"


def apply_signal_filters(
    signals: pd.Series,
    min_hold_bars: int = 0,
    cooldown_bars: int = 0,
) -> pd.Series:
    """Filter raw Buy/Sell signals to suppress rapid whipsaws under broker fees.

    Tracks a simple long-only state machine over the signal series:
    - When flat: a 'Buy' is accepted only if at least `cooldown_bars` bars have
      elapsed since the previous 'Sell' exit; otherwise it is suppressed to 'Hold'.
      Redundant 'Sell' signals while flat are left as 'Hold'.
    - When long: a 'Sell' is accepted only if at least `min_hold_bars` bars have
      elapsed since entry; otherwise it is suppressed to 'Hold'. Redundant 'Buy'
      signals while already long are suppressed to 'Hold'.

    When both `min_hold_bars <= 0` and `cooldown_bars <= 0`, returns `signals`
    unchanged to guarantee exact backward compatibility.
    """
    if min_hold_bars <= 0 and cooldown_bars <= 0:
        return signals

    filtered = [SignalType.HOLD] * len(signals)
    in_position = False
    entry_idx = -10**9
    last_exit_idx = -10**9

    for i, sig in enumerate(signals):
        if not in_position:
            if sig == SignalType.BUY and (i - last_exit_idx) >= cooldown_bars:
                filtered[i] = SignalType.BUY
                in_position = True
                entry_idx = i
        else:
            if sig == SignalType.SELL and (i - entry_idx) >= min_hold_bars:
                filtered[i] = SignalType.SELL
                in_position = False
                last_exit_idx = i

    return pd.Series(filtered, index=signals.index, dtype=object)


class BaseStrategy(ABC):
    """
    Abstract base class establishing the contract for all trading strategies.

    Follows the Strategy design pattern, decoupling indicator calculation
    and signal generation logic from the backtesting and API consumers.
    """

    name: ClassVar[str] = "base_strategy"
    description: ClassVar[str] = "Base Trading Strategy"

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Execute strategy logic and generate directional trading signals on OHLCV data.

        Goal:
        -----
        Process raw time-series market price bars, compute strategy-specific technical indicators,
        and emit unambiguous directional signals ('Buy', 'Sell', 'Hold') per bar without mutating
        the caller's input DataFrame.

        Execution Principle:
        --------------------
        1. Subclasses must override this method.
        2. Create a clean internal copy of `data` to guarantee no input mutation.
        3. Compute indicators (e.g., EMAs, ATR, Bollinger Bands, MACD, VWAP).
        4. Apply entry/exit decision logic on historical bars up to the current bar,
           ensuring no look-ahead bias (using shifted signals where required).
        5. Populate a `'Signal'` column with `'Buy'`, `'Sell'`, or `'Hold'`.
        6. Return a DataFrame containing relevant indicator columns and `'Signal'`.

        Parameters:
        -----------
        data : pd.DataFrame
            OHLCV DataFrame indexed by timestamp with columns `['Open', 'High', 'Low', 'Close', 'Volume']`.

        Returns:
        --------
        pd.DataFrame
            DataFrame with indicator columns and `'Signal'` column ('Buy', 'Sell', 'Hold').
        """
        pass

    def __call__(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Provide callable syntax interface for strategy instances.

        Goal:
        -----
        Enable strategy instances to be invoked cleanly like functions: `strategy(df)`.

        Execution Principle:
        --------------------
        Forwards the input `data` argument directly to `self.generate_signals(data)`.

        Parameters:
        -----------
        data : pd.DataFrame
            OHLCV market price bars.

        Returns:
        --------
        pd.DataFrame
            Result of `generate_signals(data)`.
        """
        return self.generate_signals(data)
