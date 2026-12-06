"""Moving Average + Relative Strength Index (MA-RSI) Strategy."""

from dataclasses import dataclass
from typing import ClassVar
import pandas as pd

from advisor.strategies.base import BaseStrategy, apply_signal_filters


@dataclass
class MaRsiStrategy(BaseStrategy):
    """
    Dual EMA crossover with RSI momentum filter strategy.

    Combines trend-following exponential moving average (EMA) golden/death crosses
    with a Relative Strength Index (RSI) momentum gate to eliminate exhaustion entries.
    """

    name: ClassVar[str] = "ma_rsi"
    description: ClassVar[str] = "EMA crossover with RSI momentum filter"

    short_ema_period: int = 12
    long_ema_period: int = 26
    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    min_hold_bars: int = 0
    cooldown_bars: int = 0
    trend_ema_period: int = 0
    min_crossover_margin_pct: float = 0.0

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate dual EMAs and Wilder-smoothed RSI to generate trend-following entries.

        Goal:
        -----
        Identify valid trend change crossovers (Short EMA crossing Long EMA) while preventing
        buying at market tops (overbought RSI) or selling at market bottoms (oversold RSI).

        Execution Principle:
        --------------------
        1. Input Copy:
           Creates a shallow copy `df = data.copy()` to maintain caller immutability.
        2. EMA Calculation:
           Computes Short EMA (`span=short_ema_period`, default 12) and Long EMA
           (`span=long_ema_period`, default 26) on the `'Close'` price series using
           `ewm(adjust=False).mean()`.
        3. RSI Calculation with J. Welles Wilder Smoothing:
           - Computes 1-bar price delta: `delta = Close.diff(1)`.
           - Separates positive gain (`gain = delta.where(delta > 0, 0)`) and
             negative loss (`loss = -delta.where(delta < 0, 0)`).
           - Smoothes gain and loss using Wilder's alpha = `1 / rsi_period`, which corresponds
             to pandas center of mass `com = rsi_period - 1`.
             (Standard span=rsi_period uses alpha=2/(n+1) which produces a non-standard fast RSI).
           - Relative Strength `rs = avg_gain / avg_loss`.
           - `RSI = 100 - (100 / (1 + rs))`.
        4. Signal Logic:
           - Default signal initialized to `'Hold'`.
           - Bullish crossover ('Buy'):
             `Short_EMA[i-1] < Long_EMA[i-1]` AND `Short_EMA[i] > Long_EMA[i]`
             AND `RSI[i] < rsi_overbought` (room left to run before becoming overbought).
           - Bearish crossover ('Sell'):
             `Short_EMA[i-1] > Long_EMA[i-1]` AND `Short_EMA[i] < Long_EMA[i]`
             AND `RSI[i] > rsi_oversold` (room left to fall before becoming oversold).
        5. Returns DataFrame with `['Close', 'Short_EMA', 'Long_EMA', 'RSI', 'Signal']`.

        Parameters:
        -----------
        data : pd.DataFrame
            OHLCV DataFrame with `'Close'` column.

        Returns:
        --------
        pd.DataFrame
            DataFrame containing calculated indicators and signal column.
        """
        df = data.copy()

        # Calculate EMAs
        df['Short_EMA'] = df['Close'].ewm(span=self.short_ema_period, adjust=False).mean()
        df['Long_EMA'] = df['Close'].ewm(span=self.long_ema_period, adjust=False).mean()

        # Calculate RSI
        delta = df['Close'].diff(1)
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        # Wilder's smoothing: alpha = 1/rsi_period, equivalent to com = rsi_period - 1.
        avg_gain = gain.ewm(com=self.rsi_period - 1, adjust=False).mean()
        avg_loss = loss.ewm(com=self.rsi_period - 1, adjust=False).mean()

        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # Generate Signals
        df['Signal'] = 'Hold'

        buy_cond = (
            (df['Short_EMA'].shift(1) < df['Long_EMA'].shift(1))
            & (df['Short_EMA'] > df['Long_EMA'])
            & (df['RSI'] < self.rsi_overbought)
        )
        sell_cond = (
            (df['Short_EMA'].shift(1) > df['Long_EMA'].shift(1))
            & (df['Short_EMA'] < df['Long_EMA'])
            & (df['RSI'] > self.rsi_oversold)
        )

        if self.min_crossover_margin_pct > 0.0:
            margin = (df['Short_EMA'] - df['Long_EMA']) / df['Long_EMA'].replace(0, pd.NA)
            buy_cond = buy_cond & (margin >= self.min_crossover_margin_pct)
            sell_cond = sell_cond & ((-margin) >= self.min_crossover_margin_pct)

        if self.trend_ema_period > 0:
            trend_ema = df['Close'].ewm(span=self.trend_ema_period, adjust=False).mean()
            buy_cond = buy_cond & (df['Close'] > trend_ema)

        df.loc[buy_cond, 'Signal'] = 'Buy'
        df.loc[sell_cond, 'Signal'] = 'Sell'

        df['Signal'] = apply_signal_filters(
            df['Signal'],
            min_hold_bars=self.min_hold_bars,
            cooldown_bars=self.cooldown_bars,
        )

        return df[['Close', 'Short_EMA', 'Long_EMA', 'RSI', 'Signal']]


def ma_rsi_strategy(
    data: pd.DataFrame,
    short_ema_period: int = 12,
    long_ema_period: int = 26,
    rsi_period: int = 14,
    rsi_oversold: float = 30.0,
    rsi_overbought: float = 70.0,
    min_hold_bars: int = 0,
    cooldown_bars: int = 0,
    trend_ema_period: int = 0,
    min_crossover_margin_pct: float = 0.0,
) -> pd.DataFrame:
    """
    Functional wrapper for the MA-RSI strategy.
    """
    return MaRsiStrategy(
        short_ema_period=short_ema_period,
        long_ema_period=long_ema_period,
        rsi_period=rsi_period,
        rsi_oversold=rsi_oversold,
        rsi_overbought=rsi_overbought,
        min_hold_bars=min_hold_bars,
        cooldown_bars=cooldown_bars,
        trend_ema_period=trend_ema_period,
        min_crossover_margin_pct=min_crossover_margin_pct,
    ).generate_signals(data)
