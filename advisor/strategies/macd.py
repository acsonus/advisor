"""MACD Histogram Reversal Strategy."""

from dataclasses import dataclass
from typing import ClassVar
import pandas as pd

from advisor.strategies.base import BaseStrategy, apply_signal_filters


@dataclass
class MacdHistogramReversalStrategy(BaseStrategy):
    """
    Moving Average Convergence Divergence (MACD) histogram zero-cross strategy.

    Measures momentum acceleration by tracking differences between the MACD
    oscillator and its signal line, triggering entries as the histogram traverses zero.
    """

    name: ClassVar[str] = "macd_histogram_reversal"
    description: ClassVar[str] = "MACD histogram zero-crossover reversal"

    fast_period: int = 12
    slow_period: int = 26
    signal_period: int = 9
    min_hold_bars: int = 0
    cooldown_bars: int = 0
    trend_ema_period: int = 0
    confirm_bars: int = 1
    hist_threshold_pct: float = 0.0

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Compute fast/slow EMAs, MACD line, signal line, and histogram zero-crossover signals.

        Goal:
        -----
        Identify early shifts in price momentum before moving averages themselves cross,
        detecting turning points where selling pressure yields to buyers (positive histogram flip)
        or buying momentum dissolves into distribution (negative histogram flip).

        Execution Principle:
        --------------------
        1. Input Copy:
           Creates a local copy `df = data.copy()`.
        2. MACD Construction:
           - Fast EMA: `span=fast_period` (12) on Close.
           - Slow EMA: `span=slow_period` (26) on Close.
           - MACD Line: `EMA_Fast - EMA_Slow`.
           - Signal Line: Exponential moving average of the MACD line with `span=signal_period` (9).
           - MACD Histogram: `MACD - Signal_Line`. Satisfies the mathematical identity
             `Histogram = MACD - Signal_Line` on every bar.
        3. Zero-Crossover Detection:
           - Default signal initialized to `'Hold'`.
           - Bullish histogram flip ('Buy'):
             `MACD_Histogram[i-1] < 0` AND `MACD_Histogram[i] >= 0`
             (Histogram turns from negative to non-negative).
           - Bearish histogram flip ('Sell'):
             `MACD_Histogram[i-1] > 0` AND `MACD_Histogram[i] <= 0`
             (Histogram turns from positive to non-positive).
        4. Output:
           Returns DataFrame containing `['Close', 'MACD', 'Signal_Line', 'MACD_Histogram', 'Signal']`.

        Parameters:
        -----------
        data : pd.DataFrame
            OHLCV DataFrame with `'Close'` column.

        Returns:
        --------
        pd.DataFrame
            Calculated MACD components and trade signal column.
        """
        df = data.copy()

        # Calculate the MACD line
        df['EMA_Fast'] = df['Close'].ewm(span=self.fast_period, adjust=False).mean()
        df['EMA_Slow'] = df['Close'].ewm(span=self.slow_period, adjust=False).mean()
        df['MACD'] = df['EMA_Fast'] - df['EMA_Slow']

        # Calculate the Signal line
        df['Signal_Line'] = df['MACD'].ewm(span=self.signal_period, adjust=False).mean()

        # Calculate the MACD Histogram
        df['MACD_Histogram'] = df['MACD'] - df['Signal_Line']

        # Generate Signals
        df['Signal'] = 'Hold'

        hist = df['MACD_Histogram']
        if self.confirm_bars > 1:
            n = self.confirm_bars
            pos_run = (hist >= 0).rolling(window=n, min_periods=n).sum() == n
            neg_run = (hist <= 0).rolling(window=n, min_periods=n).sum() == n
            buy_cond = (hist.shift(n) < 0) & pos_run
            sell_cond = (hist.shift(n) > 0) & neg_run
        else:
            buy_cond = (hist.shift(1) < 0) & (hist >= 0)
            sell_cond = (hist.shift(1) > 0) & (hist <= 0)

        if self.hist_threshold_pct > 0.0:
            rel_hist = hist.abs() / df['Close'].replace(0, pd.NA)
            buy_cond = buy_cond & (rel_hist >= self.hist_threshold_pct)
            sell_cond = sell_cond & (rel_hist >= self.hist_threshold_pct)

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

        return df[['Close', 'MACD', 'Signal_Line', 'MACD_Histogram', 'Signal']]


def macd_histogram_reversal_strategy(
    data: pd.DataFrame,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
    min_hold_bars: int = 0,
    cooldown_bars: int = 0,
    trend_ema_period: int = 0,
    confirm_bars: int = 1,
    hist_threshold_pct: float = 0.0,
) -> pd.DataFrame:
    """
    Functional wrapper for the MACD Histogram Reversal strategy.
    """
    return MacdHistogramReversalStrategy(
        fast_period=fast_period,
        slow_period=slow_period,
        signal_period=signal_period,
        min_hold_bars=min_hold_bars,
        cooldown_bars=cooldown_bars,
        trend_ema_period=trend_ema_period,
        confirm_bars=confirm_bars,
        hist_threshold_pct=hist_threshold_pct,
    ).generate_signals(data)
