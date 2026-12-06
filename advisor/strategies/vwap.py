"""Volume Weighted Average Price (VWAP) Strategy."""

from dataclasses import dataclass
from typing import ClassVar
import pandas as pd

from advisor.strategies.base import BaseStrategy, apply_signal_filters


@dataclass
class VwapStrategy(BaseStrategy):
    """
    Volume Weighted Average Price (VWAP) price crossover strategy.

    Measures average price benchmarked against total traded volume,
    identifying institutional value zones and trend direction changes.
    """

    name: ClassVar[str] = "vwap"
    description: ClassVar[str] = "VWAP price crossover strategy"

    min_hold_bars: int = 0
    cooldown_bars: int = 0
    band_pct: float = 0.0
    rolling_window: int = 0
    trend_ema_period: int = 0

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Compute cumulative VWAP and emit price-crossover trade signals.

        Goal:
        -----
        Identify trend regime shifts where buyers push market price sustainably above
        the volume-weighted average price (bullish crossover) or sellers push price below
        fair value (bearish crossover).

        Execution Principle:
        --------------------
        1. Input Copy:
           Creates a local copy `df = data.copy()` to maintain caller immutability.
        2. Typical Price (TP) Calculation:
           `TP = (High + Low + Close) / 3.0`.
        3. Volume-Weighted Cumulation:
           - Per-bar dollar volume: `TP_Volume = TP * Volume`.
           - Cumulative volume: `Cumulative_Volume = Volume.cumsum()`.
           - Cumulative dollar volume: `Cumulative_TP_Volume = TP_Volume.cumsum()`.
        4. VWAP Computation:
           `VWAP = Cumulative_TP_Volume / Cumulative_Volume`.
        5. Crossover Signals:
           - Default signal initialized to `'Hold'`.
           - Upward Cross ('Buy'):
             `Close[i-1] <= VWAP[i-1]` AND `Close[i] > VWAP[i]`
             (Price crosses strictly from at/below VWAP to above VWAP).
           - Downward Cross ('Sell'):
             `Close[i-1] >= VWAP[i-1]` AND `Close[i] < VWAP[i]`
             (Price crosses strictly from at/above VWAP to below VWAP).
        6. Output:
           Returns DataFrame with `['Close', 'Volume', 'VWAP', 'Signal']`.

        Parameters:
        -----------
        data : pd.DataFrame
            OHLCV DataFrame containing 'High', 'Low', 'Close', and 'Volume'.

        Returns:
        --------
        pd.DataFrame
            DataFrame containing VWAP column and directional signals.
        """
        df = data.copy()

        # Calculate Typical Price (TP)
        df['TP'] = (df['High'] + df['Low'] + df['Close']) / 3.0

        # Calculate TP * Volume (cumulative by default, or rolling window if configured)
        df['TP_Volume'] = df['TP'] * df['Volume']
        if self.rolling_window > 0:
            df['Cumulative_TP_Volume'] = df['TP_Volume'].rolling(window=self.rolling_window, min_periods=1).sum()
            df['Cumulative_Volume'] = df['Volume'].rolling(window=self.rolling_window, min_periods=1).sum()
        else:
            df['Cumulative_TP_Volume'] = df['TP_Volume'].cumsum()
            df['Cumulative_Volume'] = df['Volume'].cumsum()

        # Calculate VWAP
        df['VWAP'] = df['Cumulative_TP_Volume'] / df['Cumulative_Volume']

        # Generate Signals
        df['Signal'] = 'Hold'
        upper_vwap = df['VWAP'] * (1.0 + self.band_pct)
        lower_vwap = df['VWAP'] * (1.0 - self.band_pct)

        buy_cond = (df['Close'].shift(1) <= upper_vwap.shift(1)) & (df['Close'] > upper_vwap)
        sell_cond = (df['Close'].shift(1) >= lower_vwap.shift(1)) & (df['Close'] < lower_vwap)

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

        return df[['Close', 'Volume', 'VWAP', 'Signal']]


def calculate_vwap(
    data: pd.DataFrame,
    min_hold_bars: int = 0,
    cooldown_bars: int = 0,
    band_pct: float = 0.0,
    rolling_window: int = 0,
    trend_ema_period: int = 0,
) -> pd.DataFrame:
    """
    Functional wrapper for VWAP calculation and crossover signal generation.
    """
    return VwapStrategy(
        min_hold_bars=min_hold_bars,
        cooldown_bars=cooldown_bars,
        band_pct=band_pct,
        rolling_window=rolling_window,
        trend_ema_period=trend_ema_period,
    ).generate_signals(data)
