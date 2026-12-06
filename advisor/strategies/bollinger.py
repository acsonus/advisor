"""Bollinger Band Squeeze Breakout Strategy."""

from dataclasses import dataclass
from typing import ClassVar
import pandas as pd

from advisor.strategies.base import BaseStrategy, apply_signal_filters


@dataclass
class BollingerSqueezeStrategy(BaseStrategy):
    """
    Bollinger Band volatility squeeze and breakout strategy.

    Detects periods of extreme historical volatility compression (the squeeze)
    followed by volatility expansion breakouts outside the bands.
    """

    name: ClassVar[str] = "bollinger_squeeze"
    description: ClassVar[str] = "Bollinger Band volatility squeeze breakout"

    window: int = 20
    num_std_dev: float = 2.0
    squeeze_window: int = 100
    squeeze_threshold: float = 0.2
    min_hold_bars: int = 0
    cooldown_bars: int = 0
    trend_ema_period: int = 0
    breakout_buffer_pct: float = 0.0
    exit_on_middle_band: bool = False

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Compute Bollinger Bands, identify non-anticipating squeezes, and detect breakouts.

        Goal:
        -----
        Capitalize on volatility cycles by identifying tight consolidation regimes (squeezes)
        and triggering entries as soon as price breaks out through the volatility envelope,
        guaranteeing strict avoidance of look-ahead bias.

        Execution Principle:
        --------------------
        1. Input Immutability:
           Copies input data with `df = data.copy()`.
        2. Classical Bollinger Bands:
           - Middle Band: 20-period simple moving average `df['Close'].rolling(window).mean()`.
           - Standard Deviation: 20-period rolling standard deviation of close prices.
           - Upper Band = `Middle_Band + (Std_Dev * num_std_dev)`.
           - Lower Band = `Middle_Band - (Std_Dev * num_std_dev)`.
           - Bollinger Band Width (`BB_Width`): `Upper_Band - Lower_Band`.
        3. Non-Anticipating Squeeze Detection:
           - Computes rolling minimum of width over `squeeze_window` (100 bars).
           - Squeeze threshold calculation:
             `rolling_std = df['BB_Width'].rolling(window=squeeze_window).std().shift(1)`.
             Crucially shifts rolling statistics by 1 bar and uses historical-only data
             rather than full-sample column standard deviation, preventing future information leakage.
           - `Is_Squeeze` flag is True when `BB_Width < (Min_BB_Width[i-1] + rolling_std * squeeze_threshold)`.
        4. Breakout Entry Triggers:
           - Default signal initialized to `'Hold'`.
           - Bullish Breakout ('Buy'):
             `Is_Squeeze[i-1] == True` (market was in a squeeze on prior bar)
             AND `Close[i] > Upper_Band[i-1]` (price breaks above the band).
           - Bearish Breakdown ('Sell'):
             `Is_Squeeze[i-1] == True` AND `Close[i] < Lower_Band[i-1]`.
        5. Returns DataFrame with:
           `['Close', 'Middle_Band', 'Upper_Band', 'Lower_Band', 'BB_Width', 'Is_Squeeze', 'Signal']`.

        Parameters:
        -----------
        data : pd.DataFrame
            OHLCV DataFrame with `'Close'` column.

        Returns:
        --------
        pd.DataFrame
            Calculated Bollinger bands, squeeze indicators, and signals.
        """
        df = data.copy()

        # Calculate Middle Band (Moving Average)
        df['Middle_Band'] = df['Close'].rolling(window=self.window).mean()

        # Calculate Standard Deviation
        df['Std_Dev'] = df['Close'].rolling(window=self.window).std()

        # Calculate Upper and Lower Bollinger Bands
        df['Upper_Band'] = df['Middle_Band'] + (df['Std_Dev'] * self.num_std_dev)
        df['Lower_Band'] = df['Middle_Band'] - (df['Std_Dev'] * self.num_std_dev)

        # Calculate Bollinger Band Width
        df['BB_Width'] = df['Upper_Band'] - df['Lower_Band']

        # Identify Squeeze Condition
        df['Min_BB_Width'] = df['BB_Width'].rolling(window=self.squeeze_window).min()
        rolling_std = df['BB_Width'].rolling(window=self.squeeze_window).std().shift(1)
        df['Is_Squeeze'] = df['BB_Width'] < (df['Min_BB_Width'].shift(1) + rolling_std * self.squeeze_threshold)

        # Generate Signals
        df['Signal'] = 'Hold'

        upper_trigger = df['Upper_Band'].shift(1) * (1.0 + self.breakout_buffer_pct)
        lower_trigger = df['Lower_Band'].shift(1) * (1.0 - self.breakout_buffer_pct)

        buy_cond = (df['Is_Squeeze'].shift(1) == True) & (df['Close'] > upper_trigger)
        if self.trend_ema_period > 0:
            trend_ema = df['Close'].ewm(span=self.trend_ema_period, adjust=False).mean()
            buy_cond = buy_cond & (df['Close'] > trend_ema)

        sell_cond = (df['Is_Squeeze'].shift(1) == True) & (df['Close'] < lower_trigger)
        if self.exit_on_middle_band:
            sell_cond = sell_cond | (
                (df['Close'].shift(1) >= df['Middle_Band'].shift(1))
                & (df['Close'] < df['Middle_Band'])
            )

        df.loc[buy_cond, 'Signal'] = 'Buy'
        df.loc[sell_cond, 'Signal'] = 'Sell'

        df['Signal'] = apply_signal_filters(
            df['Signal'],
            min_hold_bars=self.min_hold_bars,
            cooldown_bars=self.cooldown_bars,
        )

        return df[['Close', 'Middle_Band', 'Upper_Band', 'Lower_Band', 'BB_Width', 'Is_Squeeze', 'Signal']]


def bollinger_squeeze_strategy(
    data: pd.DataFrame,
    window: int = 20,
    num_std_dev: float = 2.0,
    squeeze_window: int = 100,
    squeeze_threshold: float = 0.2,
    min_hold_bars: int = 0,
    cooldown_bars: int = 0,
    trend_ema_period: int = 0,
    breakout_buffer_pct: float = 0.0,
    exit_on_middle_band: bool = False,
) -> pd.DataFrame:
    """
    Functional wrapper for the Bollinger Band Squeeze Breakout strategy.
    """
    return BollingerSqueezeStrategy(
        window=window,
        num_std_dev=num_std_dev,
        squeeze_window=squeeze_window,
        squeeze_threshold=squeeze_threshold,
        min_hold_bars=min_hold_bars,
        cooldown_bars=cooldown_bars,
        trend_ema_period=trend_ema_period,
        breakout_buffer_pct=breakout_buffer_pct,
        exit_on_middle_band=exit_on_middle_band,
    ).generate_signals(data)
