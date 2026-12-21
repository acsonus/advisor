"""SEPA Stage-2 Trend Template + VCP Pivot Breakout Strategy (from sepa-strategy & trading-patterns)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import pandas as pd

from advisor.strategies.base import BaseStrategy, apply_signal_filters


@dataclass
class SepaBreakoutStrategy(BaseStrategy):
    """
    Causal implementation of Mark Minervini's SEPA Stage-2 Trend Template + VCP pivot breakout.

    Entry ('Buy') requires:
    1. Stage-2 MA staircase: Close > SMA50 > SMA150 > SMA200 (with SMA200 rising over `ma200_slope_bars`).
    2. 52-week range position: Close >= (1 + min_above_low_pct) * 52w_low AND within `max_below_high_pct` of 52w_high.
    3. Volatility contraction + pivot breakout: Close breaks above prior `pivot_window`-bar high
       (shifted by 1 bar) with volume >= `volume_mult` * 20-bar average volume.

    Exit ('Sell'):
    - Close breaks below the trailing `exit_ma_period` SMA (default 20).
    """

    name: ClassVar[str] = "sepa_breakout"
    description: ClassVar[str] = "SEPA Stage-2 Trend Template + VCP pivot breakout"

    sma_fast: int = 50
    sma_mid: int = 150
    sma_slow: int = 200
    ma200_slope_bars: int = 20
    pivot_window: int = 20
    volume_mult: float = 1.5
    min_above_low_pct: float = 0.25
    max_below_high_pct: float = 0.25
    exit_ma_period: int = 20
    min_hold_bars: int = 0
    cooldown_bars: int = 0

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        df = data.copy()
        close = df["Close"].astype(float)
        high = df["High"].astype(float) if "High" in df.columns else close
        low = df["Low"].astype(float) if "Low" in df.columns else close
        vol = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(1.0, index=df.index)

        df["SMA_50"] = close.rolling(self.sma_fast, min_periods=min(20, self.sma_fast)).mean()
        df["SMA_150"] = close.rolling(self.sma_mid, min_periods=min(50, self.sma_mid)).mean()
        df["SMA_200"] = close.rolling(self.sma_slow, min_periods=min(50, self.sma_slow)).mean()
        df["Exit_SMA"] = close.rolling(self.exit_ma_period, min_periods=min(10, self.exit_ma_period)).mean()

        low_52w = low.rolling(252, min_periods=20).min().shift(1)
        high_52w = high.rolling(252, min_periods=20).max().shift(1)
        pivot_high = high.rolling(self.pivot_window, min_periods=5).max().shift(1)
        avg_vol = vol.rolling(20, min_periods=5).mean().shift(1)

        df["Pivot_High"] = pivot_high
        stage2 = (
            (close > df["SMA_50"])
            & (df["SMA_50"] > df["SMA_150"])
            & (df["SMA_150"] > df["SMA_200"])
            & (df["SMA_200"] > df["SMA_200"].shift(self.ma200_slope_bars))
            & (close >= low_52w * (1.0 + self.min_above_low_pct))
            & (close >= high_52w * (1.0 - self.max_below_high_pct))
        )
        df["Stage2_Trend"] = stage2.fillna(False)

        vol_confirm = (avg_vol <= 0) | (vol >= avg_vol * self.volume_mult)
        buy_cond = df["Stage2_Trend"] & (close > pivot_high) & vol_confirm
        sell_cond = (close.shift(1) >= df["Exit_SMA"].shift(1)) & (close < df["Exit_SMA"])

        df["Signal"] = "Hold"
        df.loc[buy_cond, "Signal"] = "Buy"
        df.loc[sell_cond, "Signal"] = "Sell"

        df["Signal"] = apply_signal_filters(
            df["Signal"],
            min_hold_bars=self.min_hold_bars,
            cooldown_bars=self.cooldown_bars,
        )
        return df[["Close", "SMA_50", "SMA_150", "SMA_200", "Pivot_High", "Stage2_Trend", "Signal"]]


def sepa_breakout_strategy(data: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Functional wrapper for the SEPA Stage-2 Pivot Breakout strategy."""
    return SepaBreakoutStrategy(**kwargs).generate_signals(data)
