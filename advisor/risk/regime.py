"""Market regime classifier (integrated from trading-market / market-regime-analysis skills)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketRegimeResult:
    """Snapshot classification of market regime and recommended exposure."""

    score: int
    regime: str
    exposure_pct: int
    high_volatility: bool
    close: float
    sma_50: float | None
    sma_200: float | None
    ema_21: float | None
    momentum_3m_pct: float | None
    drawdown_from_high_pct: float | None
    vol_percentile: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _score_to_regime(score: int, high_vol: bool) -> tuple[str, int]:
    """Map integer score + volatility flag to (regime_label, exposure_pct)."""
    if score >= 6:
        regime, exp = ("risk_on_uptrend", 100)
    elif score >= 4:
        regime, exp = ("selective_uptrend", 75)
    elif score >= 0:
        regime, exp = ("choppy", 50)
    elif score >= -4:
        regime, exp = ("correction", 25)
    else:
        regime, exp = ("risk_off_downtrend", 0)

    if high_vol and exp > 0:
        exp = max(0, exp - 25)
        if regime == "risk_on_uptrend":
            regime = "selective_uptrend"
    return regime, exp


def classify_market_regime(df: pd.DataFrame) -> MarketRegimeResult:
    """
    Classify the current market regime from an OHLCV DataFrame (causal, latest bar).

    Scoring model (from `trading-market`):
    - Price vs 200-SMA: +2 above, -2 below
    - 200-SMA slope (vs 20 bars ago): +1 rising, -1 falling
    - Price vs 50-SMA: +1 above, -1 below
    - 50-SMA vs 200-SMA: +1 golden, -1 death
    - Price vs 21-EMA: +1 above, -1 below
    - 3-month (~63-bar) momentum: +1 positive, -1 negative
    - High volatility (20-bar realized vol in top 20% of trailing 252 bars) cuts exposure by 25%.
    """
    if df is None or df.empty or "Close" not in df.columns:
        raise ValueError("DataFrame must contain a non-empty 'Close' column.")

    close = df["Close"].dropna().astype(float)
    if len(close) < 2:
        raise ValueError("Need at least 2 price bars to classify market regime.")

    sma50_s = close.rolling(50, min_periods=20).mean()
    sma200_s = close.rolling(200, min_periods=50).mean()
    ema21_s = close.ewm(span=21, adjust=False).mean()

    last_close = float(close.iloc[-1])
    sma50 = float(sma50_s.iloc[-1]) if pd.notna(sma50_s.iloc[-1]) else None
    sma200 = float(sma200_s.iloc[-1]) if pd.notna(sma200_s.iloc[-1]) else None
    ema21 = float(ema21_s.iloc[-1]) if pd.notna(ema21_s.iloc[-1]) else None

    score = 0
    if sma200 is not None:
        score += 2 if last_close > sma200 else -2
        if len(sma200_s) > 20 and pd.notna(sma200_s.iloc[-21]):
            score += 1 if sma200 > float(sma200_s.iloc[-21]) else -1
    if sma50 is not None:
        score += 1 if last_close > sma50 else -1
    if sma50 is not None and sma200 is not None:
        score += 1 if sma50 > sma200 else -1
    if ema21 is not None:
        score += 1 if last_close > ema21 else -1

    mom_3m = None
    if len(close) > 63:
        prev_63 = float(close.iloc[-64])
        if prev_63 > 0:
            mom_3m = ((last_close / prev_63) - 1.0) * 100.0
            score += 1 if mom_3m > 0 else -1

    lookback_high = float(close.tail(252).max())
    dd_from_high = ((last_close / lookback_high) - 1.0) * 100.0 if lookback_high > 0 else None

    rets = close.pct_change().dropna()
    vol_pct = None
    high_vol = False
    if len(rets) >= 25:
        rv = rets.rolling(20).std().dropna()
        if len(rv) >= 5:
            tail_rv = rv.tail(252)
            curr_rv = float(tail_rv.iloc[-1])
            vol_pct = float((tail_rv <= curr_rv).mean() * 100.0)
            high_vol = vol_pct >= 80.0

    regime, exposure_pct = _score_to_regime(score, high_vol)
    return MarketRegimeResult(
        score=score,
        regime=regime,
        exposure_pct=exposure_pct,
        high_volatility=high_vol,
        close=round(last_close, 4),
        sma_50=round(sma50, 4) if sma50 is not None else None,
        sma_200=round(sma200, 4) if sma200 is not None else None,
        ema_21=round(ema21, 4) if ema21 is not None else None,
        momentum_3m_pct=round(mom_3m, 2) if mom_3m is not None else None,
        drawdown_from_high_pct=round(dd_from_high, 2) if dd_from_high is not None else None,
        vol_percentile=round(vol_pct, 1) if vol_pct is not None else None,
    )


def compute_regime_exposure_series(df: pd.DataFrame) -> pd.Series:
    """Compute a causal bar-by-bar exposure fraction (0.0 .. 1.0) without look-ahead bias."""
    close = df["Close"].astype(float)
    sma50 = close.rolling(50, min_periods=20).mean()
    sma200 = close.rolling(200, min_periods=50).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()

    score = pd.Series(0, index=df.index, dtype=float)
    has_200 = sma200.notna()
    score = score + np.where(has_200, np.where(close > sma200, 2.0, -2.0), 0.0)
    slope_200 = sma200 - sma200.shift(20)
    score = score + np.where(slope_200.notna(), np.where(slope_200 > 0, 1.0, -1.0), 0.0)
    has_50 = sma50.notna()
    score = score + np.where(has_50, np.where(close > sma50, 1.0, -1.0), 0.0)
    score = score + np.where(has_50 & has_200, np.where(sma50 > sma200, 1.0, -1.0), 0.0)
    score = score + np.where(close > ema21, 1.0, -1.0)
    mom = close.pct_change(63)
    score = score + np.where(mom.notna(), np.where(mom > 0, 1.0, -1.0), 0.0)

    exposure = np.select(
        [score >= 6, score >= 4, score >= 0, score >= -4],
        [1.0, 0.75, 0.50, 0.25],
        default=0.0,
    )
    return pd.Series(exposure, index=df.index, name="Regime_Exposure", dtype=float)
