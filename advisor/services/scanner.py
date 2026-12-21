"""Watchlist scanner & liquidity screener (integrated from trading-scanner & stock-liquidity skills)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from advisor.data import download_data
from advisor.risk.regime import classify_market_regime


def score_symbol_dataframe(ticker: str, df: pd.DataFrame) -> dict[str, Any]:
    """Score a single symbol's OHLCV history for trend, breakout, volume, and liquidity."""
    data = df.dropna(subset=["Close"])
    if len(data) < 25:
        raise ValueError(f"Insufficient bars ({len(data)}) for '{ticker}'.")

    close = data["Close"].astype(float)
    high = data["High"].astype(float) if "High" in data.columns else close
    vol = data["Volume"].astype(float) if "Volume" in data.columns else pd.Series(0.0, index=data.index)

    last_close = float(close.iloc[-1])
    sma20 = float(close.rolling(20).mean().iloc[-1])
    sma50 = float(close.rolling(50, min_periods=20).mean().iloc[-1])
    sma200 = float(close.rolling(200, min_periods=50).mean().iloc[-1]) if len(close) >= 50 else sma50

    prev_20_high = float(high.iloc[-21:-1].max()) if len(high) > 21 else float(high.max())
    avg_vol_20 = float(vol.tail(20).mean())
    last_vol = float(vol.iloc[-1])
    vol_ratio = (last_vol / avg_vol_20) if avg_vol_20 > 0 else 0.0
    avg_dollar_vol = avg_vol_20 * last_close

    mom_20_pct = ((last_close / float(close.iloc[-21])) - 1.0) * 100.0 if len(close) > 21 else 0.0

    # Simple 0..100 composite setup score
    score = 0
    if last_close > sma20:
        score += 15
    if last_close > sma50:
        score += 20
    if last_close > sma200 and sma50 > sma200:
        score += 25
    if last_close >= prev_20_high * 0.98:
        score += 20
    if vol_ratio >= 1.2:
        score += 10
    if avg_dollar_vol >= 5_000_000:
        score += 10

    liquid = avg_dollar_vol >= 1_000_000
    return {
        "ticker": ticker.upper(),
        "close": round(last_close, 4),
        "setup_score": score,
        "above_sma50": last_close > sma50,
        "above_sma200": last_close > sma200,
        "near_20d_high": last_close >= prev_20_high * 0.98,
        "momentum_20d_pct": round(mom_20_pct, 2),
        "volume_ratio": round(vol_ratio, 2),
        "avg_dollar_volume": round(avg_dollar_vol, 2),
        "liquid": liquid,
    }


def scan_watchlist(
    tickers: list[str],
    period: str = "1y",
    interval: str = "1d",
    benchmark: str | None = None,
) -> dict[str, Any]:
    """Screen a list of tickers and rank by composite trend/breakout/liquidity score."""
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    regime_info = None
    if benchmark:
        try:
            b_df = download_data(benchmark, period=period, interval="1d").dropna()
            if not b_df.empty:
                regime_info = {"benchmark": benchmark, **classify_market_regime(b_df).to_dict()}
        except Exception as exc:
            errors.append({"ticker": benchmark, "error": str(exc)})

    for ticker in tickers:
        try:
            df = download_data(ticker, period=period, interval=interval).dropna()
            results.append(score_symbol_dataframe(ticker, df))
        except Exception as exc:
            errors.append({"ticker": ticker, "error": str(exc)})

    results.sort(key=lambda r: (r["setup_score"], r["momentum_20d_pct"]), reverse=True)
    return {
        "regime": regime_info,
        "ranked": results,
        "errors": errors,
    }
