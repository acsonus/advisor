"""Block-bootstrap Monte Carlo setup & trade-path simulator (integrated from trading-odds skill)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SetupOddsResult:
    """Monte Carlo odds that a trade setup hits target before stop."""

    n_paths: int
    horizon_bars: int
    prob_target_first: float
    prob_stop_first: float
    prob_neither: float
    reward_risk: float
    breakeven_win_rate: float
    expected_r: float
    verdict: str  # "favorable" | "marginal" | "unfavorable"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TradeMonteCarloResult:
    """Resampled equity-path distribution from historical trade returns."""

    n_paths: int
    n_trades: int
    return_p05_pct: float
    return_p50_pct: float
    return_p95_pct: float
    max_dd_p50_pct: float
    max_dd_p95_pct: float
    prob_loss: float
    prob_dd_20pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_setup_odds(
    df: pd.DataFrame,
    entry: float,
    stop: float,
    target: float,
    horizon: int = 20,
    n_paths: int = 2000,
    block_size: int = 5,
    seed: int | None = 42,
) -> SetupOddsResult:
    """
    Estimate P(target before stop) via 5-bar block bootstrap of historical OHLC returns.

    Checks stop before target conservatively inside each bar (matching `trading-odds`).
    """
    if entry <= 0 or stop <= 0 or target <= 0:
        raise ValueError("entry, stop, and target must be positive.")
    if stop >= entry or target <= entry:
        raise ValueError("Long setup requires stop < entry < target.")
    if horizon < 1 or n_paths < 10:
        raise ValueError("horizon must be >= 1 and n_paths >= 10.")

    hist = df.tail(250).dropna(subset=["Close"])
    closes = hist["Close"].to_numpy(dtype=float)
    if len(closes) < max(block_size + 2, 15):
        raise ValueError("Insufficient historical bars for Monte Carlo bootstrap.")

    highs = hist["High"].to_numpy(dtype=float) if "High" in hist.columns else closes
    lows = hist["Low"].to_numpy(dtype=float) if "Low" in hist.columns else closes

    prev_c = closes[:-1]
    c_ret = closes[1:] / np.where(prev_c != 0, prev_c, 1e-12)
    h_ret = highs[1:] / np.where(prev_c != 0, prev_c, 1e-12)
    l_ret = lows[1:] / np.where(prev_c != 0, prev_c, 1e-12)

    m = len(c_ret)
    blk = min(block_size, m)
    max_start = m - blk + 1
    n_blocks = (horizon + blk - 1) // blk

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start, size=(n_paths, n_blocks))
    offsets = np.arange(blk)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_paths, -1)[:, :horizon]

    c_mult = c_ret[idx]
    h_mult = h_ret[idx]
    l_mult = l_ret[idx]

    # Cumulative price at start of each bar = entry * cumprod of prior closes
    cum_c = np.cumprod(c_mult, axis=1)
    prior_p = np.concatenate([np.full((n_paths, 1), entry), entry * cum_c[:, :-1]], axis=1)
    path_high = prior_p * h_mult
    path_low = prior_p * l_mult
    path_close = entry * cum_c

    hit_stop = path_low <= stop
    hit_target = path_high >= target

    # First bar index where each condition triggers (horizon if never)
    first_stop = np.where(hit_stop.any(axis=1), hit_stop.argmax(axis=1), horizon)
    first_target = np.where(hit_target.any(axis=1), hit_target.argmax(axis=1), horizon)

    # Conservative tie-break: stop wins if hit on the same bar
    stop_first = (first_stop < horizon) & (first_stop <= first_target)
    target_first = (first_target < horizon) & (first_target < first_stop)
    neither = ~stop_first & ~target_first

    risk = entry - stop
    rr = (target - entry) / risk
    r_outcomes = np.where(
        target_first,
        rr,
        np.where(stop_first, -1.0, (path_close[:, -1] - entry) / risk),
    )

    p_tgt = float(target_first.mean())
    p_stp = float(stop_first.mean())
    p_nei = float(neither.mean())
    exp_r = float(r_outcomes.mean())
    be_wr = 1.0 / (1.0 + rr)

    verdict = "favorable" if exp_r > 0.15 else ("marginal" if exp_r >= 0.0 else "unfavorable")
    return SetupOddsResult(
        n_paths=n_paths,
        horizon_bars=horizon,
        prob_target_first=round(p_tgt, 4),
        prob_stop_first=round(p_stp, 4),
        prob_neither=round(p_nei, 4),
        reward_risk=round(rr, 3),
        breakeven_win_rate=round(be_wr, 4),
        expected_r=round(exp_r, 3),
        verdict=verdict,
    )


def simulate_trade_paths(
    trade_returns: list[float],
    n_trades: int = 100,
    n_paths: int = 2000,
    seed: int | None = 42,
) -> TradeMonteCarloResult:
    """Resample historical fractional trade returns into Monte Carlo equity & drawdown curves."""
    if not trade_returns:
        raise ValueError("trade_returns must be non-empty.")
    if n_trades < 1 or n_paths < 10:
        raise ValueError("n_trades must be >= 1 and n_paths >= 10.")

    arr = np.asarray(trade_returns, dtype=float)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(arr, size=(n_paths, n_trades), replace=True)
    equity = np.cumprod(1.0 + sampled, axis=1)
    total_ret = (equity[:, -1] - 1.0) * 100.0

    peaks = np.maximum.accumulate(np.concatenate([np.ones((n_paths, 1)), equity], axis=1), axis=1)[:, 1:]
    drawdowns = ((equity / np.where(peaks != 0, peaks, 1e-12)) - 1.0) * 100.0
    max_dd = drawdowns.min(axis=1)

    return TradeMonteCarloResult(
        n_paths=n_paths,
        n_trades=n_trades,
        return_p05_pct=round(float(np.percentile(total_ret, 5)), 2),
        return_p50_pct=round(float(np.percentile(total_ret, 50)), 2),
        return_p95_pct=round(float(np.percentile(total_ret, 95)), 2),
        max_dd_p50_pct=round(float(np.percentile(max_dd, 50)), 2),
        max_dd_p95_pct=round(float(np.percentile(max_dd, 5)), 2),  # 5th pct is worst 95% DD
        prob_loss=round(float((total_ret < 0).mean()), 4),
        prob_dd_20pct=round(float((max_dd <= -20.0).mean()), 4),
    )
