"""Fee-aware strategy parameter presets tuned for Just2Trade (J2T) broker tariffs.

Under Just2Trade's real fee structure (e.g. $1.50/side + $0.25 NSCC clearing on US
stocks; €30/side + 0.5% on standard EU Xetra; 0.14%/side on EU Tradegate), naive
default indicator signals suffer severe fee drag from frequent whipsaws, especially
on smaller accounts (500 EUR) or hourly (`1h`) bars.

These presets configure optional low-turnover filters (`min_hold_bars`,
`cooldown_bars`, `trend_ema_period`, hysteresis/confirmation buffers, and
`long_only=True` for ATR) while leaving default strategy constructors 100%
backward-compatible.
"""

from __future__ import annotations

from typing import Any

FEE_AWARE_DAILY_PRESETS: dict[str, dict[str, Any]] = {
    "atr_trailing_stop": {
        "atr_period": 14,
        "atr_multiplier": 3.0,
        "min_hold_bars": 10,
        "cooldown_bars": 5,
        "trend_ema_period": 50,
        "long_only": True,
    },
    "ma_rsi": {
        "short_ema_period": 15,
        "long_ema_period": 40,
        "rsi_period": 14,
        "rsi_oversold": 30.0,
        "rsi_overbought": 75.0,
        "min_hold_bars": 10,
        "cooldown_bars": 5,
        "trend_ema_period": 50,
        "min_crossover_margin_pct": 0.002,
    },
    "bollinger_squeeze": {
        "window": 20,
        "num_std_dev": 2.0,
        "squeeze_window": 60,
        "squeeze_threshold": 0.35,
        "min_hold_bars": 10,
        "cooldown_bars": 5,
        "trend_ema_period": 50,
        "breakout_buffer_pct": 0.003,
        "exit_on_middle_band": True,
    },
    "macd_histogram_reversal": {
        "fast_period": 12,
        "slow_period": 26,
        "signal_period": 9,
        "min_hold_bars": 10,
        "cooldown_bars": 5,
        "trend_ema_period": 50,
        "confirm_bars": 2,
        "hist_threshold_pct": 0.001,
    },
    "vwap": {
        "min_hold_bars": 10,
        "cooldown_bars": 5,
        "band_pct": 0.015,
        "rolling_window": 20,
        "trend_ema_period": 50,
    },
    "vwap_cross": {
        "min_hold_bars": 10,
        "cooldown_bars": 5,
        "band_pct": 0.015,
        "rolling_window": 20,
        "trend_ema_period": 50,
    },
    "sepa_breakout": {
        "pivot_window": 20,
        "volume_mult": 1.5,
        "exit_ma_period": 20,
        "min_hold_bars": 10,
        "cooldown_bars": 5,
    },
}

FEE_AWARE_INTRADAY_PRESETS: dict[str, dict[str, Any]] = {
    "atr_trailing_stop": {
        "atr_period": 14,
        "atr_multiplier": 3.5,
        "min_hold_bars": 25,
        "cooldown_bars": 15,
        "trend_ema_period": 100,
        "long_only": True,
    },
    "ma_rsi": {
        "short_ema_period": 20,
        "long_ema_period": 60,
        "rsi_period": 14,
        "rsi_oversold": 30.0,
        "rsi_overbought": 75.0,
        "min_hold_bars": 25,
        "cooldown_bars": 15,
        "trend_ema_period": 120,
        "min_crossover_margin_pct": 0.002,
    },
    "bollinger_squeeze": {
        "window": 20,
        "num_std_dev": 2.0,
        "squeeze_window": 80,
        "squeeze_threshold": 0.35,
        "min_hold_bars": 25,
        "cooldown_bars": 15,
        "trend_ema_period": 100,
        "breakout_buffer_pct": 0.003,
        "exit_on_middle_band": True,
    },
    "macd_histogram_reversal": {
        "fast_period": 16,
        "slow_period": 36,
        "signal_period": 12,
        "min_hold_bars": 25,
        "cooldown_bars": 15,
        "trend_ema_period": 120,
        "confirm_bars": 3,
        "hist_threshold_pct": 0.001,
    },
    "vwap": {
        "min_hold_bars": 25,
        "cooldown_bars": 15,
        "band_pct": 0.015,
        "rolling_window": 40,
        "trend_ema_period": 100,
    },
    "vwap_cross": {
        "min_hold_bars": 25,
        "cooldown_bars": 15,
        "band_pct": 0.015,
        "rolling_window": 40,
        "trend_ema_period": 100,
    },
    "sepa_breakout": {
        "pivot_window": 40,
        "volume_mult": 1.5,
        "exit_ma_period": 40,
        "min_hold_bars": 25,
        "cooldown_bars": 15,
    },
}

FEE_AWARE_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "daily": FEE_AWARE_DAILY_PRESETS,
    "intraday": FEE_AWARE_INTRADAY_PRESETS,
}

_INTRADAY_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}


def get_fee_aware_params(
    strategy_name: str,
    interval: str = "1d",
    fee_profile: str | None = None,
) -> dict[str, Any]:
    """Return low-turnover fee-aware hyperparameters for a registered strategy.

    Parameters
    ----------
    strategy_name : str
        Registered strategy identifier (e.g. 'ma_rsi', 'atr_trailing_stop').
    interval : str, default '1d'
        Bar resolution; intraday intervals ('1h', '60m', etc.) select longer
        hold/cooldown/trend windows to suppress intraday whipsaws.
    fee_profile : str | None, default None
        Optional Just2Trade fee schedule preset name. High-fixed-fee schedules
        such as 'j2t_eu_stocks' (€30/side) automatically tighten holding periods
        and cooldowns further to prevent fee-driven capital erosion.

    Returns
    -------
    dict[str, Any]
        Keyword arguments suitable for `StrategyRegistry.get(strategy_name, **params)`.
    """
    bucket = "intraday" if interval.strip().lower() in _INTRADAY_INTERVALS else "daily"
    base = dict(FEE_AWARE_PRESETS[bucket].get(strategy_name, {}))

    if fee_profile and fee_profile.strip().lower() == "j2t_eu_stocks":
        if "min_hold_bars" in base:
            base["min_hold_bars"] = int(base["min_hold_bars"] * 2)
        if "cooldown_bars" in base:
            base["cooldown_bars"] = int(base["cooldown_bars"] * 2)

    return base
