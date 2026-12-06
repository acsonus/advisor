"""Unit tests for Just2Trade fee-aware strategy filters, presets, and orchestrator wiring."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from advisor.backtesting import backtest_strategy
from advisor.services.orchestrator import run_simulation_for_ticker
from advisor.strategies import (
    AtrTrailingStopStrategy,
    BollingerSqueezeStrategy,
    MacdHistogramReversalStrategy,
    MaRsiStrategy,
    StrategyRegistry,
    VwapStrategy,
    apply_signal_filters,
    get_fee_aware_params,
)
from utilities.test_helpers import make_ohlcv


def _make_choppy_market(n: int = 240, seed: int = 7) -> pd.DataFrame:
    """Create a noisy oscillating + gently rising OHLCV series that triggers many whipsaws."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    # Combination of slow trend, fast oscillation, and noise
    close = 100.0 + 0.08 * t + 4.5 * np.sin(t / 3.2) + rng.normal(0.0, 1.4, size=n)
    close = np.maximum(close, 10.0)
    return make_ohlcv(close.tolist())


class TestApplySignalFilters:
    def test_noop_when_zero(self):
        s = pd.Series(["Buy", "Sell", "Buy", "Sell"])
        out = apply_signal_filters(s, min_hold_bars=0, cooldown_bars=0)
        pd.testing.assert_series_equal(out, s)

    def test_min_hold_bars_suppresses_early_exit(self):
        # Buy at 0, Sell at 2 (suppressed because 2 < 5), Sell at 6 (accepted)
        s = pd.Series(["Buy", "Hold", "Sell", "Hold", "Hold", "Hold", "Sell", "Hold"])
        out = apply_signal_filters(s, min_hold_bars=5, cooldown_bars=0)
        assert list(out) == ["Buy", "Hold", "Hold", "Hold", "Hold", "Hold", "Sell", "Hold"]

    def test_cooldown_bars_suppresses_rapid_reentry(self):
        # Buy at 0, Sell at 2, Buy at 4 (suppressed: 4-2=2 < 4), Buy at 6 (accepted: 6-2=4 >= 4)
        s = pd.Series(["Buy", "Hold", "Sell", "Hold", "Buy", "Hold", "Buy", "Hold"])
        out = apply_signal_filters(s, min_hold_bars=1, cooldown_bars=4)
        assert list(out) == ["Buy", "Hold", "Sell", "Hold", "Hold", "Hold", "Buy", "Hold"]


class TestFeeAwareStrategies:
    @pytest.mark.parametrize(
        "strategy_name",
        [
            "atr_trailing_stop",
            "ma_rsi",
            "bollinger_squeeze",
            "macd_histogram_reversal",
            "vwap_cross",
        ],
    )
    def test_fee_aware_preset_reduces_or_caps_turnover(self, strategy_name):
        df = _make_choppy_market(n=260)
        base_strat = StrategyRegistry.get(strategy_name)
        fa_params = get_fee_aware_params(strategy_name, interval="1d", fee_profile="j2t_us_stocks")
        fa_strat = StrategyRegistry.get(strategy_name, **fa_params)

        base_sig = base_strat.generate_signals(df)
        fa_sig = fa_strat.generate_signals(df)

        assert set(fa_sig["Signal"].unique()).issubset({"Buy", "Sell", "Hold"})

        base_bt = backtest_strategy(
            pd.DataFrame({"Close": df["Close"], "Signal": base_sig["Signal"]}),
            fee_schedule="j2t_us_stocks",
            initial_cash=10000.0,
        )
        fa_bt = backtest_strategy(
            pd.DataFrame({"Close": df["Close"], "Signal": fa_sig["Signal"]}),
            fee_schedule="j2t_us_stocks",
            initial_cash=10000.0,
        )

        # Fee-aware preset should never generate MORE trades/fees than raw baseline on choppy data
        assert fa_bt["n_trades"] <= base_bt["n_trades"]
        assert fa_bt["total_fees_paid"] <= base_bt["total_fees_paid"] + 1e-6

    def test_atr_long_only_does_not_emit_short_entries(self):
        # Strictly falling market: default ATR emits short 'Sell' entry; long_only should stay Hold
        prices = [200.0 - 3.0 * i for i in range(40)]
        df = make_ohlcv(prices)
        res = AtrTrailingStopStrategy(long_only=True).generate_signals(df)
        assert (res["Signal"] == "Hold").all()

    def test_macd_confirm_bars_reduces_whipsaws(self):
        df = _make_choppy_market(n=200)
        raw = MacdHistogramReversalStrategy(confirm_bars=1).generate_signals(df)
        confirmed = MacdHistogramReversalStrategy(confirm_bars=3, min_hold_bars=8, cooldown_bars=4).generate_signals(df)
        raw_flips = (raw["Signal"] != "Hold").sum()
        conf_flips = (confirmed["Signal"] != "Hold").sum()
        assert conf_flips < raw_flips

    def test_vwap_band_and_rolling_window_reduce_whipsaws(self):
        df = _make_choppy_market(n=200)
        raw = VwapStrategy().generate_signals(df)
        filtered = VwapStrategy(band_pct=0.02, rolling_window=20, min_hold_bars=8, cooldown_bars=4).generate_signals(df)
        assert (filtered["Signal"] != "Hold").sum() <= (raw["Signal"] != "Hold").sum()

    def test_ma_rsi_trend_and_margin_filters(self):
        df = _make_choppy_market(n=200)
        raw = MaRsiStrategy().generate_signals(df)
        filtered = MaRsiStrategy(
            min_hold_bars=10,
            cooldown_bars=5,
            trend_ema_period=50,
            min_crossover_margin_pct=0.002,
        ).generate_signals(df)
        assert (filtered["Signal"] != "Hold").sum() <= (raw["Signal"] != "Hold").sum()

    def test_bollinger_exit_on_middle_band_and_buffer(self):
        df = _make_choppy_market(n=200)
        strat = BollingerSqueezeStrategy(
            squeeze_window=60,
            squeeze_threshold=0.35,
            min_hold_bars=8,
            cooldown_bars=4,
            breakout_buffer_pct=0.003,
            exit_on_middle_band=True,
        )
        res = strat.generate_signals(df)
        assert set(res["Signal"].unique()).issubset({"Buy", "Sell", "Hold"})

    def test_get_fee_aware_params_scales_for_intraday_and_eu_stocks(self):
        daily = get_fee_aware_params("ma_rsi", interval="1d", fee_profile="j2t_us_stocks")
        hourly = get_fee_aware_params("ma_rsi", interval="1h", fee_profile="j2t_us_stocks")
        eu_daily = get_fee_aware_params("ma_rsi", interval="1d", fee_profile="j2t_eu_stocks")

        assert hourly["min_hold_bars"] > daily["min_hold_bars"]
        assert hourly["cooldown_bars"] > daily["cooldown_bars"]
        assert eu_daily["min_hold_bars"] == daily["min_hold_bars"] * 2
        assert eu_daily["cooldown_bars"] == daily["cooldown_bars"] * 2


class TestOrchestratorFeeProfileWiring:
    def test_run_simulation_with_j2t_fee_profile_and_fee_aware(self):
        df = _make_choppy_market(n=120)
        with patch("advisor.services.orchestrator.download_data", return_value=df):
            res_before = run_simulation_for_ticker(
                ticker="AAPL",
                period="6mo",
                interval="1d",
                initial_cash=10000.0,
                commission_bps=0.0,
                fee_profile="j2t_us_stocks",
                fee_aware=False,
            )
            res_after = run_simulation_for_ticker(
                ticker="AAPL",
                period="6mo",
                interval="1d",
                initial_cash=10000.0,
                commission_bps=0.0,
                fee_profile="j2t_us_stocks",
                fee_aware=True,
            )

        assert res_before["fee_profile"] == "j2t_us_stocks"
        assert res_before["fee_aware"] is False
        assert res_after["fee_profile"] == "j2t_us_stocks"
        assert res_after["fee_aware"] is True

        for strat_name, metrics in res_after["strategies"].items():
            assert "total_fees_paid" in metrics
            assert metrics["fee_aware"] is True
            assert metrics["total_fees_paid"] >= 0.0
