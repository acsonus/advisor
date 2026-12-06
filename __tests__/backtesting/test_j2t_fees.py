"""Unit tests for Just2Trade FeeSchedule presets and BacktestEngine fee integration."""

import pandas as pd
import pytest

from advisor.backtesting import (
    FEE_PRESETS,
    BacktestConfig,
    BacktestEngine,
    FeeSchedule,
    backtest_strategy,
    flat_bps,
    get_fee_schedule,
    j2t_crypto,
    j2t_eu_stocks,
    j2t_eu_tradegate,
    j2t_forex,
    j2t_us_stocks,
)


def _make_df(closes: list[float], signals: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {"Close": closes, "Signal": signals},
        index=pd.date_range("2026-01-02", periods=len(closes), freq="B"),
    )


class TestFeeScheduleMath:
    """Core FeeSchedule calculation and validation tests."""

    def test_flat_bps_commission(self):
        sched = flat_bps(10.0)
        assert sched.calc_commission(100, 50.0) == pytest.approx(5.0)
        assert sched.effective_fee_rate(100, 50.0) == pytest.approx(0.001)
        assert sched.round_trip_commission(100, 50.0) == pytest.approx(10.0)

    def test_per_share_with_min_and_max_cap(self):
        sched = FeeSchedule(per_share_fee=0.01, min_commission=1.50, max_commission=10.0)
        # Below minimum -> floored at 1.50
        assert sched.calc_commission(50, 20.0) == pytest.approx(1.50)
        # Between min and max -> 500 * 0.01 = 5.00
        assert sched.calc_commission(500, 20.0) == pytest.approx(5.00)
        # Above max -> capped at 10.00
        assert sched.calc_commission(5000, 20.0) == pytest.approx(10.00)

    def test_fixed_fee_and_percentage_combined(self):
        sched = FeeSchedule(fee_bps=50.0, fixed_fee=30.0, currency="EUR")
        assert sched.calc_commission(10, 100.0) == pytest.approx(35.0)

    def test_sell_side_fee_applies_only_on_sell(self):
        sched = FeeSchedule(per_share_fee=0.006, min_commission=1.50, sell_fee_bps=0.278, min_sell_fee=0.01)
        buy_fee = sched.calc_commission(10, 50.0, side="buy")
        sell_fee = sched.calc_commission(10, 50.0, side="sell")
        assert buy_fee == pytest.approx(1.50)
        assert sell_fee == pytest.approx(1.50 + 500.0 * 0.0000278)

    def test_zero_or_non_positive_inputs_return_zero(self):
        sched = j2t_us_stocks()
        assert sched.calc_commission(0, 100.0) == 0.0
        assert sched.calc_commission(10, 0.0) == 0.0
        assert sched.calc_commission(10, -5.0) == 0.0
        assert sched.effective_fee_rate(0, 100.0) == 0.0

    def test_with_overrides(self):
        custom = j2t_us_stocks().with_overrides(min_commission=2.00)
        assert custom.min_commission == 2.00
        assert custom.per_share_fee == pytest.approx(0.006)

    def test_invalid_schedule_raises(self):
        with pytest.raises(ValueError):
            FeeSchedule(fee_bps=-1.0)
        with pytest.raises(ValueError):
            FeeSchedule(per_share_fee=-0.01)
        with pytest.raises(ValueError):
            FeeSchedule(fixed_fee=-1.0)
        with pytest.raises(ValueError):
            FeeSchedule(min_commission=-1.0)
        with pytest.raises(ValueError):
            FeeSchedule(min_commission=5.0, max_commission=2.0)
        with pytest.raises(ValueError):
            FeeSchedule(clearing_per_share=-0.001)
        with pytest.raises(ValueError):
            FeeSchedule(sell_fee_bps=-0.1)


class TestJust2TradePresets:
    """Verify Just2Trade named presets against exact j2t.com tariff schedules."""

    def test_j2t_us_stocks_all_in_matches_tariffs(self):
        sched = j2t_us_stocks(include_passthrough=True)
        # Small order: 10 shares @ $50 ($500) -> min $1.50 + min $0.25 NSCC = $1.75 buy
        assert sched.calc_commission(10, 50.0, side="buy") == pytest.approx(1.75)
        # Sell adds SEC 0.00278% ($0.0139 > $0.01 min)
        assert sched.calc_commission(10, 50.0, side="sell") == pytest.approx(1.75 + 500.0 * 0.0000278)

        # 10,000 EUR (~$10,800 -> 216 shares @ $50): RT = $1.75 + $1.75 + $0.30024 = $3.80024
        rt_10k = sched.round_trip_commission(216, 50.0)
        assert rt_10k == pytest.approx(3.80024, abs=1e-4)

        # Large order: 1,000 shares @ $50 ($50,000) -> $6.00 broker + $0.34 NSCC = $6.34 buy
        assert sched.calc_commission(1000, 50.0, side="buy") == pytest.approx(6.34)
        # Sell adds SEC $1.39 -> $7.73
        assert sched.calc_commission(1000, 50.0, side="sell") == pytest.approx(7.73)

    def test_j2t_us_stocks_broker_only(self):
        sched = j2t_us_stocks(include_passthrough=False)
        assert sched.calc_commission(10, 50.0, side="buy") == pytest.approx(1.50)
        assert sched.calc_commission(10, 50.0, side="sell") == pytest.approx(1.50)
        assert sched.calc_commission(500, 50.0, side="buy") == pytest.approx(3.00)

    def test_j2t_eu_stocks_standard_xetra(self):
        sched = j2t_eu_stocks()
        # 500 EUR -> €32.50/side, €65.00 RT (13.0% break-even)
        assert sched.calc_commission(10, 50.0, side="buy") == pytest.approx(32.50)
        assert sched.round_trip_commission(10, 50.0) == pytest.approx(65.00)
        # 10,000 EUR -> €80.00/side, €160.00 RT (1.6% break-even)
        assert sched.calc_commission(200, 50.0, side="buy") == pytest.approx(80.00)
        assert sched.round_trip_commission(200, 50.0) == pytest.approx(160.00)

    def test_j2t_eu_tradegate_alt_route(self):
        sched = j2t_eu_tradegate()
        assert sched.calc_commission(200, 50.0, side="buy") == pytest.approx(14.00)
        assert sched.round_trip_commission(200, 50.0) == pytest.approx(28.00)

    def test_j2t_forex(self):
        cons = j2t_forex(conservative=True)
        std = j2t_forex(conservative=False)
        # 1 standard lot = 100,000 units @ 1.0
        assert cons.calc_commission(100_000, 1.0) == pytest.approx(2.00)
        assert cons.round_trip_commission(100_000, 1.0) == pytest.approx(4.00)
        assert std.calc_commission(100_000, 1.0) == pytest.approx(1.00)
        assert std.round_trip_commission(100_000, 1.0) == pytest.approx(2.00)

    def test_j2t_crypto(self):
        sched = j2t_crypto()
        assert sched.calc_commission(1.0, 100_000.0) == pytest.approx(150.0)
        assert sched.round_trip_commission(1.0, 100_000.0) == pytest.approx(300.0)

    def test_get_fee_schedule_registry(self):
        for name in ("j2t_us_stocks", "j2t_eu_stocks", "j2t_eu_tradegate", "j2t_forex", "j2t_crypto", "flat_bps"):
            assert name in FEE_PRESETS
            assert isinstance(get_fee_schedule(name), FeeSchedule)
        assert get_fee_schedule("J2T_US_STOCKS").name == "j2t_us_stocks"
        assert get_fee_schedule("flat_bps", fee_bps=5.0).fee_bps == 5.0
        with pytest.raises(ValueError):
            get_fee_schedule("nonexistent_broker")


class TestBacktestEngineFeeIntegration:
    """Integration tests for FeeSchedule in BacktestEngine and backtest_strategy."""

    def test_cash_constrained_tracks_exact_j2t_us_fees(self):
        # Buy 9 shares @ $50 on $500 cash (10 shares * $50 + $1.75 > $500, so sizes down to 9!)
        # Sell 9 shares @ $60 ($540)
        df = _make_df([50.0, 55.0, 60.0, 60.0], ["Buy", "Hold", "Sell", "Hold"])
        res = backtest_strategy(df, initial_cash=500.0, fee_schedule="j2t_us_stocks")

        expected_buy_fee = 1.75
        expected_sell_fee = 1.75 + (9 * 60.0) * 0.0000278
        expected_total_fees = round(expected_buy_fee + expected_sell_fee, 4)

        assert res["n_trades"] == 1
        assert res["skipped_buys_due_to_cash"] == 0
        assert res["total_fees_paid"] == pytest.approx(expected_total_fees, abs=1e-4)

        # Final cash: 500 - (450 + 1.75) + (540 - expected_sell_fee) = 590 - total_fees
        expected_final_cash = 500.0 - (450.0 + expected_buy_fee) + (540.0 - expected_sell_fee)
        expected_return_pct = round(((expected_final_cash / 500.0) - 1.0) * 100.0, 2)
        assert res["total_return_pct"] == pytest.approx(expected_return_pct, abs=0.01)

    def test_cash_constrained_skips_buy_when_fee_makes_1_share_unaffordable(self):
        # 1 share @ €50 + €30.25 J2T EU fee = €80.25 > €60 cash -> buy skipped
        df = _make_df([50.0, 60.0, 70.0], ["Buy", "Hold", "Sell"])
        res = backtest_strategy(df, initial_cash=60.0, fee_schedule=j2t_eu_stocks())
        assert res["n_trades"] == 0
        assert res["skipped_buys_due_to_cash"] == 1
        assert res["total_fees_paid"] == 0.0
        assert res["total_return_pct"] == 0.0

    def test_small_vs_large_account_min_fee_asymmetry(self):
        # Flat price -> pure fee drag comparison on 5 round trips
        prices = [50.0] * 12
        signals = ["Buy", "Sell"] * 5 + ["Hold", "Hold"]
        df = _make_df(prices, signals)

        small = backtest_strategy(df, initial_cash=500.0, fee_schedule="j2t_us_stocks")
        large = backtest_strategy(df, initial_cash=10_000.0, fee_schedule="j2t_us_stocks")

        assert small["n_trades"] == 5
        assert large["n_trades"] == 5
        # Percentage drag is dramatically worse on 500 than on 10,000
        assert small["total_return_pct"] < -3.0
        assert large["total_return_pct"] > -0.3

    def test_shorthand_min_commission_and_per_share_fee_kwargs(self):
        df = _make_df([50.0, 55.0, 60.0], ["Buy", "Hold", "Sell"])
        via_kwargs = backtest_strategy(
            df,
            initial_cash=1000.0,
            per_share_fee=0.006,
            min_commission=1.50,
        )
        via_schedule = backtest_strategy(
            df,
            initial_cash=1000.0,
            fee_schedule=j2t_us_stocks(include_passthrough=False),
        )
        assert via_kwargs == via_schedule
        assert via_kwargs["total_fees_paid"] == pytest.approx(3.0)

    def test_legacy_unit_mode_with_fee_schedule_and_total_fees(self):
        df = _make_df([100.0, 110.0, 120.0], ["Buy", "Hold", "Sell"])
        res = backtest_strategy(df, fee_schedule=flat_bps(10.0))
        # 1 share @ 100 (0.10 fee) + 1 share @ 120 (0.12 fee) = 0.22
        assert res["total_fees_paid"] == pytest.approx(0.22)
        # Identical to legacy fee_bps=10.0
        legacy = backtest_strategy(df, fee_bps=10.0)
        assert res == legacy

    def test_risk_exit_and_force_close_accumulate_fees(self):
        # Trade 1 exits on stop_loss_pct; Trade 2 force-closes at last bar
        df = _make_df(
            [100.0, 95.0, 100.0, 105.0],
            ["Buy", "Hold", "Buy", "Hold"],
        )
        res = backtest_strategy(
            df,
            initial_cash=1000.0,
            stop_loss_pct=0.03,
            fee_schedule=j2t_us_stocks(include_passthrough=False),
        )
        assert res["n_trades"] == 2
        # 2 round trips * $3.00 broker-only min = $6.00
        assert res["total_fees_paid"] == pytest.approx(6.0)

    def test_config_validation_rejects_bad_fee_inputs(self):
        df = _make_df([100.0, 110.0], ["Buy", "Sell"])
        with pytest.raises(ValueError):
            backtest_strategy(df, fee_schedule="invalid_preset")
        with pytest.raises(ValueError):
            backtest_strategy(df, min_commission=-1.0)
        with pytest.raises(ValueError):
            backtest_strategy(df, per_share_fee=-0.01)
        with pytest.raises(ValueError):
            backtest_strategy(df, fixed_fee=-5.0)
        with pytest.raises(ValueError):
            backtest_strategy(df, min_commission=5.0, max_commission=2.0)
        with pytest.raises(TypeError):
            BacktestEngine(BacktestConfig(fee_schedule=123))  # type: ignore[arg-type]
