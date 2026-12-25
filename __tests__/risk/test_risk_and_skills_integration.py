"""Unit & API tests for integrated trading skills (regime, sizing, gate, odds, SEPA, scanner, next_open)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advisor.api import create_app
from advisor.backtesting import backtest_strategy
from advisor.risk import (
    RiskLimits,
    calculate_position_size,
    check_risk_gate,
    classify_market_regime,
    compute_regime_exposure_series,
    estimate_setup_odds,
    evaluate_open_position,
    kelly_fraction,
    simulate_trade_paths,
)
from advisor.services.scanner import score_symbol_dataframe
from advisor.strategies import SepaBreakoutStrategy, StrategyRegistry, get_fee_aware_params


def _make_ohlcv(prices: np.ndarray, volumes: np.ndarray | None = None) -> pd.DataFrame:
    n = len(prices)
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    vols = volumes if volumes is not None else np.full(n, 1_000_000.0)
    return pd.DataFrame(
        {
            "Open": prices * 0.998,
            "High": prices * 1.01,
            "Low": prices * 0.99,
            "Close": prices,
            "Volume": vols,
        },
        index=idx,
    )


def test_market_regime_uptrend_vs_downtrend():
    up_df = _make_ohlcv(np.linspace(100.0, 180.0, 260))
    res_up = classify_market_regime(up_df)
    assert res_up.score >= 6
    assert res_up.regime in ("risk_on_uptrend", "selective_uptrend")
    assert res_up.exposure_pct >= 75

    down_df = _make_ohlcv(np.linspace(180.0, 90.0, 260))
    res_down = classify_market_regime(down_df)
    assert res_down.score <= -5
    assert res_down.regime == "risk_off_downtrend"
    assert res_down.exposure_pct == 0

    exp_series = compute_regime_exposure_series(up_df)
    assert len(exp_series) == len(up_df)
    assert exp_series.iloc[-1] == 1.0


def test_position_sizing_and_kelly():
    res = calculate_position_size(equity=10_000.0, entry=100.0, stop=95.0, risk_pct=1.0, target=115.0)
    # 1% of 10,000 = 100; stop distance = 5 -> 20 shares
    assert res.quantity == 20.0
    assert res.binding_constraint == "risk"
    assert res.reward_risk_ratio == 3.0

    capped = calculate_position_size(equity=10_000.0, entry=100.0, stop=99.5, risk_pct=2.0, max_position_pct=25.0)
    assert capped.quantity == 25.0
    assert capped.binding_constraint == "max_position"

    k = kelly_fraction(win_rate=0.5, payoff_ratio=2.0)
    assert k["full_kelly_pct"] == 25.0
    assert k["quarter_kelly_pct"] == 6.25


def test_risk_gate_pass_and_fail():
    ok = check_risk_gate(
        symbol="AAPL",
        side="long",
        entry=100.0,
        stop=95.0,
        target=112.0,
        quantity=20,
        equity=10_000.0,
        limits=RiskLimits(),
    )
    assert ok.status == "PASS"
    assert ok.approved is True

    bad = check_risk_gate(
        symbol="AAPL",
        side="long",
        entry=100.0,
        stop=105.0,  # invalid stop above entry
        target=102.0,
        quantity=50,
        equity=10_000.0,
        kill_switch_active=True,
    )
    assert bad.status == "FAIL"
    assert bad.approved is False
    failed_names = {c.name for c in bad.checks if c.severity == "fail"}
    assert {"kill_switch_off", "stop_defined", "position_size"} <= failed_names


def test_monte_carlo_setup_odds_and_trade_paths():
    rng = np.random.default_rng(7)
    prices = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.012, size=260))
    df = _make_ohlcv(prices)
    odds = estimate_setup_odds(df, entry=100.0, stop=95.0, target=110.0, horizon=20, n_paths=500, seed=42)
    assert 0.0 <= odds.prob_target_first <= 1.0
    assert abs(odds.prob_target_first + odds.prob_stop_first + odds.prob_neither - 1.0) < 1e-3
    assert odds.reward_risk == 2.0

    mc = simulate_trade_paths([0.05, -0.02, 0.04, -0.01, 0.03], n_trades=40, n_paths=500, seed=42)
    assert mc.return_p50_pct > 0
    assert mc.max_dd_p95_pct <= 0


def test_sepa_breakout_strategy_and_registry():
    assert "sepa_breakout" in StrategyRegistry.list_available()
    assert get_fee_aware_params("sepa_breakout", interval="1d")["min_hold_bars"] == 10

    # Uptrend forming Stage-2 + flat consolidation + high-volume breakout
    base = np.linspace(50.0, 100.0, 230)
    consol = np.full(25, 100.0)
    breakout = np.array([106.0, 109.0, 112.0, 90.0])  # breakout then exit below SMA20
    prices = np.concatenate([base, consol, breakout])
    vols = np.full(len(prices), 500_000.0)
    vols[255] = 1_500_000.0  # 3x volume breakout
    df = _make_ohlcv(prices, vols)

    strat = StrategyRegistry.get("sepa_breakout")
    assert isinstance(strat, SepaBreakoutStrategy)
    out = strat.generate_signals(df)
    assert out["Signal"].iloc[255] == "Buy"
    assert "Sell" in set(out["Signal"].iloc[256:])


def test_backtest_next_open_and_risk_sizing():
    idx = pd.date_range("2025-01-01", periods=5, freq="B")
    df = pd.DataFrame(
        {
            "Open": [100.0, 105.0, 110.0, 120.0, 120.0],
            "Close": [100.0, 108.0, 115.0, 120.0, 120.0],
            "Signal": ["Buy", "Hold", "Sell", "Hold", "Hold"],
        },
        index=idx,
    )
    # In next_open mode: Buy on bar 0 fills at bar 1 Open (105); Sell on bar 2 fills at bar 3 Open (120)
    res_next = backtest_strategy(df, initial_cash=1000.0, execution_mode="next_open")
    assert res_next["n_trades"] == 1
    assert res_next["trade_returns"][0] == pytest.approx((120.0 - 105.0) / 105.0, rel=1e-4)

    # Risk-based sizing: 1% risk on $10,000 = $100; 10% stop on $100 = $10/sh -> 10 shares ($1000 deployed, not $10,000)
    res_sized = backtest_strategy(df, initial_cash=10_000.0, stop_loss_pct=0.10, risk_per_trade_pct=1.0)
    # 10 shares gain $15/sh = $150 -> +1.5% on $10,000
    assert res_sized["total_return_pct"] == pytest.approx(1.5, abs=0.05)


def test_scanner_and_risk_api_endpoints():
    up_df = _make_ohlcv(np.linspace(100.0, 150.0, 220))
    scored = score_symbol_dataframe("TEST", up_df)
    assert scored["setup_score"] >= 80
    assert scored["liquid"] is True

    app = create_app({"TESTING": True})
    client = app.test_client()

    resp_size = client.post(
        "/api/risk/size",
        json={"equity": 10000, "entry": 100, "stop": 95, "risk_pct": 1, "target": 115, "win_rate": 0.5, "payoff_ratio": 2.0},
    )
    assert resp_size.status_code == 200
    body = resp_size.get_json()
    assert body["sizing"]["quantity"] == 20.0
    assert body["kelly"]["quarter_kelly_pct"] == 6.25

    resp_gate = client.post(
        "/api/risk/gate",
        json={"symbol": "AAPL", "side": "long", "entry": 100, "stop": 95, "target": 112, "quantity": 20, "equity": 10000},
    )
    assert resp_gate.status_code == 200
    assert resp_gate.get_json()["gate"]["approved"] is True

    assert client.post("/api/risk/size", json={"equity": -100, "entry": 10, "stop": 9}).status_code == 400


def test_position_manager_phases_and_api():
    # Phase 1: normal hold
    r1 = evaluate_open_position("AAPL", "long", entry_price=100.0, current_price=103.0, stop_price=95.0, quantity=10)
    assert r1.status == "hold_with_plan_intact"
    assert r1.action == "hold"
    assert r1.suggested_stop == 95.0

    # Phase 2: +9% gain -> tighten to breakeven
    r2 = evaluate_open_position("AAPL", "long", entry_price=100.0, current_price=109.0, stop_price=95.0, quantity=10)
    assert r2.action == "tighten_stop"
    assert r2.suggested_stop == 100.0

    # Phase 3: +18% gain -> trim 25% and trail along MA
    r3 = evaluate_open_position(
        "AAPL", "long", entry_price=100.0, current_price=118.0, stop_price=95.0, quantity=10, trailing_ma=112.0
    )
    assert r3.action == "trim"
    assert r3.suggested_trim_pct == 25
    assert r3.suggested_stop == 112.0

    # Earnings in 3 days with < 1R cushion -> close
    r4 = evaluate_open_position(
        "NVDA", "long", entry_price=150.0, current_price=151.0, stop_price=140.0, days_to_earnings=3
    )
    assert r4.status == "exit_or_reduce_decisively"
    assert r4.action == "close"

    # Risk-off regime while profitable -> trim 50% + breakeven stop
    r5 = evaluate_open_position(
        "IFX.DE", "long", entry_price=40.0, current_price=44.0, stop_price=37.0, regime_exposure_pct=0
    )
    assert r5.action == "trim"
    assert r5.suggested_trim_pct == 50
    assert r5.suggested_stop == 40.0

    # Flask endpoint
    app = create_app({"TESTING": True})
    client = app.test_client()
    resp = client.post(
        "/api/risk/manage-position",
        json={"symbol": "AAPL", "side": "long", "entry_price": 100, "current_price": 109, "stop_price": 95, "quantity": 10},
    )
    assert resp.status_code == 200
    assert resp.get_json()["decision"]["action"] == "tighten_stop"
    assert client.post("/api/risk/manage-position", json={"symbol": "AAPL", "entry_price": 100, "current_price": 105, "stop_price": 110}).status_code == 400
