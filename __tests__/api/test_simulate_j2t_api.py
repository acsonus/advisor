"""API tests for Just2Trade fee_profile and fee_aware query parameters on /api/strategies/simulate."""

from unittest.mock import patch

import pytest

from advisor.api import create_app


@pytest.fixture
def client():
    app = create_app({"TESTING": True})
    with app.test_client() as client:
        yield client


def test_simulate_invalid_fee_profile_returns_400(client):
    response = client.get("/api/strategies/simulate?tickers=AAPL&fee_profile=invalid_j2t_tier")
    assert response.status_code == 400


def test_simulate_with_fee_profile_and_fee_aware_forwarded(client):
    mock_result = {
        "ticker": "AAPL",
        "bars": 120,
        "fee_profile": "j2t_us_stocks",
        "fee_aware": True,
        "strategies": {
            "ma_rsi": {
                "total_return_pct": 8.4,
                "profit": 840.0,
                "total_fees_paid": 7.12,
                "n_trades": 2,
                "win_rate_pct": 100.0,
                "max_drawdown_pct": 3.1,
                "sharpe_ratio": 1.45,
                "skipped_buys_due_to_cash": 0,
                "used_optimal_params": False,
                "fee_aware": True,
            }
        },
    }

    with patch(
        "advisor.api.routes.run_simulation_for_ticker",
        return_value=mock_result,
    ) as mock_sim:
        response = client.get(
            "/api/strategies/simulate?tickers=AAPL&fee_profile=j2t_us_stocks&fee_aware=true"
        )
        assert response.status_code == 200
        payload = response.get_json()
        assert payload["status"] == "ok"
        assert payload["assumptions"]["fee_profile"] == "j2t_us_stocks"
        assert payload["assumptions"]["fee_aware"] is True
        mock_sim.assert_called_once_with(
            ticker="AAPL",
            period="6mo",
            interval="1d",
            initial_cash=10000.0,
            commission_bps=0.0,
            use_optimal_params=False,
            fee_profile="j2t_us_stocks",
            fee_aware=True,
        )
