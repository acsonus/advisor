"""Unit and API tests for the MetaTrader 5 historical data server client."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from advisor.api import create_app
from advisor.data.metatrader_client import (
    MetaTraderClient,
    MetaTraderServerError,
    normalize_mt5_timeframe,
    validate_mt5_count,
    validate_mt5_symbol,
)


def _start_mock_bridge(state: dict):
    """Start a lightweight local HTTP server emulating src/metatrader-server/bridge.py."""

    class MockBridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def _send_json(self, code: int, payload, extra_headers: dict | None = None):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            state.setdefault("requests", []).append(self.path)

            if parsed.path in ("/status", "/health"):
                if state.get("status_code", 200) != 200:
                    self._send_json(state["status_code"], {"error": "bridge unavailable"})
                    return
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "tls_mode": "off",
                        "mt5_ea_ready": True,
                        "mt5_tcp_connected": True,
                    },
                )
                return

            if parsed.path == "/history":
                if state.get("fail_429_times", 0) > 0:
                    state["fail_429_times"] -= 1
                    self._send_json(
                        429,
                        {
                            "error": "Too Many Requests",
                            "retry_after_seconds": 0.05,
                        },
                        extra_headers={"Retry-After": "1"},
                    )
                    return

                if state.get("history_error_status"):
                    self._send_json(
                        state["history_error_status"],
                        {"error": state.get("history_error_msg", "EA timeout")},
                    )
                    return

                if state.get("ea_error_payload"):
                    self._send_json(200, state["ea_error_payload"])
                    return

                qs = parse_qs(parsed.query)
                state["last_query"] = {k: v[0] for k, v in qs.items()}
                # Return newest-first like server.mt5 (ArraySetAsSeries(rates, true))
                bars = state.get(
                    "bars",
                    [
                        {
                            "time": 1704157200,  # 2024-01-02 01:00:00 UTC
                            "open": 1.10410,
                            "high": 1.10480,
                            "low": 1.10350,
                            "close": 1.10450,
                            "tick_volume": 210,
                        },
                        {
                            "time": 1704153600,  # 2024-01-02 00:00:00 UTC
                            "open": 1.10425,
                            "high": 1.10440,
                            "low": 1.10390,
                            "close": 1.10410,
                            "tick_volume": 142,
                        },
                    ],
                )
                self._send_json(200, bars)
                return

            self._send_json(404, {"error": "not found"})

    server = HTTPServer(("127.0.0.1", 0), MockBridgeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_validate_and_normalize_helpers():
    assert validate_mt5_symbol(" eurusd ") == "EURUSD"
    assert validate_mt5_symbol("US30.cash") == "US30.CASH"
    with pytest.raises(ValueError):
        validate_mt5_symbol("BAD$SYM")

    assert normalize_mt5_timeframe("h1") == "H1"
    assert normalize_mt5_timeframe("1h") == "H1"
    assert normalize_mt5_timeframe("60m") == "H1"
    assert normalize_mt5_timeframe("1d") == "D1"
    assert normalize_mt5_timeframe("15m") == "M15"
    with pytest.raises(ValueError):
        normalize_mt5_timeframe("2d")

    assert validate_mt5_count(50) == 50
    with pytest.raises(ValueError):
        validate_mt5_count(0)
    with pytest.raises(ValueError):
        validate_mt5_count(5001)


def test_client_status_and_fetch_historical_data():
    state: dict = {}
    server = _start_mock_bridge(state)
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        client = MetaTraderClient(base_url=base_url)

        status = client.check_status()
        assert status["status"] == "ok"
        assert status["mt5_ea_ready"] is True

        df = client.fetch_historical_data(symbol="eurusd", timeframe="1h", count=2)
        assert state["last_query"] == {"symbol": "EURUSD", "tf": "H1", "count": "2"}
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert df.index.name == "Date"
        assert len(df) == 2
        # Verify chronological sorting (oldest bar first)
        assert str(df.index[0]) == "2024-01-02 00:00:00"
        assert str(df.index[1]) == "2024-01-02 01:00:00"
        assert df["Close"].iloc[0] == pytest.approx(1.10410)
        assert df["Volume"].iloc[1] == pytest.approx(210.0)
    finally:
        server.shutdown()
        server.server_close()


def test_client_retries_on_http_429():
    state = {"fail_429_times": 2}
    server = _start_mock_bridge(state)
    try:
        client = MetaTraderClient(
            base_url=f"http://127.0.0.1:{server.server_port}",
            max_retries=3,
        )
        df = client.fetch_historical_data(symbol="EURUSD", timeframe="H1", count=2)
        assert len(df) == 2
        assert state["fail_429_times"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_client_raises_on_503_and_ea_error():
    state = {"history_error_status": 503, "history_error_msg": "Timed out waiting for EA"}
    server = _start_mock_bridge(state)
    try:
        client = MetaTraderClient(base_url=f"http://127.0.0.1:{server.server_port}")
        with pytest.raises(MetaTraderServerError) as exc_info:
            client.fetch_historical_data("EURUSD", "H1", 10)
        assert exc_info.value.status_code == 503

        state["history_error_status"] = None
        state["ea_error_payload"] = {
            "error": "Failed to fetch historical data",
            "symbol": "UNKNOWN",
            "code": 4301,
        }
        with pytest.raises(MetaTraderServerError, match="Failed to fetch historical data"):
            client.fetch_historical_data("UNKNOWN", "H1", 10)
    finally:
        server.shutdown()
        server.server_close()


def test_flask_metatrader_endpoints(monkeypatch):
    state: dict = {}
    server = _start_mock_bridge(state)
    try:
        monkeypatch.setenv("MT5_SERVER_URL", f"http://127.0.0.1:{server.server_port}")
        app = create_app({"TESTING": True})
        client = app.test_client()

        resp_status = client.get("/api/metatrader/status")
        assert resp_status.status_code == 200
        assert resp_status.get_json()["metatrader"]["mt5_ea_ready"] is True

        resp_hist = client.get("/api/metatrader/history?symbol=EURUSD&tf=1h&count=2")
        assert resp_hist.status_code == 200
        body = resp_hist.get_json()
        assert body["status"] == "ok"
        assert body["symbol"] == "EURUSD"
        assert body["timeframe"] == "H1"
        assert body["count"] == 2
        assert body["bars"][0]["date"] == "2024-01-02T00:00:00"
        assert body["bars"][1]["close"] == pytest.approx(1.10450)

        # Validation errors return 400
        assert client.get("/api/metatrader/history?symbol=BAD$$$").status_code == 400
        assert client.get("/api/metatrader/history?tf=BAD_TF").status_code == 400
        assert client.get("/api/metatrader/history?count=99999").status_code == 400
    finally:
        server.shutdown()
        server.server_close()
