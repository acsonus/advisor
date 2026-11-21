"""Client for fetching historical OHLCV market data from metatrader-server."""

from __future__ import annotations

import json
import os
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_MT5_SERVER_URL = "https://localhost:9090"
DEFAULT_MT5_TIMEOUT = 25.0
DEFAULT_MT5_MAX_RETRIES = 3
MAX_MT5_BAR_COUNT = 5000

# Timeframes supported by src/metatrader-server/server.mt5 (GetTimeframeEnum)
MT5_VALID_TIMEFRAMES: frozenset[str] = frozenset(
    {"M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1"}
)

# Convenience mapping from advisor / Yahoo Finance intervals to MT5 timeframes
INTERVAL_TO_MT5_TF: dict[str, str] = {
    "1m": "M1",
    "5m": "M5",
    "15m": "M15",
    "30m": "M30",
    "60m": "H1",
    "1h": "H1",
    "4h": "H4",
    "1d": "D1",
    "1w": "W1",
    "1wk": "W1",
    "1mo": "MN1",
}

_MT5_SYMBOL_RE = re.compile(r"^[A-Z0-9._\-#]{1,20}$")


class MetaTraderServerError(RuntimeError):
    """Raised when metatrader-server cannot be reached or returns an error."""

    def __init__(self, message: str, status_code: int | None = None, payload: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


def validate_mt5_symbol(symbol: str) -> str:
    """Validate and normalize a MetaTrader 5 symbol name."""
    if not isinstance(symbol, str):
        raise ValueError("Symbol must be a string.")
    cleaned = symbol.strip().upper()
    if not _MT5_SYMBOL_RE.match(cleaned):
        raise ValueError(f"Invalid MetaTrader symbol '{symbol}'.")
    return cleaned


def normalize_mt5_timeframe(timeframe: str) -> str:
    """
    Normalize a timeframe string to a valid MT5 timeframe token.

    Accepts both native MT5 timeframes (M1, M5, M15, M30, H1, H4, D1, W1, MN1)
    and advisor/Yahoo-style interval aliases (1m, 5m, 15m, 30m, 60m, 1h, 4h, 1d, 1wk, 1mo).
    """
    if not isinstance(timeframe, str) or not timeframe.strip():
        raise ValueError("Timeframe must be a non-empty string.")
    raw = timeframe.strip()
    upper = raw.upper()
    if upper in MT5_VALID_TIMEFRAMES:
        return upper
    mapped = INTERVAL_TO_MT5_TF.get(raw.lower())
    if mapped is not None:
        return mapped
    raise ValueError(
        f"Unsupported MT5 timeframe '{timeframe}'. "
        f"Supported MT5 timeframes: {sorted(MT5_VALID_TIMEFRAMES)} "
        f"(or aliases: {sorted(INTERVAL_TO_MT5_TF)})."
    )


def validate_mt5_count(count: int) -> int:
    """Validate requested bar count (1..5000, matching bridge.py limits)."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("'count' must be an integer.")
    if count < 1 or count > MAX_MT5_BAR_COUNT:
        raise ValueError(f"'count' must be between 1 and {MAX_MT5_BAR_COUNT}, got {count}.")
    return count


def _default_cert_dir() -> Path | None:
    """Locate metatrader-server's certs directory if explicitly set or present as a sibling."""
    env_dir = os.environ.get("MT5_CERT_DIR")
    if env_dir:
        return Path(env_dir)
    # Repository layout: src/backend/advisor/advisor/data/metatrader_client.py
    # Sibling server certs: src/metatrader-server/certs
    candidate = Path(__file__).resolve().parents[4] / "metatrader-server" / "certs"
    if candidate.is_dir():
        return candidate
    return None


class MetaTraderClient:
    """
    HTTP/HTTPS (TLS & mTLS) client for the MetaTrader 5 bridge (`metatrader-server`).

    Supports:
    - Mutual TLS (`ca.crt`, `client.crt`, `client.key`), server-only TLS, or plain HTTP.
    - Automatic bounded retries on HTTP 429 rate-limit responses honoring `Retry-After`.
    - Conversion of MT5 JSON candles into chronological OHLCV DataFrames matching
      advisor's standard schema (`Date` index + `Open`, `High`, `Low`, `Close`, `Volume`).
    """

    def __init__(
        self,
        base_url: str | None = None,
        ca_cert: str | Path | None = None,
        client_cert: str | Path | None = None,
        client_key: str | Path | None = None,
        cert_dir: str | Path | None = None,
        verify_ssl: bool | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("MT5_SERVER_URL") or DEFAULT_MT5_SERVER_URL
        ).rstrip("/")

        resolved_cert_dir = Path(cert_dir) if cert_dir else _default_cert_dir()

        self.ca_cert = self._resolve_cert_path(ca_cert, "MT5_CA_CERT", resolved_cert_dir, "ca.crt")
        self.client_cert = self._resolve_cert_path(
            client_cert, "MT5_CLIENT_CERT", resolved_cert_dir, "client.crt"
        )
        self.client_key = self._resolve_cert_path(
            client_key, "MT5_CLIENT_KEY", resolved_cert_dir, "client.key"
        )

        if verify_ssl is None:
            env_verify = os.environ.get("MT5_VERIFY_SSL", "true").strip().lower()
            self.verify_ssl = env_verify not in ("0", "false", "no")
        else:
            self.verify_ssl = verify_ssl

        self.timeout = float(
            timeout if timeout is not None else os.environ.get("MT5_TIMEOUT", DEFAULT_MT5_TIMEOUT)
        )
        self.max_retries = int(
            max_retries
            if max_retries is not None
            else os.environ.get("MT5_MAX_RETRIES", DEFAULT_MT5_MAX_RETRIES)
        )

    @staticmethod
    def _resolve_cert_path(
        explicit: str | Path | None,
        env_var: str,
        cert_dir: Path | None,
        filename: str,
    ) -> Path | None:
        if explicit is not None:
            return Path(explicit)
        env_val = os.environ.get(env_var)
        if env_val:
            return Path(env_val)
        if cert_dir is not None:
            candidate = cert_dir / filename
            if candidate.is_file():
                return candidate
        return None

    def _build_ssl_context(self) -> ssl.SSLContext | None:
        if not self.base_url.lower().startswith("https://"):
            return None

        if not self.verify_ssl:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        elif self.ca_cert is not None and self.ca_cert.is_file():
            ctx = ssl.create_default_context(cafile=str(self.ca_cert))
        else:
            ctx = ssl.create_default_context()

        if (
            self.client_cert is not None
            and self.client_key is not None
            and self.client_cert.is_file()
            and self.client_key.is_file()
        ):
            ctx.load_cert_chain(certfile=str(self.client_cert), keyfile=str(self.client_key))

        return ctx

    def _request_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"

        ssl_ctx = self._build_ssl_context()
        attempts = max(1, self.max_retries + 1)

        for attempt in range(attempts):
            req = urllib.request.Request(url, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout, context=ssl_ctx) as resp:
                    raw = resp.read().decode("utf-8", errors="replace").strip()
                    return self._parse_json(raw, resp.status)
            except urllib.error.HTTPError as exc:
                raw_err = exc.read().decode("utf-8", errors="replace").strip()
                payload = self._try_parse_json(raw_err)
                if exc.code == 429 and attempt < attempts - 1:
                    retry_after = self._extract_retry_after(exc, payload)
                    time.sleep(min(retry_after, 5.0))
                    continue
                msg = (
                    payload.get("error")
                    if isinstance(payload, dict) and "error" in payload
                    else f"metatrader-server returned HTTP {exc.code}: {raw_err or exc.reason}"
                )
                raise MetaTraderServerError(msg, status_code=exc.code, payload=payload) from exc
            except urllib.error.URLError as exc:
                raise MetaTraderServerError(
                    f"Failed to connect to metatrader-server at {self.base_url}: {exc.reason}"
                ) from exc
            except TimeoutError as exc:
                raise MetaTraderServerError(
                    f"Timed out waiting for metatrader-server at {self.base_url}"
                ) from exc

        raise MetaTraderServerError("Exceeded maximum retries contacting metatrader-server.")

    @staticmethod
    def _try_parse_json(raw: str) -> Any:
        try:
            return json.loads(raw) if raw else None
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _parse_json(raw: str, status_code: int) -> Any:
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MetaTraderServerError(
                f"Invalid JSON response from metatrader-server: {raw[:200]}",
                status_code=status_code,
            ) from exc

    @staticmethod
    def _extract_retry_after(exc: urllib.error.HTTPError, payload: Any) -> float:
        if isinstance(payload, dict) and "retry_after_seconds" in payload:
            try:
                return max(0.05, float(payload["retry_after_seconds"]))
            except (TypeError, ValueError):
                pass
        hdr = exc.headers.get("Retry-After") if exc.headers else None
        if hdr:
            try:
                return max(0.05, float(hdr))
            except ValueError:
                pass
        return 0.5

    def check_status(self) -> dict[str, Any]:
        """Query `GET /status` on metatrader-server and return bridge & EA readiness."""
        data = self._request_json("/status")
        if not isinstance(data, dict):
            raise MetaTraderServerError("Unexpected /status payload from metatrader-server.")
        return data

    def fetch_historical_bars(
        self,
        symbol: str,
        timeframe: str = "H1",
        count: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Fetch raw OHLCV bar dictionaries from `GET /history` on metatrader-server.

        Returns bars sorted chronologically (oldest -> newest).
        """
        clean_symbol = validate_mt5_symbol(symbol)
        clean_tf = normalize_mt5_timeframe(timeframe)
        clean_count = validate_mt5_count(count)

        payload = self._request_json(
            "/history",
            params={"symbol": clean_symbol, "tf": clean_tf, "count": clean_count},
        )

        if isinstance(payload, dict) and "error" in payload:
            raise MetaTraderServerError(
                str(payload["error"]),
                status_code=502,
                payload=payload,
            )

        if not isinstance(payload, list):
            raise MetaTraderServerError(
                f"Expected JSON array of bars from metatrader-server, got {type(payload).__name__}.",
                payload=payload,
            )

        return sorted(payload, key=lambda bar: bar.get("time", 0))

    def fetch_historical_data(
        self,
        symbol: str,
        timeframe: str = "H1",
        count: int = 50,
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data from metatrader-server as a standardized DataFrame.

        Returns:
        --------
        pd.DataFrame
            Chronologically sorted OHLCV DataFrame indexed by timezone-naive UTC `Date`
            with columns `['Open', 'High', 'Low', 'Close', 'Volume']`.
        """
        bars = self.fetch_historical_bars(symbol=symbol, timeframe=timeframe, count=count)
        if not bars:
            raise ValueError(
                f"No historical bars returned from metatrader-server for "
                f"symbol='{symbol}', timeframe='{timeframe}', count={count}."
            )

        df = pd.DataFrame(bars)
        required = {"time", "open", "high", "low", "close"}
        missing = required - set(df.columns)
        if missing:
            raise MetaTraderServerError(
                f"Missing required OHLC fields from metatrader-server response: {sorted(missing)}"
            )

        df["Date"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)
        df = df.rename(
            columns={
                "open": "Open",
                "high": "High",
                "low": "Low",
                "close": "Close",
                "tick_volume": "Volume",
                "volume": "Volume",
            }
        )
        if "Volume" not in df.columns:
            df["Volume"] = 0.0

        for col in ("Open", "High", "Low", "Close", "Volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = (
            df.dropna(subset=["Date", "Close"])
            .drop_duplicates(subset=["Date"], keep="last")
            .set_index("Date")
            .sort_index()
        )
        return df[["Open", "High", "Low", "Close", "Volume"]]


def fetch_mt5_historical_data(
    symbol: str,
    timeframe: str = "H1",
    count: int = 50,
    **client_kwargs: Any,
) -> pd.DataFrame:
    """Convenience wrapper to fetch historical OHLCV DataFrame from metatrader-server."""
    client = MetaTraderClient(**client_kwargs)
    return client.fetch_historical_data(symbol=symbol, timeframe=timeframe, count=count)


def check_mt5_server_status(**client_kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper to check metatrader-server bridge and EA status."""
    client = MetaTraderClient(**client_kwargs)
    return client.check_status()
