"""Flask Blueprint routes for trading strategies."""

import os
from flask import Blueprint, abort, jsonify, request, send_file

from advisor.backtesting import get_fee_schedule
from advisor.data import download_data
from advisor.data.metatrader_client import (
    MetaTraderServerError,
    check_mt5_server_status,
    fetch_mt5_historical_data,
    normalize_mt5_timeframe,
    validate_mt5_count,
    validate_mt5_symbol,
)
from advisor.data.validator import validate_period_and_interval, validate_ticker
from advisor.risk import (
    RiskLimits,
    calculate_position_size,
    check_risk_gate,
    classify_market_regime,
    estimate_setup_odds,
    evaluate_open_position,
    kelly_fraction,
)
from advisor.services.orchestrator import (
    DEFAULT_SAMPLE_TICKERS,
    optimize_strategy_for_ticker,
    run_simulation_for_ticker,
    run_strategies_pipeline,
)
from advisor.services.scanner import scan_watchlist
from advisor.skills import (
    GeminiAuthError,
    GeminiCLINotFoundError,
    GeminiExecutionError,
    GeminiSkillRunner,
    GeminiTimeoutError,
    InvalidSkillNameError,
    SkillNotFoundError,
    check_auth_status,
    list_skills,
    start_google_auth_login,
)
from advisor.strategies.registry import StrategyRegistry

strategies_bp = Blueprint("strategies", __name__, url_prefix="/api/strategies")
metatrader_bp = Blueprint("metatrader", __name__, url_prefix="/api/metatrader")
risk_bp = Blueprint("risk", __name__, url_prefix="/api/risk")
skills_bp = Blueprint("skills", __name__, url_prefix="/api/skills")


def _validate_request_params() -> tuple[str, float, str, str]:
    """
    Extract and validate common HTTP query parameters for strategy runs.

    Goal:
    -----
    Normalize and validate incoming GET query string parameters (ticker, budget,
    period, interval), aborting early with HTTP 400 Bad Request on invalid inputs.

    Execution Principle:
    --------------------
    1. Extracts 'ticker' (default 'AAPL') and sanitizes via `validate_ticker()`.
    2. Parses 'budget' (default 300) into a float, aborting with 400 if malformed.
    3. Extracts 'period' (default '3mo') and 'interval' (default '1d').
    4. Validates period and interval combinations via `validate_period_and_interval()`.
    5. Returns sanitized `(ticker, budget_eur, period, interval)` tuple.

    Returns:
    --------
    tuple[str, float, str, str]
        Sanitized request parameters.
    """
    ticker_raw = request.args.get("ticker", "AAPL")
    try:
        ticker = validate_ticker(ticker_raw)
    except ValueError as exc:
        abort(400, description=str(exc))

    try:
        budget_eur = float(request.args.get("budget", 300))
    except ValueError:
        abort(400, description="'budget' must be a number.")

    period = request.args.get("period", "3mo").strip()
    interval = request.args.get("interval", "1d").strip()

    try:
        validate_period_and_interval(period, interval)
    except ValueError as exc:
        abort(400, description=str(exc))

    return ticker, budget_eur, period, interval


@strategies_bp.route("/run", methods=["GET"])
def run_strategies():
    """
    HTTP endpoint to execute strategies and return signals as JSON.

    Goal:
    -----
    Expose a REST endpoint (`GET /api/strategies/run`) allowing frontend dashboards
    and external consumers to retrieve current strategy signals and sentiment scores
    for any supported ticker symbol.

    Execution Principle:
    --------------------
    1. Validates query parameters using `_validate_request_params()`.
    2. Executes the core advisory service workflow: `run_strategies_pipeline()`.
    3. Serializes the generated signal summary into a JSON payload with status 'ok'.
    4. Catches unhandled service exceptions and aborts with HTTP 500.

    Returns:
    --------
    flask.Response
        JSON response containing strategy signals and status.
    """
    ticker, budget_eur, period, interval = _validate_request_params()

    try:
        signals, _ = run_strategies_pipeline(ticker, budget_eur, period, interval)
    except Exception as exc:
        abort(500, description=str(exc))

    return jsonify({
        "status": "ok",
        "signals": signals,
    })


@strategies_bp.route("/report", methods=["GET"])
def download_report():
    """
    HTTP endpoint to execute strategies and stream the generated PDF report.

    Goal:
    -----
    Expose a download endpoint (`GET /api/strategies/report`) allowing users to generate
    and directly download an executive PDF trading report attachment.

    Execution Principle:
    --------------------
    1. Validates parameters with `_validate_request_params()`.
    2. Runs `run_strategies_pipeline()`, which writes a compiled PDF report to disk.
    3. Verifies that the PDF file exists on the filesystem.
    4. Streams the file to the caller using `send_file()` with `mimetype='application/pdf'`,
       specifying `as_attachment=True` and formatted attachment filename.

    Returns:
    --------
    flask.Response
        Streaming binary PDF download response.
    """
    ticker, budget_eur, period, interval = _validate_request_params()

    try:
        _, pdf_path = run_strategies_pipeline(ticker, budget_eur, period, interval)
    except Exception as exc:
        abort(500, description=str(exc))

    if not os.path.isfile(pdf_path):
        abort(500, description="PDF was not generated.")

    return send_file(
        pdf_path,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"{ticker}_trading_report.pdf",
    )


@strategies_bp.route("/simulate", methods=["GET"])
def simulate_strategies():
    """
    HTTP endpoint to run multi-strategy backtest simulations on sample or custom tickers.

    Goal:
    -----
    Expose a simulation endpoint (`GET /api/strategies/simulate`) to benchmark multiple
    strategies simultaneously across a basket of assets.

    Execution Principle:
    --------------------
    1. Extracts and validates period, interval, initial cash, and commission basis points.
    2. Parses comma-separated ticker symbols, defaulting to `DEFAULT_SAMPLE_TICKERS` if omitted.
    3. Iterates over each ticker, executing `run_simulation_for_ticker()`.
    4. Gathers successfully completed simulation metrics and isolates failures into an error array.
    5. Returns an aggregated JSON report containing assumptions, per-ticker results, and error logs.

    Returns:
    --------
    flask.Response
        JSON response with simulation performance across requested symbols.
    """
    period = request.args.get('period', '6mo').strip()
    interval = request.args.get('interval', '1d').strip()

    try:
        validate_period_and_interval(period, interval)
    except ValueError as exc:
        abort(400, description=str(exc))

    try:
        initial_cash = float(request.args.get('initial_cash', 10000.0))
    except ValueError:
        abort(400, description="'initial_cash' must be a number.")
    if initial_cash <= 0:
        abort(400, description="'initial_cash' must be > 0.")

    try:
        commission_bps = float(request.args.get('commission_bps', 0.0))
    except ValueError:
        abort(400, description="'commission_bps' must be a number.")
    if commission_bps < 0:
        abort(400, description="'commission_bps' must be >= 0.")

    tickers_raw = request.args.get('tickers', '')
    if tickers_raw:
        try:
            tickers = [validate_ticker(t) for t in tickers_raw.split(',') if t.strip()]
        except ValueError as exc:
            abort(400, description=str(exc))
    else:
        tickers = DEFAULT_SAMPLE_TICKERS

    if not tickers:
        abort(400, description='No valid tickers provided.')

    use_optimal = request.args.get('use_optimal', 'false').strip().lower() in ('true', '1', 'yes')

    fee_profile_raw = request.args.get('fee_profile', '').strip()
    fee_profile = fee_profile_raw if fee_profile_raw else None
    if fee_profile is not None:
        try:
            get_fee_schedule(fee_profile)
        except ValueError as exc:
            abort(400, description=str(exc))

    fee_aware_raw = request.args.get('fee_aware', '').strip().lower()
    fee_aware = fee_aware_raw in ('true', '1', 'yes')

    results = []
    errors = []
    for ticker in tickers:
        try:
            sim_kwargs = {
                'ticker': ticker,
                'period': period,
                'interval': interval,
                'initial_cash': initial_cash,
                'commission_bps': commission_bps,
                'use_optimal_params': use_optimal,
            }
            if fee_profile is not None:
                sim_kwargs['fee_profile'] = fee_profile
            if fee_aware_raw:
                sim_kwargs['fee_aware'] = fee_aware

            ticker_result = run_simulation_for_ticker(**sim_kwargs)
            results.append(ticker_result)
        except Exception as exc:
            errors.append({'ticker': ticker, 'error': str(exc)})

    return jsonify({
        'status': 'ok' if results else 'error',
        'assumptions': {
            'period': period,
            'interval': interval,
            'initial_cash': initial_cash,
            'commission_bps': commission_bps,
            'fee_profile': fee_profile,
            'fee_aware': fee_aware,
            'use_optimal': use_optimal,
        },
        'results': results,
        'errors': errors,
    })


@strategies_bp.route("/optimize", methods=["GET", "POST"])
def optimize_strategy():
    """
    HTTP endpoint to run systematic parameter optimization and risk tuning.

    Goal:
    -----
    Expose a REST endpoint (`/api/strategies/optimize`) enabling automated hyperparameter
    and exit tuning (stop-loss, take-profit, trailing stop) for any registered strategy.

    Query/JSON Parameters:
    ----------------------
    - ticker: str (default 'AAPL')
    - strategy: str (default 'ma_rsi')
    - period: str (default '1y')
    - interval: str (default '1d')
    - iterations / n_iter: int (default 50)
    - initial_cash: float (default 10000.0)
    - commission_bps: float (default 0.0)
    - save_params: bool (default True)
    """
    # Accept params from JSON payload or query parameters
    payload = request.get_json(silent=True) or {}

    ticker_raw = payload.get("ticker", request.args.get("ticker", "AAPL"))
    try:
        ticker = validate_ticker(ticker_raw)
    except ValueError as exc:
        abort(400, description=str(exc))

    strategy_name = payload.get("strategy", request.args.get("strategy", "ma_rsi")).strip()
    available_strategies = StrategyRegistry.list_available()
    if strategy_name not in available_strategies:
        abort(400, description=f"Unknown strategy '{strategy_name}'. Available: {available_strategies}")

    period = payload.get("period", request.args.get("period", "1y")).strip()
    interval = payload.get("interval", request.args.get("interval", "1d")).strip()
    try:
        validate_period_and_interval(period, interval)
    except ValueError as exc:
        abort(400, description=str(exc))

    n_iter_raw = payload.get("n_iter", payload.get("iterations", request.args.get("iterations", request.args.get("n_iter", 50))))
    try:
        n_iter = int(n_iter_raw)
        if n_iter < 1:
            raise ValueError
    except ValueError:
        abort(400, description="'iterations' must be a positive integer.")

    initial_cash_raw = payload.get("initial_cash", request.args.get("initial_cash", 10000.0))
    try:
        initial_cash = float(initial_cash_raw)
        if initial_cash <= 0:
            raise ValueError
    except ValueError:
        abort(400, description="'initial_cash' must be > 0.")

    comm_raw = payload.get("commission_bps", request.args.get("commission_bps", 0.0))
    try:
        commission_bps = float(comm_raw)
        if commission_bps < 0:
            raise ValueError
    except ValueError:
        abort(400, description="'commission_bps' must be >= 0.")

    save_params_raw = payload.get("save_params", request.args.get("save_params", "true"))
    if isinstance(save_params_raw, bool):
        save_params = save_params_raw
    else:
        save_params = str(save_params_raw).strip().lower() in ("true", "1", "yes")

    try:
        report = optimize_strategy_for_ticker(
            ticker=ticker,
            strategy_name=strategy_name,
            period=period,
            interval=interval,
            n_iter=n_iter,
            initial_cash=initial_cash,
            commission_bps=commission_bps,
            save_params=save_params,
        )
    except Exception as exc:
        abort(500, description=str(exc))

    return jsonify({
        "status": "ok",
        "optimization": report,
    })


@metatrader_bp.route("/status", methods=["GET"])
def metatrader_status():
    """HTTP endpoint to inspect metatrader-server bridge and EA readiness."""
    try:
        bridge_status = check_mt5_server_status()
    except MetaTraderServerError as exc:
        code = exc.status_code if exc.status_code in (429, 502, 503) else 503
        abort(code, description=str(exc))

    return jsonify({
        "status": "ok",
        "metatrader": bridge_status,
    })


@metatrader_bp.route("/history", methods=["GET"])
def metatrader_history():
    """
    HTTP endpoint to fetch historical OHLCV bars from metatrader-server.

    Query Parameters:
    -----------------
    - symbol: str (default 'EURUSD')
    - timeframe / tf: str (default 'H1'; accepts MT5 timeframes or advisor intervals like '1h', '1d')
    - count / limit: int (default 50; range 1..5000)
    """
    symbol_raw = request.args.get("symbol", "EURUSD")
    try:
        symbol = validate_mt5_symbol(symbol_raw)
    except ValueError as exc:
        abort(400, description=str(exc))

    tf_raw = request.args.get("timeframe", request.args.get("tf", "H1"))
    try:
        timeframe = normalize_mt5_timeframe(tf_raw)
    except ValueError as exc:
        abort(400, description=str(exc))

    count_raw = request.args.get("count", request.args.get("limit", "50"))
    try:
        count = validate_mt5_count(int(count_raw))
    except ValueError as exc:
        abort(400, description=str(exc))

    try:
        df = fetch_mt5_historical_data(symbol=symbol, timeframe=timeframe, count=count)
    except MetaTraderServerError as exc:
        code = exc.status_code if exc.status_code in (429, 502, 503) else 503
        abort(code, description=str(exc))
    except ValueError as exc:
        abort(404, description=str(exc))

    bars = [
        {
            "date": ts.isoformat(),
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "volume": float(row["Volume"]),
        }
        for ts, row in df.iterrows()
    ]

    return jsonify({
        "status": "ok",
        "symbol": symbol,
        "timeframe": timeframe,
        "count": len(bars),
        "bars": bars,
    })


@risk_bp.route("/regime", methods=["GET"])
def market_regime():
    """Classify current market regime and recommended exposure for a benchmark ticker."""
    ticker_raw = request.args.get("ticker", "^GSPC")
    period = request.args.get("period", "1y").strip()
    try:
        ticker = validate_ticker(ticker_raw)
        validate_period_and_interval(period, "1d")
    except ValueError as exc:
        abort(400, description=str(exc))

    try:
        df = download_data(ticker, period=period, interval="1d").dropna()
        result = classify_market_regime(df)
    except Exception as exc:
        abort(500, description=str(exc))

    return jsonify({"status": "ok", "ticker": ticker, "regime": result.to_dict()})


@risk_bp.route("/size", methods=["POST"])
def position_size():
    """Calculate fixed-fractional risk-based position size (and optional Kelly)."""
    payload = request.get_json(silent=True) or {}
    try:
        res = calculate_position_size(
            equity=float(payload["equity"]),
            entry=float(payload["entry"]),
            stop=float(payload["stop"]),
            risk_pct=float(payload.get("risk_pct", 1.0)),
            max_position_pct=float(payload.get("max_position_pct", 100.0)),
            cash=float(payload["cash"]) if payload.get("cash") is not None else None,
            fee_per_unit=float(payload.get("fee_per_unit", 0.0)),
            multiplier=float(payload.get("multiplier", 1.0)),
            lot_size=float(payload.get("lot_size", 1.0)),
            fractional=bool(payload.get("fractional", False)),
            target=float(payload["target"]) if payload.get("target") is not None else None,
        )
    except (KeyError, TypeError, ValueError) as exc:
        abort(400, description=f"Invalid sizing parameters: {exc}")

    response = {"status": "ok", "sizing": res.to_dict()}
    if "win_rate" in payload and "payoff_ratio" in payload:
        try:
            response["kelly"] = kelly_fraction(float(payload["win_rate"]), float(payload["payoff_ratio"]))
        except (TypeError, ValueError) as exc:
            abort(400, description=str(exc))
    return jsonify(response)


@risk_bp.route("/gate", methods=["POST"])
def risk_gate():
    """Run mechanical pre-trade risk gate checks before order submission."""
    payload = request.get_json(silent=True) or {}
    try:
        limits_raw = payload.get("limits")
        limits = RiskLimits(**limits_raw) if isinstance(limits_raw, dict) else None
        res = check_risk_gate(
            symbol=str(payload["symbol"]),
            side=str(payload.get("side", "long")),
            entry=float(payload["entry"]),
            stop=float(payload["stop"]),
            quantity=float(payload["quantity"]),
            equity=float(payload["equity"]),
            target=float(payload["target"]) if payload.get("target") is not None else None,
            limits=limits,
            open_risk_pct=float(payload.get("open_risk_pct", 0.0)),
            open_positions=int(payload.get("open_positions", 0)),
            daily_loss_pct=float(payload.get("daily_loss_pct", 0.0)),
            consecutive_losses=int(payload.get("consecutive_losses", 0)),
            current_drawdown_pct=float(payload.get("current_drawdown_pct", 0.0)),
            kill_switch_active=bool(payload.get("kill_switch_active", False)),
            existing_symbols=payload.get("existing_symbols"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        abort(400, description=f"Invalid risk gate payload: {exc}")

    return jsonify({"status": "ok", "gate": res.to_dict()})


@risk_bp.route("/odds", methods=["POST"])
def setup_odds():
    """Run block-bootstrap Monte Carlo simulation for a setup's target vs stop odds."""
    payload = request.get_json(silent=True) or {}
    try:
        ticker = validate_ticker(str(payload["ticker"]))
        entry = float(payload["entry"])
        stop = float(payload["stop"])
        target = float(payload["target"])
        horizon = int(payload.get("horizon", 20))
        n_paths = min(10000, int(payload.get("n_paths", 2000)))
        period = str(payload.get("period", "1y")).strip()
        interval = str(payload.get("interval", "1d")).strip()
        validate_period_and_interval(period, interval)
    except (KeyError, TypeError, ValueError) as exc:
        abort(400, description=f"Invalid odds parameters: {exc}")

    try:
        df = download_data(ticker, period=period, interval=interval).dropna()
        odds = estimate_setup_odds(df, entry=entry, stop=stop, target=target, horizon=horizon, n_paths=n_paths)
    except ValueError as exc:
        abort(400, description=str(exc))
    except Exception as exc:
        abort(500, description=str(exc))

    return jsonify({"status": "ok", "ticker": ticker, "odds": odds.to_dict()})


@risk_bp.route("/scan", methods=["GET"])
def scan_market():
    """Screen a watchlist for Stage-2 trend alignment, breakouts, and liquidity."""
    tickers_raw = request.args.get("tickers", "")
    period = request.args.get("period", "1y").strip()
    interval = request.args.get("interval", "1d").strip()
    benchmark_raw = request.args.get("benchmark", "").strip()

    try:
        validate_period_and_interval(period, interval)
        tickers = (
            [validate_ticker(t) for t in tickers_raw.split(",") if t.strip()]
            if tickers_raw
            else DEFAULT_SAMPLE_TICKERS
        )
        benchmark = validate_ticker(benchmark_raw) if benchmark_raw else None
    except ValueError as exc:
        abort(400, description=str(exc))

    result = scan_watchlist(tickers=tickers, period=period, interval=interval, benchmark=benchmark)
    return jsonify({"status": "ok", **result})


@risk_bp.route("/manage-position", methods=["POST"])
def manage_position():
    """Evaluate an open position (hold / tighten_stop / trim / close) using SEPA & catalyst rules."""
    payload = request.get_json(silent=True) or {}
    try:
        res = evaluate_open_position(
            symbol=str(payload["symbol"]),
            side=str(payload.get("side", "long")),
            entry_price=float(payload["entry_price"]),
            current_price=float(payload["current_price"]),
            stop_price=float(payload["stop_price"]),
            quantity=float(payload.get("quantity", 1.0)),
            target_price=float(payload["target_price"]) if payload.get("target_price") is not None else None,
            bars_held=int(payload.get("bars_held", 0)),
            max_hold_bars=int(payload["max_hold_bars"]) if payload.get("max_hold_bars") is not None else None,
            regime_exposure_pct=(
                int(payload["regime_exposure_pct"]) if payload.get("regime_exposure_pct") is not None else None
            ),
            days_to_earnings=(
                int(payload["days_to_earnings"]) if payload.get("days_to_earnings") is not None else None
            ),
            trailing_ma=float(payload["trailing_ma"]) if payload.get("trailing_ma") is not None else None,
        )
    except (KeyError, TypeError, ValueError) as exc:
        abort(400, description=f"Invalid manage-position payload: {exc}")

    return jsonify({"status": "ok", "decision": res.to_dict()})


@skills_bp.route("", methods=["GET"])
def get_available_skills():
    """HTTP endpoint to list all discovered advisor `.agents/skills/*/SKILL.md` skills."""
    skills = list_skills()
    return jsonify({
        "status": "ok",
        "count": len(skills),
        "skills": [skill.to_summary_dict() for skill in skills],
    })


@skills_bp.route("/auth/status", methods=["GET"])
def get_skills_auth_status():
    """HTTP endpoint to inspect Gemini CLI and Google authentication readiness."""
    status = check_auth_status()
    return jsonify({
        "status": "ok",
        "auth": status.to_dict(),
    })


@skills_bp.route("/auth/login", methods=["POST"])
def initiate_skills_auth_login():
    """HTTP endpoint returning the sanctioned Google OAuth login command and instructions."""
    login_info = start_google_auth_login(interactive=False)
    if not login_info.get("cli_available"):
        abort(503, description=login_info.get("instructions", "Gemini CLI is unavailable."))

    return jsonify({
        "status": "ok",
        "login": login_info,
    })


@skills_bp.route("/analyze", methods=["POST"])
def analyze_with_skill():
    """HTTP endpoint to invoke a discovered skill via headless Gemini CLI.

    JSON Body Parameters:
    ---------------------
    - skill: str (required) — validated skill name from `.agents/skills/`
    - ticker: str (optional) — stock/asset ticker symbol
    - prompt: str (optional) — additional analysis instructions
    - model: str (optional) — Gemini model identifier (e.g. `auto`, `gemini-2.5-pro`)
    - timeout: int | float (optional) — execution timeout in seconds (1..600)
    - output_format: str (optional) — `json` (default) or `text`
    - approval_mode: str (optional) — `plan` (default), `default`, `auto_edit`, or `yolo`
    """
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        abort(400, description="Request body must be a JSON object.")

    skill_name = payload.get("skill")
    if not isinstance(skill_name, str) or not skill_name.strip():
        abort(400, description="'skill' is required and must be a non-empty string.")

    ticker = payload.get("ticker")
    if ticker is not None and not isinstance(ticker, str):
        abort(400, description="'ticker' must be a string.")

    prompt = payload.get("prompt")
    if prompt is not None and not isinstance(prompt, str):
        abort(400, description="'prompt' must be a string.")

    model = payload.get("model")
    if model is not None and not isinstance(model, str):
        abort(400, description="'model' must be a string.")

    output_format = payload.get("output_format", "json")
    if not isinstance(output_format, str):
        abort(400, description="'output_format' must be a string.")

    approval_mode = payload.get("approval_mode")
    if approval_mode is not None and not isinstance(approval_mode, str):
        abort(400, description="'approval_mode' must be a string.")

    timeout = payload.get("timeout")

    runner = GeminiSkillRunner()
    try:
        result = runner.run(
            skill_name=skill_name,
            ticker=ticker,
            prompt=prompt,
            model=model,
            timeout=timeout,
            output_format=output_format.strip(),
            approval_mode=approval_mode.strip() if approval_mode else None,
        )
    except (InvalidSkillNameError, ValueError) as exc:
        abort(400, description=str(exc))
    except SkillNotFoundError as exc:
        abort(404, description=str(exc))
    except GeminiAuthError as exc:
        abort(401, description=str(exc))
    except GeminiCLINotFoundError as exc:
        abort(503, description=str(exc))
    except GeminiTimeoutError as exc:
        abort(504, description=str(exc))
    except GeminiExecutionError as exc:
        abort(502, description=str(exc))

    return jsonify({
        "status": "ok",
        "analysis": result.to_dict(),
    })
