"""Mechanical pre-trade risk gate (integrated from trading-risk / pre-trade-check skills)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RiskLimits:
    """Configurable mechanical risk limits for pre-trade gating."""

    risk_per_trade_pct: float = 1.0
    min_reward_risk: float = 2.0
    max_position_pct: float = 25.0
    max_open_risk_pct: float = 6.0
    max_open_positions: int = 6
    max_daily_loss_pct: float = 3.0
    max_consecutive_losses: int = 3
    max_drawdown_pct: float = 15.0


@dataclass(frozen=True)
class RiskCheckItem:
    """Single rule evaluation in the pre-trade risk gate."""

    name: str
    passed: bool
    severity: str  # "pass" | "warning" | "fail"
    detail: str


@dataclass(frozen=True)
class RiskGateResult:
    """Aggregate pre-trade risk gate decision."""

    status: str  # "PASS" | "PASS_WITH_WARNINGS" | "FAIL"
    approved: bool
    symbol: str
    side: str
    risk_pct: float
    position_pct: float
    reward_risk: float | None
    checks: list[RiskCheckItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "approved": self.approved,
            "symbol": self.symbol,
            "side": self.side,
            "risk_pct": self.risk_pct,
            "position_pct": self.position_pct,
            "reward_risk": self.reward_risk,
            "checks": [asdict(c) for c in self.checks],
        }


def check_risk_gate(
    symbol: str,
    side: str,
    entry: float,
    stop: float,
    quantity: float,
    equity: float,
    target: float | None = None,
    limits: RiskLimits | None = None,
    open_risk_pct: float = 0.0,
    open_positions: int = 0,
    daily_loss_pct: float = 0.0,
    consecutive_losses: int = 0,
    current_drawdown_pct: float = 0.0,
    kill_switch_active: bool = False,
    existing_symbols: list[str] | None = None,
) -> RiskGateResult:
    """
    Evaluate a proposed order against mechanical risk rules before execution.

    Returns `PASS`, `PASS_WITH_WARNINGS`, or `FAIL` with per-rule diagnostics.
    """
    lim = limits or RiskLimits()
    side_norm = side.strip().lower()
    if side_norm not in ("long", "buy", "short", "sell"):
        raise ValueError("side must be 'long'/'buy' or 'short'/'sell'.")
    is_long = side_norm in ("long", "buy")
    if equity <= 0 or entry <= 0 or quantity <= 0:
        raise ValueError("equity, entry, and quantity must be positive.")

    checks: list[RiskCheckItem] = []

    # 1. Kill switch
    checks.append(
        RiskCheckItem(
            name="kill_switch_off",
            passed=not kill_switch_active,
            severity="pass" if not kill_switch_active else "fail",
            detail="Kill switch inactive" if not kill_switch_active else "Kill switch is active",
        )
    )

    # 2. Stop placement
    stop_ok = (stop < entry) if is_long else (stop > entry)
    checks.append(
        RiskCheckItem(
            name="stop_defined",
            passed=stop_ok,
            severity="pass" if stop_ok else "fail",
            detail=f"Stop {stop} valid for {side_norm} @ {entry}" if stop_ok else f"Stop {stop} on wrong side of {entry}",
        )
    )

    stop_dist = abs(entry - stop)
    risk_amount = quantity * stop_dist
    risk_pct = (risk_amount / equity) * 100.0
    notional = quantity * entry
    position_pct = (notional / equity) * 100.0

    # 3. Risk per trade
    r_ok = risk_pct <= lim.risk_per_trade_pct
    checks.append(
        RiskCheckItem(
            name="risk_per_trade",
            passed=r_ok,
            severity="pass" if r_ok else "fail",
            detail=f"{risk_pct:.2f}% <= {lim.risk_per_trade_pct:.2f}%",
        )
    )

    # 4. Reward / Risk
    rr: float | None = None
    if target is not None and stop_dist > 0:
        reward = (target - entry) if is_long else (entry - target)
        rr = round(reward / stop_dist, 2)
        rr_ok = rr >= lim.min_reward_risk
        checks.append(
            RiskCheckItem(
                name="reward_risk",
                passed=rr_ok,
                severity="pass" if rr_ok else "fail",
                detail=f"R:R {rr:.2f} vs min {lim.min_reward_risk:.2f}",
            )
        )
    else:
        checks.append(
            RiskCheckItem(
                name="reward_risk",
                passed=True,
                severity="warning",
                detail="No target specified; R:R unverified",
            )
        )

    # 5. Position size cap
    pos_ok = position_pct <= lim.max_position_pct
    checks.append(
        RiskCheckItem(
            name="position_size",
            passed=pos_ok,
            severity="pass" if pos_ok else "fail",
            detail=f"{position_pct:.2f}% <= {lim.max_position_pct:.2f}%",
        )
    )

    # 6. Portfolio heat
    total_heat = open_risk_pct + risk_pct
    heat_ok = total_heat <= lim.max_open_risk_pct
    checks.append(
        RiskCheckItem(
            name="portfolio_heat",
            passed=heat_ok,
            severity="pass" if heat_ok else "fail",
            detail=f"{total_heat:.2f}% <= {lim.max_open_risk_pct:.2f}%",
        )
    )

    # 7. Max open positions
    cnt_ok = open_positions < lim.max_open_positions
    checks.append(
        RiskCheckItem(
            name="max_positions",
            passed=cnt_ok,
            severity="pass" if cnt_ok else "fail",
            detail=f"{open_positions} < {lim.max_open_positions}",
        )
    )

    # 8. Daily loss limit
    daily_ok = abs(daily_loss_pct) < lim.max_daily_loss_pct
    checks.append(
        RiskCheckItem(
            name="daily_loss_limit",
            passed=daily_ok,
            severity="pass" if daily_ok else "fail",
            detail=f"{abs(daily_loss_pct):.2f}% < {lim.max_daily_loss_pct:.2f}%",
        )
    )

    # 9. Losing streak
    streak_ok = consecutive_losses < lim.max_consecutive_losses
    checks.append(
        RiskCheckItem(
            name="loss_streak",
            passed=streak_ok,
            severity="pass" if streak_ok else "fail",
            detail=f"{consecutive_losses} < {lim.max_consecutive_losses}",
        )
    )

    # 10. Drawdown circuit breaker
    dd_ok = abs(current_drawdown_pct) < lim.max_drawdown_pct
    checks.append(
        RiskCheckItem(
            name="max_drawdown",
            passed=dd_ok,
            severity="pass" if dd_ok else "fail",
            detail=f"{abs(current_drawdown_pct):.2f}% < {lim.max_drawdown_pct:.2f}%",
        )
    )

    # 11. Duplicate symbol warning
    if existing_symbols and symbol.upper() in {s.upper() for s in existing_symbols}:
        checks.append(
            RiskCheckItem(
                name="no_duplicate",
                passed=True,
                severity="warning",
                detail=f"{symbol.upper()} is already held in open positions",
            )
        )

    has_fail = any(c.severity == "fail" for c in checks)
    has_warn = any(c.severity == "warning" for c in checks)
    status = "FAIL" if has_fail else ("PASS_WITH_WARNINGS" if has_warn else "PASS")

    return RiskGateResult(
        status=status,
        approved=not has_fail,
        symbol=symbol.upper(),
        side="long" if is_long else "short",
        risk_pct=round(risk_pct, 3),
        position_pct=round(position_pct, 2),
        reward_risk=rr,
        checks=checks,
    )
