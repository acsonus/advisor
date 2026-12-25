"""Open position management engine (integrated from position-management & sepa-strategy skills)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PositionManagementResult:
    """Structured decision for managing an active open position."""

    symbol: str
    side: str
    status: str  # "hold_with_plan_intact" | "manage_actively" | "exit_or_reduce_decisively"
    action: str  # "hold" | "tighten_stop" | "trim" | "close"
    current_r: float
    unrealized_pnl_pct: float
    unrealized_pnl_amount: float
    suggested_stop: float
    suggested_trim_pct: int  # 0, 25, 50, 100
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_open_position(
    symbol: str,
    side: str,
    entry_price: float,
    current_price: float,
    stop_price: float,
    quantity: float = 1.0,
    target_price: float | None = None,
    bars_held: int = 0,
    max_hold_bars: int | None = None,
    regime_exposure_pct: int | None = None,
    days_to_earnings: int | None = None,
    trailing_ma: float | None = None,
    breakeven_trigger_pct: float = 8.0,
    trim_trigger_pct: float = 15.0,
    breakeven_r: float = 1.5,
    trim_r: float = 2.0,
) -> PositionManagementResult:
    """
    Evaluate an open position against its original plan, SEPA 3-phase trailing rules,
    market regime, and upcoming earnings risk.

    Iron rule: suggested_stop only tightens in the favorable direction — never widens risk.
    """
    side_norm = side.strip().lower()
    if side_norm not in ("long", "buy", "short", "sell"):
        raise ValueError("side must be 'long'/'buy' or 'short'/'sell'.")
    is_long = side_norm in ("long", "buy")

    if entry_price <= 0 or current_price <= 0 or stop_price <= 0 or quantity <= 0:
        raise ValueError("entry_price, current_price, stop_price, and quantity must be positive.")

    risk_per_share = (entry_price - stop_price) if is_long else (stop_price - entry_price)
    if risk_per_share <= 0:
        raise ValueError("stop_price must be below entry_price for long or above entry_price for short.")

    price_diff = (current_price - entry_price) if is_long else (entry_price - current_price)
    pnl_pct = (price_diff / entry_price) * 100.0
    pnl_amount = price_diff * quantity
    current_r = price_diff / risk_per_share

    reasons: list[str] = []
    warnings: list[str] = []
    suggested_stop = stop_price

    def _tighten(candidate: float) -> float:
        if is_long:
            return max(suggested_stop, min(candidate, current_price))
        return min(suggested_stop, max(candidate, current_price))

    # 1. Hard stop breached
    stop_hit = (current_price <= stop_price) if is_long else (current_price >= stop_price)
    if stop_hit:
        reasons.append(f"Stop level ({stop_price}) breached at {current_price}.")
        return PositionManagementResult(
            symbol=symbol.upper(),
            side="long" if is_long else "short",
            status="exit_or_reduce_decisively",
            action="close",
            current_r=round(current_r, 2),
            unrealized_pnl_pct=round(pnl_pct, 2),
            unrealized_pnl_amount=round(pnl_amount, 2),
            suggested_stop=round(stop_price, 4),
            suggested_trim_pct=100,
            reasons=reasons,
            warnings=warnings,
        )

    # 2. Max holding duration exceeded
    if max_hold_bars is not None and bars_held >= max_hold_bars:
        reasons.append(f"Held {bars_held} bars (>= max_hold_bars={max_hold_bars}).")
        return PositionManagementResult(
            symbol=symbol.upper(),
            side="long" if is_long else "short",
            status="exit_or_reduce_decisively",
            action="close",
            current_r=round(current_r, 2),
            unrealized_pnl_pct=round(pnl_pct, 2),
            unrealized_pnl_amount=round(pnl_amount, 2),
            suggested_stop=round(stop_price, 4),
            suggested_trim_pct=100,
            reasons=reasons,
            warnings=warnings,
        )

    # 3. Trailing MA exit check once in Phase 3 profit zone
    in_phase3 = (pnl_pct >= trim_trigger_pct) or (current_r >= trim_r)
    in_phase2 = (pnl_pct >= breakeven_trigger_pct) or (current_r >= breakeven_r)

    if trailing_ma is not None and in_phase3:
        ma_broken = (current_price < trailing_ma) if is_long else (current_price > trailing_ma)
        if ma_broken:
            reasons.append(f"Price ({current_price}) broke trailing MA ({trailing_ma}) after Phase-3 advance.")
            return PositionManagementResult(
                symbol=symbol.upper(),
                side="long" if is_long else "short",
                status="exit_or_reduce_decisively",
                action="close",
                current_r=round(current_r, 2),
                unrealized_pnl_pct=round(pnl_pct, 2),
                unrealized_pnl_amount=round(pnl_amount, 2),
                suggested_stop=round(_tighten(entry_price), 4),
                suggested_trim_pct=100,
                reasons=reasons,
                warnings=warnings,
            )

    # 4. Target reached
    if target_price is not None:
        target_hit = (current_price >= target_price) if is_long else (current_price <= target_price)
        if target_hit:
            suggested_stop = _tighten(entry_price)
            reasons.append(f"Target price ({target_price}) reached at {current_price}; lock in gains.")
            return PositionManagementResult(
                symbol=symbol.upper(),
                side="long" if is_long else "short",
                status="manage_actively",
                action="trim",
                current_r=round(current_r, 2),
                unrealized_pnl_pct=round(pnl_pct, 2),
                unrealized_pnl_amount=round(pnl_amount, 2),
                suggested_stop=round(suggested_stop, 4),
                suggested_trim_pct=50,
                reasons=reasons,
                warnings=warnings,
            )

    # 5. Earnings proximity check
    if days_to_earnings is not None and days_to_earnings <= 5:
        if current_r < 1.0:
            reasons.append(
                f"Earnings in {days_to_earnings} day(s) with insufficient profit cushion ({current_r:.2f}R < 1.0R)."
            )
            return PositionManagementResult(
                symbol=symbol.upper(),
                side="long" if is_long else "short",
                status="exit_or_reduce_decisively",
                action="close",
                current_r=round(current_r, 2),
                unrealized_pnl_pct=round(pnl_pct, 2),
                unrealized_pnl_amount=round(pnl_amount, 2),
                suggested_stop=round(suggested_stop, 4),
                suggested_trim_pct=100,
                reasons=reasons,
                warnings=warnings,
            )
        suggested_stop = _tighten(entry_price)
        reasons.append(
            f"Earnings in {days_to_earnings} day(s): trim 50% and move stop to breakeven ({suggested_stop:.2f})."
        )
        return PositionManagementResult(
            symbol=symbol.upper(),
            side="long" if is_long else "short",
            status="manage_actively",
            action="trim",
            current_r=round(current_r, 2),
            unrealized_pnl_pct=round(pnl_pct, 2),
            unrealized_pnl_amount=round(pnl_amount, 2),
            suggested_stop=round(suggested_stop, 4),
            suggested_trim_pct=50,
            reasons=reasons,
            warnings=warnings,
        )

    # 6. Risk-off market regime check
    if regime_exposure_pct is not None and regime_exposure_pct <= 0:
        if pnl_pct < 0:
            reasons.append("Market regime is risk-off (0% exposure) while position is underwater.")
            return PositionManagementResult(
                symbol=symbol.upper(),
                side="long" if is_long else "short",
                status="exit_or_reduce_decisively",
                action="close",
                current_r=round(current_r, 2),
                unrealized_pnl_pct=round(pnl_pct, 2),
                unrealized_pnl_amount=round(pnl_amount, 2),
                suggested_stop=round(suggested_stop, 4),
                suggested_trim_pct=100,
                reasons=reasons,
                warnings=warnings,
            )
        suggested_stop = _tighten(entry_price)
        warnings.append("Market regime is risk-off (0% exposure); protect open profit.")
        reasons.append(f"Tighten stop to breakeven ({suggested_stop:.2f}) and consider trimming 50%.")
        return PositionManagementResult(
            symbol=symbol.upper(),
            side="long" if is_long else "short",
            status="manage_actively",
            action="trim",
            current_r=round(current_r, 2),
            unrealized_pnl_pct=round(pnl_pct, 2),
            unrealized_pnl_amount=round(pnl_amount, 2),
            suggested_stop=round(suggested_stop, 4),
            suggested_trim_pct=50,
            reasons=reasons,
            warnings=warnings,
        )

    # 7. SEPA Phase 3: Strong winner -> trim 25% & trail stop along MA or breakeven
    if in_phase3:
        trail_candidate = trailing_ma if trailing_ma is not None else entry_price
        suggested_stop = _tighten(max(entry_price, trail_candidate) if is_long else min(entry_price, trail_candidate))
        reasons.append(
            f"Phase-3 gain ({pnl_pct:+.2f}%, {current_r:+.2f}R): trim 25% and trail stop to {suggested_stop:.2f}."
        )
        return PositionManagementResult(
            symbol=symbol.upper(),
            side="long" if is_long else "short",
            status="manage_actively",
            action="trim",
            current_r=round(current_r, 2),
            unrealized_pnl_pct=round(pnl_pct, 2),
            unrealized_pnl_amount=round(pnl_amount, 2),
            suggested_stop=round(suggested_stop, 4),
            suggested_trim_pct=25,
            reasons=reasons,
            warnings=warnings,
        )

    # 8. SEPA Phase 2: Move stop to breakeven
    if in_phase2:
        new_stop = _tighten(entry_price)
        if new_stop != stop_price:
            reasons.append(
                f"Phase-2 gain ({pnl_pct:+.2f}%, {current_r:+.2f}R): tighten stop to breakeven ({new_stop:.2f})."
            )
            return PositionManagementResult(
                symbol=symbol.upper(),
                side="long" if is_long else "short",
                status="manage_actively",
                action="tighten_stop",
                current_r=round(current_r, 2),
                unrealized_pnl_pct=round(pnl_pct, 2),
                unrealized_pnl_amount=round(pnl_amount, 2),
                suggested_stop=round(new_stop, 4),
                suggested_trim_pct=0,
                reasons=reasons,
                warnings=warnings,
            )

    # 9. Phase 1: Plan intact
    if days_to_earnings is not None and days_to_earnings <= 14:
        warnings.append(f"Upcoming earnings in {days_to_earnings} days; monitor closely.")
    reasons.append("Position within original plan; keep current stop and hold.")
    return PositionManagementResult(
        symbol=symbol.upper(),
        side="long" if is_long else "short",
        status="hold_with_plan_intact",
        action="hold",
        current_r=round(current_r, 2),
        unrealized_pnl_pct=round(pnl_pct, 2),
        unrealized_pnl_amount=round(pnl_amount, 2),
        suggested_stop=round(stop_price, 4),
        suggested_trim_pct=0,
        reasons=reasons,
        warnings=warnings,
    )
