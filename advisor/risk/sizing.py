"""Fixed-fractional risk sizing and Kelly criterion (integrated from trading-size skill)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PositionSizeResult:
    """Calculated position size and binding constraint."""

    quantity: float
    notional: float
    risk_amount: float
    actual_risk_pct: float
    stop_distance: float
    stop_distance_pct: float
    binding_constraint: str  # "risk" | "max_position" | "cash"
    reward_risk_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _floor_to_lot(qty: float, lot_size: float, fractional: bool) -> float:
    if qty <= 0:
        return 0.0
    if not fractional:
        step = max(1, int(round(lot_size)))
        return float((int(qty) // step) * step)
    if lot_size <= 0:
        return round(qty, 8)
    return round(math.floor(qty / lot_size) * lot_size, 8)


def calculate_position_size(
    equity: float,
    entry: float,
    stop: float,
    risk_pct: float = 1.0,
    max_position_pct: float = 100.0,
    cash: float | None = None,
    fee_per_unit: float = 0.0,
    multiplier: float = 1.0,
    lot_size: float = 1.0,
    fractional: bool = False,
    target: float | None = None,
) -> PositionSizeResult:
    """
    Calculate fixed-fractional risk-based position size.

    Formula (from `trading-size`):
        qty = floor_to_lot(equity * (risk_pct / 100) / (|entry - stop| * multiplier + fee_per_unit))
    Capped by `max_position_pct` and available `cash`.
    """
    if equity <= 0:
        raise ValueError("equity must be positive.")
    if entry <= 0 or stop <= 0:
        raise ValueError("entry and stop must be positive.")
    if entry == stop:
        raise ValueError("entry and stop cannot be equal.")
    if risk_pct <= 0 or risk_pct > 100:
        raise ValueError("risk_pct must be in (0, 100].")
    if max_position_pct <= 0 or max_position_pct > 100:
        raise ValueError("max_position_pct must be in (0, 100].")
    if fee_per_unit < 0 or multiplier <= 0:
        raise ValueError("fee_per_unit must be >= 0 and multiplier > 0.")

    stop_dist = abs(entry - stop)
    risk_per_unit = stop_dist * multiplier + fee_per_unit
    risk_budget = equity * (risk_pct / 100.0)

    raw_qty_risk = risk_budget / risk_per_unit
    unit_notional = entry * multiplier + fee_per_unit
    max_pos_value = equity * (max_position_pct / 100.0)
    raw_qty_max_pos = max_pos_value / unit_notional
    available_cash = equity if cash is None else max(0.0, cash)
    raw_qty_cash = available_cash / unit_notional

    binding = "risk"
    raw_qty = raw_qty_risk
    if raw_qty_max_pos < raw_qty:
        raw_qty = raw_qty_max_pos
        binding = "max_position"
    if raw_qty_cash < raw_qty:
        raw_qty = raw_qty_cash
        binding = "cash"

    qty = _floor_to_lot(raw_qty, lot_size=lot_size, fractional=fractional)
    notional = qty * entry * multiplier
    actual_risk = qty * risk_per_unit
    actual_risk_pct = (actual_risk / equity) * 100.0 if equity > 0 else 0.0

    rr = None
    if target is not None:
        reward = abs(target - entry)
        rr = round(reward / stop_dist, 3)

    return PositionSizeResult(
        quantity=qty,
        notional=round(notional, 2),
        risk_amount=round(actual_risk, 2),
        actual_risk_pct=round(actual_risk_pct, 3),
        stop_distance=round(stop_dist, 4),
        stop_distance_pct=round((stop_dist / entry) * 100.0, 2),
        binding_constraint=binding,
        reward_risk_ratio=rr,
    )


def kelly_fraction(
    win_rate: float,
    payoff_ratio: float,
    cap_fraction: float = 0.25,
) -> dict[str, float]:
    """Compute full Kelly and conservative quarter-Kelly position risk fractions."""
    if not (0.0 <= win_rate <= 1.0):
        raise ValueError("win_rate must be between 0 and 1.")
    if payoff_ratio <= 0:
        raise ValueError("payoff_ratio must be positive.")

    full_kelly = win_rate - ((1.0 - win_rate) / payoff_ratio)
    full_kelly = max(0.0, full_kelly)
    quarter_kelly = min(full_kelly * 0.25, cap_fraction)
    return {
        "full_kelly_pct": round(full_kelly * 100.0, 2),
        "quarter_kelly_pct": round(quarter_kelly * 100.0, 2),
    }
