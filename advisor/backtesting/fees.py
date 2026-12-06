"""Broker fee schedules and Just2Trade (MT5 Global / MMA) tariff presets.

Tariff figures are sourced from Just2Trade (`https://j2t.com/ru/about/fees/`):
- MT5 Global US Stocks & ETFs (NYSE/NASDAQ): $0.006/share, min $1.50/side,
  optional pass-throughs: NSCC clearing $0.00034/share (min $0.25/side) and
  SEC sell fee 0.00278% (0.278 bps, min $0.01/sell).
- EU Stocks (XETRA & Euronext, Standard MMA/MT5): 0.5% (50 bps) + €30.00/side.
- EU Stocks (Tradegate / Xetra Alt German Route): 0.14% (14 bps) of trade value,
  no flat €30 surcharge.
- MT5 Global Forex: $2.00/lot per side (conservative $4.00 RT per 100k lot = 0.2 bps/side);
  raw spread (~0.2 pip ≈ 0.1 bps/side) can be modeled via `slippage_bps`.
- MT5 Global Crypto CFDs: modeled at 15 bps/side (0.30% RT) representing the
  midpoint of J2T's variable spread + commission range (0.1%–0.5% RT).
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class FeeSchedule:
    """Composable per-side transaction fee schedule.

    Computes one-way brokerage commission as:
        base = notional * (fee_bps / 10_000) + abs(shares) * per_share_fee + fixed_fee
        broker_fee = max(base, min_commission)
        if max_commission is not None:
            broker_fee = min(broker_fee, max_commission)

    Optional pass-through clearing and sell-side regulatory fees (e.g. NSCC & SEC)
    are added on top of the broker commission.
    """

    name: str = "custom"
    fee_bps: float = 0.0
    per_share_fee: float = 0.0
    fixed_fee: float = 0.0
    min_commission: float = 0.0
    max_commission: float | None = None
    clearing_per_share: float = 0.0
    min_clearing_fee: float = 0.0
    sell_fee_bps: float = 0.0
    min_sell_fee: float = 0.0
    currency: str = "USD"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate that all fee parameters are non-negative and consistent."""
        if self.fee_bps < 0:
            raise ValueError("fee_bps must be non-negative")
        if self.per_share_fee < 0:
            raise ValueError("per_share_fee must be non-negative")
        if self.fixed_fee < 0:
            raise ValueError("fixed_fee must be non-negative")
        if self.min_commission < 0:
            raise ValueError("min_commission must be non-negative")
        if self.max_commission is not None:
            if self.max_commission < 0:
                raise ValueError("max_commission must be non-negative when provided")
            if self.max_commission < self.min_commission:
                raise ValueError("max_commission must be >= min_commission")
        if self.clearing_per_share < 0:
            raise ValueError("clearing_per_share must be non-negative")
        if self.min_clearing_fee < 0:
            raise ValueError("min_clearing_fee must be non-negative")
        if self.sell_fee_bps < 0:
            raise ValueError("sell_fee_bps must be non-negative")
        if self.min_sell_fee < 0:
            raise ValueError("min_sell_fee must be non-negative")

    def calc_commission(self, shares: float, price: float, side: str = "buy") -> float:
        """Calculate one-way commission in schedule currency for an execution leg.

        Parameters
        ----------
        shares : float
            Number of shares / units traded. Returns 0.0 if <= 0.
        price : float
            Execution price per share / unit. Returns 0.0 if <= 0.
        side : str, default "buy"
            Order side ("buy" or "sell"). Sell-side regulatory fees (e.g. SEC)
            apply only when `side.lower() == "sell"`.

        Returns
        -------
        float
            Total commission for this leg in currency units.
        """
        qty = abs(float(shares))
        px = float(price)
        if qty <= 0.0 or px <= 0.0:
            return 0.0

        notional = qty * px
        base = (
            notional * (self.fee_bps / 10_000.0)
            + qty * self.per_share_fee
            + self.fixed_fee
        )
        commission = max(base, self.min_commission)
        if self.max_commission is not None:
            commission = min(commission, self.max_commission)

        if self.clearing_per_share > 0.0 or self.min_clearing_fee > 0.0:
            commission += max(qty * self.clearing_per_share, self.min_clearing_fee)

        if side.lower() == "sell" and (self.sell_fee_bps > 0.0 or self.min_sell_fee > 0.0):
            commission += max(notional * (self.sell_fee_bps / 10_000.0), self.min_sell_fee)

        return float(commission)

    def effective_fee_rate(self, shares: float, price: float, side: str = "buy") -> float:
        """Return commission as a fraction of trade notional (0.0 if notional <= 0)."""
        notional = abs(float(shares)) * float(price)
        if notional <= 0.0:
            return 0.0
        return self.calc_commission(shares, price, side=side) / notional

    def round_trip_commission(self, shares: float, buy_price: float, sell_price: float | None = None) -> float:
        """Calculate total round-trip (buy + sell) commission."""
        exit_px = buy_price if sell_price is None else sell_price
        return self.calc_commission(shares, buy_price, side="buy") + self.calc_commission(
            shares, exit_px, side="sell"
        )

    def with_overrides(self, **kwargs) -> FeeSchedule:
        """Return a copy of this schedule with specified fields replaced."""
        return replace(self, **kwargs)


def flat_bps(fee_bps: float = 0.0, currency: str = "USD") -> FeeSchedule:
    """Create a pure percentage (basis-points) fee schedule matching legacy `fee_bps`."""
    return FeeSchedule(name="flat_bps", fee_bps=fee_bps, currency=currency)


def j2t_us_stocks(include_passthrough: bool = True) -> FeeSchedule:
    """Just2Trade MT5 Global US Stocks & ETFs (NYSE/NASDAQ).

    - Broker commission: $0.006/share, minimum $1.50/side ($3.00 RT).
    - Pass-throughs (enabled by default):
      - NSCC clearing: $0.00034/share, minimum $0.25/side.
      - SEC fee: 0.00278% (0.278 bps) on sells, minimum $0.01/sell.
    """
    return FeeSchedule(
        name="j2t_us_stocks" if include_passthrough else "j2t_us_stocks_broker_only",
        per_share_fee=0.006,
        min_commission=1.50,
        clearing_per_share=0.00034 if include_passthrough else 0.0,
        min_clearing_fee=0.25 if include_passthrough else 0.0,
        sell_fee_bps=0.278 if include_passthrough else 0.0,
        min_sell_fee=0.01 if include_passthrough else 0.0,
        currency="USD",
    )


def j2t_eu_stocks() -> FeeSchedule:
    """Just2Trade EU Stocks (XETRA & Euronext, Standard MMA / MT5 Global).

    - 0.5% (50 bps) of trade value + €30.00 fixed surcharge per side (€60 RT + 1.0%).
    """
    return FeeSchedule(
        name="j2t_eu_stocks",
        fee_bps=50.0,
        fixed_fee=30.0,
        currency="EUR",
    )


def j2t_eu_tradegate() -> FeeSchedule:
    """Just2Trade EU Stocks — Tradegate / Xetra alternative German route.

    - 0.14% (14 bps) of trade value per side (0.28% RT), no €30 flat surcharge.
    """
    return FeeSchedule(
        name="j2t_eu_tradegate",
        fee_bps=14.0,
        currency="EUR",
    )


def j2t_forex(conservative: bool = True) -> FeeSchedule:
    """Just2Trade MT5 Global Forex.

    - Conservative ($2.00/lot per side = $4.00 RT per 100k lot): 0.2 bps/side.
    - Standard ($2.00/lot RT = $1.00/lot per side): 0.1 bps/side.
    - Raw spread (~0.2 pip ≈ 0.1 bps/side) should be passed via `slippage_bps`.
    """
    return FeeSchedule(
        name="j2t_forex" if conservative else "j2t_forex_standard",
        fee_bps=0.2 if conservative else 0.1,
        currency="USD",
    )


def j2t_crypto() -> FeeSchedule:
    """Just2Trade MT5 Global Crypto CFDs (e.g. BTCUSD, ETHUSD).

    - Modeled at 15 bps/side (0.30% RT), midpoint of J2T's 0.1%–0.5% RT
      variable spread + commission range.
    """
    return FeeSchedule(
        name="j2t_crypto",
        fee_bps=15.0,
        currency="USD",
    )


FEE_PRESETS: dict[str, FeeSchedule] = {
    "zero": flat_bps(0.0),
    "flat_bps": flat_bps(0.0),
    "j2t_us_stocks": j2t_us_stocks(include_passthrough=True),
    "j2t_us_stocks_broker_only": j2t_us_stocks(include_passthrough=False),
    "j2t_eu_stocks": j2t_eu_stocks(),
    "j2t_eu_tradegate": j2t_eu_tradegate(),
    "j2t_forex": j2t_forex(conservative=True),
    "j2t_forex_standard": j2t_forex(conservative=False),
    "j2t_crypto": j2t_crypto(),
}


def get_fee_schedule(name: str, **overrides) -> FeeSchedule:
    """Look up a named fee preset, optionally overriding fields.

    Parameters
    ----------
    name : str
        Preset key in `FEE_PRESETS` (case-insensitive).
    **overrides
        Optional `FeeSchedule` field overrides (e.g. `fee_bps=5.0`).

    Raises
    ------
    ValueError
        If `name` is not a recognized preset.
    """
    key = name.strip().lower()
    if key not in FEE_PRESETS:
        available = ", ".join(sorted(FEE_PRESETS.keys()))
        raise ValueError(f"Unknown fee schedule preset '{name}'. Available presets: {available}")
    schedule = FEE_PRESETS[key]
    return schedule.with_overrides(**overrides) if overrides else schedule
