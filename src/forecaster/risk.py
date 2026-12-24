"""Account-level risk: what is already at stake, what has been lost, and when to stop."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from forecaster.contracts import taker_fee
from forecaster.ledger import OPEN, Ledger, Record


@dataclass(frozen=True)
class AccountLimits:
    """Fractions of bankroll, except max_orders_per_run."""

    max_open_exposure: float = 0.30
    max_daily_loss: float = 0.05
    max_drawdown: float = 0.20
    max_orders_per_run: int = 300


def at_risk(order: Record, fee_rate: float) -> float:
    """The most this order can lose: what was paid, plus what an open remainder could cost."""
    spent: float = order["cost"] + order["fees"]
    if order["status"] in OPEN:
        unit = order["limit"] + taker_fee(order["limit"], fee_rate)
        spent += (order["count"] - order["filled"]) * unit
    return spent


@dataclass(frozen=True)
class Account:
    exposure: float  # dollars at risk in unsettled orders
    realised: float  # profit and loss since the start
    today: float  # profit and loss settled on this UTC day
    drawdown: float  # dollars below the highest realised profit so far


def account(ledger: Ledger, fee_rate: float, now: datetime) -> Account:
    total = peak = today = 0.0
    for payout in ledger.of("payout"):
        total += payout["pnl"]
        peak = max(peak, total)
        if datetime.fromisoformat(payout["time"]).date() == now.date():
            today += payout["pnl"]
    exposure = sum(at_risk(o, fee_rate) for o in ledger.unsettled())
    return Account(exposure, total, today, peak - total)


def breach(state: Account, limits: AccountLimits, bankroll: float) -> tuple[str, bool] | None:
    """The reason to stop trading and whether it needs a person, or None."""
    if state.drawdown >= limits.max_drawdown * bankroll:
        return f"drawdown of ${state.drawdown:.2f} reached the limit", True
    if -state.today >= limits.max_daily_loss * bankroll:
        return f"loss of ${-state.today:.2f} today reached the limit", False
    return None
