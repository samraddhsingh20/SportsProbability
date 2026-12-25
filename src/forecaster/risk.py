"""Account-level risk: what is already at stake, what has been lost, and when to stop."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from forecaster.contracts import PAYOFFS, fee
from forecaster.goals import Array
from forecaster.ledger import OPEN, Ledger, Record

# Every contract pays the same on many scorelines. These are the distinct cases that remain,
# as {contract: payoff of YES in each case}.
_CASES = np.unique(np.array([mask.ravel() for mask in PAYOFFS.values()], dtype=np.float64), axis=1)
_PAYS_YES = dict(zip(PAYOFFS, _CASES, strict=True))


@dataclass(frozen=True)
class AccountLimits:
    """Fractions of bankroll, except max_orders_per_run."""

    max_open_exposure: float = 0.30  # sum over matches of the worst case in each
    max_collateral: float = 0.80  # cash tied up, which offsetting positions don't reduce
    max_daily_loss: float = 0.05
    max_drawdown: float = 0.20
    max_orders_per_run: int = 300


def at_risk(order: Record, fee_rate: float) -> float:
    """The most this order can lose: what was paid, plus what an open remainder could cost."""
    spent: float = order["cost"] + order["fees"]
    if order["status"] in OPEN:
        unit = order["limit"] + fee(order["limit"], fee_rate)
        spent += (order["count"] - order["filled"]) * unit
    return spent


def pays(contract: str, side: str) -> Array:
    """Dollars per contract in each distinct case."""
    yes: Array = _PAYS_YES[contract]
    no: Array = 1.0 - yes
    return yes if side == "yes" else no


class Exposure:
    """The most that open orders and positions can lose, match by match.

    Orders in one match are bets on one score, so adding up their costs is wrong both ways: YES
    and NO on the same contract can't both lose, while "home wins" and "away doesn't win" lose
    together. This walks through the scorelines instead. In each one, everything filled is
    settled and every resting order is assumed to fill if that hurts.
    """

    def __init__(self, orders: Iterable[Record], fee_rate: float) -> None:
        self._fee_rate = fee_rate
        self._loss: dict[str, Array] = {}
        self.collateral = 0.0
        self.total = 0.0
        for order in orders:
            self.add(order)

    def match(self, event_id: str) -> float:
        loss = self._loss.get(event_id)
        return 0.0 if loss is None else max(0.0, float(loss.max()))

    def add(self, order: Record) -> None:
        event_id, payoff = order["event_id"], pays(order["contract"], order["side"])
        loss = order["cost"] + order["fees"] - order["filled"] * payoff
        if order["status"] in OPEN:
            unit = order["limit"] + fee(order["limit"], self._fee_rate)
            loss = loss + (order["count"] - order["filled"]) * np.maximum(unit - payoff, 0.0)
        before = self.match(event_id)
        self._loss[event_id] = self._loss.get(event_id, 0.0) + loss
        self.total += self.match(event_id) - before
        self.collateral += at_risk(order, self._fee_rate)

    def room(
        self, event_id: str, contract: str, side: str, unit: float, per_match: float, total: float
    ) -> float:
        """How many contracts at all-in cost ``unit`` fit under both limits, in dollars."""
        cap = min(per_match, self.match(event_id) + total - self.total)
        loses = pays(contract, side) == 0.0
        loss = self._loss.get(event_id)
        worst = 0.0 if loss is None else float(loss[loses].max())
        return max(0.0, (cap - worst) / unit)


@dataclass(frozen=True)
class Account:
    exposure: float  # worst-case loss in dollars, summed over matches
    realised: float  # profit and loss since the start
    today: float  # profit and loss settled on this UTC day
    drawdown: float  # dollars below the highest realised profit so far


def account(ledger: Ledger, fee_rate: float, now: datetime) -> Account:
    exposure = Exposure(ledger.unsettled(), fee_rate).total
    today = ledger.earned_on(now.date())
    return Account(exposure, ledger.realised, today, ledger.peak - ledger.realised)


def breach(state: Account, limits: AccountLimits, bankroll: float) -> tuple[str, bool] | None:
    """The reason to stop trading and whether it needs a person, or None."""
    if state.drawdown >= limits.max_drawdown * bankroll:
        return f"drawdown of ${state.drawdown:.2f} reached the limit", True
    if -state.today >= limits.max_daily_loss * bankroll:
        return f"loss of ${-state.today:.2f} today reached the limit", False
    return None
