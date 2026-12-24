"""One stateless pass: reconcile, settle, forecast, trade, record. Then exit.

All memory lives in the ledger, so the process can run on a machine that is thrown away
afterwards. The replay (replay.py) drives this same class over recorded exchange trades.
"""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

import numpy as np

from forecaster.calibrate import Calibration, CalibrationError, calibrate
from forecaster.contracts import (
    RiskLimits,
    best_limit,
    edge,
    fair_values,
    settles_yes,
    stake_fraction,
    taker_fee,
)
from forecaster.devig import power
from forecaster.goals import goal_volatility
from forecaster.ledger import OPEN, Ledger, Record
from forecaster.odds_api import ApiError, Event
from forecaster.risk import AccountLimits, account, at_risk, breach
from forecaster.venues import REFERENCE_BOOKS, Order, Quote, Rejected, Report, Venue

log = logging.getLogger("forecaster")
MIN_CONSENSUS_BOOKS = 3
CLOSE_BEFORE_KICKOFF = timedelta(minutes=5)  # no order may rest into play
SETTLE_AFTER = timedelta(hours=2)
_CENT = 0.0101  # tolerated rounding difference per order


class OddsSource(Protocol):
    quota_remaining: str | None

    def events(self, sport: str) -> list[Event]: ...

    def final_scores(self, sport: str) -> Mapping[str, tuple[int, int]]: ...


@dataclass(frozen=True)
class Settings:
    sports: tuple[str, ...] = ("soccer_epl", "soccer_spain_la_liga", "soccer_italy_serie_a")
    bankroll: float = 10_000.0
    horizon: timedelta = timedelta(hours=48)
    max_quote_age: timedelta = timedelta(minutes=30)
    order_lifetime: timedelta = timedelta(hours=24)
    limits: RiskLimits = RiskLimits()
    account: AccountLimits = AccountLimits()


@dataclass(frozen=True)
class Reference:
    source: str
    p_1x2: tuple[float, float, float]
    line: float
    p_under: float


def reference_probabilities(event: Event, now: datetime, max_age: timedelta) -> Reference | None:
    """Margin-free probabilities from a sharp book, or the median of three or more others."""
    books = {}
    for key, book in event.books.items():
        line = next((x for x in (2.5, 3.5) if x in book.totals), None)
        if book.h2h and line and now - book.updated <= max_age:
            over, under = book.totals[line]
            books[key] = (power(book.h2h), line, float(power((over, under))[1]))
    for key in REFERENCE_BOOKS:
        if key in books:
            p, line, p_under = books[key]
            return Reference(key, (float(p[0]), float(p[1]), float(p[2])), line, p_under)
    at_main_line = [(p, u) for p, line, u in books.values() if line == 2.5]
    if len(at_main_line) < MIN_CONSENSUS_BOOKS:
        return None
    median = np.median([p for p, _ in at_main_line], axis=0)
    median /= median.sum()
    p_under = float(np.median([u for _, u in at_main_line]))
    return Reference(
        "consensus", (float(median[0]), float(median[1]), float(median[2])), 2.5, p_under
    )


def forecast_record(event: Event, ref: Reference, fit: Calibration, now: datetime) -> Record:
    return {
        "kind": "forecast",
        "time": now.isoformat(),
        "event_id": event.id,
        "sport": event.sport,
        "commence": event.commence.isoformat(),
        "home": event.home,
        "away": event.away,
        "reference": ref.source,
        "lam": round(fit.model.lam, 6),
        "mu": round(fit.model.mu, 6),
        "rho": round(fit.model.rho, 6),
        "goal_volatility": round(goal_volatility(fit.grid), 6),
        "draw_residual": round(fit.draw_residual, 6),
        "refined": fit.refined,
        "fair": {name: round(value, 6) for name, value in fair_values(fit.grid).items()},
    }


class Pipeline:
    def __init__(
        self, odds: OddsSource, venue: Venue, ledger: Ledger, settings: Settings | None = None
    ) -> None:
        self.odds, self.venue, self.ledger = odds, venue, ledger
        self.settings = settings or Settings()
        self._spent_this_run = 0.0
        self._placed_this_run = 0

    # One pass

    def run(self, now: datetime | None = None, trading: bool = True) -> int:
        """Returns the number of things that went wrong, so that zero means a clean run."""
        now = now or datetime.now(UTC)
        self._spent_this_run, self._placed_this_run = 0.0, 0
        issues = self.reconcile(now)
        failures = len(issues)
        may_trade = trading and not issues and self._may_trade(now)
        if not may_trade:
            failures += self.cancel_all(now)
        for sport in self.settings.sports:
            try:
                events = self.odds.events(sport)
            except ApiError as error:
                log.error("%s", error)
                failures += 1
                continue
            for event in events:
                if not now < event.commence <= now + self.settings.horizon:
                    continue
                try:
                    failures += self._process(event, now, may_trade)
                except (ApiError, CalibrationError) as error:
                    log.error("%s v %s: %s", event.home, event.away, error)
                    failures += 1
        log.info("odds quota remaining: %s", self.odds.quota_remaining)
        self.ledger.append(
            {
                "kind": "run",
                "time": now.isoformat(),
                "venue": self.venue.name,
                "traded": may_trade,
                "orders": self._placed_this_run,
                "failures": failures,
                "issues": issues,
            }
        )
        return failures

    def _may_trade(self, now: datetime) -> bool:
        reason = self.ledger.halt_reason()
        if reason is None:
            state = account(self.ledger, self.venue.fee_rate, now)
            stop = breach(state, self.settings.account, self.settings.bankroll)
            if stop is not None:
                reason, needs_a_person = stop
                if needs_a_person:
                    self.ledger.set_halt(True, reason, now)
        if reason is not None:
            log.error("not trading: %s", reason)
            return False
        try:
            if self.venue.is_open():
                return True
            log.warning("not trading: the exchange is closed")
        except ApiError as error:
            log.error("not trading: %s", error)
        return False

    def _process(self, event: Event, now: datetime, trading: bool) -> int:
        ref = reference_probabilities(event, now, self.settings.max_quote_age)
        if ref is None:
            log.warning("%s v %s: no fresh reference price, skipped", event.home, event.away)
            return 0
        fit = calibrate(ref.p_1x2, ref.p_under, ref.line)
        record = forecast_record(event, ref, fit, now)
        self.ledger.append(record)
        log.info(
            "%s v %s: lam=%.2f mu=%.2f goal vol=%.2f (%s)",
            event.home, event.away, fit.model.lam, fit.model.mu, goal_volatility(fit.grid),
            ref.source,
        )  # fmt: skip
        # A median of bookmakers can't be used to trade against one of its own members.
        if trading and ref.source in REFERENCE_BOOKS and fit.refined:
            if self._withdraw(event.id, now):
                return 1
            return self._trade(event, record["fair"], now)
        return 0

    # Orders

    def _withdraw(self, event_id: str, now: datetime) -> bool:
        """Cancel the match's orders from earlier days, whose fair value is now out of date.
        Returns True if that went wrong, in which case nothing new may be ordered."""
        stale = [
            o
            for o in self.ledger.open_orders()
            if o["event_id"] == event_id
            and o["status"] == "resting"
            and datetime.fromisoformat(o["placed"]).date() < now.date()
        ]
        for order in stale:
            self.venue.cancel(order["venue_id"])
        return bool(stale and self.reconcile(now))

    def _trade(self, event: Event, fair: dict[str, float], now: datetime) -> int:
        failures = 0
        for quote in self._fresh(event, now):
            value = fair[quote.contract] if quote.side == "yes" else 1.0 - fair[quote.contract]
            limit = self._limit(value, quote)
            if limit is None:
                continue
            # One order per side of a contract per day. The id depends on nothing else, so a
            # rerun repeats it and can't double up, even if the first run's ledger was lost.
            key = f"{self.venue.name}:{event.id}:{quote.contract}:{quote.side}:{now.date()}"
            order_id = str(uuid.uuid5(uuid.NAMESPACE_URL, key))
            if order_id in self.ledger.orders:
                continue
            count = self._size(event.id, quote, value, limit, now)
            if count < 1:
                continue
            expires = None
            if self.venue.tick is not None:
                expires = min(
                    now + self.settings.order_lifetime, event.commence - CLOSE_BEFORE_KICKOFF
                )
                if expires <= now:
                    continue
            order = Order(order_id, quote.market, quote.contract, quote.side, limit, count, expires)
            failures += not self._place(event, order, value, quote, now)
        return failures

    def _limit(self, fair: float, quote: Quote) -> float | None:
        """The price to bid: the most that still leaves the minimum edge after the fee."""
        limits, fee_rate = self.settings.limits, self.venue.fee_rate
        if quote.ask is not None and edge(fair, quote.ask, fee_rate) > limits.max_edge:
            return None  # more likely a bad quote or stale news than a gift
        if self.venue.tick is None:
            wanted = quote.ask is not None and edge(fair, quote.ask, fee_rate) >= limits.min_edge
            return quote.ask if wanted else None
        return best_limit(fair, fee_rate, limits.min_edge, self.venue.tick)

    def _size(self, event_id: str, quote: Quote, fair: float, limit: float, now: datetime) -> int:
        bankroll, fee_rate = self.settings.bankroll, self.venue.fee_rate
        if self._placed_this_run >= self.settings.account.max_orders_per_run:
            return 0
        unsettled = self.ledger.unsettled()
        in_match = [o for o in unsettled if o["event_id"] == event_id]
        in_contract = [
            o for o in in_match if (o["contract"], o["side"]) == (quote.contract, quote.side)
        ]
        exposure = sum(at_risk(o, fee_rate) for o in unsettled) / bankroll
        stake = min(
            stake_fraction(
                fair,
                limit,
                fee_rate,
                self.settings.limits,
                sum(at_risk(o, fee_rate) for o in in_match) / bankroll,
                self._spent_this_run,
            ),
            self.settings.limits.max_per_order
            - sum(at_risk(o, fee_rate) for o in in_contract) / bankroll,
            self.settings.account.max_open_exposure - exposure,
        )
        count = max(stake, 0.0) * bankroll / (limit + taker_fee(limit, fee_rate))
        if self.venue.tick is None:
            count = min(count, quote.size)
        return math.floor(count)

    def _place(self, event: Event, order: Order, fair: float, quote: Quote, now: datetime) -> bool:
        """Write the intent down, then send. A crash in between leaves evidence, not a mystery."""
        self.ledger.append(
            {
                "kind": "order",
                "time": now.isoformat(),
                "placed": now.isoformat(),
                "order_id": order.order_id,
                "venue_id": "",
                "venue": self.venue.name,
                "event_id": event.id,
                "commence": event.commence.isoformat(),
                "market": order.market,
                "source": quote.source,
                "contract": order.contract,
                "side": order.side,
                "limit": round(order.limit, 6),
                "count": order.count,
                "expires": order.expires.isoformat() if order.expires else None,
                "fair": round(fair, 6),
                "status": "pending",
                "filled": 0.0,
                "cost": 0.0,
                "fees": 0.0,
            }
        )
        self._placed_this_run += 1
        ok = True
        try:
            self._apply(self.venue.submit(order), now)
        except Rejected as error:
            log.error("%s %s: %s", order.market, order.side, error)
            self.ledger.update_order(order.order_id, now, status="rejected")
            ok = False
        except ApiError as error:
            log.error("%s %s: %s", order.market, order.side, error)
            self.ledger.update_order(order.order_id, now, status="unknown")
            ok = False
        risked = at_risk(self.ledger.orders[order.order_id], self.venue.fee_rate)
        self._spent_this_run += risked / self.settings.bankroll
        return ok

    def _apply(self, report: Report, now: datetime) -> None:
        self.ledger.update_order(
            report.order_id,
            now,
            venue_id=report.venue_id,
            status=report.status,
            filled=report.filled,
            cost=round(report.cost, 6),
            fees=round(report.fees, 6),
        )

    def _fresh(self, event: Event, now: datetime) -> Iterable[Quote]:
        """Skip bookmaker quotes that are too old to hit. Exchange quotes were just read."""
        for quote in self.venue.quotes(event):
            book = event.books.get(quote.source)
            if book is None or now - book.updated <= self.settings.max_quote_age:
                yield quote

    def cancel_all(self, now: datetime) -> int:
        """Cancel every resting order. Returns how many could not be cancelled."""
        failures = 0
        for order in self.ledger.open_orders():
            if order["status"] != "resting":
                continue
            try:
                self.venue.cancel(order["venue_id"])
            except ApiError as error:
                log.error("%s", error)
                failures += 1
        return failures + (len(self.reconcile(now)) if self.ledger.open_orders() else 0)

    # Reconciliation

    def reconcile(self, now: datetime | None = None) -> list[str]:
        """Make the ledger agree with the venue, whose records win. Returns what can't be
        explained. Any such issue latches
        the halt, because every limit is computed from the ledger."""
        now = now or datetime.now(UTC)
        try:
            issues = self._compare(now)
            if issues:  # an order may have filled between two reads, so look again
                issues = self._compare(now)
        except ApiError as error:
            log.error("cannot reconcile: %s", error)
            return [f"cannot reconcile: {error}"]
        for issue in issues:
            log.error("reconciliation: %s", issue)
        if issues and self.ledger.halt_reason() is None:
            self.ledger.set_halt(True, f"reconciliation: {issues[0]}", now)
        return issues

    def _compare(self, now: datetime) -> list[str]:
        open_orders = self.ledger.open_orders()
        started = [datetime.fromisoformat(o["placed"]) for o in open_orders]
        reports = self.venue.reports(min(started, default=now) - timedelta(days=1))
        if reports is None:
            return []
        issues = []
        for report in reports:
            order = self.ledger.orders.get(report.order_id)
            if order is None:
                if report.status == "resting" or report.filled > 0:
                    issues.append(f"order {report.venue_id} is not in the ledger")
                continue
            if report.cost > report.filled * order["limit"] + _CENT:
                issues.append(f"order {report.venue_id} paid more than its limit")
            if order["status"] in OPEN:
                self._apply(report, now)
        seen = {r.order_id for r in reports}
        for order in open_orders:
            if order["order_id"] not in seen:
                if order["status"] == "resting":
                    issues.append(f"order {order['venue_id']} has vanished from the venue")
                else:  # it never arrived
                    self.ledger.update_order(order["order_id"], now, status="rejected")
        return issues + self._position_issues(self.venue.positions(), now)

    def _position_issues(self, held: Mapping[str, float], now: datetime) -> list[str]:
        expected = self.ledger.positions()
        played = {
            o["market"]
            for o in self.ledger.orders.values()
            if datetime.fromisoformat(o["commence"]) <= now
        }
        issues = []
        for market in sorted({*held, *expected}):
            ours, theirs = expected.get(market, 0.0), held.get(market, 0.0)
            # After kick-off the exchange may have settled a market that we haven't yet.
            if abs(ours - theirs) > 1e-6 and not (market in played and theirs == 0.0):
                issues.append(f"{market}: ledger holds {ours:g}, venue holds {theirs:g}")
        return issues

    # Settlement

    def settle(self, now: datetime | None = None) -> int:
        """Score finished forecasts and pay finished orders. Returns how many matches."""
        now = now or datetime.now(UTC)
        done = {s["event_id"] for s in self.ledger.of("settlement")}
        pending = {
            f["event_id"]: f
            for f in self.ledger.of("forecast")
            if f["event_id"] not in done and datetime.fromisoformat(f["commence"]) < now
        }
        settled = 0
        for sport in sorted({f["sport"] for f in pending.values()}):
            try:
                finals = self.odds.final_scores(sport)
            except ApiError as error:
                log.error("%s", error)
                continue
            for event_id, score in finals.items():
                if event_id in pending:
                    self.ledger.append(_settlement(pending[event_id], score, now))
                    settled += 1
        self._pay(now)
        return settled

    def _pay(self, now: datetime) -> None:
        finished = [
            o
            for o in self.ledger.unsettled()
            if o["status"] == "done" and datetime.fromisoformat(o["commence"]) + SETTLE_AFTER <= now
        ]
        if not finished:
            return
        scores = {s["event_id"]: s["score"] for s in self.ledger.of("settlement")}
        try:
            paid = self.venue.payouts(sorted({o["market"] for o in finished}))
        except ApiError as error:
            log.error("cannot read payouts: %s", error)
            return
        for order in finished:
            score = scores.get(order["event_id"])
            by_score = None if score is None else float(settles_yes(order["contract"], *score))
            value = by_score if paid is None else paid.get(order["market"])
            if value is None:
                continue
            if by_score is not None and value != by_score:
                log.warning("%s paid %s, the score says %s", order["market"], value, by_score)
            payout = value if order["side"] == "yes" else 1.0 - value
            self.ledger.append(
                {
                    "kind": "payout",
                    "time": now.isoformat(),
                    "order_id": order["order_id"],
                    "event_id": order["event_id"],
                    "payout": payout,
                    "pnl": round(order["filled"] * payout - order["cost"] - order["fees"], 6),
                }
            )


def _settlement(forecast: Record, score: tuple[int, int], now: datetime) -> Record:
    return {
        "kind": "settlement",
        "time": now.isoformat(),
        "event_id": forecast["event_id"],
        "score": list(score),
        "brier": {
            name: round((p - settles_yes(name, *score)) ** 2, 6)
            for name, p in forecast["fair"].items()
        },
    }
