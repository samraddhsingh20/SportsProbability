"""One stateless pass: read prices, calibrate, price, trade, record. Then exit.

All memory lives in an append-only JSON Lines ledger, so the process can run on a machine
that is thrown away afterwards.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from forecaster.calibrate import Calibration, CalibrationError, calibrate
from forecaster.contracts import (
    RiskLimits,
    edge,
    fair_values,
    settles_yes,
    stake_fraction,
    taker_fee,
)
from forecaster.devig import power
from forecaster.odds_api import ApiError, Event, OddsClient
from forecaster.venues import REFERENCE_BOOK, Offer, Venue

log = logging.getLogger("forecaster")
MIN_CONSENSUS_BOOKS = 3
Record = dict[str, Any]


@dataclass(frozen=True)
class Settings:
    sports: tuple[str, ...] = ("soccer_epl", "soccer_spain_la_liga", "soccer_italy_serie_a")
    bankroll: float = 10_000.0
    horizon: timedelta = timedelta(hours=48)
    max_quote_age: timedelta = timedelta(minutes=30)
    limits: RiskLimits = RiskLimits()


class Ledger:
    """Append-only file of forecast, trade and settlement records."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: list[Record] = []
        if path.exists():
            lines = path.read_text().splitlines()
            self.records = [json.loads(line) for line in lines if line.strip()]

    def append(self, record: Record) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.records.append(record)

    def of(self, kind: str) -> list[Record]:
        return [r for r in self.records if r["kind"] == kind]


@dataclass(frozen=True)
class Reference:
    source: str
    p_1x2: tuple[float, float, float]
    line: float
    p_under: float


def reference_probabilities(event: Event, now: datetime, max_age: timedelta) -> Reference | None:
    """Margin-free probabilities from Pinnacle, or the median of at least three other books."""
    books = {}
    for key, book in event.books.items():
        line = next((x for x in (2.5, 3.5) if x in book.totals), None)
        if book.h2h and line and now - book.updated <= max_age:
            over, under = book.totals[line]
            books[key] = (power(book.h2h), line, float(power((over, under))[1]))
    if REFERENCE_BOOK in books:
        p, line, p_under = books[REFERENCE_BOOK]
        return Reference(REFERENCE_BOOK, (float(p[0]), float(p[1]), float(p[2])), line, p_under)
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
        "goal_volatility": round(fit.model.goal_volatility, 6),
        "draw_residual": round(fit.draw_residual, 6),
        # Quoted outcomes keep the market's own probability. The model prices the rest.
        "fair": {
            name: round(value, 6)
            for name, value in {
                **fair_values(fit.model),
                **dict(zip(("home", "draw", "away"), ref.p_1x2, strict=True)),
            }.items()
        },
    }


class Pipeline:
    def __init__(
        self, odds: OddsClient, venue: Venue, ledger: Ledger, settings: Settings | None = None
    ) -> None:
        self.odds, self.venue, self.ledger = odds, venue, ledger
        self.settings = settings or Settings()
        self._spent_this_run = 0.0

    def run(self, now: datetime | None = None, trading: bool = True) -> int:
        """Forecast every upcoming match. Returns the number of matches or leagues that failed."""
        now = now or datetime.now(UTC)
        failures = 0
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
                    self._process(event, now, trading)
                except (ApiError, CalibrationError) as error:
                    log.error("%s v %s: %s", event.home, event.away, error)
                    failures += 1
        log.info("odds quota remaining: %s", self.odds.quota_remaining)
        return failures

    def _process(self, event: Event, now: datetime, trading: bool) -> None:
        ref = reference_probabilities(event, now, self.settings.max_quote_age)
        if ref is None:
            log.warning("%s v %s: no fresh reference price, skipped", event.home, event.away)
            return
        fit = calibrate(ref.p_1x2, ref.p_under, ref.line)
        record = forecast_record(event, ref, fit, now)
        self.ledger.append(record)
        log.info(
            "%s v %s: lam=%.2f mu=%.2f goal vol=%.2f (%s)",
            event.home, event.away, fit.model.lam, fit.model.mu, fit.model.goal_volatility,
            ref.source,
        )  # fmt: skip
        # Trading a consensus against its own members would be circular, so require Pinnacle.
        if trading and ref.source == REFERENCE_BOOK:
            self._trade(event, record["fair"], now)

    def _trade(self, event: Event, fair: dict[str, float], now: datetime) -> None:
        previous = [t for t in self.ledger.of("trade") if t["event_id"] == event.id]
        held = {t["contract"] for t in previous}
        match_used = sum(t["cost"] for t in previous) / self.settings.bankroll
        for offer in self._fresh(event, now):
            if offer.contract in held:
                continue
            value, fee_rate = fair[offer.contract], self.venue.fee_rate
            stake = stake_fraction(
                value, offer.price, fee_rate, self.settings.limits, match_used, self._spent_this_run
            )
            unit_cost = offer.price + taker_fee(offer.price, fee_rate)
            count = int(min(stake * self.settings.bankroll / unit_cost, offer.size))
            if count < 1:
                continue
            # The id depends only on what is bought, so a rerun repeats it and can't double up.
            key = f"{self.venue.name}:{event.id}:{offer.contract}"
            order_id = str(uuid.uuid5(uuid.NAMESPACE_URL, key))
            fill = self.venue.buy(offer, count, order_id)
            cost = fill.count * (fill.price + taker_fee(fill.price, fee_rate))
            self.ledger.append(
                {
                    "kind": "trade",
                    "time": now.isoformat(),
                    "event_id": event.id,
                    "order_id": order_id,
                    "venue": self.venue.name,
                    "source": offer.source,
                    "contract": offer.contract,
                    "status": fill.status,
                    "count": fill.count,
                    "price": round(fill.price, 6),
                    "cost": round(cost, 6),
                    "fair": value,
                    "edge": round(edge(value, fill.price, fee_rate), 6),
                }
            )
            match_used += cost / self.settings.bankroll
            self._spent_this_run += cost / self.settings.bankroll

    def _fresh(self, event: Event, now: datetime) -> Iterable[Offer]:
        """Skip bookmaker quotes that are too old to hit. Exchange offers were just read."""
        for offer in self.venue.offers(event):
            book = event.books.get(offer.source)
            if book is None or now - book.updated <= self.settings.max_quote_age:
                yield offer

    def settle(self, now: datetime | None = None) -> int:
        """Score the last pre-match forecast of every finished match. Returns how many."""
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
                    self.ledger.append(self._settlement(pending[event_id], score, now))
                    settled += 1
        return settled

    def _settlement(self, forecast: Record, score: tuple[int, int], now: datetime) -> Record:
        event_id = forecast["event_id"]
        trades = [t for t in self.ledger.of("trade") if t["event_id"] == event_id]
        return {
            "kind": "settlement",
            "time": now.isoformat(),
            "event_id": event_id,
            "score": list(score),
            "brier": {
                name: round((p - settles_yes(name, *score)) ** 2, 6)
                for name, p in forecast["fair"].items()
            },
            "pnl": round(
                sum(t["count"] * settles_yes(t["contract"], *score) - t["cost"] for t in trades), 6
            ),
        }
