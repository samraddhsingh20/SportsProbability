"""REPLAY, not live trading: run the real pipeline over recorded prices.

The same Pipeline class that would trade is driven through August 2025 to January 2026, one run
every 15 minutes. Fair values come from Polymarket's recorded trades, orders go to an exchange
rebuilt from Kalshi's recorded trades. No order in here was ever sent to anyone.

What can be known when:
  * A run sees Polymarket as it was a minute earlier.
  * An order can't fill during its first minute.
  * Neither recording has an order book. The last price paid by a buyer stands in for the ask and
    the last one taken by a seller for the bid.

How an order fills. An order to buy at L fills only when somebody later sells at a price below L.
That seller would have met our better bid first. A trade at exactly L never counts, because others
may have been ahead of us in the queue. We pay L, never the lower price that was printed, take at
most half of the printed size, and pay the maker fee.
"""

from __future__ import annotations

import argparse
import json
import logging
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import cached_property, partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecaster.calibrate import CalibrationError, calibrate
from forecaster.cli import EXCHANGE
from forecaster.contracts import fair_values, fee, settles_yes
from forecaster.devig import power
from forecaster.goals import Array
from forecaster.kalshi import SERIES, KalshiVenue, both_sides
from forecaster.ledger import Ledger, Record
from forecaster.odds_api import Book, Event
from forecaster.pipeline import (
    AVERAGE_UNDER,
    CLOSE_BEFORE_KICKOFF,
    SETTLE_AFTER,
    Pipeline,
    Settings,
    reference_probabilities,
)
from forecaster.teams import canonical
from forecaster.venues import Order, Quote, Rejected, Report

FILES = dict(zip(SERIES, ("E0", "SP1", "I1", "D1", "F1"), strict=True))
START, SPLIT = datetime(2025, 8, 1, tzinfo=UTC), datetime(2025, 12, 1, tzinfo=UTC)
END = datetime(2026, 1, 29, tzinfo=UTC)  # the recording stops on 28 January
LATENCY = timedelta(minutes=1)
LOOKBACK = timedelta(days=2)  # an older trade says nothing about the price now
PARTICIPATION = 0.5
JUMP = 0.20  # no price moves this far in the last hours before a match, only during one
MATCH_RESULT = ("home", "draw", "away")

EDGES = (0.0, 0.0025, 0.005, 0.01, 0.015, 0.02)
INTERVALS = (timedelta(minutes=5), timedelta(hours=1), timedelta(hours=6), timedelta(days=1))

Flags = np.ndarray[Any, np.dtype[np.bool_]]


@dataclass(frozen=True)
class Tape:
    """Every trade in one market, in time order. Prices are dollars per YES contract."""

    time: Array  # Unix seconds
    price: Array
    count: Array
    taker_yes: Flags  # True if the trade was a buyer of YES paying the ask

    @cached_property
    def _last(self) -> tuple[Any, Any]:
        """For every trade, the position of the last buy and of the last sell up to it."""
        index = np.arange(len(self.time))
        buys = np.maximum.accumulate(np.where(self.taker_yes, index, -1))
        sells = np.maximum.accumulate(np.where(self.taker_yes, -1, index))
        return buys, sells

    def touch(self, now: datetime) -> tuple[float, float]:
        """(ask, bid) just before ``now``. 0.0 means unknown."""
        at = now.timestamp()
        end = int(np.searchsorted(self.time, at)) - 1
        if end < 0:
            return 0.0, 0.0
        oldest = at - LOOKBACK.total_seconds()
        ask, bid = (
            float(self.price[i]) if i >= 0 and self.time[i] >= oldest else 0.0
            for i in (int(side[end]) for side in self._last)
        )
        return ask, bid


@dataclass(frozen=True)
class Listing:
    market: str
    contract: str
    result: float  # dollars per YES contract


@dataclass(frozen=True)
class Recording:
    events: dict[str, list[Event]]  # by sport, without prices
    listings: dict[str, list[Listing]]  # by event id
    tapes: dict[str, Tape]  # Kalshi, by market
    reference: dict[str, dict[str, Tape]]  # Polymarket, by event id and contract
    bookmakers: dict[str, dict[str, float]]  # fair values from closing odds, only to judge


def polymarket_book(tapes: dict[str, Tape], now: datetime) -> Book | None:
    """Midpoints written as decimal odds, or None unless home, draw and away all have one."""
    mids = {}
    for contract, tape in tapes.items():
        ask, bid = tape.touch(now)
        if ask and bid and 0.0 < ask + bid < 2.0:
            mids[contract] = (ask + bid) / 2.0
    if not all(c in mids for c in MATCH_RESULT):
        return None
    h2h = (1.0 / mids["home"], 1.0 / mids["draw"], 1.0 / mids["away"])
    totals = {
        line: (1.0 / mids[f"over_{line}"], 1.0 / (1.0 - mids[f"over_{line}"]))
        for line in (2.5, 3.5)
        if f"over_{line}" in mids
    }
    return Book(now, h2h, totals)


def already_playing(event: Event, tapes: dict[str, Tape]) -> bool:
    """True if a price jumped before the recorded kick-off, so that time must be wrong."""
    books = [polymarket_book(tapes, event.commence - timedelta(hours=h)) for h in range(5)]
    quotes = [1.0 / np.array(book.h2h) for book in books if book is not None and book.h2h]
    return any(float(np.abs(q - quotes[0]).max()) > JUMP for q in quotes)


class RecordedOdds:
    """Plays the price feed: what Polymarket showed one minute ago."""

    quota_remaining: str | None = None

    def __init__(self, recording: Recording, settings: Settings) -> None:
        self.recording, self.settings, self.now = recording, settings, START
        self._events = {
            sport: sorted(events, key=lambda e: e.commence)
            for sport, events in recording.events.items()
        }
        self._times = {sport: [e.commence for e in es] for sport, es in self._events.items()}

    def events(self, sport: str) -> list[Event]:
        times = self._times.get(sport, [])
        first = bisect_left(times, self.now)
        last = bisect_left(times, self.now + self.settings.horizon)
        listed = []
        for event in self._events.get(sport, [])[first:last]:
            book = polymarket_book(self.recording.reference[event.id], self.now - LATENCY)
            if book is not None:
                listed.append(replace(event, books={"polymarket": book}))
        return listed

    def final_scores(self, sport: str) -> dict[str, tuple[int, int]]:
        return {}  # the exchange says what each market paid


@dataclass
class _Resting:
    order: Order
    placed: datetime
    tape: Tape | None
    seen: int  # trades before this one have been dealt with
    filled: float = 0.0
    done: bool = False


class RecordedExchange:
    name = "kalshi-replay"
    fee_rate = KalshiVenue.fee_rate
    tick: float | None = KalshiVenue.tick

    def __init__(self, recording: Recording) -> None:
        self.recording, self.now = recording, START
        commence = {e.id: e.commence for es in recording.events.values() for e in es}
        self._result = {
            item.market: (commence[event_id] + SETTLE_AFTER, item.result)
            for event_id, items in recording.listings.items()
            for item in items
        }
        self._orders: dict[str, _Resting] = {}
        self._history: list[_Resting] = []  # in the order they were placed
        self._live: dict[str, _Resting] = {}
        self._net: dict[str, float] = {}

    def is_open(self) -> bool:
        return True

    def quotes(self, event: Event) -> list[Quote]:
        quotes = []
        for item in self.recording.listings.get(event.id, []):
            tape = self.recording.tapes.get(item.market)
            ask, bid = tape.touch(self.now) if tape is not None else (0.0, 0.0)
            no_ask = 1.0 - bid if bid else 0.0
            quotes += both_sides(item.market, item.contract, (ask, 1.0), (no_ask, 1.0))
        return quotes

    def submit(self, order: Order) -> Report:
        if order.order_id in self._orders:
            raise Rejected("duplicate order id")
        tape = self.recording.tapes.get(order.market)
        active = (self.now + LATENCY).timestamp()
        seen = 0 if tape is None else int(np.searchsorted(tape.time, active, side="right"))
        state = _Resting(order, self.now, tape, seen)
        self._orders[order.order_id] = self._live[order.order_id] = state
        self._history.append(state)
        return self._report(state)

    def cancel(self, venue_id: str) -> None:
        state = self._orders[venue_id]
        self._advance(state)
        self._finish(state)

    def _finish(self, state: _Resting) -> None:
        state.done = True
        self._live.pop(state.order.order_id, None)

    def _advance(self, state: _Resting) -> None:
        """Work through the trades printed since the last look."""
        order = state.order
        if state.done or order.expires is None:
            return
        stop = min(self.now, order.expires)
        if state.tape is not None:
            tape, first = state.tape, state.seen
            end = int(np.searchsorted(tape.time, stop.timestamp(), side="right"))
            if end > first:
                price, taker_yes = tape.price[first:end], tape.taker_yes[first:end]
                if order.side == "yes":  # we bid for YES, so a seller of YES must come
                    through = ~taker_yes & (price < order.limit - 1e-9)
                else:  # we bid for NO, which is an offer of YES at 1 - limit
                    through = taker_yes & (price > 1.0 - order.limit + 1e-9)
                size = float(np.floor(PARTICIPATION * tape.count[first:end][through]).sum())
                size = min(size, order.count - state.filled)
                if size > 0.0:
                    state.filled += size
                    sign = 1.0 if order.side == "yes" else -1.0
                    self._net[order.market] = self._net.get(order.market, 0.0) + sign * size
                state.seen = end
        if order.expires <= self.now or state.filled >= order.count:
            self._finish(state)

    def _report(self, state: _Resting) -> Report:
        order = state.order
        return Report(
            order.order_id,
            order.order_id,
            "done" if state.done else "resting",
            state.filled,
            state.filled * order.limit,
            state.filled * fee(order.limit, self.fee_rate),
        )

    def reports(self, since: datetime) -> list[Report]:
        for state in list(self._live.values()):
            self._advance(state)
        first = bisect_left(self._history, since, key=lambda s: s.placed)
        return [self._report(state) for state in self._history[first:]]

    def _settled(self, market: str) -> bool:
        return self._result[market][0] <= self.now

    def positions(self) -> dict[str, float]:
        self._net = {m: n for m, n in self._net.items() if n and not self._settled(m)}
        return dict(self._net)

    def payouts(self, markets: Sequence[str]) -> dict[str, float]:
        return {market: self._result[market][1] for market in markets if self._settled(market)}


def _tapes(trades: pd.DataFrame, key: str | list[str]) -> dict[Any, Tape]:
    return {
        name: Tape(
            part["time"].astype("datetime64[us, UTC]").astype("int64").to_numpy() / 1e6,
            part["price"].to_numpy(dtype=np.float64),
            part["count"].to_numpy(dtype=np.float64),
            part["taker_yes"].to_numpy(dtype=np.bool_),
        )
        for name, part in trades.groupby(key, sort=False)
    }


def load(folder: Path, football: Path | None = None) -> Recording:
    """Read what scripts/pair_exchanges.py wrote. ``football`` adds bookmakers' closing odds."""
    fixtures = pd.read_parquet(folder / "fixtures.parquet")
    events: dict[str, list[Event]] = {}
    for row in fixtures.to_dict("records"):
        commence = row["commence"].to_pydatetime().astimezone(UTC)
        if START <= commence < END:
            event = Event(row["event_id"], row["sport"], commence, row["home"], row["away"], {})
            events.setdefault(event.sport, []).append(event)
    known = {e.id for es in events.values() for e in es}
    listings: dict[str, list[Listing]] = {}
    for row in pd.read_parquet(folder / "markets.parquet").to_dict("records"):
        if row["event_id"] in known:
            listings.setdefault(row["event_id"], []).append(
                Listing(row["ticker"], row["contract"], float(row["result"]))
            )
    reference: dict[str, dict[str, Tape]] = {event_id: {} for event_id in known}
    prices = pd.read_parquet(folder / "reference.parquet")
    for (event_id, contract), tape in _tapes(prices, ["event_id", "contract"]).items():
        if event_id in known:
            reference[event_id][contract] = tape
    for sport, listed in events.items():
        events[sport] = [e for e in listed if not already_playing(e, reference[e.id])]
    tapes = _tapes(pd.read_parquet(folder / "trades.parquet"), "ticker")
    closing = {} if football is None else _bookmakers(football, events, listings)
    return Recording(events, listings, tapes, reference, closing)


def _bookmakers(
    football: Path, events: dict[str, list[Event]], listings: dict[str, list[Listing]]
) -> dict[str, dict[str, float]]:
    """Fair values from the average closing odds, for the five leagues that have them."""
    closing = {}
    for sport, file in FILES.items():
        table = pd.read_csv(football / f"{file}-2526.csv", encoding="utf-8")
        rows = {
            (canonical(r["HomeTeam"]), canonical(r["AwayTeam"])): r
            for r in table.to_dict("records")
        }
        for event in events.get(sport, []):
            row = rows.get((canonical(event.home), canonical(event.away)))
            if row is None:
                continue
            odds = [row.get(k) for k in ("AvgCH", "AvgCD", "AvgCA", "AvgC>2.5", "AvgC<2.5")]
            for item in listings.get(event.id, []):
                if item.result != settles_yes(item.contract, int(row["FTHG"]), int(row["FTAG"])):
                    raise ValueError(f"{item.market}: result and score disagree")
            if not pd.isna(odds).any():
                fit = calibrate(power(odds[:3]).tolist(), float(power(odds[3:])[1]))
                closing[event.id] = fair_values(fit.grid)
    return closing


def polymarket_closing(recording: Recording) -> dict[str, dict[str, float]]:
    """Fair values from Polymarket's last prices before orders have to stop."""
    closing = {}
    for event in (e for es in recording.events.values() for e in es):
        now = event.commence - CLOSE_BEFORE_KICKOFF
        book = polymarket_book(recording.reference[event.id], now)
        if book is None:
            continue
        ref = reference_probabilities(replace(event, books={"polymarket": book}), now, LOOKBACK)
        if ref is not None:
            p_under = AVERAGE_UNDER if ref.p_under is None else ref.p_under
            try:
                values = fair_values(calibrate(ref.p_1x2, p_under, ref.line).grid)
            except CalibrationError:  # the pipeline skips such a match too
                continue
            closing[event.id] = {
                c: v for c, v in values.items() if ref.p_under is not None or c in MATCH_RESULT
            }
    return closing


def restrict(
    recording: Recording, sports: Sequence[str], start: datetime, end: datetime
) -> Recording:
    """Only the matches of some competitions that kick off between two times."""
    events = {
        s: [e for e in recording.events.get(s, []) if start <= e.commence < end] for s in sports
    }
    known = {e.id for es in events.values() for e in es}
    listings = {i: items for i, items in recording.listings.items() if i in known}
    return replace(recording, events=events, listings=listings)


def replay(recording: Recording, settings: Settings, start: datetime, end: datetime) -> Ledger:
    """Drive the pipeline at every interval from start until the last match has settled."""
    ledger, exchange = Ledger(None), RecordedExchange(recording)
    odds = RecordedOdds(recording, settings)
    pipeline = Pipeline(odds, exchange, ledger, settings)
    now = start
    while now <= end + timedelta(days=1):
        odds.now = exchange.now = now
        if pipeline.run(now):
            raise RuntimeError(f"the replay failed at {now}: {ledger.of('run')[-1]}")
        pipeline.settle(now)
        now += settings.interval
    return ledger


Row = tuple[str, float, float]  # event id, dollars paid with fees, dollars received or expected


def _return(rows: Sequence[Row], resamples: int = 10_000) -> dict[str, Any]:
    """Profit over cost, with a 95% interval from resampling whole matches, since bets in one
    match move together."""
    by_match: dict[str, list[float]] = {}
    for event_id, cost, value in rows:
        totals = by_match.setdefault(event_id, [0.0, 0.0])
        totals[0] += value - cost
        totals[1] += cost
    if not by_match:
        return {"matches": 0}
    table = np.array(list(by_match.values()))
    rng = np.random.default_rng(0)
    draws = np.array(
        [table[rng.integers(0, len(table), len(table))].sum(axis=0) for _ in range(resamples)]
    )
    low, high = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
    pnl, cost = table.sum(axis=0)
    return {
        "matches": len(table),
        "cost": round(float(cost), 2),
        "profit": round(float(pnl), 2),
        "return": round(float(pnl / cost), 4),
        "ci95": [round(float(low), 4), round(float(high), 4)],
    }


def _group(order: Record) -> str:
    contract: str = order["contract"]
    return "match result" if contract in MATCH_RESULT else contract.split("_")[0]


def summary(ledger: Ledger, recording: Recording, settings: Settings) -> dict[str, Any]:
    """Filled orders valued three ways. The closing prices are far less noisy than the results,
    and a rule that can't beat them has no edge."""
    orders = list(ledger.orders.values())
    filled = [o for o in orders if o["filled"] > 0]
    unpaid = [o for o in filled if o["order_id"] not in ledger.payouts]
    if unpaid:
        raise RuntimeError(f"{len(unpaid)} filled orders never settled")
    polymarket = polymarket_closing(recording)

    def at_result(order: Record) -> float:
        payout: float = ledger.payouts[order["order_id"]]["payout"]
        return payout

    def at_close(closing: dict[str, dict[str, float]], order: Record) -> float | None:
        fair = closing.get(order["event_id"], {}).get(order["contract"])
        if fair is None:
            return None
        return fair if order["side"] == "yes" else 1.0 - fair

    def judge(value: Callable[[Record], float | None], some: Sequence[Record]) -> dict[str, Any]:
        rows = []
        for order in some:
            worth = value(order)
            if worth is not None:
                paid = order["cost"] + order["fees"]
                rows.append((order["event_id"], paid, order["filled"] * worth))
        return _return(rows)

    judges: dict[str, Callable[[Record], float | None]] = {
        "result": at_result,
        "polymarket_close": partial(at_close, polymarket),
        "bookmaker_close": partial(at_close, recording.bookmakers),
    }
    total = peak = worst = 0.0
    for payout in ledger.of("payout"):
        total += payout["pnl"]
        peak = max(peak, total)
        worst = max(worst, peak - total)
    groups = sorted({_group(o) for o in filled})
    return {
        "label": "replay on recorded prices, not live trading",
        "runs": len(ledger.of("run")),
        "matches_offered": sum(len(events) for events in recording.events.values()),
        "matches_with_fills": len({o["event_id"] for o in filled}),
        "orders_sent": len(orders),
        "orders_filled": len(filled),
        "contracts": round(sum(o["filled"] for o in filled)),
        "fees": round(sum(o["fees"] for o in filled), 2),
        "by_contract": dict(Counter(_group(o) for o in filled).most_common()),
        "halts": len(ledger.of("switch")),
        **{name: judge(value, filled) for name, value in judges.items()},
        "polymarket_close_by_group": {
            g: judge(judges["polymarket_close"], [o for o in filled if _group(o) == g])
            for g in groups
        },
        "profit_share_of_bankroll": round(total / settings.bankroll, 4),
        "max_drawdown_share": round(worst / settings.bankroll, 4),
    }


def size(recording: Recording) -> dict[str, int]:
    markets = [item.market for items in recording.listings.values() for item in items]
    return {
        "matches": sum(len(events) for events in recording.events.values()),
        "competitions": len(recording.events),
        "kalshi_markets": len(markets),
        "kalshi_trades": sum(len(recording.tapes[m].time) for m in markets if m in recording.tapes),
        "polymarket_trades": sum(
            len(tape.time)
            for events in recording.events.values()
            for event in events
            for tape in recording.reference[event.id].values()
        ),
    }


def _rule(edge: float | None = None, interval: timedelta | None = None) -> Settings:
    """The committed settings, with one thing changed."""
    settings = EXCHANGE
    if edge is not None:
        settings = replace(settings, limits=replace(settings.limits, min_edge=edge))
    if interval is not None:
        # Orders must outlive the wait for the next run, or a slow schedule would hardly quote.
        life = max(settings.order_lifetime, 2 * interval)
        settings = replace(settings, interval=interval, order_lifetime=life)
    return settings


def _one(folder: Path, football: Path, settings: Settings, start: datetime, end: datetime) -> Any:
    logging.disable(logging.CRITICAL)
    recording = restrict(load(folder, football), settings.sports, start, end)
    return summary(replay(recording, settings, start, end), recording, settings)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay the trading system on recorded prices")
    parser.add_argument("part", choices=("development", "test", "retest"))
    parser.add_argument("--football", type=Path, default=Path("data"))
    parser.add_argument("--exchange", type=Path, default=Path("data/exchange"))
    parser.add_argument("--out", type=Path, default=Path("docs/replay.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    report = json.loads(args.out.read_text()) if args.out.exists() else {}
    if args.part == "development":  # five leagues, August to November
        report["recording"] = size(load(args.exchange))
        variants = {f"edge {edge}": _rule(edge=edge) for edge in EDGES} | {
            f"every {interval.total_seconds() / 60:g} min": _rule(interval=interval)
            for interval in INTERVALS
        }
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = {
                name: pool.submit(_one, args.exchange, args.football, settings, START, SPLIT)
                for name, settings in variants.items()
            }
            report["development"] = {name: job.result() for name, job in jobs.items()}
    elif args.part == "test":  # the committed rule, once, on competitions never looked at before
        sports = pd.read_parquet(args.exchange / "fixtures.parquet")["sport"].unique()
        settings = replace(EXCHANGE, sports=tuple(sorted(set(sports) - set(SERIES))))
        report["test"] = _one(args.exchange, args.football, settings, START, END)
    else:  # five leagues, December and January, which an earlier rule was already tested on
        report["retest"] = _one(args.exchange, args.football, EXCHANGE, SPLIT, END)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
