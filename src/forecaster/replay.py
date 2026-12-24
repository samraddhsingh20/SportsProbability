"""REPLAY, not live trading: run the real pipeline over recorded prices.

The same Pipeline class that would trade is driven through August 2025 to January 2026. The
bookmaker prices are football-data.co.uk's pre-closing snapshot. The exchange is rebuilt from
every public trade recorded on Kalshi. No order in here was ever sent to anyone.

What can be known when:
  * The snapshot is collected on Friday afternoon for weekend matches and on Tuesday afternoon
    for midweek ones, so it is used from 17:00 London time on that day.
  * Quotes use only trades printed before the clock. Fills use only trades printed after the
    order, plus a minute for latency.

How an order fills. The tape has trades but no order book, so an order to buy at L fills only
when a later trade proves that someone was willing to sell at L or lower:
  * a taker bought at p <= L: that offer would have crossed our bid first;
  * a taker sold at p < L: we were bidding more than whoever they sold to. At p = L we may
    have been behind others in the queue, so that never counts.
We always pay our limit, never the better price that was printed, take at most half of the
printed size, and always pay the taker fee, although resting orders are usually cheaper.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from forecaster.calibrate import calibrate
from forecaster.cli import EXCHANGE
from forecaster.contracts import RiskLimits, fair_values, settles_yes, taker_fee
from forecaster.devig import power
from forecaster.goals import Array
from forecaster.kalshi import SERIES, KalshiVenue, both_sides, contract_of, event_date
from forecaster.ledger import Ledger
from forecaster.odds_api import Book, Event
from forecaster.pipeline import Pipeline, Settings
from forecaster.teams import canonical
from forecaster.venues import Order, Quote, Rejected, Report

LONDON = ZoneInfo("Europe/London")
FILES = dict(zip(SERIES, ("E0", "SP1", "I1", "D1", "F1"), strict=True))
START, SPLIT = datetime(2025, 8, 1, tzinfo=UTC), datetime(2025, 12, 1, tzinfo=UTC)
END = datetime(2026, 1, 28, tzinfo=UTC)  # the recording stops on 28 January
LATENCY = timedelta(minutes=1)
QUOTE_LOOKBACK = timedelta(days=2)
PARTICIPATION = 0.5
SNAPSHOT_HOUR = 17
# Days back from Monday..Sunday to the collection day: Friday or Tuesday.
_DAYS_BACK = (3, 0, 1, 2, 0, 1, 2)

EDGES = (0.01, 0.02, 0.03)
LIFETIMES = (6, 24, 96)  # hours; 96 reaches kick-off for every match


def snapshot_time(commence: datetime) -> datetime:
    local = commence.astimezone(LONDON)
    day = local - timedelta(days=_DAYS_BACK[local.weekday()])
    return day.replace(hour=SNAPSHOT_HOUR, minute=0, second=0, microsecond=0).astimezone(UTC)


@dataclass(frozen=True)
class Tape:
    """Every trade in one market, in time order. Prices are dollars per YES contract."""

    time: Array  # Unix seconds
    price: Array
    count: Array
    taker_yes: np.ndarray[Any, np.dtype[np.bool_]]


@dataclass(frozen=True)
class Listing:
    market: str
    contract: str
    result: float | None  # dollars per YES contract


@dataclass(frozen=True)
class Recording:
    events: dict[str, list[Event]]  # by sport
    scores: dict[str, tuple[int, int]]
    listings: dict[str, list[Listing]]  # by event id
    tapes: dict[str, Tape]
    closing: dict[str, dict[str, float]]  # fair values from closing odds, used only to judge


class RecordedOdds:
    """Plays the bookmaker feed: each match appears once, at its snapshot time."""

    quota_remaining: str | None = None

    def __init__(self, recording: Recording) -> None:
        self.recording, self.now = recording, START

    def events(self, sport: str) -> list[Event]:
        return [
            e
            for e in self.recording.events.get(sport, [])
            if next(iter(e.books.values())).updated == self.now
        ]

    def final_scores(self, sport: str) -> dict[str, tuple[int, int]]:
        finished = timedelta(hours=2)
        return {
            e.id: self.recording.scores[e.id]
            for e in self.recording.events.get(sport, [])
            if e.commence + finished <= self.now <= e.commence + timedelta(days=3)
        }


class RecordedExchange:
    name = "kalshi-replay"
    fee_rate = KalshiVenue.fee_rate
    tick: float | None = KalshiVenue.tick

    def __init__(self, recording: Recording) -> None:
        self.recording, self.now = recording, START
        self._commence = {e.id: e.commence for es in recording.events.values() for e in es}
        self._result = {
            item.market: (event_id, item.result)
            for event_id, items in recording.listings.items()
            for item in items
        }
        self._orders: dict[str, tuple[Order, datetime]] = {}
        self._cancelled: dict[str, datetime] = {}

    def is_open(self) -> bool:
        return True

    def quotes(self, event: Event) -> list[Quote]:
        """The last price paid by a buyer stands in for the ask, by a seller for the bid."""
        quotes = []
        for item in self.recording.listings.get(event.id, []):
            tape = self.recording.tapes.get(item.market)
            ask = bid = 0.0
            if tape is not None:
                end = int(np.searchsorted(tape.time, self.now.timestamp()))
                start = int(np.searchsorted(tape.time, (self.now - QUOTE_LOOKBACK).timestamp()))
                buys = np.flatnonzero(tape.taker_yes[start:end])
                sells = np.flatnonzero(~tape.taker_yes[start:end])
                ask = float(tape.price[start + buys[-1]]) if buys.size else 0.0
                bid = float(tape.price[start + sells[-1]]) if sells.size else 0.0
            no_ask = 1.0 - bid if bid else 0.0
            quotes += both_sides(item.market, item.contract, (ask, 1.0), (no_ask, 1.0))
        return quotes

    def submit(self, order: Order) -> Report:
        if order.order_id in self._orders:
            raise Rejected("duplicate order id")
        self._orders[order.order_id] = (order, self.now)
        return self._report(order.order_id)

    def cancel(self, venue_id: str) -> None:
        self._cancelled.setdefault(venue_id, self.now)

    def fills(self, order_id: str) -> tuple[Array, Array]:
        """Times and contract counts of the order's fills up to now."""
        order, placed = self._orders[order_id]
        tape = self.recording.tapes.get(order.market)
        if tape is None or order.expires is None:
            return np.zeros(0), np.zeros(0)
        stop = min(self.now, order.expires, self._cancelled.get(order_id, order.expires))
        start = np.searchsorted(tape.time, (placed + LATENCY).timestamp(), side="right")
        end = np.searchsorted(tape.time, stop.timestamp(), side="right")
        price, taker_yes = tape.price[start:end], tape.taker_yes[start:end]
        if order.side == "yes":
            cost, taker_same = price, taker_yes
        else:
            cost, taker_same = 1.0 - price, ~taker_yes
        eligible = np.where(taker_same, cost <= order.limit + 1e-9, cost < order.limit - 1e-9)
        size = np.floor(PARTICIPATION * tape.count[start:end]) * eligible
        total = np.minimum(np.cumsum(size), order.count)
        size = np.diff(total, prepend=0.0)
        return tape.time[start:end][size > 0], size[size > 0]

    def _report(self, order_id: str) -> Report:
        order, _ = self._orders[order_id]
        filled = float(self.fills(order_id)[1].sum())
        expired = order.expires is None or order.expires <= self.now
        over = expired or order_id in self._cancelled or filled >= order.count
        return Report(
            order_id,
            order_id,
            "done" if over else "resting",
            filled,
            filled * order.limit,
            filled * taker_fee(order.limit, self.fee_rate),
        )

    def reports(self, since: datetime) -> list[Report]:
        return [self._report(i) for i, (_, placed) in self._orders.items() if placed >= since]

    def _settled(self, market: str) -> bool:
        return self._commence[self._result[market][0]] + timedelta(hours=2) <= self.now

    def positions(self) -> dict[str, float]:
        net: dict[str, float] = {}
        for order_id, (order, _) in self._orders.items():
            if not self._settled(order.market):
                sign = 1.0 if order.side == "yes" else -1.0
                net[order.market] = (
                    net.get(order.market, 0.0) + sign * self._report(order_id).filled
                )
        return {market: count for market, count in net.items() if count}

    def payouts(self, markets: Sequence[str]) -> dict[str, float]:
        return {
            market: result
            for market in markets
            if self._settled(market) and (result := self._result[market][1]) is not None
        }


def load(football: Path, exchange: Path) -> Recording:
    """Join the two recordings on both team names and the date."""
    markets = pd.read_parquet(exchange / "markets.parquet")
    trades = pd.read_parquet(exchange / "trades.parquet")
    fixtures: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in markets.to_dict("records"):
        series, suffix = row["ticker"].split("-")[:2]
        fixtures.setdefault((series, suffix), []).append(row)
    events: dict[str, list[Event]] = {}
    scores: dict[str, tuple[int, int]] = {}
    listings: dict[str, list[Listing]] = {}
    closing: dict[str, dict[str, float]] = {}
    for sport, file in FILES.items():
        base = SERIES[sport]
        by_teams: dict[frozenset[str], list[str]] = {}
        for (series, suffix), rows in fixtures.items():
            if series == base + "GAME":
                names = frozenset(canonical(r["yes_sub_title"]) for r in rows)
                by_teams.setdefault(names, []).append(suffix)
        table = pd.read_csv(football / f"{file}-2526.csv", encoding="utf-8")
        for row in table.to_dict("records"):
            home, away = row["HomeTeam"], row["AwayTeam"]
            commence = datetime.strptime(f"{row['Date']} {row['Time']}", "%d/%m/%Y %H:%M")
            commence = commence.replace(tzinfo=LONDON).astimezone(UTC)
            taken = snapshot_time(commence)
            odds = [row[k] for k in ("AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5")]
            if not (START <= commence < END and taken < commence) or pd.isna(odds).any():
                continue
            event_id = f"{sport}:{canonical(home)}:{canonical(away)}"
            book = Book(taken, (odds[0], odds[1], odds[2]), {2.5: (odds[3], odds[4])})
            event = Event(event_id, sport, commence, home, away, {"market_average": book})
            events.setdefault(sport, []).append(event)
            scores[event_id] = (int(row["FTHG"]), int(row["FTAG"]))
            last = [row.get(k) for k in ("AvgCH", "AvgCD", "AvgCA", "AvgC>2.5", "AvgC<2.5")]
            if not pd.isna(last).any():
                p_under = float(power(last[3:])[1])
                closing[event_id] = fair_values(calibrate(power(last[:3]).tolist(), p_under).grid)
            suffixes = [
                s
                for s in by_teams.get(frozenset({canonical(home), canonical(away), "tie"}), [])
                if (d := event_date(f"{base}-{s}")) is not None
                and abs((d - commence.date()).days) <= 1
            ]
            if len(suffixes) != 1:
                continue
            for series in (base + "GAME", base + "TOTAL", base + "BTTS"):
                for market in fixtures.get((series, suffixes[0]), []):
                    contract = contract_of(series, market, home, away)
                    if contract is not None:
                        # Some markets were recorded before they settled. The score stands in:
                        # where both exist they always agree.
                        by_score = settles_yes(contract, *scores[event_id])
                        result = {"yes": 1.0, "no": 0.0, "": float(by_score)}.get(market["result"])
                        if result is not None and result != by_score:
                            raise ValueError(f"{market['ticker']}: result and score disagree")
                        listings.setdefault(event_id, []).append(
                            Listing(market["ticker"], contract, result)
                        )
    wanted = {item.market for items in listings.values() for item in items}
    trades = trades[trades["ticker"].isin(wanted)].sort_values("created_time", kind="stable")
    tapes = {
        str(market): Tape(
            part["created_time"].astype("datetime64[us, UTC]").astype("int64").to_numpy() / 1e6,
            part["yes_price"].to_numpy(dtype=np.float64) / 100.0,
            part["count"].to_numpy(dtype=np.float64),
            (part["taker_side"] == "yes").to_numpy(),
        )
        for market, part in trades.groupby("ticker")
    }
    return Recording(events, scores, listings, tapes, closing)


def replay(recording: Recording, settings: Settings, start: datetime, end: datetime) -> Ledger:
    """Drive the pipeline: at every snapshot, and at noon each day to reconcile and settle."""
    odds, exchange, ledger = RecordedOdds(recording), RecordedExchange(recording), Ledger(None)
    window = {
        sport: [e for e in events if start <= e.commence < end]
        for sport, events in recording.events.items()
    }
    odds.recording = replace(recording, events=window)
    clock = {next(iter(e.books.values())).updated for events in window.values() for e in events}
    noon = start.replace(hour=12)
    while noon <= end + timedelta(days=1):
        clock.add(noon)
        noon += timedelta(days=1)
    pipeline = Pipeline(odds, exchange, ledger, settings)
    for now in sorted(clock):
        odds.now = exchange.now = now
        pipeline.settle(now)
        if pipeline.run(now):
            raise RuntimeError(f"the replay failed at {now}: {ledger.of('run')[-1]}")
        pipeline.settle(now)
    return ledger


def against_closing(ledger: Ledger, closing: dict[str, dict[str, float]]) -> dict[str, float]:
    """Judge fills by the closing odds instead of the score, which is far less noisy.

    `move` is how far fair value had moved in our favour by kick-off, in dollars per contract.
    If filled orders moved against us and unfilled ones didn't, the fills were adversely
    selected: people sold to us because our price had become too good.
    """
    cost = value = 0.0
    moves: dict[bool, list[float]] = {True: [], False: []}
    for order in ledger.orders.values():
        if order["event_id"] not in closing:
            continue
        fair = closing[order["event_id"]][order["contract"]]
        fair = fair if order["side"] == "yes" else 1.0 - fair
        moves[order["filled"] > 0].append(fair - order["fair"])
        cost += order["cost"] + order["fees"]
        value += order["filled"] * fair
    return {
        "expected_return": round(value / cost - 1.0, 4) if cost else 0.0,
        "move_if_filled": round(float(np.mean(moves[True] or [0.0])), 4),
        "move_if_unfilled": round(float(np.mean(moves[False] or [0.0])), 4),
    }


def _group(contract: str) -> str:
    return "match result" if contract in ("home", "draw", "away") else "totals and both-score"


def summary(
    ledger: Ledger,
    bankroll: float,
    closing: dict[str, dict[str, float]],
    resamples: int = 10_000,
) -> dict[str, Any]:
    """Results with a 95% interval from resampling whole matches, since bets in one match move
    together."""
    orders = list(ledger.orders.values())
    paid = [(o, ledger.payouts[i]) for i, o in ledger.orders.items() if i in ledger.payouts]
    unpaid = sum(o["filled"] > 0 for o in orders) - len(paid)

    def result(rows: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        by_match: dict[str, list[float]] = {}
        for order, payout in rows:
            totals = by_match.setdefault(order["event_id"], [0.0, 0.0])
            totals[0] += payout["pnl"]
            totals[1] += order["cost"] + order["fees"]
        if not by_match:
            return {"orders": 0}
        table = np.array(list(by_match.values()))
        rng = np.random.default_rng(0)
        draws = table[rng.integers(0, len(table), (resamples, len(table)))].sum(axis=1)
        low, high = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
        pnl, cost = table.sum(axis=0)
        return {
            "orders": len(rows),
            "matches": len(table),
            "contracts": round(sum(o["filled"] for o, _ in rows)),
            "cost": round(float(cost), 2),
            "fees": round(sum(o["fees"] for o, _ in rows), 2),
            "pnl": round(float(pnl), 2),
            "return_on_cost": round(float(pnl / cost), 4),
            "ci95": [round(float(low), 4), round(float(high), 4)],
        }

    total = peak = worst = 0.0
    for payout in ledger.of("payout"):
        total += payout["pnl"]
        peak = max(peak, total)
        worst = max(worst, peak - total)
    return {
        "label": "replay on recorded prices, not live trading",
        "forecasts": len(ledger.of("forecast")),
        "runs": len(ledger.of("run")),
        "matches_with_orders": len({o["event_id"] for o in orders}),
        "orders_sent": len(orders),
        "orders_by_contract": dict(Counter(o["contract"] for o in orders).most_common()),
        "orders_filled": len(paid),
        "fully_filled": sum(o["filled"] == o["count"] for o, _ in paid),
        "filled_but_unsettled": unpaid,
        "halts": len(ledger.of("switch")),
        "all": result(paid),
        "at_closing_odds": against_closing(ledger, closing),
        "by_group": {
            g: result([r for r in paid if _group(r[0]["contract"]) == g])
            for g in ("match result", "totals and both-score")
        },
        "by_side": {s: result([r for r in paid if r[0]["side"] == s]) for s in ("yes", "no")},
        "max_drawdown": round(worst, 2),
        "max_drawdown_share": round(worst / bankroll, 5),
    }


def with_rule(edge: float, lifetime: int) -> Settings:
    limits: RiskLimits = replace(EXCHANGE.limits, min_edge=edge)
    return replace(
        EXCHANGE,
        sports=tuple(SERIES),
        horizon=timedelta(days=5),
        order_lifetime=timedelta(hours=lifetime),
        limits=limits,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay the trading system on recorded prices")
    parser.add_argument("--football", type=Path, default=Path("data"))
    parser.add_argument("--exchange", type=Path, default=Path("data/kalshi"))
    parser.add_argument(
        "--test", action="store_true", help="run the committed rule on the test months"
    )
    parser.add_argument("--out", type=Path, default=Path("docs/replay.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.CRITICAL)
    recording = load(args.football, args.exchange)
    if args.test:  # the committed rule, once
        settings = with_rule(
            EXCHANGE.limits.min_edge, int(EXCHANGE.order_lifetime.total_seconds() / 3600)
        )
        report = json.loads(args.out.read_text())
        report["test"] = summary(
            replay(recording, settings, SPLIT, END), settings.bankroll, recording.closing
        )
    else:
        variants = {}
        for edge in EDGES:
            for lifetime in LIFETIMES:
                settings = with_rule(edge, lifetime)
                ledger = replay(recording, settings, START, SPLIT)
                variants[f"{edge}/{lifetime}h"] = summary(
                    ledger, settings.bankroll, recording.closing
                )
        report = {
            "matches": sum(len(events) for events in recording.events.values()),
            "matches_with_markets": len(recording.listings),
            "markets": sum(len(items) for items in recording.listings.values()),
            "recorded_trades": sum(len(tape.time) for tape in recording.tapes.values()),
            "recorded_contracts": int(sum(t.count.sum() for t in recording.tapes.values())),
            "development": variants,
        }
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
