"""REPLAY, not live trading: rest orders on Kalshi and hedge every fill on Polymarket.

Both exchanges list the same contract, so 1 YES here and 1 NO there pay $1 whatever happens. If
the two together cost less than $1 after all fees, the difference is locked in and the score no
longer matters. Fair value needs no model: it is what the other exchange pays right now.

The rule. Every few seconds, work out what a hedge would bring on Polymarket. Bid on Kalshi for
that price, less both fees and a minimum profit. When the bid fills, sell the same contract on
Polymarket at once.

What the replay assumes:
  * A quote is based on Polymarket as it was ``feed_delay`` seconds before the quote was sent.
  * A bid fills only when somebody later sells on Kalshi *below* our price, for at most half of
    the printed size. We pay our own price and the maker fee.
  * There is no order book in the recordings, so the hedge is worked off against real later sales
    on Polymarket: half of each, at its printed price, plus today's taker fee.
  * What is still not hedged at the start of the match is held to the end and wins or loses.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecaster.contracts import fee
from forecaster.goals import Array

SPLIT = datetime(2025, 12, 1, tzinfo=UTC)
SETTLE_AFTER = 3 * 3600.0  # seconds from the start of a match until the payout can be reused


@dataclass(frozen=True)
class Rule:
    """Prices are dollars per contract, times are seconds, sizes are contracts."""

    min_profit: float = 0.04  # after both fees, at the price the hedge was last seen
    max_gap: float = 0.12  # a larger one is more likely to be a wrong match
    max_spread: float = 0.05  # on Polymarket
    max_age: float = 3600.0  # of Polymarket's last buy and last sale
    cycle: float = 10.0
    feed_delay: float = 3.0
    hedge_delay: float = 2.0
    hedge_slip: float = 0.0  # dollars lost against the printed price, for the stress test
    participation: float = 0.5
    max_unhedged: float = 500.0  # per contract
    max_match: float = 2000.0  # over all contracts of a match
    maker_fee: float = 0.0175  # Kalshi, resting orders
    taker_fee: float = 0.05  # Polymarket, sports, since 10 July 2026. It was 0 in this period
    stop_before: float = 300.0  # no quotes in the last minutes before the start
    max_move: float = 0.12  # in the last hours. The match may have started early, or there is news
    watch: float = 4 * 3600.0


RULE = Rule()


@dataclass(frozen=True)
class Trades:
    """Prices of one outcome, in time order. ``buy`` is True if the taker bought that outcome."""

    time: Array
    price: Array
    count: Array
    buy: np.ndarray[Any, np.dtype[np.bool_]]

    def mirrored(self) -> Trades:
        """The same trades seen as prices of the opposite outcome."""
        return Trades(self.time, 1.0 - self.price, self.count, ~self.buy)


@dataclass(frozen=True)
class Contract:
    name: str
    match: str
    group: str  # sport and kind of contract
    start: float
    result: float  # 1.0 if the outcome happened
    kalshi: tuple[Trades, ...]  # one order book each: a two-team match has one per team
    polymarket: Trades


@dataclass(frozen=True)
class Fill:
    contract: Contract
    side: int  # 1: bought the outcome. -1: bought its opposite
    time: float
    price: float
    count: float


@dataclass(frozen=True)
class Position:
    """One fill with its hedge. Money in dollars."""

    fill: Fill
    cost: float  # paid on Kalshi, with the fee
    hedged: float  # contracts
    received: float  # from the hedge, after its fee

    @property
    def capital(self) -> float:
        """Cash tied up on both exchanges: selling an outcome costs $1 less its price."""
        return self.cost + self.hedged - self.received

    @property
    def locked(self) -> float:
        """Profit of the hedged part alone, whatever the score."""
        return self.received - self.cost * self.hedged / self.fill.count

    def profit(self, value: float) -> float:
        """If the outcome we bought is worth ``value``. A full hedge doesn't depend on it."""
        return self.received + (self.fill.count - self.hedged) * value - self.cost


def _latest(trades: Trades, wanted: Any, at: Array) -> tuple[Array, Array]:
    """Price and age of the last ``wanted`` trade strictly before each time."""
    time, price = trades.time[wanted], trades.price[wanted]
    if not len(time):
        return np.full(len(at), np.nan), np.full(len(at), np.inf)
    i = np.searchsorted(time, at) - 1
    known = i >= 0
    i = np.maximum(i, 0)
    return np.where(known, price[i], np.nan), np.where(known, at - time[i], np.inf)


def bids(contract: Contract, side: int, rule: Rule, at: Array) -> Array:
    """Our bid for an outcome in a quote sent at each time in ``at``. NaN means no bid."""
    reference = contract.polymarket if side == 1 else contract.polymarket.mirrored()
    seen = at - rule.feed_delay
    bid, bid_age = _latest(reference, ~reference.buy, seen)
    ask, ask_age = _latest(reference, reference.buy, seen)
    worth = bid - fee_of(bid, rule.taker_fee) - fee_of(bid, rule.maker_fee) - rule.min_profit
    limit = np.floor(worth * 100.0 + 1e-6) / 100.0
    good = (np.maximum(bid_age, ask_age) < rule.max_age) & (np.abs(ask - bid) < rule.max_spread)
    return np.where(good, limit, np.nan)


def fee_of(price: Array, rate: float) -> Array:
    return rate * price * (1.0 - price)


def stop_time(contract: Contract, rule: Rule) -> float:
    """When to stop quoting: just before the start, or at the first trade of the last hours that is
    far from the price before them. It uses only what was known by then."""
    market, end = contract.polymarket, contract.start - rule.stop_before
    watch = int(np.searchsorted(market.time, contract.start - rule.watch))
    if watch == 0:
        return end
    base = float(np.median(market.price[max(0, watch - 20) : watch]))
    moved = np.flatnonzero(np.abs(market.price[watch:] - base) > rule.max_move)
    return min(end, float(market.time[watch + moved[0]])) if len(moved) else end


def fills(contract: Contract, rule: Rule) -> list[Fill]:
    """Sales on Kalshi below our bid, on either side of the contract."""
    found = []
    stop = stop_time(contract, rule)
    for side in (1, -1):
        for book in contract.kalshi:
            trades = book if side == 1 else book.mirrored()
            inside = (trades.price > 0.03) & (trades.price < 0.97)
            sales = np.flatnonzero(~trades.buy & inside)
            time, price = trades.time[sales], trades.price[sales]
            quoted = np.floor(time / rule.cycle) * rule.cycle
            quoted = np.where(time - quoted < 1.0, quoted - rule.cycle, quoted)  # still on its way
            limit = bids(contract, side, rule, quoted)
            ask, _ = _latest(trades, trades.buy, quoted)
            limit = np.where(ask <= limit + 1e-9, ask - 0.01, limit)  # never take, only rest
            reference = contract.polymarket if side == 1 else contract.polymarket.mirrored()
            hedge, _ = _latest(reference, ~reference.buy, quoted - rule.feed_delay)
            size = np.floor(rule.participation * trades.count[sales])
            ok = (
                (price < limit - 1e-9)
                & (limit > 0.02)
                & (hedge - limit < rule.max_gap)
                & (size > 0.0)
                & (time < stop)
            )
            found += [
                Fill(contract, side, float(time[i]), float(limit[i]), float(size[i]))
                for i in np.flatnonzero(ok)
            ]
    return found


def trade(contracts: Iterable[Contract], rule: Rule = RULE) -> list[Position]:
    """Apply the size limits in time order, and hedge each fill."""
    net: dict[str, float] = defaultdict(float)
    traded: dict[str, float] = defaultdict(float)
    used: dict[str, Array] = {}
    positions = []
    for fill in sorted((f for c in contracts for f in fills(c, rule)), key=lambda f: f.time):
        contract, side = fill.contract, fill.side
        room = min(
            rule.max_unhedged - side * net[contract.name],
            rule.max_match - traded[contract.match],
        )
        count = min(fill.count, room)
        if count <= 0.0:
            continue
        fill = replace(fill, count=count)
        market = contract.polymarket if side == 1 else contract.polymarket.mirrored()
        taken = used.setdefault(contract.name, np.zeros(len(market.time)))
        left, received = count, 0.0
        first = int(np.searchsorted(market.time, fill.time + rule.hedge_delay))
        for i in first + np.flatnonzero(~market.buy[first:]):
            size = min(left, float(np.floor(rule.participation * market.count[i]) - taken[i]))
            if size > 0.0:
                price = float(market.price[i])
                received += size * (price - rule.hedge_slip - fee(price, rule.taker_fee))
                taken[i] += size
                left -= size
            if left <= 0.0:
                break
        cost = count * (fill.price + fee(fill.price, rule.maker_fee))
        net[contract.name] += side * left
        traded[contract.match] += count
        positions.append(Position(fill, cost, count - left, received))
    return positions


def closing_value(position: Position) -> float:
    """What the outcome we bought was worth at Polymarket's last price before the match."""
    price = float(position.fill.contract.polymarket.price[-1])
    return price if position.fill.side == 1 else 1.0 - price


def final_value(position: Position) -> float:
    result = position.fill.contract.result
    return result if position.fill.side == 1 else 1.0 - result


def peak_capital(positions: Sequence[Position]) -> float:
    """The most cash that was tied up at one time. Nothing is reused before the payout."""
    flows = [(p.fill.time, p.capital) for p in positions]
    flows += [(p.fill.contract.start + SETTLE_AFTER, -p.capital) for p in positions]
    flows.sort()
    return float(np.cumsum([amount for _, amount in flows]).max())


def sharpe(daily: Array) -> float | None:
    """Yearly Sharpe ratio of daily dollars. Sport is played on every day of the year."""
    if len(daily) < 20 or np.ptp(daily) == 0.0:
        return None
    return round(float(daily.mean() / daily.std(ddof=1) * np.sqrt(365.0)), 2)


def summary(positions: Sequence[Position], resamples: int = 10_000) -> dict[str, Any]:
    """Results by final score. Profit counts on the day the match starts, and days without a
    trade count as zero."""
    if not positions:
        return {"fills": 0}
    profit = np.array([p.profit(final_value(p)) for p in positions])
    close = np.array([p.profit(closing_value(p)) for p in positions])
    cost = np.array([p.cost for p in positions])
    contracts = sum(p.fill.count for p in positions)
    _, match = np.unique([p.fill.contract.match for p in positions], return_inverse=True)
    by_match = np.zeros((match.max() + 1, 2))
    np.add.at(by_match, match, np.stack([profit, cost], axis=1))
    rng = np.random.default_rng(0)
    draws = np.array(
        [by_match[rng.integers(0, len(by_match), len(by_match))].sum(0) for _ in range(resamples)]
    )
    day = np.array([int(p.fill.contract.start // 86400) for p in positions])
    daily: Array = np.bincount(day - day.min(), weights=profit).astype(np.float64)
    running = np.cumsum(daily)
    drawdown = float((np.maximum.accumulate(np.maximum(running, 0.0)) - running).max())
    capital = peak_capital(positions)
    low, high = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
    best = np.sort(daily)
    again = [sharpe(rng.choice(daily, len(daily))) or 0.0 for _ in range(resamples)]
    enough = sharpe(daily) is not None
    return {
        "fills": len(positions),
        "matches": len(by_match),
        "days": len(daily),
        "contracts": round(contracts),
        "hedged_share": round(sum(p.hedged for p in positions) / contracts, 3),
        "locked_profit": round(sum(p.locked for p in positions), 2),
        "cost": round(float(cost.sum()), 2),
        "profit": round(float(profit.sum()), 2),
        "profit_at_close": round(float(close.sum()), 2),
        "return": round(float(profit.sum() / cost.sum()), 4),
        "ci95": [round(float(low), 4), round(float(high), 4)],
        "daily_sharpe": sharpe(daily),
        "sharpe_ci95": [round(float(x), 2) for x in np.percentile(again, [2.5, 97.5])]
        if enough
        else None,
        "days_won_lost": [int((daily > 0.0).sum()), int((daily < 0.0).sum())],
        "winning_matches": round(float((by_match[:, 0] > 0.0).mean()), 3),
        "max_drawdown": round(drawdown, 2),
        "peak_capital": round(capital, 2),
        "profit_without_best_5_days": round(float(best[:-5].sum()), 2),
    }


def load(folder: Path, seen: bool) -> list[Contract]:
    """What scripts/fetch_hedge.py wrote. ``seen`` picks the contracts that the rule was developed
    on, otherwise only the ones kept for the test are read."""
    table = pd.read_parquet(folder / "contracts.parquet")
    table = table[table["seen"] == seen]
    names = [("name", "in", table["name"].tolist())]

    def tapes(file: str, keys: list[str]) -> dict[Any, Trades]:
        rows = pd.read_parquet(folder / file, filters=names)
        return {
            key: Trades(*(part[c].to_numpy() for c in ("time", "price", "count", "buy")))
            for key, part in rows.groupby(keys, sort=False)
        }

    kalshi: dict[str, list[Trades]] = defaultdict(list)
    for (name, _), trades in tapes("kalshi.parquet", ["name", "book"]).items():
        kalshi[name].append(trades)
    polymarket = tapes("polymarket.parquet", ["name"])
    return [
        Contract(
            row["name"],
            row["match"],
            row["group"],
            row["start"],
            row["result"],
            tuple(kalshi[row["name"]]),
            polymarket[(row["name"],)],
        )
        for row in table.to_dict("records")
        if row["name"] in kalshi and (row["name"],) in polymarket
    ]


def report(contracts: Sequence[Contract], rule: Rule) -> dict[str, Any]:
    positions = trade(contracts, rule)
    groups = sorted({c.group for c in contracts})
    return {
        "contracts_offered": len(contracts),
        "matches_offered": len({c.match for c in contracts}),
        **summary(positions),
        "by_group": {
            g: summary([p for p in positions if p.fill.contract.group == g]) for g in groups
        },
    }


VARIANTS = {
    **{f"profit {m:.2f}": {"min_profit": m} for m in (0.01, 0.02, 0.03, 0.05)},
    "every 5 s": {"cycle": 5.0, "feed_delay": 1.0},
    "every 30 s": {"cycle": 30.0},
    "every 60 s": {"cycle": 60.0},
    "hedge after 30 s": {"hedge_delay": 30.0},
    "hedge after 5 min": {"hedge_delay": 300.0},
    "hedge 1 cent worse": {"hedge_slip": 0.01},
    "hedge 2 cents worse": {"hedge_slip": 0.02},
    "a quarter of each trade": {"participation": 0.25},
    "no fee on Polymarket": {"taker_fee": 0.0},
    "match limit 500": {"max_match": 500.0},
    "match limit 1000": {"max_match": 1000.0},
    "no stop after a move": {"max_move": 1.0},
    "no match limit": {"max_match": 1e9},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("development", "test"))
    parser.add_argument("--data", type=Path, default=Path("data/hedge"))
    parser.add_argument("--out", type=Path, default=Path("docs/hedged.json"))
    args = parser.parse_args()
    contracts = load(args.data, seen=args.part == "development")
    result: dict[str, Any] = {"rule": asdict(RULE), "chosen": report(contracts, RULE)}
    result["variants"] = {  # for the test these show how fragile the result is, not a new choice
        name: summary(trade(contracts, replace(RULE, **change)))
        for name, change in VARIANTS.items()
    }
    done = json.loads(args.out.read_text()) if args.out.exists() else {}
    done["label"] = "replay on recorded prices, not live trading"
    done[args.part] = result
    args.out.write_text(json.dumps(done, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
