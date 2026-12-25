"""What the pipeline needs from any place that sells contracts, and the paper version of it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

from forecaster.odds_api import ApiError, Event

# In order of preference. Polymarket is an exchange, and its price moves all day.
REFERENCE_BOOKS = ("polymarket", "pinnacle", "market_average")
Side = Literal["yes", "no"]


class Rejected(ApiError):
    """The venue definitely did not accept the order. Any other ApiError leaves that open."""


class Crossed(Rejected):
    """A resting order was refused because it would have traded at once: the price has moved."""


@dataclass(frozen=True)
class Quote:
    """One side of one contract. Prices are what this side costs, in dollars per $1 payoff."""

    market: str
    contract: str
    side: Side
    ask: float | None = None
    size: float = float("inf")
    source: str = ""  # the bookmaker, if there is one


@dataclass(frozen=True)
class Order:
    order_id: str  # chosen by us, so that sending twice can't trade twice
    market: str
    contract: str
    side: Side
    limit: float
    count: int
    expires: datetime | None  # None: fill now or not at all


@dataclass(frozen=True)
class Report:
    """The venue's view of one order."""

    order_id: str
    venue_id: str
    status: Literal["resting", "done"]
    filled: float
    cost: float  # dollars, without fees
    fees: float


class Venue(Protocol):
    name: str
    fee_rate: float  # what our own orders pay: the maker rate where they can rest
    tick: float | None  # None: only the quoted price can be traded, and nothing can rest

    def is_open(self) -> bool: ...

    def quotes(self, event: Event) -> Sequence[Quote]: ...

    def submit(self, order: Order) -> Report: ...

    def cancel(self, venue_id: str) -> None: ...

    def reports(self, since: datetime) -> list[Report] | None:
        """Every order created since, or None if the venue keeps no records."""
        ...

    def positions(self) -> dict[str, float]:
        """Net contracts per unsettled market: YES positive, NO negative."""
        ...

    def payouts(self, markets: Sequence[str]) -> dict[str, float] | None:
        """Dollars paid per YES contract in settled markets, or None to settle from scores."""
        ...


class PaperVenue:
    """Decimal odds o are a contract that costs 1/o and pays $1. Uses the cheapest book."""

    name = "paper"
    fee_rate = 0.0
    tick: float | None = None

    def is_open(self) -> bool:
        return True

    def quotes(self, event: Event) -> list[Quote]:
        best: dict[str, Quote] = {}
        for key, book in event.books.items():
            if key in REFERENCE_BOOKS:  # never trade against the price that defines fair value
                continue
            odds_by_contract = dict(zip(("home", "draw", "away"), book.h2h or (), strict=False))
            if 2.5 in book.totals:
                odds_by_contract["over_2.5"], odds_by_contract["under_2.5"] = book.totals[2.5]
            for contract, odds in odds_by_contract.items():
                ask = 1.0 / odds
                held = best.get(contract)
                if held is None or held.ask is None or ask < held.ask:
                    market = f"{event.id}:{contract}"
                    best[contract] = Quote(market, contract, "yes", ask, source=key)
        return list(best.values())

    def submit(self, order: Order) -> Report:
        return Report(order.order_id, "", "done", order.count, order.count * order.limit, 0.0)

    def cancel(self, venue_id: str) -> None:
        raise Rejected("paper orders never rest")

    def reports(self, since: datetime) -> None:
        return None

    def positions(self) -> dict[str, float]:
        return {}

    def payouts(self, markets: Sequence[str]) -> None:
        return None
