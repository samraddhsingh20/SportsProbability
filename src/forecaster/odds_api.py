"""The Odds API client: bookmaker prices in, final scores for settlement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://api.the-odds-api.com/v4/sports"
TIMEOUT = (5, 15)


class ApiError(RuntimeError):
    """A failed request, described without its URL, because the URL holds the API key."""


def retrying_session() -> requests.Session:
    """Retry reads only. Orders are never retried blindly."""
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def parse_time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


@dataclass(frozen=True)
class Book:
    """One bookmaker's decimal prices for one match."""

    updated: datetime
    h2h: tuple[float, float, float] | None = None  # home, draw, away
    totals: Mapping[float, tuple[float, float]] = field(default_factory=dict)  # line: over, under


@dataclass(frozen=True)
class Event:
    id: str
    sport: str
    commence: datetime
    home: str
    away: str
    books: Mapping[str, Book]


def _parse_book(raw: Mapping[str, Any], home: str, away: str) -> Book | None:
    h2h: tuple[float, float, float] | None = None
    totals: dict[float, tuple[float, float]] = {}
    updates: list[datetime] = []
    for market in raw.get("markets", []):
        updated = market.get("last_update") or raw.get("last_update")
        if updated is None:
            continue
        outcomes = market["outcomes"]
        if market["key"] == "h2h":
            prices = {o["name"]: float(o["price"]) for o in outcomes}
            if {home, away, "Draw"} <= prices.keys():
                h2h = (prices[home], prices["Draw"], prices[away])
                updates.append(parse_time(updated))
        elif market["key"] == "totals":
            sides: dict[float, dict[str, float]] = {}
            for o in outcomes:
                sides.setdefault(float(o["point"]), {})[o["name"]] = float(o["price"])
            for line, pair in sides.items():
                if {"Over", "Under"} <= pair.keys():
                    totals[line] = (pair["Over"], pair["Under"])
                    updates.append(parse_time(updated))
    # The oldest market decides, so a book is only as fresh as its stalest price.
    return Book(min(updates), h2h, totals) if updates else None


def parse_event(raw: Mapping[str, Any]) -> Event:
    home, away = raw["home_team"], raw["away_team"]
    books = {b["key"]: _parse_book(b, home, away) for b in raw.get("bookmakers", [])}
    return Event(
        id=raw["id"],
        sport=raw["sport_key"],
        commence=parse_time(raw["commence_time"]),
        home=home,
        away=away,
        books={key: book for key, book in books.items() if book is not None},
    )


class OddsClient:
    def __init__(self, api_key: str, session: requests.Session | None = None) -> None:
        if not api_key:
            raise ApiError("THE_ODDS_API_KEY is not set")
        self._key = api_key
        self._session = session or retrying_session()
        self.quota_remaining: str | None = None

    def _get(self, path: str, **params: str) -> list[dict[str, Any]]:
        try:
            response = self._session.get(
                f"{BASE_URL}/{path}", params={"apiKey": self._key, **params}, timeout=TIMEOUT
            )
        except requests.RequestException as error:
            raise ApiError(f"GET {path}: {type(error).__name__}") from None
        self.quota_remaining = response.headers.get("x-requests-remaining", self.quota_remaining)
        if response.status_code != 200:
            raise ApiError(f"GET {path}: HTTP {response.status_code}")
        payload: list[dict[str, Any]] = response.json()
        return payload

    def events(self, sport: str) -> list[Event]:
        """Upcoming matches with prices. Costs 4 quota units (2 markets, 2 regions)."""
        raw = self._get(
            f"{sport}/odds", regions="eu,us_ex", markets="h2h,totals", oddsFormat="decimal"
        )
        return [parse_event(item) for item in raw]

    def final_scores(self, sport: str) -> dict[str, tuple[int, int]]:
        """Final (home, away) scores of the last three days. Costs 2 quota units."""
        finals = {}
        for item in self._get(f"{sport}/scores", daysFrom="3"):
            if item.get("completed") and item.get("scores"):
                by_team = {s["name"]: int(s["score"]) for s in item["scores"]}
                finals[item["id"]] = (by_team[item["home_team"]], by_team[item["away_team"]])
        return finals
