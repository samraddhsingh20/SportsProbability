"""Where contracts are bought. Neither venue can spend real money.

PaperVenue fills at real quoted bookmaker prices, in simulation. KalshiDemoVenue sends real
orders over REST to Kalshi's demo exchange, which uses play money. The demo address is a
constant with no override, so there is no setting that turns this into live trading.
"""

from __future__ import annotations

import base64
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Protocol

import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from forecaster.odds_api import TIMEOUT, ApiError, Event, retrying_session

REFERENCE_BOOK = "pinnacle"


@dataclass(frozen=True)
class Offer:
    """A price at which a YES contract can be bought, in dollars per $1 payoff."""

    contract: str
    price: float
    source: str  # bookmaker key or exchange ticker
    size: float = float("inf")


@dataclass(frozen=True)
class Fill:
    status: str  # filled, unfilled or duplicate
    count: float
    price: float


class Venue(Protocol):
    name: str
    fee_rate: float

    def offers(self, event: Event) -> list[Offer]: ...

    def buy(self, offer: Offer, count: int, order_id: str) -> Fill: ...


class PaperVenue:
    """Decimal odds o are a contract that costs 1/o and pays $1. Uses the cheapest book."""

    name = "paper"
    fee_rate = 0.0

    def offers(self, event: Event) -> list[Offer]:
        best: dict[str, Offer] = {}
        for key, book in event.books.items():
            if key == REFERENCE_BOOK:  # never trade against the price that defines fair value
                continue
            quotes = dict(zip(("home", "draw", "away"), book.h2h or (), strict=False))
            if 2.5 in book.totals:
                quotes["over_2.5"], quotes["under_2.5"] = book.totals[2.5]
            for contract, odds in quotes.items():
                offer = Offer(contract, 1.0 / odds, key)
                if contract not in best or offer.price < best[contract].price:
                    best[contract] = offer
        return list(best.values())

    def buy(self, offer: Offer, count: int, order_id: str) -> Fill:
        return Fill("filled", count, offer.price)


def normalise(name: str) -> str:
    """Fold case and accents, and drop club suffixes, for exact comparison of team names."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = "".join(c if c.isalnum() else " " for c in text).split()
    return " ".join(w for w in words if w not in {"fc", "afc", "cf"})


class KalshiDemoVenue:
    HOST = "https://demo-api.kalshi.co"
    PREFIX = "/trade-api/v2"
    SERIES = {"soccer_epl": "KXEPLGAME"}
    name = "kalshi-demo"
    fee_rate = 0.07

    def __init__(
        self, key_id: str, private_key_pem: str, session: requests.Session | None = None
    ) -> None:
        key = serialization.load_pem_private_key(private_key_pem.encode(), password=None)
        if not isinstance(key, rsa.RSAPrivateKey):
            raise ValueError("expected an RSA private key")
        self._key_id, self._key = key_id, key
        self._session = session or retrying_session()
        self._markets: dict[str, list[dict[str, Any]]] = {}

    def _headers(self, method: str, path: str) -> dict[str, str]:
        """RSA-PSS over timestamp + method + path, where path excludes the query string."""
        timestamp = str(int(time.time() * 1000))
        signature = self._key.sign(
            (timestamp + method + path).encode(),
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
            hashes.SHA256(),
        )
        return {
            "KALSHI-ACCESS-KEY": self._key_id,
            "KALSHI-ACCESS-TIMESTAMP": timestamp,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
        }

    def _request(self, method: str, endpoint: str, **kwargs: Any) -> requests.Response:
        path = self.PREFIX + endpoint
        try:
            return self._session.request(
                method,
                self.HOST + path,
                headers=self._headers(method, path),
                timeout=TIMEOUT,
                **kwargs,
            )
        except requests.RequestException as error:
            raise ApiError(f"{method} {endpoint}: {type(error).__name__}") from None

    def _open_markets(self, series: str) -> list[dict[str, Any]]:
        if series not in self._markets:
            markets: list[dict[str, Any]] = []
            cursor = ""
            while True:
                params = {"series_ticker": series, "status": "open", "limit": 1000}
                if cursor:
                    params["cursor"] = cursor
                response = self._request("GET", "/markets", params=params)
                if response.status_code != 200:
                    raise ApiError(f"GET /markets: HTTP {response.status_code}")
                page = response.json()
                markets += page["markets"]
                cursor = page.get("cursor") or ""
                if not cursor:
                    break
            self._markets[series] = markets
        return self._markets[series]

    def offers(self, event: Event) -> list[Offer]:
        """Match on both team names exactly. An unmatched fixture is skipped, never guessed."""
        series = self.SERIES.get(event.sport)
        if series is None:
            return []
        wanted = {normalise(event.home): "home", normalise(event.away): "away", "tie": "draw"}
        fixtures: dict[str, dict[str, dict[str, Any]]] = {}
        for market in self._open_markets(series):
            side = normalise(market["yes_sub_title"])
            fixtures.setdefault(market["event_ticker"], {})[side] = market
        # The reverse fixture has the same teams, so more than one match is ambiguous.
        matches = [sides for sides in fixtures.values() if sides.keys() == wanted.keys()]
        if len(matches) != 1:
            return []
        offers = []
        for side, market in matches[0].items():
            price = float(market.get("yes_ask_dollars") or 0.0)
            size = float(market.get("yes_ask_size_fp") or 0.0)
            if 0.0 < price < 1.0 and size >= 1.0:
                offers.append(Offer(wanted[side], price, market["ticker"], size))
        return offers

    def buy(self, offer: Offer, count: int, order_id: str) -> Fill:
        """Immediate-or-cancel limit buy. The same order_id can never fill twice."""
        response = self._request(
            "POST",
            "/portfolio/events/orders",
            json={
                "ticker": offer.source,
                "side": "bid",
                "count": str(count),
                "price": f"{offer.price:.4f}",
                "time_in_force": "immediate_or_cancel",
                "self_trade_prevention_type": "taker_at_cross",
                "client_order_id": order_id,
            },
        )
        if response.status_code == 409:
            return Fill("duplicate", 0.0, offer.price)
        if response.status_code != 201:
            raise ApiError(f"order rejected: HTTP {response.status_code}")
        body = response.json()
        filled = float(body["fill_count"])
        price = float(body.get("average_fill_price") or offer.price)
        return Fill("filled" if filled > 0 else "unfilled", filled, price)
