"""Kalshi, a regulated exchange for binary contracts: signed REST orders and account reads.

The same client can reach the demo exchange (play money) and the real one. The real one is
locked behind `authorise_live`, which nothing in this repository calls with valid answers, and
which refuses every country that has not been checked. See docs/LIVE_TRADING.md first.
"""

from __future__ import annotations

import base64
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime
from typing import Any, Literal

import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from forecaster.contracts import PAYOFFS
from forecaster.odds_api import TIMEOUT, ApiError, Event, retrying_session
from forecaster.teams import canonical
from forecaster.venues import Crossed, Order, Quote, Rejected, Report, Side

HOSTS = {"demo": "https://demo-api.kalshi.co", "live": "https://external-api.kalshi.com"}
PREFIX = "/trade-api/v2"
SERIES = {
    "soccer_epl": "KXEPL",
    "soccer_spain_la_liga": "KXLALIGA",
    "soccer_italy_serie_a": "KXSERIEA",
    "soccer_germany_bundesliga": "KXBUNDESLIGA",
    "soccer_france_ligue_one": "KXLIGUE1",
}

LIVE_PHRASE = "I accept that this trades real money"
# Kalshi's member agreement of 17 June 2026 bars users in India, among other places. Only a
# country that someone has checked belongs here.
PERMITTED_JURISDICTIONS = frozenset({"US"})


def authorise_live(env: Mapping[str, str]) -> None:
    """Raise unless every condition for real-money trading was set on purpose."""
    country = env.get("TRADER_JURISDICTION", "").strip().upper()
    if country not in PERMITTED_JURISDICTIONS:
        raise PermissionError(
            f"live trading is not permitted from {country or 'an unstated country'}: "
            "see docs/LIVE_TRADING.md"
        )
    if env.get("LIVE_TRADING") != LIVE_PHRASE:
        raise PermissionError("live trading is off: see docs/LIVE_TRADING.md")


def contract_of(series: str, market: Mapping[str, Any], home: str, away: str) -> str | None:
    """Which payoff a market is, or None if this system can't price it."""
    title = str(market["yes_sub_title"])
    if series.endswith("GAME"):
        return {"tie": "draw", canonical(home): "home", canonical(away): "away"}.get(
            canonical(title)
        )
    if series.endswith("BTTS"):
        return "btts"
    line = re.match(r"Over (\d+\.5) goals", title)
    name = f"over_{line[1]}" if line else ""
    return name if name in PAYOFFS else None


def event_date(event_ticker: str) -> date | None:
    """KXEPLGAME-25DEC02BOUEVE is played on 2 December 2025, in US Eastern time."""
    match = re.match(r"[^-]+-(\d{2}[A-Z]{3}\d{2})", event_ticker)
    try:
        return datetime.strptime(match[1].title(), "%y%b%d").date() if match else None
    except ValueError:
        return None


def both_sides(
    market: str, contract: str, yes: tuple[float, float], no: tuple[float, float]
) -> list[Quote]:
    """A YES and a NO quote from the (price, size) offered on each side. Price 0 is no offer."""
    result = []
    sides: tuple[tuple[Side, tuple[float, float]], ...] = (("yes", yes), ("no", no))
    for side, (price, size) in sides:
        offered = 0.0 < price < 1.0 and size > 0.0
        result.append(
            Quote(market, contract, side, price if offered else None, size if offered else 0.0)
        )
    return result


class KalshiVenue:
    # Resting orders pay a quarter of the 0.07 that takers pay, in the series that charge makers
    # at all: https://kalshi.com/docs/kalshi-fee-schedule.pdf (7 July 2026). Every resting order
    # is sent as post-only, so the taker fee never applies.
    fee_rate = 0.0175
    tick: float | None = 0.01

    def __init__(
        self,
        key_id: str,
        private_key_pem: str,
        environment: Literal["demo", "live"] = "demo",
        session: requests.Session | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if environment != "demo":
            authorise_live(env or {})
        self.name = f"kalshi-{environment}"
        self._host = HOSTS[environment]
        key = serialization.load_pem_private_key(private_key_pem.encode(), password=None)
        if not isinstance(key, rsa.RSAPrivateKey):
            raise ValueError("expected an RSA private key")
        self._key_id, self._key = key_id, key
        self._session = session or retrying_session()
        self._listed: dict[str, list[dict[str, Any]]] = {}

    # Transport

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
        path = PREFIX + endpoint
        try:
            return self._session.request(
                method,
                self._host + path,
                headers=self._headers(method, path),
                timeout=TIMEOUT,
                **kwargs,
            )
        except requests.RequestException as error:
            raise ApiError(f"{method} {endpoint}: {type(error).__name__}") from None

    def _get(self, endpoint: str, **params: str | int) -> dict[str, Any]:
        response = self._request("GET", endpoint, params=params)
        if response.status_code != 200:
            raise ApiError(f"GET {endpoint}: HTTP {response.status_code}")
        body: dict[str, Any] = response.json()
        return body

    def _pages(self, endpoint: str, key: str, **params: str | int) -> Iterator[dict[str, Any]]:
        cursor = ""
        while True:
            page = self._get(endpoint, **params, **({"cursor": cursor} if cursor else {}))
            yield from page[key]
            cursor = page.get("cursor") or ""
            if not cursor:
                return

    # Market data

    def is_open(self) -> bool:
        status = self._get("/exchange/status")
        return bool(status["exchange_active"] and status["trading_active"])

    def _open_markets(self, series: str) -> list[dict[str, Any]]:
        if series not in self._listed:
            self._listed[series] = list(
                self._pages("/markets", "markets", series_ticker=series, status="open", limit=1000)
            )
        return self._listed[series]

    def quotes(self, event: Event) -> list[Quote]:
        """Match on both team names and the date. An unmatched fixture is skipped, not guessed."""
        base = SERIES.get(event.sport)
        if base is None:
            return []
        wanted = {canonical(event.home), canonical(event.away), "tie"}
        fixtures: dict[str, set[str]] = {}
        for market in self._open_markets(base + "GAME"):
            names = fixtures.setdefault(market["event_ticker"], set())
            names.add(canonical(market["yes_sub_title"]))
        matches = []
        for ticker, names in fixtures.items():
            played = event_date(ticker)
            near = played is not None and abs((played - event.commence.date()).days) <= 1
            if names == wanted and near:
                matches.append(ticker.split("-", 1)[1])
        if len(matches) != 1:
            return []
        quotes = []
        for series in (base + "GAME", base + "TOTAL", base + "BTTS"):
            for market in self._open_markets(series):
                if market["event_ticker"] != f"{series}-{matches[0]}":
                    continue
                contract = contract_of(series, market, event.home, event.away)
                if contract is not None:
                    quotes += both_sides(
                        market["ticker"],
                        contract,
                        (_number(market, "yes_ask_dollars"), _number(market, "yes_ask_size_fp")),
                        # A NO offer is a resting YES bid seen from the other side.
                        (_number(market, "no_ask_dollars"), _number(market, "yes_bid_size_fp")),
                    )
        return quotes

    def payouts(self, markets: Sequence[str]) -> dict[str, float]:
        """Includes the partial payouts Kalshi makes when, say, a match is postponed."""
        paid = {}
        for start in range(0, len(markets), 100):
            tickers = ",".join(markets[start : start + 100])
            for market in self._pages("/markets", "markets", tickers=tickers, limit=1000):
                value = market.get("settlement_value_dollars")
                if market.get("status") == "finalized" and value not in (None, ""):
                    paid[market["ticker"]] = float(value)
        return paid

    # Orders

    def submit(self, order: Order) -> Report:
        """Limit order. Everything is stated from the YES side: buying NO at c is selling YES
        at 1 - c. The same order_id can never be accepted twice."""
        yes_price = order.limit if order.side == "yes" else 1.0 - order.limit
        body: dict[str, str | int | bool] = {
            "ticker": order.market,
            "side": "bid" if order.side == "yes" else "ask",
            "count": str(order.count),
            "price": f"{yes_price:.4f}",
            "time_in_force": "good_till_canceled" if order.expires else "immediate_or_cancel",
            "self_trade_prevention_type": "taker_at_cross",
            "client_order_id": order.order_id,
        }
        if order.expires:
            body["expiration_time"] = int(order.expires.timestamp())
            body["cancel_order_on_pause"] = True
            body["post_only"] = True
        response = self._request("POST", "/portfolio/events/orders", json=body)
        if response.status_code == 409 or response.status_code >= 500:
            # Accepted earlier, or nobody knows. Reconciliation finds out which.
            raise ApiError(f"order state unknown: HTTP {response.status_code}")
        if response.status_code == 400 and "post only cross" in response.text:
            raise Crossed("the price moved, so a resting order would have traded at once")
        if response.status_code != 201:
            raise Rejected(f"order rejected: HTTP {response.status_code}")
        answer = response.json()
        filled, left = float(answer["fill_count"]), float(answer["remaining_count"])
        yes_paid = float(answer.get("average_fill_price") or 0.0)
        unit = yes_paid if order.side == "yes" else 1.0 - yes_paid
        return Report(
            order.order_id,
            answer["order_id"],
            "resting" if left > 0 and order.expires else "done",
            filled,
            filled * unit if filled else 0.0,
            filled * float(answer.get("average_fee_paid") or 0.0),
        )

    def cancel(self, venue_id: str) -> None:
        response = self._request("DELETE", f"/portfolio/events/orders/{venue_id}")
        if response.status_code not in (200, 404):  # 404: already filled, expired or cancelled
            raise ApiError(f"cancel failed: HTTP {response.status_code}")

    def reports(self, since: datetime) -> list[Report]:
        rows = self._pages("/portfolio/orders", "orders", min_ts=int(since.timestamp()), limit=1000)
        return [
            Report(
                row.get("client_order_id") or row["order_id"],
                row["order_id"],
                "resting" if row["status"] == "resting" else "done",
                _number(row, "fill_count_fp"),
                _number(row, "taker_fill_cost_dollars") + _number(row, "maker_fill_cost_dollars"),
                _number(row, "taker_fees_dollars") + _number(row, "maker_fees_dollars"),
            )
            for row in rows
        ]

    def positions(self) -> dict[str, float]:
        rows = self._pages(
            "/portfolio/positions", "market_positions", count_filter="position", limit=1000
        )
        return {row["ticker"]: _number(row, "position_fp") for row in rows}


def _number(row: Mapping[str, Any], key: str) -> float:
    return float(row.get(key) or 0.0)
