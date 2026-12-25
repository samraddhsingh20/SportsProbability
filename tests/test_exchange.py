"""The whole trading system against an in-process exchange that speaks Kalshi's REST API."""

import base64
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlparse

import pytest
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from requests.adapters import BaseAdapter

from forecaster.cli import EXCHANGE, main
from forecaster.contracts import best_limit, edge
from forecaster.kalshi import LIVE_PHRASE, KalshiVenue, event_date
from forecaster.ledger import Ledger, LedgerError
from forecaster.monitor import markdown, status
from forecaster.odds_api import Book, Event
from forecaster.pipeline import Pipeline
from forecaster.risk import account
from forecaster.teams import canonical

NOW = datetime(2026, 12, 26, 9, 0, tzinfo=UTC)
PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PEM = PRIVATE_KEY.private_bytes(
    serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
).decode()
API = "/trade-api/v2"
FEE = KalshiVenue.fee_rate
STEP = EXCHANGE.interval


class FakeKalshi(BaseAdapter):
    """Keeps real order state, so the tests check outcomes and not just which calls were made."""

    def __init__(self):
        super().__init__()
        self.requests, self.orders, self.net, self.settled = [], {}, {}, {}
        self.fill_share, self.fault, self.active = 0.0, None, True
        self.markets = []

    def add_match(self, suffix, home, away, asks=("0.4300", "0.2900", "0.2700")):
        for side, ask in zip((home, "Tie", away), asks, strict=True):
            self.add_market("KXEPLGAME", suffix, side[:3].upper(), side, ask)

    def add_market(self, series, suffix, tag, title, ask):
        self.markets.append(
            {"event_ticker": f"{series}-{suffix}", "ticker": f"{series}-{suffix}-{tag}",
             "yes_sub_title": title, "yes_ask_dollars": ask, "yes_ask_size_fp": "500.00",
             "no_ask_dollars": f"{1.02 - float(ask):.4f}", "yes_bid_size_fp": "500.00"}
        )  # fmt: skip

    def fill(self, order, count):
        order["filled"] += count
        order["left"] -= count
        sign = 1 if order["side"] == "bid" else -1
        self.net[order["ticker"]] = self.net.get(order["ticker"], 0) + sign * count
        if order["left"] == 0:
            order["status"] = "executed"

    def _create(self, body):
        if any(o["client_order_id"] == body["client_order_id"] for o in self.orders.values()):
            return 409, {}
        order = body | {"id": f"o{len(self.orders)}", "filled": 0, "status": "resting"}
        order["left"] = int(body["count"])
        self.orders[order["id"]] = order
        self.fill(order, int(self.fill_share * order["left"]))
        return 201, {
            "order_id": order["id"], "fill_count": f"{order['filled']:.2f}",
            "remaining_count": f"{order['left']:.2f}", "average_fill_price": order["price"],
            "average_fee_paid": "0.0170",
        }  # fmt: skip

    def _row(self, o):
        unit = float(o["price"]) if o["side"] == "bid" else 1 - float(o["price"])
        return {
            "order_id": o["id"], "client_order_id": o["client_order_id"], "status": o["status"],
            "fill_count_fp": f"{o['filled']:.2f}", "taker_fees_dollars": "0",
            "taker_fill_cost_dollars": f"{unit * o['filled']:.4f}",
            "maker_fill_cost_dollars": "0", "maker_fees_dollars": f"{0.017 * o['filled']:.4f}",
        }  # fmt: skip

    def _answer(self, method, path, query, body):
        if path == f"{API}/exchange/status":
            return 200, {"exchange_active": True, "trading_active": self.active}
        if path == f"{API}/markets":
            if "tickers" in query:
                rows = [
                    {"ticker": t, "status": "finalized", "settlement_value_dollars": v}
                    for t, v in self.settled.items()
                    if t in query["tickers"][0].split(",")
                ]
            else:
                series = query["series_ticker"][0]
                rows = [m for m in self.markets if m["ticker"].startswith(series + "-")]
            return 200, {"markets": rows, "cursor": ""}
        if path == f"{API}/portfolio/orders":
            return 200, {"orders": [self._row(o) for o in self.orders.values()], "cursor": ""}
        if path == f"{API}/portfolio/positions":
            rows = [{"ticker": t, "position_fp": f"{n:.2f}"} for t, n in self.net.items() if n]
            return 200, {"market_positions": rows, "cursor": ""}
        if method == "POST" and path == f"{API}/portfolio/events/orders":
            return self._create(body)
        if method == "DELETE":
            order = self.orders[path.rsplit("/", 1)[1]]
            if order["status"] == "resting":
                order["status"] = "canceled"
            return 200, {}
        raise AssertionError(f"unexpected {method} {path}")

    def send(self, request, **_):
        self.requests.append(request)
        url = urlparse(request.url)
        fault = self.fault(request) if self.fault else None
        if fault == "refuse":
            status_code, body = 400, {}
        elif fault == "would cross":
            status_code, body = 400, {"code": "invalid_order", "details": "post only cross"}
        else:
            status_code, body = self._answer(
                request.method, url.path, parse_qs(url.query), json.loads(request.body or "{}")
            )
        if fault == "lose the answer":
            raise requests.ConnectionError("reset by peer")
        response = requests.Response()
        response.status_code, response.request, response.url = status_code, request, request.url
        response._content = json.dumps(body).encode()
        return response

    def close(self):
        pass

    @property
    def posts(self):
        return [r for r in self.requests if r.method == "POST"]


class Feed:
    quota_remaining = None

    def __init__(self, *events):
        self.listed, self.scores = events, {}

    def events(self, sport):
        return [e for e in self.listed if e.sport == sport]

    def final_scores(self, sport):
        return self.scores


def fixture(hours=30, odds=(2.0, 3.6, 4.0), now=NOW, home="Arsenal", away="Chelsea"):
    book = Book(now, odds, {2.5: (1.95, 1.95)})
    return Event("e1", "soccer_epl", NOW + timedelta(hours=hours), home, away, {"pinnacle": book})


@pytest.fixture
def exchange():
    server = FakeKalshi()
    server.add_match("26DEC27ARSCFC", "Arsenal", "Chelsea")
    return server


def build(exchange, ledger, *events, env=None, environment="demo"):
    session = requests.Session()
    session.mount("https://", exchange)
    venue = KalshiVenue("key-id", PEM, environment, session, env)
    return Pipeline(Feed(*(events or [fixture()])), venue, ledger, EXCHANGE)


@pytest.fixture
def ledger(tmp_path):
    return Ledger(tmp_path / "ledger.jsonl")


# Placing orders


def test_quotes_both_sides_of_every_market_inside_fair_value(exchange, ledger):
    assert build(exchange, ledger).run(NOW) == 0
    orders = list(ledger.orders.values())
    assert {(o["contract"], o["side"]) for o in orders} == {
        (c, s) for c in ("home", "draw", "away") for s in ("yes", "no")
    }
    for o in orders:
        assert o["status"] == "resting"
        assert o["limit"] == round(o["limit"], 2)
        assert edge(o["fair"], o["limit"], FEE) >= EXCHANGE.limits.min_edge - 1e-9
        ask = 0.43 if (o["contract"], o["side"]) == ("home", "yes") else None
        if ask is not None:  # already offered below our price, so we only undercut the ask
            assert o["limit"] == round(ask - 0.01, 2)
        elif o["contract"] != "away":
            assert edge(o["fair"], o["limit"] + 0.01, FEE) < EXCHANGE.limits.min_edge
        assert o["count"] * o["limit"] <= EXCHANGE.limits.max_per_order * EXCHANGE.bankroll


def test_order_is_signed_and_stated_from_the_yes_side(exchange, ledger):
    build(exchange, ledger).run(NOW)
    by_market = {(o["market"], o["side"]): o for o in ledger.orders.values()}
    no_order = by_market["KXEPLGAME-26DEC27ARSCFC-ARS", "no"]
    request = next(r for r in exchange.posts if no_order["order_id"] in r.body.decode())
    body = json.loads(request.body)
    assert request.url.startswith("https://demo-api.kalshi.co/")
    assert body["side"] == "ask" and float(body["price"]) == pytest.approx(1 - no_order["limit"])
    assert body["time_in_force"] == "good_till_canceled"
    assert body["post_only"] is True
    assert body["expiration_time"] == (NOW + EXCHANGE.order_lifetime).timestamp()
    message = request.headers["KALSHI-ACCESS-TIMESTAMP"] + "POST" + request.path_url
    PRIVATE_KEY.public_key().verify(  # raises if the signature is wrong
        base64.b64decode(request.headers["KALSHI-ACCESS-SIGNATURE"]),
        message.encode(),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
        hashes.SHA256(),
    )


@pytest.mark.parametrize("fair", [0.03, 0.2, 0.5, 0.77, 0.99])
def test_best_limit_is_the_highest_price_that_keeps_the_edge(fair):
    limit = best_limit(fair, 0.07, 0.01, 0.01)
    assert edge(fair, limit, 0.07) >= 0.01 - 1e-9 > edge(fair, limit + 0.01, 0.07)
    assert best_limit(0.015, 0.07, 0.01, 0.01) is None


def test_totals_and_both_teams_to_score_come_from_the_same_grid(exchange, ledger):
    exchange.add_market("KXEPLTOTAL", "26DEC27ARSCFC", "2", "Over 2.5 goals scored", "0.5000")
    exchange.add_market("KXEPLTOTAL", "26DEC27ARSCFC", "6", "Over 6.5 goals scored", "0.0500")
    exchange.add_market("KXEPLBTTS", "26DEC27ARSCFC", "BTTS", "Both Teams To Score", "0.5200")
    build(exchange, ledger).run(NOW)
    assert {o["contract"] for o in ledger.orders.values()} == {
        "home", "draw", "away", "over_2.5", "btts",
    }  # fmt: skip


def test_an_implausible_ask_is_left_alone(exchange, ledger):
    exchange.markets[0]["yes_ask_dollars"] = "0.2000"  # against about 0.487 fair
    build(exchange, ledger).run(NOW)
    traded = {(o["contract"], o["side"]) for o in ledger.orders.values()}
    assert ("home", "yes") not in traded and ("home", "no") in traded


def test_unmatched_ambiguous_and_wrongly_dated_fixtures_are_skipped(ledger):
    exchange = FakeKalshi()
    exchange.add_match("26DEC27ARSEVE", "Arsenal", "Everton")
    exchange.add_match("27APR11CFCARS", "Chelsea", "Arsenal")  # the reverse fixture
    build(exchange, ledger).run(NOW)
    assert ledger.orders == {}
    exchange.add_match("26DEC27ARSCFC", "Arsenal", "Chelsea")
    exchange.add_match("26DEC28ARSCFC", "Arsenal", "Chelsea")
    build(exchange, ledger).run(NOW)
    assert ledger.orders == {}


def test_names_are_folded_but_not_guessed():
    assert canonical("Atlético Madrid") == canonical("Atletico") == "atletico"
    assert canonical("Wolverhampton Wanderers") == canonical("Wolves")
    assert canonical("Manchester United") != canonical("Manchester City")
    assert canonical("Paris FC") != canonical("PSG")
    assert event_date("KXEPLGAME-25DEC02BOUEVE") == datetime(2025, 12, 2).date()
    assert event_date("KXEPLGAME-XX") is None


# Order lifecycle


def test_resting_order_fills_and_settles(exchange, ledger):
    pipeline = build(exchange, ledger)
    pipeline.run(NOW)
    order = next(o for o in exchange.orders.values() if o["side"] == "bid")
    exchange.fill(order, 5)
    assert pipeline.reconcile(NOW + timedelta(hours=1)) == []
    mine = ledger.orders[order["client_order_id"]]
    assert (mine["status"], mine["filled"]) == ("resting", 5.0)
    assert ledger.positions() == {order["ticker"]: 5.0}
    exchange.fill(order, order["left"])
    pipeline.reconcile(NOW + timedelta(hours=2))
    assert ledger.orders[mine["order_id"]]["status"] == "done"

    exchange.settled = {order["ticker"]: "1.0000"}
    exchange.net = {}
    pipeline.settle(NOW + timedelta(hours=40))
    [payout] = ledger.of("payout")
    mine = ledger.orders[mine["order_id"]]
    assert payout["pnl"] == pytest.approx(mine["filled"] - mine["cost"] - mine["fees"])
    assert account(ledger, FEE, NOW).realised == payout["pnl"]


def test_postponed_match_pays_the_exchange_value_not_the_score(exchange, ledger):
    exchange.fill_share = 1.0
    pipeline = build(exchange, ledger)
    pipeline.run(NOW)
    exchange.settled = {t: "0.3500" for t in exchange.net} | {
        o["ticker"]: "0.3500" for o in exchange.orders.values()
    }
    pipeline.settle(NOW + timedelta(hours=40))
    payouts = {ledger.orders[p["order_id"]]["side"]: p["payout"] for p in ledger.of("payout")}
    assert payouts == {"yes": 0.35, "no": 0.65}


def test_lost_answer_is_resolved_by_asking_the_exchange(exchange, ledger):
    """The order arrived but the reply did not: the worst case for a trading client."""
    exchange.fill_share = 1.0
    exchange.fault = lambda r: "lose the answer" if r.method == "POST" else None
    pipeline = build(exchange, ledger)
    assert pipeline.run(NOW) > 0
    assert {o["status"] for o in ledger.orders.values()} == {"unknown"}
    assert account(ledger, FEE, NOW).exposure > 0  # assumed live until proven otherwise
    exchange.fault = None
    sent = len(exchange.posts)
    assert pipeline.run(NOW + timedelta(hours=1)) == 0
    assert {o["status"] for o in ledger.orders.values()} == {"done"}
    assert len(exchange.posts) == sent


def test_order_that_never_arrived_is_released(exchange, ledger):
    pipeline = build(exchange, ledger)
    pipeline.run(NOW)
    exchange.orders.clear()
    for order_id, order in list(ledger.orders.items()):
        ledger.orders[order_id] = order | {"status": "unknown"}
        ledger._live[order_id] = ledger.orders[order_id]
    assert pipeline.reconcile(NOW) == []
    assert {o["status"] for o in ledger.orders.values()} == {"rejected"}
    assert account(ledger, FEE, NOW).exposure == 0


def test_rejection_is_recorded_and_counted(exchange, ledger):
    exchange.fault = lambda r: "refuse" if r.method == "POST" else None
    assert build(exchange, ledger).run(NOW) == 6
    assert {o["status"] for o in ledger.orders.values()} == {"rejected"}
    assert ledger.open_orders() == []


def test_rerun_after_losing_the_ledger_cannot_double_up(exchange, ledger, tmp_path):
    exchange.fill_share = 1.0
    build(exchange, ledger).run(NOW)
    held = dict(exchange.net)
    fresh = Ledger(tmp_path / "other.jsonl")
    assert build(exchange, fresh).run(NOW) > 0
    assert exchange.net == held
    assert "not in the ledger" in fresh.halt_reason()


def test_order_stays_while_its_price_is_right(exchange, ledger):
    build(exchange, ledger).run(NOW)
    first = set(ledger.orders)
    build(exchange, ledger, fixture(now=NOW + STEP)).run(NOW + STEP)
    assert set(ledger.orders) == first and len(ledger.open_orders()) == 6
    # Shortly before they expire the orders are replaced, so that there is no gap.
    later = NOW + EXCHANGE.order_lifetime - STEP
    build(exchange, ledger, fixture(now=later)).run(later)
    assert {ledger.orders[i]["status"] for i in first} == {"done"}
    assert len(ledger.open_orders()) == 6


def test_order_is_replaced_when_the_price_moves(exchange, ledger):
    build(exchange, ledger).run(NOW)
    first = set(ledger.orders)
    moved = fixture(odds=(1.8, 3.8, 5.0), now=NOW + STEP)
    build(exchange, ledger, moved).run(NOW + STEP)
    assert {ledger.orders[i]["status"] for i in first} >= {"done"}
    assert len(ledger.orders) > len(first)
    for o in ledger.open_orders():
        assert edge(o["fair"], o["limit"], FEE) >= EXCHANGE.limits.min_edge - 1e-9


def test_failed_cancel_is_counted_and_not_quoted_over(exchange, ledger):
    build(exchange, ledger).run(NOW)
    first = set(ledger.orders)
    exchange.fault = lambda r: "lose the answer" if r.method == "DELETE" else None
    later = NOW + EXCHANGE.order_lifetime - STEP
    assert build(exchange, ledger, fixture(now=later)).run(later) == 6
    assert set(ledger.orders) == first
    assert ledger.of("run")[-1]["failures"] == 6


def test_orders_are_pulled_when_the_reference_goes_quiet(exchange, ledger):
    build(exchange, ledger).run(NOW)
    later = NOW + timedelta(minutes=45)
    assert build(exchange, ledger, fixture(now=NOW)).run(later) == 0  # a 45 minute old price
    assert ledger.open_orders() == []


def test_a_resting_order_that_would_trade_at_once_is_not_a_failure(exchange, ledger):
    exchange.fault = lambda r: "would cross" if r.method == "POST" else None
    assert build(exchange, ledger).run(NOW) == 0
    assert {o["status"] for o in ledger.orders.values()} == {"rejected"}


def test_limits_go_to_the_best_edges_first(exchange, ledger):
    """Two matches, the second offering one contract cheaply, and money for one order only."""
    exchange.add_match("26DEC27LIVEVE", "Liverpool", "Everton", asks=("0.5200", "0.2900", "0.2800"))
    first = fixture()
    second = replace(fixture(home="Liverpool", away="Everton"), id="e2")
    pipeline = build(exchange, ledger, second, first)
    one = replace(EXCHANGE.account, max_orders_per_run=1)
    pipeline.settings = replace(EXCHANGE, account=one)
    pipeline.run(NOW)
    [order] = ledger.orders.values()
    assert (order["event_id"], order["contract"], order["side"]) == ("e1", "home", "yes")


def test_impossible_order_history_is_refused(exchange, ledger):
    build(exchange, ledger).run(NOW)
    order = next(iter(ledger.orders.values()))
    with pytest.raises(LedgerError):
        ledger.update_order(order["order_id"], NOW, status="pending")
    with pytest.raises(LedgerError):
        ledger.update_order(order["order_id"], NOW, filled=order["count"] + 1.0)
    assert Ledger(ledger.path).orders == ledger.orders  # the file never saw either


# Stopping


def test_position_mismatch_halts_and_cancels_until_resumed(exchange, ledger):
    pipeline = build(exchange, ledger)
    pipeline.run(NOW)
    exchange.net["KXEPLGAME-26DEC27ARSCFC-ARS"] = 40
    assert pipeline.run(NOW + timedelta(hours=1)) > 0
    assert "ledger holds 0, venue holds 40" in ledger.halt_reason()
    assert {o["status"] for o in exchange.orders.values()} == {"canceled"}
    exchange.net.clear()
    later = NOW + timedelta(hours=2)
    event = fixture(now=later)
    build(exchange, ledger, event).run(later)
    assert ledger.open_orders() == []  # agreeing again is not enough
    ledger.set_halt(False, "checked by hand", later)
    build(exchange, ledger, event).run(later)
    assert len(ledger.open_orders()) == 6


def lose(ledger, pnl, when):
    ledger.append({"kind": "payout", "time": when.isoformat(), "order_id": str(pnl), "pnl": pnl})


def test_daily_loss_pauses_but_drawdown_latches(exchange, ledger):
    lose(ledger, -600.0, NOW)
    pipeline = build(exchange, ledger)
    pipeline.run(NOW)
    assert exchange.posts == [] and ledger.halt_reason() is None
    lose(ledger, -1500.0, NOW - timedelta(days=2))
    later = NOW + timedelta(days=1)
    build(exchange, ledger, fixture(now=later)).run(later)
    assert exchange.posts == [] and "drawdown" in ledger.halt_reason()


def test_closed_exchange_gets_no_orders(exchange, ledger):
    exchange.active = False
    assert build(exchange, ledger).run(NOW) == 0
    assert exchange.posts == [] and len(ledger.of("forecast")) == 1


def test_unreachable_exchange_stops_trading_without_latching(exchange, ledger):
    exchange.fault = lambda r: "lose the answer"
    assert build(exchange, ledger).run(NOW) > 0
    assert ledger.orders == {} and ledger.halt_reason() is None


def test_kill_switch_command(exchange, ledger, monkeypatch, capsys):
    build(exchange, ledger).run(NOW)
    monkeypatch.setattr("forecaster.cli.make_venue", lambda name: build(exchange, ledger).venue)
    where = ["--venue", "kalshi-demo", "--ledger", str(ledger.path)]
    assert main(["halt", "--reason", "drill", *where]) == 0
    assert {o["status"] for o in exchange.orders.values()} == {"canceled"}
    assert Ledger(ledger.path).halt_reason() == "drill"
    assert main(["status", "--markdown", *where]) == 1
    assert "trading is halted: drill" in capsys.readouterr().out
    assert main(["resume", "--reason", "drill over", *where]) == 0
    assert Ledger(ledger.path).halt_reason() is None


def test_status_reports_silence_and_health(exchange, ledger):
    build(exchange, ledger).run(NOW)
    good = status(ledger, FEE, EXCHANGE, NOW + timedelta(hours=1))
    assert good["healthy"] and good["open_orders"] == 6
    assert "healthy" in markdown(good)
    late = status(ledger, FEE, EXCHANGE, NOW + timedelta(hours=30))
    assert late["alerts"] == ["no run in the last 2.25 hours"]


# Real money stays locked


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"LIVE_TRADING": LIVE_PHRASE},
        {"LIVE_TRADING": LIVE_PHRASE, "TRADER_JURISDICTION": "IN"},
        {"LIVE_TRADING": "true", "TRADER_JURISDICTION": "US"},
    ],
)
def test_live_trading_is_refused(exchange, ledger, env, monkeypatch):
    with pytest.raises(PermissionError):
        build(exchange, ledger, env=env, environment="live")
    for name in ("LIVE_TRADING", "TRADER_JURISDICTION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("THE_ODDS_API_KEY", "x")
    with pytest.raises(PermissionError):
        main(["run", "--venue", "kalshi-live", "--ledger", str(ledger.path)])


def test_only_the_two_known_hosts_exist(exchange, ledger):
    env = {"LIVE_TRADING": LIVE_PHRASE, "TRADER_JURISDICTION": "US"}
    pipeline = build(exchange, ledger, env=env, environment="live")
    assert pipeline.venue.name == "kalshi-live"
    pipeline.venue.is_open()
    assert exchange.requests[-1].url.startswith("https://external-api.kalshi.com/")
