"""The live path, end to end, against in-process fakes of both REST APIs."""

import base64
import json
from datetime import UTC, datetime, timedelta

import pytest
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from requests.adapters import BaseAdapter

from forecaster.cli import main
from forecaster.odds_api import ApiError, OddsClient, retrying_session
from forecaster.pipeline import Ledger, Pipeline, Settings
from forecaster.venues import KalshiDemoVenue, PaperVenue, normalise

NOW = datetime(2026, 12, 26, 9, 0, tzinfo=UTC)
SETTINGS = Settings(sports=("soccer_epl",))
KEY = "super-secret-key"


class FakeServer(BaseAdapter):
    """Answers requests from a dict of (method, path) -> (status, body) or a callable."""

    def __init__(self, routes):
        super().__init__()
        self.routes, self.calls = routes, []

    def send(self, request, **_):
        path = request.path_url.split("?")[0]
        self.calls.append(request)
        answer = self.routes[(request.method, path)]
        status, body = answer(request) if callable(answer) else answer
        response = requests.Response()
        response.status_code, response.request, response.url = status, request, request.url
        response._content = json.dumps(body).encode()
        response.headers["x-requests-remaining"] = "498"
        return response

    def close(self):
        pass


def session_for(routes):
    server, session = FakeServer(routes), requests.Session()
    session.mount("https://", server)
    return server, session


def book(key, h2h, totals=(1.95, 1.95), age_minutes=1):
    updated = (NOW - timedelta(minutes=age_minutes)).isoformat()
    names = ("Arsenal", "Draw", "Chelsea")
    return {
        "key": key,
        "markets": [
            {"key": "h2h", "last_update": updated,
             "outcomes": [{"name": n, "price": o} for n, o in zip(names, h2h, strict=True)]},
            {"key": "totals", "last_update": updated,
             "outcomes": [{"name": "Over", "price": totals[0], "point": 2.5},
                          {"name": "Under", "price": totals[1], "point": 2.5}]},
        ],
    }  # fmt: skip


def match(books, hours=5, event_id="e1"):
    return {
        "id": event_id, "sport_key": "soccer_epl", "home_team": "Arsenal", "away_team": "Chelsea",
        "commence_time": (NOW + timedelta(hours=hours)).isoformat(), "bookmakers": books,
    }  # fmt: skip


SHARP = book("pinnacle", (2.0, 3.6, 4.0))
SOFT = book("softbook", (2.2, 3.4, 3.6))  # home priced at 0.4545 against about 0.487 fair


def odds_client(events, scores=()):
    base = "/v4/sports/soccer_epl"
    server, session = session_for(
        {("GET", f"{base}/odds"): (200, events), ("GET", f"{base}/scores"): (200, list(scores))}
    )
    return server, OddsClient(KEY, session)


def build(tmp_path, events, scores=(), venue=None):
    _, client = odds_client(events, scores)
    ledger = Ledger(tmp_path / "ledger.jsonl")
    return Pipeline(client, venue or PaperVenue(), ledger, SETTINGS), ledger


def test_trades_only_the_mispriced_contract(tmp_path):
    pipeline, ledger = build(tmp_path, [match([SHARP, SOFT])])
    assert pipeline.run(NOW) == 0
    [trade] = ledger.of("trade")
    assert (trade["contract"], trade["source"]) == ("home", "softbook")
    assert trade["edge"] >= SETTINGS.limits.min_edge
    assert trade["cost"] <= SETTINGS.limits.max_per_order * SETTINGS.bankroll


def test_rerun_on_a_fresh_machine_does_not_trade_twice(tmp_path):
    build(tmp_path, [match([SHARP, SOFT])])[0].run(NOW)
    pipeline, ledger = build(tmp_path, [match([SHARP, SOFT])])
    pipeline.run(NOW + timedelta(minutes=10))
    assert len(ledger.of("trade")) == 1
    assert len(ledger.of("forecast")) == 2


@pytest.mark.parametrize(
    "books",
    [
        [SHARP],  # nothing to trade against
        [book("a", (2.0, 3.6, 4.0)), book("b", (2.0, 3.6, 4.0)), SOFT],  # consensus only
        [SHARP, book("softbook", (2.2, 3.4, 3.6), age_minutes=90)],  # stale quote
        [SHARP, book("softbook", (4.0, 3.4, 3.6))],  # implausibly large edge
    ],
)
def test_forecasts_without_trading(tmp_path, books):
    pipeline, ledger = build(tmp_path, [match(books)])
    assert pipeline.run(NOW) == 0
    assert len(ledger.of("forecast")) == 1
    assert ledger.of("trade") == []


def test_skips_started_distant_and_unpriced_matches(tmp_path):
    events = [match([SHARP], hours=-1), match([SHARP], hours=100), match([SOFT])]
    pipeline, ledger = build(tmp_path, events)
    assert pipeline.run(NOW) == 0
    assert ledger.records == []


def test_halt_switch_keeps_forecasting(tmp_path):
    pipeline, ledger = build(tmp_path, [match([SHARP, SOFT])])
    pipeline.run(NOW, trading=False)
    assert [r["kind"] for r in ledger.records] == ["forecast"]


def test_settlement_scores_the_forecast_and_pays_the_trade(tmp_path):
    goals = [{"name": "Chelsea", "score": "1"}, {"name": "Arsenal", "score": "2"}]
    teams = {"home_team": "Arsenal", "away_team": "Chelsea"}
    scores = [{"id": "e1", "completed": True, "scores": goals, **teams}]
    pipeline, ledger = build(tmp_path, [match([SHARP, SOFT])], scores)
    pipeline.run(NOW)
    assert pipeline.settle(NOW) == 0  # not played yet
    assert pipeline.settle(NOW + timedelta(hours=8)) == 1
    assert pipeline.settle(NOW + timedelta(hours=9)) == 0  # only once
    [settlement], [trade] = ledger.of("settlement"), ledger.of("trade")
    assert settlement["score"] == [2, 1]
    assert settlement["pnl"] == pytest.approx(trade["count"] - trade["cost"], abs=1e-5)
    fair = ledger.of("forecast")[0]["fair"]
    assert settlement["brier"]["home"] == pytest.approx((1 - fair["home"]) ** 2, abs=1e-5)


def test_api_failure_is_reported_without_leaking_the_key(tmp_path, caplog):
    _, session = session_for({("GET", "/v4/sports/soccer_epl/odds"): (401, {})})
    pipeline = Pipeline(OddsClient(KEY, session), PaperVenue(), Ledger(tmp_path / "l"), SETTINGS)
    assert pipeline.run(NOW) == 1
    assert "HTTP 401" in caplog.text and KEY not in caplog.text


def test_connection_error_does_not_leak_the_key():
    class Broken(FakeServer):
        def send(self, request, **_):
            raise requests.ConnectionError(f"failed: {request.url}")

    session = requests.Session()
    session.mount("https://", Broken({}))
    with pytest.raises(ApiError) as error:
        OddsClient(KEY, session).events("soccer_epl")
    assert KEY not in str(error.value)


def test_only_reads_are_retried():
    retries = retrying_session().get_adapter("https://x").max_retries
    assert retries.is_retry("GET", 503) and not retries.is_retry("POST", 503)


# Kalshi demo exchange

PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PEM = PRIVATE_KEY.private_bytes(
    serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
).decode()


def kalshi_market(event, side, ask):
    return {"event_ticker": event, "ticker": f"{event}-{side}", "yes_sub_title": side,
            "yes_ask_dollars": ask, "yes_ask_size_fp": "500.00"}  # fmt: skip


MARKETS = [
    kalshi_market("KXEPLGAME-A", "Arsenal", "0.4300"),
    kalshi_market("KXEPLGAME-A", "Tie", "0.2900"),
    kalshi_market("KXEPLGAME-A", "Chelsea", "0.2700"),
    kalshi_market("KXEPLGAME-B", "Arsenal", "0.1000"),  # a different opponent
    kalshi_market("KXEPLGAME-B", "Tie", "0.1000"),
    kalshi_market("KXEPLGAME-B", "Everton", "0.1000"),
]


def kalshi(order_answer, markets=MARKETS):
    server, session = session_for(
        {
            ("GET", "/trade-api/v2/markets"): (200, {"markets": markets, "cursor": ""}),
            ("POST", "/trade-api/v2/portfolio/events/orders"): order_answer,
        }
    )
    return server, KalshiDemoVenue("key-id", PEM, session)


def test_kalshi_order_is_signed_and_filled(tmp_path):
    fill = {"order_id": "o", "fill_count": "10.00", "remaining_count": "0.00",
            "average_fill_price": "0.4200", "ts_ms": 1}  # fmt: skip
    server, venue = kalshi((201, fill))
    pipeline, ledger = build(tmp_path, [match([SHARP])], venue=venue)
    assert pipeline.run(NOW) == 0
    [trade] = ledger.of("trade")
    assert (trade["status"], trade["count"], trade["price"]) == ("filled", 10.0, 0.42)
    request = server.calls[-1]
    body = json.loads(request.body)
    assert request.url.startswith("https://demo-api.kalshi.co/")
    assert body["ticker"] == "KXEPLGAME-A-Arsenal" and body["side"] == "bid"
    assert body["price"] == "0.4300" and body["time_in_force"] == "immediate_or_cancel"
    message = request.headers["KALSHI-ACCESS-TIMESTAMP"] + "POST" + request.path_url
    PRIVATE_KEY.public_key().verify(  # raises if the signature is wrong
        base64.b64decode(request.headers["KALSHI-ACCESS-SIGNATURE"]),
        message.encode(),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
        hashes.SHA256(),
    )


def test_kalshi_duplicate_is_recorded_not_repeated(tmp_path):
    _, venue = kalshi((409, {}))
    pipeline, ledger = build(tmp_path, [match([SHARP])], venue=venue)
    pipeline.run(NOW)
    [trade] = ledger.of("trade")
    assert (trade["status"], trade["cost"]) == ("duplicate", 0.0)


def test_kalshi_rejection_is_a_failure(tmp_path):
    _, venue = kalshi((400, {}))
    pipeline, ledger = build(tmp_path, [match([SHARP])], venue=venue)
    assert pipeline.run(NOW) == 1
    assert ledger.of("trade") == []


def test_kalshi_skips_ambiguous_fixtures(tmp_path):
    twice = MARKETS[:3] + [m | {"event_ticker": "KXEPLGAME-C"} for m in MARKETS[:3]]
    for markets in (twice, MARKETS[3:]):
        _, venue = kalshi((400, {}), markets)
        pipeline, ledger = build(tmp_path, [match([SHARP])], venue=venue)
        assert pipeline.run(NOW) == 0
        assert ledger.of("trade") == []


def test_names_are_folded_but_not_guessed():
    assert normalise("Atlético Madrid CF") == "atletico madrid"
    assert normalise("Manchester United") != normalise("Manchester City")


def test_price_command(capsys):
    assert main(["price", "--h2h", "2.0", "3.6", "4.0", "--totals", "1.95", "1.95"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert sum(out["p_home_draw_away"]) == pytest.approx(1.0)
    assert out["fair_values"]["under_2.5"] == pytest.approx(0.5)
