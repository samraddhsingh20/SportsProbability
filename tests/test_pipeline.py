"""The live path, end to end, against in-process fakes of both REST APIs."""

import json
from datetime import UTC, datetime, timedelta

import pytest
import requests
from requests.adapters import BaseAdapter

from forecaster.cli import main
from forecaster.ledger import Ledger
from forecaster.odds_api import ApiError, OddsClient, retrying_session
from forecaster.pipeline import Pipeline, Settings
from forecaster.venues import PaperVenue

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


def orders(ledger):
    return list(ledger.orders.values())


def test_trades_only_the_mispriced_contract(tmp_path):
    pipeline, ledger = build(tmp_path, [match([SHARP, SOFT])])
    assert pipeline.run(NOW) == 0
    [trade] = orders(ledger)
    assert (trade["contract"], trade["source"]) == ("home", "softbook")
    assert (trade["status"], trade["filled"]) == ("done", trade["count"])
    assert trade["fair"] - trade["limit"] >= SETTINGS.limits.min_edge
    assert trade["cost"] <= SETTINGS.limits.max_per_order * SETTINGS.bankroll


def test_rerun_on_a_fresh_machine_does_not_trade_twice(tmp_path):
    build(tmp_path, [match([SHARP, SOFT])])[0].run(NOW)
    pipeline, ledger = build(tmp_path, [match([SHARP, SOFT])])
    pipeline.run(NOW + timedelta(minutes=10))
    assert len(orders(ledger)) == 1
    assert len(ledger.of("forecast")) == 1  # nothing changed, so nothing is written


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
    assert orders(ledger) == []


def test_without_a_totals_price_only_the_match_result_is_priced(tmp_path):
    for one in (sharp := match([SHARP]))["bookmakers"]:
        one["markets"] = one["markets"][:1]
    pipeline, ledger = build(tmp_path, [sharp])
    assert pipeline.run(NOW) == 0
    [forecast] = ledger.of("forecast")
    assert set(forecast["fair"]) == {"home", "draw", "away"}


def test_a_very_one_sided_match_without_a_total_is_skipped(tmp_path):
    """Inter v Kairat, 5 November 2025: no placeholder total allows a 95% favourite."""
    one = match([book("polymarket", (1.047, 27.8, 71.4))])
    one["bookmakers"][0]["markets"] = one["bookmakers"][0]["markets"][:1]
    pipeline, ledger = build(tmp_path, [one])
    assert pipeline.run(NOW) == 0 and ledger.of("forecast") == []


@pytest.mark.parametrize("h2h", [(2.4, 4.4, 4.8), (1.6, 3.0, 3.2)])
def test_prices_that_do_not_belong_together_are_ignored(tmp_path, h2h):
    """Implied probabilities far from a sum of one mean that one of the three is stale."""
    pipeline, ledger = build(tmp_path, [match([book("polymarket", h2h)])])
    assert pipeline.run(NOW) == 0 and ledger.of("forecast") == []


def test_skips_started_distant_and_unpriced_matches(tmp_path):
    events = [match([SHARP], hours=-1), match([SHARP], hours=100), match([SOFT])]
    pipeline, ledger = build(tmp_path, events)
    assert pipeline.run(NOW) == 0
    assert ledger.of("forecast") == [] and orders(ledger) == []


def test_halt_switch_keeps_forecasting(tmp_path):
    pipeline, ledger = build(tmp_path, [match([SHARP, SOFT])])
    pipeline.run(NOW, trading=False)
    assert len(ledger.of("forecast")) == 1 and orders(ledger) == []


def test_settlement_scores_the_forecast_and_pays_the_trade(tmp_path):
    goals = [{"name": "Chelsea", "score": "1"}, {"name": "Arsenal", "score": "2"}]
    teams = {"home_team": "Arsenal", "away_team": "Chelsea"}
    scores = [{"id": "e1", "completed": True, "scores": goals, **teams}]
    pipeline, ledger = build(tmp_path, [match([SHARP, SOFT])], scores)
    pipeline.run(NOW)
    assert pipeline.settle(NOW) == 0  # not played yet
    assert pipeline.settle(NOW + timedelta(hours=8)) == 1
    assert pipeline.settle(NOW + timedelta(hours=9)) == 0  # only once
    [settlement], [trade], [payout] = ledger.of("settlement"), orders(ledger), ledger.of("payout")
    assert settlement["score"] == [2, 1]
    assert payout["pnl"] == pytest.approx(trade["count"] - trade["cost"], abs=1e-5)
    assert ledger.unsettled() == []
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


def test_price_command(capsys):
    assert main(["price", "--h2h", "2.0", "3.6", "4.0", "--totals", "1.95", "1.95"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert sum(out["p_home_draw_away"]) == pytest.approx(1.0)
    assert out["fair_values"]["under_2.5"] == pytest.approx(0.5)
