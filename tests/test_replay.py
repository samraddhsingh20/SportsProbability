"""The recorded exchange must never look ahead, and must never fill generously."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from forecaster.cli import EXCHANGE
from forecaster.contracts import fee
from forecaster.replay import RecordedExchange, Recording, Tape, load, replay, summary
from forecaster.venues import Order

KICKOFF = datetime(2025, 9, 13, 14, 0, tzinfo=UTC)
START = KICKOFF - timedelta(hours=10)
SETTINGS = replace(EXCHANGE, sports=("soccer_epl",))
FAIR = {"home": 0.48, "draw": 0.27, "away": 0.25}
ODDS = {"AvgCH": 2.0, "AvgCD": 3.6, "AvgCA": 4.0, "AvgC>2.5": 1.95, "AvgC<2.5": 1.95}


def tape(rows):
    """Rows of (hours before kick-off, price, count, taker bought YES)."""
    rows = sorted(rows, key=lambda r: -r[0])
    return {
        "time": pd.to_datetime([KICKOFF - timedelta(hours=r[0]) for r in rows], utc=True),
        "price": [r[1] for r in rows],
        "count": [float(r[2]) for r in rows],
        "taker_yes": [r[3] for r in rows],
    }


def recording(folder, trades, moves=(), result=1.0):
    """One match. ``trades`` hit the market on a home win, and ``moves`` are later prices of the
    reference: (hours before kick-off, new fair value of a home win)."""
    ids = {"event_id": "soccer_epl:X"}
    pd.DataFrame(
        [ids | {"sport": "soccer_epl", "home": "Arsenal", "away": "Wolves", "commence": KICKOFF}]
    ).to_parquet(folder / "fixtures.parquet")
    pd.DataFrame(
        [ids | {"ticker": c, "contract": c, "result": result if c == "home" else 0.0} for c in FAIR]
    ).to_parquet(folder / "markets.parquet")
    pd.DataFrame({"ticker": "home"} | tape(trades)).to_parquet(folder / "trades.parquet")
    prices = []
    for contract, fair in FAIR.items():
        rows = [(12.0, fair + 0.01, 10, True), (12.0, fair - 0.01, 10, False)]
        for hours, home in moves:
            fair = home if contract == "home" else FAIR[contract] * (1 - home) / 0.52
            rows += [(hours, fair + 0.01, 10, True), (hours, fair - 0.01, 10, False)]
        prices.append(pd.DataFrame(ids | {"contract": contract} | tape(rows)))
    pd.concat(prices).to_parquet(folder / "reference.parquet")
    row = {"HomeTeam": "Arsenal", "AwayTeam": "Wolves", "FTHG": 1, "FTAG": 0} | ODDS
    for file in ("E0", "SP1", "I1", "D1", "F1"):
        pd.DataFrame([row])[: 1 if file == "E0" else 0].to_csv(folder / f"{file}-2526.csv")
    return load(folder, folder)


def run(rec):
    return replay(rec, SETTINGS, START, KICKOFF + timedelta(hours=1))


def filled(ledger):
    return [o for o in ledger.orders.values() if o["filled"] > 0]


def test_end_to_end(tmp_path):
    rec = recording(tmp_path, [(5.1, 0.40, 5000, False)])
    ledger = run(rec)
    [order] = filled(ledger)
    assert (order["contract"], order["side"], order["filled"]) == ("home", "yes", order["count"])
    # The tape traded at 0.40, but the order pays its own limit and the maker fee.
    assert order["limit"] > 0.45
    assert order["cost"] == pytest.approx(order["filled"] * order["limit"])
    assert order["fees"] == pytest.approx(order["filled"] * fee(order["limit"], 0.0175), abs=1e-5)
    [payout] = ledger.of("payout")
    assert payout["pnl"] == pytest.approx(order["filled"] - order["cost"] - order["fees"])
    report = summary(ledger, rec, SETTINGS)
    assert "not live" in report["label"]
    assert report["result"]["profit"] == round(payout["pnl"], 2)
    paid = (order["cost"] + order["fees"]) / order["filled"]
    assert report["polymarket_close"]["return"] == pytest.approx(0.48 / paid - 1, abs=2e-3)
    bookmaker = rec.bookmakers[order["event_id"]]["home"]
    assert bookmaker == pytest.approx(0.49, abs=0.005)
    assert report["bookmaker_close"]["return"] == pytest.approx(bookmaker / paid - 1, abs=1e-4)


@pytest.mark.parametrize(
    "trade",
    [
        (11.0, 0.40, 500, False),  # before the first order
        (-0.5, 0.40, 500, False),  # after kick-off
        (0.05, 0.40, 500, False),  # after orders stop resting
        (5.1, 0.40, 500, True),  # a buyer, who proves nothing about sellers
        (5.1, 0.47, 500, False),  # at or above our limit
        (5.1, 0.40, 1, False),  # half of one contract
    ],
)
def test_no_fill(tmp_path, trade):
    rec = recording(tmp_path, [trade])
    ledger = run(rec)
    assert [o for o in filled(ledger) if o["side"] == "yes"] == []


def test_fill_rules():
    prices = Tape(
        np.array([START.timestamp() + 60 * m for m in (0.5, 5, 6, 7, 8)]),
        np.array([0.40, 0.45, 0.45, 0.44, 0.46]),
        np.array([10.0, 10.0, 10.0, 11.0, 100.0]),
        np.array([False, False, True, False, True]),
    )
    exchange = RecordedExchange(Recording({}, {}, {"M": prices}, {}, {}))
    exchange.now = START
    exchange.submit(Order("yes", "M", "home", "yes", 0.45, 12, KICKOFF))
    exchange.submit(Order("no", "M", "home", "no", 0.55, 12, KICKOFF))
    exchange.now = KICKOFF - timedelta(hours=1)
    reports = {r.order_id: r for r in exchange.reports(START)}
    # Only the sale below 0.45 after the first minute counts, and only half of its size.
    assert (reports["yes"].filled, reports["yes"].status) == (5, "resting")
    # A bid of 0.55 for NO is an offer of YES at 0.45: only the buyer who paid 0.46 beats it.
    assert (reports["no"].filled, reports["no"].status) == (12, "done")


def test_cancelled_when_the_reference_moves_away(tmp_path):
    crash = [(6.0, 0.30)]
    late = recording(tmp_path, [(5.6, 0.40, 500, False)], moves=crash)
    assert [o for o in filled(run(late)) if o["side"] == "yes"] == []
    # Until the next quarter of an hour the old order is still there, and it is picked off.
    early = recording(tmp_path, [(5.99, 0.40, 500, False)], moves=crash)
    assert [o["side"] for o in filled(run(early))] == ["yes"]


def test_feed_never_sees_the_future(tmp_path):
    rec = recording(tmp_path, [], moves=[(5.0, 0.60)])
    seen = {f["time"]: f["fair"]["home"] for f in run(rec).of("forecast")}
    change = KICKOFF - timedelta(hours=5) + timedelta(minutes=1)
    for time, fair in seen.items():
        expected = 0.6 if datetime.fromisoformat(time) > change else 0.48
        assert fair == pytest.approx(expected, abs=0.005)
    assert len(seen) == 2  # an unchanged forecast isn't written again


def test_a_match_that_started_before_its_recorded_kickoff_is_dropped(tmp_path):
    assert recording(tmp_path, [], moves=[(1.5, 0.60)]).events["soccer_epl"]
    assert recording(tmp_path, [], moves=[(1.5, 0.90)]).events["soccer_epl"] == []


def test_disagreeing_result_is_refused(tmp_path):
    with pytest.raises(ValueError, match="disagree"):
        recording(tmp_path, [], result=0.0)
