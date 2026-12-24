"""The recorded exchange must never look ahead, and must never fill generously."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from forecaster.contracts import taker_fee
from forecaster.replay import (
    LIFETIMES,
    RecordedExchange,
    Recording,
    Tape,
    load,
    replay,
    snapshot_time,
    summary,
    with_rule,
)
from forecaster.venues import Order

KICKOFF = datetime(2025, 9, 13, 14, 0, tzinfo=UTC)  # a Saturday
SNAPSHOT = datetime(2025, 9, 12, 16, 0, tzinfo=UTC)  # Friday, 17:00 in London


@pytest.mark.parametrize(
    "kickoff, expected",
    [
        (KICKOFF, SNAPSHOT),
        (datetime(2025, 9, 15, 19, tzinfo=UTC), SNAPSHOT),  # Monday
        (datetime(2025, 9, 18, 19, tzinfo=UTC), datetime(2025, 9, 16, 16, tzinfo=UTC)),  # Thursday
        (datetime(2025, 12, 6, 15, tzinfo=UTC), datetime(2025, 12, 5, 17, tzinfo=UTC)),  # winter
    ],
)
def test_snapshot_time(kickoff, expected):
    assert snapshot_time(kickoff) == expected


def recording(trades, tmp_path, result="yes"):
    """One match in the two file formats. Trades: (minutes after snapshot, price, count, taker)."""
    row = {"Date": "13/09/2025", "Time": "15:00", "HomeTeam": "Arsenal", "AwayTeam": "Wolves",
           "AvgH": 2.0, "AvgD": 3.6, "AvgA": 4.0, "Avg>2.5": 1.95, "Avg<2.5": 1.95,
           "FTHG": 1, "FTAG": 0}  # fmt: skip
    for file in ("E0", "SP1", "I1", "D1", "F1"):
        pd.DataFrame([row])[: 1 if file == "E0" else 0].to_csv(tmp_path / f"{file}-2526.csv")
    sides = {"ARS": "Arsenal", "WOL": "Wolverhampton", "TIE": "Tie"}
    results = {"ARS": result, "WOL": "no", "TIE": "no"}
    ticker = "KXEPLGAME-25SEP13ARSWOL"
    pd.DataFrame(
        [
            {"ticker": f"{ticker}-{k}", "yes_sub_title": v, "result": results[k]}
            for k, v in sides.items()
        ]
    ).to_parquet(tmp_path / "markets.parquet")
    pd.DataFrame(
        {
            "ticker": f"{ticker}-ARS",
            "count": np.array([t[2] for t in trades], dtype="int64"),
            "yes_price": np.array([t[1] for t in trades], dtype="int64"),
            "taker_side": [t[3] for t in trades],
            "created_time": pd.to_datetime(
                [SNAPSHOT + timedelta(minutes=t[0]) for t in trades], utc=True
            ),
        }
    ).to_parquet(tmp_path / "trades.parquet")
    return load(tmp_path, tmp_path)


def run(rec):
    start = datetime(2025, 9, 1, tzinfo=UTC)
    return replay(rec, with_rule(0.01, LIFETIMES[-1]), start, start + timedelta(days=30))


def home_yes(ledger):
    return next(o for o in ledger.orders.values() if (o["contract"], o["side"]) == ("home", "yes"))


def test_end_to_end(tmp_path):
    ledger = run(recording([(60, 40, 500, "yes")], tmp_path))
    order = home_yes(ledger)
    assert len(ledger.orders) == 6 and order["filled"] == order["count"]
    # The tape traded at 0.40 but the order pays its own limit and the taker fee.
    assert order["cost"] == pytest.approx(order["filled"] * order["limit"])
    assert order["fees"] == pytest.approx(order["filled"] * taker_fee(order["limit"], 0.07))
    [payout] = ledger.of("payout")
    assert payout["pnl"] == pytest.approx(order["filled"] - order["cost"] - order["fees"])
    closing = {order["event_id"]: {c: 0.4 for c in ("home", "draw", "away")}}
    result = summary(ledger, 10_000.0, closing, resamples=100)
    assert "not live" in result["label"] and result["all"]["pnl"] == round(payout["pnl"], 2)
    judged = result["at_closing_odds"]
    assert judged["move_if_filled"] == pytest.approx(0.4 - order["fair"], abs=1e-4)
    paid = (order["cost"] + order["fees"]) / order["filled"]
    assert judged["expected_return"] == pytest.approx(0.4 / paid - 1, abs=1e-4)


@pytest.mark.parametrize(
    "trade",
    [
        (-10, 40, 500, "yes"),  # before the order
        (0.5, 40, 500, "yes"),  # inside the latency allowance
        (23 * 60, 40, 500, "yes"),  # after kick-off
        (60, 48, 500, "yes"),  # above the limit, and inside our own quotes
        (60, 40, 1, "yes"),  # half of one contract
    ],
)
def test_no_fill(tmp_path, trade):
    ledger = run(recording([trade], tmp_path))
    assert home_yes(ledger)["filled"] == 0
    assert summary(ledger, 10_000.0, {})["all"] == {"orders": 0}


def test_queue_and_participation_rules():
    tape = Tape(
        np.array([SNAPSHOT.timestamp() + 60 * m for m in (5, 6, 7, 8)]),
        np.array([0.45, 0.45, 0.44, 0.40]),
        np.array([10.0, 10.0, 10.0, 100.0]),
        np.array([False, True, False, True]),
    )
    exchange = RecordedExchange(Recording({}, {}, {}, {"M": tape}, {}))
    exchange.now = SNAPSHOT
    exchange.submit(Order("yes", "M", "home", "yes", 0.45, 12, KICKOFF))
    exchange.submit(Order("no", "M", "home", "no", 0.55, 12, KICKOFF))
    exchange.now = KICKOFF
    # YES at 0.45: a seller at our own price may have hit someone ahead of us, so 5 + 5 + 2.
    assert exchange.fills("yes")[1].tolist() == [5, 5, 2]
    # NO at 0.55 is an offer at 0.45: only the seller who took 0.45 would have met it first.
    assert exchange.fills("no")[1].tolist() == [5]


def test_disagreeing_result_is_refused(tmp_path):
    with pytest.raises(ValueError, match="disagree"):
        recording([(60, 40, 500, "yes")], tmp_path, result="no")
