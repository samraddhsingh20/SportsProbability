"""The hedged replay must not look ahead, fill generously, or count a hedge that nobody bought."""

from dataclasses import replace

import numpy as np
import pytest

from forecaster.contracts import fee
from forecaster.hedged import (
    RULE,
    Contract,
    Rule,
    Trades,
    fills,
    final_value,
    load,
    peak_capital,
    sharpe,
    stop_time,
    summary,
    trade,
)

START = 100_000.0
FREE = replace(RULE, maker_fee=0.0, taker_fee=0.0)


def trades(rows):
    """Rows of (seconds before the start, price, count, taker bought the outcome)."""
    rows = sorted(rows, key=lambda r: -r[0])
    return Trades(
        np.array([START - r[0] for r in rows]),
        np.array([r[1] for r in rows]),
        np.array([float(r[2]) for r in rows]),
        np.array([r[3] for r in rows], dtype=bool),
    )


MARKET = [(40_000, 0.50, 100, False), (39_990, 0.51, 100, True)]
LATER = [(30_000 - i, 0.50, 1000, False) for i in range(3)]


def contract(kalshi, polymarket=(*MARKET, *LATER), result=1.0, name="a"):
    return Contract(name, "m", "g", START, result, (trades(kalshi),), trades(polymarket))


def test_a_fill_pays_our_own_bid_and_gets_half_the_size():
    fill = fills(contract([(38_000, 0.40, 101, False)]), FREE)[0]
    assert (fill.price, fill.count, fill.side) == (pytest.approx(0.46), 50.0, 1)


@pytest.mark.parametrize(
    "price, buy, filled",
    [(0.45, False, 1), (0.46, False, 0), (0.47, False, 0), (0.40, True, 0)],
)
def test_only_a_later_sale_strictly_below_our_bid_fills_it(price, buy, filled):
    assert len(fills(contract([(38_000, price, 10, buy)]), FREE)) == filled


def test_the_other_side_is_the_mirror_image():
    # Buyers pay 0.51 on Polymarket, so NO is worth 0.49 there and our bid for NO is 0.45
    fill = fills(contract([(38_000, 0.60, 100, True)]), FREE)[0]
    assert (fill.side, fill.price) == (-1, pytest.approx(0.45))


def test_both_fees_lower_the_bid():
    fill = fills(contract([(38_000, 0.40, 10, False)]), RULE)[0]
    worth = 0.50 - fee(0.50, RULE.taker_fee) - fee(0.50, RULE.maker_fee) - RULE.min_profit
    assert fill.price == pytest.approx(np.floor(worth * 100) / 100)


def test_the_bid_does_not_know_prices_that_came_after_the_quote():
    sale = [(38_000.0, 0.40, 10, False)]  # on a full cycle, so the quote is one cycle older
    late = [(38_012, 0.80, 10, False), (38_011, 0.81, 10, True)]
    known = [(38_014, 0.80, 10, False), (38_014, 0.81, 10, True)]
    wide = replace(FREE, max_gap=1.0)
    assert fills(contract(sale, (*MARKET, *late)), wide)[0].price == pytest.approx(0.46)
    assert fills(contract(sale, (*MARKET, *known)), wide)[0].price == pytest.approx(0.76)


def test_changing_the_future_changes_no_fill():
    rng = np.random.default_rng(3)
    at = np.sort(rng.uniform(5_000, 40_000, 400))
    price = 0.5 + np.cumsum(rng.normal(0, 0.003, 400))
    market = [(t, round(p, 2), 100, bool(b)) for t, p, b in zip(at, price, at % 2 > 1, strict=True)]
    sales = [(t, 0.42, 10, False) for t in np.sort(rng.uniform(5_000, 40_000, 200))]
    cut = 15_000
    changed = [(t, p if t > cut else 0.05, n, b) for t, p, n, b in market]
    before = [
        [f for f in fills(contract(sales, m), RULE) if f.time < START - cut]
        for m in (market, changed)
    ]
    assert before[0]
    assert [(f.time, f.price) for f in before[0]] == [(f.time, f.price) for f in before[1]]


@pytest.mark.parametrize(
    "market",
    [
        [(44_000, 0.50, 10, False), (43_990, 0.51, 10, True)],  # too old
        [(40_000, 0.50, 10, False), (39_990, 0.56, 10, True)],  # too wide
        [(40_000, 0.50, 10, False)],  # only one side
    ],
)
def test_no_bid_without_a_good_reference(market):
    assert not fills(contract([(38_000, 0.30, 10, False)], market), replace(FREE, max_gap=1.0))


def test_quoting_stops_before_the_start_and_after_a_large_move():
    still = contract([], [(20_000, 0.50, 1, False), (9_000, 0.55, 1, False)])
    moved = contract([], [(20_000, 0.50, 1, False), (9_000, 0.65, 1, False)])
    assert stop_time(still, RULE) == START - 300.0
    assert stop_time(moved, RULE) == START - 9_000


def test_a_full_hedge_does_not_depend_on_the_score():
    position = trade([contract([(38_000, 0.40, 100, False)])], RULE)[0]
    assert position.hedged == 50.0
    assert position.profit(0.0) == pytest.approx(position.profit(1.0))
    assert position.profit(1.0) == pytest.approx(
        50 * (0.50 - fee(0.50, 0.05) - position.fill.price - fee(position.fill.price, 0.0175))
    )
    assert position.profit(1.0) >= 50 * RULE.min_profit - 1e-9
    assert position.locked == pytest.approx(position.profit(1.0))


def test_a_worse_hedge_price_costs_exactly_that():
    sale = [contract([(38_000, 0.40, 100, False)])]
    good, bad = (trade(sale, replace(RULE, hedge_slip=x))[0].profit(1.0) for x in (0.0, 0.01))
    assert good - bad == pytest.approx(0.50)


def test_the_hedge_uses_later_sales_only_once():
    market = (*MARKET, (37_999, 0.50, 1000, False), (37_000, 0.50, 60, False))
    sales = [(38_000, 0.40, 40, False), (37_900, 0.40, 80, False)]
    first, second = trade([contract(sales, market)], replace(FREE, max_age=1e9))
    assert (first.hedged, second.hedged) == (20.0, 10.0)  # half of 60 in all, and none too early
    assert second.profit(1.0) - second.profit(0.0) == pytest.approx(30.0)


def test_size_limits_hold():
    sales = [(38_000 - i, 0.40, 1000, False) for i in range(20)]
    alone = trade([contract(sales, MARKET)], RULE)
    assert sum(p.fill.count for p in alone) == RULE.max_unhedged
    deep = [(30_000 - i, 0.50, 10_000, False) for i in range(3)]
    both = [contract(sales, (*MARKET, *deep), name=n) for n in ("a", "b")]
    assert sum(p.fill.count for p in trade(both, replace(RULE, max_unhedged=1e9))) == 2000.0


def test_summary_counts_days_without_a_trade_and_locked_capital():
    late = replace(contract([(38_000, 0.40, 100, False)]), start=START, match="n")
    positions = trade([late], RULE)
    result = summary(positions, resamples=10)
    assert result["hedged_share"] == 1.0 and result["days"] == 1
    assert peak_capital(positions) == pytest.approx(positions[0].cost + 50 * (1 - 0.4875))
    assert final_value(positions[0]) == 1.0
    assert summary([]) == {"fills": 0}


def test_sharpe_is_yearly_and_needs_enough_days():
    daily = np.tile([1.0, 3.0], 50)
    assert sharpe(daily) == pytest.approx(2.0 / daily.std(ddof=1) * np.sqrt(365), abs=0.01)
    assert sharpe(daily[:10]) is None


def test_load_reads_only_the_requested_part(tmp_path):
    import pandas as pd

    pd.DataFrame(
        {"name": ["a", "b"], "match": "m", "group": "g", "start": START, "result": 1.0}
        | {"seen": [True, False]}
    ).to_parquet(tmp_path / "contracts.parquet")
    row = {"name": ["a", "b"], "time": 1.0, "price": 0.5, "count": 1.0, "buy": True}
    pd.DataFrame(row | {"book": 0}).to_parquet(tmp_path / "kalshi.parquet")
    pd.DataFrame(row).to_parquet(tmp_path / "polymarket.parquet")
    assert [c.name for c in load(tmp_path, seen=True)] == ["a"]
    assert [c.name for c in load(tmp_path, seen=False)] == ["b"]


def test_the_locked_rule():
    assert Rule() == RULE
    assert (RULE.min_profit, RULE.cycle, RULE.max_unhedged, RULE.max_match) == (0.04, 10, 500, 2000)
