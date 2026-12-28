"""Every measured number in the documentation must match the JSON files that hold it."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from forecaster.calibrate import HISTORICAL_RHO
from forecaster.cli import EXCHANGE
from forecaster.hedged import RULE
from forecaster.refine import FITTED_SHAPE

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text()
RESULTS = " ".join((ROOT / "docs/RESULTS.md").read_text().split())
R = json.loads((ROOT / "docs/results.json").read_text())
RESEARCH = json.loads((ROOT / "docs/research.json").read_text())
REPLAY = json.loads((ROOT / "docs/replay.json").read_text())
HEDGED = " ".join((ROOT / "docs/HEDGED.md").read_text().split())
HEDGED_RESULTS = json.loads((ROOT / "docs/hedged.json").read_text())
DAILY = json.loads((ROOT / "docs/replay_daily.json").read_text())["test"]
DEVIG, RHO, DRAWS = R["devig_all_seasons"], R["rho_train"], R["draws_test"]


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def test_live_parameters_are_the_fitted_ones():
    assert round(RESEARCH["rho"]["value"], 2) == HISTORICAL_RHO
    shape = tuple(round(v, 3) for v in RESEARCH["shape"]["value"])
    assert shape == (FITTED_SHAPE.dispersion, FITTED_SHAPE.zeros)


def test_exchange_rule_has_the_highest_expected_profit_in_development():
    edges = {n: v for n, v in REPLAY["development"].items() if n.startswith("edge")}
    for judge in ("polymarket_close", "bookmaker_close"):
        best = max(edges, key=lambda name: edges[name][judge]["profit"])
        assert best == f"edge {EXCHANGE.limits.min_edge}"


def percent(result, brackets="[{}, {}]"):
    """+1.2% [0.9, 1.5]"""
    ends = brackets.format(*(f"{100 * v:.1f}" for v in result["ci95"]))
    return f"{100 * result['return']:+.1f}% {ends}"


def interval(gain, scale=1.0, digits=4, template="({} to {})"):
    return template.format(*(f"{scale * v:.{digits}f}" for v in gain["ci95"]))


def expected_in_readme():
    counts, hold = RESEARCH["matches"], RESEARCH["holdout"]
    yield f"{sum(counts.values()):,} matches"
    yield f"{counts['train']:,} matches"
    yield f"{counts['validation']:,}"
    yield f"holdout of {counts['holdout']:,} matches"
    for name in ("multiplicative", "power"):
        m = hold["devig"][name]
        yield f"{m['bias_slope']:.3f} ± {m['bias_slope_se']:.3f}"
    gain = hold["devig"]["power"]["gain_over_multiplicative"]
    yield f"{gain['mean']:.4f} (95% CI {gain['ci95'][0]:.4f} to {gain['ci95'][1]:.4f})"
    gain = RESEARCH["train"]["devig"]["power"]["gain_over_multiplicative"]
    yield f"{gain['mean']:.4f} {interval(gain)}"
    goals = hold["goals"]
    draw = goals["poisson"]["gain_over_dixon_coles"]["draw"]
    yield f"{-draw['mean']:.4f} ({-draw['ci95'][1]:.4f} to {-draw['ci95'][0]:.4f})"
    gain = goals["refined"]["gain_over_dixon_coles"]["exact_score"]
    yield f"{gain['mean']:.4f} {interval(gain)}"
    test = REPLAY["test"]
    recording = REPLAY["recording"]
    trades = recording["kalshi_trades"] + recording["polymarket_trades"]
    yield f"{trades / 1e6:.1f} million recorded trades"
    yield f"On {test['matches_offered']:,} unseen matches"
    low, high = test["polymarket_close"]["ci95"]
    yield f"{pct(test['polymarket_close']['return'])} below the closing price, 95% CI {pct(low)} to"
    yield f"to {pct(high)} |"
    low, high = test["result"]["ci95"]
    yield f"returned {pct(test['result']['return'])} on cost, 95% CI {pct(low)} to +{pct(high)}"
    hedged = HEDGED_RESULTS["test"]["chosen"]
    low, high = hedged["ci95"]
    yield f"+{pct(hedged['return'])} on cost, 95% CI +{pct(low)} to +{pct(high)}, with"
    yield f"with a Sharpe ratio of {hedged['daily_sharpe']:.1f} over {hedged['days']} days"
    trade = hold["strategy"]["0.02"]
    low, high = trade["ci95"]
    yield f"{trade['trades']} trades returned +{pct(trade['return_on_cost'])} on cost"
    yield f"{pct(low)} to +{pct(high)}"
    yield f"{-100 * goals['refined']['mean_error']['btts']:.1f} points too low"
    yield f"error of {-100 * goals['dixon_coles']['mean_error']['btts']:.1f} points"


def expected_in_large_study():
    for name in ("shin", "odds_ratio", "additive", "power", "multiplicative"):
        for part in ("train", "holdout"):
            m = RESEARCH[part]["devig"][name]
            yield f"{m['bias_slope']:.3f} ± {m['bias_slope_se']:.3f}"
            if name != "multiplicative":
                g = m["gain_over_multiplicative"]
                yield f"{1e4 * g['mean']:.1f} {interval(g, 1e4, 1, '[{}, {}]')}"
    for part in ("validation", "holdout"):
        gains = RESEARCH[part]["goals"]["refined"]["gain_over_dixon_coles"]
        for g in gains.values():
            yield f"{1e4 * g['mean']:.1f} {interval(g, 1e4, 1, '[{}, {}]')}".replace(
                "-0.0 [", "0.0 ["
            )
    for part in ("train", "validation", "holdout"):
        for edge in ("0.01", "0.02", "0.03"):
            t = RESEARCH[part]["strategy"][edge]
            low, high = (f"{100 * v:.1f}" for v in t["ci95"])
            yield f"{100 * t['return_on_cost']:+.1f}% [{low}, {high}]"
    yield f"rho = {RESEARCH['rho']['value']:.3f} ± {RESEARCH['rho']['standard_error']:.3f}"
    names = ("dispersion", "zeros")
    shape = RESEARCH["shape"]
    for name, value, error in zip(names, shape["value"], shape["standard_error"], strict=True):
        yield f"{name} = {value:.3f} ± {error:.3f}"


def expected_in_replay():
    recording = REPLAY["recording"]
    yield f"{recording['matches']:,} matches in {recording['competitions']} competitions"
    yield f"{recording['kalshi_trades']:,} Kalshi trades and"
    yield f"{recording['polymarket_trades']:,} Polymarket trades"
    variants = REPLAY["development"]
    parts = [variants[f"edge {EXCHANGE.limits.min_edge}"], REPLAY["test"], REPLAY["retest"]]
    yield " | ".join(f"{p['matches_offered']:,} / {p['matches_with_fills']}" for p in parts)
    for key in ("orders_sent", "orders_filled"):
        yield " | ".join(f"{p[key]:,}" for p in parts)
    yield " | ".join(f"${p['result']['cost']:,.0f}" for p in parts)
    dev, test, again = (percent(p["polymarket_close"]) for p in parts)
    yield f"{dev} | **{test}** | {again}"
    dev, _, again = (p["bookmaker_close"] for p in parts)
    yield f"{percent(dev)} | not available | {percent(again)}"
    yield " | ".join(percent(p["result"]) for p in parts)
    yield " | ".join(
        f"{'-' if p['result']['profit'] < 0 else '+'}${abs(p['result']['profit']):,.0f}"
        for p in parts
    )
    yield " | ".join(pct(p["max_drawdown_share"]) for p in parts)
    yield f"The first run gave {percent(REPLAY['test_first_run']['polymarket_close'])}"
    for variant in variants.values():
        close, bookmakers = variant["polymarket_close"], variant["bookmaker_close"]
        yield f"| {percent(close)} | {percent(bookmakers)} | "
        yield f"${abs(close['profit']):,.0f}"


def expected_in_daily_replay():
    result, close = DAILY["all"], DAILY["at_closing_odds"]
    low, high = result["ci95"]
    yield f"lost {pct(-result['return_on_cost'])} of cost, 95% interval {pct(low)} to {pct(high)}"
    yield f"closing odds it lost {pct(-close['expected_return'])}"
    yield f"by {-100 * close['move_if_filled']:.1f} cents on average"
    yield f"moved {100 * close['move_if_unfilled']:.1f} cents in our favour"
    yield f"{DAILY['orders_by_contract']['btts']} of {DAILY['orders_sent']:,} orders"


def expected_in_hedged():
    chosen, variants = (HEDGED_RESULTS["test"][k] for k in ("chosen", "variants"))

    def signed(value):
        return f"{100 * value:+.1f}%"

    def between(result):
        return " to ".join(signed(v) for v in result["ci95"])

    yield f"**{signed(chosen['return'])}** (95% CI {between(chosen)})"
    yield f"${chosen['profit']:,.0f} on ${chosen['cost']:,.0f}"
    yield f"{signed(chosen['profit_at_close'] / chosen['cost'])}, ${chosen['profit_at_close']:,.0f}"
    yield f"the score | ${chosen['locked_profit']:,.0f} |"
    low, high = chosen["sharpe_ci95"]
    yield f"**{chosen['daily_sharpe']:.1f}** (95% CI {low:.1f} to {high:.1f}, from only"
    yield "{} and {} |".format(*chosen["days_won_lost"])
    yield f"Largest drawdown | ${chosen['max_drawdown']:,.0f}"
    yield f"on both exchanges | ${chosen['peak_capital']:,.0f}"
    yield f"{chosen['fills']:,} fills in {chosen['matches']} matches"
    yield f"{100 * chosen['hedged_share']:.0f}% of contracts hedged"
    yield f"best five days | ${chosen['profit_without_best_5_days']:,.0f}"
    yield f"two months made ${variants['no match limit']['profit']:,.0f}"
    old = HEDGED_RESULTS["development"]["chosen"]
    yield f"made {pct(old['return'])} on ${old['cost']:,.0f}"
    yield f"with a Sharpe of {old['daily_sharpe']:.1f}"
    for names, shown in (
        (["every 5 s", "every 30 s", "every 60 s"], 2),
        (["hedge after 30 s", "hedge after 5 min"], 1),
        (["hedge 1 cent worse", "hedge 2 cents worse"], 0),
        ([f"profit 0.0{m}" for m in "1235"], 3),
        (["a quarter of each trade"], 0),
        (["match limit 500", "match limit 1000"], 0),
        (["no stop after a move"], 0),
    ):
        rows = [variants[name] for name in names]
        yield " / ".join(signed(r["return"]) for r in rows) + " |"
        yield between(rows[shown])
        yield " / ".join(f"{r['daily_sharpe']:.1f}" for r in rows) + " |"


def test_the_published_hedge_rule_is_the_one_in_the_code():
    assert HEDGED_RESULTS["test"]["rule"] == asdict(RULE)


def expected_in_seasons():
    seasons = RESEARCH["bias_by_season"]
    yield f"chi-squared {seasons['chi2']:.1f} on {len(seasons['slopes']) - 1} degrees of freedom"
    yield f"p = {seasons['p_value']:.2f}"
    yield f"{seasons['pooled']:.3f} ± {seasons['pooled_se']:.3f}"
    yield " and ".join(f"{seasons['slopes'][year][0]:.3f}" for year in ("2023", "2024"))


def expected_in_leftover_bias():
    left = RESEARCH["leftover_bias"]
    yield f"exponent {1 + left['longshot']['parameters'][0]:.3f}"
    for model in left.values():
        g = model["validation_gain_over_power"]
        yield f"{1e4 * g['mean']:.1f} {interval(g, 1e4, 1, '[{}, {}]')}"


def expected_in_results():
    for book in ("pinnacle", "bet365"):
        yield f"{pct(DEVIG[book]['mean_overround'])} margin"
        for name in ("multiplicative", "power", "shin"):
            m = DEVIG[book][name]
            yield (
                f"{m['bias_slope']:.3f} ± {m['bias_slope_se']:.3f} | {m['log_loss']:.5f} | "
                f"{pct(m['longshot_predicted'])} / {pct(m['longshot_actual'])}"
            )
    gain = DEVIG["pinnacle"]["power_gain_over_multiplicative"]
    yield f"{gain['mean']:.5f}, CI {gain['ci95'][0]:.5f} to {gain['ci95'][1]:.5f}"
    yield f"{RHO['matches']:,} training matches"
    yield f"rho = {RHO['rho']:.3f} ± {RHO['standard_error']:.3f}"
    yield f"likelihood ratio {RHO['likelihood_ratio']:.1f}"
    yield f"{DRAWS['matches']:,} test matches"
    yield f"{pct(DRAWS['actual_draw_rate'])} ± {pct(DRAWS['actual_standard_error'])}"
    for key in ("independent_poisson", "dixon_coles", "market"):
        yield f"{pct(DRAWS[key])} | {DRAWS['log_loss'][key]:.5f}"
    low, middle, high = DRAWS["goal_volatility_quantiles_5_50_95"]
    yield f"from {low:.2f} to {high:.2f} goals"
    yield f"median of {middle:.2f}"
    for name in ("under_1.5", "under_3.5", "btts", "home_clean_sheet", "away_clean_sheet"):
        c = R["contracts_test"][name]
        yield f"{pct(c['predicted'])} | {pct(c['actual'])} | "
        yield f"{c['z']:.1f}"
    for key, digits in (
        ("bet365_edge_0.01", 0),
        *((f"best_of_market_edge_0.0{i}", 1) for i in "12"),
    ):
        s = R["strategy_test"][key]
        low, high = s["ci95"]
        yield (
            f"{s['trades']} | +{pct(s['return_on_cost'], digits)} | "
            f"{pct(low, digits)} to +{pct(high, digits)}"
        )


@pytest.mark.parametrize("text", [*expected_in_readme()])
def test_readme_number(text):
    assert text in README


@pytest.mark.parametrize(
    "text",
    [
        *expected_in_results(),
        *expected_in_large_study(),
        *expected_in_replay(),
        *expected_in_daily_replay(),
        *expected_in_seasons(),
        *expected_in_leftover_bias(),
    ],
)
def test_results_number(text):
    assert text in RESULTS


@pytest.mark.parametrize("text", [*expected_in_hedged()])
def test_hedged_number(text):
    assert text in HEDGED


def test_no_trades_against_bet365_at_the_live_threshold():
    assert R["strategy_test"]["bet365_edge_0.02"]["trades"] == 0
