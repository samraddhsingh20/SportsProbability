"""Every measured number in the documentation must match the JSON files that hold it."""

import json
from pathlib import Path

import pytest

from forecaster.calibrate import HISTORICAL_RHO
from forecaster.cli import EXCHANGE
from forecaster.refine import FITTED_SHAPE

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text()
RESULTS = " ".join((ROOT / "docs/RESULTS.md").read_text().split())
R = json.loads((ROOT / "docs/results.json").read_text())
RESEARCH = json.loads((ROOT / "docs/research.json").read_text())
REPLAY = json.loads((ROOT / "docs/replay.json").read_text())
DEVIG, RHO, DRAWS = R["devig_all_seasons"], R["rho_train"], R["draws_test"]


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def test_live_parameters_are_the_fitted_ones():
    assert round(RESEARCH["rho"]["value"], 2) == HISTORICAL_RHO
    shape = tuple(round(v, 3) for v in RESEARCH["shape"]["value"])
    assert shape == (FITTED_SHAPE.dispersion, FITTED_SHAPE.zeros)


def test_exchange_rule_is_the_most_profitable_development_variant():
    variants = REPLAY["development"]
    best = max(variants, key=lambda name: variants[name]["all"]["pnl"])
    hours = EXCHANGE.order_lifetime.total_seconds() / 3600
    assert best == f"{EXCHANGE.limits.min_edge}/{hours:.0f}h"
    assert all(v["all"]["ci95"][0] < 0 for v in variants.values())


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
    replay = REPLAY["test"]["all"]
    low, high = replay["ci95"]
    yield f"lost {pct(-replay['return_on_cost'])} of cost in the test months, 95% CI {pct(low)} to"
    yield f"to +{pct(high)}, because"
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
    yield f"{REPLAY['matches']} matches"
    for name in ("markets", "recorded_trades"):
        yield f"{REPLAY[name]:,}"
    dev, test = REPLAY["development"]["0.01/96h"], REPLAY["test"]
    for key in ("orders_sent", "orders_filled"):
        yield f"| {dev[key]:,} | {test[key]:,} |"
    yield f"| {dev['all']['contracts']:,} | {test['all']['contracts']:,} |"
    yield f"| ${dev['all']['cost']:,.0f} | ${test['all']['cost']:,.0f} |"
    yield f"| +${dev['all']['pnl']:,.0f} | -${-test['all']['pnl']:,.0f} |"
    for part in (dev, test):
        low, high = (f"{100 * v:.1f}" for v in part["all"]["ci95"])
        yield f"{100 * part['all']['return_on_cost']:+.1f}% [{low}, {high}]"
    yield f"| {pct(dev['max_drawdown_share'])} | {pct(test['max_drawdown_share'])} |"
    yield f"only {test['matches_with_orders']} of {test['forecasts']} test matches got any order"
    yield f"got only {test['orders_by_contract']['btts']} of {test['orders_sent']:,} orders"
    closing = [part["at_closing_odds"] for part in (dev, test)]
    yield " | ".join(f"{100 * c['expected_return']:+.1f}%" for c in closing)
    yield f"by {-100 * closing[1]['move_if_filled']:.1f} cents"
    yield f"{100 * closing[1]['move_if_unfilled']:.1f} cents in our favour"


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
        *expected_in_leftover_bias(),
    ],
)
def test_results_number(text):
    assert text in RESULTS


def test_no_trades_against_bet365_at_the_live_threshold():
    assert R["strategy_test"]["bet365_edge_0.02"]["trades"] == 0
