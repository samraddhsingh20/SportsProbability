"""Every measured number in the documentation must match docs/results.json."""

import json
from pathlib import Path

import pytest

from forecaster.calibrate import HISTORICAL_RHO
from forecaster.refine import FITTED_SHAPE

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text()
RESULTS = " ".join((ROOT / "docs/RESULTS.md").read_text().split())
R = json.loads((ROOT / "docs/results.json").read_text())
RESEARCH = json.loads((ROOT / "docs/research.json").read_text())
DEVIG, RHO, DRAWS = R["devig_all_seasons"], R["rho_train"], R["draws_test"]


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def test_live_parameters_are_the_fitted_ones():
    assert round(RESEARCH["rho"]["value"], 2) == HISTORICAL_RHO
    shape = tuple(round(v, 3) for v in RESEARCH["shape"]["value"])
    assert shape == (FITTED_SHAPE.dispersion, FITTED_SHAPE.zeros)


def expected_in_readme():
    pin, bet = DEVIG["pinnacle"], DEVIG["bet365"]
    low, high = DRAWS["log_loss_gain"]["ci95"]
    sheet = R["contracts_test"]["home_clean_sheet"]
    yield f"{pin['matches']:,} matches"
    for book in (pin, bet):
        slope = book["multiplicative"]
        yield f"{slope['bias_slope']:.3f} ± {slope['bias_slope_se']:.3f}"
    yield f"{pin['power']['bias_slope']:.3f} and {bet['power']['bias_slope']:.3f}"
    yield (
        f"Actual {pct(DRAWS['actual_draw_rate'])}, independent Poisson "
        f"{pct(DRAWS['independent_poisson'])}, Dixon-Coles {pct(DRAWS['dixon_coles'])}"
    )
    yield f"{DRAWS['log_loss_gain']['mean']:.4f} (95% CI {low:.4f} to {high:.4f})"
    yield f"predicted at {pct(sheet['predicted'])}"
    yield f"{pct(sheet['actual'])} of the time"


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


@pytest.mark.parametrize("text", expected_in_readme())
def test_readme_number(text):
    assert text in README


@pytest.mark.parametrize("text", expected_in_results())
def test_results_number(text):
    assert text in RESULTS


def test_no_trades_against_bet365_at_the_live_threshold():
    assert R["strategy_test"]["bet365_edge_0.02"]["trades"] == 0
