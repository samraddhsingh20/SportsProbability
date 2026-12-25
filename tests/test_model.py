"""The maths: every identity the design depends on, checked by brute force."""

import math

import numpy as np
import pytest
from scipy.stats import poisson

from forecaster.calibrate import CalibrationError, calibrate, solve_total, supremacy
from forecaster.contracts import (
    PAYOFFS,
    RiskLimits,
    edge,
    fair_values,
    kelly_fraction,
    settles_yes,
    stake_fraction,
)
from forecaster.devig import METHODS, implied, multiplicative, overround, power, power_exponent
from forecaster.goals import MAX_GOALS, DixonColes, rho_bounds
from forecaster.risk import Exposure, at_risk

RNG = np.random.default_rng(7)
ODDS = [(2.1, 3.4, 3.6), (1.02, 21.0, 51.0), (1.01, 26.0, 67.0), (11.0, 5.5, 1.28), (1.9, 1.9)]
RATES = [(1.5, 1.2), (0.3, 0.4), (3.2, 0.6), (2.6, 2.4)]


@pytest.mark.parametrize("method", METHODS.values())
@pytest.mark.parametrize("odds", ODDS)
def test_devig_gives_probabilities_in_the_same_order(method, odds):
    p = method(odds)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(p > 0)
    assert list(np.argsort(p)) == list(np.argsort(implied(odds)))


@pytest.mark.parametrize("odds", ODDS)
def test_power_root_is_solved(odds):
    k = power_exponent(odds)
    assert np.sum(implied(odds) ** k) == pytest.approx(1.0, abs=1e-10)
    assert (k > 1) == (overround(odds) > 0)


def test_power_handles_an_underround():
    assert power_exponent((2.2, 2.2)) < 1
    assert power((2.2, 2.2)) == pytest.approx([0.5, 0.5])


def test_fair_odds_are_left_alone():
    p = np.array([0.45, 0.27, 0.28])
    for method in METHODS.values():
        assert method(1 / p) == pytest.approx(p, abs=1e-9)


def test_power_takes_more_margin_from_the_longshot():
    odds = (1.3, 5.5, 11.0)
    shrink = power(odds) / implied(odds)
    assert shrink[0] > shrink[1] > shrink[2]
    assert power(odds)[2] < multiplicative(odds)[2]


@pytest.mark.parametrize("odds", [(1.0, 3.0), (0.5, 3.0), (math.nan, 2.0), (2.0,)])
def test_bad_odds_are_rejected(odds):
    with pytest.raises(ValueError):
        power(odds)


@pytest.mark.parametrize(("lam", "mu"), RATES)
def test_tau_keeps_total_mass_and_both_marginals(lam, mu):
    plain, fitted = DixonColes(lam, mu, 0.0).grid, DixonColes(lam, mu, -0.1).grid
    assert fitted.sum() == pytest.approx(1.0, abs=1e-9)
    assert fitted.sum(axis=0) == pytest.approx(plain.sum(axis=0), abs=1e-14)
    assert fitted.sum(axis=1) == pytest.approx(plain.sum(axis=1), abs=1e-14)


@pytest.mark.parametrize(("lam", "mu"), RATES)
def test_grid_matches_the_published_tau(lam, mu):
    rho = -0.1
    plain, fitted = DixonColes(lam, mu).grid, DixonColes(lam, mu, rho).grid
    assert fitted[0, 0] == pytest.approx(plain[0, 0] * (1 - lam * mu * rho))
    assert fitted[0, 1] == pytest.approx(plain[0, 1] * (1 + lam * rho))
    assert fitted[1, 0] == pytest.approx(plain[1, 0] * (1 + mu * rho))
    assert fitted[1, 1] == pytest.approx(plain[1, 1] * (1 - rho))


@pytest.mark.parametrize(("lam", "mu"), RATES)
def test_only_the_draw_depends_on_rho(lam, mu):
    plain, model = DixonColes(lam, mu), DixonColes(lam, mu, -0.1)
    before, after = fair_values(plain.grid), fair_values(model.grid)
    assert after["under_2.5"] == pytest.approx(before["under_2.5"], abs=1e-14)
    assert after["home"] - after["away"] == pytest.approx(before["home"] - before["away"])
    assert after["draw"] - before["draw"] == pytest.approx(-2 * model.shift)
    assert after["draw"] > before["draw"]


@pytest.mark.parametrize(("lam", "mu"), RATES)
def test_goal_volatility_is_the_grid_standard_deviation(lam, mu):
    model = DixonColes(lam, mu, -0.1)
    x, y = np.indices(model.grid.shape)
    mean = (model.grid * (x + y)).sum()
    variance = (model.grid * (x + y - mean) ** 2).sum()
    assert mean == pytest.approx(lam + mu)
    assert model.goal_volatility == pytest.approx(math.sqrt(variance), abs=1e-7)


def test_inadmissible_rho_is_rejected():
    lo, hi = rho_bounds(1.5, 1.2)
    for rho in (lo - 0.01, hi + 0.01):
        with pytest.raises(ValueError):
            DixonColes(1.5, 1.2, rho)


def test_calibration_recovers_known_parameters():
    for _ in range(200):
        lam, mu = RNG.uniform(0.3, 3.5, 2)
        rho = RNG.uniform(-0.15, 0.05)
        fair = fair_values(DixonColes(lam, mu, rho).grid)
        p = (fair["home"], fair["draw"], fair["away"])
        fit = calibrate(p, fair["under_2.5"], rho=None)
        assert (fit.model.lam, fit.model.mu) == pytest.approx((lam, mu), abs=1e-7)
        assert fit.model.rho == pytest.approx(rho, abs=1e-6)
        assert fit.draw_residual == pytest.approx(0.0, abs=1e-9)


def test_calibration_reprices_its_inputs_at_any_line():
    p = power((1.8, 3.7, 4.6))
    for line in (2.5, 3.5):
        fit = calibrate(p.tolist(), 0.55, line)
        fair = fair_values(fit.model.grid)
        assert fair[f"under_{line}"] == pytest.approx(0.55, abs=1e-9)
        assert fair["home"] - fair["away"] == pytest.approx(p[0] - p[2], abs=1e-9)
        assert fit.draw_residual == pytest.approx(fair["draw"] - p[1], abs=1e-9)


def test_impossible_prices_raise():
    with pytest.raises(CalibrationError):
        solve_total(0.9999999)
    with pytest.raises(CalibrationError):
        solve_total(0.5, line=1.5)  # P(under 1.5) does depend on rho
    with pytest.raises(CalibrationError):
        calibrate((0.98, 0.01, 0.01), 0.95)  # a near-certain win needs goals
    with pytest.raises(CalibrationError):
        calibrate((0.5, 0.5, 0.5), 0.5)


def test_supremacy_is_antisymmetric():
    assert supremacy(1.7, 0.9) == pytest.approx(-supremacy(0.9, 1.7))
    assert supremacy(1.3, 1.3) == pytest.approx(0.0, abs=1e-9)


def test_contracts_are_coherent():
    fair = fair_values(DixonColes(1.6, 1.1, -0.06).grid)
    assert fair["home"] + fair["draw"] + fair["away"] == pytest.approx(1.0, abs=1e-9)
    for line in ("1.5", "2.5", "3.5"):
        assert fair[f"over_{line}"] + fair[f"under_{line}"] == pytest.approx(1.0, abs=1e-9)
    assert settles_yes("btts", 1, 1) and not settles_yes("btts", 2, 0)
    assert settles_yes("under_2.5", 1, 1) and settles_yes("away", 0, 1)
    assert set(fair) == set(PAYOFFS)


def test_edge_and_kelly():
    assert edge(0.55, 0.50) == pytest.approx(0.05)
    assert edge(0.55, 0.50, 0.07) == pytest.approx(0.0325)
    assert kelly_fraction(0.55, 0.50) == pytest.approx(0.10)
    assert kelly_fraction(0.45, 0.50) == 0.0
    grid = np.linspace(0.001, 0.5, 5000)  # brute-force the growth rate
    p, c = 0.6, 0.45
    growth = p * np.log(1 + grid * (1 - c) / c) + (1 - p) * np.log(1 - grid)
    assert grid[growth.argmax()] == pytest.approx(kelly_fraction(p, c), abs=1e-3)


def test_risk_limits_bind():
    limits = RiskLimits()
    assert stake_fraction(0.60, 0.50, 0, limits, 0) == limits.max_per_order
    assert stake_fraction(0.51, 0.50, 0, limits, 0) == 0.0  # edge too small
    assert stake_fraction(0.90, 0.50, 0, limits, 0) == 0.0  # edge too good to be true
    assert stake_fraction(0.60, 0.50, 0, limits, limits.max_per_run) == 0.0


def position(contract, side, limit, count, filled=None, event="e"):
    """An order: resting if ``filled`` is None, else done with that many contracts."""
    held = filled or 0.0
    return {
        "event_id": event, "contract": contract, "side": side, "limit": limit, "count": count,
        "status": "resting" if filled is None else "done",
        "filled": held, "cost": held * limit, "fees": 0.0,
    }  # fmt: skip


@pytest.mark.parametrize(
    "orders, worst",
    [
        ([position("home", "yes", 0.4, 100, 100)], 40.0),
        # YES and NO of one contract can't both lose: 100 are paid back whatever happens.
        ([position("home", "yes", 0.4, 100, 100), position("home", "no", 0.5, 100, 100)], 0.0),
        # But while they only rest, one may fill without the other.
        ([position("home", "yes", 0.4, 100), position("home", "no", 0.5, 100)], 50.0),
        # Two names for nearly the same bet lose together, for example at 0-0.
        ([position("home", "yes", 0.4, 100, 100), position("draw", "no", 0.7, 100, 100)], 110.0),
        ([position("over_2.5", "yes", 0.5, 100, 100), position("btts", "yes", 0.5, 100)], 100.0),
        # Home, draw and away together always pay once.
        ([position(c, "yes", 0.3, 100, 100) for c in ("home", "draw", "away")], 0.0),
    ],
)
def test_worst_case_of_a_match(orders, worst):
    exposure = Exposure(orders, 0.0)
    assert exposure.match("e") == pytest.approx(worst)
    assert exposure.total == pytest.approx(worst)
    assert exposure.collateral == pytest.approx(sum(at_risk(o, 0.0) for o in orders))


def test_worst_case_agrees_with_trying_every_score_and_every_fill():
    rng = np.random.default_rng(3)
    for _ in range(20):
        orders = [
            position(
                str(rng.choice(list(PAYOFFS))), str(rng.choice(["yes", "no"])),
                float(rng.integers(5, 95)) / 100, 10, rng.choice([None, 4.0, 10.0]),
            )
            for _ in range(5)
        ]  # fmt: skip
        worst = 0.0
        for score in np.ndindex(MAX_GOALS + 1, MAX_GOALS + 1):
            loss = 0.0
            for o in orders:
                wins = PAYOFFS[o["contract"]][score] == (o["side"] == "yes")
                each = o["limit"] - wins
                loss += o["filled"] * each if o["status"] == "done" else max(0.0, 10 * each)
            worst = max(worst, loss)
        assert Exposure(orders, 0.0).match("e") == pytest.approx(worst)


def test_room_fills_each_limit_exactly():
    exposure = Exposure([position("home", "yes", 0.4, 100, 100)], 0.0)
    count = exposure.room("e", "draw", "yes", 0.25, per_match=100.0, total=1000.0)
    exposure.add(position("draw", "yes", 0.25, count, count))
    assert exposure.match("e") == pytest.approx(100.0)
    # NO on a home win loses only where YES has already earned 60, so it has room for 160.
    fresh = Exposure([position("home", "yes", 0.4, 100, 100)], 0.0)
    assert fresh.room("e", "home", "no", 0.5, 100.0, 1000.0) == pytest.approx(320.0)
    # Another match only shares the total.
    assert fresh.room("other", "home", "yes", 0.5, 100.0, 60.0) == pytest.approx(40.0)


def test_grid_truncation_is_negligible():
    assert poisson.sf(MAX_GOALS, 8.0) < 1e-12
