"""The refined grid, and agreement between the batch research code and the live code."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from forecaster import research
from forecaster.calibrate import HISTORICAL_RHO, calibrate
from forecaster.contracts import fair_values
from forecaster.devig import multiplicative, power, shin
from forecaster.goals import DixonColes, goal_volatility
from forecaster.refine import _REGION_MASKS, Shape, refine, regions

MARKET = [(2.0, 3.6, 4.0, 1.95, 1.95), (1.12, 9.5, 21.0, 1.4, 3.0), (6.5, 4.4, 1.5, 1.7, 2.2)]


@pytest.mark.parametrize("odds", MARKET)
def test_refined_grid_reprices_every_quote(odds):
    p, under = power(odds[:3]), float(power(odds[3:])[1])
    fit = calibrate(p.tolist(), under)
    fair = fair_values(fit.grid)
    assert fit.refined and np.all(fit.grid >= 0)
    quoted = (fair["home"], fair["draw"], fair["away"], fair["under_2.5"])
    assert quoted == pytest.approx((*p, under), abs=1e-8)


def test_no_change_when_dixon_coles_already_fits():
    grid = DixonColes(1.5, 1.1, -0.05).grid
    fair = fair_values(grid)
    target = np.array([[fair["home"], fair["away"], fair["under_2.5"]]])
    assert refine(grid[None], target, shape=Shape())[0] == pytest.approx(grid, abs=1e-9)


def test_tilt_is_the_minimum_entropy_solution():
    """Compare with a general-purpose constrained optimiser on a small grid."""
    base = DixonColes(0.6, 0.5, -0.05).grid[:4, :4]
    base = base / base.sum()
    target, masks = np.array([0.36, 0.25, 0.90]), _REGION_MASKS @ regions(4, 2.5).T
    ours = refine(base[None], target[None], shape=Shape())[0].ravel()
    b = base.ravel()
    found = minimize(
        lambda q: float((q * np.log(q / b)).sum()),
        b,
        jac=lambda q: np.log(q / b) + 1,
        bounds=[(1e-12, 1)] * 16,
        constraints=[
            {"type": "eq", "fun": lambda q: masks @ q - target, "jac": lambda q: masks},
            {"type": "eq", "fun": lambda q: q.sum() - 1, "jac": lambda q: np.ones(16)},
        ],
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert found.success
    assert ours == pytest.approx(found.x, abs=1e-5)


def test_unreachable_targets_are_nan_and_do_not_spoil_the_batch():
    grid = DixonColes(1.5, 1.1).grid
    good, bad = [0.45, 0.28, 0.5], [0.7, 0.6, 0.5]
    out = refine(np.stack([grid, grid]), np.array([good, bad]))
    assert np.isnan(out[1]).all() and out[0].sum() == pytest.approx(1)


def test_negative_dispersion_lowers_volatility():
    grid = DixonColes(1.5, 1.1).grid
    target = np.array([[0.45, 0.28, 0.5]])
    narrow = refine(grid[None], target, shape=Shape(-0.1, 0))[0]
    assert goal_volatility(narrow) < goal_volatility(refine(grid[None], target, shape=Shape())[0])


def test_batch_margin_removal_matches_the_live_code():
    q = 1 / np.array([m[:3] for m in MARKET])
    batch = research.devig_all(q)
    for name, method in {"power": power, "shin": shin, "multiplicative": multiplicative}.items():
        for row, odds in zip(batch[name], MARKET, strict=True):
            assert row == pytest.approx(method(odds[:3]), abs=1e-9)


def simulated(n=900):
    rng = np.random.default_rng(3)
    rows = []
    for i in range(n):
        h, d, a, over, under = MARKET[i % 3]
        x, y = rng.poisson((1.5, 1.2))
        date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=7 * (i // 3))
        rows.append(
            dict(MatchDate=date, Division="E0", HomeTeam=str(i), OddHome=h, OddDraw=d, OddAway=a)
            | dict(MaxHome=h * 1.1, MaxDraw=d * 1.1, MaxAway=a * 1.1, Over25=over, Under25=under)
            | dict(FTHome=x, FTAway=y)
        )
    return pd.DataFrame(rows)


def test_batch_calibration_matches_the_live_code():
    sample = research.Sample(simulated(3))
    for i, odds in enumerate(MARKET):
        fit = calibrate(power(odds[:3]).tolist(), float(power(odds[3:])[1]))
        assert (sample.lam[i], sample.mu[i]) == pytest.approx(
            (fit.model.lam, fit.model.mu), abs=1e-4
        )
        batch = sample.grids(slice(i, i + 1), HISTORICAL_RHO, Shape(-0.041, -0.049))[0]
        assert batch == pytest.approx(fit.grid[: research.SIZE, : research.SIZE], abs=1e-4)


def test_research_only_reads_the_holdout_when_asked(tmp_path, monkeypatch):
    path = tmp_path / "Matches.csv"
    simulated().to_csv(path, index=False)
    monkeypatch.setattr(research, "FIT_SAMPLE", 60)
    monkeypatch.setattr("forecaster.evaluate.N_BOOT", 20)
    assert "holdout" not in research.run(path, holdout=False)
    report = research.run(path, holdout=True)
    assert report["matches"]["holdout"] > 0
    seasons = report["bias_by_season"]
    assert "2025" not in seasons["slopes"] and 0.0 <= seasons["p_value"] <= 1.0
    assert "exact_score" in report["holdout"]["goals"]["refined"]["log_loss"]
