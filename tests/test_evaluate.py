"""The research code, on simulated matches where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from forecaster.evaluate import fit_rho, implied_models, logistic_slope, run
from forecaster.goals import DixonColes

RHO = -0.12


def simulate(n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        model = DixonColes(rng.uniform(0.8, 2.2), rng.uniform(0.6, 1.8), RHO)
        flat = model.grid.ravel()
        x, y = np.unravel_index(rng.choice(flat.size, p=flat / flat.sum()), model.grid.shape)
        i, j = np.indices(model.grid.shape)
        g = model.grid
        p = [g[i > j].sum(), g[i == j].sum(), g[i < j].sum()]
        under = g[i + j < 3].sum()
        row = {"FTHG": x, "FTAG": y}
        for prefix in ("PSC", "B365C", "PS", "B365", "Max"):
            row |= {f"{prefix}{s}": 1 / q for s, q in zip("HDA", p, strict=True)}
        rows.append(row | {"PC>2.5": 1 / (1 - under), "PC<2.5": 1 / under})
    return pd.DataFrame(rows)


def test_rho_estimator_recovers_the_truth():
    rows, fits = implied_models(simulate(6000, seed=1))
    result = fit_rho(rows, fits)
    assert abs(result["rho"] - RHO) < 3 * result["standard_error"]
    assert result["likelihood_ratio"] > 10


def test_slope_detects_bias():
    rng = np.random.default_rng(2)
    truth = rng.dirichlet((4, 2.5, 3), 20_000)
    won = np.array([rng.multinomial(1, p) for p in truth], dtype=float)
    slope, error = logistic_slope(truth, won)
    assert abs(slope - 1) < 3 * error
    flattened = truth**0.8 / (truth**0.8).sum(axis=1, keepdims=True)  # longshots overpriced
    slope, error = logistic_slope(flattened, won)
    assert slope - 1 > 5 * error


def test_full_report_runs(tmp_path):
    for season in ("2223", "2324"):
        simulate(300, seed=int(season)).to_csv(tmp_path / f"E0-{season}.csv", index=False)
    report = run(tmp_path)
    assert report["rho_train"]["matches"] > 290
    assert set(report["devig_all_seasons"]) == {"pinnacle", "bet365"}
    with pytest.raises(SystemExit):
        run(tmp_path / "missing")
