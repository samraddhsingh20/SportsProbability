"""Model selection and final test on 22 leagues, 2005 to 2026.

    python -m forecaster.research Matches.csv --out docs/research.json

Parameters are fitted on matches before July 2021. Variants are compared on July 2021 to
June 2025. Matches from July 2025 are the holdout, and are only read with --holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import astuple
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, gammaln, logit, logsumexp
from scipy.stats import chi2

from forecaster.evaluate import bootstrap_ci, logistic_slope
from forecaster.refine import Shape, refine

Array = NDArray[np.float64]
SPLITS = {
    "train": ("2005-01-01", "2021-07-01"),
    "validation": ("2021-07-01", "2025-07-01"),
    "holdout": ("2025-07-01", "2027-01-01"),
}
ODDS = ["OddHome", "OddDraw", "OddAway"]
TOTALS = ["Over25", "Under25"]
SIZE = 14
CHUNK = 6000
FIT_SAMPLE = 40_000
_X, _Y = np.indices((SIZE, SIZE))
CONTRACTS = {
    "draw": _X == _Y,
    "under_1.5": _X + _Y < 2,
    "under_3.5": _X + _Y < 4,
    "btts": (_X > 0) & (_Y > 0),
    "home_clean_sheet": _Y == 0,
    "away_clean_sheet": _X == 0,
}


def load(path: Path) -> pd.DataFrame:
    """Matches with valid average odds and a margin between 0 and 20% in both markets."""
    data = pd.read_csv(path, low_memory=False, parse_dates=["MatchDate"])
    data = data.dropna(subset=[*ODDS, *TOTALS, "FTHome", "FTAway"])
    data = data[(data[[*ODDS, *TOTALS]] > 1.0).all(axis=1)]
    for columns in (ODDS, TOTALS):
        data = data[((1.0 / data[columns]).sum(axis=1) - 1.0).between(0.0, 0.2)]
    return data.sort_values(["MatchDate", "Division", "HomeTeam"]).reset_index(drop=True)


def split(data: pd.DataFrame, name: str) -> pd.DataFrame:
    start, end = SPLITS[name]
    return data[(data["MatchDate"] >= start) & (data["MatchDate"] < end)]


def bisect(function: Any, low: float, high: float, n: int) -> Array:
    """Root of a decreasing function, for n problems at once."""
    lo, hi = np.full(n, low), np.full(n, high)
    for _ in range(50):
        middle = (lo + hi) / 2.0
        positive = function(middle) > 0.0
        lo, hi = np.where(positive, middle, lo), np.where(positive, hi, middle)
    result: Array = (lo + hi) / 2.0
    return result


def devig_all(q: Array) -> dict[str, Array]:
    """Every margin removal method that was tried, on raw implied probabilities (n, k)."""
    n, total = len(q), q.sum(axis=1)

    def shin(z: Array) -> Array:
        z = z[:, None]
        root = np.sqrt(z * z + 4.0 * (1.0 - z) * q * q / total[:, None])
        return np.asarray((root - z) / (2.0 * (1.0 - z)))

    k = bisect(lambda v: (q ** v[:, None]).sum(axis=1) - 1.0, 0.5, 4.0, n)
    z = bisect(lambda v: shin(v).sum(axis=1) - 1.0, 0.0, 0.8, n)
    c = bisect(lambda v: expit(logit(q) - v[:, None]).sum(axis=1) - 1.0, -1.0, 4.0, n)
    methods = {
        "multiplicative": q,
        "power": q ** k[:, None],
        "shin": shin(z),
        "odds_ratio": expit(logit(q) - c[:, None]),
        "additive": np.clip(q - (total[:, None] - 1.0) / q.shape[1], 1e-3, 1.0),
    }
    return {name: p / p.sum(axis=1, keepdims=True) for name, p in methods.items()}


def poisson_grids(lam: Array, mu: Array) -> Array:
    goals = np.arange(SIZE)
    a, b = (
        np.exp(-r[:, None] + goals * np.log(r[:, None]) - gammaln(goals + 1.0)) for r in (lam, mu)
    )
    return np.asarray(a[:, :, None] * b[:, None, :])


class Sample:
    """Market probabilities, implied goal rates and results for a set of matches."""

    def __init__(self, data: pd.DataFrame) -> None:
        self.p = devig_all(1.0 / data[ODDS].to_numpy(dtype=np.float64))["power"]
        self.under = devig_all(1.0 / data[TOTALS].to_numpy(dtype=np.float64))["power"][:, 1]
        self.x = np.minimum(data["FTHome"].to_numpy(dtype=int), SIZE - 1)
        self.y = np.minimum(data["FTAway"].to_numpy(dtype=int), SIZE - 1)
        n, target = len(data), self.p[:, 0] - self.p[:, 2]
        total = bisect(lambda t: np.exp(-t) * (1.0 + t + t * t / 2.0) - self.under, 0.05, 10.0, n)

        def shortfall(away_share: Array) -> Array:
            out = np.empty(n)
            for i in range(0, n, CHUNK):
                part = slice(i, i + CHUNK)
                away = total[part] * away_share[part]
                grid = poisson_grids(total[part] - away, away)
                out[part] = (grid * np.sign(_X - _Y)).sum(axis=(1, 2)) - target[part]
            return out

        share = bisect(shortfall, 1e-4, 1.0 - 1e-4, n)
        self.lam, self.mu = total * (1.0 - share), total * share

    def __len__(self) -> int:
        return len(self.x)

    def grids(self, part: slice, rho: float, shape: Shape | None) -> Array:
        """Dixon-Coles grids, refined if a shape is given."""
        lam, mu = self.lam[part], self.mu[part]
        grid = poisson_grids(lam, mu)
        shift = rho * lam * mu * np.exp(-lam - mu)
        for x, y, sign in ((0, 0, -1), (0, 1, 1), (1, 0, 1), (1, 1, -1)):
            grid[:, x, y] += sign * shift
        if shape is None:
            return np.asarray(grid / grid.sum(axis=(1, 2), keepdims=True))
        targets = np.stack([self.p[part, 0], self.p[part, 2], self.under[part]], axis=1)
        return refine(np.clip(grid, 1e-300, None), targets, shape=shape)

    def losses(self, rho: float, shape: Shape | None) -> tuple[dict[str, Array], dict[str, float]]:
        """Log loss of the exact score and of each contract, and each contract's mean error."""
        loss: dict[str, list[Array]] = {"exact_score": [], **{name: [] for name in CONTRACTS}}
        error: dict[str, float] = dict.fromkeys(CONTRACTS, 0.0)
        for i in range(0, len(self), CHUNK):
            part = slice(i, i + CHUNK)
            grid, x, y = self.grids(part, rho, shape), self.x[part], self.y[part]
            loss["exact_score"].append(-np.log(grid[np.arange(len(x)), x, y]))
            for name, mask in CONTRACTS.items():
                p, won = (grid * mask).sum(axis=(1, 2)), mask[x, y]
                loss[name].append(-np.log(np.where(won, p, 1.0 - p)))
                error[name] += float((p - won).sum()) / len(self)
        return {name: np.concatenate(parts) for name, parts in loss.items()}, error


def fit_rho(sample: Sample) -> tuple[float, float]:
    """Maximum likelihood rho and its standard error, with the goal rates held fixed."""
    x, y, lam, mu = sample.x, sample.y, sample.lam, sample.mu
    cells = [(x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)]
    slope = np.select(cells, [-lam * mu, lam, mu, -np.ones_like(lam)], 0.0)
    limit = -0.999 / max(float(lam.max()), float(mu.max()))
    best = minimize_scalar(
        lambda r: float(-np.log1p(r * slope).sum()), bounds=(limit, 0.05), method="bounded"
    )
    rho = float(best.x)
    return rho, float(np.sum((slope / (1.0 + rho * slope)) ** 2) ** -0.5)


def fit_shape(sample: Sample, rho: float) -> tuple[Shape, tuple[float, float]]:
    """Maximum likelihood shape, with standard errors from the outer product of scores."""

    def loss(v: Array) -> Array:
        return sample.losses(rho, Shape(float(v[0]), float(v[1])))[0]["exact_score"]

    best = minimize(
        lambda v: float(loss(v).mean()),
        np.array([-0.03, -0.03]),
        method="Nelder-Mead",
        options={
            "xatol": 2e-4,
            "fatol": 1e-8,
            "initial_simplex": [[-0.03] * 2, [0, 0], [0, -0.06]],
        },
    )
    step = 1e-3
    scores = np.stack(
        [(loss(best.x + e) - loss(best.x - e)) / (2 * step) for e in step * np.eye(2)], axis=1
    )
    errors = np.sqrt(np.diag(np.linalg.inv(scores.T @ scores)))
    return Shape(*map(float, best.x)), (float(errors[0]), float(errors[1]))


def gain(baseline: Array, candidate: Array) -> dict[str, Any]:
    return {
        "mean": float((baseline - candidate).mean()),
        "ci95": bootstrap_ci(baseline - candidate),
    }


def devig_report(data: pd.DataFrame) -> dict[str, Any]:
    diff = (data["FTHome"] - data["FTAway"]).to_numpy()
    won = np.column_stack([diff > 0, diff == 0, diff < 0]).astype(np.float64)
    methods = devig_all(1.0 / data[ODDS].to_numpy(dtype=np.float64))
    loss = {name: -np.log((p * won).sum(axis=1)) for name, p in methods.items()}
    report = {}
    for name, p in methods.items():
        slope, error = logistic_slope(p, won)
        report[name] = {
            "log_loss": float(loss[name].mean()),
            "brier": float(((p - won) ** 2).sum(axis=1).mean()),
            "bias_slope": slope,
            "bias_slope_se": error,
            "gain_over_multiplicative": gain(loss["multiplicative"], loss[name]),
        }
    return report


def season_report(data: pd.DataFrame) -> dict[str, Any]:
    """The power method's bias slope season by season. Does it vary more than chance explains?"""
    first_year = data["MatchDate"].dt.year - (data["MatchDate"].dt.month < 7)
    seasons = {
        str(year): devig_report(part)["power"] for year, part in data.groupby(first_year.to_numpy())
    }
    slopes = np.array([s["bias_slope"] for s in seasons.values()])
    weights = np.array([s["bias_slope_se"] for s in seasons.values()]) ** -2.0
    pooled = float((slopes * weights).sum() / weights.sum())
    spread = float((weights * (slopes - pooled) ** 2).sum())
    return {
        "slopes": {year: [s["bias_slope"], s["bias_slope_se"]] for year, s in seasons.items()},
        "pooled": pooled,
        "pooled_se": float(weights.sum() ** -0.5),
        "chi2": spread,
        "p_value": float(chi2.sf(spread, len(slopes) - 1)),
    }


def leftover_report(train: pd.DataFrame, validation: pd.DataFrame) -> dict[str, Any]:
    """Can anything fitted to results improve on the power method?

    Probabilities become proportional to exp(a_i) * p_i^(1 + b), fitted on the training matches.
    b is favourite-longshot bias that the power method left behind; a_i favours the draw or the
    away side whatever its price. Both are judged on the validation matches.
    """

    def inputs(data: pd.DataFrame) -> tuple[Array, NDArray[np.int64]]:
        p = devig_all(1.0 / data[ODDS].to_numpy(dtype=np.float64))["power"]
        diff = (data["FTHome"] - data["FTAway"]).to_numpy()
        return np.log(p), np.select([diff > 0, diff == 0], [0, 1], 2)

    def loss(theta: Array, log_p: Array, outcome: NDArray[np.int64]) -> Array:
        offsets = np.append(0.0, theta[1:]) if len(theta) > 1 else 0.0
        score = (1.0 + theta[0]) * log_p + offsets
        chosen = np.take_along_axis(score, outcome[:, None], axis=1)[:, 0]
        return np.asarray(logsumexp(score, axis=1) - chosen)

    old, new = inputs(train), inputs(validation)
    base = loss(np.zeros(1), *new)
    report = {}
    for name, size in (("longshot", 1), ("longshot_and_outcome", 3)):
        fit = minimize(lambda theta: float(loss(theta, *old).mean()), np.zeros(size), method="BFGS")
        report[name] = {
            "parameters": [float(v) for v in fit.x],
            "validation_gain_over_power": gain(base, loss(fit.x, *new)),
        }
    return report


def goals_report(sample: Sample, rho: float, shapes: dict[str, Shape | None]) -> dict[str, Any]:
    """Every goals model, with paired log-loss gains over plain Dixon-Coles."""
    base, _ = sample.losses(rho, None)
    report = {}
    for name, (r, shape) in {
        "poisson": (0.0, None),
        **{name: (rho, shape) for name, shape in shapes.items()},
    }.items():
        loss, error = sample.losses(r, shape)
        report[name] = {
            "log_loss": {k: float(v.mean()) for k, v in loss.items()},
            "mean_error": error,
            "gain_over_dixon_coles": {k: gain(base[k], v) for k, v in loss.items()},
        }
    return report


def strategy_report(data: pd.DataFrame, min_edge: float) -> dict[str, Any]:
    """Buy at the best price in the market when it beats the average price's fair value."""
    best = ["MaxHome", "MaxDraw", "MaxAway"]
    data = data.dropna(subset=best)
    data = data[(data[best] > 1.0).all(axis=1)]
    fair = devig_all(1.0 / data[ODDS].to_numpy(dtype=np.float64))["power"]
    price = 1.0 / data[best].to_numpy(dtype=np.float64)
    diff = (data["FTHome"] - data["FTAway"]).to_numpy()
    won = np.column_stack([diff > 0, diff == 0, diff < 0])
    edge = fair - price
    traded = (edge >= min_edge) & (edge <= 0.15)
    profit = np.where(traded, won - price, 0.0).sum(axis=1)
    cost = np.where(traded, price, 0.0).sum(axis=1)
    rng = np.random.default_rng(0)
    picks = (rng.integers(0, len(data), len(data)) for _ in range(1000))
    samples = [profit[i].sum() / cost[i].sum() for i in picks]
    return {
        "matches": len(data),
        "trades": int(traded.sum()),
        "return_on_cost": float(profit.sum() / cost.sum()),
        "ci95": [float(v) for v in np.percentile(samples, [2.5, 97.5])],
    }


def run(path: Path, holdout: bool) -> dict[str, Any]:
    data = load(path)
    train, validation = split(data, "train"), split(data, "validation")
    rho, rho_error = fit_rho(Sample(train))
    fitted_on = Sample(train.sample(min(FIT_SAMPLE, len(train)), random_state=0))
    shape, shape_error = fit_shape(fitted_on, rho)
    candidates: dict[str, Shape | None] = {
        "dixon_coles": None,
        "entropic": Shape(),
        "refined": shape,
    }
    report: dict[str, Any] = {
        "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "splits": SPLITS,
        "matches": {name: len(split(data, name)) for name in SPLITS},
        "rho": {"value": rho, "standard_error": rho_error},
        "shape": {"value": astuple(shape), "standard_error": shape_error},
        "leftover_bias": leftover_report(train, validation),
        "bias_by_season": season_report(pd.concat([train, validation])),
    }
    names = {"train": train, "validation": validation}
    if holdout:
        names["holdout"] = split(data, "holdout")
    for name, part in names.items():
        report[name] = {
            "devig": devig_report(part),
            "strategy": {str(e): strategy_report(part, e) for e in (0.0, 0.01, 0.02, 0.03)},
        }
        if name != "train":
            report[name]["goals"] = goals_report(Sample(part), rho, candidates)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    text = json.dumps(run(args.path, args.holdout), indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
