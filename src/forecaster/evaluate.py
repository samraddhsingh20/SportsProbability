"""Out-of-sample evaluation on historical closing odds from football-data.co.uk.

    python -m forecaster.evaluate data/ --out docs/results.json

The directory holds one CSV per league and season, named like E0-2324.csv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from forecaster.calibrate import CalibrationError, calibrate
from forecaster.contracts import PAYOFFS, fair_values
from forecaster.devig import METHODS, overround, power

Array = NDArray[np.float64]
TRAIN = ("1920", "2021", "2122", "2223")
TEST = ("2324", "2425")
PINNACLE = ("PSCH", "PSCD", "PSCA")
BET365 = ("B365CH", "B365CD", "B365CA")
RNG_SEED = 20261224
N_BOOT = 2000


def load(directory: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(directory.glob("*-[0-9][0-9][0-9][0-9].csv")):
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frames.append(frame.assign(season=path.stem[-4:], league=path.stem[:-5]))
    if not frames:
        raise SystemExit(f"no LEAGUE-SEASON.csv files in {directory}")
    data = pd.concat(frames, ignore_index=True)
    return data.dropna(subset=["FTHG", "FTAG"]).reset_index(drop=True)


def usable(data: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Rows where every quoted price is present and is a valid decimal price."""
    present = data.dropna(subset=list(columns))
    return present[(present[list(columns)] > 1.0).all(axis=1)]


def outcomes(data: pd.DataFrame) -> Array:
    diff = (data["FTHG"] - data["FTAG"]).to_numpy()
    return np.column_stack([diff > 0, diff == 0, diff < 0]).astype(np.float64)


def bootstrap_ci(values: Array, seed: int = RNG_SEED) -> tuple[float, float]:
    """95% percentile interval for a mean, resampling whole matches."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = [float(values[rng.integers(0, n, n)].mean()) for _ in range(N_BOOT)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def logistic_slope(p: Array, won: Array) -> tuple[float, float]:
    """Slope b (and its standard error) of logit P(win) = a + b * logit(p).

    b = 1 is unbiased. b > 1 means that favourites win more, and longshots less, than p says:
    the favourite-longshot bias. Errors are clustered by match, since outcomes of a match
    are dependent.
    """
    x = np.log(p / (1.0 - p)).ravel()
    design = np.column_stack([np.ones_like(x), x])
    y = won.ravel()
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        fitted = 1.0 / (1.0 + np.exp(-design @ beta))
        hessian = design.T @ (design * (fitted * (1.0 - fitted))[:, None])
        step = np.linalg.solve(hessian, design.T @ (y - fitted))
        beta = beta + step
        if np.abs(step).max() < 1e-12:
            break
    fitted = 1.0 / (1.0 + np.exp(-design @ beta))
    scores = (design * (y - fitted)[:, None]).reshape(*p.shape, 2).sum(axis=1)
    bread = np.linalg.inv(design.T @ (design * (fitted * (1.0 - fitted))[:, None]))
    covariance = bread @ (scores.T @ scores) @ bread
    return float(beta[1]), float(np.sqrt(covariance[1, 1]))


def compare_devig(data: pd.DataFrame, columns: tuple[str, str, str]) -> dict[str, Any]:
    """Log loss, Brier score and residual bias for each overround removal method."""
    rows = usable(data, columns)
    odds, won = rows[list(columns)].to_numpy(dtype=np.float64), outcomes(rows)
    report: dict[str, Any] = {
        "matches": len(rows),
        "mean_overround": float(np.mean([overround(o) for o in odds])),
    }
    losses: dict[str, Array] = {}
    for name, method in METHODS.items():
        p = np.array([method(o) for o in odds])
        losses[name] = -np.log((p * won).sum(axis=1))
        slope, error = logistic_slope(p, won)
        longshot = p < 0.15
        report[name] = {
            "log_loss": float(losses[name].mean()),
            "brier": float(((p - won) ** 2).sum(axis=1).mean()),
            "bias_slope": slope,
            "bias_slope_se": error,
            "longshot_predicted": float(p[longshot].mean()),
            "longshot_actual": float(won[longshot].mean()),
            "longshot_count": int(longshot.sum()),
        }
    for name in ("power", "shin"):
        gain = losses["multiplicative"] - losses[name]
        report[f"{name}_gain_over_multiplicative"] = {
            "mean": float(gain.mean()),
            "ci95": bootstrap_ci(gain),
        }
    return report


def implied_models(data: pd.DataFrame) -> tuple[pd.DataFrame, list[Any]]:
    """Calibrate to Pinnacle's closing 1X2 and 2.5-goal prices, with rho = 0."""
    rows = usable(data, (*PINNACLE, "PC>2.5", "PC<2.5"))
    fits, keep = [], []
    for index, row in rows.iterrows():
        try:
            fit = calibrate(
                power([row[c] for c in PINNACLE]).tolist(),
                float(power([row["PC>2.5"], row["PC<2.5"]])[1]),
                rho=0.0,
            )
        except CalibrationError:
            continue
        fits.append(fit)
        keep.append(index)
    return rows.loc[keep], fits


def fit_rho(rows: pd.DataFrame, fits: list[Any]) -> dict[str, float]:
    """Maximum likelihood rho, with each match's rates fixed at their market-implied values."""
    lam = np.array([f.model.lam for f in fits])
    mu = np.array([f.model.mu for f in fits])
    x, y = rows["FTHG"].to_numpy(), rows["FTAG"].to_numpy()
    # d tau / d rho in each low-scoring cell; every other scoreline has tau = 1.
    slope = np.select(
        [(x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)],
        [-lam * mu, lam, mu, -np.ones_like(lam)],
        0.0,
    )

    def negative_log_likelihood(rho: float) -> float:
        return float(-np.log1p(rho * slope).sum())

    lower = max(-1.0 / float(lam.max()), -1.0 / float(mu.max())) * 0.999
    best = minimize_scalar(negative_log_likelihood, bounds=(lower, 0.1), method="bounded")
    rho = float(best.x)
    information = float(np.sum((slope / (1.0 + rho * slope)) ** 2))
    return {
        "rho": rho,
        "standard_error": information**-0.5,
        "likelihood_ratio": 2.0 * (negative_log_likelihood(0.0) - float(best.fun)),
    }


def draw_report(rows: pd.DataFrame, fits: list[Any], rho: float) -> dict[str, Any]:
    drawn = outcomes(rows)[:, 1]
    # P(draw) is linear in rho, so rescale the shift at rho = 0 instead of refitting.
    poisson = np.array([f.model_draw for f in fits])
    lam_mu = np.array([f.model.lam * f.model.mu for f in fits])
    total = np.array([f.model.lam + f.model.mu for f in fits])
    corrected = poisson - 2.0 * rho * lam_mu * np.exp(-total)
    market = np.array([f.market_draw for f in fits])

    def loss(p: Array) -> Array:
        value: Array = -(drawn * np.log(p) + (1.0 - drawn) * np.log(1.0 - p))
        return value

    gain = loss(poisson) - loss(corrected)
    return {
        "matches": len(rows),
        "actual_draw_rate": float(drawn.mean()),
        "actual_standard_error": float(drawn.std() / np.sqrt(len(drawn))),
        "independent_poisson": float(poisson.mean()),
        "dixon_coles": float(corrected.mean()),
        "market": float(market.mean()),
        "log_loss": {
            "independent_poisson": float(loss(poisson).mean()),
            "dixon_coles": float(loss(corrected).mean()),
            "market": float(loss(market).mean()),
        },
        "log_loss_gain": {"mean": float(gain.mean()), "ci95": bootstrap_ci(gain)},
        "goal_volatility_quantiles_5_50_95": np.percentile(
            np.sqrt(total - 2.0 * rho * lam_mu * np.exp(-total)), [5, 50, 95]
        ).tolist(),
    }


def contract_report(rows: pd.DataFrame, fits: list[Any], rho: float) -> dict[str, Any]:
    """Calibration of every contract, including those that no input price quoted directly."""
    values = []
    for fit in fits:
        model = type(fit.model)(fit.model.lam, fit.model.mu, rho)
        values.append(fair_values(model.grid))
    predicted = pd.DataFrame(values)
    x, y = rows["FTHG"].to_numpy(dtype=int), rows["FTAG"].to_numpy(dtype=int)
    report = {}
    for name, payoff in PAYOFFS.items():
        won, p = payoff[x, y].astype(np.float64), predicted[name].to_numpy()
        base = float(won.mean())
        brier = float(((p - won) ** 2).mean())
        report[name] = {
            "predicted": float(p.mean()),
            "actual": base,
            "z": float((won.sum() - p.sum()) / np.sqrt((p * (1.0 - p)).sum())),
            "brier": brier,
            "skill_vs_base_rate": 1.0 - brier / (base * (1.0 - base)),
        }
    return report


def strategy_backtest(
    data: pd.DataFrame, execution: tuple[str, str, str], min_edge: float
) -> dict[str, Any]:
    """Buy a 1X2 contract when its price is below Pinnacle's margin-free value.

    Fair value and execution price come from the same early snapshot (football-data's
    pre-closing columns), so no later information is used. One contract per signal.
    """
    reference = ("PSH", "PSD", "PSA")
    rows = usable(data, (*reference, *execution, *PINNACLE))
    fair = np.array([power(o) for o in rows[list(reference)].to_numpy(dtype=np.float64)])
    closing = np.array([power(o) for o in rows[list(PINNACLE)].to_numpy(dtype=np.float64)])
    price = 1.0 / rows[list(execution)].to_numpy(dtype=np.float64)
    won = outcomes(rows)
    traded = fair - price >= min_edge
    profit = np.where(traded, won - price, 0.0).sum(axis=1)
    cost = np.where(traded, price, 0.0).sum(axis=1)
    if not traded.any():
        return {"matches": len(rows), "trades": 0}
    rng = np.random.default_rng(RNG_SEED)
    samples = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(rows), len(rows))
        if cost[pick].sum() > 0:
            samples.append(profit[pick].sum() / cost[pick].sum())
    return {
        "matches": len(rows),
        "trades": int(traded.sum()),
        "return_on_cost": float(profit.sum() / cost.sum()),
        "ci95": [float(v) for v in np.percentile(samples, [2.5, 97.5])],
        "expected_edge": float((fair - price)[traded].mean()),
        "edge_against_closing_line": float((closing - price)[traded].mean()),
    }


def run(directory: Path) -> dict[str, Any]:
    data = load(directory)
    train, test = data[data["season"].isin(TRAIN)], data[data["season"].isin(TEST)]
    train_rows, train_fits = implied_models(train)
    test_rows, test_fits = implied_models(test)
    rho = fit_rho(train_rows, train_fits)
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*-[0-9][0-9][0-9][0-9].csv")):
        digest.update(path.name.encode() + path.read_bytes())
    return {
        "data": {
            "sha256": digest.hexdigest(),
            "leagues": sorted(data["league"].unique()),
            "train_seasons": TRAIN,
            "test_seasons": TEST,
        },
        "devig_all_seasons": {
            "pinnacle": compare_devig(data[data["season"] <= TEST[-1]], PINNACLE),
            "bet365": compare_devig(data[data["season"] <= TEST[-1]], BET365),
        },
        "rho_train": {"matches": len(train_rows), **rho},
        "draws_test": draw_report(test_rows, test_fits, rho["rho"]),
        "contracts_test": contract_report(test_rows, test_fits, rho["rho"]),
        "strategy_test": {
            f"{name}_edge_{minimum}": strategy_backtest(test, columns, minimum)
            for name, columns in {
                "bet365": ("B365H", "B365D", "B365A"),
                "best_of_market": ("MaxH", "MaxD", "MaxA"),
            }.items()
            for minimum in (0.01, 0.02)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(run(args.directory), indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
