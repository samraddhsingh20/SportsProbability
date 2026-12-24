"""Back out Dixon-Coles parameters from market probabilities.

This is the goals-market analogue of implied volatility. A contract on total goals has one
unobserved input, the variance of the number of goals, and its price is monotone in that
input, so a root finder can invert the price. "Dynamic" means that the inversion is redone
for every match and every new quote; nothing is carried over.

The system is triangular (see goals.py), so each step is one-dimensional:

    1. total T = lam + mu    from P(under line)              Brent
    2. share s = lam / T     from P(home win) - P(away win)  Brent
    3. rho                   from history, or from P(draw)   closed form

A last step (refine.py) moves the resulting grid as little as possible so that it reprices
the home, draw, away and under quotes exactly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from forecaster.goals import Array, DixonColes, poisson_pmf, rho_bounds
from forecaster.refine import refine

T_MIN, T_MAX = 0.05, 8.0
S_MIN, S_MAX = 1e-4, 1.0 - 1e-4
_XTOL = 1e-12

# Maximum-likelihood estimate on 118,148 matches before July 2021. See docs/research.json.
HISTORICAL_RHO = -0.05


class CalibrationError(ValueError):
    """The quoted probabilities can't be reproduced by the model."""


@dataclass(frozen=True)
class Calibration:
    model: DixonColes
    market_draw: float
    model_draw: float
    grid: Array  # the scoreline grid that contracts are priced from

    @property
    def refined(self) -> bool:
        """False if the market's targets were unreachable and the plain grid is in use."""
        return self.grid is not self.model.grid

    @property
    def draw_residual(self) -> float:
        """Model minus market draw probability: a check, since the draw was not a target."""
        return self.model_draw - self.market_draw


def under_probability(total: float, line: float) -> float:
    """P(X + Y < line) for a half-integer line. X + Y is Poisson(total) up to rho terms."""
    return float(poisson_pmf(total)[: math.floor(line) + 1].sum())


def solve_total(p_under: float, line: float = 2.5) -> float:
    if line % 1.0 != 0.5 or line < 2.5:
        raise CalibrationError(f"need a half-integer line of at least 2.5, got {line}")
    lo, hi = under_probability(T_MAX, line), under_probability(T_MIN, line)
    if not lo < p_under < hi:
        raise CalibrationError(f"P(under {line}) = {p_under} is out of range")
    return float(brentq(lambda t: under_probability(t, line) - p_under, T_MIN, T_MAX, xtol=_XTOL))


def supremacy(lam: float, mu: float) -> float:
    """P(home win) - P(away win)."""
    away = poisson_pmf(mu)
    below = np.concatenate(([0.0], np.cumsum(away)[:-1]))  # P(Y < x)
    above = 1.0 - np.cumsum(away)  # P(Y > x)
    return float(poisson_pmf(lam) @ (below - above))


def solve_share(total: float, target: float) -> float:
    def error(s: float) -> float:
        return supremacy(total * s, total * (1.0 - s)) - target

    if error(S_MIN) > 0.0 or error(S_MAX) < 0.0:
        raise CalibrationError(f"supremacy {target} is unreachable with total {total:.3f}")
    return float(brentq(error, S_MIN, S_MAX, xtol=_XTOL))


def calibrate(
    p_1x2: Sequence[float], p_under: float, line: float = 2.5, rho: float | None = HISTORICAL_RHO
) -> Calibration:
    """Fit (lam, mu, rho) to margin-free probabilities.

    With a fixed ``rho`` the draw is left over as an out-of-sample check on the model.
    With ``rho=None`` the draw becomes the third target and is matched exactly, unless that
    needs an inadmissible rho, in which case rho is clipped to its bound.
    """
    home, draw, away = p_1x2
    if min(home, draw, away) <= 0.0 or abs(home + draw + away - 1.0) > 1e-6:
        raise CalibrationError(f"1X2 probabilities must be positive and sum to one: {p_1x2}")
    total = solve_total(p_under, line)
    share = solve_share(total, home - away)
    lam, mu = total * share, total * (1.0 - share)

    draw_poisson = float(poisson_pmf(lam) @ poisson_pmf(mu))
    scale = 2.0 * lam * mu * math.exp(-total)
    target_rho = (draw_poisson - draw) / scale if rho is None else rho
    lo, hi = rho_bounds(lam, mu)
    used_rho = min(max(target_rho, lo), hi)
    model = DixonColes(lam, mu, used_rho)
    refined = refine(model.grid[None], np.array([[home, away, p_under]]), line)[0]
    grid = model.grid if np.isnan(refined).any() else refined
    return Calibration(model, draw, draw_poisson - scale * used_rho, grid)
