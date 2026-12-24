"""Dixon-Coles scoreline distribution.

Home goals X ~ Poisson(lam), away goals Y ~ Poisson(mu), with four low scores reweighted:

    tau(0,0) = 1 - lam*mu*rho    tau(0,1) = 1 + lam*rho
    tau(1,0) = 1 + mu*rho        tau(1,1) = 1 - rho

Write d = rho * lam * mu * exp(-(lam + mu)). The four adjustments are then -d, +d, +d, -d.
They cancel along every row and column, so total mass and both marginals are unchanged, and
rho < 0 moves probability from 1-0 and 0-1 into 0-0 and 1-1. Three facts follow, and the
calibrator relies on them:

    P(X + Y <= n) does not depend on rho for n >= 2
    P(home win) - P(away win) does not depend on rho
    P(draw) = P_poisson(draw) - 2d
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
MAX_GOALS = 35  # tail mass below 1e-12 for any rate up to 8
_INVERSE: Array = 1.0 / np.maximum(np.arange(MAX_GOALS + 1.0), 1.0)
_TOTAL = np.add.outer(np.arange(MAX_GOALS + 1), np.arange(MAX_GOALS + 1))


def poisson_pmf(rate: float) -> Array:
    """P(N = 0..MAX_GOALS), as the running product of p(k) / p(k-1) = rate / k."""
    ratios = rate * _INVERSE
    ratios[0] = math.exp(-rate)
    pmf: Array = np.cumprod(ratios).astype(np.float64)
    return pmf


def rho_bounds(lam: float, mu: float) -> tuple[float, float]:
    """The range of rho that keeps all four adjusted cells non-negative."""
    return max(-1.0 / lam, -1.0 / mu), min(1.0 / (lam * mu), 1.0)


def goal_volatility(grid: Array) -> float:
    """Standard deviation of total goals: the "volatility" this project calibrates."""
    mean = float((grid * _TOTAL).sum())
    return math.sqrt(float((grid * (_TOTAL - mean) ** 2).sum()))


@dataclass(frozen=True)
class DixonColes:
    lam: float
    mu: float
    rho: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < self.lam <= 8.0 and 0.0 < self.mu <= 8.0):
            raise ValueError(f"goal rates must be in (0, 8]: {self.lam}, {self.mu}")
        lo, hi = rho_bounds(self.lam, self.mu)
        if not lo <= self.rho <= hi:
            raise ValueError(f"rho={self.rho} is outside [{lo:.4f}, {hi:.4f}]")

    @property
    def shift(self) -> float:
        """d in the module docstring: the mass moved in each of the four cells."""
        return self.rho * self.lam * self.mu * math.exp(-(self.lam + self.mu))

    @cached_property
    def grid(self) -> Array:
        """grid[x, y] = P(home scores x, away scores y)."""
        g: Array = np.outer(poisson_pmf(self.lam), poisson_pmf(self.mu)).astype(np.float64)
        g[0, 0] -= self.shift
        g[0, 1] += self.shift
        g[1, 0] += self.shift
        g[1, 1] -= self.shift
        return g

    @property
    def total_variance(self) -> float:
        """Var(X + Y) = lam + mu + 2 Cov(X, Y), where Cov(X, Y) = -d."""
        return self.lam + self.mu - 2.0 * self.shift

    @property
    def goal_volatility(self) -> float:
        """goal_volatility(self.grid) in closed form."""
        return math.sqrt(self.total_variance)
