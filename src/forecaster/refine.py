"""Refine the Dixon-Coles grid so that it reprices every quote and fits score shapes better.

Dixon-Coles has a fixed shape once lam, mu and rho are set. Two corrections follow.

1. Shape, the same for every match and fitted on history:
       weight(x, y) = (x! y!) ** dispersion * exp(zeros * ([x = 0] + [y = 0]))
   A negative dispersion makes goals slightly less variable than Poisson, as in the
   Conway-Maxwell-Poisson distribution. A negative ``zeros`` makes blanks rarer.

2. Entropic calibration, separate for every match: among all grids that give the market's
   P(home), P(away) and P(under), take the one closest to the shaped grid in relative
   entropy. The solution is an exponential tilt, grid * exp(theta . indicators). Its three
   multipliers minimise a convex function, so Newton's method finds the only solution.

Everything works on a batch of matches at once. The live path uses a batch of one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

Array = NDArray[np.float64]
_TOLERANCE = 1e-10
_MAX_STEPS = 60


@dataclass(frozen=True)
class Shape:
    dispersion: float = 0.0
    zeros: float = 0.0


# Maximum likelihood on matches before July 2021. See docs/research.json.
FITTED_SHAPE = Shape(dispersion=-0.041, zeros=-0.049)


def shape_weights(shape: Shape, size: int) -> Array:
    goals = np.arange(size)
    log_weight = shape.dispersion * gammaln(goals + 1.0) + shape.zeros * (goals == 0)
    weights: Array = np.exp(log_weight[:, None] + log_weight[None, :])
    return weights


# Every scoreline is in one of six regions: home win, draw or away win, crossed with under or
# over the line. Rows are the constraints home, away and under; columns are the regions.
_REGION_MASKS: Array = np.array(
    [[1, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 1], [1, 1, 1, 0, 0, 0]], dtype=np.float64
)


def regions(size: int, line: float) -> Array:
    """One-hot region membership of each cell of the flattened grid, (size * size, 6)."""
    x, y = np.indices((size, size))
    index = 1 - np.sign(x - y) + 3 * (x + y > line)
    members: Array = np.eye(6)[index.ravel()]
    return members


def solve_multipliers(mass: Array, targets: Array) -> Array:
    """Tilts theta (n, 3) that move region masses (n, 6) onto the targets, by damped Newton."""
    masks = _REGION_MASKS
    theta = np.zeros((len(mass), 3))
    active = np.arange(len(mass))

    def evaluate(rows: NDArray[np.intp], multipliers: Array) -> tuple[Array, Array]:
        """Tilted region probabilities, and the convex dual objective."""
        tilted = mass[rows] * np.exp(multipliers @ masks)
        total = tilted.sum(axis=1)
        dual = np.log(total) - (multipliers * targets[rows]).sum(axis=1)
        return tilted / total[:, None], dual

    for _ in range(_MAX_STEPS):
        w, dual = evaluate(active, theta[active])
        values = w @ masks.T
        error = targets[active] - values
        going = np.abs(error).max(axis=1) > _TOLERANCE
        active, w, dual = active[going], w[going], dual[going]
        values, error = values[going], error[going]
        if active.size == 0:
            break
        second = np.einsum("nk,ik,jk->nij", w, masks, masks)
        hessian = second - values[:, :, None] * values[:, None, :] + 1e-13 * np.eye(3)
        step = np.linalg.solve(hessian, error[:, :, None])[:, :, 0]
        decrease = (step * error).sum(axis=1)  # positive, because the dual is convex
        scale = np.ones(active.size)
        for _ in range(30):  # halve the step until the objective really falls
            trial = evaluate(active, theta[active] + scale[:, None] * step)[1]
            bad = ~(trial <= dual - 1e-4 * scale * decrease + 1e-14)
            if not bad.any():
                break
            scale[bad] /= 2.0
        theta[active] += scale[:, None] * step
    return theta


def refine(grids: Array, targets: Array, line: float = 2.5, shape: Shape = FITTED_SHAPE) -> Array:
    """Refined copies of ``grids`` (n, size, size) that match ``targets`` (n, 3).

    The columns of ``targets`` are P(home), P(away) and P(under line). The tilt is constant
    within a region, so the solver only needs six numbers per match, whatever the grid size.
    A match whose targets can't be reached comes back as NaN, so it can't pass for a price.
    """
    n, size, _ = grids.shape
    base = (grids * shape_weights(shape, size)).reshape(n, -1)
    base = base / base.sum(axis=1, keepdims=True)
    members = regions(size, line)
    mass = base @ members
    with np.errstate(over="ignore", invalid="ignore"):  # unreachable targets diverge
        tilt = np.exp(solve_multipliers(mass, targets) @ _REGION_MASKS)
        tilt /= (mass * tilt).sum(axis=1, keepdims=True)
        values = (mass * tilt) @ _REGION_MASKS.T
    tilt[~(np.abs(values - targets).max(axis=1) <= 1e-8)] = np.nan
    result: Array = base * (tilt @ members.T)
    return result.reshape(n, size, size)
