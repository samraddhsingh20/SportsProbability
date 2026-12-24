"""Turn quoted decimal odds into probabilities that sum to one.

Raw implied probabilities q_i = 1 / odds_i sum to more than one; the excess is the
overround. The methods below differ only in how they assume the margin was spread
across the outcomes.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

Array = NDArray[np.float64]
_XTOL = 1e-13


def implied(odds: Sequence[float]) -> Array:
    """Raw implied probabilities, 1 / decimal odds. They still contain the margin."""
    o = np.asarray(odds, dtype=np.float64)
    if o.ndim != 1 or o.size < 2:
        raise ValueError("need at least two outcomes")
    if not np.all(np.isfinite(o)) or np.any(o <= 1.0):
        raise ValueError(f"decimal odds must be finite and greater than 1: {odds!r}")
    return 1.0 / o


def overround(odds: Sequence[float]) -> float:
    return float(implied(odds).sum() - 1.0)


def _normalise(p: Array) -> Array:
    result: Array = p / p.sum()
    return result


def multiplicative(odds: Sequence[float]) -> Array:
    """Divide by the total. Assumes the margin is proportional to probability."""
    return _normalise(implied(odds))


def power_exponent(odds: Sequence[float]) -> float:
    """The k that solves sum(q_i ** k) = 1.

    Every q_i is in (0, 1), so the sum falls strictly from n (at k = 0) to 0 as k grows.
    The root therefore exists and is unique, for an overround (k > 1) or an underround (k < 1).
    """
    q = implied(odds)

    def excess(k: float) -> float:
        return float(np.sum(q**k) - 1.0)

    hi = 2.0
    while excess(hi) > 0.0:
        hi *= 2.0
    return float(brentq(excess, 0.0, hi, xtol=_XTOL))


def power(odds: Sequence[float]) -> Array:
    """Power method, p_i = q_i ** k.

    With k > 1 a longshot is shrunk by a larger factor than a favourite, which is the
    direction of the favourite-longshot bias. The method assumes that shape; it does not
    estimate the bias from results.
    """
    return _normalise(implied(odds) ** power_exponent(odds))  # removes the last ~1e-13


def shin(odds: Sequence[float]) -> Array:
    """Shin (1993): the margin protects the bookmaker from a fraction z of insiders."""
    q = implied(odds)
    total = float(q.sum())
    if total <= 1.0 + 1e-12:  # no margin to explain
        return _normalise(q)

    def probabilities(z: float) -> Array:
        root = np.sqrt(z * z + 4.0 * (1.0 - z) * q * q / total)
        return np.asarray((root - z) / (2.0 * (1.0 - z)), dtype=np.float64)

    z = brentq(lambda v: float(probabilities(v).sum() - 1.0), 0.0, 0.9, xtol=_XTOL)
    return _normalise(probabilities(float(z)))


METHODS = {"multiplicative": multiplicative, "power": power, "shin": shin}
