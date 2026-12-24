"""Fair value, edge and position size for binary contracts that pay $1 if an event happens."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forecaster.goals import MAX_GOALS, DixonColes

_X, _Y = np.indices((MAX_GOALS + 1, MAX_GOALS + 1))

# Each contract is the set of scorelines on which it pays $1.
PAYOFFS = {
    "home": _X > _Y,
    "draw": _X == _Y,
    "away": _X < _Y,
    "under_1.5": _X + _Y <= 1,
    "over_1.5": _X + _Y >= 2,
    "under_2.5": _X + _Y <= 2,
    "over_2.5": _X + _Y >= 3,
    "under_3.5": _X + _Y <= 3,
    "over_3.5": _X + _Y >= 4,
    "btts": (_X >= 1) & (_Y >= 1),
    "home_clean_sheet": _Y == 0,
    "away_clean_sheet": _X == 0,
}


def settles_yes(contract: str, home_goals: int, away_goals: int) -> bool:
    return bool(PAYOFFS[contract][home_goals, away_goals])


def fair_values(model: DixonColes) -> dict[str, float]:
    """Undiscounted expected payoff of every contract, all from one scoreline grid."""
    return {name: float(model.grid[mask].sum()) for name, mask in PAYOFFS.items()}


def taker_fee(price: float, rate: float) -> float:
    """Fee per contract, rate * P * (1 - P): the shape that Kalshi uses."""
    return rate * price * (1.0 - price)


def edge(fair: float, price: float, fee_rate: float = 0.0) -> float:
    """Expected profit in dollars per contract, after the fee."""
    return fair - price - taker_fee(price, fee_rate)


def kelly_fraction(fair: float, price: float, fee_rate: float = 0.0) -> float:
    """Growth-optimal share of bankroll for a contract with all-in cost c: (p - c) / (1 - c)."""
    cost = price + taker_fee(price, fee_rate)
    return max(0.0, (fair - cost) / (1.0 - cost)) if cost < 1.0 else 0.0


@dataclass(frozen=True)
class RiskLimits:
    """Every limit is a fraction of bankroll, except min_edge, which is dollars per contract."""

    min_edge: float = 0.02
    max_edge: float = 0.15  # a larger edge is more likely to be a bad quote than a gift
    kelly_multiplier: float = 0.25
    max_per_order: float = 0.01
    max_per_match: float = 0.02
    max_per_run: float = 0.10


def stake_fraction(
    fair: float,
    price: float,
    fee_rate: float,
    limits: RiskLimits,
    match_used: float,
    run_used: float,
) -> float:
    """Share of bankroll to spend, or 0.0 for no trade."""
    if not limits.min_edge <= edge(fair, price, fee_rate) <= limits.max_edge:
        return 0.0
    return max(
        0.0,
        min(
            limits.kelly_multiplier * kelly_fraction(fair, price, fee_rate),
            limits.max_per_order,
            limits.max_per_match - match_used,
            limits.max_per_run - run_used,
        ),
    )
