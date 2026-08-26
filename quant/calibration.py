import numpy as np

def remove_overround_power_method(odds: list) -> list:
    """Eliminates bookmaker margin using the Power Method to adjust for Favorite-Longshot Bias."""
    inv_odds = np.array([1.0 / o for o in odds], dtype=np.float64)
    margin = np.sum(inv_odds) - 1.0
    if margin <= 0: 
        return (inv_odds / np.sum(inv_odds)).tolist()
    
    k = 1.0
    for _ in range(50):
        current_sum = np.sum(inv_odds ** k)
        k += (current_sum - 1.0) / 2.0
    return (inv_odds ** k).tolist()

def apply_bayesian_shrinkage(model_prob: float, market_prob: float) -> float:
    """Blends model probability with market consensus based on deviation."""
    skew = abs(market_prob - 0.5)
    delta = abs(model_prob - market_prob)
    w_model = max(0.55, 0.85 - (skew * 0.4))
    if delta > 0.12: 
        w_model *= 0.60 
    return max(0.01, min(0.99, (w_model * model_prob) + ((1.0 - w_model) * market_prob)))