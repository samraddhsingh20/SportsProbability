import numpy as np
from scipy.stats import poisson
from scipy.optimize import root_scalar
from typing import Optional
from quant.calibration import remove_overround_power_method

def match_derivatives(match_data: dict) -> Optional[dict]:
    """Extracts odds from match data and calculates derivative probabilities."""
    try:
        bookmakers = match_data.get("bookmakers", [])
        if not bookmakers: return None
            
        h2h_market = next((m for m in bookmakers[0]["markets"] if m["key"] == "h2h"), None)
        totals_market = next((m for m in bookmakers[0]["markets"] if m["key"] == "totals"), None)
        if not h2h_market: return None

        home_price = next(o["price"] for o in h2h_market["outcomes"] if o["name"] == match_data["home_team"])
        away_price = next(o["price"] for o in h2h_market["outcomes"] if o["name"] == match_data["away_team"])
        draw_price = next(o["price"] for o in h2h_market["outcomes"] if o["name"].lower() == "draw")
        
        under_2_5_odds = None
        if totals_market:
            under_2_5_odds = next((o["price"] for o in totals_market["outcomes"] if o["name"] == "Under" and o.get("point") == 2.5), None)

        true_probs = remove_overround_power_method([home_price, draw_price, away_price])
        derivs = calculate_dynamic_poisson_parameters(true_probs[0], true_probs[1], true_probs[2], under_2_5_odds)
        
        return {
            "true_h2h": true_probs,
            "market_under_2_5": under_2_5_odds,
            "model_under_2_5": derivs.get("under_2_5_prob")
        }
    except Exception:
        return None

def calculate_dynamic_poisson_parameters(home_prob: float, draw_prob: float, away_prob: float, market_under_2_5_odds: Optional[float]) -> dict:
    """Uses Brent's method and a Dixon-Coles adjustment matrix to output a Poisson grid."""
    gamma_skew = np.float64(home_prob / (home_prob + away_prob))
    true_p_under = np.float64((1.0 / market_under_2_5_odds) ** 1.04 if (market_under_2_5_odds and market_under_2_5_odds > 1.0) else 0.52)

    def poisson_target_function(lambda_total):
        l_h, l_a = lambda_total * gamma_skew, lambda_total * (1.0 - gamma_skew)
        p_0_0 = np.exp(-l_h) * np.exp(-l_a)
        p_1_0 = l_h * np.exp(-l_h) * np.exp(-l_a)
        p_0_1 = np.exp(-l_h) * l_a * np.exp(-l_a)
        p_2_0 = ((l_h**2) / 2.0) * np.exp(-l_h) * np.exp(-l_a)
        p_0_2 = np.exp(-l_h) * ((l_a**2) / 2.0) * np.exp(-l_a)
        p_1_1 = l_h * np.exp(-l_h) * l_a * np.exp(-l_a)
        rho = max(-0.15, min(0.0, -0.12 * (2.5 / max(0.1, lambda_total))))
        return (p_0_0*(1.0-rho) + p_1_0*(1.0+rho) + p_0_1*(1.0+rho) + p_2_0 + p_0_2 + p_1_1*(1.0-rho)) - true_p_under

    try:
        sol = root_scalar(poisson_target_function, bracket=[0.1, 8.0], method='brentq')
        lambda_total = sol.root
    except Exception:
        lambda_total = 2.65 
        
    l_h, l_a = lambda_total * gamma_skew, lambda_total * (1.0 - gamma_skew)
    rho = max(-0.15, min(0.0, -0.12 * (2.5 / max(0.1, lambda_total))))
    
    max_goals = 8
    X, Y = np.meshgrid(np.arange(max_goals), np.arange(max_goals), indexing='ij')
    grid = poisson.pmf(X, l_h) * poisson.pmf(Y, l_a)
    
    # Apply Dixon-Coles adjustments to low-scoring states
    grid[0, 0] *= (1.0 - rho)
    grid[1, 0] *= (1.0 + rho)
    grid[0, 1] *= (1.0 + rho)
    grid[1, 1] *= (1.0 - rho)
    grid /= np.sum(grid) 
    
    return {"under_2_5_prob": float(np.sum(grid[X + Y < 2.5]))}