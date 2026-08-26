import logging

class PaperTrader:
    def __init__(self, min_edge_threshold=0.04):
        self.min_edge_threshold = min_edge_threshold

    def evaluate_and_trade(self, match: dict, derivatives: dict):
        match_name = f"{match['home_team']} vs {match['away_team']}"
        market_under = derivatives.get("market_under_2_5")
        model_under = derivatives.get("model_under_2_5")

        if not market_under or not model_under:
            return

        implied_under_prob = 1.0 / market_under
        edge = model_under - implied_under_prob

        # If edge is greater than threshold, trigger execution
        if edge >= self.min_edge_threshold:
            logging.info(f"[SIGNAL] {match_name} | Market: Under 2.5 Goals")
            logging.info(f"   -> Market Implied: {implied_under_prob:.2%} (Odds: {market_under}) | Model True Prob: {model_under:.2%}")
            logging.info(f"   -> Edge: +{edge:.2%} -> ACTION: PAPER TRADE EXECUTED\n")