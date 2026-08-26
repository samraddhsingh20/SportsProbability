import time
import logging
from config import setup_logging
from data.odds_client import OddsAPIClient
from quant.pricing import match_derivatives
from execution.scanner import PaperTrader

def run_live_scanner():
    setup_logging()
    logging.info("Initializing Live Quant Scanner (Daemon Mode)...")
    
    client = OddsAPIClient()
    trader = PaperTrader(min_edge_threshold=0.04) # Execute on 4%+ mathematical edge
    
    while True:
        try:
            logging.info("Fetching live odds and pricing derivatives...")
            live_odds = client.fetch_current_market_odds()
            
            if not live_odds:
                logging.warning("No odds retrieved. Check API key or rate limits.")
            else:
                for match in live_odds:
                    derivatives = match_derivatives(match)
                    if derivatives:
                        trader.evaluate_and_trade(match, derivatives)
                    
            logging.info("Scan cycle complete. Sleeping for 15 minutes...")
            time.sleep(900) # 15-minute cooldown to respect API rate limits
            
        except KeyboardInterrupt:
            logging.info("Keyboard interrupt received. Terminating live production scanner.")
            break
        except Exception as e:
            logging.error(f"Pipeline error during cycle: {e}")
            logging.info("Retrying in 60 seconds to maintain daemon stability...")
            time.sleep(60)

if __name__ == "__main__":
    run_live_scanner()