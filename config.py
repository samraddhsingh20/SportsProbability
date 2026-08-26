import os
import logging

# Ensure you set this in your terminal before running: export THE_ODDS_API_KEY="your_key"
THE_ODDS_API_KEY = os.getenv("THE_ODDS_API_KEY", "").strip()

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    if not THE_ODDS_API_KEY:
        logging.warning("THE_ODDS_API_KEY is missing. Ingestion layer will fail.")