import logging
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from config import THE_ODDS_API_KEY

class OddsAPIClient:
    def __init__(self):
        self.session = requests.Session()
        retries = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount('https://', HTTPAdapter(max_retries=retries))
        self.base_url = "https://api.the-odds-api.com/v4/sports"
        
        # Scans active major leagues
        self.leagues = ["soccer_epl", "soccer_spain_la_liga", "soccer_usa_mls", "soccer_italy_serie_a"] 

    def fetch_current_market_odds(self) -> list:
        all_fixtures = []
        for league in self.leagues:
            url = f"{self.base_url}/{league}/odds"
            params = {
                "apiKey": THE_ODDS_API_KEY, 
                "regions": "eu,uk", 
                "markets": "h2h,totals", 
                "oddsFormat": "decimal"
            }
            try:
                res = self.session.get(url, params=params, timeout=10)
                if res.status_code == 200:
                    all_fixtures.extend(res.json())
                else:
                    logging.error(f"Failed to fetch {league}: HTTP {res.status_code}")
            except Exception as e:
                logging.error(f"Network error fetching odds for {league}: {e}")
        return all_fixtures