# Quantitative Sports Probability Forecaster

An automated, live-streaming quantitative trading daemon designed to price binary derivative contracts in global sports markets. This engine continuously ingests live bookmaker odds, calculates true probabilities by eliminating market noise, and identifies +EV (Positive Expected Value) execution opportunities.

## 🧠 Quantitative Engine Features

*   **Overround Elimination (Power Method):** Iteratively solves for implied probabilities to strip bookmaker margin (the "vig") and mathematically adjust for Favorite-Longshot Bias.
*   **Dynamic Volatility Calibration:** Utilizes **Brent's method (SciPy)** to optimize dynamic Poisson parameters, properly skewing goal expectations.
*   **Dixon-Coles Matrix Adjustment:** Applies a dependency adjustment coefficient ($\rho$) to low-scoring match states (0-0, 1-0, 0-1, 1-1) to correct inherent draw inflation in standard Poisson models.
*   **Live Execution Scanner:** Runs as a continuous daemon, comparing model-derived true probabilities against market-implied probabilities to log paper trades when edge thresholds (e.g., > 4%) are breached.

## 🏗️ System Architecture

*   `main.py`: The orchestrator that manages the continuous live execution loop.
*   `data/odds_client.py`: Ingestion layer with robust network pooling and retry logic to pull live global fixtures via The Odds API.
*   `quant/calibration.py`: Houses the Power Method and Bayesian Shrinkage risk management logic.
*   `quant/pricing.py`: Executes the Brent's method optimization and Dixon-Coles Poisson grid.
*   `execution/scanner.py`: Evaluates the delta between model and market, acting as the order execution trigger.

## 🚀 Quick Start

**1. Clone and setup the environment:**
```bash
git clone [https://github.com/your-username/SportsProbability.git](https://github.com/your-username/SportsProbability.git)
cd SportsProbability
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt