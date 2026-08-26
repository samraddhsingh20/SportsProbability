# Quantitative Sports Probability Forecaster

An automated, serverless pipeline designed to price and execute binary derivative contracts based on sports market data. This engine was built for live production to dynamically forecast event probabilities by eliminating market noise and identifying sharp betting edges.

## 🧠 Quantitative Engine Features

*   **Overround Elimination (Power Method):** Calibrates implied probabilities mathematically to eliminate bookmaker overround and adjust for favorite-longshot bias.
*   **Dynamic Volatility Calibration:** Utilizes **Brent's method (SciPy)** to optimize dynamic Poisson parameters, correcting draw inflation and properly skewing goal expectations.
*   **Bayesian Shrinkage Model:** Applies robust risk management by dynamically blending model-derived true probabilities with market consensus, utilizing standard deviation adjustments.
*   **H1 Sniper Architecture:** (In Live Mode) Intercepts specific First Half (H1) sharp money movements to predict complex derivative timing.

## 🚀 Quick Start (Demo Mode)

To allow for easy local evaluation without requiring live API keys, the engine defaults to `DEMO_MODE`. It processes historical snapshot data to demonstrate the mathematical routing and output payload generation.

**1. Clone the repository and install dependencies:**
```bash
git clone [https://github.com/your-username/SportsPredict-Showcase.git](https://github.com/your-username/SportsPredict-Showcase.git)
cd SportsPredict-Showcase
pip install -r requirements.txt