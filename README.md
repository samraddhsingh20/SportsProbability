# Automated Sports Probability Forecaster

Reads live football odds over REST, removes the bookmaker's margin, backs out a Dixon-Coles
goals model for each match, and prices binary contracts that pay $1 if an event happens. It
runs as a scheduled serverless job on GitHub Actions and buys contracts that are cheaper than
their fair value, on paper or on Kalshi's demo exchange. **It never uses real money.**

```
The Odds API ──► devig.py ──────► calibrate.py ─────► contracts.py ─────► venues.py ──► ledger
 (REST)          power method     Brent, twice        fair value, edge,    paper or      (JSONL on a
                 per market       + Dixon-Coles       Kelly, risk limits   Kalshi demo    git branch)
                                  + refine.py
```

## Try it

```bash
pip install -e ".[dev]"
pytest
forecaster price --h2h 2.0 3.6 4.0 --totals 1.95 1.95    # no API key needed
THE_ODDS_API_KEY=... forecaster run                      # one live pass, paper trading
```

## How a match is priced

1. **Remove the margin.** `1/odds` sums to more than one. The power method finds the `k` with
   `sum((1/odds_i)^k) = 1` using Brent's method. For `k > 1` this takes proportionally more
   from longshots, which is the direction of the favourite-longshot bias.
2. **Calibrate goal volatility.** *Goal volatility* here means the standard deviation of total
   goals in the match, `sqrt(Var(X + Y))`. Like an option's implied volatility, it isn't
   quoted; it is the value that makes the model reproduce a quoted price. Brent's method
   solves total goals from the over/under price, then the home/away split from the 1X2 prices.
   It is dynamic in the sense that it is solved again for every match on every run.
3. **Correct the draw.** Independent Poisson scores produce too few draws. The Dixon-Coles
   matrix reweights 0-0, 1-0, 0-1 and 1-1 with one parameter, rho. A negative rho adds draws.
4. **Refine the grid.** A fitted shape correction and a minimum-entropy adjustment make the grid
   reprice the home, draw, away and under quotes exactly, moving it as little as possible.
5. **Price and trade.** Every contract is a sum over the same scoreline grid, so prices can't
   contradict each other. A trade needs a price at least 2 cents below fair value after fees.

The calibration is triangular. The Dixon-Coles adjustment cancels along every row and column
of the grid, so rho changes neither the under-2.5 probability nor `P(home) - P(away)`. That is
why each step has one unknown, and why the draw is a genuine check on the model. The
derivation is at the top of [`goals.py`](src/forecaster/goals.py), and `tests/test_model.py`
checks every identity.

## Measured results

22 leagues, July 2005 to September 2026, 156,491 matches. Settings were fitted on 118,148 matches
before July 2021 and compared on the next 30,055. The table shows a **holdout of 8,288 matches from
July 2025 onwards**, read once, after the settings were committed.

| Question | Result on the holdout |
|---|---|
| Is there a favourite-longshot bias to remove? | Yes. Calibration slope 1.094 ± 0.030, where 1 is unbiased |
| Does the power method remove it? | Slope becomes 0.996 ± 0.028. Log loss improves by 0.0007 (95% CI -0.0000 to 0.0015); on the 118,148 older matches by 0.0006 (0.0004 to 0.0008) |
| Does Dixon-Coles help with draws? | Yes. Log loss of the draw improves by 0.0012 (0.0006 to 0.0018) over independent Poisson |
| Does the refined grid beat Dixon-Coles? | Yes. Log loss of the exact score improves by 0.0031 (0.0019 to 0.0043) |
| Does the trading rule make money? | Not established. 273 trades returned +10.4% on cost, 95% CI -0.1% to +21.0%, at best-in-market prices that no single account could always get |

These are real but small effects. All results, including what failed, are in
[docs/RESULTS.md](docs/RESULTS.md). How each number was measured, with the command, data and
machine, is in [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

## Operation

- **Serverless:** [`forecast.yml`](.github/workflows/forecast.yml) starts a clean machine daily,
  runs one pass and exits. State is an append-only ledger on the `ledger` branch, so each
  forecast is committed before the match it describes.
- **No double orders:** an order's id is a hash of the venue, match and contract. A rerun sends
  the same id. Only GET requests are retried automatically.
- **Risk limits:** quarter Kelly, at most 1% of bankroll per order, 2% per match and 10% per
  run. Edges above 15 cents are treated as bad data. Setting the repository variable
  `TRADING_HALTED=true` stops trading and keeps forecasting.
- **Setup:** add the secret `THE_ODDS_API_KEY`. For the demo exchange, also add
  `KALSHI_DEMO_KEY_ID` and `KALSHI_DEMO_PRIVATE_KEY`.

## Limitations

- The model is fitted to market prices, so it can't beat the market it is fitted to. A trade
  needs a second, slower price. Trades compare Pinnacle's margin-free price with other venues.
- "Both teams score" is still priced 1.2 points too low on the holdout, although the refined grid
  halves the Dixon-Coles error of 2.3 points.
- The Kalshi client is tested against a fake server built from Kalshi's documentation. It has
  not yet been run against the real demo exchange. Only the Premier League is mapped.

## History

A first version ran as a scheduled GitHub Actions bot in June and July 2026, submitting
probabilities for World Cup matches to a free forecasting contest through its REST API. This
repository was published in August 2026 and reworked in December 2026. The rework fixed
the Dixon-Coles formula, the calibration and the trade signal, and added the tests and the
evaluation. The code was written with AI assistance.
