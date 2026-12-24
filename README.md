# Automated Sports Probability Forecaster

Reads live football odds over REST, removes the bookmaker's margin, backs out a Dixon-Coles
goals model for each match, and prices binary contracts that pay $1 if an event happens. It
runs as a scheduled serverless job on GitHub Actions and buys contracts that are cheaper than
their fair value, on paper or on Kalshi's demo exchange. **It never uses real money.**

```
The Odds API ──► devig.py ──────► calibrate.py ─────► contracts.py ─────► venues.py ──► ledger
 (REST)          power method     Brent, twice        fair value, edge,    paper or      (JSONL on a
                 per market       + Dixon-Coles rho   Kelly, risk limits   Kalshi demo    git branch)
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
4. **Price and trade.** Every contract is a sum over the same scoreline grid, so prices can't
   contradict each other. A trade needs a price at least 2 cents below fair value after fees.

The calibration is triangular. The Dixon-Coles adjustment cancels along every row and column
of the grid, so rho changes neither the under-2.5 probability nor `P(home) - P(away)`. That is
why each step has one unknown, and why the draw is a genuine check on the model. The
derivation is at the top of [`goals.py`](src/forecaster/goals.py), and `tests/test_model.py`
checks every identity.

## Measured results

Closing odds and results for five European leagues, 2019/20 to 2024/25 (10,707 matches). Rho
was fitted on the first four seasons and tested on the last two. Details, including the
negative results, are in [docs/RESULTS.md](docs/RESULTS.md). How each number was measured, with the
command, data and machine, is in [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

| Question | Result |
|---|---|
| Is there a favourite-longshot bias to remove? | Yes, small. Calibration slope 1.044 ± 0.023 (Pinnacle), 1.059 ± 0.023 (Bet365), where 1 is unbiased |
| Does the power method remove it? | Slope becomes 1.002 and 0.980, both consistent with 1. The log-loss gain is too small to be significant |
| Does Dixon-Coles help with draws, out of sample? | Yes. Actual 25.9%, independent Poisson 22.9%, Dixon-Coles 24.2%. Log loss improves by 0.0017 (95% CI 0.0007 to 0.0028) |
| Does the trading rule make money? | Not shown. At a 2-cent edge there were no trades against Bet365 in two seasons, and no significant profit against the best price in the market |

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
- Low scores by one team are mispriced: home clean sheets were predicted at 31.6% and happened
  28.2% of the time in the test seasons. Rho can't fix this, because it leaves each team's own
  goal distribution unchanged.
- The Kalshi client is tested against a fake server built from Kalshi's documentation. It has
  not yet been run against the real demo exchange. Only the Premier League is mapped.

## History

A first version ran as a scheduled GitHub Actions bot in June and July 2026, submitting
probabilities for World Cup matches to a free forecasting contest through its REST API. This
repository was published in August 2026 and reworked in December 2026. The rework fixed
the Dixon-Coles formula, the calibration and the trade signal, and added the tests and the
evaluation. The code was written with AI assistance.
