# Automated Sports Probability Forecaster

Reads football odds over REST, removes the bookmaker's margin, backs out a Dixon-Coles goals
model for each match, and prices binary contracts that pay $1 if an event happens. A complete
trading system for the Kalshi exchange sits on top: limit orders, fills, reconciliation, risk
limits, a kill switch and monitoring, run as a scheduled serverless job on GitHub Actions.

**It has never traded real money.** It trades on paper by default, and has been
[replayed over 4.5 million recorded trades from two exchanges](docs/RESULTS.md#replay-on-recorded-exchange-prices).
Real-money mode is locked, and [not open to users in India](docs/LIVE_TRADING.md).

```
odds_api.py ──► devig.py ─────► calibrate.py ───► contracts.py ───► pipeline.py ──► kalshi.py
 The Odds API    power method    Brent, twice      fair value,       orders and      signed REST
 (REST)                          + Dixon-Coles     Kelly sizing      reconciliation  orders
                                 + refine.py                          │      ▲
                                                   risk.py ──────────┘      │
                                                   limits                   └── ledger.py
                                                                                append-only state
```

## Try it

```bash
pip install -e ".[dev]"
pytest
forecaster price --h2h 2.0 3.6 4.0 --totals 1.95 1.95    # no API key needed
THE_ODDS_API_KEY=... forecaster run                      # one pass on current odds, on paper
forecaster status                                        # health report
forecaster halt --reason "..."                           # kill switch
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
   contradict each other. On paper, a trade needs a bookmaker price at least 2 cents below fair
   value. On the exchange, fair value comes from Polymarket's live price, and the system bids on Kalshi at
   the highest whole cent that leaves half a cent after fees. Orders are repriced every 15 minutes.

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
| Does the trading system find an edge? | A small one. On 1,278 unseen matches its orders were filled 0.4% below the closing price, 95% CI 0.1% to 0.6% |
| Does it make money? | **Not shown.** At final scores the same test returned -0.5% on cost, 95% CI -4.1% to +3.2% |
| Can the edge be made larger? | Yes, in a replay, by quoting every 10 seconds and hedging every fill on the other exchange. On contracts never looked at, the return was +4.6% on cost, 95% CI +1.5% to +7.8%, with a Sharpe ratio of 8.3 over 60 days. It is limited to a few thousand dollars, and [the live system for it is not built](docs/HEDGED.md) |
| Is there a hint of an edge between bookmakers? | Not established. 273 trades returned +10.4% on cost, 95% CI -0.1% to +21.0%, at best-in-market prices that no single account could always get |

These are real but small effects. All results, including what failed, are in
[docs/RESULTS.md](docs/RESULTS.md). How each number was measured, with the command, data and
machine, is in [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

## How an order lives

```
pending ──► resting ──► done        `pending` is written to the ledger before anything is sent.
   │           ▲                    If the answer is lost, the order is `unknown` and counts as
   ├──► unknown ┤                    live until the exchange's own records settle the question.
   └──► rejected ◄┘
```

- **No double orders.** An order's id is a hash of the venue, match, contract, side and time slot. A rerun
  sends the same id, and the exchange refuses it. Only GET requests are retried automatically.
- **Reconciliation.** Every run starts by comparing its ledger with the exchange's orders and
  positions. Any difference it can't explain halts trading.
- **Requoting.** An order stays while its price is right. It is cancelled when fair value moves or its
  source goes quiet, and it expires by itself after two hours if the schedule stops.
- **Limits.** Quarter Kelly, with caps per order, match, run and account, a daily loss limit and a
  20% drawdown limit. A match counts with the most that any one final score could lose. The best
  edges are served first. An edge above 15 cents is treated as bad data.
- **Kill switch.** `forecaster halt` cancels resting orders and stops trading until `resume`. A
  drawdown or a failed reconciliation pulls it automatically. The repository variable
  `TRADING_HALTED=true` does the same from GitHub.
- **Monitoring.** Each run ends with a health report. The job fails, and GitHub sends an email, if the
  last run had failures or trading is halted.
- **Serverless.** [`forecast.yml`](.github/workflows/forecast.yml) starts a clean machine daily, makes
  one pass and exits. State is an append-only ledger on the `ledger` branch.
- **Setup.** Add the secret `THE_ODDS_API_KEY`. For the demo exchange, also add
  `KALSHI_DEMO_KEY_ID` and `KALSHI_DEMO_PRIVATE_KEY`. Without the first one the job exits quietly.

## Limitations

- The model is fitted to market prices, so it can't beat the market it is fitted to. A trade
  needs a second, slower price. The exchange rule compares Polymarket with Kalshi.
- "Both teams score" is still priced 1.2 points too low on the holdout, although the refined grid
  halves the Dixon-Coles error of 2.3 points.
- The Kalshi client is tested against a fake exchange built from Kalshi's documentation. It has
  not yet been run against the real demo exchange.
- The scheduled job on GitHub makes one paper pass a day. The exchange rule needs one every 15 minutes, on
  a scheduler that starts on time. The replay shows that the edge is gone with daily quotes. The hedged
  rule needs a server that reacts within seconds.

## History

A first version ran as a scheduled GitHub Actions bot in June and July 2026, submitting
probabilities for World Cup matches to a free forecasting contest through its REST API. This
repository was published in August 2026 and reworked in December 2026. The rework fixed
the Dixon-Coles formula, the calibration and the trade signal, and added the tests and the
evaluation, then added the exchange trading system and the replay. The code was written with AI assistance.
