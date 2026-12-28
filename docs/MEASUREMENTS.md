# How the numbers were measured

Measured on 24 December 2026 on a cloud virtual machine: Intel Xeon at 2.10 GHz, 4 vCPUs, Linux
6.18, Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2. Only the timings depend on the
machine.

## Replay on recorded exchange prices

**Commands:** `python scripts/fetch_exchange.py` (reads up to about 14 GB, keeps 370 MB),
`python scripts/pair_exchanges.py` (7 seconds), then `python -m forecaster.replay development` (3 minutes
on 4 cores), `... test` (2 minutes) and `... retest` (1 minute).

**Data:** Kalshi trades from the
[kalshi-trades](https://huggingface.co/datasets/TrevorJS/kalshi-trades) set (CC-BY-4.0, revision
`5c622baf`), which ends on 28 January 2026, and Polymarket trades from
[Polymarket_data](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data) (MIT, tag `v2026-12-23`,
which has since been removed. The script now reads `v2026-12-24`).
For the recorded run the raw files were downloaded with the same queries, before `fetch_exchange.py` was
written. `pair_exchanges.py` produced the files that were used. Bookmakers' closing odds are the 2025/26 files
of football-data.co.uk, read from a public mirror.

**Pairing:** matches are joined by competition, date and team names. A pair needs a clear lead over the
next best candidate. In the five leagues every result agreed with football-data's score, and in the others
the two exchanges agreed wherever both had recorded one.

| Number | How it is computed | Code |
|---|---|---|
| Fair value | Polymarket's midpoint a minute earlier, from the last buy and the last sale within two days, through the normal calibration | `polymarket_book`, `Pipeline` |
| Fills | Later recorded sales below our price only, by the rules at the top of the module | `RecordedExchange` |
| Return at final scores | (payout - cost - fees) / (cost + fees) | `summary` |
| Return at close | The same, with each contract valued at its fair value five minutes before kick-off, or at the margin-free average of bookmakers' closing odds | `polymarket_closing`, `_bookmakers` |
| 95% interval | Bootstrap over whole matches, 10,000 resamples | `_return` |

The clean test was started after commit `3f7ddde`. It first stopped with an error on a match that had no
price for total goals, before printing any result. The fix (the next commit) skips that match, which
was not being traded anyway. The correction for wrong kick-off times came after the result was
known, and lowered it.

## Hedged quoting

**Commands:** the first two scripts above, `python scripts/fetch_hedge.py` (about 15 minutes, keeps 940 MB),
then `python -m forecaster.hedged development` and `... test` (one to two minutes each). Measured on 28 December
2026 on the same kind of machine. The rule and the conditions for success were committed in `a730280`,
before the test was run.

| Number | How it is computed | Code |
|---|---|---|
| Our bid | Polymarket's last sale 3 seconds before the quote, less both fees and 4 cents, rounded down | `bids` |
| Fills | Later sales on Kalshi strictly below our bid, half of each | `fills` |
| Hedge | Later sales on Polymarket from 2 seconds after the fill, half of each, at their price less the fee | `trade` |
| Return | Profit / (price + fee paid on Kalshi), by final score. What was not hedged wins or loses | `summary` |
| Sharpe ratio | Mean / standard deviation of daily dollars, times the square root of 365. Profit counts on the day of the match, days without trades as zero. The interval resamples days | `sharpe` |
| Cash tied up | Cost on Kalshi plus $1 less the price on Polymarket, until three hours after the start | `peak_capital` |

After the test, `hedge_slip` was added for the stress test, and trades with equal times got a fixed order.
Neither changed the rule. The first run gave $1,942 and the published one $1,930.

## Large study

**Command:** `python -m forecaster.research Matches.csv --holdout --out docs/research.json` (about
80 seconds)

**Data:** `Matches.csv` from the
[Club Football Match Data](https://huggingface.co/datasets/xgabora/club-football-match-data) set,
which is compiled from football-data.co.uk. The file changes over time; the SHA-256 of the copy used
is in [research.json](research.json). Its `OddHome` columns are described as Bet365 prices, but
99.99% of them equal football-data's market *average*, so they are treated as averages. Rows need
valid odds and a margin between 0 and 20% in both markets.

| Number | How it is computed | Code |
|---|---|---|
| Bias slope | As below, on average odds | `devig_report` |
| rho | Maximum likelihood on all 118,148 training matches | `fit_rho` |
| Dispersion and zeros | Maximum likelihood on a random 40,000 of them; errors from the outer product of scores | `fit_shape` |
| Bias by season | The power method's slope in each season, inverse-variance average and chi-squared test | `season_report` |
| Leftover bias | Multinomial logit on the power method's log probabilities, fitted on train, judged on validation | `leftover_report` |
| Log-loss gains | Mean paired difference per match, bootstrap over matches | `gain` |
| Trading returns | Profit / cost at the best quoted price, no fees, edges above 15 cents excluded | `strategy_report` |

The holdout was first read after commit `4e7b549`, which froze the settings. Before
that, odds from its five largest leagues had been used once to audit the original code, without
looking at how any model scored.

**Speed:** 0.8 ms for one full live calibration, of which the two Brent solves take 0.2 ms. Median of
7 batches of 1,000 calls, one thread; batches ranged from 0.62 to 0.84 ms.

## Closing-odds study

**Command:** `python -m forecaster.evaluate data --out docs/results.json` (10 to 15 seconds)

**Data:** 30 files, five leagues by six seasons. Their combined SHA-256 is in
[results.json](results.json). They came from a public GitHub mirror of football-data.co.uk,
because the original site wasn't reachable from the machine. `scripts/fetch_data.sh` downloads from
the original site but hasn't been run, so its files may differ slightly.

`tests/test_docs.py` compares the measured figures in the README and in RESULTS.md with both JSON
files, so CI fails if they drift apart.

| Number | How it is computed | Code |
|---|---|---|
| Margin (2.7%, 5.6%) | Mean of `sum(1/odds) - 1` over 10,707 Pinnacle and 10,706 Bet365 closing prices | `compare_devig` |
| Bias slope | Logistic regression of each outcome on `logit(p)`; standard errors clustered by match | `logistic_slope` |
| Longshot rates | Mean probability and win rate of outcomes given under 15%. Each method selects its own set | `compare_devig` |
| rho = -0.060 ± 0.016 | Maximum likelihood on 2019/20 to 2022/23, goal rates fixed at market-implied values. The error comes from the observed information and ignores uncertainty in the rates | `fit_rho` |
| Draw rates and log loss | Mean over 2023/24 and 2024/25, using the rho above | `draw_report` |
| All 95% intervals | Percentile bootstrap over matches, 2,000 resamples, fixed seed | `bootstrap_ci` |
| z in the contracts table | (wins - expected wins) / sqrt(sum of p(1-p)) | `contract_report` |
| Return on cost | Total profit / total cost, one contract per signal, no fees | `strategy_backtest` |
| Goal volatility range | 5th, 50th and 95th percentile of `sqrt(Var(X + Y))` over the test matches | `draw_report` |
| Cross-check of the data | Joined to a second public copy on league, date and teams: 10,428 of 10,707 matched. Full-time score, average home odds and maximum home odds were compared | one-off script |

**Not measured:** anything in live trading, including profit, fill rates, latency and reliability.
