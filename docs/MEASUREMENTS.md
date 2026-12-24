# How the numbers were measured

Measured on 24 December 2026 on a cloud virtual machine: Intel Xeon at 2.10 GHz, 4 vCPUs, Linux
6.18, Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2. Only the timings depend on the
machine.

## Replay on recorded exchange prices

**Commands:** `python scripts/fetch_exchange.py` (downloads 5.7 GB, keeps 26 MB), then
`python -m forecaster.replay` (about 20 seconds) and `python -m forecaster.replay --test`.

**Data:** every public Kalshi trade from the
[kalshi-trades](https://huggingface.co/datasets/TrevorJS/kalshi-trades) set (CC-BY-4.0, revision
`5c622baf`), filtered to five leagues, and the 2025/26 files of football-data.co.uk, read from a
public mirror. The recording ends on 28 January 2026. The filtering for the recorded run was done with
the same query as `fetch_exchange.py`, before that script was written.

| Number | How it is computed | Code |
|---|---|---|
| Fair value | Market-average odds from football-data's Friday or Tuesday snapshot, through the normal calibration | `load`, `Pipeline` |
| Fills | Later recorded trades only, by the rules at the top of the module | `RecordedExchange.fills` |
| Return on cost | (payout - cost - fees) / (cost + fees), fee 0.07 x P x (1 - P) per contract | `summary` |
| 95% interval | Bootstrap over whole matches, 10,000 resamples | `summary` |
| Return at closing odds | Each filled contract valued at the margin-free closing average instead of the result | `against_closing` |

The test months were first read after commit `641ec9e`. The return at closing odds was added afterwards
to explain the loss; it changed no setting. The bookmaker side of these matches had been read before, in
the holdout of the large study. The Kalshi prices had not. Four matches in the window were postponed
and drop out, because the bookmaker file only lists their new date.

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
