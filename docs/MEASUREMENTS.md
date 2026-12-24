# How the numbers were measured

Measured on 24 December 2026 on a cloud virtual machine: Intel Xeon at 2.10 GHz, 4 vCPUs, Linux
6.18, Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2. Only the timings depend on the
machine.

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

**Not measured:** profit in live trading, fill rates, and the latency or reliability of the live
services.
