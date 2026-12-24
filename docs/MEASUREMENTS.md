# How the numbers were measured

Measured on 24 December 2026 on a cloud virtual machine: Intel Xeon at 2.10 GHz, 4 vCPUs, Linux
6.18, Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2. Only the timings depend on the
machine.

**Command:** `python -m forecaster.evaluate data --out docs/results.json` (10 to 15 seconds)

**Data:** 30 files, five leagues by six seasons. Their combined SHA-256 is in
[results.json](results.json). They came from a public GitHub mirror of football-data.co.uk,
because the original site wasn't reachable from the machine. `scripts/fetch_data.sh` downloads from
the original site but hasn't been run, so its files may differ slightly.

`tests/test_docs.py` compares the measured figures in the README and in RESULTS.md with
results.json, so CI fails if they drift apart.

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
