# Results

Reproduce with `scripts/fetch_data.sh` and
`python -m forecaster.evaluate data --out docs/results.json`. The
numbers below are copied from [results.json](results.json), and
[MEASUREMENTS.md](MEASUREMENTS.md) says how each was measured.

## Data

Premier League, La Liga, Serie A, Bundesliga and Ligue 1, seasons 2019/20 to 2024/25, as
published by football-data.co.uk. The run recorded here read the files from a public GitHub
mirror. Scores, average home odds and maximum home odds were cross-checked against a second public copy:
10,428 matches could be joined, and all but one agreed (a match later awarded 0-2 by the
league). The odds data isn't redistributed in this repository.

Train: 2019/20 to 2022/23. Test: 2023/24 and 2024/25. Confidence intervals are 95% bootstrap
intervals that resample whole matches.

## 1. Margin removal and the favourite-longshot bias

The slope comes from a logistic regression of outcomes on `logit(p)`. A slope of 1 means no
bias. A slope above 1 means longshots win less often than their probability says.

| Closing odds | Method | Slope ± s.e. | Log loss | Longshots (p < 15%): predicted / actual |
|---|---|---|---|---|
| Pinnacle, 2.7% margin | multiplicative | 1.044 ± 0.023 | 0.96905 | 10.8% / 10.0% |
| | power | 1.002 ± 0.022 | 0.96898 | 10.5% / 10.4% |
| | Shin | 1.014 ± 0.023 | 0.96895 | 10.5% / 10.3% |
| Bet365, 5.6% margin | multiplicative | 1.059 ± 0.023 | 0.96975 | 11.1% / 10.0% |
| | power | 0.980 ± 0.022 | 0.96959 | 10.5% / 10.7% |
| | Shin | 1.005 ± 0.022 | 0.96951 | 10.5% / 10.3% |

After the power method no bias is detectable in either book. That is weaker than proving it is
gone. The bias it removes is small, and neither method's log-loss improvement over simple
normalisation is significant (power on Pinnacle: 0.00007, CI -0.00029 to 0.00044). Shin's
method does about as well as the power method here.

## 2. Dixon-Coles rho and draws

Maximum likelihood on 7,178 training matches, with each match's goal rates fixed at their
market-implied values: **rho = -0.060 ± 0.016**, likelihood ratio 14.8 on one degree of freedom.
The standard error ignores the uncertainty in the goal rates.

On 3,466 test matches:

| | Draw probability | Log loss of the draw |
|---|---|---|
| Actual | 25.9% ± 0.7% | |
| Independent Poisson | 22.9% | 0.56588 |
| Dixon-Coles | 24.2% | 0.56418 |
| Market | 24.7% | 0.56378 |

Dixon-Coles closes about 40% of the gap to the actual rate. The market's own draw price is
still better, so the live system uses the market price for home, draw and away.

Market-implied goal volatility ranged from 1.46 to 1.92 goals (5th to 95th percentile), with a
median of 1.68.

## 3. Contracts that no input price quoted

| Contract | Predicted | Actual | z |
|---|---|---|---|
| Under 1.5 goals | 23.2% | 22.1% | -1.5 |
| Under 3.5 goals | 68.5% | 67.6% | -1.1 |
| Both teams score | 52.2% | 55.4% | **3.8** |
| Home clean sheet | 31.6% | 28.2% | **-4.4** |
| Away clean sheet | 23.5% | 22.6% | -1.3 |

The totals are well calibrated. "Both teams score" and "home clean sheet" are not: the model
expects home teams to concede nothing too often. The system records these forecasts and does
not trade them.

## 4. The trading rule

Buy a home, draw or away contract when it costs less than Pinnacle's margin-free probability by
at least the stated edge. Both prices come from the same pre-closing snapshot.

| Bought at | Minimum edge | Trades | Return on cost | 95% CI |
|---|---|---|---|---|
| Bet365 | 1 cent | 6 | +19% | -42% to +84% |
| Bet365 | 2 cents | 0 | | |
| Best price in the market | 1 cent | 588 | +5.9% | -0.8% to +12.2% |
| Best price in the market | 2 cents | 79 | +3.1% | -15.1% to +20.5% |

None of these is evidence of profit. The best-price rows are also optimistic: they assume an
account with every bookmaker, no stake limits, and that the highest price was really available.
