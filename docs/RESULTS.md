# Results

Three studies here, and a fourth, the larger edge from [hedging across two exchanges](HEDGED.md), on
its own page. The **replay** runs the whole trading system over recorded exchange prices. The
**large study** chooses and tests the pricing settings on average odds from 22 leagues. The **closing-odds study** looks at Pinnacle and Bet365 separately in five leagues.
[MEASUREMENTS.md](MEASUREMENTS.md) says how each number was measured.

# Replay on recorded exchange prices

**This is a replay of past data, not live trading.** `python scripts/fetch_exchange.py`,
`python scripts/pair_exchanges.py`, then `python -m forecaster.replay` with `development`, `test` or
`retest`.

The same `Pipeline` class that would trade is driven through August 2025 to January 2026, one run every
15 minutes. It reads Polymarket's price as it was a minute earlier, turns it into fair values, and keeps
limit orders resting on Kalshi half a cent or more below them. The recording has 2,252 matches in 28
competitions, with 1,758,998 Kalshi trades and 2,724,333 Polymarket trades.

**How it is judged.** Final scores are extremely noisy, so every filled contract is also valued at the
*closing* price, just before kick-off. A trader who keeps buying below the closing price has an edge. The
closing price is taken from Polymarket and, in the five big leagues, also from bookmakers, who play no
part in the rule.

| | Development | **Clean test** | Re-test |
|---|---|---|---|
| Matches | five leagues, Aug to Nov 2025 | 23 other competitions, Aug 2025 to Jan 2026 | five leagues, Dec 2025 to Jan 2026 |
| Matches offered / with a fill | 612 / 537 | 1,278 / 982 | 362 / 354 |
| Orders sent | 81,907 | 120,140 | 103,094 |
| Orders filled, wholly or partly | 2,135 | 5,035 | 3,226 |
| Cost, including fees | $41,979 | $88,894 | $47,737 |
| **Return at Polymarket's close** | +1.2% [0.9, 1.5] | **+0.4% [0.1, 0.6]** | +1.1% [0.9, 1.3] |
| Return at bookmakers' close | +0.9% [0.5, 1.2] | not available | +1.0% [0.8, 1.3] |
| Return at final scores | +3.5% [-2.6, 9.9] | -0.5% [-4.1, 3.2] | +4.5% [-0.1, 9.4] |
| Profit at final scores | +$1,465 | -$456 | +$2,155 |
| Worst drawdown, share of bankroll | 7.8% | 19.0% | 6.0% |

**What this shows.** The rule buys slightly below the closing price, on matches it had never seen. The
edge is small but unlikely to be chance.

**What it does not show.** It does not show a profit. Judged by final scores, no interval excludes zero
and the clean test lost money. With an edge this small, the clean test would need about 90 times
as many matches to tell a profit from luck. Its worst drawdown came within a point of the 20% at which
the system stops itself.

**Which is which.** The re-test months had already been read once, for the older rule described below, so
only the middle column is a clean test. The rule, the test matches and the number that decides were
committed (`3f7ddde`) before any price outside the five leagues was looked at. Results had only been
compared between the two exchanges, to catch matches that were paired wrongly. The clean test has one
weakness: its closing price comes from Polymarket, which also supplies the signal. In the five leagues the
bookmakers' closing price gives nearly the same answer.

**One correction after the test.** The first run gave +0.6% [0.2, 1.1]. A look at the largest gains found a
Korean match whose recorded kick-off was hours late, so the replay had traded during play. A general
rule now drops any match in which a price moved more than 20 cents in the four hours before its
recorded kick-off. That removed five matches out of 2,257, all in the clean test, and lowered the result to
+0.4%. The first run is kept as `test_first_run` in [replay.json](replay.json).

## What was tried

Ten variants on the development months. One thing changes at a time from the chosen rule, a minimum
edge of 0.5 cents and a run every 15 minutes. Dollars are at Polymarket's close.

| Variant | Return at Polymarket's close | At bookmakers' close | Expected profit |
|---|---|---|---|
| Edge 0 | +0.7% [0.4, 0.9] | +0.4% [0.2, 0.7] | $401 |
| Edge 0.25 cents | +0.8% [0.6, 1.1] | +0.6% [0.3, 0.8] | $444 |
| **Edge 0.5 cents** | +1.2% [0.9, 1.5] | +0.9% [0.5, 1.2] | **$502** |
| Edge 1 cent | +1.8% [1.3, 2.3] | +1.3% [0.8, 1.9] | $399 |
| Edge 1.5 cents | +2.8% [1.8, 3.8] | +2.5% [1.4, 3.6] | $267 |
| Edge 2 cents | +3.4% [2.1, 4.8] | +3.4% [1.8, 5.1] | $169 |
| Every 5 minutes | +1.2% [0.9, 1.6] | +0.9% [0.6, 1.3] | $511 |
| Every hour | +1.0% [0.6, 1.4] | +0.7% [0.2, 1.2] | $296 |
| Every 6 hours | +0.6% [0.2, 1.0] | +0.3% [-0.1, 0.8] | $182 |
| Every day | -0.1% [-0.5, 0.4] | -0.1% [-0.6, 0.3] | -$13 |

The edge with the highest expected profit was chosen. Every 5 minutes earned 2% more for three
times the requests, so 15 minutes was kept. **Speed is the whole story:** the same rule goes from an edge
to nothing as its prices get older. Before this, rough prototypes of the idea were compared on the same
development months. Mixing Kalshi's own price or the bookmakers' price into fair value was tried there,
and didn't help.

## The daily rule that lost

The first version of the system quoted once a day around a bookmaker price. It was tested on December
and January in the five leagues and lost 9.1% of cost, 95% interval -19.8% to 2.0%. Valued at
closing odds it lost 2.3%. The reason was adverse selection: filled orders were the ones whose fair value then
moved against us, by 2.5 cents on average, while unfilled ones moved 0.5 cents in our favour. An
old price gets hit mostly when it has become wrong. Its limits also ran out early in each run, so it placed
only 3 of 2,902 orders on "both teams score". Those two faults led to the present
design. The numbers are in [replay_daily.json](replay_daily.json), and the code is at commit `c67e48d`.

## How realistic the fills are

The recordings have trades but no order book. An order fills only when somebody later sells *below* our
price, because that seller would have met our bid first. A trade at exactly our price never counts. We
pay our own limit, get at most half of the printed size, and wait one minute for both the price and the order.
Resting orders pay Kalshi's maker fee of 0.0175 x P x (1 - P).

Still generous or unknown:

- our orders are assumed not to change anyone's behaviour;
- the bid and the ask are guessed from the last trade on each side;
- Polymarket's price is assumed to reach us within a minute. How fast The Odds API passes it on has not
  been measured;
- the size is small: about $500 of expected profit in four months on a $10,000 bankroll.

# Large study

`python -m forecaster.research Matches.csv --holdout --out docs/research.json`

| Split | Dates | Matches | Used for |
|---|---|---|---|
| Train | July 2005 to June 2021 | 118,148 | Fitting rho and the grid shape |
| Validation | July 2021 to June 2025 | 30,055 | Choosing between variants |
| Holdout | July 2025 to September 2026 | 8,288 | One final check, after the settings were committed |

**Variants tried.** Eight ways to remove the margin (five below, plus three fitted corrections)
and eight goals models (Poisson, Dixon-Coles, entropic calibration, and entropic calibration with
five different shape corrections). The fitted logistic correction did slightly better than the power
method on validation, but it needs three fitted parameters. The power method was kept.

## Margin removal

Gain is the improvement in log loss over multiplicative normalisation, times 10,000.

| Method | Train slope | Train gain | Holdout slope | Holdout gain |
|---|---|---|---|---|
| Multiplicative | 1.081 ± 0.008 | | 1.094 ± 0.030 | |
| **Power** | 0.994 ± 0.008 | 5.7 [3.9, 7.5] | 0.996 ± 0.028 | 7.2 [-0.3, 14.8] |
| Shin | 1.020 ± 0.008 | 4.7 [3.5, 6.0] | 1.026 ± 0.028 | 7.3 [2.3, 12.3] |
| Odds ratio | 1.027 ± 0.008 | 4.9 [3.8, 6.0] | 1.032 ± 0.029 | 5.5 [0.8, 10.3] |
| Additive | 0.999 ± 0.008 | 5.0 [3.2, 6.8] | 1.003 ± 0.028 | 8.7 [2.0, 15.5] |

The bias is real: ten standard errors on the training data. The power method removes it there and on
the holdout. The power method isn't clearly better than Shin's or the additive method.

**Why was some left in 2021 to 2025?** On validation the slope was 1.036 ± 0.015, which looks like leftover
bias. It is what chance looks like. Fitted season by season, the 20 slopes from 2005 to 2025 vary no more than
their standard errors predict (chi-squared 22.1 on 19 degrees of freedom, p = 0.28), and together they give
1.002 ± 0.007. The last two of the four validation seasons are at 1.013 and 1.010, and the holdout is at 0.996.
There is nothing stable to correct.

**Could it be reduced further?** Not by anything fitted here. Fitting a correction to 118,148 results
finds almost nothing left after the power method (exponent 0.993), and applying it makes the
validation forecasts slightly worse: -0.4 [-0.7, -0.1]. Allowing the draw and the away side their own offsets
as well gains 1.3 [0.3, 2.2]. That is a small draw bias, not longshot bias, and it was left out: it
adds three fitted numbers for one part in ten thousand. The matches from July 2025 onwards had already
been read once, so they were not used for this question.

## Goals models

Fitted on train: rho = -0.050 ± 0.004, dispersion = -0.041 ± 0.005, zeros = -0.049 ± 0.010.
Gain in log loss over plain Dixon-Coles, times 10,000, with 95% intervals:

| Contract | Poisson, holdout | Refined, validation | Refined, holdout |
|---|---|---|---|
| Exact score | -7.9 [-15.9, -0.2] | 14.9 [9.0, 21.0] | **31.3 [19.3, 43.4]** |
| Draw | -11.6 [-17.6, -6.1] | 3.3 [1.5, 5.1] | 0.8 [-4.6, 6.3] |
| Both teams score | -5.8 [-8.1, -3.4] | 3.7 [1.0, 6.4] | **7.7 [2.7, 12.7]** |
| Home clean sheet | 0.0 | 1.5 [-0.7, 3.4] | **6.0 [2.4, 9.8]** |
| Away clean sheet | 0.0 | 2.2 [0.3, 4.2] | 2.8 [-0.7, 6.2] |
| Under 1.5 | -2.1 [-4.8, 0.5] | -0.4 [-1.3, 0.4] | -0.3 [-1.9, 1.3] |
| Under 3.5 | 0.0 | -0.6 [-2.6, 1.4] | 0.0 [-4.3, 3.9] |

The refined grid helps most where Dixon-Coles was worst. It doesn't improve the 1.5 and 3.5 goal
lines, and its gain on the draw didn't repeat on the holdout. "Both teams score" is priced 1.2
points too low on the holdout, against 2.3 for Dixon-Coles.

## Trading rule

Buy home, draw or away at the best price in the market when that costs less than the fair value of
the *average* price by at least the minimum edge. The live threshold, 2 cents, was set before this
study.

| Minimum edge | Train | Validation | Holdout |
|---|---|---|---|
| 1 cent | +0.7% [-0.3, 1.7] | +2.6% [-1.3, 6.4] | +5.0% [-0.7, 11.1] |
| **2 cents** | +2.8% [1.1, 4.5] | +5.1% [-5.7, 15.2] | +10.4% [-0.1, 21.0] |
| 3 cents | +4.5% [1.7, 7.5] | -2.2% [-22.5, 18.0] | +25.7% [8.8, 43.3] |

The sign is consistent at 2 cents, but only the training result is significant. The 3-cent holdout
figure rests on 99 trades and reverses on validation, so it shouldn't be quoted alone. Every row
assumes the highest price of many bookmakers was available, without limits or errors. Real
returns would be lower. **This is not evidence of a tradable profit.**

# Closing-odds study

`scripts/fetch_data.sh`, then `python -m forecaster.evaluate data --out docs/results.json`. This
study uses plain Dixon-Coles, with rho fitted on its own training seasons.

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
still better, so the live system reprices the market draw exactly (see the refined grid above).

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
expects home teams to concede nothing too often. This is what the refined grid was built to fix.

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
