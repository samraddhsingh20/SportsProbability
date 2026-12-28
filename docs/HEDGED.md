# Hedged quoting across two exchanges

**Replay on recorded prices. This has never run live and no money was used.**

Kalshi and Polymarket list the same contracts. The rule rests a bid on Kalshi at the price a hedge
would bring on Polymarket, less both fees and 4 cents. When the bid fills, it sells the same contract
on Polymarket. One YES here and one NO there pay $1 whatever the score, so the profit is locked in.

| Contracts from 1 December 2025 to 28 January 2026, run once | Result |
|---|---|
| Profit / cost, by final score | **+4.6%** (95% CI +1.5% to +7.8%), $1,930 on $42,182 |
| Profit / cost, at closing prices | +5.0%, $2,109 |
| Locked in by the hedge, whatever the score | $1,916 |
| Yearly Sharpe ratio of daily profit | **8.3** (95% CI 3.4 to 13.8, from only 60 days) |
| Days won and lost | 51 and 7 |
| Largest drawdown | $233 |
| Most cash tied up at one time, on both exchanges | $6,653 |
| Trades | 1,511 fills in 325 matches, 92% of contracts hedged |
| Without the best five days | $940 |

All three conditions set below were met. The first run gave $1,942 on $42,199, also +4.6%. The
table shows the same test on files rebuilt by `scripts/fetch_hedge.py`, where trades with equal times
have a fixed order.

The earlier rule in `strategy.py`, which quotes every 15
minutes and does not hedge, had a Sharpe of -0.5 on its own clean test, measured the same way.

## What this does not show

* **It is small.** Only sellers who accept a stale price on Kalshi trade with us. Without the limit per
  match, two months made $2,525. More capital does not help, and a Sharpe of 8 on $6,653 is not
  comparable with one on a fund-sized book.
* **It needs a fast system.** Quoting every 60 seconds instead of 10 lowers the return to 2.6%, and its
  interval includes zero. The scheduled GitHub job cannot do this. A server with streaming prices
  from both exchanges is needed, and it is **not built**: this is the rule and its replay.
* **The hedge price matters most.** The recordings have trades but no order books, so the hedge is
  priced at later real sales, half of each. If every hedge were 1 cent worse, the return would be 2.7%
  (95% CI -0.5% to 5.8%), and 0.8% at 2 cents worse.
* **The margin matters.** At a margin of 3 cents the test returns 1.1%, and at 1 cent it loses 3.1%. Of
  the 4 cents we ask for, about 2.4 are left, because prices tend to move against us before the
  hedge is done.
* **The data are old.** Kalshi's public trades end in January 2026. Polymarket charged takers no fee on
  these markets then. The replay charges today's 5% rate, but cannot know how prices and
  competition have changed since. Rebates and rewards are ignored.
* **Contract rules can differ**, for example when a match is postponed. No pair settled differently in
  this data. Matches with an uncertain start time were left out, partly by when Kalshi closed them.
* **India.** Kalshi does not accept users in India. See [LIVE_TRADING.md](LIVE_TRADING.md).

## How fragile it is

Computed after the test and only to show sensitivity. The rule was not changed.

| Change | Return on cost | 95% CI | Sharpe |
|---|---|---|---|
| **None: the locked rule** | **+4.6%** | +1.5% to +7.8% | 8.3 |
| Quote every 5 s / 30 s / 60 s | +4.6% / +4.0% / +2.6% | 60 s: -0.4% to +5.6% | 8.3 / 7.2 / 5.3 |
| Hedge after 30 s / 5 min | +4.7% / +4.5% | 5 min: +1.0% to +8.1% | 7.9 / 7.0 |
| Hedge 1 cent / 2 cents worse | +2.7% / +0.8% | 1 cent: -0.5% to +5.8% | 5.2 / 1.5 |
| Margin 1 / 2 / 3 / 5 cents | -3.1% / -0.9% / +1.1% / +7.1% | 5 cents: +3.0% to +11.1% | -5.8 / -1.4 / 1.6 / 9.4 |
| Get a quarter of each trade, not half | +4.4% | +0.5% to +8.2% | 7.4 |
| At most 500 / 1,000 contracts a match | +2.8% / +4.6% | 500: -2.0% to +7.5% | 3.7 / 6.9 |
| No stop after a large price move | +4.0% | -0.2% to +8.1% | 4.9 |

By sport, 90% of the cost was in the NBA and college basketball. Everything is in
[hedged.json](hedged.json). Repeat it with:

```bash
python scripts/fetch_exchange.py && python scripts/pair_exchanges.py
python scripts/fetch_hedge.py
python -m forecaster.hedged development && python -m forecaster.hedged test
```

## What else was tried

* Quoting on Polymarket alone around the Dixon-Coles price, over four months and 5.4 million trades:
  no edge. It lost 2% to 5% against the closing price when resting orders, and made about zero before fees
  when taking.
* The old 15-minute speed with a larger margin: a small edge in football only.
* Hedging with resting orders instead of selling at once, and not hedging at all: not chosen, because
  the result then depends more on the scores.

## The test, fixed before it was run

The rule is `RULE` in `src/forecaster/hedged.py`. It was chosen on matches that started before
1 December 2025. For matches from that day to 28 January 2026, only the number of contracts and
their traded volume had been looked at when this was committed.

* **Test set:** match winners in NBA, NFL, NHL and college sports, and point spreads and totals in
  those sports and football. Football match winners are left out, because the earlier work used them.
* **Main result:** profit by final score divided by cost, with a 95% interval over whole matches.
* **Success:** the interval is above zero, the profit at the closing price is positive as well, and
  the yearly Sharpe ratio of daily profit is above 2.
* **One run.** The rule is not changed afterwards. A mistake in the data or code may be corrected,
  and then both results are reported.

On the development matches the rule made 7.8% on $46,912 with a Sharpe of 5.7. That number is too
good to expect again: margins of 0 to 6 cents, six quoting speeds, three ways to hedge, several size
limits and two fee levels were compared on the same matches.
