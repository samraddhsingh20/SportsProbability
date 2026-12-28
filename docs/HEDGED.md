# Hedged quoting across two exchanges

**Replay on recorded prices. This has never run live and no money was used.**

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
