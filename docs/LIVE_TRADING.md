# Live trading: why it is off, and what it would take

**No order for real money has ever been sent by this system.** It has traded on paper, against a
simulated exchange in the tests, and in a [replay](RESULTS.md#replay-on-recorded-exchange-prices)
over recorded prices.

## Can someone in India trade on Kalshi? No.

Checked on 24 December 2026. This is a summary of public sources, not legal advice.

- **The exchange refuses.** Kalshi's member agreement of 17 June 2026 bars anyone living in or
  located in India ([Business Standard](https://www.business-standard.com/markets/news/kalshi-bars-india-users-after-govt-crackdown-on-prediction-markets-126062301054_1.html),
  [Bloomberg](https://www.bloomberg.com/news/articles/2026-06-23/kalshi-adds-india-to-restricted-list-after-prediction-market-ban)).
  India was [still on the list](https://www.datawallet.com/crypto/kalshi-restricted-countries) on
  15 November 2026. A VPN changes neither where someone lives nor where they are.
- **The law targets the service.** The
  [Promotion and Regulation of Online Gaming Act, 2025](https://www.indiacode.nic.in/bitstream/123456789/22148/1/a2025-32.pdf)
  covers any game played for a stake in the hope of winning money, of skill or chance, including
  services run from abroad (sections 1 and 2). Offering, advertising or processing payments for one
  is an offence (sections 5 to 7 and 9). Those sections put no offence on the player, but that
  does not make an account that the exchange forbids permissible.
- **No Indian alternative was found.** Reports say that Polymarket is blocked too, and that
  no regulator licenses event contracts.

## The lock

`--venue kalshi-live` raises an error unless all of these are true:

1. `TRADER_JURISDICTION` is a country in `PERMITTED_JURISDICTIONS` in
   [`kalshi.py`](../src/forecaster/kalshi.py). Only the US is listed. India is refused.
2. `LIVE_TRADING` contains an exact sentence accepting real-money trading.
3. Separate live credentials are set. Demo credentials are never used for it.

The scheduled workflow doesn't offer live trading at all. The lock is there to prevent an accident.
The country is declared, not detected, so a false answer would be a choice to break the exchange's
rules.

## Before anyone eligible turned it on

1. Run on Kalshi's demo exchange for several weeks. The client was written from the
   [API documentation](https://docs.kalshi.com) and has only met a fake server. Check first how
   `GET /portfolio/orders` states the cost of a NO order, which the documentation leaves unclear.
2. Use an account that nothing else trades on. Reconciliation treats an unknown position as an
   error and halts.
3. Have evidence of a profit. **There is none yet.** In the replay the orders beat the closing price
   by less than half a percent on unseen matches, and lost a little at final scores.
4. Use a scheduler that starts on time. The edge needs a run every 15 minutes. GitHub started this
   repository's scheduled jobs hours late in summer 2026, so a cloud function on a timer would be needed.
5. Pay for the price feed. A run costs 4 requests' worth of quota per league, so five leagues every 15
   minutes use about 58,000 a month. The free plan has 500.
6. Measure how old Polymarket's price is when it arrives through The Odds API. The replay assumes one
   minute.
