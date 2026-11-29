# Raw BTC moves ahead of Predict.fun book retreats

As of November 29, 2026 UTC. The November 25 replay produced 699 additional pulls on the selected 62-market population. We recovered the same-side best-price crossing on the identity-matched tape for 698 orders (650 distinct market, side and crossing-time combinations). One order had an invalid preceding book. We counted the BTCUSDT perpetual midpoint on Binance at exchange milliseconds strictly before the recorded Predict.fun crossing. Down is adverse to a YES bid, up to an ask. The window is 300 ms and can begin before our order activates.

| Population | Measurable orders | Any adverse tick | Net adverse | Flat throughout | Favorable ticks only |
|---|---:|---:|---:|---:|---:|
| November 25 incremental pulls | 698/699 | 340 | 301 | 334 | 24 |
| November 25 quiet under both existing alerts | 519/520 | 244 | 210 | 258 | 17 |
| November 25 first fill during cancel flight | 52/53 | 27 | 24 | 19 | 6 |
| October 24–27 original sample | 313/313 | 66 | 66 | 242 | 5 |

Net adverse is a subset of any adverse. Existing-alert quiet refers to the previous analysis's live-order lookback up to the pull. For the receipt-clock comparison, the 300 ms window instead ends at the modeled local availability of the crossing frame, with Binance delivery at exchange time plus 4 ms. On that window, 276/698 November orders had an adverse tick including 175/519 quiet orders. The windows slide in time. These are point estimates on consumed days. Retreats are selected after other guards had an opportunity to act in November. Estimating predictive value would require comparable live orders whose books did not retreat.

| October 48¢ YES bid | Raw BTC before the crossing | Replay chronology |
|---|---|---|
| 3699278, order 0 | First downward tick 240 ms before the recorded PF crossing. Net BTC change −$0.80. | The external bid had already retreated 40 ms before our bid activated. The updated PF frame became available 22 ms after activation. The first Binance tick was pre-entry information. |
| 3716727, order 175 | Flat throughout both the source and receipt windows. | First fill about 30 ms after the actionable retreat, inside the assumed 37 ms cancel flight. |

Midpoint ticks use the final recorded midpoint within each Binance millisecond. The study measures precedence on recorded timestamps and modeled delivery. It does not establish whether small moves justify a cancel, or whether size and trade flow changed at an unchanged midpoint. No strategy change or new simulation was made.

[Protocol](protocol.md) · [November rows](nov.csv) · [October rows](oct.csv) · [Existing alert definitions and overlap](../retreat_binance_overlap_20261129/report.md)
