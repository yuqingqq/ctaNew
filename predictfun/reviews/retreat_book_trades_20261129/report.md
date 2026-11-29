# Did Binance book changes and aggressive trades lead Predict.fun retreats?

On the consumed November 25, 2026 replay, the two Binance signals agreed in the adverse direction 50 ms before 309 of 698 measurable Predict.fun retreats (44.3%). One of 699 pulls had an invalid preceding Predict.fun book. Both signals were positive before 101 of 334 retreats where the Binance midpoint stayed flat for the entire 300 ms.

The measurement uses the preceding 250 ms of Binance BTCUSDT perpetual data. For a resting YES bid, a decline in displayed bid size relative to ask size, at unchanged respective best prices, is adverse. Net aggressive selling is also adverse. Reverse the signs for a YES ask. The joint flag requires both signs, with no minimum size. Executions can contribute to both measures. These are recorded exchange-time leads. Actionability below uses the replay's modeled delivery time.

| November population | N | Book direction adverse | Net trades adverse | Both |
|---|---:|---:|---:|---:|
| Measured retreat orders | 698 | 469 | 408 | 309 |
| Original threshold alerts quiet | 519 | 328 | 304 | 224 |
| Midpoint flat throughout | 334 | 209 | 141 | 101 |
| Both quiet and flat | 258 | 148 | 109 | 74 |
| Subsequent first fill during cancellation | 52 | 37 | 22 | 19 |

Of 340 orders with an adverse BTC midpoint tick within 300 ms of the retreat, 224 already had aligned flows in the 250 ms strictly before the first such tick. That cutoff is selected retrospectively by the tick and serves as a chronology check.

On 171 orders in 55 markets we could match the retreat to an earlier non-retreat frame for the same live order, at the same preceding best price. The joint flag appeared on 78 retreat frames and 36 control frames (45.6% vs 21.1%). It appeared exclusively on the retreat in 62 pairs and exclusively on the control in 20. The difference was 24.6 percentage points, versus 9.4 points at the 95th percentile of the 1,000 market-level paired swaps. The book alone flagged 131 versus 79 and trades alone 92 versus 61. Requiring trade confirmation reduced both coverage and alerts on controls. Controls were available only on orders old enough to have comparable earlier live frames. They estimate neither the false-alarm rate across all quotes nor lost queue value. There is one development day and no day-level interval.

Of the 52 measurable cancel-flight fills, seven had the joint observation available while the order was live, before its actual cancellation, with strictly more than 37 ms before the first fill under 4 ms modeled Binance delivery. This counts a timing opportunity at the declared snapshot, without replaying an alternative action.

| October 24 example | Binance state 50 ms before PF retreat |
|---|---|
| 3699278, 48¢ bid | Net aggressive selling of 1.943 BTC. Book pressure pointed the other way by 7.426 BTC. No joint warning. |
| 3716727, 48¢ bid | BTC midpoint flat, book pressure adverse by 1.433 BTC, net aggressive selling only 0.003 BTC. The mechanical joint flag was on, but would have been received 26 ms before activation, during the pending post. This was a weak trade imbalance. |

The raw-book midpoint direction and flatness reproduce the prior independent midpoint series on every retreat. Raw input hashes are retained. The first ingest refused zero-volume prints before producing results. They are allowed with zero contribution. Tabulation needed a column-access correction before printing any counts. The independent recount checked stored signs, timings, paired counts and the planted false flag. No second policy was simulated. The next economic comparison would replay this one declared joint warning against the existing guard and count adverse fills avoided, good fills lost, reposts and paired market P&L.

[Protocol](protocol.md) · [Counts](counts.json) · [Order-level observations](observations.csv)
