# Were we reposting at a price the Predict.fun book had already left?

On November 25, 34,481 replacement orders followed a direct pull with the same-side Binance alert off at submission. In 24,713 cases neither direction had the joint signal. In 9,768 cases it pointed the other way. All 62 complete replay markets were checked.

Every replacement was at or behind the same-side best on the Predict.fun book received at submission (18,278 at best, 16,203 behind). This is expected from the ladder's pricing rule. The public book showed external size at our exact proposed price for 34,381 replacements. The 100 exceptions contributed zero incremental filled shares. The received same-side best equaled its level at the original pull on 25,818 submissions. Those orders contributed −$223.34 of the cohort's −$248.65 net one-second markout on added fills.

| Same-side venue best relative to our quote at activation | Reposts | Reposts with fills | Added shares | Added net 1 s markout | Added net 30 s markout |
|---|---:|---:|---:|---:|---:|
| Our quote at or behind the best | 33,203 | 1,257 | 21,794.11 | −$245.92 | −$491.83 |
| Best had retreated past our quote | 1,265 | 12 | 158.22 | −$2.73 | −$3.71 |
| Invalid two-sided book | 13 | 0 | 0 | $0 | $0 |

The venue book was already past our quote at submission on 811 orders. A further 492 went from a valid at-or-behind quote at submission to past the best by activation. These venue observations are available only in hindsight. Across both venue endpoints 33,164 orders were at or behind a valid same-side best at both times; the endpoint check permits transient moves between them.

“Added” means simulated fills above the original strategy's quantity on the identical public trade, side and price. All quantity and markout subtotals reconcile by market with the prior repost trace. Display and best price establish where others were quoting at these instants. They do not establish fair value, queue priority, support at the subsequent fill, or the price at which a completed round trip would exit. One consumed stress day, with a modeled 58 ms placement delay.

[Results by price, display, state and clock](results.csv) · [Method](protocol.md)
