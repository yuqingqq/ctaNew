# Can we cancel a resting order when the external best retreats?

November 29, 2026 UTC. Diagnostic on the original 19 complete October markets and a paired policy stress test on 62 eligible November 25 markets. All dates were previously studied. The modeled live cancellation delay is 37 ms.

The prior 41-state result starts its valuation window **after** the sampled live decision plus 37 ms. It excludes earlier fills. We reproduced the 41 valued states and their -3.998¢ one-second and +0.005¢ thirty-second markouts. 962.7 of 962.7 shares in that original window also meet the stricter received-book retreat rule on the full order history.

## Reconstructed clock

Of the 313 sampled orders, 313 had a strictly inside-spread quote with a new cancel still available. There were 148 orders with at least one fill at or after their first such decision. The first subsequent fill had at least 37 ms of lead in 115. Median lead to that first subsequent fill was 98 ms. The other orders are included in the census.

| Fill timing on the 313 orders, entire lifetime | Shares | Net 1 s ¢/valued share | Net 30 s ¢/valued share | END-mid value USD |
|---|---:|---:|---:|---:|
| before any venue retreat | 1,027.22 | -1.98 | -4.25 | -78.94 |
| cancel in flight | 813.85 | -9.31 | -6.91 | -44.46 |
| preventable | 3,850.73 | -2.92 | 0.16 | -88.86 |
| venue retreat no action yet | 293.42 | -5.15 | -8.73 | 1.10 |

For the preventable shares, the gross one-second components were -148.61 USD adverse and +41.31 USD favorable. At 30 seconds they were -100.05 USD adverse and +102.74 USD favorable. Missing marks exclude 176.1 shares at one second and 2,156.9 at 30 seconds.

The timing split checks receipt times and order eligibility, including acceptance, outstanding requests and delivered fill notices. An order observed inside the spread can already have traded at the venue. A source-clock retreat without an actionable receipt and an actual original request in flight are reported separately. A later fill after the first feasible removal counts as preventable even if the market subsequently recovered.

## Market conditions at the first actionable retreat

The median spread was 3¢ and the median age of the external source frame at decision was 51 ms. The distance between the resting quote and the new external best was one tick in 166 of 313 cases. The opposite-side best is compared with what was visible at submission. For a bid, a lower ask means the opposite side also moved down. Groups are descriptive.

| Opposite best also moved adversely | Signals | Preventable shares | Net 1 s ¢/valued share | Net 30 s ¢/valued share | END-mid value USD |
|---|---:|---:|---:|---:|
| False | 187 | 2,258.05 | -1.22 | 3.65 | -157.01 |
| True | 126 | 1,592.68 | -5.39 | -4.62 | 68.15 |

## Whole-policy results

The two arms have independent fills, queue positions, inventory and reposts. October ends at the original market END mid and November uses the resolved payout. The two sets of dollar results should be read separately.

| UTC | Markets | Baseline USD | Immediate pull USD | Change USD | Extra retreat-triggered pulls |
|---|---:|---:|---:|---:|---:|
| Oct 24 | 7 | -642.88 | -460.16 | +182.72 | 689 |
| Oct 25 | 5 | -664.96 | -589.84 | +75.12 | 469 |
| Oct 26 | 5 | -454.00 | -265.81 | +188.20 | 495 |
| Oct 27 | 2 | -333.74 | -392.33 | -58.59 | 80 |
| Oct pooled | 19 | -2,095.58 | -1,708.13 | +387.44 | 1,733 |
| Nov 25 | 62 | -215.67 | -97.05 | +118.62 | 699 |

November 25 completed FIFO changed by +103.02 USD. Residual payout P&L changed by +15.61 USD. Net one-second markout changed from -0.939 to -0.960¢ per valued share. The October rule improved END in 3 of 4 dates and 13 of 19 markets. November improved in 32 of 62 markets.

All 19 original October fill ledgers, submit/request clocks and END values reproduced. The November baseline matched the confirmed guard on all 62 tape identities, nine accounting/order metrics and its gross markout components. Both arms reconcile fill payouts to FIFO plus residual. Public flow stays fixed, the book excludes our orders, and the match and feed clocks are modeled. Coverage exclusions were 54 missing endpoints and 23 stale books in October, and 158 missing endpoints and 68 stale books on November 25. There is no untouched validation or live-fill claim.

[Original-cohort protocol](protocol.md) · [November transfer](transfer.md) · [October market pairs](oct_markets.csv) · [November market pairs](nov25_markets.csv)

## Actual 48¢ bids from the older ladder

First chronological example per timing category among bids that saw a retreat and then filled. Times are milliseconds from replay start. The two examples illustrate the clocks. The population estimates above use all prices.

| Timing | Market / order | Resting bid | External bid / ask at decision | Could send | Effective | First subsequent fill | Lead | One-second markout ¢/share |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cancel in flight | 3716727 / 175 | 48 | 45 / 50 | 251101.4 | 251138.4 | 251131.0 | 29.6 | -3.50 |
| preventable | 3699278 / 0 | 48 | 47 / 49 | 80.2 | 117.2 | 299.0 | 218.8 | +1.00 |

## Same shares at both horizons

This comparison holds the filled shares fixed across marks. Later fills lacking 30 seconds of follow-up are excluded. Opposite-side direction is measured from submission to the retreat decision.

| Population | Opposite best moved adversely | Filled shares | 1 s ¢/share | 30 s ¢/share |
|---|---|---:|---:|---:|
| Bid and ask | False | 978.0 | -1.598 | +3.654 |
| Bid and ask | True | 715.8 | -3.639 | -4.617 |
| Bid only | False | 435.5 | -0.382 | +7.787 |
| Bid only | True | 406.5 | -4.110 | -0.253 |
