# Did Binance warn before a Predict.fun retreat?

As of November 29, 2026 UTC. The new retreat rule can pull a single live order whenever its price lies strictly inside the valid received external spread. It also operates when the Binance warnings are quiet. The original price-pressure cancel and the Binance book alert with its earlier Predict.fun confirmation checks retain precedence.

| Same-side signal at first actionable retreat or at actual additional pull | October sampled orders | November 25 additional pulls |
|---|---:|---:|
| Orders | 313 | 699 |
| 250 ms Binance price pressure ON at decision | 24 (7.7%) | 3 (0.4%) |
| Binance best-book classifier ON at decision | 8 (2.6%) | 23 (3.3%) |
| Both ON at decision | 0 (0.0%) | 0 (0.0%) |
| At least one ON at decision | 32 (10.2%) | 26 (3.7%) |
| Quiet at decision but a warning earlier | 12 (3.8%) | 153 (21.9%) |
| Quiet at decision and throughout the measured live lookback | 269 (85.9%) | 520 (74.4%) |

A downward warning threatens a YES bid and an upward one threatens an ask. Earlier means strictly before the retreat and within 300 ms, beginning no earlier than activation, checked at received Binance updates, activation and the ordinary grid. The best-book score carries its original 300 ms expiry. An active warning is distinguished from a cancel command or a standing order that would actually have escaped.

On November 25, 53 of the additional retreat-pulled orders still received a fill within the modeled 37 ms cancel flight. On 11 of those orders an earlier same-side Binance observation while live offered at least 37 ms before that first fill. October had 7 of 33 such opportunities. This is a timing calculation with unchanged fills; it does not measure the economics of using every earlier warning.

| October 48¢ bid example | Same-side pressure at decision | Same-side book alert at decision | Earlier pressure in live lookback | Earlier book alert in live lookback |
|---|---|---|---|---|
| 3699278 / 0 | False | False | None | None |
| 3716727 / 175 | False | False | None | None |

October covers the original 313 selected orders on 19 complete markets. The two example bids are separately identified. The older ladder did not trade either Binance overlay. Its best-book scores are a retrospective reconstruction using model training dates through November 2. November covers all 699 additional pulls on the 62 previously studied complete markets of November 25. Pressure and the earlier book-confirmation guard already had the opportunity to act on that path. Their overlap here measures incremental pulls. It cannot be read as the fraction of all market-wide retreats predicted by Binance.

November order memberships and counts reconcile to each saved market, and both policy arms reproduce their archived economics. Rebuilding one November market from raw Binance best-level updates reproduced the archived score mask bit-for-bit. Source-file hashes, direction, exact receipt cutoff, expiry and fills before cancel effect were checked. The Binance clock uses exchange time plus the replay’s 4 ms modeled delivery; the live-cancel assumption is 37 ms. These are consumed-day diagnostics. No candidate was fit or compared for profit.

[Protocol](protocol.md) · [Computed counts](results.json) · [October decisions](oct_overlap.csv) · [November decisions](nov_overlap.csv)
