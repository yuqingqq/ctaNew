# Did the direct-cancel strategy repost into the original Binance pressure?

As of November 29, 2026 UTC. Same 62 complete markets on the consumed November 25 stress day. Order chains are linked to the immediate next submitted generation on the same side and birth rung. It may quote a different price. The Binance state is the latest observed 250 ms joint book-and-trade direction on the replay’s received update clock. A change to neutral or the other side ends the original episode, even if the adverse direction subsequently returns.

Of 66,200 unique direct Binance pull requests, 62,640 had a linked repost (35,468 at the identical price). 136 had no following same-slot generation, and 3,424 had an intervening same-slot submission already in place before the pull. Repost latency from the request was 163 ms at the median; 5,099 submissions preceded the prior order’s removal. The median time to the first observed clear on linked requests with an observed clear was 54 ms (0 without one before market END).

| State at repost | Submitted | Accepted | Identical price | Filled at least once | First fill within original episode |
|---|---:|---:|---:|---:|---:|
| Adverse pressure off | 34,481 | 33,301 | 20,631 | 1,269 | 0 |
| Original pressure uninterrupted | 15,715 | 14,463 | 6,747 | 1,018 | 345 |
| Cleared, then adverse again | 12,444 | 11,927 | 8,090 | 611 | 0 |

The same pressure was still active for 15,715 / 62,640 (25.1%) immediate reposts. Of 2,898 linked reposts that filled, 345 took their first fill before the original episode cleared, including 104 at the identical price. Among all linked reposts, the old order had already received a fill by its pull request in 973 cases; the replacement also filled in 80 of those cases. Including fills on the old order during cancel flight, both orders filled in 109 cases. Most uses of ‘hit again’ refer to a replacement taking a fill, without requiring a prior fill on the canceled order.

| Where candidate-only shares filled | Added shares | Negative 1 s shares | Gross negative 1 s USD | Net 1 s USD | Net 30 s USD |
|---|---:|---:|---:|---:|---:|
| Reposted and filled in uninterrupted pressure | 6,557.3 | 5,363.1 | -130.61 | -110.27 | +11.28 |
| Reposted in original episode, filled after it cleared | 13,582.8 | 9,388.6 | -230.24 | -140.05 | +31.25 |
| Pressure had returned at repost | 10,761.3 | 7,394.6 | -169.08 | -79.88 | -75.90 |
| Pressure was off at repost | 21,952.3 | 14,780.1 | -417.87 | -248.65 | -495.55 |
| Other generations | 12,982.4 | 8,879.7 | -218.92 | -116.29 | -175.91 |
| All candidate-only shares | 65,836.1 | 45,806.0 | -1,166.74 | -695.14 | -704.83 |

Uninterrupted pressure through the fill accounts for 11.7% of candidate-only negative-markout shares and 11.2% of their gross negative dollars. Counting every later fill of orders submitted while original pressure remained on gives 32.2% of candidate-only negative-markout shares. The full replay also removed 26,079.2 negative-markout shares. A category’s gross loss on added fills cannot be equated to a causal share of the settlement P&L difference.

Original feed hashes, 62 tape identities, all parent per-market replay metrics, original pull clocks and marked added shares reconcile. Incremental quantity uses the baseline and candidate at the identical public trade, side and price. 0.00 added shares required proportional allocation across multiple candidate generations sharing such a key. Times use the replay’s 4 ms Binance delivery and 37 ms removal delay. On simultaneous fills the state is read immediately before that millisecond’s update. The first capture stopped in a synthetic fixture before reading markets. A scope correction let the fixture run normally. The initial summary reduced mixed-type equality flags incorrectly; the reported identical-price counts use integer counts independently checked against row selection. Results use observed signal persistence; no new entry policy was simulated.

[Protocol](protocol.md) · [Pull and fill counts](counts.json) · [Repost funnel](funnel.csv) · [Full state cross-tab](fill_groups.csv) · [Market reconciliation](market_fill_groups.csv)
