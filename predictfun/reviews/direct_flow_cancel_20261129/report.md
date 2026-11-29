# Direct Binance flow-triggered cancellation

Consumed November 25 stress replay, as of November 29, 2026. The comparison includes all 62 complete five-minute markets. Coverage exclusions were 158 missing endpoints and 68 stale future books. Both branches use identical public order flow and modeled feed and venue timing.

| Metric | Existing guard plus Predict.fun retreat | With direct Binance pull | Change |
|---|---:|---:|---:|
| Settlement P&L, USD | -97.050 | -684.507 | -587.457 |
| Completed-turnover P&L, USD | -142.792 | -715.182 | -572.389 |
| Residual inventory P&L, USD | 45.743 | 30.675 | -15.068 |
| Filled shares | 69,874.948 | 95,419.953 | +25,545.006 |
| Submitted generations | 24,742.000 | 84,781.000 | +60,039.000 |
| Cancel requests | 22,902.000 | 81,706.000 | +58,804.000 |
| Reposts | 20,144.000 | 77,191.000 | +57,047.000 |
| Gross negative 1 s markout, USD | -1,118.008 | -1,614.107 | -496.099 |
| Gross positive 1 s markout, USD | 448.380 | 654.372 | +205.993 |
| 1 s net markout, cents/valued share | -0.960 | -1.007 | -0.047 |
| 30 s net markout, cents/valued share | -1.383 | -1.182 | +0.201 |
| Five-minute P&L mean / sample SD, unannualized | -0.038 | -0.291 | -0.253 |

The feed produced 128,862 side-specific alert onsets during the replay windows and 66,200 additional rule-triggered order cancels on the candidate path. Settlement improved in 22 markets and worsened in 40, with 0 ties. Median paired change was -13.05 USD.

| Fill difference against the control | Shares | Positive 1 s shares | Negative 1 s shares | Flat / censored shares | Positive / negative 1 s USD |
|---|---:|---:|---:|---:|---:|
| Removed | 40,291.1 | 14,050.6 | 26,079.2 | 55.1 / 106.2 | +265.61 / -670.64 |
| Added after changing the order path | 65,836.1 | 19,845.8 | 45,806.0 | 91.2 / 93.1 | +471.60 / -1,166.74 |

The alert fires on the first received Binance update where the preceding 250 ms show both adverse displayed top-level liquidity flow and adverse net aggressive trade volume. A YES bid is exposed to selling and weakening relative bid liquidity. A YES ask uses the opposite signs. Each fresh alert cancels live orders on that side, with 4 ms modeled Binance delivery and 37 ms cancel latency. The existing entry rules decide when to repost. The 50 ms retrospective landmark was used to identify leads in the earlier study. The replay listens to the received Binance stream throughout the market.

All 698 historical feature snapshots reproduced. Control metrics and fill differences reconciled on all 62 market identities. The before/after fill comparison matches quantity at the same public trade, side and fill price. Later changes in inventory and quoting are included. The original stress day was selected for its losses and gives no forward validation.

[Protocol](protocol.md) · [Market-level results](markets.csv) · [Raw feed hashes](raw_hashes.json)
