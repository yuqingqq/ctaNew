# Predict.fun passive market-making decision, November 25

> **2026-11-29: superseded.** This decision note stops on 11-26, and two of its statements no longer hold:
> - "Prefer 100 as the research candidate". On 11-26 research kept the 50-share strategy in shadow
>   (`reviews/tokyo_execution_comparison_20261126`), and on 11-27 it selected the near-open rule
>   (`reviews/urgency_near_selected_20261127`).
> - "The user kept the untouched November block reserved". On 11-27 the USER released 11-14..18 and assigned 11-19..23
>   before their outcomes; both blocks were read that day (`reviews/event_pressure_nov14_18_20261127`,
>   `reviews/near_holdout_nov19_23_20261127`).
>
> The maker line's current state is on [MAKER.md](../MAKER.md).

Use the buffered straight-line unwind as the reference for a single test of protecting resting orders before an adverse BTC price move. The present evidence supports a loss-reduction mechanism. Positive settlement P&L remains to be demonstrated.

## What pays and what costs money

The latest [smooth-unwind replay](../reviews/smooth_unwind_20261125/report.md) covers October 26, a consumed day. Of 288 scheduled markets, 70 have complete paths, 124 lack the endpoint and 94 have stale books. All 70 use the opening trigger, two levels of up to 220 shares, a 1,000-share hard cap and the same passive execution assumptions. The buffered straight line brought average absolute ending inventory down from 63.2 shares under the buffered staircase to 41.9. It completed 6,792 fewer matched shares and improved settlement by $540.60. Adding the tested market-dependent multiplier cost $160.35 versus the straight line.

I re-summed the 70 straight-line rows in [markets.csv](../reviews/smooth_unwind_20261125/markets.csv), checked unique market membership counts, each row's settlement and matched-share identities, and agreement with the five saved totals. A one-dollar change to a market's turnover failed the check. Net settlement was −$2,759.33. Completed FIFO pairs contributed −$2,302.71 and the remaining inventory −$456.62. Completed turnover lost in 42 markets and gained in 28. Even after omitting the three worst markets for completed turnover, the remainder lost $1,315.38 on closes. With the same 193,654 matched shares and unchanged residual, break-even would require a 1.425¢ improvement per matched share. Changing a policy changes the fills and the residual, so the experiment must measure both again.

Three comparisons guide the choice.

- **Protection against directional flow has earned its place.** Adding the existing Binance pressure guard to fixed inventory improved settlement by $7,549.69 in aggregate and helped 61 of these 70 markets. The guarded arm still lost $5,027.62. An earlier loose inventory policy actually completed +$370 of turnover, then lost $3,064 on its remaining inventory. Those arms have different feedback paths. Combining their best accounting components would overstate performance. [Paired inventory and pressure receipt](../reviews/leftover_inventory_20261125/report.md)
- **Queue priority has value, with a limited payoff in the tested policy.** On 19 earlier markets, assigning the front at activation moved the baseline-timing result from −$861 to −$659 at the endpoint. Every speed/queue combination remained negative in aggregate. Maker 3's recorded maker-to-maker closes earned 4.06¢ per matched share against our simulated −1.90¢ on the matched-market comparison. The benchmark supports looking for profitable passive cycles. Different fills, clocks and unknown posting histories preclude using it as a policy backtest. [Queue and timing comparison](../reviews/ladder_async_fast_20261122/report_interpretation_v2.md) · [Top-maker comparison](../reviews/maker_trace_20261122/v2/report_matched_gap_interpretation_v2.md)
- **Taking has its own execution hurdle.** In the 1,439-market, five-day venue-matched run with a modeled 150 ms taker hold, BASE settled at −$1,118 and FLOOR at −$445. The historical delay value was unrecorded. Another session has declared a stream-triggered taking experiment. The passive experiment below measures a different action on existing resting risk. [Venue comparison](../reviews/take_exit_venue_20261125/report.md) · [Stream-taking declaration](../reviews/take_stream_20261125/declaration.md)

## One proposed experiment

**Does Binance best-level depletion give us time to cancel just the inventory-adding side before a losing execution, while preserving profitable turnover?** On four consumed days, a same-price halving of the relevant Binance futures best level preceded 42% of a selected early-taker group's inferred arrivals versus 11% at placebo times. Among cases with a halving the median gap to the recorded Predict match was 235 ms. Those figures come from orders already selected for beating a delayed take. They supply a hypothesis and cannot estimate its frequency or value on our resting orders. [Strict timing diagnostic](../reviews/take_exit_venue_20261125/lead_depletion_timing_strict.json) · [Match gaps](../reviews/take_exit_venue_20261125/gap_table.json)

1. Freeze one incremental rule on the consumed October 26 baseline. At each existing decision tick compare received Binance best size with the size 300 ms earlier on the same side. Require valid, continuously observed same-price history and positive reference size. If the best ask has at most half its earlier size, suppress an otherwise eligible inventory-adding Predict YES ask. If the best bid halves, apply the mirror rule to a YES bid. Gate each tick on the observed condition. Retain the queue of unaffected orders and preserve orders that could close known inventory. Allocate reducing quantity against known holdings across both rungs, counting cancel-pending reservations. Exempt a mixed-purpose resting order if removing it would also remove protected closing quantity. Record these exemptions. Keep the existing pressure guard, opening rule, queue, size, fees, cap, unwind, 50 ms decision grid and 37 ms live cancel delay identical. Freeze recovery, missing-data and same-tick precedence in the implementation before scoring.
2. Use all decision-time eligible orders and new proposals on the reference path, including those never filled. Count unique affected generations and distinguish orders the existing guard would already remove. Compare flagged orders with 500 matched draws by market, side, remaining time, rung, queue and available quantity. Reconstruct when an actual cancel could first take effect using receipt times. Count unavoidable earlier fills, good fills forgone and later favorable fills on the same generation. Report 1 s, 5 s and 30 s markouts with coverage and full-path settlement. These attribution tables explain the outcome. Only an actual paired replay can price lost queue and changed inventory.
3. Run the original and modified feedback policies on identical tapes with a disabled-rule parity check. Show settlement dollars, completed FIFO dollars and cents/share, residual, mean absolute ending inventory, matched volume, queue time lost, both-side participation, and market-level deltas with the largest contributor removed. Zero quoting earns $0. A candidate that improves markout by avoiding nearly all trades and still loses at settlement has failed the economic objective. Stop this variant if settlement remains negative or completed turnover fails to improve. A candidate with positive settlement and better completed turnover earns a frozen follow-up on other consumed dates. A claim of profitability requires later evaluation on at least five complete untouched days with separate approval, declared coverage and venue-consistent accounting.

No strategy parameters were changed and no new markets were replayed for this review. This handoff specifies a proposed experiment, not a measured effect of the depletion rule.

## Experiment disposition, November 25

Completed [paired replay and verification](../reviews/passive_depletion_20261125/report.md). Stop the adding-side depletion override. It worsened settlement by $581.14 and completed turnover by $657.62 across the 70 reference markets. Total cancellations increased from 23,617 to 30,676. The subsequent fills on the originally flagged orders were adverse at one second, yet summed to positive contributions at settlement. Those contributions are fixed-path descriptions; the full paired policy is the relevant economic test. Retain the straight-line reference for research. The predeclared gate ends this candidate here.

## Completed-cycle spread attribution

The [baseline FIFO replay](../reviews/cycle_spread_20261125/report.md) reproduced all 70 market ledgers' checked aggregates. On matched shares the opening and closing execution prices together earned 0.991¢ versus the pre-fill mids. Signed mid movement cost 2.180¢, including 1.797¢ from opening through the earlier of one second and the close. Cycles opened by a public print at our limit earned $192.97; cycles opened by a print through it lost $2,495.68. This is a realized-path breakdown. The public print type becomes known on execution and cannot serve as a pre-fill cancellation signal.

## Current research decision after comparing quote retention

The [single-switch replay](../reviews/distance_retention_20261125/report.md) kept distant quotes when no other cancellation rule applied. Settlement improved from −$2,759 to +$1,891 on 70 consumed October 26 markets, but mean absolute expiry inventory rose from 41.9 to 186.2 shares and residual P&L fell to −$4,047. The frozen verdict is reject for exposure. See [earlier research and the proposed role-specific test](../reviews/distance_retention_20261125/research_context.md). No new date was consumed.

## Role-specific distance test

[Paired receipt](../reviews/role_distance_20261125/report.md). Keeping distant risk-adding orders while replacing distant orders that could close any known stock passed the original 51.9-share mean exposure ceiling (33.1), but lost $1,777.94 at settlement, including −$1,514.33 on completed turnover. It improved settlement $981.39 over the original and lost $3,668.91 versus retaining all distant orders. The positive-turnover and positive-settlement gates both failed. Of 5,417 released exits, 3,058 had a mixed closing/adding role. The restatement of the score fixed a JSON scalar serialization issue and reproduced the original control CSV parser before checking exact equality. No strategy rule or test threshold changed.

## Reprice passive exits only while over the time-based inventory budget

[Urgency-only comparison](../reviews/inventory_urgency_20261125/report.md). All five frozen development criteria passed on the same 70 complete October 26 markets. Settlement +$1,774.49, completed FIFO +$2,259.82, residual −$485.32 and 38.3 mean absolute ending shares. Versus retaining all distant quotes, mean ending exposure fell from 186.2 shares at a cost of $116.47 in total settlement. Compared with the original ladder, settlement improved $4,533.82 and 49 markets improved. The 90th-percentile ending position was 188.3 shares and the maximum 438.8, both higher than the original reference. The target prioritizes exits and cannot force passive fills. Freeze the candidate unchanged for a chronological replication on other already-consumed dates; report daily P&L, tails, and coverage before considering untouched validation. No other days were opened this round.

## October 27 replication of the unchanged urgency controller

[Paired replication and inventory breakdown](../reviews/urgency_replication_20261125/report.md). Completed turnover stayed positive at 2.15¢ per matched share and settlement was +$904 across 58 of 288 eligible-by-schedule markets (139 missing endpoints, 91 stale books). The inventory gate failed at 55.0 mean absolute ending shares against a ceiling of 49.8. The 33 markets above 250 shares at 60 seconds carried −$804 of the −$865 residual, yet earned +$355 at settlement. The next candidate limits only newly proposed risk-adding size from 90 to 60 seconds using the upcoming 250-share budget. Compare against urgency on both consumed dates. No new variant has been scored.

## November 26 decision on bringing forward the 250-share limit

[Paired test on October 26 and 27](../reviews/early_add_limit_20261126/report.md). Keep urgency as the research baseline. Limiting only new submissions from 90 to 60 seconds improved daily settlement by $328.53 and $1.55, but mean absolute ending shares moved from 38.25 to 41.94 and from 54.96 to 54.73. The two-day gate failed. Mean absolute holdings at 60 seconds also rose on both dates despite fewer markets exceeding 250. The next diagnostic is to trace the large remaining positions back to inventory already held at 90 seconds, fills from older and newer orders, and whether passive exits were available. No timing variant was selected.

## November 26 replication on four later research dates

The unchanged passive urgency controller was positive on October 31 and November 1–3: +$8,821.97 across 338 complete markets out of 1,152 scheduled. Completed FIFO earned $12,830.05 (4.01¢ per matched share); inventory at settlement cost $4,008.08. The matched original ladder lost $14,772.13. Three of four dates passed every original criterion. October 31 missed the mean absolute ending-inventory limit (132.23 vs 122.74 shares) and carried −$3,043.36 residual. This gives a specific additional day for the outstanding inventory diagnostic. These dates were already used elsewhere in the project. [Four-date receipt and coverage](../reviews/urgency_later_dates_20261126/report.md).

## November 26 retrospective on the three remaining prepared dates

[October 23–25 paired results and fit overlap](../reviews/urgency_earlier_dates_20261126/report.md). The retained controller earned positive completed turnover and settlement on each date. October 24 missed its mean absolute ending inventory ceiling (31.5 versus 21.8 shares). October 23 predates the capacity fit; October 24 and 25 supplied 23 fit markets each. The other 107 markets on those two dates also earned positive settlement in aggregate. These are retrospective stress results. All nine currently prepared unreserved dates have now been replayed. The user kept the untouched November block reserved.

## November 26 order-size sensitivity

[100 versus 220 shares per order](../reviews/urgency_size100_20261126/report.md). With two rungs and the same frozen inventory controller, smaller orders earned $22,244.34 versus $18,260.40 across 689 complete markets. At 100 the strategy earned positive settlement on all nine consumed days and beat 220 on six. Completed FIFO rose from $25,071.86 to $28,515.68 on fewer matched shares. Mean absolute ending inventory fell from 50.95 to 47.38, while the pooled p90 rose from 189.11 to 202.34. The four later dates also favored 100 in total dollars. Prefer 100 as the research candidate for a future independent comparison; the reserved block stays closed.

## November 26 order-level recount and 50-share replay

[50, 100 and 220 shares on the same 689 markets](../reviews/urgency_size50_20261126/report.md). At 100 versus 220, 158 more distinct orders received fills, while matched volume fell by about 145,296 shares. There were 40 fewer distinct FIFO opening/closing order pairs. The improvement came from $11,593 less gross matched loss against $8,149 less gross matched gain. At 50, round trips earned 5.79¢ per matched share but completed only 445,764 shares. Settled P&L was $20,064, compared with $22,244 at 100. The 100-share candidate remains the highest-dollar arm among the three on this consumed cohort and beat 50 on seven of nine dates.
