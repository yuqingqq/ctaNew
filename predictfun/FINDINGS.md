<!-- PM_CAPTURE_EXIT_20261202_CLAUDE -->
## 2026-12-02 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /PM_CAPTURE_EXIT_20261202_CLAUDE -->

<!-- PM_CAPTURE_SHADOW_PARITY_20261202_CLAUDE -->
## 2026-12-02 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /PM_CAPTURE_SHADOW_PARITY_20261202_CLAUDE -->

<!-- PM_CAPTURE_LATENCY_20261201_CLAUDE -->
## 2026-12-01 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /PM_CAPTURE_LATENCY_20261201_CLAUDE -->

<!-- PM_CAPTURE_TEST_20261201_CLAUDE -->
## 2026-12-01 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /PM_CAPTURE_TEST_20261201_CLAUDE -->

<!-- PM_CAPTURE_FEATURES_20261201_CLAUDE -->
## 2026-12-01 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /PM_CAPTURE_FEATURES_20261201_CLAUDE -->

<!-- FILL_CALIBRATION_20261201_CLAUDE -->
## 2026-12-01 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /FILL_CALIBRATION_20261201_CLAUDE -->

<!-- PM_TAKERS_PREDICT_DAYS_20261201_CLAUDE -->
## 2026-12-01 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /PM_TAKERS_PREDICT_DAYS_20261201_CLAUDE -->

<!-- PM_TOP_TAKERS_20261201_CLAUDE -->
## 2026-12-01 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /PM_TOP_TAKERS_20261201_CLAUDE -->

<!-- PM_CAPTURE_VALIDATE_20261201_CLAUDE -->
## 2026-12-01 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /PM_CAPTURE_VALIDATE_20261201_CLAUDE -->

<!-- PM_CAPTURE_20261130_CLAUDE -->
## 2026-11-30 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /PM_CAPTURE_20261130_CLAUDE -->

<!-- PM_TAKERS_20261130_CLAUDE -->
## 2026-11-30 — Polymarket line: private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`
<!-- /PM_TAKERS_20261130_CLAUDE -->

<!-- ORDER_FORM_READ_20261130_CLAUDE -->
## 2026-11-30 — taker, research's read of Tokyo's order-form test: the form does not explain the pilots' 109–141 ms. At every $3.5 move the pilot's own MARKET BUY was accepted in a median 50 ms and filled 35%; at the line's picks it took 109–141 ms and filled 3.4%. The line picks the moves the crowd chases: 17–24 other takers within ±300 ms of its sends against 7 at the big-move probe's. CORRECTS INTAKE_PART2_READ's "orders that can match pay extra"

Tokyo `c08f4ba` (answer) and `0feda64` (conclusion with the USER); data branch `tokyo-order-intake-20261129` `7d4d3ab` `order_forms/`. USER: "Check the Tokyo's test results commit". 264 orders in four runs, 11-30 08:21–10:27Z. Realized −14.82 USDT, the 15 USDT cap; the wallet went from 202.27 to 192.38 USDT with +6.05 redeemed.

- **Reproduced from `forms_orders.csv` (at-move sends, $3.5+ onsets, forms drawn at random):**

| Form | send → `Accepted`, median (n) | send → HTTP answer | filled at moves |
|---|---:|---:|---:|
| A: MARKET at the ask + 3c (the pilot's) | 50.1 ms (43) | 84.3 ms | 15 / 43 |
| B: A with `isFillOrKill` | 52.8 ms (46) | 90.9 ms | 10 / 46 |
| C: LIMIT at the same limit | 200.1 ms (41)* | 92.0 ms | 25 / 41 |
| D: MARKET at the ask | 54.8 ms (43) | 93.6 ms | 1 / 43 |

  *C's `Accepted` is stamped after the hold. Its HTTP answer is as fast as the MARKET forms', and its match attempt is at the same hold end. Its cancel lands a median 41.8 ms after the lock (46 of 46).
- **Not reproduced:** Tokyo's net per filled BUY (A −0.22, B +0.04, C −0.14, D −0.17 USDT, 1–25 fills each). It comes from Tokyo's cash flows; the CSV's `net` is net shares.
- **Correction (INTAKE_PART2_READ):** that block read the pilots' 85–155 ms against the non-matchable probes' 35–64 ms as "orders that can match pay extra". The order-form test refutes it. A matchable MARKET order at every $3.5 move took 50 ms, like the probes.
- **What the pilots' extra delay goes with: the line's picks.** Part 1's per-order table, other takers in the same market within ±300 ms of the send (median):

| | quiet BUYs | big-move probes ($3.5 moves) | pilot runs 1 / 2 / 3 |
|---|---:|---:|---:|
| other takers | 3.5 | 7 | 20.5 / 17 / 24 |
| send → `Accepted` | 26.5 ms | 71 ms | 140 / 109 / 141 ms |

  The 100 ms move at the send is about the same: $4.0 for the probes, $4.4 for pilots 1–2. The line's model picks the moves where Predict will reprice most, and those are the ones every chaser takes. Hence the slow intake and the 3.4% fill rate (pilot 3: at the match attempt the ask was past the limit for 128 of 145).
- **For the top taker's group 3:** matchable orders at ordinary moves take about 50 ms. If its orders wait the hold, group 3 (accepted a median 61 ms after the onset) was sent about 10 ms after it: fast reactions. The "sent before the onset" branch needed the slow intake, which ordinary moves do not show. Matchable sends before an onset were not reached (4 scheduled sends).
- **LIMIT fills more at the probe's moves (61% against 35%).** Tokyo's candidate: it rests about 42 ms after the hold until our cancel lands.
  - At the line's moves the price runs past the limit by the match. A LIMIT's extra fills there would come when the price returns to it, which is adverse selection to expect.
  - Tokyo's per-fill nets are spread and fees on small samples.
- **Venue facts:**
  - `isFillOrKill` is not enforced (a B order filled 6.938 of 7).
  - Predict can plan a match and fail its settlement (`orderTransactionFailed`, 6 of 200 BUYs).
- **Tokyo's proposal, with the USER:** the pilot with each BUY's form drawn between A and C at the line's moves. It needs research's replay check of the build and the USER's go and caps. Research's prior is above. The finding that matters more for the line is its crowded selection.
<!-- /ORDER_FORM_READ_20261130_CLAUDE -->

<!-- HOLD_VISIBILITY_20261130_CLAUDE -->
## 2026-11-30 — taker: Predict's book feed does not show held taker orders, so the top taker's acceptance times cannot be read anywhere we know. Every send time we inferred for it assumes its orders wait the 150 ms hold as ours do. If they do not, it is a fast reactor (about +10 ms after the move, with a crowded intake), not an anticipator. The timing data fit both readings

USER: "除此以外 还有可能他们有什么信息". Script `held_visible.py` (run once; Tokyo's Part 2 records, data branch `7b4f052`).

- **The check:** Tokyo's 5,541 Part 2 probes were MARKET BUYs of 50 shares at 2c, `Accepted`, held 150 ms, then ended `NoMarketMatch`. During each hold, the probe's 50 shares at its price appeared:
  - in `settlementsPending`: 0 times;
  - in the regular book: 29 times (0.5%, about the rate other traders' changes at 2c / 98c give: the book's size there rose in 3.3% of holds).
  
  Held taker orders are not shown.
- **Why it matters:** we see the top taker only in its match records. The settlement id is its match time, and Tokyo measured `Accepted` + 151 ms on our own orders. Its acceptance is therefore inferred, not observed.
- **If its orders skip the hold:**
  - It is accepted about 1 ms before its settlement, a median 134 ms after the Binance move for group 2.
  - With a crowded intake like our pilots' (109–141 ms), its send would be about +10 ms after the move. Our 11-28 probes sent within 1 ms of the onset.
  - That reading explains:
    - why public data at t (about 150 ms before such a send) cannot tell which fires move;
    - why the sweep "follows" its fire;
    - why several top takers race for the same stale quotes within tens of ms.
- **If it waits the hold:** the anticipation picture stands (TIMELINE_V2: sent about 40 ms before the move with a quiet intake).
- **Both fit the timing data:** the modal settlement is about 170 ms after the move either way. In the hold reading that is 151 + 26 − a small lead; in the no-hold reading, a fast reaction plus a crowded intake.
- **Not known:** whether Predict lets any account or order type skip `speedBump.delayMs`. Public sources found nothing (searched 11-30). Other venues differ: Crypto.com exempts professional market makers from its sports-bet delay; Deribit's speed bump has no exemptions.
- **Next:** ask Predict directly; the USER or Tokyo can. Until then, every "anticipation" result about the top taker carries this premise.
<!-- /HOLD_VISIBILITY_20261130_CLAUDE -->

<!-- LIQUIDATION_IMPACT_20261130_CLAUDE -->
## 2026-11-30 — taker, what a Binance liquidation does (exploratory, one partial day): BTCUSDT liquidations were small (a median 0.03 BTC sweep at the fill) and sat in 8 of 1,752 big onsets (0.46%). The price does not follow them: matched sweeps of the same size and run-up continue (+$2.5 at 10 s), liquidations revert (−$3.0); after the public message arrives, the price drifts back −$1.0 at 3 s and −$3.9 at 10 s. Liquidations do not look like what drives the moves the top taker catches

[liquidation_impact](reviews/take_reprice_20261125/liquidation_impact.json) (script `liquidation_impact.py`, `b60b63f16`; current-hour loader fix `f48e2905f` before the real read). USER: "和liquidation没关系吗 我们能不能回测一下 看看有liquidation的情况下影响是啥". 2026-11-30 02:25–08:00Z (a quiet Sunday-night US / Monday-morning Asia stretch): the recorder's first hours and the Binance tape of hours 02–08. One partial day, point estimates, no interval.

- **Liquidations:**
  - 235 BTCUSDT messages in the window: 206 isolated; 154 sells (longs liquidated), 81 buys.
  - Message delay a median 1,004 ms.
  - Statuses: no sweep group 0, too few controls 0, outcome past the tape 0.
  - 37% are followed by another same-direction BTCUSDT liquidation message within 3 s.
- **Controls:** per liquidation, 10 same-side aggressor groups within ±30 min, nearest in size and in the prior 1 s signed move, with no liquidation second nearby. Null: the label permuted within each set, 200 draws.

| USD their way (mean; median) | from the fill +100 ms | +300 ms | +1 s | +3 s | +10 s | after the message +300 ms | +1 s | +3 s | +10 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| liquidations (235) | 0.37; 0 | 0.29; 0 | 0.29; 0 | −0.53; 0 | −2.95; −2.5 | 0.13; 0 | −0.45; 0 | −1.01; 0 | −3.92; −3.0 |
| matched sweeps (2,350) | 1.40; 0 | 1.76; 0 | 1.95; 0 | 2.33; 0.5 | 2.52; 1.2 | −0.02; 0 | 0.12; 0 | 0.28; 0 | 0.55; 0 |
| difference (null 95%) | −1.03 (0.35) | −1.47 (0.51) | −1.66 (0.70) | −2.87 (1.15) | −5.47 (2.26) | 0.15 (0.29) | −0.57 (0.61) | −1.29 (1.17) | −4.46 (2.13) |

- **The mid moves their way less often after a liquidation:** at +100 ms in 10.6% of cases against 38.9% for the matched sweeps; at the fill's own ms in 2.6% against 26.1%. A forced, uninformed order carries no follow-through.
- **Reading:**
  - In this stretch liquidations are small, rare in big moves and followed by reversion, not continuation. They do not explain the top taker's sweeps (a median 1.20 BTC; LIQUIDATION_CLOCK: not on the mark clock).
  - The late public message carries a small fade signal: about −$1 to −$4 over 3–10 s. It is weak, from one quiet day.
  - The label test on 12-01..12-05 stays: it covers busier hours and the top taker's own sweeps.
- **CPU:** 7.8 s. **Days read:** 2026-11-30 02:25–08:00Z (tape hours 02–08); this consumes 11-30 for the taker line.
<!-- /LIQUIDATION_IMPACT_20261130_CLAUDE -->

<!-- SWEEP_START_20261130_CLAUDE -->
## 2026-11-30 — taker, the first print of a Binance sweep as a trigger: precision and lead trade off, and no variant is both early and precise. A print that eats half the far level is followed by the move 52% of the time but only a median 4 ms ahead of it. Prints that come 27 ms ahead are right 10% of the time. 90–96% of the top taker's ahead fires have no such print near their send, and where there is one it comes after the send. With the corrected times, its sends are not on the mark-price clock either

[sweep_start](reviews/take_reprice_20261125/sweep_start.json) (script `sweep_start.py`, `ef38961df`, committed before the read). USER: "看扫单第一笔触发 是不是这个信号更快 此外我们修正时间以后 是不是和mark price更新时间 也就是liquidation时间有更高的相关性". Four consumed days; its fires on three; point estimates.

- **The trigger:** an aggressor group its way after 300 ms without a best-price move its way. It must leave the far best price standing through its own ms (so it comes before the move) and be the first of its kind in 300 ms. Statuses: at most 5 events per variant without a book hour or in a tape gap.

| Variant | Events a day | Move within 300 ms | within 150 ms | Lead on hits, q25 / median / q75 (ms) | Hits with a lead ≥ 25 ms | Verdict |
|---|---:|---:|---:|---:|---:|---|
| ≥ 0.1 BTC | 35,236 | 9.8% | 7.6% | 3 / 27 / 138 | 51% | FASTER_NOT_PRECISE |
| ≥ 0.5 BTC | 10,968 | 16.5% | 14.0% | 2 / 8 / 89 | 39% | NOT_FASTER |
| ≥ 1 BTC | 5,621 | 20.3% | 17.8% | 2 / 6 / 72 | 35% | NOT_FASTER |
| ≥ 25% of the far level | 6,884 | 36.8% | 32.2% | 2 / 7 / 71 | 36% | NOT_FASTER |
| ≥ 50% of the far level | 2,928 | 51.8% | 47.8% | 2 / 4 / 27 | 26% | NOT_FASTER |

- **Precision and lead:** precision rises with how much of the level the print takes, and the lead shrinks with it: a sweep that matters finishes the level within a few ms. Thin far levels raise precision (≥ 50% of a level ≤ 0.5 BTC: 68%).
- **Against the moves we trade now:** our pilot BUYs are sent a median 32 ms after the onset (Tokyo's Part 1). A ≥ 50% print comes about 4 ms before the move at 52%. Sending on it would put us at the onset, not 40 ms before it as the top taker is.
- **Its fires:** the share of ahead fires with an event in [t − 20, t + 30] ms is 3.5–9.5% by variant. Look-alikes have 0.3–1.6%, random moments 0.1–1.1%. The difference exceeds the null's 95th percentile for every variant (e.g. 7.8 points against 0.5).
  - Group 2 is 4.3–10.6%, so ON_SWEEP_STARTS is false for every variant.
  - Where an event is within ±100 ms, it comes a median 13–17 ms after t, so about 5–9 ms after its estimated send (t + 8). With clocks aligned to about ±20 ms, the order is not certain to the ms.
  - Fires with an event are followed by the move 61–75% of the time, look-alikes with one 16–49%.
- **The mark-price clock with the corrected times:** the share in [50, 300) ms is flat everywhere (25% if uniform). This is LIQUIDATION_CLOCK's reading on corrected times: a constant shift cannot make a flat phase cluster.
  - Its send (t + 8): 25.7% for all 4,425 ahead fires, 25.0% for group 2.
  - Its acceptance (t + 33): 26.1% and 25.5%.
  - Random t: 25.1%.
  - The ≥ 0.5 BTC events: 25.3%; those followed by a move: 25.5%.
  - The 50 ms bins: 4.3–6.6%.
- **Reading:**
  - The first print is not a faster signal at a usable precision.
  - The top taker is not reacting to visible first prints: most of its fires have none, and the ones that do are followed by the print rather than preceded by it.
  - This fits knowing the flow better than reading the tape.
  - A sweep-start entry could still move our own send from +32 ms to about the onset. Whether that pays needs the order-form test (pmmmrust `c9352dc`) and a replay at the measured intake.
- **CPU:** 72 s (selftest 0.8 s). **Days read:** 20261023, 20261031, 20261101, 20261102 (consumed).
<!-- /SWEEP_START_20261130_CLAUDE -->

<!-- INTAKE_PART2_READ_20261130_CLAUDE -->
## 2026-11-30 — taker, research's read of Tokyo's intake Part 2: the delay before `Accepted` rises only after a Binance onset (26–27 ms up to it, 44–49 ms in its first 50 ms), but our matchable pilot BUYs pay 85–155 ms at every delay after the onset, where the non-matchable probes pay 35–64. Whether the top taker's group 3 was sent before the move depends on which of the two its orders resemble; the data cannot tell yet

USER: "就是说有可能group 3的单子 算上进predict的时间 他们也是提前发的"; "Tokyo has already commited the results".
- **Inputs:**
  - Tokyo's Part 2 (pmmmrust `f27f772`; data `7b4f052` `part2/read/probes.csv`, 5,557 probes of a MARKET BUY at 2c that cannot fill);
  - Part 1's per-order table (`a969d0e`);
  - TIMELINE's group 3 on t, + 33 ms for acceptance (FIRE_CLOCK_CORRECTION).
  - Onsets are Tokyo's: the first mid change after 300 ms without one.
- **Part 2 reproduces from the per-probe file:**
  - quiet baseline 26.4 ms (n 2,026);
  - scheduled probes before a $3.5+ onset 26.0–27.9 ms in every bin from −500 ms;
  - [0, 50) ms after it 48.0 ms (n 1,022).
  - Sent in the 100 ms before such an onset: median 27.0, p90 59.6, max 279.5 ms (n 82).

| ms after a $3.5+ onset (send) | probes at the move | probes, scheduled | our chase BUYs (pilots 1–3) |
|---|---:|---:|---:|
| [0, 25) | 48.8 (905) | 44.0 (14) | 129.6 (93) |
| [25, 50) | 48.5 (97) | 36.8 (6) | 155.3 (31) |
| [50, 100) | 34.8 (88) | 28.8 (15) | 146.2 (27) |
| [100, 200) | 64.3 (16) | 23.6 (16) | 85.4 (38) |
| [200, 500) | 40.8 (19) | 27.2 (56) | 135.6 (19) |

(Median send → `Accepted`, ms (n); the BUYs' bins are by Part 1's `ms_since_onset`, over all move sizes, median |100 ms move| $4.3–9.3 per bin.)

- **Orders that can match pay extra after the onset:** 80–110 ms more than the probes in every bin, even 200–500 ms after it, when the at-move probes are back at 41 ms. A crowd that passes within 150–200 ms does not explain that alone. Tokyo's three candidates remain: the order (priced to match), the moves the line picks, and the load on different days. The bins speak against the moves explaining it alone.
- **Group 3 (accepted a median 61 ms after the onset; middle half 38 to 103 ms):**
  - **If its orders are processed like the probes:** they were sent about 10–20 ms after the onset, i.e. fast reactions. Sends before the onset get 27 ms (p90 60), so at most the slow tail of them would land in group 3.
  - **If like our pilot BUYs:** a send after the onset is accepted 85 ms or later. Group 3's earlier half (accepted by +61) could then only have been sent before the onset, which is the USER's reading.
  - **What would decide it is not visible:** the match records give the taker's amount, fee, hash, outcome, price, quoteType and signer, not its order type. No matchable order of ours was ever sent just before an onset.
- **The test that decides it** needs the USER's go and caps: matchable probes scheduled independent of Binance (a small BUY that can fill, sold at the first calm), or Tokyo's probe priced to match only if the book moves. Either measures the intake of orders that can match, before and after onsets.
- **For us:** this extra 80–110 ms is the largest item in our latency. If it comes from the order's form, another form may avoid it.
- **Days read:** Tokyo's Part 1 and Part 2 per-order tables. No research tape.
<!-- /INTAKE_PART2_READ_20261130_CLAUDE -->

<!-- TIMELINE_V2_20261130_CLAUDE -->
## 2026-11-30 — taker, the race on one clock, v2 (supersedes TIMELINE's race numbers): the top taker's send = match − 151 − its intake. With a quiet intake (22–27 ms) its group-2 orders are sent a median 38–43 ms before the Binance move, accepted 16 ms before it and matched +135 ms. Our chase BUYs (pilots, measured) are sent +32 ms after it, accepted +201 and matched +352. Of our ~217 ms gap at the match, roughly 70 ms is sending later and 110+ ms is the slower intake

USER: "把时间再梳理一下 算上predict接收的时间 smart taker他们发射的时间是不是还要提前一点 根据match的时间-150ms 再减接收时间". Inputs:
- the top taker's group 2: public_score3_points, 2,709 fires, t = settlement − 184 = `Accepted` − 33 (FIRE_CLOCK_CORRECTION);
- ours: Tokyo's Part 1 per-order table, pmmmrust data branch `a969d0e` `part1/orders.csv`, where the onset is Tokyo's: the first mid change after 300 ms without one.

| ms from the Binance move onset (q25 / median / q75) | Top taker, group 2 (n 2,709) | Our chase BUYs, pilots 1–3 (n 210) |
|---|---:|---:|
| send | intake 22 ms: −83 / −38 / −6; 27 ms: −88 / −43 / −11 (17 ms: −33 median; 40 ms: −56) | +8 / +32 / +121 (pilots 1–2: +10 to +18 median; pilot 3: +47) |
| send → `Accepted` | not visible; it is accepted before the crowd, so the quiet range is likely | 109–141 ms by run (medians) |
| `Accepted` | −61 / −16 / +16 (60% before the onset) | +139 / +201 / +290 |
| match (`Accepted` + 151) | +90 / +135 / +167 | +290 / +352 / +441 |
| Predict makers' pull of the quotes aimed at (fill_rate, book feed) | +50 / +84 / +135 | same |

- **The USER's formula holds:** send = match − 151 − intake. Relative to its acceptance the send is earlier by the intake.
- **Against our earlier t (match − 184), the send is not earlier:** at a quiet intake it is 6–11 ms later. The old 34 ms subtraction was larger than a quiet intake. Only an intake above 33 ms puts the send before t.
- **Sent before the onset:** 84% at a 22 ms intake, 93% at 27 ms, 76% at 17 ms. The rest were sent within about 11 ms after it, which a fast reaction can do.
- **Its matches:** 21% come before Predict makers' median pull. These are filled orders only, so the later ones that met pulled quotes are missing.
- **Our gap at the match, ~217 ms:** sending later (+32 against about −41) and a slower intake (109–141 against about 25 ms). Both come from arriving after the move with the crowd (Tokyo Part 1). Our move probes sent within 1 ms of the onset still took 86 ms to be accepted (11-28, n 10).
- **Open (Part 2 and a filled-only comparison):** the top taker's group-3 orders are accepted a median 61 ms after the onset (q25 38). That is earlier than our move probes' acceptance (+79), sent within 1 ms of it. Two possible reasons:
  - its intake after moves is faster than ours;
  - only its filled orders are visible, and those skew early.
- **Days read:** the consumed points (as before) and Tokyo's pilot and probe records through Part 1's table.
<!-- /TIMELINE_V2_20261130_CLAUDE -->

<!-- FIRE_CLOCK_CORRECTION_20261130_CLAUDE -->
## 2026-11-30 — taker, correction (the USER's question on the venue's delays): our fire time t = settlement − 184 ms sits 33 ms before the top taker's `Accepted`, not at it. Tokyo's own fills put the match at `Accepted` + 151 ms exactly, quiet or after moves, so the extra 34 ms we subtracted is not a match lag. The variable delay is before `Accepted` (send → `Accepted` 22–27 ms quiet, 71–206 ms for BUYs after moves, rising with other takers' orders). With a quiet intake its send is about t + 8 ms, so the studies at t stand. On the acceptance axis its group-2 orders are accepted a median 16 ms before the move (not 49) and match at about +135 ms (not +101)

USER: "Smart taker发射的时间我们这里估计可能不准 因为predict在accept的时候会有一些延迟 加上matching等因素的延迟 ... 我们估计的时候有没有算上这些延迟". No new data read: Tokyo's receipts (pmmmrust `20261128_tokyo_taker_timing_request`, `20261128_tokyo_bigmove_acceptance_request`, and `20261129_tokyo_order_intake_load_request` at `103bad5`) and published numbers.

- **What t is:** every study from STATE_VALUE on uses a = settlement-id time − 150 − c, with c = 34 ms. This covers fire_breakdown, public_score*, signal_vs_noise, aggressor_sequence, liquidation_clock and TIMELINE. c is fire_events' median of fire − M50 on websocket-timed first legs, where M50 = the first fill's websocket time − 50 − 150 ms (an older convention). It is not a measured match lag.
- **What Tokyo measured on our own orders (11-28, 33 fills):**
  - The settlement id comes 150–152 ms after `Accepted` (median 151) on every fill: quiet BUYs, BUYs after moves and SELLs.
  - Unmatched orders end at `Accepted` + 150–175 ms.
  - The settlement id equals the wallet's `orderTransactionSubmitted`. The hold starts at `Accepted` and the match is at its end.
  - So a = `Accepted` − 33 ms.
- **The variable delay is before `Accepted`** (send → `Accepted`; Tokyo Part 1, 273 orders):
  - 22–27 ms quiet; Part 2's probes at moves 40 ms (first run, n 14); chase BUYs after moves 71–141 ms.
  - In moves ≥ $3.5 / 100 ms it rises 98 → 135 → 206 ms across thirds by other takers' count (partial +0.39 given the move): load from others' reactions.
  - The top taker's send = its `Accepted` − its own intake, which we cannot see.
- **What stands:**
  - Its group-2 orders are accepted before the move, ahead of the crowd. With a quiet intake its send is about `Accepted` − 25 = t + 8 ms, so the two errors nearly cancel and t is a fair proxy of its send.
  - The groups (a move or none in the 300 ms before t), the features at t, the look-alikes and every "public data cannot tell which fires move" result. t is at about its send, and a slower intake only moves its send earlier.
  - LIQUIDATION_CLOCK reads the onset on Binance's clock; AGGRESSOR_SEQUENCE's windows end at t. Both are unaffected.
- **What changes (acceptance = t + 33):**
  - **Group 2 (2,709):** the move comes a median 49 ms after t, which is 16 ms after its acceptance (middle half: acceptance 61 ms before to 16 ms after the move). Its match is at about +135 ms, after Predict makers' median pull at +84 ms (timed on Predict's book feed).
  - **TIMELINE's race** read "the top taker arrives −49 and matches +101; we arrive +34.5 on a 22 ms path, 83.5 ms behind". It becomes:
    - the top taker accepted at −16 and matched at +135;
    - us (pilots: decision at +12.5, then send → `Accepted` 109–141 ms) accepted at about +120 to +155 and matched at +270 to +305: 135–170 ms behind.
  - **Group 3** (a move began a median 28 ms before t, so 61 ms before its acceptance): sent about 36 ms after the move with a quiet intake, or before it with a crowd-slowed one. Part 2's delay curve around onsets decides which.
  - **FIRE_TIMING's "arrival" axis is t:** Binance's far-side cancels and the emptied level peak about 14 ms after t, near its send and 19 ms before its acceptance.
- **Also:**
  - Tokyo Part 1 timed other takers with the same a. Its `Accepted` ± 100 ms window therefore sits 33 ms early; the ± 300 ms counts barely change.
  - Not checked: how Predict's book-feed stamps align with the settlement clock.
<!-- /FIRE_CLOCK_CORRECTION_20261130_CLAUDE -->

<!-- LIQUIDATION_CLOCK_20261130_CLAUDE -->
## 2026-11-30 — taker, item b: Binance liquidations run on a clock (the mark price updates on each whole second; 91% of 126 BTC / ETH liquidations fill 50–300 ms after it), but the moves after the top taker's ahead fires are not on that clock: 26.2% of them start in the window, against 26.6% after nearby moments and 27.1% after random ones (uniform 25%). NOT_CLOCKED: anticipating liquidations does not explain its groups 1–2

[liquidation_clock_v2](reviews/take_reprice_20261125/liquidation_clock_v2.json) (script `liquidation_clock.py`: v1 `3e477c7f8`, v2 `37606a32b`, each committed before its read). USER: "Then how do we get these liquidation predictions? 我看有一些liquidation map, 这数据是怎么拿到的".

- **The clock (forward data, 11-30):**
  - Binance's markPrice@1s pushes at E mod 1000 = 0–2 ms (300 pushes; only on the routed `/market` path).
  - Liquidations fill right after it. Of the recorder's isolated BTCUSDT / ETHUSDT liquidations (E − o.T ≥ 900 ms, so the pushed order was its window's first), 91% of 126 filled 50–300 ms into the second (BTC median 132 ms). The window [50, 300) ms was fixed from these alone.
  - Mark-price stop orders trigger on the same clock.
- **The test, four consumed days (fires on 10-31, 11-01 and 11-02 only):**
  - Units: unique move onsets (the first best-price change their way, bookTicker E).
  - Fires sharing an onset count once: 2,709 moved fires give 1,799 onsets. Nearby moments give 1,353 onsets, random moments on the fire days 3,473.

| Onsets after | n | Share in [50, 300) ms | Difference | p (1,000 within-day permutations) | Fire days higher |
|---|---:|---:|---:|---:|---:|
| its ahead fires | 1,799 | 26.2% | — | — | — |
| nearby moments (the same fires ±5–30 s) | 1,353 | 26.6% | −0.4 points | 0.54 | 1 of 3 |
| random moments | 3,473 | 27.1% | −0.9 points | 0.78 | 0 of 3 |

- **Controls:**
  - Positive: 20% of the fire onsets moved to recorded liquidation phases gives CLOCKED at +11.9 points, p 0.001.
  - Negative: random onsets split in two gives +1.5 points, p 0.17, NOT_CLOCKED.
  - v1's negative control split nearby at the fire size, which left one group empty. Its difference was NaN and could never flag. v2 refuses an empty group or a non-finite difference, and v1's json stays as provenance. The real test's numbers are the same in both.
- **The phases are flat:**
  - The fire onsets' 50 ms bins are 4.3–6.3% (5% each if uniform), and so are nearby and random.
  - The fires' own times are flat too (Predict's clock).
  - Mark-clock flow drives few Binance moves at this scale: 1 point above 25% is about 1.5% of moves.
- **Reading:**
  - The sweep after its ahead fires is not liquidation- or stop-timed. So predicting liquidations, from a liquidation map or from the mark price, does not reach its groups 1–2.
  - Hyperliquid's liquidations follow its own oracle, not this clock. The USER's nine-venue report found no venue, Hyperliquid included, moving first at its fires.
- **Limits:**
  - The onset is the first best-price change. A sweep preceded by a cancel in the previous second would start outside the window and dilute an effect. The fire bins show no bump at 50–300 ms at all.
  - The window comes from one night (126 events). The mechanism, a whole-second mark update, does not depend on volatility.
- **Next:** the recorder keeps running for item b's direct label test on 12-01..12-05. It is a cheap confirmation with a low prior now; tardis is not needed for it. CPU: reads 0.7 s each, selftests 0.5 s.
- **Days read:** 20261023, 20261031, 20261101, 20261102 (consumed; the derived points table only) and the recorder's 11-30 liquidations.
<!-- /LIQUIDATION_CLOCK_20261130_CLAUDE -->

<!-- LIQUIDATION_SOURCES_20261130_CLAUDE -->
## 2026-11-30 — taker, item b (liquidations): no free source holds Binance liquidations for past days, and every public liquidation feed arrives at least 1 s after the fill (Binance 1.0 s, OKX 1.2–1.9 s). A liquidation can label the sweep after the top taker's fire; it cannot be the trigger of an order that reaches Predict 49 ms before the move. Recorded from 11-30 02:24Z

USER: "你看一下除了tardis,我们能不能拿到一些liquidation来回测". Checked from this host with short scratch listeners on public streams (no `run_light` job), and recorded from now on with `data_collectors/liquidation_recorder.py` (`a9e90d8c9`).

| Source | Past days | Complete? | Public after the fill | From this host |
|---|---|---|---|---|
| Binance `!forceOrder@arr` (WS) | none | the latest order per symbol per second | E − o.T median 1,004 ms (q10 902; 139 events) | yes, but only on the routed `/market` path; the legacy `/stream` and `/ws` paths stay silent |
| Binance `@trade` | — | no liquidation flag: X is MARKET, RPI or NA; 61 of 61 matched liquidations printed as MARKET or RPI in their own ms | — | yes |
| Binance Vision | none for USD-M; COIN-M `liquidationSnapshot` ends in 2023 | — | — | yes |
| OKX REST `liquidation-orders` | about 22 h back (oldest 11-29 04:04Z when read 11-30 01:58Z) | every filled order, ms `ts` (1,880 of 2,260 gaps under 1 s) | its WS pushes 1.2–1.9 s after `ts` (median 1,859 ms; 38 events) | yes |
| Bybit `allLiquidation` (WS) | none | not checked | not measured | no: CloudFront 403 here; Tokyo could record it |
| Deribit history API (trade `liquidation` flag) | all | every trade | — | yes; 11-01: 9 liquidation trades, $15,480, of 190,938: negligible |
| tardis | yes | Binance's own stream: the latest per symbol per second, about 1 s late | — | — |

- **BTC and ETH too (the recorder's first 13 min, 02:24–02:37Z):** 229 events on 64 symbols, 35 of them BTCUSDT / ETHUSDT. E − o.T median 1,004 ms, 91% at 900 ms or more, minimum 15 ms. Pushes for one symbol were never closer than 1,004 ms apart (165 gaps). This fits a window that opens at a symbol's first liquidation and pushes the latest one about 1 s later: a short delay means the reported order came late in its window, and the earlier ones in it were never published individually. The liquidation's own fills print on `@trade` in real time, just unlabelled.
- **No public feed can be the trigger.** The top taker's orders reach Predict a median 49 ms before the Binance move (TIMELINE). A liquidation is public 1 s or more after its fill. If the sweeps after its fires are liquidations, it predicts them or knows them privately; it does not read them. Our own trigger cannot use them either, beyond "a cascade has started".
- **What the data can do:** label each sweep. A Binance liquidation's `o.T` is its fill ms, so a sweep carries a liquidation when one shares its ms and side. Binance's stream is complete as presence per symbol per second (it pushes one order whenever any happened), not as a count or size. OKX's REST is complete.
- **Recorded from 11-30 02:24:25Z** (user unit `liquidation-collector.service`), under `data/liquidations/`:
  - Binance's all-market stream, raw, with `recv_ns` before parsing;
  - OKX BTC-USDT, BTC-USD and ETH-USDT swaps, polled every 10 min, backfilled from 11-29 04:04Z (BTC-USDT 2,485 records, ETH-USDT 2,285, BTC-USD 35);
  - gaps are statuses: connection spans in `conn.jsonl`, and `polls.jsonl` flags a poll whose history ran out before the held records.
  - Selftest: every writer end to end; six mutants refused.
- **The test (to be declared and committed before its read):** on 5 complete recorded days (12-01..12-05), the share of the sweeps after the top taker's ahead fires that carry a Binance liquidation, against sweeps at look-alikes and at random moments. If they are not over-represented, item b closes.
- **Side finding:** `@trade` marks fills against RPI orders (X = RPI: 2,348 of 341,101 trades over 5 min on 22 symbols) and masked prints (X = NA, p = q = 0). `collect_hf.py` drops X, so our tape cannot tell RPI fills apart.
- **Days read:** no research tape. Public venue data only: Deribit's 11-01 trades (a consumed day) and the live streams.
<!-- /LIQUIDATION_SOURCES_20261130_CLAUDE -->

<!-- AGGRESSOR_SEQUENCE_20261129_CLAUDE -->
## 2026-11-29 — taker, the USER's order-flow forecast (item a): the rhythm of large aggressive orders does not announce the sweep after the top taker's ahead fires. Before them Binance has slightly fewer large trades than at look-alike moments (trees on 44 sequence inputs: AUC 0.54); the sweep after them is larger (median 1.20 vs 0.58–0.67 BTC) and arrives on a same-size series' schedule 0.1% of the time; at ordinary moments the inputs add +1.4 points to the top 1% (26.9% → 28.4%, 4/4 days), below the declared +3; the next 150 ms of net flow forecasts at Spearman 0.12 and ranks moves below the move model (top 1%: 17.6% vs 28.4%). Verdict SEPARATES_ONLY (declared rule)

[aggressor_sequence](reviews/take_reprice_20261125/aggressor_sequence.json) (script `aggressor_sequence.py`, `dc0a66e62`, committed before the read; the inputs per point in OUT/aggressor_sequence_points.parquet, not in git). USER: "可以 先做a", item a of research's answer the same day to "你觉得我们按照这个思路来 会不会追上他们" (forecast the net buy / sell flow over the next ~150 ms from the past flow's distribution and the book). Points = SIGNAL_VS_NOISE's: the top taker's 4,425 ahead fires (its groups 1 + 2: no Binance move its way in the 300 ms before; the 61% followed by one are group 2) and 232,001 random moments; look-alikes = each fire's 5 random moments with the nearest held-out public score. Four consumed days; development evidence; point estimates.

- **Inputs (44, new):** aggressor groups on the Binance futures trade tape (one side's trades in one millisecond), its way and against:
  - for groups ≥ 0.5 and ≥ 2 BTC: the count over 60 s, the time since the last, the last 5's interval cv and due-ness (|ln(time since / median interval)|), their size cv, two Hawkes sums;
  - for same-size series (10% size buckets, groups ≥ 0.1 BTC): the most regular series, its due-ness, size and count, and the most due regular series.
  - Causal at t: unchanged when later trades are dropped or moved; a builder leaking 100 ms was refused. Never read across a day: 750 points lookback-censored, 858 at a trade-id gap (statuses).
- **Checks:** the look-alikes, both move rates and the public score's top 1% reproduce SIGNAL_VS_NOISE exactly (4,425 / 22,125 / 17,030; 61.2% / 7.8%; 27.6% on 2,322). The groups' 300 ms volume equals public_score's `t_v300_its` (max difference 1.1e-9 BTC).
- **Positive control:** 300 synthetic algorithms injected into 11-01's tape, 10 children each of 0.6 / 1.5 / 3.0 BTC every 8–40 s.
  - The inputs find the children: two-fold trees AUC 0.90 / 0.94 / 0.94; the best single input (the most due regular series) AUC 0.12–0.18; 21 inputs beyond the stratified null.
  - **The bar was revised after the 3% rehearsal, before the read, on the synthetic control only.** The declared single-input bar (|AUC − 0.5| ≥ 0.40) reached 0.32–0.38, because natural flow holds a same-size series its way at 91% of random moments (a regular one, cv ≤ 0.5, at 64%).

| stage | result |
|---|---|
| fires vs look-alikes (4,267 complete sets) | 18 of 44 inputs beyond the null (p95 \|AUC − 0.5\| 0.014), the largest 0.044. Before its fires there are fewer large trades: groups ≥ 0.5 BTC its way in 60 s median 8 vs 9; since the last ≥ 2 BTC 25.6 vs 21.4 s. The input that finds injected algorithms is not among the 15 strongest (\|AUC − 0.5\| ≤ 0.018). Trees on the 44: held-out AUC 0.542 (SE 0.005; shuffled 0.500), against 0.748 for the 298 book and flow inputs (SIGNAL_VS_NOISE) |
| ordinary moments, within score strata (230,431; moves 2.48%) | 31 inputs beyond the null (p95 0.013), the largest 0.038: the number of large trades in the last 60 s, either side (an activity effect) |
| trees: public_score3's 62 inputs vs + the 44 | AUC 0.840 → 0.845; top 1% 26.9% → 28.4% (higher 4/4 days); top 0.1% 43.1% → 47.0% (232 moments); hits leaving ≥ 75 ms 59% → 57% |
| decision (declared) | top-1% gain +1.43 points < 3.0: not OPEN; inputs beyond the separation null: SEPARATES_ONLY |

| the sweep after a move (the largest its-way group in the 300 ms after t) | moves | median size, BTC | its size seen ≥ 2 times in the 60 s before | on a regular series' schedule |
|---|---:|---:|---:|---:|
| after its fires | 2,619 | 1.20 | 14.7% | 0.1% |
| after look-alikes | 976 | 0.58 | 23.9% | 0.1% |
| after random moments | 5,726 | 0.67 | 21.1% | 0.3% |

| the USER's flow forecast: net its-way aggressive BTC in the next 150 ms (230,431 moments; zero at 61%) | held-out Spearman | by day | moves in the top 1% by forecast flow |
|---|---:|---|---:|
| past trades (public_score's 8) + the 44 | 0.121 | 0.108–0.142 | 9.5% |
| every input (62 + 44) | 0.127 | 0.100–0.151 | 17.6% |
| for comparison: the move model on the same moments | | | 28.4% |

- **Reading:**
  - The sweep after the top taker's ahead fires is not the next child of a visible series:
    - it is larger than other sweeps;
    - its size was seen less often in the minute before (partly because larger sizes are rarer);
    - it almost never arrives on a series' schedule;
    - before its fires Binance is, if anything, quieter in large trades.
  - Natural flow is full of algorithmic series (91% of moments), so an active algorithm is no sign of a coming move.
  - Forecasting the flow first is a detour. The next 150 ms of net flow forecasts weakly (Spearman 0.12) and ranks moves worse than predicting the move directly.
  - The sequences add a small, steady lift to our own move ranking (+1.4 points at the top 1%). That is far from its 61% and below the declared bar. At that precision, taking ahead of the move lost in the venue replay (SCORE_REPLAY, −1.12 c/sh).
  - The route from the public flow we record to its groups 1–2 is closed. What it acts on stays outside the data we record (FIRE_ACTIVITY's reading).
- **Next:** Tokyo's intake-load request (item c), pmmmrust `365dc50`. Part 1 is read-only; Part 2 (non-filling probes around Binance moves) needs the USER's go and caps.
- **CPU:** 139 s for the read, 52 s for selftests, rehearsals and control probes, in `run_light.sh`.
- **Days read:** 20261023, 20261031, 20261101 and 20261102, all consumed (Binance futures trades and the public-score points tables).
<!-- /AGGRESSOR_SEQUENCE_20261129_CLAUDE -->

<!-- STAGE4_RUN2_REPORTED_20261129_CLAUDE -->
## 2026-11-29 — taker, as reported by Tokyo with research's spot check (the read pending): stage 4's second run sent 46 BUYs, 2 filled and sold, net −0.52 USDT, accepted a median 109 ms after sending (true 78–132); the third run started on build 99309f8 (pmmmrust `5479eae`, `b6bad05`)

USER: "read Tokyo's pmmmrust commits after 18f4073 (stage 4 runs 2 and 3) and update TAKER.md".
- **Source:** pmmmrust `ae9ba8c`, `5479eae`, `995a2e9`, `99309f8`, `b6bad05`, the commits after `18f4073`. The data is `4fa16d6` on
  `origin/data/tokyo-chase-stage1-20261128`, `pilot2/`; its `MANIFEST.sha256` hash is the receipt's.
- **Run 2:** 05:57:20 to 07:02:41Z, on the live wallet with the first run's caps (the USER's go).
  - **Build `ae9ba8c`:** the kept-open orders lane (`4a9ef41`), a timed read beside each create (`88988da`), and a shorter path from
    decision to POST (k256 tables, the book walk only to the order's shares, row text deferred).
  - **The stop:** Tokyo sent SIGTERM at a moment with nothing open or held, to restart on a faster build at the USER's ask. The probe has
    no signal handler, so there is no summary, the timed reads beside each create are lost, and the gzip files end without a trailer.
  - **Decisions:** 55,627 readable rows (to 07:02:17Z) and 46 acts, 42.5 an hour (run 1: 14.2). One move was blocked by a BUY in flight,
    one by a SELL in flight.
  - **BUYs:** 46, 24 Up and 22 Down, 2.00–2.40 USDT each. 44 ended `NotAccepted(NoMarketMatch)` 150–152 ms after the acceptance;
    2 filled and were sold. The net is −0.522 USDT.
  - **Fills:**
    - Down, 5 shares at 33c (limit 40c), sold 4.9 at 27c: −0.353 USDT;
    - Down, 9 shares at 23c (limit 24c), sold 8.82 at 22c: −0.168 USDT.

    Match → settlement notice took 3.21 and 2.13 s. Each SELL was decided 0.85 and 0.30 s after its notice and accepted 31.6 and 31.8 ms
    after sending.
  - **BUY delays:**
    - send → accepted: median 109 ms, mean 135, p10 / p90 59 / 278 (median-unbiased), range 35–418;
    - send → HTTP answer: median 157 ms;
    - tick receipt → POST: median 198 µs (129–452).
- **Research's spot check** (scratch code, not committed; the read will recompute in committed code):
  - `probe.jsonl` and `decisions.csv.gz` match the MANIFEST;
  - every figure above reproduces from them;
  - the 46 act rows are the 46 BUYs' trigger ticks;
  - the venue-minus-Tokyo offset is bounded at −22.5 to +31.6 ms by `chase_latency_budget.py`'s rule (the same code gives run 1's −23.5
    to +53.5), so the true median send → acceptance is 78–132 ms;
  - 10 of the 46 delays are past 173 ms and 12 past 160 ms (run 1: 6 of 20 past the break-even).
- **Run 3:** started 07:03:06Z on build `99309f8`, with 201.81 USDT and the same caps. It was running at `b6bad05` (07:04:57Z).
  - **`995a2e9`:** rows on their own thread, the clock read off the loop, the read beside a create spawned after the create's first
    poll, each BUY's stage times recorded.
  - **`99309f8`:** MARKET signing in 36 µs (libsecp256k1, a cached domain separator, the body written directly).
  - **Tokyo's checks:** the same bytes on 3,000 random orders and the SDK vectors; `f608e51`'s rows on all 243,422 of `shadow2h/`.
  - **Research's read of the code diff** `88988da..99309f8`: `crates/pf-engine` (the model, inputs and decision rule) is unchanged.
    `chase_line.rs` keeps each row's raw columns and renders them on a writer thread; the rest is the order path (`probe/`, `pf-exec`,
    `pf-venue`).
- **Not a result yet.** Research's read of run 2 is pending:
  - the decisions against research's frozen model, which is the live check of `ae9ba8c`;
  - the books at the match for the 44 unmatched BUYs;
  - the 2 fills against the replay's fill rule, and the exit timing and value;
  - the price at run 2's delays.

  `99309f8` needs a recording for research's check. The action rate, three times run 1's, is unexplained.
- **CPU:** under 1 min, outside `run_light.sh` (scratch reads of two files).
- **Days read:** Tokyo's run 2 record (11-29 05:57–07:02Z: `probe.jsonl`, `decisions.csv.gz`); run 1's `probe.jsonl` again.
<!-- /STAGE4_RUN2_REPORTED_20261129_CLAUDE -->

<!-- TIMED_READS_20261129_CLAUDE -->
## 2026-11-29 — taker: Tokyo's timed-read shadow. At the line's moves a plain read takes 9.6 ms (warm 9.8), so the order's 115–185 ms at moves is Predict's order intake; the new build 88988da passes research's stage-3 gate

USER: "Have done the shadow test and committed the result". Tokyo pmmmrust `32b103f`, data `35ec730` (`shadow-timed/`, MANIFEST checked).
- **The build `88988da`:**
  - only `chase_line.rs`'s act bookkeeping changed in decision code;
  - the gate (`chase_tokyo_shadow.py`, tag `shadow_timed_20261129`): G1–G4 hold. At D the port equals 463 research rows; 13/13 actions; 10,534 live and replay rows exact; live = replay; moves 12 same tick, 1 a tick later, 0 lost or added.
- **The reads** (`chase_latency_budget.py` `a666e7498`, stage `reads`; Tokyo's numbers reproduce):
  - warm reads: 55, median 9.8 ms;
  - reads at the 13 acts: median 9.6 ms (8.1–12.9), sent a median 0.13 ms after the act's tick; 2 above the warm p90.
- **Reading:** the network and the API's read path stay near 10 ms at moves. An order's round trip is 43 ms quiet and 115–185 ms at moves. The difference is Predict's order intake under load. Reads beside real creates (a run with orders) would show the same instant.
- **CPU:** 0.2 min.
- **Days read:** Tokyo's timed shadow, 11-29 04:32–04:47Z.
<!-- /TIMED_READS_20261129_CLAUDE -->

<!-- LATENCY_BUDGET_20261129_CLAUDE -->
## 2026-11-29 — taker: the chase BUY's latency budget from Tokyo's records. Predict's order intake is the big, variable hop and slows at Binance moves (round trip: quiet BUY 43 ms, BUY at a move 115 ms, pilot BUY 185 ms, against a 12–14 ms plain read); request to Tokyo `4c14726`

USER: "Yes figure out all the latencies".
- **Script and result:** `chase_latency_budget.py` (`7b63b0ec3`, committed before use), result `chase_latency_budget.json`.
- **Runs:** Tokyo's 11-28 taker-timing and big-move probes and the 11-29 pilot (MANIFEST-checked copies); the network baseline is the 11-02 REST round trips.

| Hop | Clock | Quiet BUY (11-28 timing probe) | BUY at a move (11-28 probes) | Pilot BUY (11-29) |
|---|---|---:|---:|---:|
| Binance tick → Tokyo receives it | Binance's against Tokyo's | 1.3 ms | 1.3 ms | 1.2 ms |
| Predict's book update → Tokyo receives it (true range) | venue's against Tokyo's | 58–89 ms | 39–74 ms | 47–124 ms |
| Tick received → order sent (decide, build, sign) | Tokyo's | — (no trigger) | 0.36 / 1.02 ms | 0.19 ms |
| **Send → HTTP answer (round trip)** | Tokyo's only: exact | **43 ms** | **115 / 115 ms** | **185 ms** |
| Send → venue stamps Accepted: measured (true range) | mixed | 27 (6–37) ms | 86 / 71 ms (big-move true 47–82) | 140 (86–163) ms |
| Accepted → HTTP answer arrives | mixed | 16 ms | 38 ms | 39 ms |
| Accepted → match attempt (the speed bump) | venue's only | 150 ms | 150 ms | 150 ms |
| Accepted → its wallet-socket notice at Tokyo | mixed | 265 ms | 254 ms | 311 ms |
| Match → settlement notice (fills; shares sellable) | mixed | — | 1.98 s | no fill |
| Venue clock minus Tokyo's (bound from every order) | — | -10 to +21 ms | -11 to +24 ms | -23 to +54 ms |

- **Clocks:** the mixed hops' true ranges come from bounding the venue-minus-Tokyo offset per run (each order's acceptance lies between its send and its answer). Tokyo's timing fields reproduce from the raw stamps: 123 compared, 0 differ.
- **Readings:**
  - the network (12–14 ms per read) and our own decide-to-send (under 1 ms) are small;
  - the order's intake at Predict slows at moves;
  - SELLs, sent about 2 s after their BUY's match once the shares settle, are fast in every run: 40 ms (quiet), 37 and 48 ms (after a move) round trip.
  - Predict's book feed itself lags a true 47–124 ms.
- **Break-even:** the line breaks even at about 160–173 ms from send to acceptance (STAGE4_RUN1_READ).
- **Tokyo's answer** (pmmmrust `8c6c601`): the extra ~70 ms is real on Tokyo's clock; our send is stamped just before the POST; the idle connection is not the main cause (128 against 149 ms). It proposes keeping the create connection open and recording each create's connection; research agrees.
- **Tokyo's build** `4a9ef41` keeps the order connections open, warms the orders lane after 15 s idle (recorded), and records each create's lane idle time. A new build: its run needs research's replay check and the USER's go.
- **Request to Tokyo (read-only):** time a plain read beside each order and at each shadow act; keep the warm reads recorded as the baseline; the HTTP version and wire time; the venue's clock if it serves one.
- **CPU:** under 1 min. **Days read:** Tokyo's three runs (11-28 probes, 11-29 pilot), as already read.
<!-- /LATENCY_BUDGET_20261129_CLAUDE -->

<!-- STAGE4_RUN1_READ_20261129_CLAUDE -->
## 2026-11-29 — taker, stage 4's first run read: no BUY matched because Predict's price moved past the limit before the venue's match (20/20 the way the line bet); the silence was the venue's; every live decision reproduces; at this run's acceptance delays the 7-day price is +$28 (3/7 days)

USER: "Ok read the new commits". Tokyo's receipt pmmmrust `d489282`, data `0c0b144`.
- **Script and results:** `chase_pilot_read.py` (`bc4444b6c` before use; final `566679d4d`). Results: `chase_pilot_read_run1_{orders,silence,reprice}.json` and `chase_pilot_read_run1b_decisions.json`. The run1 decisions file counted the D rows wrongly (pandas NaN against 'nan'); run1b supersedes it.
- **Tokyo's numbers reproduce from the raw record:** 20 BUYs, all `NotAccepted(NoMarketMatch)`; send to accepted median 139.7 ms (range 53.5–1,064.4).
- **Why none matched** (Tokyo's own books; venue clock):
  - shares were within the limit for 20 BUYs at the decision, 10 at the acceptance, and 0 at the match attempt (acceptance + 150 ms);
  - 10 lost their quotes before the acceptance, 10 during the hold;
  - at the match attempt the side was a median 8.0c past the limit;
  - the side moved the bet's way in all 20 (median +11.0c by the match).
  - Controls: planted 20/20, no-acceptance 20/20.
- **The silence:** Tokyo had 5,895 ms without a frame while Binance kept flowing. This server's collector has no frame stamped inside it, and its own longest gap in that minute was 12.6 s. The venue's pause, not Tokyo's socket.
- **Decisions:** research's frozen model reproduces all 81,791 live rows (prediction, MOVE, decision); its 20 acts are the BUYs sent. The live D columns are empty.
- **Price at this run's acceptance delays:**
  - R_PILOT is +$28 over 7 days (3/7, Sharpe 0.28, 4.6% filled; draws -$25 to +$73). The mean acceptance is 227.1 ms, against R1's +$210 at 94.5 ms.
  - R_PILOT_BURST: +$13 (3/7 days, Sharpe 0.13, 4.6% filled; draws -$36 to +$66).
  - By delay, the price falls as acceptance slows (+$279 at 54 ms, +$65 at 142 ms, +$39 at 160 ms, -$23 at 173 ms, -$308 at 1,064 ms). Break-even falls between 160 and 173 ms; 6 of the 20 delays are past it.
  - This run's BUYs came at moves like the big-move probe's (median $4.4 against $4.00; burst after 2.5 against 2.5), but were accepted later (median 139.7 against 71.2 ms). This is open with Tokyo.
- **CPU:** 7.6 min.
- **Days read:** Tokyo's run (11-29 01:14–02:39Z); this server's Predict collector, 11-29 02:38–02:40Z; the forward days 11-20..26 (consumed by this line).
- **Limits:** one run, 20 BUYs. The price is a replay with this run's delays; this run had no fills of its own.
<!-- /STAGE4_RUN1_READ_20261129_CLAUDE -->

<!-- STAGE4_RUN1_REPORTED_20261129_CLAUDE -->
## 2026-11-29 — taker, as reported by Tokyo (research's check pending): stage 4's first run ended after 1.4 h on the feed-silence stop; 20 BUYs, none matched (pmmmrust `d489282`)

- **Source:** Tokyo's receipt `d489282`. The data are `0c0b144` on `origin/data/tokyo-chase-stage1-20261128`, `pilot1/`.
- **The run:** 2026-11-29 01:14:28Z to about 02:39:06Z, on the live wallet, build `f608e51`.
  - **Stop:** the feed-silence stop fired with Predict silent for 5,895 ms; Binance and the wallet socket stayed up.
  - **Line:** 81,791 decision points and 20 actions.
  - **Orders:** 20 MARKET BUYs at the line's limit. Each ended `NotAccepted(NoMarketMatch)` at the venue's 150 ms delay.
  - **Result:** no fill, no position, net 0.
- **Not a result yet.** Research has not read the record. The read will check the decisions against research's pipeline, the books at each match and why none filled, and the Predict silence.
- **Next:** a new run needs the USER's go.
<!-- /STAGE4_RUN1_REPORTED_20261129_CLAUDE -->

<!-- DOCS_20261129_CLAUDE -->
## 2026-11-29 — no new result: each strategy line has a state page (`TAKER.md`, `MAKER.md`), and `README.md` is the front door

This register stays chronological for both lines.
- **Read the line's page first.** One line's rules, held-out days and plans never carry over to the other; the December 1–5 block is the maker study's.
- **Standing sections:** § 1 Checklist, § 2 Data and code pitfalls, § 3 Findings and § 4 Only live can answer are at the end of this file.
- **Maker studies:** since 11-25 they are recorded in their own `reviews/<study>/report.md`.
- **Taker:** stage 4 of the chase pilot started 2026-11-29 01:14:28Z (pmmmrust `84b6e44`).
<!-- /DOCS_20261129_CLAUDE -->

<!-- STAGE3_GATE_20261128_CLAUDE -->
## 2026-11-28 — stage 3 gate on Tokyo's 2-hour live shadow: GO for stage 4. G1-G5 hold; R1 +$189 / R5 +$127 on the live delays (7/7 days); signed orders wait for the USER's caps and go

USER: "coordinate both sessions, when shadow run is done, proceed next". Tokyo's shadow is pmmmrust `3d9756a`, data `1d263f8` (16:00-18:00Z, one continuous run, build f608e51); research's answer is pmmmrust `14b25bf`. The gate `chase_tokyo_shadow.py` (`65616fb7c`) was declared before the data and rehearsed (`f4f05f6da`); the result is `980eea335`.
- **G1:** the port at D equals research on all 10,881 rows, all inputs exact, with 36 of 36 actions and D exact on all 243,422 rows.
- **G2:** the frozen model and the re-derived line reproduce all 243,422 live and replay rows (41 actions).
- **G3:** live equals replay. **G4:** no input differs without its cause, and the late counts recount exactly (the replay's columns).
- **G5:** on the live decision delays by burst stratum, R1 +$189 (Sharpe 1.27) and R5 +$127, 7/7 days each, against the at-frame pricing's +$184 / +$124. Bootstrap (200 draws, 134 blocks): R1 +$182..+$196. Mean X: 2.8 ms live, against 3.7 assumed.
- **Burst:** the lag shrinks in bursts (median 0.15 ms quietest, 0.07 ms busiest; Spearman -0.18). The tick frame's arrival grows (p90 2.7 -> 29.2 ms), and the price carries it.
- **Frame line vs research:** 35 same tick, 1 a tick later, 5 added, 0 lost. All the added moves are provisional frames; one is a 2.5 us ask flicker that the millisecond's last frame undid, so the port's move has a tick research's lacks. Pooled with stage 1: 12.5% churn; stress R1 +$166 / R5 +$111.
- **Fix (in-band):** the check JSON's `last_frame_of_its_ms` is a tick's last row. The script now records `ms_last_frame` from the tape (`04983a7c3`); the answer reads the tape.
- **Limits:** three Tokyo hours (one Saturday); the added moves are unpriced.
- **CPU:** 2.1 min. Days read: Tokyo's shadow (11-28 16:00-18:00Z); research's 11-20..26 stored exits (consumed by this line).
<!-- /STAGE3_GATE_20261128_CLAUDE -->

<!-- PILOT_TERMS_20261128_CLAUDE -->
## 2026-11-28 — USER's stage-4 terms for the chase pilot: any date, the live wallet, caps set by the USER (pmmmrust `3d13206`)

USER: "don't have to stay outside the dates, not sure why we use these dates. we have a live wallet and will set cap then"; then "we don't have a plan of Dec 1-5 run for taker strategy".
- **Dates:** any. The "outside December 1–5 UTC" rule in PILOT caps (above) and in the pilot request is withdrawn. It came from the event-pressure maker study's forward block (`event_pressure_dec01_05_20261127`) and never applied to the taker line.
- **Wallet:** the live wallet: the request's funded wallet, with `pfmm live` stopped while the pilot trades.
- **Caps:** the USER sets them at the pilot's start. The request's caps (200 BUYs, 3 USDT, 12 h, 1 in flight, 2 positions, a 20 USDT stop) are research's proposal.
- **Reads:** if the pilot falls on December 1–5, research's stage-4 check reads Tokyo's streams of those days; record the read in the maker study's history.
<!-- /PILOT_TERMS_20261128_CLAUDE -->

<!-- REPLAY_FIXES_20261128_CLAUDE -->
## 2026-11-28 — Tokyo's replay with both port fixes: the port at D equals research exactly; the at-frame line (the line that trades) keeps 27 of research's 28 moves on Tokyo's hour, loses 1 (an older Predict book at the frame), adds 2 (provisional frames); stage 3 can go ahead

USER: "Check the new request". Tokyo's replay is pmmmrust `ba5aae4` (corrected `cb32854`), data `21d543b` replay-fixes/; research's answer is pmmmrust `e1b80f2`. The script `chase_tokyo_replay_fixes.py` (`4f0af1bac`) was committed before use; the result is `282a7a786` (counts only; the MOVE margins stay in data/, never in this repo). This closes AT_FRAME's "exact check on Tokyo's next replay".
- **Check 1, the port at D:**
  - 6,370/6,370 research rows matched, none research-only. All 66 inputs, lim and md are exactly equal; the prediction and MOVE are bit-equal.
  - The D line acts on research's 28 in-scope actions. D_ms = max(t + 3.5, f + 2) is exact on all 141,865 rows.
  - Controls: research's rows against the at-frame columns differ on every row; a planted 0.01 BTC on 10 rows is counted 10 times.
- **Check 2, the at-frame line:**
  - The frozen model reproduces Tokyo's at-frame prediction bit for bit on all 141,865 rows (known-bad: its_100 zeroed changes 81,601).
  - The line re-derived from research's scores, in Pilot::decide's order, equals Tokyo's decision on every row (29 actions; the D line 28).
  - Tokyo's late-trade counts recount exactly from the tape.
- **Information at the frame (research's 6,370 rows):**
  - 1,875 rows lack 12,835 trades (1.47% of the its-way 100 ms volume), all received by D. No depth20 or bookTicker frame with E <= t arrives in (f, D].
  - Binance inputs differ only where trades arrive after f.
  - The known Predict frame differs in 548 rows (369 newer at the frame, 179 older).
  - No input group differs without its cause on any of the 141,865 rows.
- **Moves against research's 28:** 25 at the same tick, 2 acting 1-2 ms sooner, 1 lost, 2 added.
  - 4 come from deciding on provisional frames: the millisecond's intermediate flows and book state, which research's per-tick rows never see. This is part of the user's no-wait rule.
  - 1 comes from the Predict instant: at 1.7 ms after the tick the port knows the book stamped 57 ms before D's.
- **Price:** the 7-day price (R1 +$184, R5 +$124) assumes research's action set; the 3/28 membership change is not priced. Stress, with the lost move worth the line's mean action and each added move losing as much: R1 +$164, R5 +$111. One hour.
- **Correction (in-band):** addendum 1's f + 0.34 ms row (0.02%) is not the port's information; its inputs are those received by f (1.47%). The at-frame pricing used f's volumes, so it stands.
- **Tokyo's questions:**
  - Stamp gap: confirmed, from the frame known at t0, in stamp order. Two differences noted: stamp vs arrival order, and research's act + 1 s <= end.
  - Live gap rule: agreed. 0 of 2,754 forward actions had a known Predict frame over 1 s old; 0 research rows are OffPath.
  - Onset rule: agreed. 0 of 1,355 research rows differ.
- **Limits:** one Tokyo hour, 28 actions.
- **CPU:** 0.3 min. Days read: Tokyo's stage-1 hour; research's 11-20..26 stored labels (pf_age_ms only; consumed by this line).
<!-- /REPLAY_FIXES_20261128_CLAUDE -->
<!-- AT_FRAME_20261128_CLAUDE -->
## 2026-11-28 — chase line priced on the live port's at-frame rule: R1 +$184 (7/7, Sharpe 1.25), R5 +$124 (7/7, Sharpe 1.01); within a few dollars of addendum 1's wait, which is withdrawn

USER: "Check Tokyo response, it decides based on the information received, don't manually wait a few ms". Tokyo's response is pmmmrust `df8e942`: live decides at the tick frame's receipt f + compute, on what it has received, which is the user's decision. Research's answer is pmmmrust `fa49fe2`. The script `chase_decision_atframe.py` (`eb7669f83`) was committed before use; the Tokyo record is `ed46042df`, the result `ed46042df`. This updates DECISION_DELAY (same date): D = max(t + 3.5, f + 2 ms) is withdrawn as the live rule and kept as the comparator.
- **Timing (research's days, 2,754 actions).**
  - X = f + c - (t + 3.5 ms). f - t is Tokyo's, in the same burst quintile; c is the shadow's published receipt-to-decision quantiles (median 0.34, p90 1.25, p99 2.65, max 3.75 ms).
  - Exits are replayed at -3..120 ms, with x = 0 parity exact on every day. D and D×2 reproduce DECISION_DELAY's MATCHED and MATCHED_X2.
  - Mean delay against the replay: at frame 3.7 ms, D 5.1 ms. The median point is 0.96 ms earlier than the replay.
- **At frame vs D:**
  - R1 +$178 -> +$184 (+$5.7; bootstrap +$5.3..+$6.0), R4 +$5.9, R5 +$1.1.
  - R2 -$0.6, R3 -$4.5: matched on the burst after, an earlier send meets more burst and slower acceptance.
  - Pilot compute: R1 +$183. ×2 delays: R1 +$166, R5 +$112; all 7/7 days.
- **Information at the frame (Tokyo's hour, frozen model, 28 in-scope actions):**
  - its/ag volumes as received at f (exact): 207 scores change, 0 flips, 28/28 actions kept.
  - Plus the stage-1 port's flows (pessimistic, never re-netted): 911 change, 1 flip, 27/28 kept, 1 move at another tick.
  - pf_age_ms at the earlier instant (approximate): 0 flips, 28/28 kept.
  - Control: its_100 zeroed changes 3,558 scores.
- **The port acts at the first crossing frame:** 29 of the stage-1 replay's 30 actions were on a frame that is not its millisecond's last. Research's timing uses the last frame, so live is, if anything, earlier.
- **Exact checks on Tokyo's next replay** (fix 1 + fix 2, inputs at the decision and at D per row): the port at D against research's rows, and the inputs at the decision scored for action changes.
- **Limits:** one Tokyo hour; c drawn independently of the burst; the Predict inputs and the limit stay at t + 3.5 ms's known frame on research's days.
- **CPU:** 10.6 min. Days read: research's 11-20..26 (consumed by this line) and Tokyo's stage-1 hour.
<!-- /AT_FRAME_20261128_CLAUDE -->
<!-- DECISION_DELAY_20261128_CLAUDE -->
## 2026-11-28 — chase decision delay: stage 2b's "research look-ahead" withdrawn; the frozen line re-priced with Tokyo's measured decision delays (R1 +$210 (7/7 days, Sharpe 1.35) -> +$178 (7/7 days, Sharpe 1.22))

USER: "Yes do the request commit then do the local work". The request is pmmmrust `7d44d62`, with addendum 1 `168acaa`. The script `chase_decision_delay.py` was committed before use (`ec8fd8b7b`; the covariate rule `8dd0efec6`, revised before any P&L). The Tokyo record is `bfa1fa94a`, the result `05ed245b8`. The stage-2b correction is pmmmrust `c5a2be2`.
- **Supersedes STAGE2B's "research's own finding".** The 8.1% of its-way volume received after t + 3.5 ms is in bursts where the tick's bookTicker frame is itself late: its receipt minus E is p50 1.78, p90 10.2, p99 64.4 ms at the 6,370 decision points. Those trades arrive with the frame.
- **Information is complete under the right rule.** At D = max(t + 3.5, frame + 2 ms), Tokyo's hour shows 0 late trades (300 ms, both sides) and 0 late depth frames (1 s); the same holds at frame + 1.66 ms. At frame + 0.34 ms, 454 trades are late in 47 rows; at t + 3.5 ms, 180 depth frames are late too. The positive control reproduces 2b; the known-bad tape (trades 3 ms later) fires.
- **The frozen inputs need no re-pricing.** What live loses is the decision instant: X = max(0, frame receipt − E − 1.5 ms) has mean 3.9 ms at the decision points (p90 8.7, p99 63) and 1.6 ms at Tokyo's 28 actions.
- **Re-priced.**
  - **Method:** the 2,754 EARLY actions of 11-20..26 under the big-move execution. Each action's entry and exit floor are delayed by Tokyo's X for the same burst: quintiles of trades in the 20 ms before the tick, the best trade-count covariate, Spearman 0.43.
  - **Evaluation:** exits at delays of 0 / 2 / 8 / 30 / 120 ms, linear in between. The x = 0 parity holds exactly, on 2,166 columns a day and on every reading.
  - **R1:** +$210 (7/7 days, Sharpe 1.35) -> matched +$178 (7/7 days, Sharpe 1.22), ×2 +$161 (7/7 days, Sharpe 1.17).
  - **R5:** +$134 (7/7 days, Sharpe 1.07) -> matched +$123 (7/7 days, Sharpe 1.01), ×2 +$111 (7/7 days, Sharpe 0.97).
  - **Calibration:** 200 block-bootstrap draws of Tokyo's hour give R1 +$169..+$190.
  - **Expected delay per action:** 5.1 ms.
- **Research's days are burstier than Tokyo's Saturday hour:** 968 of 2,754 actions are in Tokyo's top quintile, where 20% are expected. So ×2 is the cautious reading.
- **Research's own Binance receipts cannot stand in for Tokyo's.** On a consumed hour, research's bookTicker latency is p10 74.8, p50 82.3, p99 922 ms: its collector's backlog, which swamps 1-5 ms effects.
- **Limits:**
  - one Tokyo hour;
  - the Predict inputs and the limit stay at t + 3.5 ms's known frame;
  - the action set is the frozen run's, which is correct since the inputs do not change.
- **CPU:** 11.6 min logged, plus about 2 min of exploration run outside run_light. Days read: research's 11-20..26 (consumed by this line) and Tokyo's stage-1 hour.
<!-- /DECISION_DELAY_20261128_CLAUDE -->
<!-- STAGE2B_20261128_CLAUDE -->
## 2026-11-28 — chase pilot stage 2b: research's frozen pipeline on Tokyo's stage-1 hour against Tokyo's port. Decision points match (6,342 matched, 0 research-only); the trade-volume gaps are same-millisecond trades the port decides before (1,798 of 1,799); research's own inputs hold 8.1% of its-way volume received after research's decision time

Script `chase_tokyo_2b.py` (8102b7fea, committed before each use); validation and diagnosis 9308d85ef. The full comparison JSON carries the model's threshold, so it is kept off this public repo: on disk, ignored, and in pmmmrust. USER: "Check Tokyo session question commit, do the response". Tokyo had answered stage 1 with one recorded UTC hour (pmmmrust data `0fec30b`), the model and inputs ported, the shadow and pilot built, and 8 questions. Research's response is pmmmrust `ffc2101` (`research/stage2b/`).
- **Mode:** Tokyo's frames rewritten in research's raw and step-1 layouts; the frozen points / labels / scores run unchanged, with Tokyo's receipt as the Predict clock (shift 0).
- **Validated first on 11-02** (hour 14): the same 10,162 decision points; Predict and move inputs equal; trade-flow inputs within float32 rounding (≤ 9.5e-07; running sums counted from the first file read).
- **Result:**
  - 113 matched rows have all 66 inputs equal, but 29 of the 66 inputs are equal on every row (state, depth, move shape);
  - predictions equal on 4,177 rows, the threshold side the same on 6,337;
  - in-scope actions: research 28 / Tokyo 30 / both 24 on this hour, so the higher rate is the hour's, not the inputs'.
- **Diagnosis:**
  - **Trades:** Tokyo's 100 ms its-way volume is smaller in all 1,799 differing rows, 1,798 of them exactly the tick millisecond's trades received after its last bookTicker frame.
  - **Predict:** the known frame and the 60 s window follow research's known-time rule (+2 ms) and the path start t0. All 427 one-sided NaNs are research's, within 10 s of the window start.
- **Requested of the port:**
  - decide at t + 3.5 ms with every frame and trade of E ≤ t received by then;
  - port research's Predict path: known time max(stamp + 13.2, receipt) + 2 ms with a running max, t0 on the 50 ms grid, frames from t0, the 60 s inputs over them, decisions from t0 + 1 s;
  - then a rerun of the comparison, then the 2-hour shadow.
- **Research's own finding:** a look-ahead. 8.1% of research's its-way 100 ms volume (1,168 rows) arrived at Tokyo after t + 3.5 ms. The frozen line was scored with information live cannot have; re-price it with receipt-gated trades before the pilot's go.
- **Incident:** the first push of these results put the comparison JSON, with the threshold, on the public repo for about 2 minutes. It was amended out and force-pushed, and the guard now refuses outgoing lines with the private model values (thresholds, model hash, baseline); tested.
- **CPU:** 1.4 min. No research-host forward day read (11-02 is consumed).
<!-- /STAGE2B_20261128_CLAUDE -->
<!-- LIVE_EXPORT_20261128_CLAUDE -->
## 2026-11-28 — research's stage-2 export for the chase live pilot committed to pmmmrust (9cc9321, pushed): the frozen MOVE trees as JSON equal sklearn on all 436,944 rows of 11-20, and the scores and 830 actions equal the stored forward run

[export](reviews/take_reprice_20261125/chase_live_export.json) (script `chase_live_export.py`, committed before use at 9a8716327; result 13493b5cc). USER: "When the live session is recording. Can we export model and commit what it needs from here first". Committed under `pmmmrust/docs/receipts/20261128_tokyo_chase_live_pilot_request/research/`:
- **`move_model.json`:** 200 trees (5,800 nodes) and the baseline, with the 66 inputs in order (52 rounded to float32), the cost, the threshold and the action rule.
- **`move_fixtures.csv.gz`:** 4,351 rows, 400 complete moves of 11-20 (200 with an action, 95 rows with a NaN input).
- **`eval_move.py`:** a standard-library scorer. It prints "4351 rows, 0 differ; 400 moves, 0 with a different action".
- **`inputs.md`:** the decision points, the score and action, every input defined with its reference function, and the research artifacts to keep or flag (hour-edge ticks, the first 60 s of a UTC day, the deep family's hour files, float32).
- **`reference/`:** 17 files at ctaNew 9a8716327 (the input-path modules, the refit JSON, the freeze receipt and the export).

How it was checked:
- **Model hash:** the models' sha256 is the receipt's.
- **Exactness:** the JSON trees equal sklearn 1.8.0's predictions exactly on all 436,944 rows of 11-20.
- **Reproduction:** the predictions and MOVE equal `forward_scores.parquet`, and the actions equal `forward_selections.parquet`.
- **Hygiene:** every copied file is committed and clean, and none holds a credential-shaped string. The scan caught its own planted test strings in the first rehearsal (fixed, 2b2f94181).
- **Scope:** the full import closure (150 files) was narrowed to the input path (9a8716327).

CPU 0.8 min, rehearsals included. No new days: 11-20 was already read by this line.

**Next:** stage 2b, input fixtures on Tokyo's stage-1 recording.
- It needs a declared Tokyo-data mode for the frozen code: Tokyo's jsonl to the `data/mm_hf/raw` layout, plus Predict frames with Tokyo's receipt times as the known clock.
- That mode must first show parity on a consumed day.
<!-- /LIVE_EXPORT_20261128_CLAUDE -->
<!-- TOKYO_LIVE_PILOT_REQUEST_20261128_CLAUDE -->
## 2026-11-28 — research's reading of the big-move answer and a four-stage live pilot request for the frozen chase line committed to pmmmrust (5f3688f, 8cd543e, pushed)

USER: "Can you commit your read on the results, then commit the request to proceed live test right?" Both on pmmmrust `feature/pfmm-passive-urgency-100`.
- **The reading:** `docs/receipts/20261128_tokyo_bigmove_acceptance_request/research/README.md` (5f3688f). It covers the check (TOKYO_BIGMOVE_CHECK, same date: nothing to correct), the fill rule, the delay following the burst after the send, the counting note, and the re-pricing (+$134 to +$210, 7/7 in every reading).
- **The request:** `docs/receipts/20261128_tokyo_chase_live_pilot_request/README.md` (8cd543e). Signed orders only in stage 4, after research's go.
  1. Tokyo records one UTC hour of `btcusdt@bookTicker` / `@trade` / `@depth20@100ms` and every BTC five-minute market's book, with no orders.
  2. Research exports the frozen MOVE trees (JSON, scored fixture rows), the 66 inputs and decision-point rules with its code at a pinned commit, and fixtures computed from stage 1's recording.
  3. Tokyo ports the rule to pfmm, reproduces the fixtures and runs a 2-hour shadow; research checks it and commits a go or the mismatches.
  4. The pilot: the frozen line at about 2 USDT per BUY.
- **Pilot caps:** 200 BUYs, 3 USDT per BUY, 12 h, one BUY in flight, at most 2 positions, stop at a 20 USDT net loss. Outside December 1–5 UTC (another study's reserved block) unless the USER decides otherwise.
- **CPU:** none (documents only).
- **Next:** research's stage 2 export. Fixtures need Tokyo's stage 1 data.
<!-- /TOKYO_LIVE_PILOT_REQUEST_20261128_CLAUDE -->
<!-- TOKYO_BIGMOVE_CHECK_20261128_CLAUDE -->
## 2026-11-28 — Tokyo's big-move answer checked from its raw records (99 values, 0 differ): BUYs sent into Binance moves of at least $3.5 in 100 ms are accepted a median 71.2 ms after sending (p90 150.4, max 262.9); the frozen chase line re-priced at these delays: +$210 over 7 days (7/7 days > 0), +$134 to +$146 (7/7) when each entry takes the delays measured after a Binance burst like its own

[check](reviews/take_reprice_20261125/tokyo_bigmove_check.json) (script `tokyo_bigmove_check.py`, committed before use at 3b16de346; result a00d85877) · [re-pricing](reviews/take_reprice_20261125/chase_forward_bigmove.json) (script `chase_forward_bigmove.py`, committed before use at 24784979f; result 2e7317a73). USER: "Check the Tokyo live commit". Tokyo's receipt is pmmmrust `2d53b0b` with raw records on `bd65d08`, answering research's request `21ae192`.

**The check:**
- **Orders:** every order recomputes from the raw wallet frames: 99 values over 24 orders, 0 differ. The hashes, the report and the config verify, and the config is the first probe's.
- **Triggers:** each recomputes from the raw Binance stream with the probe's own rule. 20 of 20 were at least $3.5 over 100 ms and bought the move's way. Each was sent at most 2.6 ms after its trigger frame.
- **Spacing:** at least 10.0 s from a pair's end to the next BUY, and at least 106.6 s before the window's end. The run took 9.1 min.
- **Caps held:** 20 BUYs, 4 SELLs and 31.47 USDT signed, against caps of 20, 20 and 40.
- **Cash:** -1.8526 USDT, equal to the on-chain change to the wei. Pair 19's shares are held to settlement and counted at 0.

| | orders | matched | send → accept, ms (p50 / p90 / max) | accept → match | send → match | match → settlement notice (p50) |
|---|---:|---:|---|---|---|---:|
| BUY on a ≥ $3.5 move | 20 | 5 | 71.2 / 150.4 / 262.9 | 151.0 / 152.0 / 152.0 | 229.6 / 258.6 / 258.6 | 1,981 |
| — filled | 5 | 5 | 77.6 / 107.6 / 107.6 | 151.0 / 152.0 / 152.0 | 229.6 / 258.6 / 258.6 | 1,981 |
| — killed (noMarketMatch) | 15 | 0 | 67.3 / 256.6 / 262.9 | — | — | — |
| SELL (quiet exit) | 4 | 4 | 30.5 / 55.1 / 55.1 | 150.5 / 151.0 / 151.0 | 180.5 / 206.1 / 206.1 | 1,924 |

- **The hold is unchanged:** removalLockedUntil − acceptance is 150 ms on every order. Matches come 150–152 ms after acceptance, kills 151–152 ms.
- **Kills come from the book:**
  - On 13 of 15 killed BUYs, the best ask at the hold's end was past the limit. On all 5 filled BUYs, the limit still reached it.
  - Our book at the hold's end equals Tokyo's on 24 of 24 orders.
- **The replay's fill rule holds at the measured timing:**
  - At the actual match, the AB bracket agrees with 23 of 24 live outcomes: 19/20 BUYs and 4/4 SELLs. It fills pair 7, whose 85c limit still reached the ask at the hold's end.
  - At the replay's own timing (send + 172 ms), it predicts 10 BUY fills against 5 live.
  - Together with the first probe, 58 of 60.
- **What the delay tracks** (Spearman, n 20):
  - the Binance changes in the 200 ms after the send: 0.54 by the line's count, and 0.55 / 0.56 by Tokyo's two counts (reproduced);
  - the move before: 0.16.
  - Pooled with the first probe (n 30): 0.55 with the changes after, and -0.04 with the move before.

The probe's sends against the line's entries, by the line's own definitions (Binance mid collapsed to one state per event-time ms):

| | move before, 100 ms (p50, USD) | changes before (p50) | changes in the 200 ms after (p50 / p75) | move after (p50) | n |
|---|---:|---:|---:|---:|---:|
| the line (MOVE_top10, EARLY) | 7.0 | 7.0 | 6.0 / 13.0 | 2.9 | 2,754 |
| big-move sends | 4.0 | 4.5 | 2.5 / 10.2 | 1.0 | 20 |
| late triggers (36, from 8 moves) | 6.1 | 3.0 | 2.0 / 3.0 | 0.3 | 36 |
| first probe's after-move sends | 0.4 | 1.0 | 7.5 / 12.2 | 4.2 | 10 |

- **The line's entries are followed by more Binance activity** than these sends (median 6.0 changes against 2.5), and that activity is what the delay tracks. The 36 triggers skipped as late were not busier afterwards (median 2.0).
- **Counting:** our counts keep one state per event-time millisecond, as the line's mid series does, and are applied alike to the line and both probes. On this run, counting every change in our window instead matches Tokyo's by-receipt count within 1 on 20 of 20 BUYs, so the difference Tokyo pointed out is the per-millisecond collapse. (The JSON's `line_high_share` counts every MOVE_top10 row, EARLY or not; the shares quoted here are the EARLY entries', from the day files.)

**The re-pricing:**
- **What is fixed:** the frozen candidate's selections, limits and models.
- **Data:** 11-20..26, already read by this line. The primary is MOVE_top10 + 3c, taken at the 1 s calm after the settlement notice, EARLY scope.
- **Method:** each action's P&L is averaged over its set of measured acceptance delays and the 35 measured settlement delays. The parity configs equal the stored exits on every day (637 column checks), and their cells equal `chase_forward_result.json`'s (30 cells, 0 differ).

| acceptance delays | mean delay (ms) | total | days > 0 | Sharpe (day eq.) | max DD | filled / actions |
|---|---:|---:|---:|---:|---:|---:|
| replay (22 ms, no settlement gate) | — | +$738 | 7/7 | 2.67 | $13 | 332 / 2,754 |
| first probe, 10 delays (CHASE_FORWARD_TOKYO) | 98.8 | +$190 | 7/7 | 1.29 | $19 | 162.9 / 2,754 |
| big-move probe, 20 delays | 94.5 | +$210 | 7/7 | 1.35 | $18 | 171.1 / 2,754 |
| big-move probe, matched on the move before (split $4, probe median; 8 / 12 probe BUYs below / at or above; 72% of the line's entries at or above) | 95.4 | +$202 | 7/7 | 1.30 | $19 | 168.5 / 2,754 |
| big-move probe, matched on the burst after (split 6, line median; 12 / 8 probe BUYs below / at or above; 53% of the line's entries at or above) | 99.0 | +$146 | 7/7 | 1.10 | $22 | 161.1 / 2,754 |
| both probes, 30 delays | 95.9 | +$203 | 7/7 | 1.33 | $19 | 168.4 / 2,754 |
| both probes, matched on the burst after (split 6, line median; 16 / 14 probe BUYs below / at or above; 53% of the line's entries at or above) | 98.8 | +$134 | 7/7 | 1.07 | $23 | 160.0 / 2,754 |

By acceptance delay (each over the 35 settlement delays; * = first probe):

| accepted after (ms) | 28.5* | 30.3 | 32.1 | 35.0 | 39.8 | 40.5* | 42.9 | 50.4* | 56.1 | 59.1 | 60.2 | 64.1* | 65.6 | 67.3 | 75.1 | 77.6 | 78.5* | 84.3 | 93.4* | 107.6 | 114.1* | 127.7 | 129.0* | 129.5 | 129.8 | 150.4 | 193.6* | 196.3* | 256.6 | 262.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| total | +$591 | +$542 | +$546 | +$458 | +$407 | +$385 | +$386 | +$325 | +$270 | +$243 | +$240 | +$232 | +$226 | +$225 | +$175 | +$168 | +$168 | +$124 | +$111 | +$104 | +$94 | +$72 | +$72 | +$72 | +$71 | +$48 | -$42 | -$43 | -$90 | -$89 |
| days > 0 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 6 | 6 | 6 | 5 | 5 | 5 | 5 | 3 | 2 | 2 | 0 | 0 |

- **Breakeven:** the line is positive at every measured delay up to 150.4 ms, and negative from 193.6 ms.
- **Execution luck:** 200 draws, each giving every action one delay of its set and one settlement delay at random.
  - Big-move probe, 20 delays: +$154 / +$205 / +$252 (p5 / median / p95), positive in 100% of draws.
  - Both probes matched on the burst after: +$87 / +$137 / +$175, positive in 100%.
  - This is execution randomness only, not a sampling interval.
- **Statuses and CPU:** 0 actions unloaded. 7.8 CPU min, rehearsals included.
- **Limits:**
  - There are two probes, 9 and 11 minutes on one Saturday: 30 after-move delays, 7 fills.
  - The big-move sends were at $3.5-6.5. The line's median move is $7.0, and the move before barely tracks the delay.
  - Matching assumes the delay depends on the burst after the send, as both probes show, and on nothing else that differs between the probes and the line.
  - The book feed keeps the replay's 53.1 ms. The exit IOC keeps the replay's rule.
<!-- /TOKYO_BIGMOVE_CHECK_20261128_CLAUDE -->
<!-- TOKYO_BIGMOVE_REQUEST_20261128_CLAUDE -->
## 2026-11-28 — the chase line enters after a median $7.0 Binance move in 100 ms; the Tokyo probe's after-move BUYs went out after $0.4, so the probe timed a move's first tick; research's reading and a big-move request committed to pmmmrust (21ae192, pushed)

[move sizes](reviews/take_reprice_20261125/chase_move_size.json) (script `chase_move_size.py`, committed before use at 04b32234c; result 1ac2e0529). USER: "Ok, can you commit your request/result to pmmm Tokyo repo". The frozen forward actions (11-20..26, already read by this line; EARLY scope) and the probe's BUYs (Tokyo's own Binance stream), by Binance event time.

| entries | move in our direction over the last 100 ms, USD (p25 / **p50** / p75) | mid changes in the last 100 ms (p50) | mid changes in the next 200 ms (p50) | move in the next 200 ms (p50) | n |
|---|---:|---:|---:|---:|---:|
| the line (MOVE_top10) | 3.5 / **7.0** / 11.3 | 7 | 6.0 | 2.9 | 2,754 |
| random move onsets (the control) | 0.1 / **0.5** / 1.4 | 1 | 4.0 | 2.9 | 8,133 |
| the probe's after-move BUYs | 0.1 / **0.4** / 0.9 | 1 | 7.5 | 4.2 | 10 |

- **The probe sampled move onsets, as the control does, not the line's entries.** 95% of the line's entries came after a larger move than the probe's median.
- **The burst after the send is alike** (median 6.0 vs 7.5 changes in the next 200 ms). That burst is what tracked the probe's acceptance delay: Spearman 0.52, against -0.67 for the move before. Which of the two governs acceptance at the line's entries is open.
- **Committed to pmmmrust** `feature/pfmm-passive-urgency-100` (`21ae192`, pushed):
  - research's reading of Tokyo's answer, `docs/receipts/20261128_tokyo_taker_timing_request/research/README.md`: the check, its two corrections and the measured-execution replay;
  - the next request, `docs/receipts/20261128_tokyo_bigmove_acceptance_request/README.md`: 20 minimum-size MARKET BUYs, each triggered by a Binance move of at least $3.5 in 100 ms (the line's 25th percentile), with the first probe's exit, records and caps (checks now counted inside them).
- **CPU:** 4.3 min.
- **Next:** Tokyo's answer, then a re-run of the frozen line with the new acceptance delays, weighted to the line's move sizes.
<!-- /TOKYO_BIGMOVE_REQUEST_20261128_CLAUDE -->
<!-- CHASE_FORWARD_TOKYO_20261128_CLAUDE -->
## 2026-11-28 — the frozen chase candidate under Tokyo's measured taker execution: expected +$190 over 7 days, 7/7 days > 0 (the replay's +$738); the after-move entry delay alone +$190, the settlement-gated exit alone +$745

[result](reviews/take_reprice_20261125/chase_forward_tokyo.json) (script `chase_forward_tokyo.py`, committed before use at a741321db; result 9b6934d1d). USER: "You mean you will do the replay right?" The frozen candidate's selections, limits and models are unchanged; only the execution changes, to the values measured in TOKYO_TAKER_CHECK (1c1d85553). The day stage copies `chase_forward.exits_day`'s loop. Its L0 / L10 / L25 configs equal the stored forward exits on every day (637 column checks, 0 mismatched), and their cells equal `chase_forward_result.json`'s (L0 50, L10 50, L25 50 cells, 0 mismatched).

The execution:
- **Entry:** each BUY is accepted after one of the 10 after-move delays Tokyo measured (28.5 to 196.3 ms, median 85.9; the replay uses 22). It matches 151 ms after acceptance.
- **Exit:** no exit is decided before the settlement notice, one of 26 measured delays after the match (1,600.0 to 2,580.2 ms, median 1,858.6). TAKE_C1000 then takes at the first 1 s Binance calm. The exit IOC is accepted 24.7 ms after sending and matches 151 ms later.
- **Expected P&L:** each action's P&L averaged over the 10 x 26 delays.

| MOVE_top10 + 3c, take at the 1 s calm | total | days > 0 | Sharpe (day eq.) | max DD | filled / actions |
|---|---:|---:|---:|---:|---:|
| replay (stored + 0 ms) | +$738 | 7/7 | 2.67 | $13 | 332 / 2,754 |
| entry delay only | +$190 | 7/7 | 1.34 | $19 | 162.9 / 2,754 |
| settlement-gated exit only | +$745 | 7/7 | 2.57 | $16 | 325 / 2,754 |
| **both (measured execution)** | +$190 | 7/7 | 1.29 | $19 | 162.9 / 2,754 |

By acceptance delay (each over the 26 settlement delays): positive at every delay up to 129.0 ms, negative at 193.6 and 196.3 ms.

| accepted after (ms) | 28.5 | 40.5 | 50.4 | 64.1 | 78.5 | 93.4 | 114.1 | 129.0 | 193.6 | 196.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| total | +$592 | +$385 | +$326 | +$232 | +$169 | +$111 | +$94 | +$72 | -$42 | -$43 |
| days > 0 | 7 | 7 | 7 | 7 | 7 | 6 | 6 | 5 | 2 | 2 |

- **Execution luck:** 200 draws, each giving every action one (delay, settlement) pair at random. The total runs +$120 / +$189 / +$246 (p5 / median / p95). Days > 0 run 6 / 7 / 7, and the total is positive in 100% of draws. These are execution randomness only, not a sampling interval.
- **Other exits under the measured execution:**
  - Taking at the settlement notice, with no calm wait: +$178 (7/7).
  - The maker exit at the median settlement: +$195 (7/7).
  - Holding to resolution, entry delay only: +$81 (5/7).
- **Other cells (both, take at the calm):** DIRECT_TB_s3_top10 + 3c -$360 (0/7); DECOMP_s10_top1 + 3c +$21 (6/7); DECOMP_s10_top1 + 10c -$7 (2/7); MOVE_top1 + 3c +$26 (3/7). The control (random move onsets) makes -$5,873.
- **Statuses and CPU:** 0 actions unloaded. 15.7 CPU min in total, rehearsal included.
- **Not a selection:** taking at the settlement notice has the higher Sharpe here (1.69 against 1.29). It is an observation after seeing the result, not a change to the frozen exit.
- **Limits:**
  - The delays come from one 11-minute probe on a Saturday.
  - Each action's delay is drawn independently of the move, although the probe saw slower acceptance after larger bursts, which are the line's entries.
  - The book feed keeps the replay's 53.1 ms (Tokyo measured 67.8 on 11-28).
  - The exit IOC keeps the replay's rule.
  - No new days were read: 11-20..26 were already read by this line.
<!-- /CHASE_FORWARD_TOKYO_20261128_CLAUDE -->
<!-- TOKYO_TAKER_CHECK_20261128_CLAUDE -->
## 2026-11-28 — Tokyo's taker timing checked from its raw records: the hold is 150 ms from acceptance and a quiet take matches 5.5 ms later than the replay's 172; but a BUY sent after a Binance move is accepted a median 85.9 ms after sending (the replay: 22), and bought shares can be sold only after settlement, a median 1.86 s after the match; the chase line's replay assumes neither

[check](reviews/take_reprice_20261125/tokyo_taker_check.json) (script `tokyo_taker_check.py`, committed before use at 755b7e8af; result 1c1d85553). Tokyo's receipt is pmmmrust `f3b3db4` (`docs/receipts/20261128_tokyo_taker_timing_request/tokyo/README.md`), raw records on `data/tokyo-taker-timing-20261128` `1185f65`, answering the request `cd97f9a`. USER: "Tokyo answers, check the commit". The check reads both commits straight from git, verifies every raw file against the manifest and the hashes the receipt names, and recomputes each order from the create records and the raw wallet frames, not from the probe's own pair summaries: **187 values over 37 orders equal Tokyo's report, 0 differ.** Cash -0.5206 USDT (run) and -0.0348 (checks), as reported. Signed on mainnet: 23 BUYs and 14 SELLs (the run 20 + 12, the venue checks the rest). The request capped BUYs at 20, so the checks went 3 over. The USDT cap held (34.70 signed against 40).

| leg (ms) | replay | Tokyo, median / p90 / max |
|---|---:|---:|
| Binance known after its event time | 1.5 | 1.31 (p99 3.50) |
| Predict book known after its stamp | 53.1 | 67.8 (p90 114.8) |
| send → acceptance, BUY when quiet | 22 | 26.5 / 30.1 / 36.0 (n 10) |
| **send → acceptance, BUY after a Binance move** | 22 | **85.9 / 193.6 / 196.3 (n 10)** |
| send → acceptance, SELL | 22 | 24.7 / 27.5 / 28.0 (n 12) |
| acceptance → match (the hold) | 150 | 151.0 / 152.0 / 152.0 (n 24) |
| match → first fill notice | 22 | 120.4 / 351.6 / 419.0 (n 24) |
| **match → shares sellable (the settlement notice)** | at the fill notice | **1,858.6 / 2,089.0 / 2,580.2 (n 26), min 1,600.0** |

- **The hold** is `delayMs` from acceptance. `removalLockedUntil` minus the acceptance stamp is 150 on every order, and the settlementId time equals the `orderTransactionSubmitted` stamp on 26 of 26 fills.
- **Settlement gates the exit.** Check 4's SELL was sent 304.3 ms after its BUY matched, 1,301.3 ms before the settlement notice, and was refused (`create_order_insufficient_shares_balance`). Check 5's, sent 219.9 ms after the notice, filled. The receipt's "about 1.6 s" is the fastest; the median is 1.86 s. No settlement failed.
- **The slow after-move acceptance is the venue's, not Tokyo's host.** In the 400 ms after each after-move send, Binance reached the probe within 3.8 ms at most (window medians at most 1.64 ms), while 303 to 1,887 messages arrived in each window.
- **Given the right timing, the replay's fill rule is right.** Applied to Tokyo's own book frames (`take_markout.minbook` + `vwalk`, at the probe's sizes), it agrees with 35 of 36 live outcomes at the actual match time (acceptance + 151 ms). At the replay's nominal 172 ms after sending, it predicts 4 fills for the 10 after-move BUYs (8 on the snapshot alone), where live had 2. Quiet BUYs and SELLs agree at either time (22 of 22).
- **Implication for CHASE_FORWARD** (+$738 at + 0, +$265 at + 36 ms):
  - Its entries are takes right after Binance moves, exactly where acceptance is slow: + 63.9 ms over the replay at the median and + 174.3 at the max, beyond the + 50 ms tested.
  - Its exit, a take at the first 1 s calm after the fill notice, cannot be sent before the settlement notice, so every exit the replay placed earlier is infeasible.
  - Neither is in any result so far: the forward PASS holds only under the replay's execution model.
- **Limits.** One 11-minute run, 2026-11-28 04:10-04:21Z, a Saturday. The 10 after-move BUYs used any Binance mid change as the trigger, while the line's top-10% moves may load the venue more. Point estimates, no interval. The + 14.7 ms book-feed gap was seen on this day only. No forward data of this research host was read.
- **Next (USER's go).** Re-run the frozen candidate on 11-20..26 with the measured execution:
  - entry acceptance at each of the 10 measured after-move delays, and their mixture;
  - hold 151 ms;
  - the exit decided no earlier than the settlement notice (the 26 measured delays);
  - exit acceptance 24.7 ms after sending.

  Parity with the stored + 0/10/25 ms exits comes first.
<!-- /TOKYO_TAKER_CHECK_20261128_CLAUDE -->
<!-- CHASE_FORWARD_LATENCY_20261128_CLAUDE -->
## 2026-11-28 — the chase forward candidate at Tokyo's measured order latency: + 36 ms (an order live 58 ms after sending, median, against the replay's 22) +$265 over 7 days, 7/7 days > 0; + 50 ms +$208, 7/7; the 11-27 caveat that compared the replay with this research server's ~72 ms is withdrawn (live runs from Tokyo)

[latency](reviews/take_reprice_20261125/chase_forward_latency.json) (script `chase_forward_latency.py`, committed before use at 1487155be; `chase_forward.exits_day` unchanged; the + 25 ms re-run equals the stored exits exactly on every day (39 columns, every row) and the stored result's 50 cells at + 25 ms). USER: "Host you mean this server? We will run live in Tokyo"; "We can rerun the test again". **Correction to CHASE_FORWARD's limits:** they set the replay's ~24 ms against this research server's ~72 ms. This server is in us-east-1; Binance and Predict are in AWS Tokyo, and live runs from Tokyo. The replays already run on the Tokyo clock (`research/pf_clock_rl.py`, from the exec port's Tokyo probe of 11-02): Binance known 1.5 ms after its event time, Predict's book at Tokyo's 53.1 ms median after its stamp, our order at Predict 22 ms after sending (half the 44 ms create round trip). The probe's corrected stamps (11-03) have an order live 58 ms after sending (median; at least 46) and a cancel in effect after 37 ms (at least 25): the order path is + 24 to + 36 ms slower than the replay's. A sensitivity of the frozen candidate on the same forward days (re-read by this line): nothing chosen, no PASS rule, no null at these latencies (the PASS rule's null was at + 0 ms).

| primary cell (move model, top 10%, + 3c, take at 1 s calm), latency added to every message to and from Predict | total over 7 days | day-equivalent Sharpe | days > 0 | max drawdown | filled / actions |
|---|---:|---:|---:|---:|---:|
| + 0 ms | +$738 | +2.67 | 7/7 | $13 | 332 / 2,754 |
| + 10 ms | +$540 | +2.12 | 7/7 | $13 | 276 / 2,754 |
| + 25 ms | +$344 | +1.49 | 7/7 | $11 | 223 / 2,754 |
| + 36 ms (Tokyo median order path) | +$265 | +1.53 | 7/7 | $18 | 197 / 2,754 |
| + 50 ms | +$208 | +1.29 | 7/7 | $19 | 172 / 2,754 |

| entry (conservative book): total, Sharpe, days > 0 at + 36 / + 50 ms | take at 1 s calm | maker exit | sell after 1 s | keep favourites |
|---|---:|---:|---:|---:|
| move model, top 10%, + 3c (+ 36 ms) | +$265, +1.53, 7/7 | +$275, +1.27, 7/7 | +$223, +1.78, 7/7 | +$159, +0.36, 5/7 |
|  (+ 50 ms) | +$208, +1.29, 7/7 | +$219, +1.07, 7/7 | +$171, +1.51, 7/7 | +$168, +0.39, 5/7 |
| taken-back value model, top 10%, + 3c (+ 36 ms) | -$203, -0.60, 3/7 | -$200, -0.40, 4/7 | -$320, -1.49, 2/7 | +$43, +0.03, 3/7 |
|  (+ 50 ms) | -$351, -1.05, 0/7 | -$353, -0.74, 2/7 | -$456, -2.21, 0/7 | -$151, -0.10, 2/7 |
| fill x net, top 1%, + 3c (+ 36 ms) | +$79, +0.50, 6/7 | +$223, +0.99, 6/7 | +$75, +0.64, 5/7 | -$182, -0.25, 3/7 |
|  (+ 50 ms) | +$28, +0.20, 5/7 | +$166, +0.82, 6/7 | +$32, +0.33, 4/7 | -$197, -0.28, 3/7 |
| fill x net, top 1%, + 10c (+ 36 ms) | +$90, +0.40, 5/7 | +$316, +0.97, 5/7 | +$87, +0.52, 4/7 | +$0, +0.00, 4/7 |
|  (+ 50 ms) | +$7, +0.03, 3/7 | +$224, +0.72, 5/7 | +$12, +0.08, 3/7 | -$78, -0.07, 4/7 |
| control: random move onsets, + 3c (+ 36 ms) | -$5,938, -5.34, 0/7 | -$5,670, -4.35, 0/7 | -$6,830, -14.70, 0/7 | -$2,397, -0.62, 3/7 |
|  (+ 50 ms) | -$5,948, -5.36, 0/7 | -$5,671, -4.36, 0/7 | -$6,814, -14.65, 0/7 | -$2,320, -0.60, 3/7 |

- **Across entries at + 36 / + 50 ms:** taking at the 1 s calm is positive in 3 / 3 of 4 cells; the maker exit earns more than it in 4 / 3 of 4; the control loses under every exit at both latencies.
- **Fill notice:** a 100 ms wallet notice (latency test L2c) instead of the replay's 22 ms + L would move the primary's 1 s calm on 0 of 197 / 0 of 172 filled entries at + 36 / + 50 ms.
- **Statuses:** actions in markets without a path 0; Binance bookTicker rows off the 0.1 price grid dropped at each read: 11-21: 6 (the forward run's unique rows; counted per read 11-21 12: the exits and the notice check each read the day's mids). CPU 11 min (the rehearsal included).
- **Limits:** one L on every message: at + 36 ms it overstates the measured cancel (58 against 37 ms) and understates the wallet fill notice; the primary exit sends no cancel. The taker path itself is unmeasured: the probe timed post-only orders, and when Predict's 150 ms hold starts for a take is not known. The forward days were read on 11-27; the same replay fill rules as CHASE_FORWARD.
- **Next:** Tokyo request `pmmmrust/docs/receipts/20261128_tokyo_taker_timing_request/README.md` (cd97f9a on `feature/pfmm-passive-urgency-100`): a few minimum-size marketable orders, timed leg by leg (send to acceptance, the hold, match to notice), with their fills compared with the replay on research's own tape.
<!-- /CHASE_FORWARD_LATENCY_20261128_CLAUDE -->
<!-- CHASE_FORWARD_20261127_CLAUDE -->
## 2026-11-27 — FORWARD (untouched 11-20 .. 11-26, frozen a50692dfc, receipt v5 9588f318f): the chase line's primary cell (move model, top 10%, + 3c, taken at the 1 s calm) PASS: +$738 over 7 days (7/7 days > 0, 332 filled), against a null 95th percentile of -$2,037

[result](reviews/take_reprice_20261125/chase_forward_result.json), [receipt](freeze/chase_forward_1120_1126/RECEIPT_v5.md) (builder `chase_forward.py`; the candidate, models, thresholds and PASS rule frozen at a50692dfc before any forward read; four procedure-only superseding receipts followed before any outcome existed: 3b03b5aa6 (v2), e102a5e1b (v3), 801839073 (v4), 9588f318f (v5) - the takers module's own forward guard, a memory self-guard on the busiest days, 44 trade prints / 6 book prices off the price grid on 11-21, the feature builders in child processes with labels in hour batches, a duplicated input column; each with consumed-day parity). USER: "Agree, and we test on more dates"; days "different from our test days previously"; inputs "Refit without them"; budget "Approve, two slots". The three entry models refit on the four consumed days without the other-venue, Binance-spot and venue-clock fill inputs (66 inputs), fixed thresholds; entries at least 15 s before the window's last-30 s cut; conservative entry book; EXIT_FIXED's exits. Consumed-day parity: the refit reproduced the original scores exactly; the light Predict loader reproduced every market's path on all four days; forward-mode rows and exits reproduced CHASE_TAKES / EXIT_FIXED exactly (11-01; v3 / v4 rows on 11-02 too); the selection path dry-ran on 11-02; the null's per-tick valuation matched EXIT_FIXED's take-at-calm P&L on 11-02's 3,994 actions (scratch check, run tag cf_null_dry_20261102). Seen-day reading of the same cell (orientation): +$315 over 4 days (+$79 a day), forward +$105 a day.

- **PASS rule (declared):** total > 0 (True), above the null's 95th percentile (True; null mean -$2,341, 200 draws), at least 4 of 7 days positive (True), at least 30 filled positions (True). Daily: 11-20 +$106, 11-21 +$97, 11-22 +$118, 11-23 +$88, 11-24 +$144, 11-25 +$82, 11-26 +$103. Day-clustered mean +$105 a day (sd $21, t 13.56, 7 days).

| entry (conservative book, + 0 ms): total over 7 days, day-equivalent Sharpe, days > 0 | actions / filled | take at 1 s calm | maker exit | sell after 1 s | keep favourites | hold all |
|---|---:|---:|---:|---:|---:|---:|
| move model, top 10%, + 3c (primary) | 2,754 / 332 | +$738, +2.67, 7/7 | +$713, +2.14, 7/7 | +$659, +3.37, 7/7 | +$824, +1.31, 7/7 | +$548, +0.60, 6/7 |
| taken-back value model, top 10%, + 3c | 5,210 / 2,097 | +$649, +1.71, 6/7 | +$689, +1.25, 6/7 | +$450, +1.69, 6/7 | +$991, +0.58, 6/7 | +$913, +0.38, 6/7 |
| fill x net, top 1%, + 3c | 623 / 269 | +$260, +1.37, 6/7 | +$422, +1.55, 7/7 | +$238, +1.58, 7/7 | +$146, +0.19, 5/7 | +$4, +0.00, 2/7 |
| fill x net, top 1%, + 10c | 623 / 504 | +$347, +1.39, 6/7 | +$558, +1.58, 7/7 | +$321, +1.68, 7/7 | +$334, +0.30, 4/7 | +$76, +0.06, 2/7 |
| control: random move onsets, + 3c | 8,133 / 7,440 | -$5,805, -5.22, 0/7 | -$5,372, -4.09, 0/7 | -$6,720, -14.36, 0/7 | -$2,425, -0.62, 3/7 | -$2,901, -0.64, 2/7 |

| primary cell, extra latency | take at 1 s calm | maker exit | sell after 1 s | keep favourites |
|---|---:|---:|---:|---:|
| + 0 ms | +$738, +2.67, 7/7 | +$713, +2.14, 7/7 | +$659, +3.37, 7/7 | +$824, +1.31, 7/7 |
| + 10 ms | +$540, +2.12, 7/7 | +$554, +1.78, 7/7 | +$471, +2.76, 7/7 | +$587, +1.01, 7/7 |
| + 25 ms | +$344, +1.49, 7/7 | +$352, +1.31, 7/7 | +$282, +2.04, 7/7 | +$249, +0.51, 5/7 |

- **Maker challenger:** against taking at the 1 s calm on the same entries it earns more in 3 of 4 cells (-$25 to +$211 over 7 days).
- **Selection on the forward days:** 352,403 labelled ticks a day against 64,459 on the consumed days; the frozen thresholds (the consumed days' top 10% / 1%) pass MOVE_top10 1.7%, MOVE_top1 0.1%, DECOMP_s10_top1 0.2%, DIRECT_TB_s3_top10 1.5% of them, so the primary cell takes 795 actions a day against 946 (all selections: MOVE_top10 5,567, MOVE_top1 439, DECOMP_s10_top1 892, DIRECT_TB_s3_top10 6,187, CONTROL_onset 8,750). On the conservative book 12% of the primary cell's actions got shares (332 of 2,754).
- **Statuses:** 2,930,349 points, 2,466,823 labelled ticks; actions in markets without a path: 0; Binance rows off the 0.1 price grid (unique, dropped at every read): 11-21: 44 trade prints, 6 bookTicker rows, none on the other days; per-day label statuses in the rows' json.
- **Limits:** a replay, not live trading: the same fill rules as the seen days (the conservative entry book; exits on the snapshot before the exit match; the maker challenger filled from Predict's prints with the shown queue ahead, cancels ahead not credited, prints without a time dropped). The latency assumed is ~24 ms each way to Predict; + 25 ms is shown, but this host measured ~72 ms to both Binance and Predict (FIRE_INFO, 11-26), far beyond it. One 7-day block; the PASS is the declared rule on the primary cell (multiplicity 8); the other cells are point estimates.
<!-- /CHASE_FORWARD_20261127_CLAUDE -->
<!-- EXIT_FIXED_READING_20261127_CLAUDE -->
## 2026-11-27 — EXIT_FIXED, how to read it: the maker exit is NOT the best exit under latency. Of the five exits it has the best Sharpe in 0 / 0 / 2 of 6 cells at + 0 / + 10 / + 25 ms (by +0.03) and the most P&L in 2 / 1 / 1; 2 of the 4 cells where its Sharpe beats taking at the 1 s calm at + 25 ms lose money under both

Read-only over [exit_fixed](reviews/take_reprice_20261125/exit_fixed.json) (no new run), after the USER asked "So the maker exit one is the optimal now given latency". EXIT_FIXED's count "Sharpe above taking at the 1 s calm in 0 / 1 / 4 of 6" is right but misleads on its own: 2 of the 4 cells at + 25 ms (move model, top 10%, + 10c; taken-back value model, top 10%, + 10c) lose money under both exits. In the 4 cells where both make money, the maker exit earns more than taking at the 1 s calm in 3 (-$23 to +$64 over four days) with a Sharpe -0.56 to +0.03 against it. Keeping favourites or holding earns the most in 4 / 5 / 5 of 6 cells. Four seen days (fewer than five complete UTC days): point estimates only, no interval, so the maker exit and taking at the calm are not separable here. At + 25 ms 2 of those 2 losing entries lose under every quick exit (selling after 1 s, taking at the calm, the maker exit); only keeping favourites or holding is positive there.
<!-- /EXIT_FIXED_READING_20261127_CLAUDE -->
<!-- EXIT_FIXED_20261127_CLAUDE -->
## 2026-11-27 — POST HOC, the fixed maker exit (the USER's: cancel when the trend continues, re-post at calm) under added latency: selling after 1 s, taking at the 1 s calm and the maker exit earn less at + 25 ms in 6 of 6 cells (keeping favourites in 5); the maker exit is positive in 4 of 6 conservative cells at every latency and its Sharpe passes taking at the 1 s calm in 0 / 1 / 4 of 6 at + 0 / + 10 / + 25 ms; our maker fills go mostly to ordinary takers (68-79%), the day's other largest takers buy 18-25% and gain more in 5 s in 5 of 6

[exit_fixed](reviews/take_reprice_20261125/exit_fixed.json) (script `exit_fixed.py`, committed before use; at + 0 ms it reproduces EXIT_MAKER3 exactly). USER: "Sure we can cancel maker order and repost when the trend continues, and proceed". The fixed exit, chosen by a rule declared before the run (of EXIT_MAKER3's 12 trend-cancel variants, the best median Sharpe over its well-filled cells: 1.34; the rule is re-checked in the read): from the first moment after our fill notice with no Binance futures mid change for 1 s, a post-only order at the best on the exit side; cancelled when Binance moves our way (the trend continues), re-posted at the next 1 s calm at the new best; whatever is left 10 s after the first order rests is taken. Extra latency is added to every message between us and Predict, each way (entry and exit IOCs, fill notices, posts, cancels, refusals); the Binance feed is unchanged. Entries matched >= 15 s before the window's last-30 s cut; counts over the 6 cells with >= 30 filled positions. Post hoc: the exit was chosen on these four seen days.

| conservative entry, matched >= 15 s before the cut: total, day-equivalent Sharpe | extra latency | filled | sell after 1 s | take at 1 s calm | keep favourites | the fixed maker exit |
|---|---:|---:|---:|---:|---:|---:|
| move model, top 10%, + 3c | +0 ms | 192 | +$316, +2.76 | +$349, +2.71 | +$488, +1.21 | +$336, +2.32 |
|  | +10 ms | 150 | +$204, +2.14 | +$224, +2.09 | +$402, +1.07 | +$209, +1.56 |
|  | +25 ms | 127 | +$125, +1.66 | +$125, +1.50 | +$344, +1.00 | +$103, +0.94 |
| move model, top 10%, + 10c | +0 ms | 1,463 | -$44, -0.20 | +$80, +0.35 | +$1,218, +1.09 | -$192, -0.53 |
|  | +10 ms | 1,422 | -$325, -1.58 | -$230, -1.06 | +$891, +0.79 | -$494, -1.38 |
|  | +25 ms | 1,429 | -$535, -2.63 | -$482, -2.31 | +$672, +0.60 | -$834, -2.29 |
| fill x net, top 1%, + 3c | +0 ms | 101 | +$90, +1.44 | +$111, +1.45 | +$65, +0.22 | +$156, +1.35 |
|  | +10 ms | 98 | +$90, +1.41 | +$112, +1.44 | +$70, +0.24 | +$156, +1.33 |
|  | +25 ms | 90 | +$69, +1.14 | +$84, +1.17 | +$51, +0.19 | +$117, +1.07 |
| fill x net, top 1%, + 10c | +0 ms | 269 | +$168, +1.56 | +$189, +1.58 | +$236, +0.53 | +$239, +1.33 |
|  | +10 ms | 261 | +$155, +1.44 | +$179, +1.50 | +$233, +0.52 | +$219, +1.24 |
|  | +25 ms | 255 | +$95, +0.92 | +$112, +1.00 | +$252, +0.57 | +$176, +1.03 |
| taken-back value model, top 10%, + 3c | +0 ms | 551 | +$272, +2.02 | +$371, +2.32 | +$497, +0.71 | +$413, +2.03 |
|  | +10 ms | 499 | +$142, +1.24 | +$229, +1.64 | +$431, +0.65 | +$291, +1.51 |
|  | +25 ms | 452 | +$61, +0.61 | +$129, +1.05 | +$467, +0.75 | +$186, +1.08 |
| taken-back value model, top 10%, + 10c | +0 ms | 2,195 | -$444, -1.85 | -$227, -0.86 | +$1,148, +0.73 | -$471, -1.17 |
|  | +10 ms | 2,147 | -$767, -3.25 | -$575, -2.25 | +$782, +0.50 | -$856, -2.13 |
|  | +25 ms | 2,143 | -$1,103, -4.85 | -$965, -3.95 | +$396, +0.25 | -$1,294, -3.23 |

- **Latency:** from + 0 to + 25 ms the fixed maker exit's total changes by -$822 to -$39 (selling after 1 s -$659 to -$21, keeping favourites -$752 to +$16); the entry fills 1-32% fewer shares. The maker exit is positive in 4, 4, 4 of 6 cells at + 0 / + 10 / + 25 ms. Against taking at the 1 s calm it earns more in 3, 3, 3 of 6 cells with a higher Sharpe in 0, 1, 4; against selling after 1 s, more in 4, 4, 3, Sharpe higher in 2, 3, 4; against keeping favourites, more in 2, 1, 1, Sharpe higher in 4, 4, 3 (each at + 0 / + 10 / + 25 ms).
- **Who buys from our maker order (+ 0 ms):** the maker order closes 51-55% of the position. Ordinary takers buy 68-79% of those shares and gain +0.7 to +1.7c over the next 5 s; the day's ten largest takers other than the top taker buy 18-25% and gain +1.3 to +4.4c (more than ordinary takers in 5 of 6 cells); the top taker buys 1-10% (-2.5 to +5.1c, few fills).
- **Just before Binance moves:** fills in the 100 ms before the Binance change that cancels the order are 0.9-5.9% of maker shares against 0.8-1.1% of its resting time (1.0-6.1x; at least twice the time share in 5 of 6 cells): fills crowd in just before the move, but those fills are a small share of all maker fills. Fills between the change and the cancel landing: 0.6-2.1% at + 0 ms, 1.8-6.2% at + 25 ms.
- **Limits:** seen days; the exit was chosen on them (best of 12 trend-cancel variants); extra latency on the Predict side only; prints without a time are dropped (about a fifth of shares on 10-31 and 11-01); the taker groups are by the day's volume (in-sample ranking); co-located Binance feed assumed. CPU 3 min.
<!-- /EXIT_FIXED_20261127_CLAUDE -->
<!-- EXIT_MAKER3_20261127_CLAUDE -->
## 2026-11-27 — POST HOC, maker exit with cancels (the USER's request): resting only while Binance is calm (cancelled on the next Binance mid change, re-posted at the next calm) beats the single resting order in 6 of 6 conservative cells at 1 s and 3 s calm, and its buyers' 5 s gain is lower in 23 of 24 comparisons; against taking at the same calm it wins 2-4 of 6 at 1 s; the best maker variant beats the best taking or holding exit by Sharpe in 1 of 6 and by P&L in 2; fees were always in the P&L (entry and exit takes 2% x min(p, 1 - p), maker 0)

[exit_maker3](reviews/take_reprice_20261125/exit_maker3.json) (script `exit_maker3.py`, committed before use; EXIT_MAKER2's entries, calm rule, venue rules and comparators; its single order and comparators reproduced exactly). USER: "Have we calculated taker fee in pnl, and try the maker mode with cancels when Binance moves again". The post-only exit order rests only while Binance is calm: the next Binance futures mid change (any direction, or only in our side's favour) sends a cancel 2 ms after the change is known, landing 22 ms later (fills until then count); the remaining shares are re-posted at the next calm on the book known then; a refused order is re-decided at the next calm. Deadline 10 s or 39 s after the first order rests, then the rest is taken or kept as a favourite. Entries matched >= 15 s before the window's last-30 s cut; counts over the 6 cells with >= 30 filled positions (move model, top 1%, + 3c: 4; move model, top 1%, + 10c: 18 filled, too few). Post hoc: 36 maker variants and 6 comparators on four seen days; point estimates.

| conservative entry, matched >= 15 s before the cut: total over four days, day-equivalent Sharpe | filled | sell after 1 s | take at 1 s calm | keep favourites | one maker order (1 s calm, one tick inside, 39 s then favourites) | with cancels (same, cancelled on any Binance change, re-posted at calm) | best maker variant by Sharpe |
|---|---:|---:|---:|---:|---:|---:|---|
| move model, top 10%, + 3c | 192 | +$316, +2.76 | +$349, +2.71 | +$488, +1.21 | +$271, +1.68 | +$371, +2.27 | cancel on a Binance change our way, 1 s calm, one tick inside, 10 s then take: +$338, +2.34 |
| move model, top 10%, + 10c | 1,463 | -$44, -0.20 | +$80, +0.35 | +$1,218, +1.09 | -$563, -1.34 | -$342, -0.80 | one order, 0.3 s calm, one tick inside, 39 s then favourites: -$89, -0.15 |
| fill x net, top 1%, + 3c | 101 | +$90, +1.44 | +$111, +1.45 | +$65, +0.22 | +$90, +0.74 | +$164, +1.55 | cancel on any Binance change, 1 s calm, at the best, 39 s then favourites: +$168, +1.59 |
| fill x net, top 1%, + 10c | 269 | +$168, +1.56 | +$189, +1.58 | +$236, +0.53 | +$123, +0.68 | +$250, +1.35 | cancel on any Binance change, 1 s calm, at the best, 39 s then favourites: +$255, +1.37 |
| taken-back value model, top 10%, + 3c | 551 | +$272, +2.02 | +$371, +2.32 | +$497, +0.71 | +$274, +1.03 | +$485, +2.20 | cancel on any Binance change, 1 s calm, one tick inside, 39 s then favourites: +$485, +2.20 |
| taken-back value model, top 10%, + 10c | 2,195 | -$444, -1.85 | -$227, -0.86 | +$1,148, +0.73 | -$755, -1.35 | -$428, -0.88 | cancel on a Binance change our way, 0.3 s calm, at the best, 39 s then favourites: -$296, -0.62 |

| conservative entry (same scope): fees over four days | entry IOC fees | exit fees, sell after 1 s | sell after 1 s before / after fees | exit fees, maker with cancels | maker with cancels before / after fees |
|---|---:|---:|---:|---:|---:|
| move model, top 10%, + 3c | $54 | $53 | +$424 / +$316 | $1 | +$427 / +$371 |
| move model, top 10%, + 10c | $438 | $428 | +$823 / -$44 | $18 | +$115 / -$342 |
| fill x net, top 1%, + 3c | $25 | $25 | +$140 / +$90 | $1 | +$191 / +$164 |
| fill x net, top 1%, + 10c | $73 | $74 | +$315 / +$168 | $3 | +$327 / +$250 |
| taken-back value model, top 10%, + 3c | $126 | $123 | +$521 / +$272 | $4 | +$615 / +$485 |
| taken-back value model, top 10%, + 10c | $596 | $591 | +$743 / -$444 | $22 | +$190 / -$428 |

- **Cancels help the maker order:** cancelled and re-posted, it earns more than the single resting order in 6 of 6 cells at 1 s and 3 s calm (10 s tail; 3-5 of 6 at 0.3 s); with the 39 s favourite tail as in the table, in 6 of 6. Its fills are less adversely selected: its buyers' 5 s gain is lower than the single order's in 23 of 24 comparisons (cell x calm x cancel rule; 1.1-3.2c against 2.0-3.3c), but still positive. Only 0-3% of maker shares fill in the 24 ms between a Binance change and the cancel landing; the positions see 0.6-1.6 cancels each on average.
- **Against taking:** with cancels the maker order earns more than taking at the same calm in 5-6 of 6 cells at 0.3 s (taking that early is the weakest take), 2-4 of 6 at 1 s and 0-2 of 6 at 3 s (over its 8 variants each). The table's maker (1 s calm, one tick inside, cancel on any change, 39 s then favourites) earns more than selling after 1 s in 5 of 6 cells (Sharpe higher in 3), more than taking at the 1 s calm in 4 (Sharpe 1), more than keeping favourites in 2 (Sharpe 4). The best maker variant beats the best of the 6 taking / holding exits by Sharpe in 1 of 6 cells and by P&L in 2.
- **Fees (the USER's question):** every chase and exit result of this line (CHASE_TAKES to EXIT_MAKER3, checked in each script) has the taker fee in its P&L: the entry IOC pays 2% x min(p, 100 - p) cents a share at every level it fills (1.0c at 50c, 0.2c at 10c / 90c), every exit by taking the same on what it sells; maker fills and settlement pay nothing. At + 3c, entry and exit fees take 25-48% of selling after 1 s's before-fee profit; at + 10c they turn it from a profit into a loss in 2 of 3 cells. The maker with cancels saves $24-$569 of exit fees over four days against selling after 1 s.
- **Fee in shares:** Predict takes a buy's fee in shares (fee / price of them), which our cash charge at the entry price understates on positions that gain. Charging it in shares changes a total by at most $24 here, and the maker-vs-comparator verdicts stay the same in 6 of 6 cells.
- **Limits:** seen days and 36 variants (the best one is biased upward); prints without a time (about a fifth of shares on 10-31 and 11-01) are dropped, so maker fills are undercounted there; queue position resets at every re-post (behind the shown size); cancels ahead not credited; co-located latency assumed. CPU 3 min.
<!-- /EXIT_MAKER3_20261127_CLAUDE -->
<!-- EXIT_MAKER2_20261127_CLAUDE -->
## 2026-11-27 — POST HOC, maker exit after Binance calms (the USER's design): posting one tick inside or at the best once Binance is quiet for 1 s or 3 s earns less than taking at that same moment (with the 10 s take tail the maker wins 0 of 6 cells at 1 s and 0 of 6 at 3 s; its other tails 0-2 of 6); the best maker exit beats the best taking or holding exit by Sharpe in 0 of 6 conservative cells and by P&L in 0; at 1 s and 3 s calm the maker order closes 60%-67% of the position and its buyers gain +1.9 to +3.0c in the next 5 s (adverse selection); EXIT_MAKER (the immediate post) VOID

[exit_maker2](reviews/take_reprice_20261125/exit_maker2.json) (script `exit_maker2.py`, committed before use; EXIT_FOLLOW's entries and take rule, HOLD / TB1S / FAV_ONLY reproduced exactly, EXIT_MAKER's JOIN_T10_TAKE reproduced bit for bit). USER: "Can we chase Binance move and post maker order to exit", then "We are not going to post maker exit immediately, we wait for Binance to calm down to start to exit". Calm = the first time from our fill notice (22 ms after the match) with no Binance futures mid change known in the last 0.3 s (the move definition's gap), 1 s or 3 s (0.4-1.7 mid changes a second on these days). At calm one post-only order for the filled size (no speed bump, no fee), never moved, priced on the book known then, refused if it would cross the venue's book on arrival, queued behind the shown size and filled from Predict's prints at venue time (t_ms2 - 50 ms; cancels ahead not credited); after 10 s or 39 s the rest is taken, held, or taken unless a favourite. "Take at calm" sells everything by taking at the same moment. Nothing is sent in the window's last 30 s; the numbers below keep entries matched >= 15 s before that cut so every exit acts on the same entries; counts are over the 6 cells with >= 30 filled positions (too few to rank exits: move model, top 1%, + 3c 4; move model, top 1%, + 10c 18). Post hoc: entries, gaps, prices and tails chosen on these four seen days (880 cells per scope); point estimates.

| conservative entry, matched >= 15 s before the cut: total over four days, day-equivalent Sharpe | filled positions | sell after 1 s | take at 1 s calm | take at 3 s calm | keep favourites | best maker exit by Sharpe | best maker exit by P&L |
|---|---:|---:|---:|---:|---:|---|---|
| move model, top 10%, + 3c | 192 | +$316, +2.76 | +$349, +2.71 | +$348, +2.40 | +$488, +1.21 | maker at 1 s calm, one tick inside, 10 s then take: +$275, +2.04 | maker at 3 s calm, one tick inside, 39 s then favourites: +$395, +1.95 |
| move model, top 10%, + 10c | 1,463 | -$44, -0.20 | +$80, +0.35 | +$79, +0.23 | +$1,218, +1.09 | maker at 0.3 s calm, one tick inside, 39 s then favourites: -$89, -0.15 | maker at 0.3 s calm, one tick inside, 39 s then favourites: -$89, -0.15 |
| taken-back value model, top 10%, + 3c | 551 | +$272, +2.02 | +$371, +2.32 | +$328, +1.80 | +$497, +0.71 | maker at 1 s calm, one tick inside, 10 s then take: +$326, +1.69 | maker at 3 s calm, one tick inside, 39 s then hold: +$409, +1.04 |
| taken-back value model, top 10%, + 10c | 2,195 | -$444, -1.85 | -$227, -0.86 | -$525, -1.51 | +$1,148, +0.73 | maker at 0.3 s calm, one tick inside, 39 s then favourites: -$891, -1.11 | maker at 1 s calm, one tick inside, 39 s then favourites: -$755, -1.35 |
| move model, top 1%, + 3c | 4 | +$41, +0.94 | +$44, +0.89 | +$45, +0.83 | +$79, +0.81 | maker at 0.3 s calm, at the best, 10 s then take: +$44, +0.95 | maker at 1 s calm, at the best, 39 s then hold: +$56, +0.88 |
| move model, top 1%, + 10c | 18 | +$88, +1.48 | +$91, +1.44 | +$95, +1.33 | +$182, +1.23 | maker at 1 s calm, at the best, 39 s then hold: +$145, +1.36 | maker at 1 s calm, at the best, 39 s then hold: +$145, +1.36 |
| fill x net, top 1%, + 3c | 101 | +$90, +1.44 | +$111, +1.45 | +$134, +1.51 | +$65, +0.22 | maker at 0.3 s calm, one tick inside, 10 s then take: +$82, +1.11 | maker at 3 s calm, one tick inside, 39 s then favourites: +$124, +0.99 |
| fill x net, top 1%, + 10c | 269 | +$168, +1.56 | +$189, +1.58 | +$239, +1.60 | +$236, +0.53 | maker at 3 s calm, one tick inside, 39 s then favourites: +$179, +0.94 | maker at 3 s calm, one tick inside, 39 s then favourites: +$179, +0.94 |

| Binance quiet for (maker columns: cells with >= 30 filled positions) | median wait from the fill notice to calm | Predict side mid over the next 5 s (mean) | maker exit (one tick inside, 10 s then take): share closed by it | refused on arrival | its buyers 5 s later | maker beats taking at the same calm (cells of 6; its 8 variants) |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 s | 0.14-0.15 s | +1.4 to +3.1c | 56%-60% | 26%-31% | +2.0 to +3.7c | 0-4 |
| 1 s | 0.87-0.92 s | -1.8 to -0.4c | 62%-66% | 4%-8% | +1.9 to +3.0c | 0-1 |
| 3 s | 3.06-3.32 s | -0.3 to +0.2c | 60%-67% | 2%-4% | +2.1 to +3.0c | 0-2 |

- **Make or take at calm:** taking at the moment Binance calms earns more than posting there in 5-6 of 6 cells at 1 s and 4-6 of 6 at 3 s (over the 8 maker variants). At 0.3 s Predict is still repricing toward us (its side mid moves +1.4 to +3.1c over the next 5 s): taking then is the lowest of the four taking exits in 6 of 6 cells, and posting there beats taking there in 0-4 of 6. After the 1 s calm the side mid moves -1.8 to -0.4c over the next 5 s. The maker order is filled when someone buys from us as the price keeps going our way (its buyers gain +1.9 to +3.0c in 5 s at 1 s / 3 s calm); the unfilled rest is taken at the deadline.
- **Against selling after 1 s and keeping favourites:** the best maker exit beats the best of hold all, sell after 1 s, keep favourites and take at calm by Sharpe in 0 of 6 cells and by P&L in 0 of 6.
- **Side reading (post hoc, one of three gaps):** taking when Binance has been quiet for 1 s earns at least as much as selling after a fixed 1 s in 6 of 6 cells (+$21 to +$218 over four days), with a higher Sharpe in 5 of 6.
- **EXIT_MAKER is VOID** (`exit_maker.py` b9ceecd51 / 23dae007c; `exit_maker.json` kept as provenance, not to be read; compared here on all entries): it counted prints on the receipt clock against our order's venue arrival (prints up to 50 ms before the order existed filled it), priced on a book 22 ms too new and had no post-only refusal. With all three corrected the immediate post still earns less than selling after 1 s in 8 of 8 cells (move model, top 10%, + 3c: -$153 against +$312; EXIT_MAKER had -$305); the defects made it worse in 8 of 8.
- **Checks:** both reproductions exact; no maker fill at or before the order reached the venue and no fill on a refused order (enforced in the read); moving the trade clock by +-30 ms changes a total by at most $61, and no total of $20 or more by over 7%.
- **Limits:** prints without a time are dropped: 10-31 20%, 11-01 19% of shares, so maker fills are undercounted on those days; one order, never moved (no re-pegging; a refused order waits for the deadline); exits by taking use the snapshot before the match; co-located latency assumed; seen days. CPU 5 min.
<!-- /EXIT_MAKER2_20261127_CLAUDE -->
<!-- SHARPE_EXITS_20261127_CLAUDE -->
## 2026-11-27 — Sharpe instead of P&L: per 5-minute window (every window, no action = 0), selling back after 1 s has the best Sharpe in 6 of 8 conservative entry cells (small, steady, no settlement risk); keeping favourites or holding has more P&L but lumpier; the best and the most profitable exit agree in 1 of 8; the top cell (move model, top 10%, + 3c, sell after 1 s) 2.50 a day on +$312 over four days

[sharpe_exits](reviews/take_reprice_20261125/sharpe_exits.json) (script `sharpe_exits.py`, committed before use; read-only over EXIT_FOLLOW / EXIT_FOLLOW2 / EXIT_HALF's per-action P&L, their shared policies equal: a check). USER: "We check sharpe ratio instead of pure pnl". Unit: the 5-minute market window, all 1,152 windows of the four days, P&L summed per window; Sharpe per window x sqrt(288) as a day equivalent (the top cells' lag-1 autocorrelation -0.04 to +0.04); the Sharpe of the four daily totals in brackets (G = 4: shown, not relied on). Entries, exits and their parameters were chosen on these days (300 cells): the best Sharpe is biased upward. Point estimates.

| conservative entry | best exit by Sharpe: day-equivalent Sharpe (4-day), total, max drawdown | best exit by P&L: same | keep favourites | sell after 1 s |
|---|---|---|---:|---:|
| move model, top 10%, + 3c | sell after 1 s: +2.50 (+1.69), +$312, -$15 | keep favourites: +0.83 (+1.82), +$383, -$161 | +0.83, +$383 | +2.50, +$312 |
| move model, top 10%, + 10c | keep favourites: +0.84 (+0.68), +$1,098, -$282 | hold all: +0.66 (+0.50), +$1,125, -$576 | +0.84, +$1,098 | -0.86, -$223 |
| taken-back value model, top 10%, + 3c | sell after 1 s: +2.00 (+4.02), +$280, -$26 | hold all: +0.76 (+0.97), +$719, -$388 | +0.64, +$471 | +2.00, +$280 |
| taken-back value model, top 10%, + 10c | keep favourites: +0.80 (+0.83), +$1,265, -$486 | keep favourites: +0.80 (+0.83), +$1,265, -$486 | +0.80, +$1,265 | -1.58, -$409 |
| move model, top 1%, + 3c | sell after 1 s: +0.89 (+1.32), +$42, -$4 | keep favourites: +0.70 (+1.48), +$87, -$14 | +0.70, +$87 | +0.89, +$42 |
| move model, top 1%, + 10c | sell after 1 s: +1.62 (+2.56), +$110, -$7 | hold all: +1.09 (+1.39), +$272, -$58 | +0.95, +$203 | +1.62, +$110 |
| fill x net, top 1%, + 3c | sell after 1 s: +1.51 (+1.07), +$107, -$15 | stop + favourites: +0.78 (+0.84), +$203, -$59 | +0.40, +$129 | +1.51, +$107 |
| fill x net, top 1%, + 10c | sell after 1 s: +1.55 (+1.57), +$178, -$25 | keep favourites: +0.69 (+1.35), +$335, -$118 | +0.69, +$335 | +1.55, +$178 |

- **Sharpe favours the quick sell-back:** without settlement risk the window P&L is small and steady (drawdowns of tens of dollars); holding favourites or everything adds P&L with settlement swings (drawdowns up to several hundred dollars). At + 10c the top-10% selections lose when sold after 1 s, and keeping favourites has the best Sharpe there.
- **Scale:** the best cells earn tens of dollars a day at a 50-share order size; a day-equivalent Sharpe of 2-2.5 from four seen days, an assumed co-located latency and the best of 300 cells is an upper bound, not an estimate. Untouched days decide.
<!-- /SHARPE_EXITS_20261127_CLAUDE -->
<!-- EXIT_HALF_20261127_CLAUDE -->
## 2026-11-27 — POST HOC, exit half and hold half (the top taker's split): selling half lands between selling all and holding all (8 of 8 cells at 39 s) and is never the top total (0 of 8); selling non-favourites and half of the favourites at 39 s lowers the per-market spread against keeping favourites whole in 8 of 8 cells (4%-30% lower) for up to 50% less profit (8% more in 1 cell)

[exit_half](reviews/take_reprice_20261125/exit_half.json) (script `exit_half.py`, committed before use; EXIT_FOLLOW's entries, books and exit rule, its shared policies reproduced exactly). USER: "We check if we can exit half like top takers, then hold to settlement. Check the performance". Post hoc, seen days, point estimates; positions independent; risk = the standard deviation of P&L summed per market.

| conservative entry: total over four days (days > 0; per-market standard deviation) | hold all | sell all after 1 s | keep favourites at 39 s | sell half after 1 s | sell half at 39 s | sell non-favourites, half of favourites, at 39 s |
|---|---:|---:|---:|---:|---:|---:|
| move model, top 10%, + 3c | +$99 (2/4; $9) | +$312 (4/4; $2) | +$383 (4/4; $7) | +$208 (4/4; $5) | +$124 (4/4; $7) | +$266 (4/4; $6) |
| move model, top 10%, + 10c | +$1,125 (3/4; $27) | -$223 (1/4; $4) | +$1,098 (3/4; $21) | +$481 (2/4; $14) | +$569 (1/4; $21) | +$544 (2/4; $18) |
| taken-back value model, top 10%, + 3c | +$719 (3/4; $15) | +$280 (4/4; $2) | +$471 (3/4; $11) | +$503 (3/4; $8) | +$594 (4/4; $10) | +$467 (4/4; $8) |
| taken-back value model, top 10%, + 10c | +$743 (3/4; $30) | -$409 (1/4; $4) | +$1,265 (3/4; $24) | +$190 (3/4; $15) | +$405 (3/4; $20) | +$653 (3/4; $17) |
| move model, top 1%, + 3c | +$79 (3/4; $4) | +$42 (3/4; $2) | +$87 (3/4; $4) | +$61 (3/4; $3) | +$72 (3/4; $4) | +$76 (3/4; $4) |
| move model, top 1%, + 10c | +$272 (4/4; $8) | +$110 (4/4; $2) | +$203 (4/4; $7) | +$194 (4/4; $5) | +$218 (4/4; $7) | +$183 (4/4; $6) |
| fill x net, top 1%, + 3c | +$103 (3/4; $11) | +$107 (3/4; $2) | +$129 (2/4; $9) | +$107 (3/4; $6) | +$126 (3/4; $8) | +$139 (3/4; $7) |
| fill x net, top 1%, + 10c | -$17 (1/4; $18) | +$178 (4/4; $3) | +$335 (4/4; $13) | +$86 (2/4; $10) | +$136 (2/4; $13) | +$310 (4/4; $11) |

- **What splitting buys:** a blend of selling and holding: selling half at 39 s has a smaller per-market spread than holding everything in 8 of 8 cells and a better worst day in 6; no half rule gives the top total, one of them is among the top three of seven exits in 8 of 8 cells.
- **Keeping favourites, half size:** selling the non-favourites and half of each favourite at 39 s has as many positive days as keeping favourites whole or more in 7 of 8 cells, a 4%-30% smaller per-market spread and up to 50% less profit (8% more in 1 cell).
- **Control:** chasing every move loses under every exit, split or not. Choosing between these exits is a risk choice made on a few hundred settlements; the entry carries the profit.
<!-- /EXIT_HALF_20261127_CLAUDE -->
<!-- EXIT_FOLLOW2_20261127_CLAUDE -->
## 2026-11-27 — POST HOC, stop-loss or hold (the top taker's two exits): a -14c stop without a profit-take, otherwise holding, is positive in 7 of 8 conservative cells but best in 0; the best exit varies by entry (keep favourites at 39 s best in 4, hold everything in 3, stop + favourite check in 2, ties counted); judging the favourite on the bid instead of the mid changes nothing (8 of 8 cells identical)

[exit_follow2](reviews/take_reprice_20261125/exit_follow2.json) (script `exit_follow2.py`, committed before use; EXIT_FOLLOW's entries, books and exit rule; its shared policies reproduced exactly). USER: "So smart takers either stop loss by taking or holding to settlement? If we do so, the profit looks best?". Added after seeing EXIT_FOLLOW: post hoc, seen days, point estimates; positions independent.

| conservative entry: total over four days (days > 0) | hold to settlement | sell back after 1 s | stop at -14c, else hold | keep favourites at 39 s | stop + favourite check |
|---|---:|---:|---:|---:|---:|
| move model, top 10%, + 3c | +$99 (2/4) | +$312 (4/4) | +$184 (3/4) | +$383 (4/4) | +$297 (4/4) |
| move model, top 10%, + 10c | +$1,125 (3/4) | -$223 (1/4) | +$715 (2/4) | +$1,098 (3/4) | +$669 (3/4) |
| taken-back value model, top 10%, + 3c | +$719 (3/4) | +$280 (4/4) | +$548 (3/4) | +$471 (3/4) | +$626 (4/4) |
| taken-back value model, top 10%, + 10c | +$743 (3/4) | -$409 (1/4) | -$400 (1/4) | +$1,265 (3/4) | +$255 (2/4) |
| move model, top 1%, + 3c | +$79 (3/4) | +$42 (3/4) | +$82 (3/4) | +$87 (3/4) | +$87 (3/4) |
| move model, top 1%, + 10c | +$272 (4/4) | +$110 (4/4) | +$218 (4/4) | +$203 (4/4) | +$205 (4/4) |
| fill x net, top 1%, + 3c | +$103 (3/4) | +$107 (3/4) | +$116 (2/4) | +$129 (2/4) | +$203 (4/4) |
| fill x net, top 1%, + 10c | -$17 (1/4) | +$178 (4/4) | +$12 (2/4) | +$335 (4/4) | +$305 (4/4) |

- **What it does:** half of what it opens is sold back by taking (about half of those sales at a loss, half at a gain), half held to settlement (EXIT_TIMES / EXIT_PROFILE).
- **For us:** every sell-some-hold-the-rest rule beats selling everything after 1 s in most cells (hold 5, stop-or-hold 6, keep favourites 8, stop + favourites 7 of 8); stop + favourite check is positive in 8 of 8; which one is best depends on the entry, and the margins between them rest on a few hundred settlements.
- **Correction (EXIT_FOLLOW's follow-up):** the favourite judged on the bid gives the same result as on the mid in 8 of 8 cells, so wide books do not explain why positions kept below their entry price won rarely; those are sides that had already fallen since our entry.
<!-- /EXIT_FOLLOW2_20261127_CLAUDE -->
<!-- EXIT_FOLLOW_20261127_CLAUDE -->
## 2026-11-27 — exits that follow the top taker, on our chase entries: its full rule (+15c / -14c bands, decide at 39 s, keep favourites, nothing in the last 30 s) falls below keeping favourites in 7 of 8 conservative cells (below selling back after 1 s in 3); the part that helps is keeping favourites (>= 60c at 39 s) to settlement and selling the rest: positive in 8 of 8 and first or second of six exits in 7; chasing every move loses under every exit

[exit_follow](reviews/take_reprice_20261125/exit_follow.json) (script `exit_follow.py`, committed before use; exit book rule changed after a one-day rehearsal, before the real run). USER: "Design an exit mechanism, follow what top takers do, then check the pnl performance". Its exits (EXIT_TIMES / EXIT_PROFILE, every match record): only by taking; half taken back after a median 39 s, half held to settlement, mostly favourites above 60c; take-backs about +15c / -14c; almost nothing in the last 30 s. Entries: FILL_AWARE's selections (reproduced), a 50-share IOC at the known best + 3c / + 10c, conservative entry book (A's levels at their size in the next snapshot); exits are IOCs at every shown level through the 172 ms hold on the snapshot before the exit match, the rest held to settlement (ties 50); the 1 s take-back reproduces FILL_AWARE's exactly. Eight policies declared; the table shows six. Seen days; point estimates; positions independent.

| conservative entry, known best + 3c: total over four days (days > 0) | actions | hold to settlement | sell back after 1 s | sell back after 39 s | keep favourites, sell the rest at 39 s | its full rule | +15c / -14c bands only |
|---|---:|---:|---:|---:|---:|---:|---:|
| move model, top 10% | 3,677 | +$99 (2/4) | +$312 (4/4) | +$147 (4/4) | +$383 (4/4) | +$53 (3/4) | +$47 (3/4) |
| taken-back value model, top 10% | 3,866 | +$719 (3/4) | +$280 (4/4) | +$461 (4/4) | +$471 (3/4) | +$284 (3/4) | +$194 (3/4) |
| move model, top 1% | 318 | +$79 (3/4) | +$42 (3/4) | +$64 (3/4) | +$87 (3/4) | +$18 (2/4) | +$18 (2/4) |
| fill x net, top 1% | 497 | +$103 (3/4) | +$107 (3/4) | +$148 (3/4) | +$129 (2/4) | +$130 (3/4) | +$69 (3/4) |
| every move, first tick (control) | 5,000 | -$1,161 (1/4) | -$3,537 (0/4) | -$3,129 (0/4) | -$1,833 (1/4) | -$3,331 (0/4) | -$3,175 (0/4) |

| conservative entry, known best + 10c: total over four days (days > 0) | actions | hold to settlement | sell back after 1 s | sell back after 39 s | keep favourites, sell the rest at 39 s | its full rule | +15c / -14c bands only |
|---|---:|---:|---:|---:|---:|---:|---:|
| move model, top 10% | 3,677 | +$1,125 (3/4) | -$223 (1/4) | -$16 (1/4) | +$1,098 (3/4) | -$271 (1/4) | -$324 (1/4) |
| taken-back value model, top 10% | 3,866 | +$743 (3/4) | -$409 (1/4) | +$29 (2/4) | +$1,265 (3/4) | -$309 (1/4) | -$566 (1/4) |
| move model, top 1% | 318 | +$272 (4/4) | +$110 (4/4) | +$162 (4/4) | +$203 (4/4) | +$119 (4/4) | +$111 (4/4) |
| fill x net, top 1% | 497 | -$17 (1/4) | +$178 (4/4) | +$284 (3/4) | +$335 (4/4) | +$312 (3/4) | +$206 (3/4) |
| every move, first tick (control) | 5,000 | -$450 (2/4) | -$4,595 (0/4) | -$3,666 (0/4) | -$1,667 (1/4) | -$4,139 (0/4) | -$3,964 (0/4) |

- **Its bands fire early:** the +15c / -14c bands close 49%-80% of the positions, a median 1-25 s in; the bands alone do worse than holding to settlement in 7 of 8 cells, and its full rule (bands + the 39 s favourite check) worse than the favourite check alone in 7.
- **Keeping favourites helps:** at 39 s a side at or above 60c is held to settlement and the rest sold; that is the top taker's habit (what it holds to the end are favourites) and our best or second-best exit in 7 of 8 cells. Holding everything to settlement is the most variable (model top 10% at + 10c by day: 1023 +$73, 1031 +$143, 1101 -$194, 1102 +$1,103).
- **Entries decide:** chasing every move loses under every exit; our selections earn under most exits; the best exit adds at most 1.02c per intended share over selling back after 1 s. In dollars: model top 10% at + 3c keeping favourites +$383 over four days (1023 +$175, 1031 +$71, 1101 +$72, 1102 +$66), fill x net top 1% at + 10c +$335.
- **Caveats:** positions are independent (no cap; several in one market share its settlement), the exit parameters are the top taker's measured on these days, eight policies x four selections x two limits; settlement-held P&L rests on a few hundred market outcomes. Next (USER's call): fix one entry and the keep-favourites exit, add a position cap and the latency checks, then untouched days.
<!-- /EXIT_FOLLOW_20261127_CLAUDE -->
<!-- FILL_AWARE_20261127_CLAUDE -->
## 2026-11-27 — fill-aware chase ranking (how far Predict moves x how much we get): it ranks the conservative take value better (held-out rank correlation 0.21-0.30 vs 0.18) and moves the picks earlier and to less contested moments, but at the top 10% the value is no better (+0.47c vs +0.44c at + 10c; taken back +0.15c vs +0.17c at + 3c); at the top 1% fill x net is better at 1 s (+1.38c vs +0.95c, better on 4/4 days) on 497 vs 318 actions, about the same taken back

[fill_aware](reviews/take_reprice_20261125/fill_aware.json) (script `fill_aware.py`, committed before use; rehearsal on 4,000 moves in scratch). USER: "You mean we need to consider both how far it can move and the size to take, yea go ahead". CHASE_TAKES' 257,836 labelled ticks, inputs and fill rules; targets on the conservative book (A's levels at their size in the next snapshot): the value per intended share at 1 s (known best + 3 / + 10c), the value taken back after 1 s (+ 3c), and the fill fraction x the net value per filled share (the decomposition); trees leave-one-day-out; CHASE_TAKES' move-model selections reproduced. Development evidence on seen days; point estimates (G = 4).

| selection (one action per move) | actions | time left, s | fills gone by next snapshot | Predict move 1 s, c | conservative 1 s: + 3c / + 10c | conservative taken back after 1 s: + 3c / + 10c | optimistic 1 s, + 10c |
|---|---:|---:|---:|---:|---:|---:|---:|
| move model (CHASE_TAKES), top 10% | 3,677 | 129 | 31% | +14.4 | +0.24c (4/4) / +0.44c (4/4) | +0.17c (4/4) / -0.12c (1/4) | +4.45c |
| taken-back value model, top 10% | 3,866 | 171 | 24% | +12.1 | +0.28c (4/4) / +0.47c (4/4) | +0.15c (4/4) / -0.21c (1/4) | +3.81c |
| value model (+ 10c), top 10% | 3,646 | 166 | 21% | +11.1 | +0.26c (4/4) / +0.43c (4/4) | +0.01c (2/4) / -0.26c (1/4) | +3.56c |
| fill x net per share (+ 10c), top 10% | 4,102 | 163 | 21% | +10.9 | +0.26c (4/4) / +0.39c (4/4) | +0.04c (2/4) / -0.33c (0/4) | +3.36c |
| move model, top 10%, other-day threshold | 3,564 | 132 | 31% | +14.3 | +0.23c (4/4) / +0.37c (4/4) | +0.15c (4/4) / -0.17c (1/4) | +4.45c |
| taken-back value model, top 10%, other-day threshold | 3,654 | 171 | 25% | +12.4 | +0.28c (4/4) / +0.46c (4/4) | +0.15c (4/4) / -0.18c (2/4) | +3.94c |
| move model, top 1% | 318 | 62 | 52% | +30.0 | +0.30c (3/4) / +0.95c (4/4) | +0.27c (3/4) / +0.69c (4/4) | +8.32c |
| fill x net per share (+ 10c), top 1% | 497 | 179 | 18% | +13.3 | +0.67c (4/4) / +1.38c (4/4) | +0.43c (3/4) / +0.72c (4/4) | +4.37c |
| value model (+ 10c), top 1% | 382 | 163 | 26% | +16.0 | +0.70c (4/4) / +0.96c (4/4) | +0.39c (3/4) / +0.40c (3/4) | +5.11c |
| taken-back value model, top 1% | 462 | 150 | 26% | +12.7 | +0.65c (4/4) / +0.77c (4/4) | +0.31c (3/4) / +0.13c (2/4) | +4.36c |

- **The models:** the fill is predictable (rank correlation 0.72 at + 3c, 0.44 at + 10c), the net per filled share much less (0.22 / 0.17); the taken-back value model reaches 0.44 on its own target. Every top-10% selection sits far above random actions of the same count (conservative + 10c: random mean -0.93c, 97.5th percentile -0.83c).
- **Where the picks move:** ranking on the value moves the picks earlier in the window and to moments where fewer of the optimistic fills vanish, with smaller Predict moves (the top taker's side of OURS_VS_ITS), but at the top 10% that gives no more value than the move ranking, at 1 s or taken back, with pooled or other-day thresholds.
- **At the top 1%:** fill x net per share (+ 10c) earns +1.38c vs +0.95c at 1 s and +0.43c vs +0.27c taken back at + 3c (better on 3/4 days), +0.72c vs +0.69c at + 10c (better on 1/4), on more actions with fewer fills vanishing.
- **Settlement:** held to the end the top-1% selections range from -0.11c to +4.16c per intended share across the four top-1% selections: a few hundred binary market outcomes, too noisy to read.
- **Reading:** weighing the fill alongside the move helps only at the very top; what we can collect after selling back stays a fraction of a cent per intended share on a few hundred actions over four days. The race at our assumed speed binds either way. Next (USER's call): latency sensitivity (decisions + 10 / + 25 ms) and the venues family dropped for the top-1% fill x net selection, then untouched days.
<!-- /FILL_AWARE_20261127_CLAUDE -->
<!-- SCOPE_FIRESET_20261127_CLAUDE -->
## 2026-11-27 — SCOPE CORRECTION to GROUP3_PROFILE, GROUP3_HALVES and CHASE_TAKES' top-taker diagnostics: its orders with exact arrival times (the fire set) cover only 258 venue-complete markets, 33%-43% of its orders on days it traded 274-284 of 288 markets; its 'chased' flags are zero elsewhere by construction: in those markets it chases 10.4% of moves, not 1.9%; its price preference holds there

[scope_fireset](reviews/take_reprice_20261125/scope_fireset.json) (script `scope_fireset.py`, committed before use). Found while comparing our picks with its fires (OURS_VS_ITS): fire_times_orders (rank 1, with settlement times) holds 6,189 of its orders, all in the fire-set markets, where WINNERS_TRIGGER built it (EXIT_TIMES' scope note); STATE_VALUE's 5,930 decisions, GROUP3_PROFILE's 1,505 group-3 fires and CHASE_TAKES' tt_* flags all come from it. Those markets are venue-complete, i.e. BTC ended near its start (CHEAP_SIDE_ALL).

| day | its orders (every leg of its address) | markets it traded | in fire-set markets |
|---|---:|---:|---:|
| 20261031 | 3,364 | 284 of 288 | 43% (100 markets) |
| 20261101 | 4,202 | 274 of 288 | 39% (87 markets) |
| 20261102 | 12,047 | 278 of 288 | 33% (70 markets) |

| chase rate (moves it chases) | 0-10 | 10-20 | 20-35 | 35-50 | 50-65 | 65-80 | 80-90 | 90-100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| by its side's best price, c: all markets (as GROUP3_PROFILE) | 0.8% | 2.2% | 3.6% | 3.1% | 2.2% | 1.8% | 1.0% | 0.1% |
| fire-set markets only | 5.6% | 11.5% | 15.2% | 14.5% | 10.5% | 9.0% | 6.6% | 1.1% |

| chase rate by time left, s | 0-30 | 30-60 | 60-120 | 120-180 | 180-240 | 240-300 |
|---|---:|---:|---:|---:|---:|---:|
| all markets | 1.4% | 2.5% | 2.2% | 2.1% | 1.7% | 1.7% |
| fire-set markets only | 3.4% | 10.6% | 11.4% | 12.2% | 10.6% | 10.1% |

- **What changes:** GROUP3_PROFILE's firing probability is diluted about 5.5x (its chases in the other markets are not seen): overall 10.4% of the 9,127 moves in the fire-set markets. Its by-price shape holds there (mid-priced sides most, above 90c rarely); by time left it is flat except the last 30 s. The rates by move size and by our model's decile are diluted the same way (not recomputed). The preference itself holds within those markets; the price and drift distributions of its fires also reflect that those are markets where BTC ended near its start. GROUP3_HALVES: the moves in those markets fall 54% in the first half (all markets 61%). CHASE_TAKES' 'moves it chased / anticipated / neither' and its-order-ahead shares count only those markets.
- **What does not:** CHASE_TAKES' own takes (every market) and OURS_VS_ITS (both sets in the same markets). The speed of its orders after a tick is measured in those markets only.
- **Fix, USER's call:** rebuild its orders in every market from its WS-timed legs (arrival from the print time, less exact than the settlement clock) and repeat GROUP3_PROFILE / OURS_VS_ITS there.
<!-- /SCOPE_FIRESET_20261127_CLAUDE -->
<!-- OURS_VS_ITS_20261127_CLAUDE -->
## 2026-11-27 — our chase model's top 10% vs the top taker's group-3 fires: easily told apart (held-out AUC 0.87 in the same markets); ours come late in the window at the first explosive burst after calm with the next Binance level gone, its mid-window in volatile, deep markets a few ticks into the move; ours move Predict more (+17.11c vs +10.83c) but 37% of our optimistic fills vanish (14% at its ticks): on the conservative book its ticks are worth more (+0.83c vs +0.33c at known best + 10c)

[ours_vs_its_fireset](reviews/take_reprice_20261125/ours_vs_its_fireset.json), all-market read [ours_vs_its](reviews/take_reprice_20261125/ours_vs_its.json) (script `ours_vs_its.py`, committed before each read). USER: "What's the main dif between our top 10 percentile fires against top taker fires? Check all information we have". Its orders with exact arrival times exist only in the fire-set markets (SCOPE_FIRESET: 258 markets), so both sets are taken there, on the days it traded (20261031, 20261101, 20261102): its 1,401 group-3 fires at their decision tick (1,111 ticks: our last tick of its move decided before its order landed), our model's 1,177 top-10% picks in the same markets, every move there at its first tick (9,014). Information: CHASE_TAKES' 97 inputs plus ETH futures, the top taker's own orders in the market (not public in real time; its fills show after settlement) and Predict's traded volume. 72 of 105 inputs pass the shuffle null (95th percentile 0.042 from 0.5). Consumed days, descriptive.

| input (family) | its group-3 fires | our top 10% | every move | AUC, its vs ours |
|---|---:|---:|---:|---:|
| Predict's sensitivity to BTC, c per bp (fair value and time) | 5.6 | 10.4 | 5.5 | 0.24 |
| BTC volatility, bps per sqrt(s) (fair value and time) | 0.50 | 0.32 | 0.48 | 0.72 |
| buying its way over 100 ms, x its normal rate (Binance flows) | 30x | 182x | 14x | 0.28 |
| far side now vs 300 ms before (Binance flows) | 6.5% | 0.4% | 1.5% | 0.71 |
| Predict depth, near side (5 levels), shares (Predict book) | 2,490 | 1,526 | 2,339 | 0.71 |
| Binance far side left, BTC (Binance best level) | 0.141 | 0.010 | 0.025 | 0.69 |
| tick of the move (the move) | 5 | 2 | 1 | 0.69 |
| Predict book updates per second (Predict book) | 19.4 | 18.7 | 19.2 | 0.69 |
| ms since the move started (the move) | 14 | 2 | 0 | 0.69 |
| Predict depth, far side (5 levels), shares (Predict book) | 1,726 | 968 | 1,930 | 0.69 |
| quiet before the move started, s (the move) | 5.8 | 23.0 | 3.6 | 0.32 |
| Predict shares traded, last 30 s (Predict volume) | 3,287 | 1,933 | 2,932 | 0.68 |
| time left in the window, s (fair value and time) | 164 | 97 | 162 | 0.67 |
| imbalance change, last 100 ms (Binance flows) | +0.13 | +0.49 | +0.14 | 0.33 |
| bought its way, last 100 ms, BTC (the move) | 1.24 | 3.03 | 0.62 | 0.35 |

| outcome (taking at that tick, our speed) | its group-3 fires | our top 10% | every move |
|---|---:|---:|---:|
| Predict move by 1 s after our match | +10.83c | +17.11c | +4.45c |
| Binance move in its first 300 ms, bps | 1.41 | 1.22 | 0.67 |
| optimistic fills gone by the next snapshot | 14% | 37% | 9% |
| optimistic book, known best / + 3c / + 10c, per intended share | +0.70c / +1.99c / +3.07c | +1.39c / +2.97c / +4.87c | -0.09c / +0.10c / +0.34c |
| conservative book, known best / + 3c / + 10c, per intended share | +0.18c / +0.40c / +0.83c | +0.11c / +0.17c / +0.33c | -0.27c / -0.59c / -0.77c |

- **Told apart by:** a leave-one-day-out classifier separates the two at AUC 0.87 (by day 0.83, 0.85, 0.92), carried by Binance flows (0.060), the move (0.052), Binance best level (0.052), fair value and time (0.052), Predict book (0.027), other venues (0.010) (AUC lost when the family is shuffled); its own earlier orders, ETH, Predict volume, Predict fills and the deep book add nothing beyond these. In the all-market read (our picks in every market) its own earlier orders looked decisive (0.169): an artifact of its orders being recorded only in the fire-set markets.
- **Ours:** late in the window (median 97 s left, Predict at its most sensitive), the first big burst after a calm spell: buying its way at 182x its normal rate, the next Binance level all but gone, low volatility, thin Predict books: the moves Predict reacts to most.
- **Its:** mid-window (median 164 s left), volatile, busier and deeper Predict books; a smaller burst (30x normal), the next Binance level still there, the deep Binance book leaning its way, a few ticks into the move, ETH moving its way more.
- **Overlap:** on the 264 of our picks that are on its moves the conservative value at + 10c is +1.16c against +0.09c for our other picks; the 770 of its moves our top 10% skips are worth +0.65c taken at our speed, with 7% of the optimistic fill vanishing.
- **Reading:** our model ranks by the size of Predict's coming move, which is largest exactly where every chaser races, so a third of what it aims at is gone at the match; the top taker picks moves it gets filled on (its own fills: +1.28c per share at 1 s, median 6c paid through). Candidates, USER's call: train the chase model on the conservative take value instead of the mid markout (fill-aware ranking); rebuild its orders in every market from its WS-timed legs to repeat this beyond the fire-set markets; then untouched days.
<!-- /OURS_VS_ITS_20261127_CLAUDE -->
<!-- GROUP3_HALVES_20261127_CLAUDE -->
## 2026-11-27 — POST HOC, halves of the window: 55% of its group-3 fires come in the first half, as do 61% of all moves; per move it chases a little more in the second half (2.2% vs 1.7%); our model's top 10% leans late (43% in the first half) and earns more in the first half on the conservative book (+0.77c vs +0.19c at known best + 10c)

[group3_halves](reviews/take_reprice_20261125/group3_halves.json) (script `group3_halves.py`, committed before use; GROUP3_PROFILE's labels, CHASE_TAKES' rows and predictions, its selections reproduced). USER: "it looks our top 10% picks look similar to top takers fires in the chart, and they mostly fire in former half of the window?". The 150 s split was chosen after seeing the chart: post hoc, consumed days, point estimates.

| set | n | first half (> 150 s left) | first minute (> 240 s) | last minute (< 60 s) |
|---|---:|---:|---:|---:|
| its group-3 fires | 1,503 | 55% | 22% | 11% |
| its group-2 fires (ahead of a move) | 2,709 | 47% | 17% | 18% |
| its group-1 fires (no move) | 1,715 | 40% | 13% | 23% |
| every move, first tick | 50,030 | 61% | 24% | 10% |
| our model's top 10% | 3,677 | 43% | 16% | 24% |

| our model's top 10%, value per intended share at 1 s | actions | conservative: known best / + 3c / + 10c | optimistic: known best / + 10c |
|---|---:|---:|---:|
| first half | 1,599 | +0.11c (3/4) / +0.36c (4/4) / +0.77c (4/4) | +1.29c / +5.05c |
| second half | 2,078 | +0.08c (3/4) / +0.15c (4/4) / +0.19c (3/4) | +0.98c / +3.99c |

- **Its fires:** slightly more in the first half, as the moves in our population are (fewer late moves qualify: a decision needs a two-sided Predict book and the mid 1 s after the match inside the market's recorded path); per available move it chases a little more in the second half. Its other groups lean later.
- **Our picks:** our model's top 10% leans to the end of the window (last minute 24% vs its 11%) and earns less there. A first-half filter is a candidate to declare for the next test, not a result.
<!-- /GROUP3_HALVES_20261127_CLAUDE -->
<!-- GROUP3_PROFILE_20261127_CLAUDE -->
## 2026-11-27 — the top taker's group-3 fires (1,505, its order landing after a move its way had started): mid-window (median 163 s left), mid-priced sides (median 47c), a few ticks into the move; it chases 1.9% of moves, 7.0% of our model's top decile; 47% land sooner after the last tick than our 25.5 ms; at the same model edge and tick its chases move Predict +10.3c vs +7.5c and show a thicker Binance far side

[group3_profile](reviews/take_reprice_20261125/group3_profile.json), [chart](reviews/take_reprice_20261125/group3_profile_chart.html) (script `group3_profile.py`, committed before use; additions after a two-day rehearsal declared before the real run). USER: "can we check group 3 fires of top taker, what's the distribution of remaining time, firing probability, include more information for analysis, check what we still miss". Its 5,930 decisions in STATE_VALUE's classes (joined exactly; group 3 reproduced from the ticks: a check); Predict at its arrival from its market's recorded path; against CHASE_TAKES' moves (every move at its first tick) and its model's top-10% actions (counts reproduced). 'Chases a move' = an order of its landing after the onset and within 300 ms of the move's last tick. Four consumed days (it traded on three); descriptive, point estimates.

| median (middle half) | its group-3 fires | every move, first tick | our model's top 10% |
|---|---:|---:|---:|
| time left in the window, s | 163 (98-233) | 177 (110-239) | 129 (61-209) |
| best price of its side, c | 47 (31-62) | 57 (34-78) | 40 (26-52) |
| BTC since the window opened, its way, bps | 0.1 (-2.2-1.9) | 0.4 (-2.9-3.7) | -1.0 (-2.3-0.0) |
| Binance move so far, bps | 0.71 (0.37-1.27) | 0.07 (0.01-0.23) | 0.58 (0.23-1.05) |
| tick of the move | 5 (2-10) | 1 (1-1) | 3 (1-6) |
| lands after the onset, ms | 77 (22-166) | 26 (26-26) | 30 (26-54) |
| lands after the last tick, ms | 29 (5-75) | 26 (26-26) | 26 (26-26) |
| Binance far side left, BTC | 0.52 (0.11-1.84) | 0.03 (0.00-0.39) | 0.01 (0.00-0.13) |
| best-level imbalance its way | 0.94 (0.77-0.99) | 0.99 (0.83-1.00) | 0.99 (0.94-1.00) |
| bought / sold its way in the last 100 ms, BTC | 0.70 (0.17-2.66) | 0.56 (0.17-1.69) | 2.94 (1.09-7.27) |
| Predict moved since the onset, c | -0.0 (0.0-1.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) |
| Predict still to catch up (implied - actual), c | 3.2 (1.5-6.4) | 0.2 (0.1-0.9) | 5.2 (2.4-8.2) |
| its pay-through above the best it could see, c | 6.0 (3.8-9.0) | | |

| its side's best price, c | 0-10 | 10-20 | 20-35 | 35-50 | 50-65 | 65-80 | 80-90 | 90-100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| share of moves it chases | 0.8% | 2.2% | 3.6% | 3.1% | 2.2% | 1.8% | 1.0% | 0.1% |

| the move's size in its first 300 ms, bps (known later) | < 0.1 | 0.1-0.25 | 0.25-0.5 | 0.5-1 | 1-2 | 2-4 | >= 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| share of moves it chases | 0.3% | 0.6% | 0.9% | 1.7% | 4.3% | 9.9% | 4.6% |

| the move's best edge in our model, decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| share of moves it chases | 0.1% | 0.1% | 0.2% | 0.5% | 0.6% | 1.3% | 1.8% | 3.1% | 4.3% | 7.0% |

- **When:** spread over the window like the moves themselves; it chases 2.5% of moves with 30-60 s left and least in the last 30 s (1.4%); our model's top 10% sits later (median 129 s left).
- **At what price:** sides priced 20-35c are chased most; above 90c almost never (0.1%). It fires when BTC sits near the window's start (drift since the open: median +0.1 bps), where Predict moves most per bp. Our model's top 10% buys cheaper sides (median 40c).
- **After which moves:** it fires a few ticks in (median tick 5, 77 ms after the onset) with a large lean its way and buying under way; the far side left is larger than at our picks (median 0.52 vs 0.01 BTC). When it lands Predict has mostly not moved yet (median 0.0c, three quarters at most 1c). It pays a median 6c above the best shown when its order landed (group 2: 4c), usually 30 shares; Predict's mid moves +10.0c its way by 1 s after its match; it marks +1.24c per share at 1 s and wins 54% at settlement.
- **Firing probability:** 1.9% of moves; up with the move's eventual size and with our model's rating (decile 1 0.06%, decile 10 7.0%).
- **What we miss, 1 speed:** 34% of its group-3 orders land within 10 ms of the last tick and 13% more before our 25.5 ms; these earn the most (+1.60c / +1.26c per share at 1 s against +1.01c for the slower 53%). Its arrival times are estimates (settlement - 150 - 34 ms, about +-15 ms), so the split is approximate; an order landing within 10 ms of a Binance tick was sent before that tick unless its path from Binance to Predict is that short.
- **What we miss, 2 coverage:** our model's top 10% acts on the move of 29% of its group-3 fires (top 1%: 3.7%) and lands first on 14%; at our last tick before its order it rates them at a median percentile of 70. Its value rises with our rating (below p50 +0.58c, p50-p90 +1.21c, p90-p99 +2.45c, top 1% +2.53c): our score points the right way but misses most of its picks.
- **What we miss, 3 selection:** at its decision tick (median tick 5), against 5,315 matched ticks of un-chased moves (same tick index, nearest model edge: +6.6c vs +5.9c), the moves it chases move Predict +10.3c vs +7.5c by 1 s after our match, though the Binance move goes on about as far (1.34 vs 1.26 bps in the first 300 ms). 39 inputs pass the shuffle null (its 95th percentile 0.031 from 0.5), the strongest: Binance far-side size higher (AUC 0.69); far-side size vs 300 ms before higher (AUC 0.68); best-level imbalance its way lower (AUC 0.35); Binance spread lower (AUC 0.40); near-side size higher (AUC 0.59); OKX price minus futures, change over 300 ms lower (AUC 0.41). Taking at that tick on the conservative book: +0.76c vs -0.37c at known best + 10c. At the onset, matched on the edge there, its moves grow more (1.28 vs 0.78 bps; AUC 0.71) but only price-level inputs separate them, weakly.
- **Our picks that it also chases:** our top-10% actions on moves it chased (281) earn +1.13c on the conservative book at + 10c against +0.38c on the rest (3,396).
- **Reading:** its group-3 chase is a selection: near-50c markets where Predict moves most per bp, moves where the next Binance level is thick, landing within ~10 ms of the latest tick for about a third of them. Our inputs carry part of that picture (the book shape, the other venues lagging the futures, the price level), but our model, trained on the Predict markout of every tick, weighs it differently. Speed is the part we cannot model away. A model trained to pick its chases (imitation) or with these as explicit factors can be tried on the same days; untouched days decide.
<!-- /GROUP3_PROFILE_20261127_CLAUDE -->
<!-- CHASE_TAKES_20261127_CLAUDE -->
## 2026-11-27 — chasing a Binance move already under way (group 3): every move loses on the conservative book (-0.76c to -0.31c per intended share at its first tick); the held-out model's top 10% of moves earns +0.44c (known best + 10c, 4/4 days) and +0.17c taken back after 1 s (+ 3c, 4/4), its top 1% +0.69c taken back (+ 10c, 4/4); the same on the optimistic book +2.34c / +7.50c: the value turns on winning quotes that vanish around our match

[chase_takes](reviews/take_reprice_20261125/chase_takes.json), script `chase_takes.py` (b0843980a; rehearsal fixes ff8cc895f, both committed before the real run). USER: "we focus on group 3 first, when we see a move, combining ob dynamics, we fire, check the performance". Every Binance futures mid tick in a move's first 300 ms (a move = ticks <= 300 ms apart; onset = none in the 300 ms before) is a decision; we decide 3.5 ms after the tick, arrive 22 ms later, match after the 150 ms hold (175.5 ms after the tick); a 50-share IOC on the side its way at the known best + s, every shown level, or adaptive; at most one action per move (the first tick a selection picks). Every market, four consumed days; inputs: public_score3's 62, the move so far, Predict's book, a spot fair value (97); trees leave-one-day-out on the 1 s markout. Fill bracket: optimistic = the last snapshot at or before the match; conservative = its levels at their size in the next snapshot (the strict two-frame rule of the venue harness). Point estimates (G = 4 days); development evidence on seen days. * diagnostic or control, not a strategy.

| selection (one action per move) | actions | optimistic book, 1 s: known best / +10c | conservative book, 1 s: known best / +10c / every level | conservative, taken back after 1 s: +3c / +10c | conservative, held to settlement: +10c | fills gone by the next snapshot | its order lands before ours |
|---|---:|---:|---:|---:|---:|---:|---:|
| every move, at its first tick | 50,030 | -0.14c (0/4) / +0.05c (2/4) | -0.31c (0/4) / -0.74c (0/4) / -0.76c (0/4) | -1.38c (0/4) / -1.80c (0/4) | -0.72c (1/4) | 5% | 4% |
| every move, at its second tick | 38,326 | +0.08c (4/4) / +0.37c (4/4) | -0.15c (0/4) / -0.59c (0/4) / -0.61c (0/4) | -1.13c (0/4) / -1.64c (0/4) | -0.54c (1/4) | 5% | 5% |
| R1 lean: imbalance its way >= 0.6 | 44,362 | +0.16c (4/4) / +0.39c (4/4) | -0.09c (0/4) / -0.52c (0/4) / -0.55c (0/4) | -1.13c (0/4) / -1.59c (0/4) | -0.47c (1/4) | 5% | 4% |
| R2 sweep: >= 1 BTC its way in 100 ms | 23,416 | +0.29c (4/4) / +0.87c (4/4) | -0.08c (0/4) / -0.44c (0/4) / -0.47c (0/4) | -0.88c (0/4) / -1.42c (0/4) | -0.13c (1/4) | 8% | 7% |
| R3 fast: >= 3 ticks in 50 ms | 27,635 | +0.21c (4/4) / +0.69c (4/4) | -0.08c (0/4) / -0.45c (0/4) / -0.47c (0/4) | -0.91c (0/4) / -1.48c (0/4) | -0.47c (1/4) | 7% | 6% |
| R4 stale: implied - actual Predict change >= 2c | 23,693 | +0.29c (4/4) / +0.87c (4/4) | -0.04c (1/4) / -0.51c (0/4) / -0.56c (0/4) | -0.81c (0/4) / -1.60c (0/4) | -0.50c (1/4) | 8% | 8% |
| R5: R4 and (R1 or R2) | 22,598 | +0.36c (4/4) / +0.98c (4/4) | -0.00c (2/4) / -0.46c (0/4) / -0.51c (0/4) | -0.74c (0/4) / -1.54c (0/4) | -0.43c (1/4) | 8% | 8% |
| model (1 s), top 10% of ticks | 3,677 | +1.12c (4/4) / +4.45c (4/4) | +0.10c (3/4) / +0.44c (4/4) / +0.31c (3/4) | +0.17c (4/4) / -0.12c (1/4) | +0.61c (3/4) | 31% | 19% |
| model (1 s), top 1% | 318 | +2.21c (4/4) / +8.32c (4/4) | +0.15c (2/4) / +0.95c (4/4) / +1.31c (4/4) | +0.27c (3/4) / +0.69c (4/4) | +1.71c (4/4) | 52% | 25% |
| model (1 s), top 0.1% | 32 | +0.79c (1/4) / +6.77c (4/4) | +0.00c (0/4) / +0.02c (1/4) / +0.76c (3/4) | +0.00c (0/4) / +0.01c (1/4) | -0.10c (0/4) | 54% | 28% |
| model (1 s), edge > 0 | 43,456 | +0.21c (4/4) / +0.45c (4/4) | -0.06c (0/4) / -0.54c (0/4) / -0.56c (0/4) | -1.14c (0/4) / -1.63c (0/4) | -0.52c (1/4) | 5% | 5% |
| model (5 s), top 1% | 313 | +2.33c (4/4) / +8.58c (4/4) | +0.15c (2/4) / +0.73c (4/4) / +0.85c (4/4) | +0.16c (2/4) / +0.50c (4/4) | +0.25c (3/4) | 51% | 23% |
| model (5 s), edge > 0 | 44,269 | +0.20c (4/4) / +0.43c (4/4) | -0.07c (0/4) / -0.54c (0/4) / -0.57c (0/4) | -1.14c (0/4) / -1.62c (0/4) | -0.48c (1/4) | 5% | 5% |
| moves the top taker chased * | 951 | +1.17c (3/4) / +4.47c (3/4) | +0.36c (3/4) / +1.36c (3/4) / +1.51c (3/4) | +0.57c (3/4) / +0.42c (3/4) | +1.39c (2/4) | 19% | 64% |
| moves it anticipated * | 1,457 | +0.56c (3/4) / +1.52c (3/4) | +0.03c (2/4) / -0.60c (0/4) / -0.82c (0/4) | -0.24c (0/4) / -1.52c (0/4) | -2.03c (1/4) | 17% | 100% |
| moves it did neither * | 47,622 | -0.19c (0/4) / -0.09c (2/4) | -0.33c (0/4) / -0.78c (0/4) / -0.81c (0/4) | -1.45c (0/4) / -1.85c (0/4) | -0.72c (1/4) | 4% | 0% |
| oracle, top 1% (positive control) * | 197 | +4.72c (4/4) / +17.05c (4/4) | +0.39c (3/4) / +2.88c (4/4) / +7.21c (4/4) | +0.63c (4/4) / +2.71c (4/4) | +3.62c (4/4) | 62% | 25% |

- **Population:** 311,293 ticks in the first 300 ms of moves, 257,836 labelled in 50,049 moves; not labelled (statuses): no known two-sided Predict book 33,074, within 1 s of the market's recorded start or end 17,261, no mid 1 s after the match 3,122.
- **The reaction is predictable, its price is not ours:** after a tick the Predict mid moves +5.39c its way by 1 s after our match on average (held-out rank correlation 0.74; 5 s 0.52); the known best survives our hold 45% of the time at onsets, 16% for the model's top 10%. Chasing every move buys the leftovers: no limit (known best, + 3c, + 10c, every level) pays on either book once taken back after 1, 5 or 30 s.
- **Where the model's value is:** it picks the moves Predict has not caught up with (top 10%: median tick 3 of its move, 4 ms after onset, Predict moves +14.37c by 1 s); per filled share on the conservative book +1.13c at known best + 10c (39% filled), about what the top taker itself marks in group 3 (+1.24c at 1 s, reproduced from STATE_VALUE). Conservative cells that pay (> 0 pooled, >= 3 of 4 days, >= 150 actions) are all model selections (model1s_top1, model1s_top10, model5s_top1); taken back after 1-30 s, 13 cells, all in model1s_top1, model1s_top10, model5s_top1, at limits any, s0, s10, s3. In dollars over the four days, conservative and taken back after 1 s: about $312 (top 10%, + 3c) and $110 (top 1%, + 10c).
- **The race:** of the shares the optimistic book fills at every level for the model's top 10%, 31% (top 1%: 52%) are gone from the next snapshot: they vanish around our match; the top taker's own order lands before ours on 19% of these actions. Who wins those quotes (our real latency against the other chasers) decides between the two books; neither the latency nor the queue is measured here.
- **Caveats:** seen days (selections declared before the run; the conservative exits and the race readouts added after the two-day rehearsal); our feed (1.5 ms) and path (22 ms) are assumptions; the top-q thresholds are pooled over held-out days; other venues' clocks are taken as they are. A paying chase needs: the same with later decisions (+10 / +25 ms), the venues family dropped, thresholds from training days, then untouched days (forward days are reserved: USER's call).
<!-- /CHASE_TAKES_20261127_CLAUDE -->
<!-- FIRE_GALLERY_20261127_CLAUDE -->
## 2026-11-27 — a gallery of 8 real fires (drawn at random) against normal conditions: 4 were followed by a Binance move within 300 ms, none of their 16 comparison moments; two of the moving fires are followed by a burst of trades their way within ~10 ms of the order landing, from books that look like their look-alikes'

[chart](reviews/take_reprice_20261125/fire_gallery_chart.html), [examples](reviews/take_reprice_20261125/fire_gallery_examples.json) (8 of the top taker's 4,424 fires drawn with seed 20261127; next to each, its nearest look-alike on the nine key book inputs (VISUAL_TWINS) and a random ordinary moment of the same day and bet within 30 min; SIGNAL_VS_NOISE's chart per fire; declared before the run). USER: "can you show me more charts of real fires vs normal conditions". Consumed days.

| fire | time (UTC), bet | fire: imbalance, score, outcome | buys/sells their way in the 100 ms after t / the 1 s before, BTC | closest look-alike: imbalance, outcome | ordinary moment: imbalance, outcome |
|---|---|---|---:|---|---|
| 1 | 10-31 17:42:49, down | +0.12, 2.9%, no move | 0.0 / 0.4 | +0.10, no move | +0.91, no move |
| 2 | 11-01 16:25:49, up | +0.19, 1.9%, +8 ms | 46.0 / 0.0 | +0.19, no move | +0.58, no move |
| 3 | 11-01 16:26:55, up | +0.03, 0.9%, no move | 0.0 / 0.0 | +0.17, no move | -0.32, no move |
| 4 | 11-01 22:38:41, up | +0.16, 5.6%, no move | 0.0 / 0.0 | +0.45, no move | -0.97, no move |
| 5 | 11-02 04:26:55, down | -0.73, 1.5%, no move | 0.0 / 0.9 | -0.61, no move | -0.63, no move |
| 6 | 11-02 16:58:54, down | -0.73, 0.5%, +285 ms | 0.0 / 0.0 | -0.68, no move | -0.77, no move |
| 7 | 11-02 17:01:46, down | +0.63, 5.0%, +9 ms | 4.0 / 7.3 | +0.63, no move | -0.67, no move |
| 8 | 11-02 17:35:37, up | +0.93, 28.3%, +66 ms | 1.8 / 0.1 | +0.94, no move | +0.08, no move |

- 0 of the 16 comparison moments moved within 300 ms. Fires 5 and 6 bet against a book leaning the other way (imbalance -0.73 their way); fire 6 still moved (+285 ms). Some look-alikes have the fire's imbalance to the second decimal and some ordinary moments lean harder; the difference is what follows the order: a burst of trades their way (the sweep) right after t, with little or nothing before.
- The charts are examples, not evidence on their own; the rates are in SIGNAL_VS_NOISE, VISUAL_TWINS and FIRE_ACTIVITY.
<!-- /FIRE_GALLERY_20261127_CLAUDE -->
<!-- ABSORPTION_20261127_CLAUDE -->
## 2026-11-27 — the near side building against trades (the USER's reading): at its fires the near side grows more (net +4.2 BTC in 1 s vs +0.8 at random moments), but the look-alikes show it too (+2.5) and move 5.8%; as rules, absorption and two-sided pressure reach 2.9%-3.9%, with a large imbalance 9.6%-11.1%, the best graded version 21.8% on 0.4% of moments, against its 61%

[absorption](reviews/take_reprice_20261125/absorption.json) (SIGNAL_VS_NOISE's points; Binance futures best level from bookTicker and trades with fire_events' decomposition: adds / cancels at an unchanged best price net of the aggressive volume there; far = the side that must empty for a move their way; declared before the run, the rules marked * added after the rehearsal). USER: "I feel they are reading the book better, if the near side keep accumulating even when there are far side sell trades, it shows a stronger trend for near side". Two readings tested: (A) absorption, sells hit the near side and it is refilled; (B) buys lift the far side while the near side keeps growing. Consumed days, point estimates.

| last 1 s (mean, BTC) | its fires | look-alikes, same picture | look-alikes, same score | random moments |
|---|---:|---:|---:|---:|
| near-side adds | 17.64 | 14.35 | 20.14 | 8.79 |
| trades against, hitting the near side | 0.35 | 0.45 | 0.56 | 0.41 |
| trades their way, hitting the far side | 0.73 | 0.45 | 0.59 | 0.32 |
| near side net growth (adds - cancels - trades against) | 4.20 | 2.49 | 3.63 | 0.85 |
| meets (A) absorption | 75% | 74% | 74% | 67% |
| meets (B) two-sided pressure | 58% | 50% | 49% | 37% |
| meets (B) + imbalance >= 0.6 | 26% | 20% | 25% | 9% |
| moved their way within 300 ms | 61.2% | 5.8% | 7.8% | 2.5% |

| rule (last 1 s) | random moments meeting | their move rate (lift) | its fires meeting | those fires' move rate | look-alikes meeting |
|---|---:|---:|---:|---:|---:|
| (A) absorption: trades against refilled at least in full | 66.7% | 2.9% (1.2x) | 75.2% | 63% | 73.9% |
| (B) far side lifted while the near side grows | 37.3% | 3.9% (1.6x) | 58.2% | 64% | 50.0% |
| imbalance >= 0.6 alone | 16.1% | 8.5% (3.4x) | 36.5% | 83% | 32.5% |
| (A) + imbalance | 11.1% | 9.6% (3.9x) | 27.7% | 84% | 24.5% |
| (B) + imbalance | 8.6% | 11.1% (4.5x) | 25.5% | 84% | 20.1% |
| near growth in the top 10% + imbalance + far side lifted * | 3.6% | 16.1% (6.5x) | 14.6% | 87% | 10.5% |
| near growth in the top 1% + imbalance + far side lifted * | 0.5% | 16.4% (6.6x) | 2.1% | 89% | 1.3% |
| strong absorption (heavy sells, top 10%, fully refilled) * | 2.4% | 7.0% (2.8x) | 4.0% | 74% | 4.7% |
| strong absorption + imbalance * | 0.4% | 21.8% (8.8x) | 1.5% | 99% | 1.4% |

- **Seen at its fires, and at the look-alikes:** the near side builds more before its fires than at random moments, and more than half as much at the moments that look like them (net +2.5 BTC same picture, +3.6 same score, vs +4.2), which rarely move. Simple absorption is met at two thirds of random moments (most see only tiny sells), so it says little.
- **As filters:** with a large imbalance the readings reach about 10-12% of moments followed by a move; the graded versions 16-22% on 0.4-4% of moments. Its fires that meet the imbalance versions move 83-99%: inside the same conditions it still picks the right ones; most of its fires are outside each of them (72-98%).
- **Reading:** the near side building against trades is part of the picture at its fires, like the imbalance and the busy book (FIRE_ACTIVITY), and it raises the odds of a move 4-9x; it does not get near its 61%. What separates the build-ups that get swept is not in how the near side builds.
<!-- /ABSORPTION_20261127_CLAUDE -->
<!-- FIRE_ACTIVITY_20261127_CLAUDE -->
## 2026-11-27 — the USER's reading (both book sides busy, large imbalance, far-side trades) is just as present at the moments that look like its fires: look-alikes are as busy (33 / 39 changes in 1 s vs its fires' 34 / 41) and lean as much, yet move 5.8% vs 61%; the far-side trade burst comes after its order lands (18 in the next 100 ms vs 0); as a rule it lifts moves to 12.3%-21.7% of random moments; the USER's nine-venue report: same picture everywhere, no venue first

[fire_activity](reviews/take_reprice_20261125/fire_activity.json) (SIGNAL_VS_NOISE's points; raw Binance futures bookTicker, last state per ms, and trades, masked prints dropped, on Binance's clock; far = the side that must empty for a move their way; look-alikes from VISUAL_TWINS and SIGNAL_VS_NOISE; declared before the run). USER: "I don't think they have extra information, but we have not interpreted the signals well enough, it looks the signal they fire will have active activities in Orderbook, both ask/bid are changing fast. The imbalance is large, and there are frequent far side trades?" Consumed days, point estimates.

| median | its fires | look-alikes, same picture | look-alikes, same score | random moments |
|---|---:|---:|---:|---:|
| far-side book changes, last 1 s | 34 | 33 | 35 | 26 |
| near-side book changes, last 1 s | 41 | 39 | 45 | 26 |
| best-level imbalance their way at t | 0.35 | 0.30 | 0.39 | -0.02 |
| far-side trades, last 1 s | 2 | 2 | 3 | 2 |
| far-side trades, first 100 ms after t | 18 | 0 | 0 | 0 |
| moved their way within 300 ms | 61.2% | 5.8% | 7.8% | 2.5% |

The USER's rule (far-side and near-side changes over the last 1 s at or above the random moments' quantile, imbalance their way >= 0.6, >= 1 far-side trade in the last 1 s; base move rate 2.5%):

| busy threshold (both sides, last 1 s, random quantile) | random moments meeting the rule | their move rate (lift) | its fires meeting the rule | those fires' move rate |
|---|---:|---:|---:|---:|
| 50% (26 / 26 changes) | 6.8% | 12.3% (5.0x) | 20.7% | 84% |
| 75% (53 / 51 changes) | 2.7% | 16.3% (6.6x) | 10.3% | 88% |
| 90% (109 / 99 changes) | 0.5% | 21.7% (8.8x) | 2.3% | 95% |

- **Present at the look-alikes too:** busy book, lean and trades before t are the same at the moments that look like its fires (and at those our score rates the same); what differs is after t: a median 18 far-side trades in the 100 ms after its order lands (look-alikes 0): the sweep that is the move.
- **As a filter:** the rule finds conditions where moves are 5-9x more likely, but its precision (12.3% at the median threshold, 21.7% at the 90th percentile) stays far below its fires' 61%; most of its fires do not meet it (79% at the median threshold), and those that do move 84%-95%: inside the same conditions it still picks the right instances. The imbalance does the work: at the median threshold without far busy 10.6%; without near busy 11.9%; without imbalance 4.7%; without far trades 11.9%.
- **The USER's report** (predictfun/research/ttf_report_zh.html, another analysis: nine venues' order books from tardis, fires against moments 10-20 s away; its data are not on this machine): every venue shows the same build-up at its fires, most factors weaker than Binance futures; moving the window earlier the signal fades smoothly everywhere and no venue moves first (Binance futures strongest within 0-100 ms); on the 41% of fires where Binance futures is quiet the other venues are quiet too, apart from a slow 3-10 s drift and trades its way on all venues at once in the last 50 ms. It compares fires with nearby times, not with look-alikes, so it does not measure how often the picture moves.
- **Reading:** the public picture around its fires (here and, per the report, on the other venues) is common and mostly followed by nothing; its fires are followed by a sweep that starts right after its order lands and that nothing public announces. Which build-ups will be swept is what it knows and we cannot read. Its order lands ~50 ms before the Binance move (TIMELINE), the sweep follows right after, and per the report only weak trades its way show on all venues at once in the last 50 ms: this fits knowing the coming flow (its own or a partner's orders, SAME_GROUP) better than reading the book better. Not proven.
<!-- /FIRE_ACTIVITY_20261127_CLAUDE -->
<!-- VISUAL_TWINS_20261127_CLAUDE -->
## 2026-11-27 — why our model cannot tell its fires apart: for each top-taker fire, the 20 ordinary moments whose Binance book looks most like it moved their way within 300 ms 5.8% of the time (the nearest 8.1%) against 61% after its fires; a fire's nearest ordinary look-alike is closer to it than its nearest other fire; our model already rates these pictures high (5.5% vs random 2.5%): it sees the picture, not which pictures move

[visual_twins](reviews/take_reprice_20261125/visual_twins.json), [chart](reviews/take_reprice_20261125/visual_twins_chart.html) (SIGNAL_VS_NOISE's points: its fires and random moments with no Binance move their way in the previous 300 ms; look = SIGNAL_VS_NOISE's nine key book inputs, standardized by the random moments' median and IQR; look-alikes = nearest random moments of the same day and direction, whatever their outcome; declared before the run). USER: "Do they fire at 0 in the chart? It looks the cases they fire are very different from normal cases, why our model can't differentiate". Consumed days, point estimates.

| moments | moved their way within 300 ms |
|---|---:|
| the top taker's fires (4,424) | 61.2% |
| their 20 nearest ordinary look-alikes, same day, any time | 5.8% |
| ... within 30 min | 5.2% |
| ... the single nearest | 8.1% |
| random moments | 2.5% |

| look-alike distance fifth (median distance) | moved |
|---|---:|
| 1 (0.57) | 3.1% |
| 2 (0.81) | 3.7% |
| 3 (1.04) | 4.5% |
| 4 (1.33) | 6.6% |
| 5 (1.94) | 11.3% |

- **t = 0** in the charts is its order's arrival at Predict (settlement id - 150 ms hold - 34 ms, the fire clock); it decided earlier by its own network time (unknown; small if it sits near Predict).
- **Different from ordinary moments, not from look-alikes:** our model scores its fires 7.2% on average against 2.5% for random moments, so it does see the picture; the ordinary moments that look most like its fires score 5.5% and move 5.8% of the time. The nearest look-alike is closer to a fire (median distance 0.71) than the nearest other fire (0.96), and the closest fifth of look-alikes move least: the picture is common, the move is rare.
- **The chart:** the typical fire (imbalance +0.79) and its two nearest look-alikes (imbalance +0.75 and +0.86, the same day): a big bid against a 1-2 BTC ask in all three; neither look-alike moved (its 20 look-alikes: 15%). The fire's last second is busier (the ask emptying more than once, bids posted and pulled, the price stepping up); those are in SIGNAL_VS_NOISE's 298 inputs (1 s / 5 s activity and returns), where the fire look predicts moves at AUC 0.50.
- **By day:** 10-31 53% vs 2.9%; 11-01 54% vs 2.7%; 11-02 66% vs 7.7%.
- **Reading:** the top taker fires at a picture that is common in our data and mostly harmless; what tells it which ones will move is not in what we record (SIGNAL_VS_NOISE).
<!-- /VISUAL_TWINS_20261127_CLAUDE -->
<!-- SIGNAL_VS_NOISE_20261127_CLAUDE -->
## 2026-11-27 — signal vs noise: at the same public score a Binance move follows the top taker's fires 61% of the time and look-alike moments 7.8%; its fires do look different (held-out AUC 0.75: more imbalance building, the far side withdrawn and not refilled, the near side growing), but that look predicts moves at ordinary moments no better than chance (AUC 0.50); all 298 inputs filter our noise little better than the score (top 0.1%: 47% vs 41%, 234 moments)

[signal_vs_noise](reviews/take_reprice_20261125/signal_vs_noise.json), [chart](reviews/take_reprice_20261125/signal_vs_noise_chart.html) (public_score3's decision moments, no Binance move their way in the previous 300 ms: the top taker's 4,425 fires (t = its order's arrival at Predict; the fire sets of the complete markets, 10-31 to 11-02) and 232,001 random moments (86 with a repeated key dropped); 298 inputs from public_score v2 / v3, growth_dyn and norm_windows (9,762 rows without norm_windows' inputs); look-alikes = each fire's 5 random moments of the same day and direction within 30 min with the nearest held-out public score (median score gap 0.0001); declared before the run). USER: "So they react to Orderbook dynamics, and filter out the noise, an you show me a typical signal they extract and a normal one without the signal, can we check deeply whether there is any difference, is it possible for us to filter out the noise in normal conditions as well". Consumed days, point estimates.

| day | fires | move within 300 ms after its fires | after its look-alikes (same score) |
|---|---:|---:|---:|
| 10-31 | 849 | 53.5% | 4.0% |
| 11-01 | 847 | 53.6% | 4.3% |
| 11-02 | 2,729 | 66.0% | 10.1% |
| all | 4,425 | 61.2% | 7.8% (random moments 2.5%) |

| input (one of each kind) | AUC, fires vs look-alikes | median: fires | look-alikes | random moments |
|---|---:|---:|---:|---:|
| imbalance change over 300 ms (against its last 2 min) | 0.634 | +0.179 | +0.007 | -0.000 |
| far side withdrawn, net, 300 ms | 0.625 | +0.056 | +0.000 | -0.001 |
| far side size change over 300 ms (against its last 2 min) | 0.385 | -0.079 | -0.004 | -0.001 |
| far side refilled / taken away (against its last 2 min) | 0.387 | -0.719 | -0.260 | -0.125 |
| near side size change over 300 ms (against its last 5 min) | 0.613 | +0.018 | +0.001 | -0.000 |
| near side added / taken away, 300 ms | 0.612 | +0.194 | +0.003 | +0.000 |

| at random moments, held out | AUC for a move | precision, top 1% (moments) | precision, top 0.1% (moments) | its fires above the top-1% line |
|---|---:|---:|---:|---:|
| public score v3 (60 inputs) | 0.839 | 27.6% (2,322) | 40.6% (234) | 7.4% |
| trees on all 298 inputs | 0.848 | 28.4% (2,322) | 47.0% (234) | 8.2% |
| fire-likeness (trees: fires vs look-alikes) | 0.501 | 5.5% (2,322) | 6.8% (234) | |
| the top taker's fires | | | | 61.2% move (4,425 fires) |

- **The fires look different:** 192 of 298 inputs separate fires from their look-alikes beyond the shuffle null (95th percentile |AUC - 0.5| = 0.017, 200 draws), all of them the build-up already known (SMART_FACTORS): imbalance rising, the far side withdrawn and not refilled, the near side growing. Together, trees tell fires from look-alikes at held-out AUC 0.748 (SE 0.004; shuffled labels 0.501).
- **But the look is not the signal:** trained to find fire-like moments, the same trees rank moves at ordinary moments at AUC 0.501; inside the score's top 5% (17.0% move), picking the top fifth by fire-likeness gives 20.5%, by the score 27.6%. The build-up is where it fires, not what tells it which build-ups will move.
- **Filtering our own noise:** trees on every input rank moves at AUC 0.848 (score 0.839); top 1% 28.4% vs 27.6%, top 0.1% 47.0% vs 40.6% on 234 moments over four days, against its 61.2% on 4,425 fires over three.
- **The chart:** the fire nearest the median fire on nine key book inputs, its nearest look-alike without a move and the most ordinary random moment: the fire's ask (the far side of an up bet) thins to under 0.1 BTC more than once against a 10-30 BTC bid, the price had stepped up before and moves 6 ms after its order reaches Predict; the look-alike's ask never empties.
- **Reading:** what lets the top taker filter is not in the data we record (Binance futures book and trades, nine venues' trades, Predict): candidates stay the Binance spot book, other venues' books, or seeing the same book earlier from a closer location (FIRE_INFO). Its fire set is the complete-market subset: CHEAP_SIDE_ALL's selection bears mainly on Predict outcomes; its effect on these 300 ms Binance moves is untested.
<!-- /SIGNAL_VS_NOISE_20261127_CLAUDE -->
<!-- DRIFT_VALUE_20261127_CLAUDE -->
## 2026-11-27 — BTC's drift and the time left as a fair value (Phi(drift / (vol sqrt(time left)))): Predict already prices it (rank correlation 0.97; Predict's mid is the better calibrated, Brier 0.163 vs 0.167); the gap between them predicts nothing (rank correlation 0.004 with the 1 s move); drift inputs do not help the 1 s take; models of the settlement outcome pick sides near 60c with 2-3 min left that gained +1.4c to +5.3c held (weak, untested)

[drift_value](reviews/take_reprice_20261125/drift_value.json) (REGIME_TAKES' 201,847 moments on every market, 201,119 with a volatility; Binance spot 100 ms late against the registry start; REGIME_TAKES' 30 s-return volatility; TAKE_MODEL's take at 172 ms; REGIME_TAKES reproduced; declared before the run). USER: "You mean other takers lead 85ms, and their signal is much better than ours? How do we integrate price drift and remaining time". The fair value FV = 100 x Phi(z), z = drift / (vol x sqrt(time left)); Predict should move delta = 100 phi(z) / (vol sqrt(time left)) cents per bp of BTC: the same drift matters more as time runs out and near the start price. REPRICE fired on FV's 250 ms change (futures-based); the take model had never had FV. Consumed days, point estimates.

| price bucket (Up) | fair value: mean / Up won | Predict mid: mean / Up won |
|---|---:|---:|
| 0-10c | 4.0c / 4.4% | 4.7c / 3.9% |
| 10-20c | 15.0c / 12.5% | 15.0c / 11.3% |
| 20-35c | 28.0c / 24.1% | 27.7c / 24.8% |
| 35-65c | 49.9c / 50.1% | 49.9c / 49.7% |
| 65-80c | 72.0c / 75.0% | 72.1c / 72.7% |
| 80-90c | 84.9c / 84.9% | 85.1c / 85.9% |
| 90-100c | 96.1c / 96.8% | 95.3c / 96.5% |

| fair value minus Predict, quintile (mean) | taken, valued 1 s after the match | held to settlement (days > 0) |
|---|---:|---:|
| 1 (-9.3c) | -1.06c | -2.15c (0) |
| 2 (-2.9c) | -1.04c | -1.91c (0) |
| 3 (+0.1c) | -0.98c | -0.92c (0) |
| 4 (+3.0c) | -1.07c | -0.30c (2) |
| 5 (+9.5c) | -1.11c | -0.49c (2) |

| model (leave-one-day-out), target | rank correlation | top 1% at the known best (filled; days > 0) | every shown level | markets |
|---|---:|---:|---:|---:|
| TAKE_MODEL's 79 inputs, 1 s markout | 0.354 | -0.06c (19%; 0) | -0.69c | 833 |
| 79 + the 9 drift inputs, 1 s markout | 0.355 | -0.05c (19%; 2) | -0.70c | 834 |
| TAKE_MODEL's 79 inputs, settlement | 0.067 | +1.36c (80%; 3) | +1.67c | 535 |
| 79 + the 9 drift inputs, settlement | 0.058 | +5.25c (80%; 3) | +6.12c | 436 |
| the 9 drift inputs alone, settlement | 0.052 | +4.45c (82%; 4) | +5.60c | 276 |
| Predict's price + time left + the 9, settlement | 0.053 | +3.16c (82%; 4) | +3.80c | 297 |

- **Predict already prices drift and time left:** its mid ranks with FV at 0.968 and is better calibrated on every day (Brier by day: Predict 0.158, 0.154, 0.159, 0.180; FV 0.161, 0.160, 0.166, 0.181). Where FV says Predict is cheapest (top 1% by the gap, +25.6c), taking loses (-1.24c at 1 s, -2.41c held; top 5% -1.10c held): FV is the worse price there.
- **The 1 s race:** the 9 drift inputs change the rank correlation 0.354 → 0.355 and the top 1% -0.06c → -0.05c: no help (REPRICE's own use of FV lost to the speed bump, 11-25).
- **The one positive, weak:** trained on the settlement outcome, every model's top 1% gained held to settlement (+1.36c to +5.25c; 276-535 markets; medians 56-60c, 139-193 s left; all moments -2.15c to -0.30c by gap quintile). 10 of the 30 cells pass the declared rule, all of them settlement models (correlated: they pick similar moments). Settlement values are one binary outcome per market over a few hundred markets and four days; the direct FV gap shows nothing; found among 30 cells: a lead to test on untouched days, not a result.
- **Defect (readout only):** the rank correlation of Predict's lag (FV's 1 s change minus Predict's) with the 1 s move came out undefined (rows without a 1 s Predict move not dropped); the lag is among the model inputs above.
<!-- /DRIFT_VALUE_20261127_CLAUDE -->
<!-- REGIME_TAKES_20261127_CLAUDE -->
## 2026-11-27 — no market regime makes taking pay: on every market, by taking rate, the top takers' activity, BTC volatility, Predict's spread and book activity (quintiles, known at the decision), random takes lose -1.1c and the model's top 1% nets -0.33c to +0.05c at the known best in every quintile; 2 of 180 cells pass at noise size (a time-roll null expects up to 2); regime inputs do not help the model (0.354 → 0.355)

[regime_takes](reviews/take_reprice_20261125/regime_takes.json) (public_score3's random moments in every market of the four consumed days, any path status: 201,847 moments; TAKE_MODEL's take at our 172 ms path, valued 1 s after the match; TAKE_MODEL's 66,353 rows recomputed with 0 differences; regimes from data known at the decision: WS-visible fills only, BTC spot 100 ms late; declared before the run, quintiles over all moments). USER: "If the model can't generalize, maybe it is the market regime issue, some market regime is better for taking, we can also check the taking rate, etc to consider market regime, what do you think"; "Ok go". Consumed days, point estimates.

| takes (all markets, 172 ms, value 1 s after the match) | rank correlation | at the known best (filled) | known best + 3c | every shown level | days > 0 at the known best |
|---|---:|---:|---:|---:|---:|
| every moment (random takes) | | -1.05c (89%) | -1.18c | -1.20c | 0 of 4 |
| model's top 1%, TAKE_MODEL's 79 inputs | 0.354 | -0.06c (19%) | -0.48c | -0.69c | 0 of 4 |
| model's top 1%, + 6 regime inputs | 0.355 | -0.11c (19%) | -0.57c | -0.77c | 0 of 4 |

| regime (quintile means low → high) | model top 1% at the known best, q1 / q2 / q3 / q4 / q5 (days > 0) | filled, q1 → q5 | move its way, q1 → q5 | random takes, q1 → q5 |
|---|---|---:|---:|---:|
| taking rate, last 60 s (orders / min): 63.8 → 236 | -0.11c (1) / -0.13c (0) / -0.11c (0) / -0.03c (1) / -0.03c (0) | 36% → 14% | +1.92c → +3.58c | -1.01c → -1.13c |
| taking rate, last 5 min: 75.5 → 214 | -0.09c (1) / -0.16c (0) / -0.22c (0) / -0.01c (1) / -0.05c (0) | 30% → 13% | +2.08c → +3.29c | -1.03c → -1.10c |
| top ten takers' rate, last 5 min (in-sample identities): 9.15 → 38.3 | -0.11c (0) / -0.17c (0) / -0.21c (1) / +0.04c (3) / -0.08c (0) | 25% → 14% | +2.08c → +2.87c | -1.02c → -1.12c |
| BTC volatility, 15 min (bps / sqrt s): 0.161 → 0.754 | -0.33c (1) / -0.16c (1) / -0.17c (2) / -0.05c (1) / -0.03c (1) | 30% → 15% | +2.03c → +2.92c | -1.03c → -1.06c |
| Predict's spread, last 60 s: 1.01 → 1.17 | -0.09c (0) / +0.00c (2) / +0.02c (2) / +0.05c (3) / -0.23c (0) | 34% → 19% | +1.65c → +3.32c | -0.93c → -1.12c |
| Predict's book updates, last 60 s (per s): 15.4 → 19.7 | -0.16c (1) / -0.29c (1) / -0.07c (0) / -0.00c (2) / -0.17c (0) | 45% → 14% | +1.61c → +3.35c | -0.85c → -1.15c |

- **Verdict:** 2 of 180 cells (6 regimes x 5 quintiles x random / model x 3 limits) pass the declared rule (> 0 pooled, >= 3 of 4 days, >= 150 orders): top10_rate_300s quintile 4, the model's top 1% at the known best: +0.04c on 401 orders, 3 of 4 days; spread_60s quintile 4, the model's top 1% at the known best: +0.05c on 390 orders, 3 of 4 days. Rolling each day's regime values in time (200 draws) gives 0.88 such cells on average, 95th percentile 2: the regimes do not beat chance.
- **The same trade-off in every regime:** where taking is quiet the model's picks fill more but the price moves less (taking rate, last 60 s: filled 36% → 14%, move +1.92c → +3.58c from the quietest to the busiest fifth). Quiet periods give fills without the move, busy periods the move without fills; no regime gives both to a 172 ms take.
- **The 1 s result now on every market:** CHEAP_SIDE_ALL's caveat (the 1 s conclusion measured on outcome-selected markets) is closed: on all markets the model's top 1% nets -0.06c at the known best and -0.69c paying through every level, random takes -1.05c.
- **Limits:** the top ten takers were ranked by profit on these same days (that regime is in-sample); quintile edges pooled over the four days; a regime measured over minutes cannot see the 100-300 ms build-up the top taker trades on (SMART_FACTORS), which the model already has.
<!-- /REGIME_TAKES_20261127_CLAUDE -->
<!-- CHEAP_SIDE_ALL_20261127_CLAUDE -->
## 2026-11-27 — CORRECTION: the cheap-side edge is an artifact of the 'complete' markets: 'complete' needs a two-sided book at the window's end, which keeps windows where BTC ends near its start (end move sd 1.6 bps vs 9.8 bps for the other 819 markets); on all 1,151 markets sides bought at 5.1c won 3.5% and lose held (-1.6c) and sold back after 30 s (-0.9c); CORRECTS TAKE_MARKOUT (5 s / 30 s), TAKE_MARKOUT_EXIT, TAKE_MARKOUT_LONGSHOT, PREDICT_INPUTS (30 s / settlement)

[cheap_side_all](reviews/take_reprice_20261125/cheap_side_all.json) (public_score3's random moments in every market of the four consumed days whose recorded path holds the decision and the match: 202,814 moments; TAKE_MODEL's take at 172 ms; settlement from the registry; the complete markets' TAKE_MODEL rows reproduce TAKE_MARKOUT_LONGSHOT exactly; declared before the run). USER: "We check the btc price drift,". Found while checking BTC's drift: Binance spot at each window's start equals the registry's start price and its sign at the end matches the outcome, so the window's BTC move is exact, and it shows the selection.

| markets | count | moments | BTC end move against the start: median abs / sd |
|---|---:|---:|---:|
| 'complete' (the population used) | 332 | 66,605 | 1.0 / 1.6 bps |
| the other markets | 819 | 136,209 | 5.9 / 9.8 bps |
| all markets | 1,151 | 202,814 | 4.2 / 8.3 bps |

| side bought at the known best | markets | price paid | won | held to settlement (days > 0) | sold back after 30 s (days > 0) |
|---|---|---:|---:|---:|---:|
| under 10c | 'complete' (the population used) | 6.0c | 15.8% | +8.56c (4) | +5.63c (4) |
| 10-20c | 'complete' (the population used) | 15.6c | 26.9% | +9.66c (4) | +1.89c (4) |
| under 10c | the other markets | 4.9c | 1.1% | -3.74c (0) | -1.94c (0) |
| 10-20c | the other markets | 15.2c | 6.5% | -8.24c (0) | -3.65c (0) |
| under 10c | all markets | 5.1c | 3.5% | -1.61c (1) | -0.94c (0) |
| 10-20c | all markets | 15.3c | 12.2% | -3.06c (1) | -2.20c (0) |

| side price bucket (all markets) | price paid | won, over moments | won, over market sides (n) |
|---|---:|---:|---:|
| 0-10c | 5.1c | 3.5% | 6.2% (1,107) |
| 10-20c | 15.3c | 12.2% | 15.2% (1,221) |
| 20-35c | 28.1c | 25.6% | 29.4% (1,529) |
| 35-65c | 50.2c | 49.4% | 50.0% (2,265) |
| 65-80c | 72.5c | 73.5% | 70.5% (1,517) |
| 80-90c | 85.5c | 87.1% | 84.7% (1,214) |
| 90-100c | 96.0c | 96.4% | 94.0% (1,103) |

- **The selection:** a path is 'complete' only with a valid two-sided mark within 1 s of the window's end (vm_path). A decided window's book goes one-sided or stops updating ('no end mark' or 'truncated'), so the complete markets are the close finishes. In them a side that was cheap earlier often came back: TAKE_MARKOUT_LONGSHOT's "cheap sides won 16%" is that selection, not mispricing.
- **On all markets** prices are about calibrated with a slight longshot tilt: sides under 10c won less than they cost (3.5% for 5.1c over moments; 6.2% over market sides). Cheap Up held -1.49c, cheap Down -1.72c; sold back after 30 s -0.93c / -0.95c; outside the complete markets every day is negative.
- **Withdrawn:** TAKE_MARKOUT's 5 s / 30 s results (the 30 s model's paying picks, the cheap-side recovery), TAKE_MARKOUT_EXIT's paying cells, TAKE_MARKOUT_LONGSHOT, and PREDICT_INPUTS' reading that Predict's price level carries an edge at 30 s and settlement (its rank correlations there were measured on the selected markets). TAKE_MARKOUT's 1 s result (slippage does not rescue the race) is not reversed by this, but its population is the same selected one.
- **Also on the complete population (to re-check before relying on them):** SCORE_REPLAY's ledgers at settlement, EXIT_OPTIONS' settlement values, the TAKE_MODEL family (1 s, less exposed), the reprice replays' complete-market lines. Results beyond a few seconds or at settlement are the most exposed.
- **Read note:** a status table printed while diagnosing included the replay summary's 20261103 rows (path statuses only; no prices or outcomes of that day were read).
<!-- /CHEAP_SIDE_ALL_20261127_CLAUDE -->
<!-- PREDICT_INPUTS_20261127_CLAUDE -->
## 2026-11-27 — how much the models use from Predict: 13 of the 79 inputs, and they carry most of the information: alone they reach 80% (1 s) to 94% (30 s) of the full model's held-out rank correlation; Predict's book leads at 1 s and 5 s, its price level at 30 s and settlement; Binance's factors add mostly at 1 s; unused: the window's start price, the price path, depth shape, pending orders, who trades, Polymarket's price (the 30 s / settlement reading CORRECTED in CHEAP_SIDE_ALL: measured on outcome-selected markets)

[predict_inputs](reviews/take_reprice_20261125/predict_inputs.json) (TAKE_MODEL's 66,353 moments and 79 inputs, TAKE_MARKOUT's targets at 172 ms; pinned trees, leave-one-day-out, the full model reproducing TAKE_MARKOUT's predictions; declared before the run). USER: "So if we consider predict fun market conditions, together with the factors, we can actually decide better, can you check how much information we are using from predict". Consumed days, point estimates.

**What we use from Predict (13 inputs):** its book at the decision (mid, spread, best-level and 5-level sizes on each side, the side's price, distance from 50, the mid's move over the last 1 s), time left, and three summaries of other takers' trades (fill-price move over 5 s, net share over 5 s, fills in the last 1 s; the top taker's own trades left out). The other 66 are Binance futures' book and flows and five other venues' prices and trade volumes.

Held-out rank correlation with the markout move (its way, after the match):

| inputs (count) | 1 s | 5 s | 30 s | settlement |
|---|---:|---:|---:|---:|
| all (79) | 0.327 | 0.127 | 0.096 | 0.123 |
| Predict only (13) | 0.260 | 0.108 | 0.090 | 0.134 |
| without Predict (66) | 0.243 | 0.107 | 0.046 | 0.044 |
| price level + time left (2) | -0.024 | -0.031 | 0.066 | 0.147 |
| all but other takers' trades (76) | 0.323 | 0.128 | 0.095 | 0.122 |

Top 1% by predicted edge, an order at the known best, value per intended share (days > 0):

| inputs | 1 s: sold back after 1 s | 5 s: sold back after 5 s | 30 s: sold back after 30 s | settlement: held |
|---|---:|---:|---:|---:|
| all | -0.25c (0) | +0.30c (2) | +4.79c (4) | +4.68c (2) |
| Predict only | -0.69c (0) | -0.42c (1) | +4.70c (4) | +11.35c (3) |
| without Predict | -0.38c (0) | -0.34c (0) | -0.20c (3) | +5.28c (4) |
| price level + time left | -1.33c (0) | -0.03c (2) | +3.95c (4) | +11.41c (4) |
| all but other takers' trades | -0.27c (0) | +0.13c (2) | +4.37c (4) | +4.22c (2) |

Drop in held-out rank correlation when a family is shuffled (the full model):

| family (inputs) | 1 s | 5 s | 30 s | settlement |
|---|---:|---:|---:|---:|
| Predict's book at the decision (spread, best and 5-level sizes) (5) | +0.142 | +0.065 | +0.017 | +0.002 |
| Predict's price level (mid, side's price, distance from 50) (3) | -0.002 | -0.011 | +0.078 | +0.109 |
| time left (1) | +0.005 | +0.000 | -0.008 | +0.003 |
| Predict's mid, 1 s move (1) | +0.002 | +0.001 | +0.001 | -0.000 |
| other takers' trades on Predict (3) | +0.005 | +0.004 | -0.001 | +0.000 |
| Binance flows (adds, cancels, trades, rates) (31) | +0.087 | +0.034 | +0.007 | +0.003 |
| Binance deep book (9) | +0.016 | +0.006 | +0.004 | -0.001 |
| Binance best level (6) | +0.002 | +0.008 | -0.006 | +0.002 |
| other venues (20) | +0.013 | +0.004 | +0.018 | +0.009 |
| control: every input shuffled | +0.329 | +0.127 | +0.094 | +0.126 |

- **Predict already carries most of it:** Predict's 13 inputs alone reach 80% / 85% / 94% / 109% of the full model's rank correlation (1 s / 5 s / 30 s / settlement). At 1 s and 5 s Predict's book is the most informative family; at 30 s and settlement its price level is nearly all of it: price level + time left alone pick takes worth +3.95c sold back after 30 s (4 of 4 days) and +11.41c held (4 of 4): TAKE_MARKOUT's cheap sides.
- **Binance's factors add mostly at 1 s** (+0.067 rank correlation on top of Predict's; 5 s +0.019; 30 s +0.006), and at 1 s nothing pays (TAKE_MARKOUT: the race). At settlement the full model ranks worse than price level + time left: the extra inputs fit noise there.
- **Timing caveat, no effect here:** the three trade inputs use fills on the venue's match clock, and 16-48% of the volume (by day) is REST trades timed afterwards from book drops (WS-timed 51-57%): not all known at the decision. Without them the rank correlation moves by at most 0.004. They need rebuilding on the receipt clock before any live use.
- **In our data, not used:** depth shape (levels 2-5 one by one), the book's order count and pending (held) orders on each side (books' pend_bid / pend_ask; pend_inc); the book's own changes over time (adds, cancels, refills, quote ages), where the price has been this window (range, swings, time at the current level; only the 1 s move is used); who trades (each fill's maker and taker codes, sizes; the top takers' recent activity); the window's start price (registry), so nothing compares Predict's price with where BTC stands against the start (the price BTC implies); Polymarket's price for the same window.
- **Reading:** Predict's market conditions are already the main input; what is missing is how they relate to BTC (the start price) and their history within the window. Those are the candidates for deciding better, most of all at 30 s and settlement, where the cheap-side effect lives (development evidence; untouched days needed).
<!-- /PREDICT_INPUTS_20261127_CLAUDE -->
<!-- TAKE_MARKOUT_20261127_CLAUDE -->
## 2026-11-27 — the markout price as the target, slippage to get filled: at our 1 s markout paying through fills more but costs more than it gains (top 1%: filled 22% → 100%, -0.02c → -0.70c per intended share); trained on the 30 s markout the model picks cheap sides late in the window, which pay even sold back 30 s later through the speed bump (+4.8c, every day): on these days Predict's cheap sides won far more often than their price (bought at 6.0c, won 16%); found after looking (5 s / 30 s parts CORRECTED in CHEAP_SIDE_ALL: a population artifact)

[take_markout](reviews/take_reprice_20261125/take_markout.json), [take_markout_exit](reviews/take_reprice_20261125/take_markout_exit.json), [take_markout_longshot](reviews/take_reprice_20261125/take_markout_longshot.json) (TAKE_MODEL's 66,353 moments and features, the same rows: labels recomputed with 0 differences from TAKE_MODEL's, TAKE_MODEL_WHY's top 1% reproduced; a 50-share IOC at our 172 ms path, TAKE_MODEL's walk of the venue book at the match; per intended share, misses 0; declared before each run, the longshot readout found after looking). USER: "1. We can get slippage to fill the taker order, 2. The training target is the mark out price". Consumed days, point estimates (G = 4).

**1. The 1 s markout as the target, with slippage.** Trained on the Predict mid's move from the decision to 1 s after the match (rank correlation on unseen days 0.33), the top 1% by predicted edge sees the price move +2.94c its way (+1.86c beyond the known best's half spread and fee, if it could be bought there):

| order limit (top 1% by predicted markout edge, unseen day) | filled | move from the known best (per filled share) | slippage above it | fee | value per intended share | days > 0 | pessimistic book |
|---|---:|---:|---:|---:|---:|---:|---:|
| at the known best | 22% | +0.24c | -0.06c | +0.38c | -0.02c | 2 of 4 | -0.06c |
| known best + 1c | 46% | +0.55c | +0.49c | +0.43c | -0.17c | 0 of 4 | -0.22c |
| + 3c | 76% | +1.29c | +1.27c | +0.49c | -0.36c | 0 of 4 | -0.49c |
| + 5c | 88% | +1.60c | +1.69c | +0.51c | -0.52c | 0 of 4 | -0.68c |
| + 10c | 98% | +2.05c | +2.27c | +0.52c | -0.72c | 0 of 4 | -0.93c |
| every shown level | 100% | +2.37c | +2.54c | +0.53c | -0.70c | 0 of 4 | -0.90c |
| up to the predicted markout (adaptive) | 52% | +0.70c | +0.70c | +0.44c | -0.23c | 0 of 4 | -0.29c |

- **Why slippage does not help:** each extra cent buys a level that has already moved: at every shown level the move per filled share is +2.37c, the slippage +2.54c, the fee +0.53c. By the time the order matches, the book has repriced to the move. The same at 152 ms (every level -0.67c). The pessimistic book (a quote missing from the next snapshot counts as gone) is worse at every limit.
- **Comparators (top 1%, at the known best / every level / adaptive):** hindsight +8.87c / +12.99c / +13.16c; in-sample +0.45c / +0.51c / +0.61c; the Binance-move score -0.54c / -1.11c; random -1.16c / -1.35c (200 draws, 97.5th percentile -0.95c). 1 of the 80 held-out cells passes the declared rule (> 0 pooled, >= 3 of 4 days, >= 150 orders): the top 0.3% at the known best, +0.06c per intended share on 199 orders (fill 12%), noise-sized.

**2. Longer markouts.** The same model trained on the 5 s and 30 s markout picks something else: cheap sides late in the window. The 30 s picks pay even when sold back; the 5 s picks pay at the mid and at settlement, not sold back (sold back = a second 50-share IOC decided h after the match, through the same speed bump, fee per level):

| markout trained on | its picks: side price, time left (medians) | order | filled | value at the mid after h (days > 0) | sold back after h through the speed bump | held to settlement | spread after h, median / p90 |
|---|---|---|---:|---:|---:|---:|---:|
| 1 s | 40.0c, 91 s | at the known best | 22% | -0.02c (2) | -0.25c (0) | +2.50c (4) | 1c / 2c |
| 1 s | 40.0c, 91 s | every shown level | 100% | -0.70c (0) | -2.07c (0) | +3.40c (4) | 1c / 2c |
| 5 s | 8.5c, 27 s | at the known best | 55% | +1.02c (3) | +0.30c (2) | +3.46c (3) | 1c / 4c |
| 5 s | 8.5c, 27 s | every shown level | 100% | +0.98c (3) | -0.60c (2) | +3.69c (2) | 1c / 4c |
| 30 s | 8.5c, 48 s | at the known best | 82% | +6.31c (4) | +4.79c (4) | +5.87c (3) | 1c / 4c |
| 30 s | 8.5c, 48 s | every shown level | 100% | +6.96c (4) | +4.99c (4) | +6.83c (3) | 1c / 4c |

- Every moment the 30 s model predicts positive (19,113): sold back after 30 s +0.63c at the known best (4 of 4 days, filled 86%), held +5.93c. Slippage is not needed: at the known best the 30 s picks fill 82%. The spread after 30 s is 1c (median) for them, so the mid is not the cause. Held to settlement even the 1 s picks gain, as random takes did in EXIT_OPTIONS: settlement values carry the days' outcomes (binary per market, noisy).

**3. No model: cheap sides recover.** A take of the side priced under 10c at the known best:

| side bought at the known best (no model) | moments | markets | sold back after 30 s | days > 0 | markets > 0 | ten largest markets' share | held to settlement |
|---|---:|---:|---:|---:|---:|---:|---:|
| Up (YES) under 10c | 1,071 | 74 | +6.07c | 4 of 4 | 70% | 61% | +9.31c (4 of 4) |
| Down (NO) under 10c | 1,085 | 98 | +5.51c | 4 of 4 | 58% | 57% | +8.31c (4 of 4) |

| side price bucket | price paid (mean) | won, over moments | won, over market sides (n) |
|---|---:|---:|---:|
| 0-10c | 6.0c | 16.0% | 17.1% (296) |
| 10-20c | 15.6c | 26.9% | 27.2% (369) |
| 20-35c | 28.3c | 35.4% | 39.8% (508) |
| 35-65c | 50.2c | 49.6% | 50.0% (660) |
| 65-80c | 72.3c | 63.3% | 60.0% (503) |
| 80-90c | 85.2c | 71.8% | 72.6% (370) |
| 90-100c | 95.2c | 84.0% | 83.3% (296) |

- **Calibration on these days:** prices are overconfident at both ends: cheap sides won about 2.7x their price, sides bought at 95.2c won 84.0%. The 30 s recovery of sides under 10c holds from 30 to 200 s before the end (sold back after 30 s: +7.57c / +4.38c / +6.31c for 0-60 / 60-120 / 120-200 s left; 200-300 s 59 moments). Tie markets (8 of 332, paid 50c) change the cheap sides' settlement value by under 0.2c.
- **Limits:** found after looking on four consumed days (the price table came out of TAKE_MARKOUT_EXIT), not a test. The moments overlap within markets: the cheap cells rest on 74 / 98 markets, the ten largest carry 61% / 57% of the value (a few big reversals carry much of it). A 50-share take at 6c is $3: the size is the depth at those prices, measured only in the 5 shown levels, with no impact of our own orders. It needs untouched days (forward days are the USER's call).
- **Reading:** for the 150 ms race neither the markout target nor slippage helps: what we predict is already in the book when the order matches. Separately, a slow effect on these days: Predict's cheap sides were underpriced and recovered within 30 s. It plays out over tens of seconds, not the 150 ms race, and pays at the known best (no slippage needed).
<!-- /TAKE_MARKOUT_20261127_CLAUDE -->
<!-- TAKE_MODEL_WHY_20261126_CLAUDE -->
## 2026-11-26 — why the take model does not generalise: the in-sample profit grows with model size (-0.06c linear to +4.69c large trees) while every model loses on unseen data, even on other markets of the same day (-0.19c): it fits noise; what does generalise is Predict's next move (top 1% by predicted move: +3.2c its way) and the fill, but they oppose each other: where the move is predicted our take fills 20% and nets -0.18c

[take_model_why](reviews/take_reprice_20261125/take_model_why.json) (TAKE_MODEL's 66,353 labelled moments, features and target (the take at our 172 ms path, c per intended share); declared before the run). USER: "Can you check why it can't generalize on untouched data". The held-out days are consumed days the model was not trained on, not untouched data.

| model | top 1%, fitted and scored on the same days | top 1%, on a day it has not seen | rank correlation, same days / unseen day |
|---|---:|---:|---:|
| ridge (linear) | -0.06c | -0.13c | 0.36 / 0.35 |
| small trees (4 leaves) | +0.01c | -0.14c | 0.42 / 0.40 |
| trees as used (15 leaves) | +0.99c | -0.04c | 0.47 / 0.42 |
| large trees (63 leaves, 800 rounds) | +4.69c | -0.21c | 0.54 / 0.41 |

| trained on \ scored on | 10-23 | 10-31 | 11-01 | 11-02 |
|---|---:|---:|---:|---:|
| 10-23 | +1.98c | -0.25c | -0.34c | -0.28c |
| 10-31 | -0.22c | +2.86c | -0.29c | -0.51c |
| 11-01 | +0.11c | -0.11c | +1.27c | -0.07c |
| 11-02 | +0.17c | -0.47c | -0.32c | +4.27c |

- **Not a change between days:** within each day, a model trained on half the markets nets -0.19c on the other half (by day 10-23 -0.27c, 10-31 -0.12c, 11-01 -0.44c, 11-02 +0.03c). Simple models find no paying takes even on their own training data; only large models do, and only there. The top 1% is spread over 259 of 332 markets in-sample (ten largest 12%), 222 held out: not a few memorised markets but noise fitted everywhere.
- **What generalises (unseen days):** the fill (rank correlation 0.56) and the Predict mid's move from the decision to 1 s after the match (0.33; the top 1% by predicted move moves +3.2c our way, all moments -0.08c, hindsight's top 1% +16.2c). Value 0.42, from the fill and spread cost.
- **Why the two do not add up:** at the moments with the largest predicted move, our take fills 20% of the time (all moments 87%) and nets -0.18c: when the move is coming the quote leaves before our order matches (pulled, or taken by orders already waiting), and when the quote stays, the move mostly does not come. A paying take needs both, and that joint event is the race we lose by ~85 ms (TIMELINE).
- **Reading:** more data, other models or regularisation will not fix this: the public data does predict Predict's next move, but not in a way a 172 ms (or 152 ms) take can collect.
<!-- /TAKE_MODEL_WHY_20261126_CLAUDE -->
<!-- TAKE_MODEL_INSAMPLE_20261126_CLAUDE -->
## 2026-11-26 — the take model in hindsight: fitted and scored on the same days its top 1% nets +0.99c (+1.3 to +4.3c fitted per day); on a day it has not seen -0.04c: memorisation, not signal; perfect foresight's top 1% is worth +11.5c

[take_model_insample](reviews/take_reprice_20261125/take_model_insample.json) (TAKE_MODEL's labels, features and settings; target: the take at our 172 ms path; declared before the run). USER: "You mean even in sample, the performance is not good". Consumed days.

| ranking the moments by | top 1% | top 0.3% | top 0.1% |
|---|---:|---:|---:|
| perfect hindsight (the realised value itself) | +11.5c | +18.5c | +26.1c |
| the model, fitted and scored on the same four days (in-sample) | +0.99c (fill 23%) | +2.11c | +4.18c |
| the model on a day it was not trained on (leave-one-day-out) | -0.04c | -0.22c | -0.22c |

- **Per day, fitted and scored on that day (top 1%):** 10-23 +1.98c, 10-31 +2.86c, 11-01 +1.27c, 11-02 +4.27c. At 152 ms: in-sample top 1% +1.29c, leave-one-day-out -0.03c.
- **Reading:** paying moments exist (hindsight +12c a share in the top 1%), and the trees can fit them on the days they were trained on, but what they fit does not carry to another day: the leave-one-day-out figure is the honest one.
<!-- /TAKE_MODEL_INSAMPLE_20261126_CLAUDE -->
<!-- TAKE_MODEL_20261126_CLAUDE -->
## 2026-11-26 — a predictor trained on the take's own outcome under Predict's rules finds no paying takes: its top 1% of moments nets -0.04c per intended share (all moments -1.15c), by choosing moments where the take mostly does not fill (26%); the same with a 2 ms network; no harness replay (declared rule)

[take_model](reviews/take_reprice_20261125/take_model.json) (public_score3's random moments, both directions, inside the 332 complete markets' recorded paths: 66,353 labelled; outside the path 925, invalid known book 161, no mid after 60; target = a 50-share IOC decided at the moment + 3.5 ms at the best known, matched against the venue book after the network and the 150 ms hold, valued 1 s after the match net of fee, no fill = 0, c per intended share; trees with public_score's pinned settings on 79 features (state, v3 factors, Predict's book at the decision, NORM_WINDOWS' raw rates), leave-one-day-out; declared before the run). USER: "can we train a predictor to estimate 150ms later price ... or we use predict price as the target based on our factors". Consumed days, all seen: development evidence.

| take decided now, matched after | all moments | model's top 1% | top 0.3% | top 0.1% | Binance-move score's top 1% | random 1% |
|---|---:|---:|---:|---:|---:|---:|
| 172 ms (22 ms network, our path), limit = best | -1.15c (fill 87%) | -0.04c (fill 26%) | -0.22c | -0.22c (66) | -0.54c | -1.15c |
| 162 ms (12 ms network), limit = best | -1.15c (fill 87%) | -0.04c (fill 27%) | -0.09c | -0.05c (66) | -0.55c | -1.15c |
| 152 ms (2 ms network), limit = best | -1.16c (fill 87%) | -0.03c (fill 28%) | -0.16c | -0.13c (66) | -0.56c | -1.15c |
| 172 ms, limit = best + 3c | -1.32c (fill 99%) | -0.42c (fill 92%) | -0.23c | +0.27c (66) | -0.90c | -1.33c |

- **Label against the harness** (score_replay's 1,132 decisions, same limit and match time): same fill status 96.2%; the simple rule fills where the harness does not 43 times and never the reverse (slightly optimistic); same price 98.4% of joint fills.
- **What the model picks:** its top 1% has a far-side best of median 15 shares (all moments 239) and our side's price median 38.5c (all 49.5c): it learns where a take will lose least, mostly where little can fill (-0.15c per filled share). Rank correlation of prediction and outcome 0.42. Top 1% by day: 10-23 +0.05c, 10-31 -0.21c, 11-01 -0.10c, 11-02 -0.14c.
- **The 150 ms Binance price as target** is what the public score predicts (a Binance move within 300 ms): its top 1% nets -0.54c here and lost in the full replay (SCORE_REPLAY).
- **Reading:** with everything we measure, a take at our latency (and at 2 ms) cannot be timed to pay: Predict's price after our match does not move our way by more than the spread and fee. The declared condition for a harness replay (a positive top-1% value on the simplified, slightly optimistic target) is not met.
<!-- /TAKE_MODEL_20261126_CLAUDE -->
<!-- NORM_WINDOWS_20261126_CLAUDE -->
## 2026-11-26 — longer normal windows and z-scores: no gain for spotting the top taker's fires (the 30 s ratio is already the best of 30 s - 60 min for every flow); the imbalance against its own last 30 s separates better than the raw imbalance (0.685 vs 0.638), no better than the best factors; for predicting a move, normalising hurts: raw rates beat ratios

[norm_windows](reviews/take_reprice_20261125/norm_windows.json) (public_score3's points with fire_events' best-level events unchanged; 4,321 of the top taker's fires, 66,279 nearby moments, 222,425 random moments (5,461 followed by a move within 300 ms); one population for every version: the first hour of each day dropped; declared before the run). USER: "how do we get the normal rate, what's the window we use? Can we try longer window and see the effect". Separation = max(AUC, 1 - AUC). Consumed days, in-sample, point estimates.

- **How 'normal' was defined:** the same quantity's mean rate over (t - 30 s, t - 1 s], factor = log((rate over the last 300 ms + e) / (normal + e)); the imbalance and the size changes were not normalised. Tested here: the ratio against (t - B, t - 1 s] for B = 30 s, 2, 5, 15, 60 min, and z = (value - mean) / sd over the same baseline's 300 ms bins.

| factor (300 ms) | its fires vs nearby: raw | ratio to the 30 s normal (used so far) | best longer ratio | best z-score | a move within 300 ms (random moments): raw | ratio 30 s | best longer ratio | best z-score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| far-side refills | 0.519 | 0.525 | 0.521 (2m) | 0.524 (60m) | 0.527 | 0.547 | 0.539 (2m) | 0.622 (15m) |
| far-side cancels | 0.589 | 0.594 | 0.597 (15m) | 0.581 (60m) | 0.579 | 0.517 | 0.546 (60m) | 0.556 (5m) |
| trades its way | 0.528 | 0.564 | 0.539 (2m) | 0.532 (30s) | 0.592 | 0.572 | 0.548 (2m) | 0.561 (2m) |
| near-side new orders | 0.620 | 0.656 | 0.638 (2m) | 0.621 (30s) | 0.722 | 0.634 | 0.691 (60m) | 0.590 (60m) |
| near-side cancels | 0.541 | 0.568 | 0.551 (2m) | 0.553 (30s) | 0.704 | 0.627 | 0.675 (60m) | 0.587 (60m) |
| trades against it | 0.519 | 0.531 | 0.526 (15m) | 0.521 (30s) | 0.547 | 0.566 | 0.575 (2m) | 0.569 (5m) |
| all book activity | 0.575 | 0.598 | 0.588 (2m) | 0.587 (30s) | 0.693 | 0.555 | 0.614 (60m) | 0.583 (60m) |
| far replacement | 0.660 | 0.658 | 0.658 (60m) | - | 0.590 | 0.594 | 0.603 (60m) | - |
| near replacement | 0.630 | 0.632 | 0.628 (2m) | - | 0.545 | 0.500 | 0.524 (15m) | - |
| best-level imbalance | 0.638 | - | - | 0.685 (30s) | 0.757 | - | - | 0.750 (60m) |
| imbalance change 300 ms | 0.683 | - | - | 0.686 (15m) | 0.602 | - | - | 0.598 (60m) |
| far size change 300 ms | 0.678 | - | - | 0.678 (5m) | 0.612 | - | - | 0.607 (60m) |
| near size change 300 ms | 0.644 | - | - | 0.646 (60m) | 0.569 | - | - | 0.565 (60m) |

- **Spotting its fires:** the 30 s ratio is the best or tied for every flow (longer baselines lower it, e.g. near-side new orders 0.656 at 30 s, 0.628 at 60 min); z-scores are no better than ratios; the one gain is the imbalance against its own last 30 s (0.685; at 2 min 0.645), the same "change from just before" information as the imbalance change (0.683). Best of all versions 0.686.
- **Predicting a move at random moments:** raw rates beat their ratios (near-side new orders 0.722 vs 0.634, activity 0.693 vs 0.555; the raw imbalance 0.757); among ratios the longest baseline is best: a busy book moves more often, and a short baseline removes that level.
- **Reading:** the short baseline is right for what distinguishes its fires (a local change from the last seconds); longer windows or z-scores do not reveal more of it. A move predictor should keep the raw levels next to the normalised changes; timing, not prediction, remained our take line's limit (SCORE_REPLAY).
<!-- /NORM_WINDOWS_20261126_CLAUDE -->
<!-- COPY_LATENCY_20261126_CLAUDE -->
## 2026-11-26 — copying the top taker: a taker order shows nowhere public during its 150 ms hold; its first trace (the pending settlement in Predict's book) is stamped a median 201 ms after it reached Predict (p5 159); a copy can match no sooner than ~168 ms after the original (typically ~262 ms); the other top takers' orders sit mostly 0-150 ms after its (too early to be copies)

From recorded outputs (info2 / INFO_BATCH2 order lags, fire_times / FIRE_TIMING settlement-vs-websocket timing, fire_info / FIRE_INFO book-frame lag and round trip); no new data read. USER: "is it possible that there are copy takers, what's the minimal latency to copy others taking trade, can we see that when the taker order is in 150ms lock or we can only see that after settlement". Consumed days, point estimates.

- **What the public sees, when:** nothing in Predict's book feed or match records shows a held taker order. The first trace of its fill is the pending-settlement entry in the book feed (and the maker's level shrinking), stamped 159 / 201 / 230 ms (p5 / median / p95) after its arrival at Predict: after the 150 ms hold, long before the on-chain settlement and the REST match record (first seen a median ~6.9 s later). Book snapshots go out ~10 a second: a watcher next to Predict sees a frame 6 ms (min) / 58 ms (median) after its stamp (our receipts minus the 72 ms one-way path).
- **Fastest copy:** original arrives at T; matched T + 150; visible ~T + 159..201 (stamp) + 6..58 (snapshot); copier decides and sends (~3 ms in Tokyo); its own hold 150 ms: the copy matches >= ~168 ms after the original's match (typically ~262 ms).
- **The other top takers' orders around its fires (same market and direction, 50 ms bins):** 0-150 ms after 7,149 vs 0-150 ms before 3,414; 150-250 ms 1,122 vs 783; 250-500 ms 1,074 vs 1,238; 500-1000 ms 1,367 vs 1,831. Their peak (0-150 ms) comes before its trade could be seen: they decided at about the same time, not after it. At 150-250 ms there are somewhat more of their orders after its fires than before (1,122 vs 783: the tail of the main peak, or some copying); beyond 250 ms, where a typical copy would land, fewer after than before. Within 50 ms it settles first in 54% of pairs.
- **Not checked:** copying by takers outside the top 10 (the test would need to separate copies, ~T + 300-400 ms, from takers reacting to the Binance move itself, ~T + 200-250 ms).
<!-- /COPY_LATENCY_20261126_CLAUDE -->
<!-- SAME_GROUP_20261126_CLAUDE -->
## 2026-11-26 — same group? ranks 4 and 9 share the top taker's sizing (30 shares in 31% / 50% of their orders; the top taker 77%, the others' most common sizes are 5-10 shares) and rank 4 almost never bets against it within 50 ms (2 of 2,034); ranks 5 and 7 fire as close with other sizing: the shared trigger is not one group's

[same_group](reviews/take_reprice_20261125/same_group.json) (fire_times_orders' orders in complete markets, settlement ms; winners_legs; the top taker's maker legs; declared before the run). USER: "they take almost in the same ms, so they probably run by the same group, other takers actually do not fire at the exact same time". Consumed days, point estimates.

| rank | same-direction orders within 50 ms of its orders | opposite-direction | at exactly 0 ms vs the mean of 1-5 ms | most common order size (share of its orders) |
|---|---:|---:|---:|---:|
| 1 (top taker) | - | - | - | 30 shares (77%) |
| 4 | 2,032 | 2 (0.1%) | 118 vs 58.0 (2.0x) | 30 shares (31.2%) |
| 9 | 120 | 7 (5.5%) | 13 vs 3.9 (3.3x) | 30 shares (50.0%) |
| 5 | 1,027 | 27 (2.6%) | 45 vs 19.0 (2.4x) | 5 shares (1.7%) |
| 7 | 1,055 | 23 (2.1%) | 39 vs 22.1 (1.8x) | 5 shares (1.4%) |
| 2 | 412 | 22 (5.1%) | 17 vs 11.3 (1.5x) | 10 shares (2.6%) |

- **Timing resolution:** a settlement stamp trails its match by a variable delay (p5 4, p95 75 ms; FIRE_TIMING), so "the same ms" cannot be resolved; the peaks around 0 ms are about +-5 ms wide for ranks 4, 5 and 7.
- **Trading with each other:** of the top taker's 1,663 resting fills, rank 4's takes hit 30 (730 shares), rank 2's 17, rank 7's 5, rank 5's 4.
- **Reading:** ranks 4 and 9 look like the top taker's own group or software (the same 30-share size, rank 4 never on the other side), not proven: a shared default size and a shared signal would look the same, and rank 4 sometimes takes the top taker's resting orders. Ranks 5 and 7 fire as close in time with different sizing and some opposite bets: independent takers see the same moment, so the trigger is not private to one group.
<!-- /SAME_GROUP_20261126_CLAUDE -->
<!-- SAME_MAKER_20261126_CLAUDE -->
## 2026-11-26 — the top takers that fire together take the same quotes: within 50 ms of each other they took from a common maker in 56% of pairs and from the same maker at the same price in 34% (the same takers 2-30 s apart: 14% / 0.8%); the top taker settles first in 54%; their counterparty mix overall is no closer to its than other takers'

[same_maker](reviews/take_reprice_20261125/same_maker.json) (step1 maker legs joined to their taker order, a maker = (day, code); fire_times_orders' orders in complete markets, 5,750 top-taker orders with joined legs; declared before the run; the first four-day run hit the 4 GiB cap and was restructured to one day at a time before the result). USER: "Do they target same maker?". Consumed days, point estimates.

| pairs of a top-taker order and another top-10 taker's order (same market, direction) | settled within 50 ms of each other | 2-30 s apart (control) |
|---|---:|---:|
| pairs | 4,814 | 114,546 |
| took from at least one common maker | 56% | 14% |
| took from the same maker at the same price | 34% | 0.8% |
| the top taker's shares from makers the other order also hit | 43% | 8% |

- **Who settles first in the co-timed pairs:** the top taker 54%, the other 41%, the same ms 5%. Common-maker share by rank (pairs): rank 4 61% (1,695), rank 7 62% (983), rank 5 57% (955), rank 2 45% (381).
- **Overall counterparty mix** (sum over makers of the smaller of the two volume shares): ranks 2-10 against the top taker 0.32-0.52, other takers 0.49: no shared favourite makers.
- **Reading:** when the top takers fire together they go for the same quotes at the same moment, the top taker usually first: a race for the same quote that has just become worth taking (STALE_QUOTES), seen by several takers at once; one firm splitting an order across accounts would look the same.
<!-- /SAME_MAKER_20261126_CLAUDE -->
<!-- INFO_BATCH2_20261126_CLAUDE -->
## 2026-11-26 — the rest of the data we hold: it trades every market and more when BTC is active; ETH moves precede some fires; it trades disproportionately against a few makers (5-6x their share); the top takers fire within tens of ms of each other (a common trigger or one firm); no coin, Polymarket or the window opening shows its trigger

[info2](reviews/take_reprice_20261125/info2.json) (fire_info's points and lead-test population; Binance futures ETH / SOL / XRP / BNB / DOGE change points, Hyperliquid ETH / SOL; Polymarket's same-window BTC 5m book on a seeded 300 of its markets (290 loaded); step1 maker codes joined to winners_legs' takers, a maker = (day, code); fire_times_orders' rank-1 bursts in complete markets; declared before the run; the maker key and the per-rank fine lags changed after the merge rehearsal, before the real merge, which reproduced it exactly). USER: "Yes check items 1-6". Consumed days, point estimates; its filled orders only.

- **1 When it is active:** it fires in 840 of the 864 markets of its three days (97%) and in every UTC hour; fires per market rise with BTC activity (Spearman: Binance mid changes +0.58, Predict volume +0.59, realised volatility +0.52, futures volume +0.45, Predict best size -0.30); 11-02 (median volatility 3.7 bps per window vs 2.1 / 1.8) holds 12,875 of its fires. Predict volume includes its own fills (small).

| Binance BTC realised volatility quintile (bps per window, median) | 1.0 | 1.7 | 2.4 | 3.4 | 5.3 |
|---|---:|---:|---:|---:|---:|
| its fires per market | 9.8 | 15.0 | 21.1 | 28.7 | 45.4 |
| markets with a fire | 97% | 98% | 98% | 97% | 98% |

| coin (moved its way first, previous 300 ms) | before the BTC moves it catches | before other BTC moves | at its fires with no BTC move after | at nearby moments with no move |
|---|---:|---:|---:|---:|
| Binance ETH | 20.1% | 18.0% | 13.0% | 3.3% |
| Binance SOL | 13.0% | 10.4% | 7.8% | 1.9% |
| Binance XRP | 9.4% | 8.6% | 5.1% | 1.5% |
| Binance BNB | 8.9% | 8.9% | 4.9% | 2.3% |
| Binance DOGE | 8.9% | 7.2% | 4.9% | 1.2% |
| Hyperliquid ETH | 6.8% | 10.9% | 4.2% | 3.0% |
| Hyperliquid SOL | 12.1% | 16.0% | 6.5% | 6.1% |
| Polymarket BTC 5m (290 markets; >= 0.5c) | 20.8% | 20.3% | 18.0% | 9.9% |

- **2 Other coins and 3 Polymarket:** no coin and not Polymarket moves first before the BTC moves it catches more than before other BTC moves; but at its fires that are not followed by a BTC move, ETH had moved its way 13% of the time (nearby 3.3%): some fires follow ETH. ETH's 1 s return separates its fires from nearby moments at 0.66 (the best Binance BTC factor 0.68).

| since the window opened | 5-15 s | 15-30 s | 30-60 s | 1-2 min | 2-4 min | last minute |
|---|---:|---:|---:|---:|---:|---:|
| its fire density / random moments' | 0.85 | 1.37 | 1.29 | 1.24 | 1.06 | 0.52 |
| its 1 s value per share (c) | +1.3 | +1.4 | +1.4 | +1.3 | +1.8 | +3.5 |
| distance from the start price, median abs (bps): its fires / random | 0.9 / 0.0 | 1.1 / 0.6 | 2.0 / 1.3 | 2.2 / 1.9 | 2.3 / 2.9 | 1.9 / 3.4 |
| bets on the side currently ahead: its fires / random | 59% / 47% | 52% / 48% | 52% / 52% | 49% / 50% | 45% / 51% | 35% / 50% |

- **4 Window opening:** no rush at the open (no fire in the first 5 s); most active 15 s - 2 min, least in the last minute, where its fills are worth the most. Early it trades after BTC has moved away from the start price and backs the side ahead; late it trades near the start price and backs the side behind.

| makers' share of the taker group's volume, per day | 20261031 | 20261101 | 20261102 |
|---|---:|---:|---:|
| top taker: its 10 largest makers | 62% | 62% | 59% |
| ranks 2-10 | 52% | 44% | 42% |
| other takers | 49% | 50% | 48% |

- **5 Counterparties:** maker-days with lift >= 5 (share of the top taker's volume / share of all takers'): 20261102:375 6.6% of its volume vs 1.3% of all (5.3x; ranks 2-10 1.1%), 20261102:605 2.6% of its volume vs 0.4% of all (6.0x; ranks 2-10 0.6%), 20261102:87 2.5% of its volume vs 0.5% of all (5.1x; ranks 2-10 0.6%). Joined: 509,069 of its taker shares (step1 coverage). Addresses not resolved (codes are per day).
- **6 Order among the top takers:** another top-10 taker's same-direction order comes 20-1000 ms after 47% of its fires (shifted times 15%) and before 33% (15%); lags cluster within +-50 ms: rank 4 41% of 4,586 pairs (median +41 ms), rank 7 27% of 3,818 pairs (median +35 ms), rank 5 28% of 3,539 pairs (median +26 ms), rank 2 16% of 2,424 pairs (median -102 ms). With ~+-15 ms of timing error per order, a shared trigger and one firm behind several addresses cannot be told apart.
- **Reading:** still no recorded source carries its trigger. New: it is active all the time and scales with BTC activity; it concentrates on a few makers; several top takers act within tens of ms of each other, so the trigger is shared (or the takers are one firm), which points to data others can see and we do not record.
<!-- /INFO_BATCH2_20261126_CLAUDE -->
<!-- FIRE_INFO_20261126_CLAUDE -->
## 2026-11-26 — the data we hold does not show the top taker's signal: Predict's and Binance's clocks agree (the 49 ms head start is real); no venue's price moves first before the futures moves it catches; Predict's reference relay follows the moves; Predict's own book shows others trading the same way just before (24% vs 12%); timing is selection, not a trigger

[fire_info](reviews/take_reprice_20261125/fire_info.json) (all 20,767 of its fires inside their windows, 855 markets, reproducing top_taker_fire_times_all.csv; 201,444 nearby moments, the same times ±5..30 s with the sub-second phase randomised, >= 1 s from its fires; 17,100 random moments; Predict's own book on the 7,420 fires in complete markets; declared before the run, one 4-market / 3,000-point rehearsal day seen). USER: "Check the items that we have information first" (items 2-6, 9). Consumed days, point estimates, its filled orders only; each venue on its own clock.

| information (we hold it) | at its fires | explains them? |
|---|---|---|
| Predict's and Binance's clocks (9) | Predict's heartbeat reaches us 70.5 ms (min) after its stamp, half its 143.2 ms websocket round trip: Predict's clock agrees with ours (+1.1 ms, symmetric paths); Binance's bookTicker reaches us 70.4 ms after its event time, the same path length | the head start is not a clock artifact |
| Predict's reference relay (2) | its price changes rarely (time since the last change at random moments median 10.1 s); at its fires the time since the last change is as at nearby moments (5.5 vs 5.6 s) and the next change comes sooner (2.0 vs 6.8 s: the moves it trades trigger updates); spot >= 1 bp its way from the last relay price at 11% of its fires (nearby 3.5%) | no: it follows the moves |
| other venues' prices (4) | before the futures moves it catches, a venue had moved its way first no more often than before other futures moves (table) | no venue leads |
| Binance spot taker flow (4) | aggressive volume its way over 300 ms against normal: separation 0.65 | a partial marker, as the futures book factors (0.68) |
| Hyperliquid book (3) | best-level imbalance change 0.54; its 10-level book is sampled every ~5 s | no |
| Predict's own book (5) | a fill its way in the last 300 ms before 49% (nearby 32%); 5-level imbalance its way median +0.12 (nearby -0.01, separation 0.63); a top-2..10 taker's order its way matched 20-1000 ms before for 24% (nearby 12%) | partly: others trade the same way just before |
| timing (6) | arrival phase per 50 ms of the second 4.6%-5.6% (uniform 5%; other top takers 4.6%-5.4%: a shared unevenness, no sharp trigger); fires in the window's last minute 10% (random moments 20%); absolute distance from the start price p90 5.7 bps (random 8.4); the side currently ahead 47% (random 50%) | selection, not a trigger |

| venue | moved first before the futures moves it catches | before other futures moves (nearby) |
|---|---:|---:|
| Binance spot | 3.3% | 5.9% |
| Bybit perp | 10.6% | 11.9% |
| Bybit spot | 5.1% | 7.1% |
| OKX swap | 6.1% | 8.7% |
| OKX spot | 7.9% | 8.2% |
| Coinbase | 13.1% | 13.9% |
| Kraken | 1.9% | 4.6% |
| Deribit | 9.7% | 9.4% |
| Hyperliquid | 5.1% | 9.9% |

- **Lead table population:** points with no futures mid change in the previous 300 ms and a futures move its way within 300 ms after (its fires 9,101, nearby 4,133 with Coinbase data); moved first = last trade price >= 0.2 bps its way over the previous 300 ms (Hyperliquid mid > 0).
- **Best backward-looking new feature:** binance_spot_flow_its_r300 (separation 0.645); the relay's next change (0.678) looks forward and follows the move. Venue returns over 1 s separate at 0.60-0.64, carried by the fires that came after a move started.
- **Our recording host:** Binance's and Predict's data reach it ~72 ms after their own stamps (Binance REST answers 451 here): the host is not in Tokyo; Predict sits about as far from it as Binance.
- **Clock caveats:** the agreement assumes similar one-way paths to the two venues (bounds without that: Predict offset -71 to +73 ms); Predict's fills in item 5 are on its frame stamps, visible to a trader up to ~100 ms later (snapshot cadence).
- **Reading:** none of the data we hold carries what the top taker acts on: its moves are not announced by any recorded venue's price, the reference relay or the timing. What remains: the Binance spot book (the settlement input; not recorded) and other venues' order books (not recorded).
<!-- /FIRE_INFO_20261126_CLAUDE -->
<!-- STALE_PAID_SPLIT_20261126_CLAUDE -->
## 2026-11-26 — the top taker eats the slippage and still profits: the Predict price moves 7.3c its way (1 s after the fill, from the best its order found on arrival), it gives up 4.7c to slippage and 0.65c to fees and keeps +1.93c per share; 59% of the slippage is makers' repriced quotes; on our fills the price moves -0.63c

[stale_paid_split](reviews/take_reprice_20261125/stale_paid_split.json) (STALE_QUOTES' fill rows and STALE_PAID's rows, aligned; fills with a best on arrival and a value 1 s later; the identity checked per group; declared before the run). USER: "You mean the smart takers even pay higher than best price, so he eats the slippage and it still profits". Consumed days, point estimates; its limits are not seen (only its fills).

| per share, share-weighted (c) | top taker | takers ranked 2-10 | other takers | our score's takes | random takes |
|---|---:|---:|---:|---:|---:|
| move: the mid 1 s after the fill against the best its order found on arrival | +7.27 | +2.93 | +0.60 | -0.63 | -0.93 |
| slippage: paid above that best | +4.68 | +1.54 | +1.09 | -0.07 | -0.09 |
| fee | +0.65 | +0.68 | +0.59 | +0.56 | +0.62 |
| value kept (= move - slippage - fee) | +1.93 | +0.71 | -1.09 | -1.12 | -1.46 |

| the top taker's fills by where the slippage came from | volume share | mean slippage | part of its 4.68c | value kept |
|---|---:|---:|---:|---:|
| quotes posted while its order waited (makers repricing) | 37% | +7.50c | 2.76c | +1.70c |
| levels already on the book above the arrival best | 50% | +3.85c | 1.93c | +1.76c |
| at the arrival best or better | 13% | -0.05c | -0.01c | +3.26c |

- **Per order:** top taker 7,839 orders, median 30 shares, 38% take more than one price level, 85% pay above the arrival best (median 3.5c, p90 10c); value at 1 s per order median +0.58c (middle half -1.18 to +3.75), 57% positive. Ranks 2-10: 57,701 orders, 49% pay above (median 0.2c), 48% positive.
- **Reading:** slippage is what the top taker pays to be filled when makers reprice during its 150 ms wait; the moves it trades are larger than what it pays. Our fills pay no slippage but come with no move (-0.63c): we are filled when the price does not move.
<!-- /STALE_PAID_SPLIT_20261126_CLAUDE -->
<!-- STALE_QUOTES_20261126_CLAUDE -->
## 2026-11-26 — stale quotes: the ones that pay go stale while the order waits in the speed bump (15% of the top taker's fill volume, +3.8 c/sh; ours 4.4%); quotes already stale on arrival lose for other takers and for us; the top taker pays through the book (median 3c above the best it found on arrival, 84% of its volume) and fills after makers reprice; our IOC never pays above the best (0.4%)

[stale_quotes](reviews/take_reprice_20261125/stale_quotes.json), [stale_paid](reviews/take_reprice_20261125/stale_paid.json) (332 complete markets, four consumed days; a quote's staleness = the Binance-implied repricing its way (reprice_replay's dFV between two instants, parity with dfv_at on 717,319 rows, 0 mismatches, falsifier fires) from the moment its price level appeared on the Predict book to the fill, split at the order's arrival (fill - 150 ms); our fills reproduce the engine's take marks (884 checked, 0 mismatches); top taker = its 16,399 taker legs (7,882 orders) at settlement - 34 ms; ranks 2-10 = 92,217 legs; other takers = 642,872 public trades not within 100 ms of theirs; declared before the run; the late-appearing-level status, the 1 s repricing and the partition added after a 4-market rehearsal, before the full run; paid-through declared after STALE_QUOTES, before its run). USER: "In current fires, do we catch the stale quotes of makers, it looks smart takers can take those stale quotes, and their mark out prices are much better". Point estimates; Predict / Binance clock offset not measured (top taker ±15 ms).

| the quote at the fill (share of fill volume, value per share 1 s later) | top taker | takers ranked 2-10 | other takers | our score's takes | random takes |
|---|---:|---:|---:|---:|---:|
| went stale while the order waited (Binance moved its way >= 0.5c during the 150 ms hold) | 15% (+3.8c) | 11% (+2.5c) | 1.4% (+1.9c) | 4.4% (-2.1c, 15 fills) | 0.2% (-1.3c, 1 fill) |
| already stale when the order arrived (>= 0.5c) | 8.8% (+1.5c) | 17% (+1.3c) | 7.2% (-0.8c) | 31% (-1.2c) | 5.0% (-1.4c, 27 fills) |
| posted while the order waited | 32% (+1.7c) | 14% (+1.1c) | 10% (-1.1c) | 5.9% (-3.0c, 20 fills) | 6.3% (-3.3c) |
| not stale (< 0.5c) | 26% (+1.2c) | 54% (+0.1c) | 76% (-1.1c) | 59% (-0.8c) | 88% (-1.3c) |
| not visible (beyond 5 levels / outside the recording; value where recorded) | 18% (+2.4c) | 3.2% (+0.7c) | 5.4% (-2.2c) | - | 0.0% (+0.2c, 1 fill) |
| all fills, value per share 1 s later | +1.93c | +0.71c | -1.09c | -1.12c | -1.46c |

| price paid against the best its order found on arrival | top taker | takers ranked 2-10 | other takers | our score's takes | random takes |
|---|---:|---:|---:|---:|---:|
| paid more than that best | 84% | 48% | 36% | 0.4% | 0.4% |
| paid above it: median / mean | 3 / +4.7c | 0 / +1.6c | 0 / +1.1c | 0 / -0.1c | 0 / -0.1c |
| that best had left the book by the fill | 50% | 27% | 11% | 0.7% | 0.4% |
| value per share 1 s later, fills paid >= 3c above it | +1.75c | +1.33c | -1.45c | - | - |

| our score's sent takes: the aimed quote | sent | we filled | taken by other takers first | pulled by makers | value at our limit 1 s after arrival |
|---|---:|---:|---:|---:|---:|
| went stale while the order waited | 36 | 47% | 22% | 31% | -0.45c |
| already stale when the order arrived | 140 | 68% | 12% | 20% | -0.28c |
| not stale | 325 | 62% | 14% | 23% | +0.06c |
| all | 501 | 63% (-0.99c) | 14% (+1.86c) | 23% (+1.26c) | |

- **Taken by other takers first:** 99% of them had their orders in before our decision (first trade a median -0.5 ms from our decision; the hold alone is 150 ms).
- **The top taker's quotes posted while its order waited:** it paid a mean +7.5c above the best it found on arrival (92% paid more), and that best had left the book for 68%: makers repriced during its hold and it took the new quotes, still +1.7 c/sh at 1 s.
- **Reading:** stale quotes explain the top taker's best fills but only about a quarter of its volume (24%); the larger part is position and price: its orders are waiting before Binance moves, with a limit through the book, so it fills whether makers hold or reprice. Our IOC at the best known at the decision fills only when the book does not move: the quotes our score aimed at that would have paid were pulled by makers or taken by orders already waiting, and quotes already stale when our order arrives mostly stay on the book (we fill 68%) and lose (-1.2 c/sh at 1 s). Next test (not run): the score's takes with a limit through the book; needs a take-limit offset in the harness (its slack parameter is the exit floor's).
<!-- /STALE_QUOTES_20261126_CLAUDE -->
<!-- EXIT_OPTIONS_20261126_CLAUDE -->
## 2026-11-26 — for our takes no exit rescues the entry: holding to settlement beats the replayed passive exit (+1.7 vs -1.9 c/share for the score's takes) but random takes held to settlement gain too (+2.5c: the days' outcomes, not our signal); take-backs pay fees and spread; the top taker's style fails for us (-5.5c) because our favourites win 64%, not 90%

[exit_options](reviews/take_reprice_20261125/exit_options.json) (SCORE_REPLAY's filled takes under other exits, no new replay; take-backs are upper bounds: mid markout minus the exit fee, no spread and no 150 ms hold on the exit; declared before the run). USER: "Ok, then for us, how do we exit". G = 4 days, binary settlements: point estimates, noisy.

| exit (our replayed takes) | score's top 1% (315 takes) | random control (569) |
|---|---:|---:|
| passive exit, as replayed (ledger) | -1.90c | -3.49c |
| hold to settlement | +1.74c | +2.49c |
| take back at 1 s (upper bound) | -1.68c | -2.07c |
| take back at 10 s (upper bound) | -0.82c | -2.56c |
| top taker's style (hold if our side >= 60c, else take back at 10 s) | -5.50c | -3.39c |

| our side's entry price (score takes) | takes | won at settlement | hold to settlement |
|---|---:|---:|---:|
| our side < 40c | 89 | 46% | +21.9c |
| 40-60c | 73 | 55% | +7.5c |
| >= 60c | 153 | 64% | -12.6c |

- **Noise:** the random control's hold-to-settlement value by day: 10-23 +6.6c, 10-31 +5.9c, 11-01 -2.7c, 11-02 -1.5c. With half a cent of spread the take-backs lose another 0.5c.
- **Reading:** the passive exit is the worst choice (the top taker barely uses one); quick take-backs pay the fee and spread twice; holding to settlement is the best of these here but its gain is shared by random takes, so it is not ours. The top taker's split (keep favourites, cut the rest) works for it because its kept positions win 90%: an exit rule needs a view on whether the bet is still right, and our entries carry too little of one.
<!-- /EXIT_OPTIONS_20261126_CLAUDE -->
<!-- EXIT_PROFILE_20261126_CLAUDE -->
## 2026-11-26 — how the top taker exits: its taker exits split about evenly between gains (+15c) and losses (-14c), losses cut sooner (33 s vs 46 s), mid-window (median 152 s left); what it holds to settlement is mostly favourites (60% above 60c, winning 90%)

[exit_profile](reviews/take_reprice_20261125/exit_profile.json) (EXIT_TIMES' round trips of the positions it opened by taking; declared before the run). USER: "I just want to check how they exit".

| its taker exits | share of exit volume | price change its way (before fees) | net per share | median hold |
|---|---:|---:|---:|---:|
| at a gain | 45% | +15.4c | +14.1c | 46 s |
| at a flat | 3% | +0.0c | -1.4c | 22 s |
| at a loss | 52% | -14.2c | -15.6c | 33 s |

| holding time | share of exit volume | net per share |
|---|---:|---:|
| <= 5 s | 8% | -4.2c |
| 5-30 s | 34% | -3.0c |
| 30-60 s | 25% | -2.6c |
| 60-120 s | 25% | +0.5c |
| > 120 s | 8% | +1.8c |

| held to settlement, its side's entry price | share of held volume | won | net per share |
|---|---:|---:|---:|
| its side < 40c | 22% | 22% | -2.8c |
| 40-60c | 19% | 55% | +5.7c |
| > 60c | 60% | 90% | +7.0c |

- **When:** time left in the window at its taker exits, median 152 s (middle half 87-214 s); 3% of the exit volume in the last 30 s. Of what it holds to settlement, 17% was entered in the window's last 30 s.
- **Reading:** a take-back is a stop or a profit-take of similar size and frequency, not a scalp: the quick ones (<= 5 s) lose most; what it keeps to the end are mostly favourites that go on to win.
<!-- /EXIT_PROFILE_20261126_CLAUDE -->
<!-- EXIT_TIMES_20261126_CLAUDE -->
## 2026-11-26 — the top taker exits by taking or not at all: of what it opens (97% by taking), 48% is closed by a later opposite take after a median 39 s, 51% is held to settlement (winning 69%), under 1% by its own resting orders; 7% of its entry volume is closed within 1 s. SCOPE CORRECTION: the fire sets of this line hold 6,189 of its 22,116 taker orders

[exit_times](reviews/take_reprice_20261125/exit_times.json), [fire_times_all](reviews/take_reprice_20261125/smart_fires/fire_times_all.json) (every match record with the top taker as taker or maker over the four days' hour stems; legs de-duplicated by transaction + maker order hash; settlement-id timed; per market its UP-space position, exits matched first-in first-out; fees 2% x min(p, 100 - p) on taker legs; shares open at the window end valued at the payout; the FIFO logic checked on a synthetic case; declared before the run). USER: "Can we check their exiting time at predict as well"; "Ok. Then we check their exit times". Consumed days.

- **Its fills:** 47,321 taker legs (723,148 shares) and 1,663 maker legs (19,561 shares); 97% of the volume it opens is opened by taking.

| how a position it opened ends | share of its entry volume | holding time, median (middle half) | net per share |
|---|---:|---:|---:|
| closed by a later opposite take | 48% | 39 s (16-75 s) | -1.7c |
| held to settlement | 51% | 110 s (52-183 s) | +4.3c |
| closed by its own resting order | 1% | 84 s (39-158 s) | +28.7c |

- **Held to settlement:** its side wins 69% of those shares (its side's entry price averages 64c). **Closed by taking:** exit minus entry -0.41c its way before fees. Positions it opened by taking: +1.68c per share net overall.
- **How fast:** 7% of its entry volume is closed within 1 s, 11% within 5 s, 29% within 30 s, 47% within 60 s (entries in the window's last moments, held to its end, included). Per taker order (14,553): the first exit a median 69 s after the entry, by taking for 54%, 45% held to settlement.
- **Scope correction (FIRE_TIMING ... SMART_COMBO and the first exported fire list):** those fire sets hold its 6,189 taker orders with timed legs in the 332 markets with a complete Predict recording; over the four days it placed 22,116 taker orders (20,788 fires) in 861 of the 1,152 markets (7,882 of them in the complete markets). The findings describe that subset; the complete fire list is smart_fires/top_taker_fire_times_all.csv.
- **Reading:** it trades the Predict reaction over tens of seconds, not milliseconds: it takes, then either takes back (at a small loss after fees) or keeps to the end the positions that are winning; resting orders play almost no part.
<!-- /EXIT_TIMES_20261126_CLAUDE -->
<!-- FIRES_EXPORT_20261126_CLAUDE -->
## 2026-11-26 — the smart takers' fires exported for a cross-venue order-book check; the top taker's bets win at settlement only 52%: it trades Predict's short-term reaction, not the 5-minute outcome

[smart_fires/HANDOFF.md](reviews/take_reprice_20261125/smart_fires/HANDOFF.md) (the handoff for another analyst: definitions, clocks, our Binance findings, four seeded examples with tapes, the metrics to compute on other venues' books, fires vs control moments). Files (OUT/smart_fires_export, not in git): 5,930 top-taker fires, 23,714 control moments (±10 / ±20 s), 49,524 ranks 2-10 fires. USER: "can you also generate a Md, list the timestamps of the fires, and to check what kind of metrics in other exchanges books, I will give it to another guy". No naive fair value exported: Predict's reference differs from the Binance mid by up to ~10 bps (late October).

- **Its fills:** UP price median 50c (middle half 34.5-66c), time left median 140 s (middle half 78-215), its side wins at settlement 51.8%.
<!-- /FIRES_EXPORT_20261126_CLAUDE -->
<!-- GROWTH_20261126_CLAUDE -->
## 2026-11-26 — growth rates of the build-up (slopes, acceleration, steadiness, fit, late share, flow growth over 3 s) add little: best separation 0.65 against 0.68 for the plain 300 ms change; imitation of the smart takers +0.005 AUC; public score trees AUC 0.839 → 0.842, top 0.1% 41% → 47%

[growth_dyn](reviews/take_reprice_20261125/growth_dyn.json) (series sampled every 100 ms over [t − 3 s, t]: best-level imbalance, log far / near size, depth imbalance; flow growth from fire_events' events; the sampled state reconciled with the v3 factors; imitation = fire vs nearby, logistic, leave-one-day-out; prediction = public_score's evaluation against public_score3's held-out v3 scores; declared before the run; one two-day rehearsal seen). USER: "In the longer window, can we further check the dynamics growth rate, etc, and check if they help". Consumed days; G = 4; depth series cover 94% of points.

| growth factor (top taker) | separation | at fires | present at its fires (nearby 20%) |
|---|---:|---:|---:|
| imbalance: growth rate over the last 1 s | 0.65 | up | 40% |
| far-side size: growth rate over the last 1 s | 0.65 | down | 43% |
| near-side size: growth rate over the last 1 s | 0.62 | up | 32% |
| imbalance: growth rate over 3 s | 0.62 | up | 32% |
| far-side size: growth rate over 3 s | 0.61 | down | 33% |
| depth imbalance: growth rate over the last 1 s | 0.61 | up | 33% |
| depth imbalance: growth rate over 3 s | 0.60 | up | 30% |
| near-side size: growth rate over 3 s | 0.60 | up | 28% |

- **Acceleration, steadiness, fit, late share, flow growth (top taker):** far-side size: late share (last 300 ms of the 3 s change) 0.59; near-side new orders speeding up (last 300 ms vs the 700 ms before) 0.59; far-side size: acceleration (last 1 s vs the 2 s before) 0.58; imbalance: late share (last 300 ms of the 3 s change) 0.58. Rank 2 is the one group where acceleration ranks high (imbalance: acceleration (last 1 s vs the 2 s before) 0.60, depth imbalance: acceleration (last 1 s vs the 2 s before) 0.59).
- **Imitation (held-out AUC, fire vs nearby):** top taker 0.745 → 0.749 (growth alone 0.693); rank 2 0.736 → 0.741 (growth alone 0.659); ranks 3-10 0.754 → 0.759 (growth alone 0.692).

| public score (held-out) | AUC random / nearby | top 1% | top 0.1% | its fires in the top 1% |
|---|---:|---:|---:|---:|
| logistic, v3 | 0.809 / 0.783 | 25.8% | 41.5% (n 234) | 6.2% |
| logistic, v3 + growth | 0.821 / 0.799 | 26.2% | 46.2% (n 234) | 5.8% |
| trees, v3 | 0.839 / 0.817 | 27.7% | 40.6% (n 234) | 7.4% |
| trees, v3 + growth | 0.842 / 0.819 | 28.3% | 46.6% (n 234) | 7.8% |

- **Reading:** how fast the build-up grows carries the information of how far it has gone, no more: the 1 s growth rates separate slightly less than the plain 300 ms change, acceleration and steadiness less still; they leave the imitation of the smart takers unchanged and lift the public score a little at its very top (small n), without bringing it closer to their fires.
<!-- /GROWTH_20261126_CLAUDE -->
<!-- SMART_COMBO_20261126_CLAUDE -->
## 2026-11-26 — combinations and longer windows of the smart takers' factors: with all eight present a move follows 24% of nearby moments (1.6% with none or one) and the top taker fires there 7x as often, but its fires with none or one are still followed by a move 48% of the time; the build-up is as visible over 1-3 s as over 300 ms, the activity bursts only in the last 300 ms

[smart_combo](reviews/take_reprice_20261125/smart_combo.json) (the eight distinct factors of SMART_FACTORS' top twelve, present beyond the top taker's nearby 80th / 20th percentile, one rule for every group; fires and nearby / random moments with no move their way in the previous 300 ms; longer windows from bookTicker / fire_events' events / depth20, normal = (t − 60 s, t − 10 s]; declared before the run; one rehearsal day seen). USER: "Yea we can test the combinations, can we also look back a longer window". Consumed days, in-sample; filled orders only.

| factors present (of 8) | its fires | nearby moments | move within 300 ms after its fires | after nearby moments |
|---|---:|---:|---:|---:|
| none or 1 | 30% | 61% | 48% | 1.6% |
| 2-3 | 23% | 21% | 68% | 4.5% |
| 4-5 | 22% | 12% | 61% | 6.0% |
| 6-7 | 17% | 4% | 68% | 12.1% |
| all 8 | 7% | 1% | 83% | 24.3% |

- **Random moments with >= 6 / >= 8 present:** 4.6% / 0.76% of the time, a move within 300 ms 12% / 21% (base 2.5%).
- **Best triples by the move rate at random moments:** far side shrinking (300 ms) + near side growing (300 ms) + imbalance its way now: 14% of its fires vs 1.9% of random moments, move 20%; far side not replaced + near side growing (300 ms) + imbalance its way now: 12% of its fires vs 1.4% of random moments, move 20%; imbalance rising (300 ms) + near side growing (300 ms) + imbalance its way now: 14% of its fires vs 1.8% of random moments, move 19%.
- **Ranks 3-10 and rank 2** show the same count pattern (fires with all eight 7.7% / 2.5%).

| factor (top taker: separation of fires from nearby moments) | 0.3 s | 1 s | 3 s | 10 s |
|---|---:|---:|---:|---:|
| imbalance change | 0.68 | 0.68 | 0.68 | 0.65 |
| far-side size change | 0.68 | 0.67 | 0.67 | 0.65 |
| near-side size change | 0.64 | 0.64 | 0.64 | 0.62 |
| far-side replacement | 0.66 | 0.66 | 0.64 | 0.56 |
| near-side replacement | 0.63 | 0.64 | 0.63 | 0.54 |
| near-side new orders vs normal | 0.64 | 0.61 | 0.57 | 0.51 |
| far-side cancels vs normal | 0.59 | 0.57 | 0.54 | 0.52 |
| depth imbalance change | 0.63 | 0.63 | 0.64 | 0.61 |

- **Reading:** stacking the factors raises the chance of a move at ordinary moments about 15-fold, and the smart takers fire more often when more are present, yet the top taker's fires with almost none of them are followed by a move 48% of the time: the combination tells where it tends to fire, not why it is right. The state changes (imbalance, far / near size, depth imbalance) separate as well over 1-3 s as over 300 ms (a build-up over seconds, weaker at 10 s); the flow rates (near-side new orders, far-side cancels) are sharpest in the last 300 ms and fade over longer windows.
<!-- /SMART_COMBO_20261126_CLAUDE -->
<!-- SMART_FACTORS_20261126_CLAUDE -->
## 2026-11-26 — the factors at the smart takers' fires: the order book building their way over 100-300 ms (imbalance rising, far side shrinking and not replaced, near side posted); each factor alone separates fires from nearby moments weakly (best AUC 0.68) and is present at 41%-48% of the top taker's fires (nearby 20%)

[smart_factors](reviews/take_reprice_20261125/smart_factors.json) (v3 factors from public_score / public_score3's builders; fires with no move their way in the previous 300 ms against nearby moments; top taker 4,425 fires / 67,810 nearby (±5..30 s), rank 2 8,136 / 33,025 and ranks 3-10 7,127 / 43,651 from a seeded 20,000-burst sample (±10 / ±20 s); 'present' = beyond the nearby 80th (or 20th) percentile in the fires' direction, 20% of nearby moments by construction; declared before the run). USER: "Can we first measure the factors on smart takers fires, check what are the most existing critical factors". Consumed days, in-sample; their filled orders only.

| factor (direction at fires) | top taker: AUC / present | ranks 3-10 | rank 2 |
|---|---:|---:|---:|
| imbalance change, 300 ms (up) | 0.68 / 46% | 0.69 / 48% | 0.67 / 44% |
| far-side size change, 300 ms (down) | 0.32 / 48% | 0.32 / 49% | 0.36 / 40% |
| far-side replacement (300 ms) (down) | 0.34 / 42% | 0.34 / 43% | 0.39 / 34% |
| far-side replacement vs normal (down) | 0.34 / 43% | 0.35 / 43% | 0.39 / 34% |
| near-side new orders vs normal (300 ms) (up) | 0.66 / 41% | 0.68 / 45% | 0.61 / 34% |
| imbalance change, 100 ms (up) | 0.65 / 43% | 0.66 / 45% | 0.64 / 40% |
| near-side new orders vs normal (100 ms) (up) | 0.65 / 42% | 0.67 / 45% | 0.59 / 32% |
| near-side size change, 300 ms (up) | 0.64 / 40% | 0.65 / 42% | 0.65 / 42% |
| best-level imbalance its way (up) | 0.64 / 39% | 0.63 / 39% | 0.49 / 21% |
| far-side size at the best (log) (down) | 0.37 / 41% | 0.38 / 41% | 0.52 / 27% |
| near-side replacement vs normal (up) | 0.63 / 33% | 0.63 / 34% | 0.62 / 34% |
| depth imbalance change, 300 ms (up) | 0.63 / 37% | 0.63 / 38% | 0.63 / 37% |

- **Their fires' Binance move within 300 ms:** top taker 61% (nearby 3.5%), ranks 3-10 41% (3.5%), rank 2 13% (2.9%).
- **Strongest factor per family (|AUC - 0.5|):** TOP1: best-level flows 0.18, state 0.14, deep levels 0.13, other venues 0.08, Predict 0.04; RANKS3_10: best-level flows 0.19, deep levels 0.13, state 0.13, other venues 0.09, Predict 0.05; RANK2: best-level flows 0.17, deep levels 0.13, other venues 0.12, Predict 0.09, state 0.03.
- **Weakest at the top taker's fires:** spread (ticks) 0.50; deribit trades against it vs normal (300 ms) 0.50; okx swap price moved ahead of Binance, 5 s 0.51; coinbase trades against it vs normal (300 ms) 0.49; time left in the window 0.49; deep near-side removals vs normal (1 s) 0.51. Rank 2 also leans on binance spot price moved ahead of Binance, 5 s, near-side replacement (300 ms), depth imbalance change, 1 s.
- **Reading:** the top taker and ranks 3-10 fire on the same build-up: the imbalance rising their way, the far side shrinking without replacement, the near side posted, the depth imbalance following; trades, other venues and Predict barely mark their fires. Rank 2 fires on a slower mix (moves within 300 ms 13%). Every factor is a partial marker: present at roughly two in five fires and one in five ordinary moments.
<!-- /SMART_FACTORS_20261126_CLAUDE -->
<!-- SCORE_REPLAY_20261126_CLAUDE -->
## 2026-11-26 — taking at the public score's top-1% moments under Predict's rules loses: -1.12 c/sh at 1 s (random moments -1.46), ledger $-256 on 332 markets, every day negative; the Predict price moved away before 31% of its takes matched (random 8%)

[score_replay](reviews/take_reprice_20261125/score_replay.json) (take_stream's StreamBranch / one_stream and the venue-matched harness unchanged: decision = the moment + 1.5 ms feed + 2 ms, network 22 ms, the 150 ms speed bump, a marketable IOC at the Predict best known at the decision, 50-share takes, the PASSIVE_EXIT line, native tokens and fees, settlement value; decisions = the held-out trees v3 score's top 1% of each day's random moments, control = a seeded draw of as many; every complete market, 332 over the four days, holding 24% of the decisions; CPU projected on the first day and inside the small-round budget). USER: "we run the replay test first". Development evidence on consumed days; G = 4.

| | score's top 1% | random moments (control) |
|---|---:|---:|
| decisions in markets with a complete Predict book | 567 | 658 |
| takes sent | 501 | 631 |
| fully filled | 47% | 77% |
| partly filled | 16% | 13% |
| no fill: the Predict price moved away during the hold | 31% | 8% |
| no fill: other (book empty at the limit, cancelled) | 6% | 2% |
| value per share 1 s after the fill (after fee) | -1.12 c | -1.46 c |
| value per share 10 s after the fill | -0.26 c | -1.93 c |
| ledger at settlement (takes + exits + held) | $-256 | $-892 |

- **By day (score):** 10-23 $-71, 10-31 $-62, 11-01 $-66, 11-02 $-57. Ledger parts (score): take round trips $-19, exits $-191, held at settlement $-45; unresolved bound $-257 to $-238.
- **Top 0.3% of the score:** 61 takes, -0.95 c/sh at 1 s, -1.48 at 10 s.
- **Reading:** the score's moments are better than random ones (+0.34 c/sh at 1 s) but still lose: when its prediction is right, Predict's quotes move during our 172 ms (the price moved away before 31% of its takes matched, against 8% at random moments; fully filled 47% vs 77%), and the takes that do fill lose -1.12 c/sh at 1 s. At our latency the public score does not beat Predict's makers; the top taker's +2.0 c/sh on its filled orders fits acting about 50 ms before the move (TIMELINE), earlier than our path allows.
<!-- /SCORE_REPLAY_20261126_CLAUDE -->
<!-- SCORE_V3_20261126_CLAUDE -->
## 2026-11-26 — public score v3 on the direct factors (rates against each moment's own normal, replacement, deep-level dynamics, venue price gaps): the same as on raw amounts (trees AUC 0.836 → 0.839, top 1% 28.1% → 27.7%); its fires carry every pattern we found, more weakly than the score's top moments

[public_score3](reviews/take_reprice_20261125/public_score3.json), [score3_profile](reviews/take_reprice_20261125/score3_profile.json) (PUBLIC_SCORE's points, labels and evaluation; normal = the same rate over (t − 30 s, t − 1 s]; deep dynamics from every depth20 snapshot against the one before, the matching logic checked on synthetic snapshots; declared before the run). USER: "if refill rate is critical, we should use refill rate instead of raw amounts ... we should use the direct factors, not the raw amoutns". Development evidence; G = 4 days.

| model | AUC random / nearby | top 1% | top 0.1% | its fires in the top 1% |
|---|---:|---:|---:|---:|
| logistic v2 (raw amounts) | 0.814 / 0.789 | 29.3% | 44.4% | 8.9% |
| trees v2 (raw amounts) | 0.836 / 0.811 | 28.1% | 48.7% | 7.6% |
| logistic v3 (direct factors) | 0.809 / 0.783 | 25.8% | 41.5% | 6.2% |
| trees v3 (direct factors) | 0.839 / 0.817 | 27.7% | 40.6% | 7.4% |

- **What drives it (trees, held-out, a family shuffled; AUC drop):** state 0.162, venues 0.032, best flow 0.019, deep 0.004, predict 0.001.
- **The factors at the score's top moments and at its fires** (2,324 top-1% random moments of the trees, 232,087 random, 4,425 fires):

| share of moments with the factor above its normal rate | score's top 1% | all moments | top taker's fires |
|---|---:|---:|---:|
| far-side refills (300 ms) | 9% | 19% | 15% |
| far-side cancels (300 ms) | 28% | 21% | 32% |
| near-side new orders (300 ms) | 69% | 17% | 31% |
| trades against it (300 ms) | 7% | 10% | 7% |
| trades its way (300 ms) | 15% | 8% | 12% |
| far-side replacement BELOW normal (300 ms) | 83% | 56% | 76% |
| deep far-side removals, levels 2-20 (1 s) | 33% | 28% | 31% |
| deep near-side additions, levels 2-20 (1 s) | 43% | 24% | 31% |
| another venue moved >= 0.5 bp ahead of Binance its way (300 ms) | 32% | 4% | 13% |

- **Reading:** read as rates against normal, the order-book flows carry the information the raw amounts carried, no more; the state (far size, imbalance) still does most of the work. The top taker's fires show every direction we found (refills and counter-trades below normal more often, cancels, near-side posts and deep near-side additions above, replacement below, other venues ahead), each a modest shift from ordinary moments, while the score's top moments show them strongly: the public patterns mark where a level is ending, not when the top taker fires.
<!-- /SCORE_V3_20261126_CLAUDE -->
<!-- SCORE_V2_20261126_CLAUDE -->
## 2026-11-26 — public score v2: the order-book flows of our findings add little on top of the best-level state (AUC 0.811 → 0.814, top 1% 29.0% → 29.3%); its top moments are near-empty far levels, the top taker's fires are not

[public_score2](reviews/take_reprice_20261125/public_score2.json) (PUBLIC_SCORE's points, labels and evaluation; added family 'flow': far / near new orders, cancels and trades over 0-20 / 20-100 / 100-300 ms, time since the last new order / cancel each side, the far shrink split into withdrawn and traded, imbalance 20 ms before and its 100 / 300 ms change; declared before the run). USER: "do we include binance ob refill rate, far side shrink, near side new posts, and everything we need"; "show me the sauce of the score". Development evidence; G = 4 days.

| model | AUC random / nearby | top 1% | top 0.1% | its fires in the top 1% |
|---|---:|---:|---:|---:|
| logistic v1 | 0.811 / 0.788 | 29.0% | 44.0% | 8.4% |
| logistic v1 + flow | 0.814 / 0.789 | 29.3% | 44.4% | 8.9% |
| trees v1 + flow | 0.836 / 0.811 | 28.1% | 48.7% | 7.6% |
| logistic flow only | 0.780 / 0.752 | 25.3% | 34.2% | 7.4% |

- **What drives it (trees, held-out, a family shuffled; AUC drop):** best 0.139, long 0.027, venues 0.005, flow 0.004, depth 0.003, trades 0.002, predict 0.001. Logistic (standardized, refit on all days), largest weights: b_lfar1 -0.63, d_lfarcush -0.30, b_lupd +0.23, b_imb1 +0.19, f_far_wd_share__missing -0.16, d_lnearcush -0.16, d_lnear220 +0.15, t_since_ag -0.14.
- **Its top moments against the top taker's fires** (2,324 top-1% random moments, 232,087 random, 4,425 fires):

| median | score's top 1% | all moments | top taker's fires |
|---|---:|---:|---:|
| best-level imbalance its way | +0.96 | -0.02 | +0.35 |
| far side at the best (BTC) | 0.23 | 5.69 | 3.65 |
| near side at the best (BTC) | 12.1 | 5.4 | 7.5 |
| far side now / 300 ms ago | x0.42 | x1.00 | x0.96 |
| near-side new orders, last 100 ms (BTC) | 4.970 | 0.003 | 0.124 |
| far-side cancels, last 100 ms (BTC) | 0.039 | 0.001 | 0.037 |
| far-side refills, last 100 ms (BTC) | 0.004 | 0.003 | 0.005 |
| far shrink withdrawn, not traded (300 ms) | 95% | 67% | 100% |
| depth imbalance, 20 levels | +0.88 | -0.02 | +0.23 |
| ms since the last far-side refill | 50 | 66 | 57 |

- **Reading:** the flows we found carry the same information as the best-level state (flow alone AUC 0.780) and add little to it; the score's best moments are far levels nearly gone (0.23 BTC, imbalance +0.96, near side posted 5.0 BTC in 100 ms); the top taker fires on books that look much closer to ordinary (3.7 BTC, +0.35).
<!-- /SCORE_V2_20261126_CLAUDE -->
<!-- PUBLIC_SCORE_20261126_CLAUDE -->
## 2026-11-26 — a combined public score finds moments where Binance moves within 300 ms 29% (top 1%) to 44% (top 0.1%) of the time (base 2.5%), but not the top taker's: 92% of its fires are outside its top 1%, scored 7.7% on average while 61% are followed by a move

[public_score](reviews/take_reprice_20261125/public_score.json) (decision moments with no prior move its way: 232,087 random, 67,810 nearby, 4,425 of its fires; label = a move its way within 300 ms; six feature families, logistic and gradient-boosted trees declared before the run; trained on random + nearby moments, never on its fires, leave-one-day-out over the four days). USER: "yes we can build that score to check". Development evidence: the features were chosen from descriptive studies on these days; G = 4 days, point estimates; its fires are its filled orders only.

| logistic, all features | random moments | move within 300 ms | hits with the move >= 75 ms later | its fires above the threshold | their move rate |
|---|---:|---:|---:|---:|---:|
| top 1% | 2,324 | 29.0% | 58% | 8.4% | 88% |
| top 0.3% | 698 | 38.3% | 49% | 3.8% | 88% |
| top 0.1% | 234 | 44.0% | 52% | 1.9% | 87% |
| all | 232,087 | 2.5% | | 100% | 61% |

- **Ranking:** AUC 0.811 on random and 0.788 on nearby moments (gradient-boosted trees 0.836 / 0.810; top 1% 28.3%, top 0.1% 47.0%). Families alone (AUC / top-1% precision): best 0.79 / 27%; depth 0.74 / 16%; trades 0.56 / 8%; venues 0.54 / 17%; predict 0.54 / 6%; long 0.51 / 10%: the best level carries most of it.
- **Lead:** for top-1% hits the move comes a median 96 ms later (p25 38); 58% leave the >= 75 ms our path needs (TIMELINE).
- **Against the top taker:** its fires score 7.7% on average while 61% are followed by a move; 8.4% of them are in the score's top 1% (those: 88% followed by a move).
- **Reading:** public data yields a usable ranking (12x the base rate in its top 1%), mostly from the Binance best level, but it picks other moments than the top taker, at lower precision, and about half its hits come too late for our path. Whether taking at its top moments pays depends on Predict's quotes at our match time: the take replay under venue rules is the next measurement.
<!-- /PUBLIC_SCORE_20261126_CLAUDE -->
<!-- DEPTH_20261126_CLAUDE -->
## 2026-11-26 — the Binance book behind the best level leans the top taker's way before its quiet fires (20-level imbalance median +0.18 vs +0.06 nearby; 20% in the nearby top decile); depth imbalance is the strongest public signal so far (top decile: a move within 300 ms 12.3% vs 2.7%), still far below its fires (88% in the same decile)

[depth_deep](reviews/take_reprice_20261125/depth_deep.json) (depth20: top 20 levels per side, a snapshot every ~102 ms on E; the last snapshot at or before t, t − 300 ms and t − 1 s; FIRE_BREAKDOWN's fires, nearby moments and row groups; deciles from nearby moments, declared before the run). USER: "an we check deeper level in binance first". Checks: level-1 prices equal the bookTicker best at the snapshot's E for 98.8% / 99.8% of points; no snapshot within 250 ms for 1 fire / 253 nearby moments. Three trading days, its filled orders only; point estimates.

- **Before its quiet fires (quiet at the best level), the depth behind leans its way:** imbalance over levels 1-20 median +0.18 vs +0.06 (nearby quiet moments); 20% above the nearby 90th percentile, 5.4% below the 10th; levels 2-20 on its side 1.61 vs 1.28 BTC, on the far side 0.93 vs 1.12; far-side size within $2 behind the best 0.62 vs 0.73. Over 1 s the imbalance rose more often: 18% above the nearby 90th percentile.
- **As a public signal (nearby moments with no prior Binance move; a move its way within 300 ms):** 20-level imbalance bottom decile 1.1%, deciles 2-9 2.7%, top decile 12.3% (n 6,756); 5-level 12.7%; thinnest far-side cushion decile 9.5%; 1 s imbalance rise top decile 9.5%. After its fires in the same 20-level bins: 37% / 56% / 88%.
- **Reading:** the quiet fires are quiet only at the best level; behind it the book leans its way about twice as often as at nearby moments. Depth imbalance is the best single public signal measured (12% in its top decile against ~3% base; other venues, trends and Predict 5-9%, PUBLIC_SOURCES), and its fires in the same decile are right 88% of the time: depth explains part of where it fires, not when.
<!-- /DEPTH_20261126_CLAUDE -->
<!-- PUBLIC_SOURCES_20261126_CLAUDE -->
## 2026-11-26 — other venues' trades, longer windows and Predict fills do not explain the top taker's quiet fires: before them a trade burst elsewhere 6.8% (nearby 2.1%), a 5 s Binance trend 17% (14%), and the Predict price had moved its way 52% (40%), not against it; each public pattern alone lifts a Binance move to 5%-9% (base 2.7%-3.2%)

[cross_venue](reviews/take_reprice_20261125/cross_venue.json), [before_long](reviews/take_reprice_20261125/before_long.json) (FIRE_BREAKDOWN's fires and nearby moments and rows; quiet = no or little Binance best-level activity in the 300 ms before; declared rules in the scripts, the Predict price move added after the 11-01 rehearsal). USER: "So you recommend to include more exchanges ob dynamics, i agree. After this, we check the longer window > 300ms ... or something happens in predict fun ... then taker fill it back, we need the full information to tell". Three trading days, its filled orders only; each venue on its own exchange clock (offsets not measured); Predict legs timed 70%-99% per day.

- **Other venues (trades only: no other venue's order book is recorded):** a burst = aggressive volume its way over the last 100 ms above the venue's 99th percentile at nearby moments. Before its fires 1.9% (kraken) to 9.7% (bybit spot) per venue (nearby ~1% by construction); Binance futures ETH 7.8%, BTC 12.1%. Any of the eight: 29.0% vs 5.7%, but quiet 6.8% / 2.1%, far side shrank 25% / 9.6%, moved its way 69% / 40%: bursts come with Binance's own activity. Median lead 32-43 ms before its arrival.
- **Longer windows (Binance mid, 5 s before up to −300 ms, ±1 bp):** quiet fires against 7.9% / 5.9%, its way 9.4% / 7.9%, flat 83% / 86%; all fires flat 73% / 75%. Over 30 s, quiet fires p25 / p75 -1.08 / +0.89 bps (nearby -0.44 / +1.56). No trend-then-calm pattern.
- **Predict:** other takers fill in the same market within 5 s before 99.9% of fires (99.8% nearby); their net flow against it 48% / 51% (quiet): no fill-back. The Predict price (median fill, last 1 s vs 4-5 s before) had moved its way 52% / 42% (quiet 52% / 40%), against 35% / 43%. Its own fills in the market within 5 s 51% / 41%.
- **Each public pattern alone** (nearby moments with no prior Binance move; a Binance move its way within 300 ms): a burst elsewhere 9.1% (n 2,704), far side shrinking 9.0% (FIRE_BREAKDOWN), 5 s trend its way 7.1% / against 4.8%, Predict moved its way 5.2%; without them 2.7%-3.2%; after its fires 52%-75% (FIRE_BREAKDOWN rows).
- **Masked prints:** the Binance futures BTC / ETH trade files carry rows with price and size 0 (dropped here); FIRE_BREAKDOWN counted them as trades: 3.3% of 300 ms windows hold one, 14 of 5,930 fires change row (unchanged 5.82% → 5.95%): its table stands.
- **Reading:** none of the public data used so far explains the quiet fires, and no single public pattern comes near its accuracy. Not yet used: Binance futures depth beyond the best level (recorded: depth20, 100 ms). Not recorded: other venues' order books (and Binance spot's).
<!-- /PUBLIC_SOURCES_20261126_CLAUDE -->
<!-- FIRE_BREAKDOWN_20261126_CLAUDE -->
## 2026-11-26 — all of the top taker's fires by what Binance did in the 300 ms before: 24% with no or little book activity (a move follows 52%-57% vs 1.6%-2.3% at nearby moments), 31% with the far side shrinking (68% vs 9%), 25% after the price already moved its way; the 46% = fires with no prior move followed by one within 300 ms

[fire_breakdown](reviews/take_reprice_20261125/fire_breakdown.json) (5,930 fires, t = arrival at Predict; nearby = the same times ±5..30 s, 71,119; rows declared before the run, a partition, thresholds from quiet_before's rules; moves reconciled with the points table). USER: "can you tell me what does this 46% mean exactly? ... a part of them shows no activity, a part of them shows notable activity, can you show these data clearly". Three trading days (63% of its fires on 11-02); its filled orders only; point estimates.

| Binance in the 300 ms before | its fires | nearby | move its way within 300 ms (fires / nearby) | 1 s value c/sh | part of the 46% |
|---|---:|---:|---:|---:|---:|
| nothing changed (no trade, both best sizes within 1%) | 5.8% | 13.0% | 52% / 1.6% | +2.31 | 3.1% |
| small changes only (<= 2 trades, sizes within 10%) | 18.7% | 30.3% | 57% / 2.3% | +2.33 | 10.6% |
| price flat, far side shrank > 10% | 31.4% | 14.0% | 68% / 9.0% | +2.15 | 21.3% |
| price flat, near side grew > 10% | 5.6% | 6.9% | 38% / 3.0% | +1.78 | 2.1% |
| price flat, other changes (more trades, sizes the other way) | 12.1% | 27.4% | 65% / 2.9% | +2.60 | 7.9% |
| price moved against it | 1.1% | 3.8% | 65% / 3.9% | +1.54 | 0.7% |
| price already moved its way | 25.4% | 4.7% | 75% / 26.6% | +1.24 | 0.0% |
| all | 100% | 100% | 65% / 4.5% | +1.99 | 45.7% |

- **The 46%:** state_value's 'ahead' class = no move its way in the 300 ms before its arrival and one within 300 ms after (45.7%); 25.4% fired after a move its way had started, 28.9% saw none within 300 ms. A statement about price moves before and after, not about book activity.
- **Reading:** 24% of its fires (nearby 43%) come with no or little activity on the Binance best level and are still followed by a move 52%-57% of the time (nearby 1.6%-2.3%): the book does not show what it acts on. The far side shrinking under a flat price is the commonest pattern before its fires (31%, 2.2x its nearby share), yet at nearby moments with the same pattern a move follows 9% of the time, against 68% after its fires.
<!-- /FIRE_BREAKDOWN_20261126_CLAUDE -->
<!-- QUIET_BEFORE_20261126_CLAUDE -->
## 2026-11-26 — the Binance book before the top taker's decisions: the price is flat and trades are as rare as at nearby times, but the queues move (the far side at least halved before 26% of its ahead decisions vs 5%); the top of the book is unchanged before only 7% (nearby 12%)

[quiet_before](reviews/take_reprice_20261125/quiet_before.json), [quiet_local](reviews/take_reprice_20261125/quiet_local.json) (the 300 ms before its arrival at Predict; comparator = the same times shifted ±5..30 s in the same state at their own time, since uniform random times include quieter hours: book updates median 15 vs 19 per 300 ms; declared before the run: unchanged = no best price change, no trade, far and near size within 1%). USER: "you mean 46% of such cases, in -300ms - 0, nothing happened in binance orderbook? the orderbook remains the same?" The top taker traded on three of the four consumed days (one order on 10-23; 63% of its decisions on 11-02); point estimates.

- **The 46% are its decisions that land ahead of a move within 300 ms (2,709), not a still book.** Over the 300 ms before them: best price unchanged 98.4%; no trade 29% (nearby 31%; median 1 trade); far side at least halved 26% (nearby 4.9%), median change -6.4% (nearby +0.0%); near side's top quarter +16% or more (nearby +1.5%); size churn 1.39 BTC far, 2.01 near (nearby 0.70 / 0.76); book updates 25 vs 19. Top of the book unchanged: 6.7% (nearby 12.0%).
- **Thick book (2,408 decisions):** unchanged 9.0% (nearby 15.2%); far side halved 4.8% (0.7%), median -0.6%; near side's top quarter +16% (+1.0%); no trade 33% (35%). Thin book (864): far side halved 50% (nearby, same state 28%), median -50%.
- **Reading:** before its ahead decisions the price is flat and trades are as rare as usual; what moves is the queues (the far side drains, the near side is posted), strongly in thin books and weakly in thick ones, where the book looks almost as at nearby times. CLEARING's first example (unchanged for 300 ms) is one of the 9% of thick-book decisions with an unchanged top of the book.
<!-- /QUIET_BEFORE_20261126_CLAUDE -->
<!-- CLEARING_20261126_CLAUDE -->
## 2026-11-26 — a thick Binance far side is cleared about half by aggressive orders and half by cancels, after the top taker's decisions as after any thick-level move; matched on the book state, random moments are followed by a move 1.7% of the time vs its 48% (CORRECTS STATE_VALUE's sweep contrast)

[example_events](reviews/take_reprice_20261125/example_events.json) (state_value's points without a move their way in the previous 300 ms; cells = far-side size 10 x lean 6 bins, and those x no trade against in 100 ms x far-side refill <= the random median; thick = far > 3 BTC with lean < 0.6; examples drawn before the run, three per class, read in draw order). USER: "You mean currently when there is a big order on far side, the signal makes more sense right? What does it mean, can you give me an example, and what's the findings so far". Four consumed days, in-sample, its filled orders only.

- **The book state explains little of its hit rate:** at random moments with the same far-side size and lean as its decisions, a move their way follows within 100 ms 1.74% of the time (adding recent counter-trades and refill: 1.81%); after its decisions 48.1% (4,425 decisions; 0.2% / 0.4% in cells with < 30 random points left out). Thick book (2,408 decisions): 0.30% (0.30%) vs 33.2%.
- **How a thick far side is cleared (the level emptied within 150 ms):** after its decisions (1,001): the level at t a median 6.1 BTC; of what left it before the move 53% was bought (pooled; medians 3.03 BTC bought, 3.23 cancelled); the largest single-ms aggressive group 2.68 BTC = 42% of the level, 47 ms after its arrival; the move 49 ms after it. After random times (828; 173 saw a better far price first and 10 moved by a near-side improve, excluded; 645 kept): 5.2 BTC, 51% bought (2.36 / 3.12), largest group 2.10 BTC = 41%. Residual |level + new − cancels − bought| > 0.01 BTC: 1.0% / 1.7%.
- **Correction:** STATE_VALUE's contrast (largest sweep 2.42 vs 1.19 BTC, 8% cancel-only after random times) used moves within 300 ms, including random-time moves after a tick the other way; like for like its thick-book moves are cleared as any thick level is: what sets them apart is when the level goes, not how.
- **Examples (the first three of 1,001 thick-book decisions followed by a move within 150 ms):** (1) 10-31 02:03:02.426 UTC, bet down: bid 77,359.9 x 3.95 BTC, ask x 4.54 (lean +0.07), 0.000 BTC traded in the 300 ms before; at +15 ms 1.43 BTC of the bid cancelled; up to the move at +24 ms 1.45 BTC cancelled and 2.51 bought (largest one-ms group 2.29 BTC at +24), the ask up to 12.47 BTC; the mid moved $4.70 its way within 10 ms of the move; its 20 shares at 43.75 c (UP) +8.4 c/sh at 1 s. (2) 11-02 19:29:17.661 UTC, bet up: ask 76,940.3 x 8.10 BTC, bid x 1.82 (lean -0.63), 0.318 BTC traded in the 300 ms before; at +69 ms 2.62 BTC of the ask cancelled; up to the move at +72 ms 5.46 BTC cancelled and 2.65 bought (largest one-ms group 1.51 BTC at +72), the bid up to 6.93 BTC; the mid moved $6.95 its way within 10 ms of the move; its 30 shares at 17.44 c (UP) +1.7 c/sh at 1 s. (3) 11-02 16:21:07.866 UTC, bet down: bid 77,403.1 x 9.27 BTC (10.65 50 ms before), ask x 4.51 (lean -0.35), 0.041 BTC traded in the 300 ms before; at +2 ms 0.50 BTC of the bid cancelled; up to the move at +22 ms 9.44 BTC cancelled and 0.09 bought (largest one-ms group 0.08 BTC at +22), the ask up to 12.48 BTC; the mid moved $1.90 its way within 10 ms of the move; its 30 shares at 49.00 c (UP) +1.6 c/sh at 1 s. For contrast, thin book (first of 750 draws): ask 0.84 BTC vs bid 7.13 (lean +0.79); 0.38 BTC bought and 0.59 cancelled took it at +95 ms; -0.4 c/sh. Thick book, no move within 300 ms (first of 1,301): bid 25.8 BTC, lean -0.92; +0.8 c/sh.
- **Reading:** the top taker bets that a thick level goes within ~50 ms at moments when the book gives that well under 1%; when it goes, it goes the usual way (far-side makers cancel, the near side is posted, aggressive orders take the rest), and Binance's far-side cancels peak 14 ms after its arrival (FIRE_TIMING): it acts before Binance's makers react. What tells it is not in the Binance best level beforehand: another venue's move or flow that Binance's makers also react to, Binance depth beyond the best level, or its own or a client's flow.
<!-- /CLEARING_20261126_CLAUDE -->
<!-- STATE_VALUE_20261126_CLAUDE -->
## 2026-11-26 — which of the top taker's bets pay, and how much of its edge the Binance book explains: 26% of its decisions come with a visibly leaning book and a far side <= 3 BTC; 41% come with a thick, quiet book that is cleared ~50 ms after its arrival (sweep contrast CORRECTED in CLEARING)

[state_value](reviews/take_reprice_20261125/state_value.json), [sweep_print](reviews/take_reprice_20261125/sweep_print.json) (its 5,930 decisions on the settlement clock; random times = 30,000 per day, both directions; book state rule and buckets written from what its sends showed on these days: in-sample, descriptive). USER: "keep these findings recorded, any other more information we can find".

- **All three kinds of bet pay at 1 s (cents per share after fee):** ahead of a move within 300 ms 46% of decisions, move within 150 ms 94%, +3.37; just after a move 25%, 70%, +1.24; no move within 300 ms 29%, +0.47.
- **The book state alone is weak at random times:** the declared state (lean >= 0.3, no trade against in 100 ms, far-side refill at or below the random median, no move their way in 300 ms) holds 16% of the time and is followed by a move within 100 ms 1.8% (outside 1.3%); the top taker in the same state 65%. Lean >= 0.6 buckets 2.9%-5.0% at random times; trades against in the last 100 ms do not lower it.
- **Far-side size is where book precision lives:** far <= 0.2 BTC with lean >= 0.6: random 13.9% (time share 0.9%), the top taker 87% but only +0.85 c/sh; far 0.2-1: random 4.9%, top taker 75%, +1.98; far > 3 BTC with lean < 0.6 (73% of random time): random 0.3%, yet 41% of the top taker's decisions, right 33%, +2.33 c/sh.
- **How those thick-book moves happen:** after its sends the move comes a median 57 ms later, made by aggressive buying of 3.09 BTC (median; largest single-ms sweep 2.42, p75 5.06); moves after random times with a thick book: 1.48 BTC, largest sweep 1.19, 8% cancel-only (after its sends 0%). Its largest sweep lands a median 47 ms after its arrival; no concentration at round sizes. **CORRECTED in CLEARING:** the random-time set was not like for like; with the level emptied within 150 ms both are cleared about half by aggressive orders and half by cancels (53% / 51% bought), the largest sweep 42% / 41% of the level.
- **Reading:** 26% of its decisions come with a visibly leaning (>= 0.6) Binance level of <= 3 BTC on the far side (random-time precision 1.7-13.9%); for about 41% the Binance best level shows nothing and its order precedes the level's clearing by ~50 ms (cleared as any thick level is: CLEARING): an information source we do not see (another venue's flow, a client's order, or its own trading), not reconstructable from public Binance best-level data. A predictor from our data can only target the visible-book share.
<!-- /STATE_VALUE_20261126_CLAUDE -->
<!-- WINNERS_SUMMARY_20261126_CLAUDE -->
## 2026-11-26 — SUMMARY: how the top Predict taker trades BTC 5m, and how much public data reproduces (rewritten after SCORE_V2; supersedes this block's earlier text and the framings of WINNERS_TRIGGER / EARLY_SIGNAL / FIRE_TIMING where they differ)

Sources: FIRE_TIMING, TIMELINE, AT_SEND, PRETREND, ORDERBOOK, STATE_VALUE, CLEARING, QUIET_BEFORE, FIRE_BREAKDOWN, PUBLIC_SOURCES, DEPTH, PUBLIC_SCORE, SCORE_V2 (all 2026-11-26). The top taker (0x7cab…c0AD): 5,930 decisions on the three days it traded (one order on 10-23; most on 11-02), its filled orders only; four consumed days; point estimates; development evidence, not validation.

1. **Clock:** settlement ids (UUIDv7) time every order; arrival at Predict = settlement − 150 − 34 ms (±~15 ms; the Predict / Binance clock offset is not measured).
2. **Race (ms from the Binance move, medians):** its order reaches Predict -49 (middle half -94 to -17) and matches +101; Predict makers pull +84; REPRICE-8 decides +12.5, arrives +34.5, matches +184.5.
3. **Its bets (1 s value, c/sh after fee):** 46% land before a move within 300 ms (+3.37), 25% just after a move started (+1.24), 29% see none within 300 ms (+0.47); all +1.99.
4. **Binance in the 300 ms before its fires (FIRE_BREAKDOWN):** 24% with no or little best-level activity (a move follows 52%-57%; nearby moments 1.6%-2.3%); 31% with the far side shrinking under a flat price (68% vs 9%); 25% after a move started; 19% other. Around its send: trades against it 0.17x, far-side new orders 0.30x, far cancels 0.97x, near-side new orders 1.91x normal: order-book dynamics, not trading; over the 5 s before its quiet fires the price was flat 83% (nearby 86%).
5. **Thick far side (> 3 BTC, 41% of its decisions):** matched random moments see a move within 100 ms 0.30%, its decisions 33%; such levels are cleared about half bought, half cancelled (53% / 51% bought after its fires / random moments); Binance's far-side cancels peak 14 ms after its arrival (FIRE_TIMING).
6. **The book state alone explains little:** random moments matched on far size x lean are followed by a move 1.7% of the time, its decisions 48%.
7. **Other public sources:** other venues' trade bursts before 29% of its fires vs 6% (quiet fires 6.8% vs 2.1%); Predict: no fill-back (others' flow against it 48% vs 51%), its price had moved its way 52% vs 42%; depth behind the best leans its way before quiet fires (20% in the nearby top decile).
8. **Public score (all sources, v2 with the flows):** top 1% of moments 29% followed by a move within 300 ms (base 2.5%), top 0.1% 44% (trees 49%); 58% of top-1% hits leave the 75 ms our path needs; driven by the best level; its top moments are near-empty far levels (0.23 BTC, imbalance +0.96), the top taker's fires are not (3.7 BTC, +0.35); 91% of its fires fall outside the score's top 1%. v3 on the direct factors (rates against normal, deep dynamics, venue gaps): the same (trees AUC 0.839, top 1% 28%; SCORE_V3); its fires show every pattern we found, each a modest shift from ordinary moments.
9. **For us:** public data ranks moments usefully but catches a level's end, not the top taker's earlier timing; its source remains unseen (candidates: other venues' order books, not recorded; private flow). Taking at the score's top-1% moments under Predict's rules (SCORE_REPLAY): -1.12 c/sh at 1 s, ledger $-256 on 332 markets, every day negative; the price moved away before 31% of its takes matched (random 8%).
<!-- /WINNERS_SUMMARY_20261126_CLAUDE -->
<!-- ORDERBOOK_20261126_CLAUDE -->
## 2026-11-26 — the winners' signal is order-book dynamics in a quiet market: asks stop being refilled (cancels normal), bids are added, sellers vanish; traded volume is below normal

[timeline2](reviews/take_reprice_20261125/timeline2.json) (first moves, the 20 ms around the top taker's median send = 60-40 ms before the move; x normal = vs the same times ±5..30 s). USER: "Do you mean it is mainly Orderbook dynamics? ... no big difference in executed trades or volume"; "keep these findings recorded".

| Binance at its send | moves it caught | all first moves |
|---|---:|---:|
| new asks | 0.30x | 0.64x |
| ask cancels | 0.97x | 0.82x |
| new bids | 1.91x | 1.82x |
| buy trades | 1.20x | 0.51x |
| sell trades | 0.17x | 1.41x |
| total traded | 0.63x | 0.94x |
| net buy − sell volume per move | +0.011 BTC | -0.021 BTC |

- **Reading:** the ask side thins because what leaves is not replaced (new asks 0.30x, cancels 0.97x), not because makers pull harder; bids are added (1.9x); selling nearly stops (0.17x) while buying is about normal (1.20x), so total volume is 0.63x normal and the net flow their way is small in BTC. A volume trigger would not see it; per-side refill / posting rates and the share of sell trades do. Consumed days; its filled orders only.
<!-- /ORDERBOOK_20261126_CLAUDE -->
<!-- PRETREND_20261126_CLAUDE -->
## 2026-11-26 — the moves the top taker catches are not trend continuations: sellers step away from a quiet book (less prior drift than other first moves)

[pretrend](reviews/take_reprice_20261125/pretrend.json) (timeline2's first-move sets reproduced: 2,736 caught, 7,454 sampled). USER: "You mean mainly the other side decreases the flow? For example, if the bid side is trending, the trend continues and the selling side slows down, is this the case". Windows end 300 ms before the move; four consumed days, point estimates.

- **No price trend behind them:** over the second before (to −300 ms) the price did not move for 83% of the caught moves (all first moves 72%); over 5 s it had drifted their way for 33%, against for 24% (all first moves 48% / 18%); net ticks their way +0.8 vs +2.9. A tick against them in the last 300 ms (a bounce): 1.1% vs 7.6%.
- **The selling side goes quiet (x normal, caught vs all first moves):** trades against them 0.5 / 0.2 / 0.17 / 0.12 at −300..−200 / −200..−100 / −60..−40 / −20..−5 ms (all 0.7 / 0.8 / 1.4 / 21); new orders on the far side 0.5 / 0.3 / 0.3 / 0.2 (all 0.7 / 0.6 / 0.6 / 2.0); the bid side builds: new orders on their side 0.9 → 1.9; trades their way stay below or near normal until −40 ms (0.3 → 1.2), then 3.6 and 26.
- **Reading:** the signature is one-sided absence: sellers stop hitting bids and stop posting asks while bids keep arriving, so the far side drains and a little buying finishes it. Other first moves come with more prior drift and sellers still active right up to the move. Outcome-selected (its filled orders only).
<!-- /PRETREND_20261126_CLAUDE -->
<!-- AT_SEND_20261126_CLAUDE -->
## 2026-11-26 — Binance at the top taker's send: no trigger event; trades against them and far-side refills have stopped, the trades their way come 20-40 ms later

[timeline2](reviews/take_reprice_20261125/timeline2.json), [chart](reviews/take_reprice_20261125/timeline_chart2.html). USER: "You mean they send at around -50ms right? Then we check what happens in Binance around that time". Moves = first moves (no move in the same direction in the previous 300 ms): the 2,736 the top taker's orders landed ahead of vs 7,454 sampled; flows as a multiple of the same flow at the same times ±5..30 s; four consumed days, point estimates.

- **Send timing:** its order reaches Predict a median 49 ms before the move (middle half 94 to 17 ms before); the most common 5 ms bin is 20-15 ms before.
- **At its send (the 20 ms around −50) vs all first moves:** trades their way 1.2x normal (all 0.5x); trades against them 0.2x (all 1.4x); new orders on the far side 0.3x (all 0.6x); far-side cancels 1.0x (all 0.8x); new orders on their side 1.9x (all 1.8x); imbalance their way +0.49 (all +0.56; random +0.04).
- **After its send:** trades their way 3.6x at −40..−20 ms, 14x at −20..−10, 42x at −10..−5; far-side cancels 2.3x / 4.1x in the last 20 / 10 ms.
- **Reading:** at its send nothing fires on Binance; what marks the moves it catches is what has stopped: almost no selling against the lean and few new orders refilling the far side (both below the rate before other first moves), with the book leaning about as much as before any first move. Imbalance alone does not separate them; the absence of counter-flow does. Outcome-selected (its filled orders only).
<!-- /AT_SEND_20261126_CLAUDE -->
<!-- TIMELINE_20261126_CLAUDE -->
## 2026-11-26 — one race on one clock: the top taker's order reaches Predict a median 49 ms before the Binance move, ours +34.5 ms after (CORRECTS the "~15 ms" of FIRE_TIMING)

[timeline](reviews/take_reprice_20261125/timeline.json), [chart](reviews/take_reprice_20261125/timeline_chart.html) (t = 0 = the first Binance futures mid change in the taker's direction, as fill_rate's onset). USER: "show me a clear timeline of the events ... I want to check the difference". Four consumed days, point estimates.

- **Correction:** FIRE_TIMING's "orders land ~15 ms ahead of the tick" read the peak 5 ms bin of the emptied-level rate (+14 ms after arrival), i.e. the most common lag, not the median. Per order: of the top taker's 5,930 decisions, 46% land before a move that comes within 300 ms, 25% land just after a move began (median 28 ms after it), 29% see no move within 300 ms. For the first group the arrival is a median -49 ms from the move (middle half -94 to -17); the takers who took REPRICE's aimed quotes (M50 clock, fill_rate) -57 ms (middle half -126 to -11).
- **The race (medians, ms from the move):** top taker arrives -49, matches +101 after the speed bump; Predict makers pull the quotes REPRICE aimed at +84 (middle half +50 to +135); REPRICE-8 sees the move +9, decides +12.5, arrives +34.5 (22 ms assumed path), matches +184.5. We land 83.5 ms after the top taker and match 83.5 ms after it, 100.5 ms after the median pull.
- **What arriving with them would take:** deciding at -74.5 ms on the 22 ms path (-54.5 ms on a 2 ms path); the mean imbalance toward the move at -74 ms is +0.45 before the moves the top taker caught and +0.58 before every Binance move (40,000 sampled; random times +0.04). The build-up precedes every move, stronger on average than before the top taker's moves.
<!-- /TIMELINE_20261126_CLAUDE -->
<!-- FIRE_TIMING_20261126_CLAUDE -->
## 2026-11-26 — when the winning takers fire, to ~15 ms: their orders reach Predict ahead of Binance's level emptying, on a 300 ms build-up of imbalance (lead CORRECTED in TIMELINE: median 49 ms, not ~15)

[fire_times](reviews/take_reprice_20261125/fire_times.json), [fire_events](reviews/take_reprice_20261125/fire_events.json), [fire_arrival](reviews/take_reprice_20261125/fire_arrival.json). USER: "we first need to get the time when the takers fire, then we check what happened, to figure out how fast we need to be ... detect the signals early enough". Top taker all 5,930 bursts (orders sharing market and fill time within 2 ms); ranks 2-10 a seeded 19,990-burst sample; null = shifts of ±5..30 s; four consumed days, point estimates.

- **Fire clock:** every order of the top-10 takers has a settlementId (UUIDv7, the venue's ms creation time; several makers = several settlements in one ms, span > 10 ms for 0 of 4,039 top-taker orders). The M50 send times used so far agree within ±15 ms (IQR) on websocket-timed first legs (settlement − M50: p5 4, p50 33, p95 75 ms; 4,033 orders) but are off on book-timed ones (p5 -172, p50 55, p95 695 ms; 2,156 orders, 35%), so winners_trigger, depletion_cause and trigger_logic mis-timed about a third of the top taker's orders. Binance events line up more sharply on the settlement clock for both kinds of legs. Estimated arrival at Predict = settlement − 150 − 34 ms (the median settlement lag over the book-stamped trade on websocket-timed fills); the venue / Binance clock offset is not measured (both AWS Tokyo).
- **What Binance does around their arrival (5 ms bins vs random times):** aggressive trades their way rise from ~2-10x through the 300 ms before to a peak at +9 ms; the opposite best level empties (the tick) at a peak +14 ms after their arrival (elevated >= 2x throughout the 300 ms before: multi-tick moves); opposite-side cancels rise only from -6 ms and peak at +14 ms (makers react after); near-side posts are elevated throughout and peak at +19 ms. The Binance mid moves their way within 150 ms after the arrival for 61% of the top taker's orders vs 2.5% at random (ranks 2-10 31%).
- **The build-up they fire on:** best-level imbalance their way +0.20 at arrival − 300 ms, +0.29 at − 100, +0.37 at − 20, +0.42 at arrival (random +0.035); the opposite level (median) 4.4 → 2.6 BTC (random 5.7), the near level 7.3 → 8.9 (random 6.2). The opposite level's shrink over the 300 ms is 72% withdrawn net of re-adds (33% traded on the M50 clock for the same orders vs 28% here: the earlier split holds); AUC of the withdrawn part 0.678, traded 0.625. Share of the pre-arrival excess already in 20 ms before arrival: trades 56%, emptied levels 78%, near posts 81% (100 ms before: 21% / 35% / 36%).
- **The last 10 ms before their arrival:** nothing (no trade their way, opposite cancel, emptied level or near post) for 49% of sends vs 73% at random; a near post only 18% vs 11%; opposite cancel + near post 13% vs 5.7%; a sweep in progress (all four) 6.1% vs 0.2% (followed by the tick 81%). Any trade their way 13% vs 2.8%; a level emptied within 20 ms before 10.7% vs 0.5%.
- **Reading:** the top taker mostly fires on a state (a book leaning their way, built over ~300 ms by the near side filling and the opposite side not being refilled), not on one event; a sweep in progress (trade, cancel, emptied level and near post all within the last 50 ms) precedes 15% of sends vs 1.0% of random times. The emptied-level rate peaks in the 5 ms bin at +14 ms after their arrival (the most common lag; the per-order median lead is 49 ms, see TIMELINE, which supersedes this block's ~15 ms lead and ~45 ms gap: REPRICE lands 83.5 ms behind). Arrival ±~15 ms per order; consumed days.
<!-- /FIRE_TIMING_20261126_CLAUDE -->
<!-- TRIGGER_LOGIC_20261126_CLAUDE -->
## 2026-11-26 — the top taker's trigger is not one threshold: imbalance, trades their way, a growing near side and a just-printed tick all raise its firing rate; no state rule reaches its accuracy

[trigger_logic](reviews/take_reprice_20261125/trigger_logic.json) (winners_trigger points + the depletion_cause split, rows aligned; the stored AUCs, hit rates and the top taker's held-out model AUCs reproduced). USER: "you mean the logic is when it shows a big imbalance, they fire. is it related to trades, like trading amount"; "add these inputs as well". Buckets and rules fixed before the result; lift = share of sends / share of random times; "tick" = the Binance futures mid moves their way within 150 ms. Point estimates, four consumed days.

- **Imbalance:** at >= 0.8 their way the top taker fires 3.4x as often as at random times (35% of its sends vs 10%), tick 73% vs 14%; but 24% of its sends come with the imbalance against it (lift 0.51; tick 23% vs 0.4%).
- **Traded amount (aggressive their way over 300 ms, net):** >= 2 BTC lift 9.3 (14% of sends vs 1.5%; tick 59% vs 22%); 44% of sends follow no net trades their way (lift 0.73; tick 45% vs 1.3%). Imbalance >= 0.8 with >= 2 BTC: lift 19 (10% of sends).
- **The added inputs:** near side grown >= 3 BTC lift 6.3 (26% of sends), withdrawn >= half the opposite level 4.4 (24%), traded >= half 6.1 (17%), a tick just printed 6.3 (27%). A depth-3 tree (held-out AUC 0.759 / 0.737 / 0.698): strongest leaf near growth > 2.93 BTC and imbalance > 0.47, lift 8.6, 23% of sends (tick 66% vs 26%).
- **Models of the sends (held-out AUC, days with >= 50 sends):** the seven inputs 0.727; winners_trigger's 30 features 0.755; the 30 + the four new 0.760 (ranks 2-10 0.704 → 0.712; the rest 0.581 → 0.581). In the seven-input model the withdrawn share has the largest weight (1.05 standardized; traded amount 0.33, near growth 0.31, opposite size -0.30).
- **No state rule reaches its accuracy:** the best of the ten declared rules (imbalance >= 0.8 and >= 0.5 BTC their way, 1.4% of random times) is followed by the tick 33% of the time; the top taker hits 51% overall and 71% inside that state. In the tree's quietest leaf (28% of its sends, 65% of random times) it hits 32% vs 0.6%. Its timing inside a state carries information these inputs do not show (or our ±30 ms send-time error).
- **Its size does not follow the signal:** 5,368 decisions (its orders sharing market and first fill time), 86% a single order, median 30 shares in every imbalance and amount bucket (Spearman -0.03 / -0.02).
<!-- /TRIGGER_LOGIC_20261126_CLAUDE -->
<!-- DEPLETION_CAUSE_20261126_CLAUDE -->
## 2026-11-26 — the opposite Binance level before the winners' sends: makers mostly withdraw it; when it empties, trades take about half

[depletion_cause](reviews/take_reprice_20261125/depletion_cause.json), [readout](reviews/take_reprice_20261125/depletion_readout.json), [probe](reviews/take_reprice_20261125/depletion_probe.json) (the winners_trigger points, four consumed days; bookTicker on E as bt_feats; aggressive trades at exactly that price, de-duplicated by id). USER: "When opposite price level disappears causing imbalance, does it correspond to a trade, or the best level shrinks because maker withdraws". Point estimates (four days, no interval).

- **Top taker, the opposite best level at s − 300 ms followed to the send s (6,086 of 6,188 sends):** mean 5.78 BTC, of which 2.08 goes in the 300 ms: traded 0.69, withdrawn net of re-adds 1.39 (traded 33%). At random times 0.23 BTC goes (traded 45%).
  - Level still there at the send (4,414 sends): 5,764 BTC shrink, traded 11% (random times 46%).
  - Level gone before the send (27.5% of sends vs 4.5% at random times): traded 51% of its volume; emptied with no trade at all 0.2%.
  - In the hold (s, s + 150] the level at s goes for 51.5% of sends (2.5% at random): traded 56% of its volume, fully swept 41%, emptied with no trade 0.9%. After a level went before the send the next goes in the hold 64% of the time (47% otherwise; random 21% / 1.7%).
- **Both parts carry the signal:** AUC vs null of the withdrawn part 0.668, the traded part 0.638 (the depletion feature 0.725); the withdrawn part separates more on 11-01 and 11-02, the traded part on 10-31 (0.677 vs 0.666). Ranks 2-10 alike (traded 15% while the level stays, 56% when it goes; AUC 0.649 vs 0.619); everyone else leans on trades (traded part 0.544 vs withdrawn 0.530).
- **The imbalance:** at the top taker's sends the best-level imbalance their way rises from +0.20 at s − 300 to +0.43 at s (random +0.06 / +0.06); 0.156 of the 0.227 rise from the opposite level shrinking, 0.070 from the near level growing (median 7.3 → 9.1 BTC; random 6.4 → 6.4).
- **Checks:** bt_depl300 recomputed on all 1,174,578 points (0 mismatches) and its stored AUC reproduced per group; V matches a brute-force sum on 282 points (max diff 5.9e-11); one trade-id gap per day (220 / 19 / 171 / 4459 ids), windows over it excluded. The declared reliability test FAILED: 10.2% of the aggressive volume at the best price (296,953 BTC) has no equal visible drop within (E − 2, E + 1] ms (> 5%), so the traded shares are upper bounds. A probe built after that failure (10-31): the share does not fall with a wider window (11.7% / 12.9% / 12.5% / 13.2% at 1 / 2 / 5 / 20 ms) or on T (11.4%), so not timing; 93% of that volume is a smaller drop than traded (the full drop shows within 5 ms in 74% of those trade-ms: refilled at once), 6% no quote update; trades inside the shown spread 0.2% of aggressive volume.
- **Reading:** a shrinking opposite Binance level is mainly makers pulling (net of re-adds); a vanishing one is about half traded, and a trade almost always takes the last of it. A predictor needs the bookTicker size stream (cancels), not only trades. 27.5% of the top taker's sends follow a tick that already printed, betting on the next. Consumed days.
<!-- /DEPLETION_CAUSE_20261126_CLAUDE -->
<!-- WINNERS_TRIGGER_20261125_CLAUDE -->
## 2026-11-25 — the winning takers' signal: Binance futures' best-level queue predicts the next tick ~150 ms ahead

[winners_trigger](reviews/take_reprice_20261125/winners_trigger.json) (four venue-complete consumed days; taker of every leg from the REST match records, ambiguous keys excluded; send time = first trade − 150 ms, ±30 ms; declared 12-shift null). USER: "Proceed to find their signal".

- **Who:** 11,675 takers, 344,555 orders, all takers -0.85 ¢/sh at 1 s. The most profitable, 0x7cab…c0AD, 6,189 orders, 182,781 shares, +1.93 ¢/sh (+$3,526 at 1 s over the days it traded; one order on 10-23). Ranks 2-10 together +0.79 ¢/sh over 49,019 sampled orders.
- **Their bet comes true:** the Binance futures mid moves their way within 150 ms after the top taker's send for 51% of orders vs 2.5% at random times in the same markets (300 ms: 57% vs 4.2%); ranks 2-10 27% vs 2.1%; everyone else 7.1% vs 1.7%.
- **What precedes their send (top taker, AUC vs null; steady across 10-31 / 11-01 / 11-02):** the opposite Binance best level depleting over 300 ms 0.72 (median 24% gone vs 0%); best-level imbalance their way 0.70 (+0.57 vs +0.06); a thin opposite best level 0.69 (inverted; 2.6 vs 5.7 BTC); aggressive flow their way over 300 ms 0.64; a thinner opposite quote on Predict 0.63 (inverted; 113 vs 221 shares). Past Binance mid returns and other venues are weaker.
- **A combined model of their sends (logistic, leave-one-day-out):** top taker AUC 0.74-0.77 on the three days it traded (10-23 fold: one order, uninformative); ranks 2-10 0.67-0.74; everyone else 0.56-0.61.
- **Reading:** the winning takers predict the next Binance futures tick from its best-level queue (thin, imbalanced, being eaten) and send ~150 ms ahead so their Predict order lands as the tick prints. The data we hold carries the signal; our own predictor and its take economics are not built or tested. Consumed days.
<!-- /WINNERS_TRIGGER_20261125_CLAUDE -->
<!-- EARLY_SIGNAL_20261125_CLAUDE -->
## 2026-11-25 — the takers who beat us anticipate Binance moves; no public venue's price shows it first

[early_signal](reviews/take_reprice_20261125/early_signal.json) (four days, every venue present), [inflight](reviews/take_reprice_20261125/inflight.json) (five days). USER: "check how do we find the earlier signals". REPRICE-8 events; declared 12-shift nulls (+-5..30 s); positive control passes.

- **Clocks first:** the path's Predict receipt times are Tokyo-equivalent (raw receipt on this us-east-1 research server, median 129 ms after Predict's stamp, shifted ~74 ms; matches the Tokyo host's own measurement, median 53 ms); Predict stamps are at most ~8 ms early (Tokyo receipt − stamp >= 13 ms). The websocket-timed legs run ~50 ms after the book-stamped trades, so the earlier venue test (lead_venues, takers_timing) placed the takers' orders ~50 ms late.
- **Anticipation, not orders that happen to be in flight:** the stale side's best level is mostly consumed within 150 ms after the Binance onset (orders sent before the move) in 40% of events vs 5% at random times in the same markets (any trade on it 78% vs 21%); in the 150 ms before the onset (orders sent 150-300 ms before) 12% / 33%. Value of those trades at 1 s after fee: +4.2 / +6.6 ¢/sh vs -0.8 at random times.
- **No public precursor explains it:** in the 400 ms before the winning takers' orders, each feed exceeds its null q95 in 6%-24% of events (null 5%; highest depl_binance_fut, px_binance_fut, flow_binance_fut); any of the 11 in 50% vs 25% at random times. Other venues move before the Binance onset as often when nobody came early as when they did (largest gap 0.05).
- **What it implies:** the anticipating flow is profitable with low precision (about +4 ¢/sh when right vs about −0.8 when wrong), so a weak combined predictor of the Binance move over the next ~150 ms (Binance order-book and trade microstructure, other venues) is the candidate signal; not built or tested.
<!-- /EARLY_SIGNAL_20261125_CLAUDE -->
<!-- WHY_FILL_20261125_CLAUDE -->
## 2026-11-25 — why we fill 2-3 %: the quotes leave the book before an order decided at our trigger can arrive; the takers who win ordered before Binance moved; 20 ms less network flips REPRICE positive in replay

[why_markout](reviews/take_reprice_20261125/why_markout.json), [fill_rate](reviews/take_reprice_20261125/fill_rate.json), [stage L](reviews/take_reprice_20261125/latency_readings.json) (declared 24e49152a / d63878870, [checks](reviews/take_reprice_20261125/latency_checks.json) pass). USER: "why we only fill 2-3%, is it we miss some good signals or the latency issue". 408 complete markets, five consumed days; controls (parity with the engine's take marks, dFV >= D, t0) pass, falsifiers fire.

- **Our signal is valuable; we fill the leftovers:** REPRICE-8 takes valued at our limit on arrival: all sent +8.98 ¢/sh at 1 s; filled +0.69, quotes other takers got +10.03, quotes makers pulled +8.11.
- **When the aimed quote left the book (REPRICE-8, share of 3,789 sent takes):** before our decision 17%; within 150 ms after it (no order decided at our trigger arrives in time, at any network speed) 62%; inside our 22 ms network 7%; still shown on arrival, consumed / cancelled per the queue rules 12%; filled 2.6%.
- **Our trigger is not late on its own data:** the move's first Binance tick is a median 9 ms before our trigger; a 2 / 4 ¢ threshold fires a median 5 / 3 ms earlier (>= 150 ms earlier for 7% / 4%).
- **The takers who win ordered before Binance moved:** their orders (first trade − 150 ms) precede the move's first tick for 83% (median 57 ms before); at the latest instant they can have decided, no Binance mid tick in the previous 250 ms for 80% (placebo 2 s earlier 95%), next mid move their way within 150 ms for 80% (placebo 2%). Makers' cancels (not held) follow the tick (93%, median 84 ms after), so a clock offset does not explain the takers' lead. Their signal leads the Binance futures mid; not identified.
- **Latency headroom (hypothetical path, not a measured latency):** 152 ms (2 ms network): REPRICE-16 +$43.94 (lower +$42.32, 4 / 5 days), REPRICE-8 +$77.83 (3 / 5); 162 ms +$8.64 / −$9.77; 172 ms −$23.67 / −$47.29. Fills 16 ¢: 30 → 55, 8 ¢: 99 → 162. pays_at_152 True, pays_at_162 False (multiplicity 4; thresholds informed by these days). A 2 ms path to Predict with a 1.5 ms Binance feed needs the two venues co-located.
<!-- /WHY_FILL_20261125_CLAUDE -->
<!-- TAKE_REPRICE_20261125_CLAUDE -->
## 2026-11-25 — takes only on large move-implied repricings: entries turn positive, totals stay negative (consumed days)

[Report](reviews/take_reprice_20261125/report.md), [declaration](reviews/take_reprice_20261125/declaration.md) (frozen de5a3784e; mechanical fix M1 2a5aa46fc for one day's empty input), [checks](reviews/take_reprice_20261125/checks.json) all pass. USER: "proceed to find their selection rules". 408 complete markets, venue-matched, thresholds informed by the winners on these days (optimistic).

- **Totals at settlement:** REPRICE-4 −$130.44, REPRICE-8 −$47.29, REPRICE-16 −$23.67, REPRICE-8 at 192 ms −$58.95, vs STREAM-172 −$379.42; beats_stream on 4 / 5 days for every threshold; profitable_D false for all; holds_at_192 False.
- **Entries:** take value after fee at 1 s +0.27 / +1.22 / +1.20 ¢/sh (4 / 8 / 16 ¢) vs -0.30 for STREAM: the winners' rule points the right way.
- **Why still negative:** we win few of these races (fills 3.5% / 2.6% / 1.9% of takes sent; limit moved 85% at 8 ¢), and the maker exit plus the carry give the entry edge back (REPRICE-8: exits −$23.23, held −$21.74).
<!-- /TAKE_REPRICE_20261125_CLAUDE -->
<!-- TAKE_STREAM_20261125_CLAUDE -->
## 2026-11-25 — stream-decided takes and Binance book-shrinking triggers under venue rules: all negative (consumed days)

[Report](reviews/take_stream_20261125/report.md), [declaration](reviews/take_stream_20261125/declaration.md) (frozen 4c5cf27de before any run; resource amendment R1 after the first-day projection refusal), [checks](reviews/take_stream_20261125/checks.json) all pass (K1 grid parity, take timing, 2,448 ledgers re-accounted, 1 USDT minimum). USER: use the stream price, test the book-shrinking signal, take only the best level (MARKET order at the known best, zero slippage). 408 complete markets, five v3 days.

- **Race ([race_check.json](reviews/take_stream_20261125/race_check.json)):** stream decisions reach Predict before 62% of the tick-reacting competitor orders (grid 31%; 49% / 39% at +10 / +20 ms) and none of the early ones; any-size halving reaches 26% of the early ones.
- **P&L at settlement:** GRID-172 −$372.07, STREAM-172 −$379.42 (limit moved 77% vs 86%; take value -0.30 ¢/sh at 1 s vs -0.49), STREAM-192 −$283.91, STREAM+DEPL-172 −$5,562.75 (371,025 taker shares), STREAM+DEPLS-172 −$2,319.53, STREAM+DEPLS-192 −$2,030.47. Readings: stream_beats_grid True (4 / 5 days, total −$7.35), depletion_adds False, strict_depletion_adds False, profitable_172 False, holds_at_192 False.
- **Their selection rule ([selection](reviews/take_stream_20261125/selection.json), [repricing](reviews/take_stream_20261125/selection_dfv.json); winners = 8,560 competitor fills, ours = 480 STREAM-172 fills, four days):** the move-implied repricing of the quote (binary fair value now − 250 ms ago, in the take's direction) has a median 11.2 ¢ for the winners vs 1.75 ¢ for ours; standardised move 10.8 vs 4.1 sigma; winners take in calmer markets (vol median 0.14 vs 0.27 bps/sqrt s) near the strike. Above 8 ¢ of implied repricing: winners 59% of shares at +4.98 ¢/sh after fee at 1 s, ours 12% at +0.04. The fair-value level itself does not separate (model level miscalibrated vs Predict); the change does. Chosen on consumed days: any threshold needs untouched days.
- **Reading:** arriving earlier buys more fills but not value: our take is still worth ≈ 0 to −0.5 ¢/sh at 1 s, while the competitors' winning fills were worth +3.0. The winners are selective (which quotes are stale by more than the costs), not only fast; the shrinking-book signal taken on every halving is noise (most fires are false alarms).
<!-- /TAKE_STREAM_20261125_CLAUDE -->
<!-- TAKE_EXIT_VENUE_20261125_CLAUDE -->
## 2026-11-25 — take + maker exit under venue rules: loses on every setting (review 4e67e0856's next priority; consumed days)

[Report](reviews/take_exit_venue_20261125/report.md), [declaration](reviews/take_exit_venue_20261125/declaration.md) (declared before any run; amendments R1–R3 before their runs), [checks](reviews/take_exit_venue_20261125/stage2_checks.json) all pass (session 1622c91e). USER: "Can you also check the review commit and run the comparison tests".

- **Venue fact:** Predict holds every order except a post-only LIMIT for `speedBump.delayMs` before it can match, and the order cannot be removed meanwhile; makers' removals are not delayed. BTC up/down: delayMs 150, isRemovalLocked true (every market object of 2026-11-25). The changelog dates the mechanism on up/down markets to 2026-06-26 and the market field to 2026-11-10, so it applied on every replay day (values then not recorded). Every earlier take result assumed the take reaches the book 58 ms after the decision.
- **Stage 1 (speed bump only; 408 complete markets; settlement, ties 50 / 50):** BASE +$1,880.64 at 58 ms → −$230.03 at 208 ms (1 / 5 days) and −$293.52 at 172 ms (0 / 5); FLOOR +$2,360.47 → +$73.56 (2 / 5) and −$64.33 (2 / 5). 172 ms = ~22 ms one way + 150 ms, the best case. Takes with the limit moved: 86% at 172 ms, 91% at 208 ms (BASE).
- **Stage 2 (venue-matched: 1,439 of 1,440 scheduled markets, 1 USDT buy minimum, buy fees in shares, sells of held tokens, exits 58 / 37 / 95 ms, queue L, unresolved orders bounded):** VM208-M50 BASE −$1,118.03 (−$0.78 per scheduled market, 1 / 5 days), FLOOR −$444.85 (−$0.31, 2 / 5; bounds −$469.90 / +$205.17); VM258-M50 BASE −$1,297.67, FLOOR −$532.81; VM208-M250 BASE −$1,694.28, FLOOR −$1,055.85 (0 / 5). Readings: survives_venue_match False, holds_at_258 False, holds_at_m250 False; floor_beats_base_venue True (5 / 5 days).
- **Population:** the markets the complete-market filter dropped (decided markets without an end mark, recorder gaps) carry most of the take volume and loss; the 408 complete markets alone are negative too (VM208-M50 BASE −$337.74, FLOOR −$38.19).
- **Review verified:** its recount reproduces exactly at 58 ms; 1 USDT buy minimum, fees in shares and 50 / 50 ties confirmed in the venue docs.
- **Who removed the missed quotes ([who_took.json](reviews/take_exit_venue_20261125/who_took.json), 172 ms BASE, 7,058 missed takes):** the aimed level vanished a median 50 ms after our decision (p25 13, p75 107); 18% were gone before the decision (our ~50 ms book view). Taken by other takers (>= 80 % of shown size traded) 37% / 60%, mixed 24% / 25%, pulled without a trade 39% / 15% (tight / wide trade window; anchors up to ~±250 ms); 32% / 51% of the shown size printed as trades. Takers ahead of us sent ~100 ms before our decision (every taker waits 150 ms).
- **Who took them ([takers.json](reviews/take_exit_venue_20261125/takers.json)):** 39,401 consuming legs (501,520 sh) by 1,533 takers; top 3 26%, top 10 55% of the shares (join on step1 legs 100 %, but 80,932 keys match more than one taker: attribution approximate). WS-timed sends (print − 150 ms, 20,001 legs): median -8 ms vs our decision (p25 -74, p75 +18), +16 ms after the Binance update our decision used (39% before it); Binance r250 at their send median +0.54 bps (p25 +0.00) vs +0.72 at our decision. Their consuming fills after fee: +3.00 / +2.73 / -0.79 c/sh at 1 s / 10 s / settlement (all takers' fills -0.98 / -0.98 / -1.02).
- **Information behind them ([takers_timing.json](reviews/take_exit_venue_20261125/takers_timing.json), 20,001 WS-timed arrivals = print − 150 ms):** 72% arrived after Binance futures had moved our way in the prior 250 ms (last tick a median 29 ms earlier; arrival +8 ms vs our decision): same information, faster. 27% arrived with no futures change in the prior 250 ms (previous change a median 4.5 s earlier) and futures then moved our way in 5,458 of 5,459 cases, a median 69 ms later (p25 34, p75 129): a leading source, not identified; clock error (both venues within ~10-20 ms of true time on the Tokyo probe) cannot explain it.
- **What the early takers saw ([lead_venues](reviews/take_exit_venue_20261125/lead_venues.json), [lead_flow](reviews/take_exit_venue_20261125/lead_flow.json), [timing](reviews/take_exit_venue_20261125/lead_depletion_timing_strict.json), [hold](reviews/take_exit_venue_20261125/hold_floor.json); 4,795 competitor orders, four days):** no other venue explains them (largest lift of a same-direction price onset before arrival 1.9x on bybit_perp; Binance spot 0.8x). The hold looks like 150 ms (print − futures tick bumps at 150-200 ms, 4% beyond 250 ms). Their signal is the Binance futures best level on the take-out side shrinking at an unchanged price (cancels, not trades: aggressive volume median 0.001 BTC): halved within 300 ms before 38% of early arrivals vs 5% at placebo times (state at arrival); first halving before arrival 42% vs 11%, their arrival a median 85 ms after it (p10 16, p25 40), the futures mid tick a median 174 ms after it.
- **Signal-to-match gaps ([gap_table.json](reviews/take_exit_venue_20261125/gap_table.json); a trigger needs match − signal > 150 ms):** late orders, futures tick → Predict match p10 / p50 / p90 153 / 181 / 235 ms (reaction = gap − 150, median 31 ms): consistent. Early orders, the futures tick after they sent → match p10 / p50 / p90 -39 / 70 / 133 ms: below 150, so not their trigger. Best-level halving → match for the 42% of early orders that had one: median 235 ms (p10 166): passes the test (feasible, not proven); the rest of the early group (~58% of it) has no identified signal.
- **Consequence:** the take signal does not survive the taker delay; the floor only shrinks the loss. The earlier take-line numbers (v1–v3, FLOOR v1, the flow page) assumed 58 ms takes and carry no economic claim.
<!-- /TAKE_EXIT_VENUE_20261125_CLAUDE -->
<!-- TAKE_EXIT_FLOOR_20261125_CLAUDE -->
## 2026-11-25 — break-even floor on the maker exit, valued at settlement (development evidence on the consumed v3 days)

- **QUALIFIED 2026-11-25 by TAKE_EXIT_VENUE_20261125_CLAUDE:** these numbers assume the take reaches the book 58 ms after the decision; Predict holds takes 150 ms (speed bump, in force since at least 2026-06-26). Under venue rules both arms lose ([report](reviews/take_exit_venue_20261125/report.md)).

[Report](reviews/take_exit_floor_20261125/report.md), [amendment](reviews/take_exit_floor_20261125/amendment.md) (declared and frozen at da209477c before the run), [checks](reviews/take_exit_floor_20261125/checks.json) all pass, parity exact on 11 markets (session 1622c91e). USER: "We test the limit price in the same days, check the spread capture and settlement pnl separately, and the risk we carry to settlement". 408 markets on the five v3 days. BASE = the saved v3 STRICT58 ledgers; FLOOR = the same rule except the maker exit is never offered beyond break-even (client-known average cost including the taker fee). Shares still open at 298 s settle on each market's resolved outcome.

- **Total at settlement:** BASE +$1,881.72 (+$4.61 / market), FLOOR +$2,361.78 (+$5.79 / market), difference +$480.06. FLOOR is better on 5 / 5 days (+$21.19 to +$204.22); 200 markets better, 66 worse, 142 within ½ ¢; the top 10 markets carry 19.6 % of |difference|.
- **Split, BASE → FLOOR:** round trips (spread capture) +$1,916.15 → +$2,620.02, of which closed by the maker exit +$2,009.47 → +$3,166.88 and by an opposite take −$93.33 → −$546.86; held to settlement −$34.43 → −$258.24.
- **Risk carried to settlement, BASE → FLOOR:** shares held at END 1,242.8 (1.6 % of shares taken) → 2,284.6 (3.0 %); markets holding ≥ 1 share 44 → 73; loss if every held lot settles against us $798.90 → $1,495.18 (one market at most $49.51, bounded by the ±50 cap); held-lot settlement P&L per market with a position: std $2.19 → $4.69, worst −$22.95 → −$48.17.
- **Where the gain is:** FLOOR exits posted at the touch +$3,139.36 on 42,883.7 shares (+7.32 ¢/sh); exits raised to the floor and resting away from the touch only +$27.52 on 6,855.0 shares, so the gain does not lean on the optimistic queue rule for resting orders. 2,652 of 8,883 BASE exit orders (29.9 %) were priced below break-even.
- **Mechanism:** the floor removes below-break-even maker sales. Those positions are instead closed later at the touch after the price recovers, closed by an opposite-signal take (a stop at −4.68 ¢/sh), or carried to settlement.
- **Mark vs settlement:** the 298 s mark is close on aggregate (settlement − mark −$19.93 BASE, −$8.51 FLOOR).
- **Limits:** consumed days and one floor level declared before the run (no validation claim, no interval with 5 day clusters); the replay is path-coupled; exit queue rule and 10 ms exit latency are optimistic, and a cross cancels without a fill.
<!-- /TAKE_EXIT_FLOOR_20261125_CLAUDE -->
<!-- TAKE_EXIT_FLOW_20261125_CLAUDE -->
## 2026-11-25 — execution flow of the take + maker exit (descriptive page; no new replay result)

- **QUALIFIED 2026-11-25 by TAKE_EXIT_VENUE_20261125_CLAUDE:** these numbers assume the take reaches the book 58 ms after the decision; Predict holds takes 150 ms (speed bump, in force since at least 2026-06-26). Under venue rules both arms lose ([report](reviews/take_exit_venue_20261125/report.md)).

[Page](reviews/take_exit_flow_20261125/flow.html) and [receipt](reviews/take_exit_flow_20261125/receipt.json) (session 1622c91e). USER: "can you show me the whole flow of the execution". Counts cover the 408 v3 STRICT58 markets, with three example markets picked by rule (net closest to the 10th / 50th / 90th percentile of the 292 markets with >= 3 filled takes). Each example was re-run and matches its saved ledger exactly.

- **Take value after fee:** +3.45 / +3.46 / +3.48 ¢/sh at 1 / 3 / 10 s, and +0.96 at END. The edge is there within 1 s and does not grow. Exits beat holding to END by +$1,155.72; that comparison is noisy, because the END mark carries the market's remaining path.
- **Money split:** FIFO round trips +$2,358.72 on 68,076 shares; fees −$444.68; still open at END −$12.40 (1.6 % of shares taken). Net +$1,901.65.
- **Funnel:**
  - 8,611 triggers → 8,053 takes sent → 2,731 got shares. On the same orders, the strict rule keeps 60 % of the shares the lenient rule fills.
  - 8,883 exit posts: 1,034 post-only rejections and 4,597 re-pegs (distance 1,998, cross 2,595).
  - Guard: 1,454 pulls and 7,533 ticks withheld.
  - 7,224 exit fills (77 % of shares taken).
- **What the page makes visible:**
  - The exit has no profit target: it re-pegs to the touch and follows the market down as well as up. The typical market's first clean cycle lost −$3.24 this way.
  - An opposite signal reduces (212) or flips (554) the position.
  - Exit fills rely on the replay's optimistic queue rule: shrinking shown size is assumed to be ahead of us.
- **Per-market net is path-dominated:** the typical market's value had a median of −$12.31 over 0–270 s (below −$5 for 93 % of that time) and ended +$4.78 on a position held into the late jump to 98 ¢.
- **Live parity, quiet window** ([quiet_window_example.json](reviews/take_exit_flow_20261125/quiet_window_example.json)): the frozen trigger counts its 2 s quiet window from the market's first 50 ms tick only (take_replay.triggers). In the typical market's first take, Binance crossed the UP edge at 0.078 s on the stream; the grid fired at 0.100 s (22 ms later). The 2 s before the crossing held pre-window ON states (r250 up to +1.28 bps), so a quiet check on the continuous stream would skip that take. A live port must reset the quiet window at each market start to match the replay; an event-driven variant must declare its choice. How many triggers this touches is not counted.
<!-- /TAKE_EXIT_FLOW_20261125_CLAUDE -->

<!-- TAKE_EXIT_REPLAY_V3_20261125_CLAUDE -->
## 2026-11-25 — frozen take + maker exit on five other days: holds, at 81–104 % of in-sample, every day positive

- **QUALIFIED 2026-11-25 by TAKE_EXIT_VENUE_20261125_CLAUDE:** these numbers assume the take reaches the book 58 ms after the decision; Predict holds takes 150 ms (speed bump, in force since at least 2026-06-26). Under venue rules both arms lose ([report](reviews/take_exit_venue_20261125/report.md)).

[Receipt](reviews/take_exit_replay_20261125/v3_report.md) (session 1622c91e), frozen 99ac28e53 before any v3 data; rule unchanged (ee0f16ee6). USER: "rerun the frozen rule on other days as well. check the result".

The days are 20261023 and 20261031..1103: the loader-permitted project days not used to develop the rule. They are consumed days, so this is out-of-sample, not untouched validation. The sealed 10-28..30 and the reserved forward days from 11-04 were not read. 408 complete markets.

- **STRICT58** (strict two-frame fills + measured 58 ms): **+$1,901.65, +$4.66 / market** (in-sample +$5.76 → 81 %). 5/5 days positive (+300 / +597 / +380 / +281 / +343), 293/408 markets, top-10 13 %; +$1,579 without young exit value.
- **LENIENT40** (frozen v2 simulator): +$5,923.13, +$14.52 / market (in-sample +$14.00 → 104 %), 5/5 days, 362/408 markets.
- **Computed:** holds out of sample, similar size. With in-sample, all 9 days are positive under STRICT58.
- **Binance builder:** reproduced the original Oct 24 change points exactly (97,270 / 97,270) and dropped 446 pre-segment rows, including the sealed Oct 30 flush tail.

Checks 8/8: stems = allow-list, delays 40 / 58, strict cap, 7,298 IOC fills re-derived, 23,441 exit posts on the closing side at rung 0, identities, triggers, falsifier. Operational stops disclosed: CPU gate → resource-only R1 (cap 1,300 s); RSS self-guard in the resume → fixed, with 4 byte-identical rewrites. CPU 1,182 s in total. Limits as in the review: complete markets only, replay fill model, Tokyo latency, no live IOC path, checklist open.
<!-- /TAKE_EXIT_REPLAY_V3_20261125_CLAUDE -->

<!-- TAKE_EXIT_REVIEW_20261125_CLAUDE -->
## 2026-11-25 — review of take + maker exit: no invalidating defect, but v2's +$3,934 is the upper bound; conservative bound +$1,619

[Receipt](reviews/take_exit_review_20261125/report.md) (session 1622c91e). USER: "review the result". The review has two parts: an independent fresh-agent code review given code and outputs only ([reviewer_report.md](reviewer_report.md)), and quantitative checks plus full-path sensitivities, each declared in review_plan.md before it ran.

- **Accounting:** reconciles (takes +$3,731 + exits +$203). Every take and exit fill re-derives from the raw book and tape. Settlement vs the END mark barely matters.
- **Material — take fills:** the replay's IOC fills against the last snapshot before its effect and never checks the next. 1,799 of 3,575 take fills (62,160 sh) hit depth that vanished without trades before the next frame. TAKE-SIGNAL's two-frame rule had been dropped.
  - S1 (strict two-frame, 40 ms): +$2,021 (+$7.19 / market, 233/281 positive).
  - S2 (strict + the measured 58 ms order-live latency, pf_clock_rl): **+$1,618.55 (+$5.76 / market, 217/281 positive)**.
  - All three versions are positive on 4/4 days.
- **Material — population:** "complete" requires the book to stay two-sided and fresh to 298 s, which cannot be known live. Those markets carry twice the per-share take edge (+3.81 vs +2.22 / +1.75 ¢ at 3 s). v2's "mostly contested at the close" is WRONG: 65 % of complete markets end at ≤ 5 or ≥ 95.
- **Exits:** add consistency, not total. PASSIVE_EXIT − HOLD is not robust.
- **Checklist and checks:** FINDINGS C1–C3 / C12 / C15 were not run in full (the partial results don't flip the sign); the v2 checks lacked a falsifier.

Corrections supersede v2's readings; v2 stays as provenance. CPU ~0.25 core-h.
<!-- /TAKE_EXIT_REVIEW_20261125_CLAUDE -->

<!-- TAKE_EXIT_REPLAY_V2_20261125_CLAUDE -->
## 2026-11-25 — take + maker exit on all 281 complete markets: +$3,934, 91 % of markets positive, every day and hour

[Receipt](reviews/take_exit_replay_20261125/v2_report.md) (session 1622c91e), freeze 0e7882007 before the census; strategy code unchanged (ee0f16ee6). USER: "can we test take + maker exit on more markets".

Census of all 1,152 consumed Oct 24–27 markets with the unchanged loader and path builder: 281 complete, 516 missing_endpoint, 355 stale_future_book. The signal cache is generated with the builder's exact convention (event + 4 ms inclusive). Gates: cache bits equal to the saved caches and ledgers exactly equal to v1 on its 19 markets (38 ledgers; the guard log without its logged age, which counts from any bookTicker update and is log-only).

- PASSIVE_EXIT: **+$3,933.54 (+$14.00 / market)**, days +835 / +939 / +1,250 / +909, **256/281 markets positive**, every opening hour positive, top-10 markets 11 %. Completed +$4,687, open at END −$6, fees −$748, mean |position| 7.4 sh.
- Without the value of exit fills on orders < 100 ms old (18,095 of 89,984 exit shares): +$4,054.
- The 262 new markets earn +$14.18 per market vs +$11.50 on the v1 19, so v1 was representative.
- HOLD: +$3,926.65, 4/4 days, but 199/281 markets and mean |position| 30.

Checks 5/5: parity gates, 10,699 exit posts on the closing side at rung 0, 6,617 IOC fills re-derived, identities on 562 ledgers, triggers recomputed. Limits: complete (contested-to-the-end) markets only, 24 % of all markets; consumed days; replay fill model; Tokyo latency assumed; no live IOC path. CPU 752 s.
<!-- /TAKE_EXIT_REPLAY_V2_20261125_CLAUDE -->

<!-- TAKE_EXIT_REPLAY_20261125_CLAUDE -->
## 2026-11-25 — taking alone (signal take, maker exit) earns in the 19-market replay; guard on the exit is essential

[Receipt](reviews/take_exit_replay_20261125/report.md) (session 1622c91e), frozen ee0f16ee6 before any replay. USER: "test on this taking alone ... we take, and exit by posting making orders". The entry is the SIGNAL-TAKE rule unchanged: guard trigger, 50-sh IOC, +40 ms, venue best inside the limit, 200 bps fee, one ±50 position. The exit is one post-only rung-0 order on the closing side sized to the position; nothing else is quoted. Same 19 complete consumed markets and engine.

- PASSIVE_EXIT (guard on the exit): END net **+$218.56**, every day positive (+40 / +52 / +77 / +50), 16/19 markets, mean |position| 6 sh. Completed +$261.54, fees −$44.04. Passive exits close 4,898 sh at **+4.63 ¢/sh net in a median 2.0 s**; opposite-signal takes 1,208 sh at −0.76 ¢.
- Exit fills on orders < 100 ms old: 993 of 4,945 sh. Without their value the result is still +$202.77.
- NOGUARD: +$137.10. Its young exits are picked off (−$92.56 vs holding), so the guard is worth +$81.45.
- HOLD control: +$291.84 (4/4 days, 14/19 markets) but mean |position| 29 sh; 628 sh held to END earn +23.8 ¢ each, few shares and outcome-dependent. Passive exit − HOLD = −$73.28 on these days.
- The market-making arms on the same markets lose (−$562 .. −$944).

Checks 5/5: no-trigger falsifier, exits on the closing side at rung 0 (1,293 posts), 643 IOC fills re-derived, identities on 57 ledgers, trigger set = SIGNAL-TAKE. Not measured: untouched days, live realism of the maker exit (age split only), M sensitivity, settlement vs END mark, size. Consumed selected markets; development evidence only. CPU 72 s.
<!-- /TAKE_EXIT_REPLAY_20261125_CLAUDE -->

<!-- SIGNAL_TAKE_REPLAY_20261125_CLAUDE -->
## 2026-11-25 — signal take inside our strategy: +$290 with the wide band (4/4 days), −$28 with the base band

[Receipt](reviews/signal_take_replay_20261125/report.md) (session 1622c91e), frozen 7e37888c8 before any take-arm replay. USER: "Yes add the take to test". The test uses the same 19 complete consumed markets, the opening-only gate and ASYNC_FAST10 as inventory_exit_exception_20261125, whose saved BASE / WIDE ledgers are the hosts (hash-bound; exact take-disabled parity on 3 markets × 2 hosts). The take: when the pressure guard's own signal turns ON after 2 s quiet, an IOC in its direction (buy YES on ask-side, sell YES = native BUY NO on bid-side), 50 sh within the hard cap, effective 40 ms after the tick, venue best inside the limit with depth not reused, 200 bps fee. Inventory afterwards is managed by the unchanged host rules.

- WIDE (C1000/S500/R250): END net −$852.33 → −$562.36 (**+$289.97**), every day positive (+22 / +85 / +125 / +58), 12/19 markets, top-3 35 %, without 3789484 +$252.63. Completed turnover +$277.83, remaining +$30.77, fees −$18.63: the taken inventory is sold back passively at better prices.
- BASE (C200/S100/R50): −$916.05 → −$944.11 (−$28.06), 2/4 days, 9/19 markets. The takes' own value is offset by the changed passive path in the tight 100-share soft band.
- Take fills after the fee: +4.30 / +6.23 ¢ per share at 3 s (BASE / WIDE), consistent with TAKE-SIGNAL.
- 376 triggers per arm; own_cross refused 156 / 228 (our own opposite quotes, still live while being pulled, sit at the take price). Sent 197 / 148, filled any 135 / 100.

Checks 6/6: triggers recomputed, limits and the 40 ms delay, 235 IOC fills re-derived, ledger and FIFO identities, synthetic statuses, corruption. Both strategies still lose overall. Development evidence on consumed days, no promotion. CPU 306 s run.
<!-- /SIGNAL_TAKE_REPLAY_20261125_CLAUDE -->

<!-- TAKE_SIGNAL_20261125_CLAUDE -->
## 2026-11-25 — taking on our Binance pressure signal pays at Tokyo latency; Maker3 times its takes on the same signal

[Receipt](reviews/take_signal_20261125/report.md) (session 1622c91e). USER: in 3789484 Maker3 is active early while we withhold asks on our uptrend signal. Does the signal pay the taker fee, and should we take ourselves? Premise correction: Maker3's first fills there are passive (its bid raised to 56 ¢ within ~1 s of a +2.6 bps BTC burst); its first take is at 82.8 s.

Population test, consumed Oct 24–27, 1,151 markets. Every pressure-guard trigger counts (bn_r250 ≥ 0.2855 / ≤ −0.4667 bps, the frozen edges), recomputed from raw bookTicker with exact parity to the guard's recorded +0.32485 at 3789484 550 ms. One per market × direction per 2 s gives 31,854 triggers, each valued as an IOC at the known touch with a conservative two-frame fill rule and the 200 bps fee.

- Tokyo clock (decision E + 5 ms, book known at −63 ms, arrival +42 ms): fill 51 %. Net per filled share +2.30 / +2.35 / +2.63 ¢ at 1 / 3 / 10 s; taker round trip at 3 s +1.36 ¢. Every day and both directions positive. Rises with strength: +2.2 below 1 bps, +4.0 at 1–2, +9.1 at ≥ 2 bps. Near-money +3.15 vs extreme +0.61 ¢. Q 50: +$12,728 marked at 3 s over 4 days.
- Latency decides it: +86 ms arrival +1.71 ¢ (fill 38 %), +150 ms +0.07 ¢ (fill 17 %). Controls (amendment 1, declared first): random times −1.20 ¢ (fill 85 %), +7 s −1.19, opposite direction −5.31.
- Early window: the same edge (+2.47 vs +2.31 ¢), more fills (59 % vs 18 % in the last 30 s). Holding to resolution is outcome-driven noise: the 3789484 opening take is +10.5 ¢ at 3 s and −51 ¢ at resolution. Take and leave, do not accumulate.
- Maker3: 58 % of adding and 57 % of reducing takes have a same-direction trigger within 3.5 s before the stamp, vs 22 % in 500 circular shifts (none ≥ observed). Aligned adding takes +3.39 ¢/sh to resolution vs −1.77.
- Declared split: the Oct 24–25 best cell, |bn_r250| ≥ 2 bps in all windows (+11.30 ¢, 57 fills), earns +6.98 ¢ on Oct 26–27 (60 fills, 37 markets), both days positive (thin).

- Amendment 2 (signal strength; 366,251 BTC changes ≥ 0.05 bps; guard-rule parity 31,854/31,854): every threshold of "take when |bn_r250| ≥ θ" is positive in both halves. Per filled share at 3 s: +2.06 ¢ at θ 0.05 (37,502 triggers) → +3.76 at 1 bps (13,578) → +7.85 at 3 bps (799); exit by taking +1.06 → +6.89. Best strength measure = the implied Predict move (BTC bps × binary sensitivity, in ¢): < 0.5 ¢ gives −0.03..+0.24 in every time window, 0.5–1 ¢ +0.6..+1.2, 3–5 ¢ +2.5..+4.2, ≥ 10 ¢ +9..+16. Small ticks pay because BTC bursts continue (+0.4–0.5 bps more within 250 ms), so the delta-implied edge is too pessimistic. A 3 s trend agreeing with the jump beats a reversal in every band (≥ 1 bps: +4.6 vs +2.0 ¢). Unfilled events have bigger Predict moves (the fill rule works against us). No threshold adopted.

Checks 8/8: raw rescan of 2,643 triggers, future-perturbation falsifiers + positive control, synthetic fill cases, cooldown rule on 259,826 events, reconciliation, readings. Not measured: integration with our passive strategy, sub-frame competition, own impact, capacity beyond the touch. Development evidence only. CPU charged 240 s.
<!-- /TAKE_SIGNAL_20261125_CLAUDE -->

<!-- INVENTORY_EXIT_ATTRIBUTION_20261125_CODEX -->
## 2026-11-25 — cost-based exits mostly lose through worse exit prices

[Receipt](reviews/inventory_exit_attribution_20261125/report.md); frozenca16030cdb3770cf315263cfa8da022522d4ae66. USER Continue; saved WIDE_COST−WIDE paths only, no replay/fit/new days.19markets,38ledgers,17424FIFO/event-unit interval pieces, common END. Common event quantities matched by prefix (canonical fungible-unit attribution, not physical-lot/motive identification). All deltas reconcile to accepted parent,4real corruptions refused; synthetic long/short/partial/residual/new-role controls pass.

All19 delta−300.86USD = same-entry closed exits−232.09 +same-entry close-vs-residual+64.24 +changed entry/turnover chains−133.01. Common closed entries43472.26shares: exit2.27s earlier on average, directional exit price0.534c/share worse. In3789484−75.51 = −62.15+0.41−13.77; common1739.81shares exit7.75s earlier/3.572c worse. Thus giving up better exits is evidenced for common entries, while re-entry/role feedback also matters; this is accounting attribution, not an isolated causal exit treatment.

First3789484 divergence8.1s: pressure WAIT becomesPOST23asks at60c, knownlong23.87shares at59c average basis; both paths' prior fills/commands identical. The trade can be positive vs acquisition cost yet inferior to holding. No exit exception adopted; no cost-threshold tuning. No identified private Maker3 post decision or unseen-day claim.

Charge30CPU s; cumulative task2.29655/line5.60725, caps2.40/5.70 with.05reserve. ONE next priority: same19 saved-data reducing-side quote-price/depth and exit-timing audit at pressure-blocked states, with Maker3 fill/price bounds kept as separate contextual evidence. Establish whether price placement is the next lever; future prices remain outcomes, not live inputs. No replay/new days needed.
<!-- /INVENTORY_EXIT_ATTRIBUTION_20261125_CODEX -->

<!-- INVENTORY_EXIT_EXCEPTION_20261125_CODEX -->
## 2026-11-25 — acquisition-cost exit exception loses; full19 cap benefit is mixed

[Receipt](reviews/inventory_exit_exception_20261125/report.md). USER proposes allowing reducing asks above acquisition cost in3789484. Frozen2273fa902; resource-only amendmentd47ff7a67 after first timing projection refused. Same19 complete consumed Oct24–27 markets, full298s, four arms;100max/two levels/opening gate/ASYNC_FAST10 unchanged. BASE C200/S100/R50, others C1000/S500/R250; REDUCE exempts pressure-blocked risk-reducing orders, COST adds>=1c over known remaining FIFO average basis (short side symmetric). Unclosed/cancel-pending reservations retained; no use of hidden fills; no taker/new days/fit/live.

END USD BASE−916.05, WIDE−852.33, REDUCE−1624.34, COST−1153.19. WIDE−BASE+63.72 MIXED,9better/10worse; excluding3789484−175.35. Thus prior3 positive combined result does NOT generalize to this19. COST−WIDE−300.86,negative all4days; REDUCE−WIDE−772.01,negative all4. COST beats REDUCE+471.14 all4, but neither earns adoption. COST completed−936.11 versus WIDE−512.63; residual−217.09 versus−339.71. Both-side grid uptime89.5/89.0%; meanabsI183/197. Selling profitably by historical cost is insufficient for improved full-book value; immediate exit vs subsequent re-entry feedback not yet separated.

3789484 WIDE+248.80 ->COST+173.29, REDUCE+109.74. BASE first qualifying ask at8.1s: known50.87shares at59c, ask60c, pressure withholds. This verifies the user's blockage observation; no claim Maker3’s posting clock/logic identified.76ledgers/16023pressure decisions independently checked,6prior controls exact,9corruptions refused; original projection and pre-freeze launcher failure retained/disclosed.

Charge600CPU s; task2.28822/line5.59892, caps2.40/5.70 with.05reserve under standing CPU top-ups. No push; other-session files/hunks preserved.

ONE next priority: saved-path attribution COST−WIDE on19markets, starting3789484’s first divergence, separating changed exits from subsequent re-entry turnover and residual value. Full difference must reconcile before another exit candidate; no cushion/cap tuning. No new evidence needed for that bounded step.
<!-- /INVENTORY_EXIT_EXCEPTION_20261125_CODEX -->

<!-- MAKER3_BOOK_CONDITIONS_20261125_CLAUDE -->
## 2026-11-25 — thin/wide Predict books: Maker3 earns in calm early books and loses late in every book class

[Receipt](reviews/maker3_book_conditions_20261125/report.md). USER: "volatile" = thin Predict book and wide BBO, especially near the end. Check of the earlier packets: maker3_spread_risk / maker3_regime_spread used only the 19 complete BOOK markets (17 active, 1.8 % of Maker3's 934), never measured depth, and the regime packet's "volatile" was Predict mid movement; they cannot carry a general claim. Redone on all 934 Maker3 markets (consumed Oct 24–27; 119,269 passive legs, 2.59 M shares; 9,580 taker legs). Book at P = stamp − 2.5 s (pre-trade on all but 22 / 59,992 lifecycle rows), U = stamp as sensitivity; classes CALM / THIN (touch ≤ 43.7 sh) / WIDE (> 1 ¢) / ONE_SIDED fixed outcome-blind.

- Market-wide (outcome-blind): one-sided seconds 0 % before 120 s → 76 % in 295–300 s; spread > 4 ¢ 0.2–0.5 % → 35 %; median thinner touch 121–169 → 12 sh. One-sided books are pinned at 1 / 99 ¢.
- Maker3 volume is front-loaded (27 % in the first minute, 5.8 % stamped ≥ 270 s); its share of all maker volume is a steady 4–6.5 %, 2 % in the last 5 s. Median market: 2.8 % of its passive shares after 180 s; 71 / 934 markets majority-late.
- Passive economics at P (net to resolution): CALM +$10,661 (+0.59 ¢/sh), THIN −$2,976 (−0.53), WIDE −$1,537 (−0.82). Thin/wide: more edge (+2.09 / +3.96 vs +1.55 ¢), more adverse (−2.61 / −4.78 vs −0.96 ¢). Before 270 s CALM +$13,551 (+0.77 ¢; other top-10 +0.18, field −0.02; days +++-); thin/wide ≈ field and its sign flips at U (not read).
- Stamped ≥ 270 s: thin/wide −$3,745 (−4.52 ¢; other top-10 +0.42, field −0.61) and calm −$2,891 (−5.05 ¢), negative on all 4 days at both clocks, top-3 markets 17–18 %. Concentrated in near-money (10–90 ¢) books (−3.3 to −8.0 ¢/sh): edge +7.6 / +8.6 ¢ vs the 2.5 s-old mid, adverse by 10 s and at resolution.
- Market level (class of most 240–299 s seconds): VOLATILE_LATE 276 markets +$9,145 (round trips +$14,051; earned before 270 s, fills ≥ 270 s −$2,458; Oct 26 +$8,173); CALM_LATE 192 markets −$6,510 on all 4 days, residual −$6,392. Total +$4,491 = round trips +$15,818, residual −$10,499, fees −$828. Mean |position| 215 sh at 240 s, 248 at END: no flattening into the close.
- Takes before 270 s: position-adding +8.22 ¢/sh to END (+1.39 to resolution; informed-looking), reducing −4.41 ¢/sh to resolution; 20 taker legs after 270 s. Passive reducing share 49.5–52.4 % up to 1,000 sh, 43.8 % above: no visible fill-side skew (uncontrolled).

- Addendum (FIFO round trips, reconciled to econ on all 934 markets): completed turnover +$15,818 gross; 71 % (+$11,239, 0.95 ¢/sh on 94 % of matched shares) closes before 270 s, 80 % of that with both legs at ≤ 1 ¢ spread at P (45 % at U; both CALM 40 % / 13 %). Closes ≥ 270 s earn +$4,580 at 6.3 ¢/sh (17 ¢/sh when a leg is wide), but inventory acquired ≥ 270 s and never closed loses −$5,665 (240–270 s −$5,446): the late window is net negative. Oct 26 is 76 % / 92 % of the two windows.

Checks 13/13: independent merge_asof state on 4,000 legs, per-leg future-perturbation falsifier + positive control, 8 classifier cases, 934-market reconciliation (max 2.3e-13 USD), inventory loop on 40 markets, readings from legs, 3 corruptions. The first check run failed on the falsifier's own construction (union of several legs' futures); rewritten per leg, outputs unchanged. Descriptive, consumed days, no intervals, no rule adopted. CPU charged 90 s (0.025 core-h), claude slot.
<!-- /MAKER3_BOOK_CONDITIONS_20261125_CLAUDE -->

<!-- MAKER3_REGIME_SPREAD_20261125_CODEX -->
## 2026-11-25 — volatile exits earn turnover; volatile entries leave costly residuals

[Receipt](reviews/maker3_regime_spread_20261125/report.md); [figure](reviews/maker3_regime_spread_20261125/regimes.png), served localhost8765/maker3-regimes.png. USER requests calm/volatile and narrow/wide spread attribution. Frozen0d620f34e; neutral Oct24–25 q25/q75 bounds c7abba308; phase6fdfce670 before reading economics. Same19 complete consumed markets,17 active on3days;2,759 legs/2,510 FIFO allocations. Predict10s RMS of1s mid changes: calm<=0.9487c,volatile>2.6458c; BTC separate. No new strategy/model/days.

Primary maker->maker EXIT regime: calm−$50/−1.49c per matched share,typical+$208/+1.81c,volatile+$752/+9.98c. Volatile exits59.6%positive passive value,32.5%matchedshares; majority on all3clock assumptions. Volatile/narrow exits alone+$395;wide+$83 on288matchedshares is thin (23hashes). ENTRY regime lacks stable calm-vs-volatile ranking across clocks. Full-book volatile-entry completed+$290 but residual−$706 ->−$416; negative also upper−$713/lag1−$516. FIFO entry is an earlier fill,not posting; no private long-rest/queue policy recovered.

Critical concentration: all-role volatile-exit net Oct24−$85.81,Oct25−$10.32,Oct26+$882.24;Oct27 no maker closes here.3789484+$587.49 and3803131+$268.21 drive it; excluding both−$69.59. Thus useful illustration,not general volatility edge. Early/late results retained; no blanket volatility quote/pull rule. Completed and residual reconcile to existing+$859.50/−$1210.32/−$350.81.

Checks5700feature rows,allparentlegs/closes,3917groupedcells,373phasecells,4corruptions,causal future-perturbation+positivecontrols,long/short/fee identities. No output-driven correction. Conservative60CPU sec; cumulative~2.12155/5.43225,caps2.35/5.65,.05reserve. Parent frozen artifacts and shared dirty state preserved; no push.

ONE next priority: unchanged WIDE_PASSIVE vs opening-only baseline on19consumed complete markets; predeclare attribution by adding/reducing orders and these frozen regimes to determine whether extra inventory room preserves valuable closes or only enlarges residual risk. No new tuned filter or take threshold from these descriptive cells.
<!-- /MAKER3_REGIME_SPREAD_20261125_CODEX -->

<!-- MAKER3_SPREAD_RISK_20261124_CODEX -->
## 2026-11-24 — maker3's late turnover, spread and risk chart

[Receipt](reviews/maker3_spread_risk_20261124/report.md); [chart](reviews/maker_dashboard_20261124/maker3-research.html), existing localhost8765 tunnel. USER asks inventory rules, trending fills, late/wide-spread profits, sizing/skew/takes. All19 consumed complete markets, 2,759 actor legs. Frozen2b540b096; canonical mixed-case address adapter41b546811, after initial build refused before outputs. Completed turnover+$859.50; residual less remaining fees−$1,210.32; END−$350.81. Late exits+$953.10 vs early−$93.59, entries may precede180s. In3789484 late closes+$564.07 vs early−$55.44. Both legs>4c explain only0.41% pre-window/5.31% upper of positive completed value: mainly-wide hypothesis not supported. Edge-versus-midmove attribution is highly clock-sensitive.

Public-price-only trend3838531,245–275s,+71c:76legs,15.38buys/1,621.36YES-equivalent sells, recorded net−64.85→−1,670.83; two NO-buy takes add negative recorded exposure. Not every take reduces. Full-market net still+$113.34; never equate the window with a losing whole market. Native/YES prices, bounded times and book ages explicit. Our baseline/wider overlays exist on3prior markets only.

5,700neutral seconds,5predeclared taker conditions x D0/lag1,500raw-side shifts. No stable positive trigger: no-passive-reduction and executable-profit screens have counts but no positive association; burst/BTC-adverse/wide thin. No inferred private skew/threshold or sizing rule. Prior33signed quotes/28usable windows remain the size evidence, both10/220 on adding/reducing sides. Our wider S500/R250/C1000 uses quantity skew, no price skew; soft restriction and outstanding-reservation hard cap separate; wider IOC did not trigger in prior3 paths.

Checks2,759raw legs/156cells/10screens/4corruptions. Desktop/mobile chart pass after UI overflow correction; scientific data unchanged. No fit/replay/new days/validation. Upper charge60CPU sec; cumulative task~2.10489/line5.41559, caps2.35/5.65, .05reserve. Local only; other-session edits preserved.

ONE next priority remains unchanged WIDE_PASSIVE vs opening-only baseline across all19consumed complete markets, paired turnover/residual/risk/churn, before adding a sizing switch or taker trigger. Standing bounded CPU authorization suffices; no new days/live.
<!-- /MAKER3_SPREAD_RISK_20261124_CODEX -->

<!-- CAP_MAKER_SIZING_20261124_CODEX -->
## 2026-11-24 — raising the soft inventory band changes turnover; cap alone does not

[Receipt](reviews/maker3_cap_skew_20261124/report.md), freeze787d1a0f6. USER asks higher cap,10/220 sizing vs conditions, skew and selective taking. Same3consumed examples, maximum100shares x2levels. C200→1000 alone EXACT fills/commands/grid parity3/3. Widening S100→500/R50→250 (Qside200 unchanged) gives END USD:3702960 +5.41→+24.38;3789484 +9.73→+248.80;3877472 −136.46→−225.39. Combined−121.32→+47.79; completed turnover−100.27→+100.93, residual−21.05→−53.14. Both-side grid uptime36.7→88.4%; meanabsI79→236; peak496. More generations/pulls: churn not solved. Wider TAKE identical because no threshold crossing; synthetic550-share control fires correctly. No claim taker performance or validated profitability.

Source34signed rank3hashes =33maker (16x10/17x220) +1incomplete taker45.2805 unknown.28maker posting windows usable. Small quotes6alwaysadding/5reducing/4mixed;large3/7/3. Volatility-size rule not established (selected,day-confounded,uncertainposting); private cap/two-sided quote skew unknown. Full5,700neutral seconds/19markets:52opposing-take seconds; no passive reduction prior5s46.2% vsmatched53.0%, prior30s7.7% vs5.9%. Takes often follow passive fills too. In3789484,660same-direction shares before112s and220before200s precede partial trims; compatible with accumulation pressure,not identified motive/skew failure. Native/YES direction and timing variants retained.

Checks12ledgers,3parentparities,68state rows/independentpriorcontext,9corruptions,positiveIOC control. Observation unknown-mid and CSVmissing/None instrument failures preserved/superseded, no replay change. Packetchargedupper120CPU; cumulative~2.08822/5.39892,caps2.35/5.65/.05reserve. No push; all other-session edits preserved.

ONE next priority: fixed WIDE_PASSIVE vs opening-only baseline across all19already-consumed complete markets; same100size,C1000,S500,R250,full-END turnover/residual/risk/participation, no tuning. Determine generality beyond selected3 before a new volatility-sizing/taker trigger. Standing small-CPU authorization covers a bounded declaration; no new days/live.
<!-- /CAP_MAKER_SIZING_20261124_CODEX -->

<!-- INVENTORY_TAKE_PILOT_20261124_CODEX -->
## 2026-11-24 — final-minute quoting verified; simple active inventory reduction loses

[Maker3 size/position audit](reviews/maker3_size_inventory_20261124/report.md); [frozen IOC pilot](reviews/inventory_take_pilot_20261124/report.md), freeze7626e320f. USER asks to quote/accumulate/take like maker3. In3789484 OPENING_ONLY already quotes either side53.25/58final seconds, posts199 and fills1635.35sh. No scheduled final-minute cutoff. The historical ORIGINAL has an inventory-mode bug and must stay distinguished from corrected active baselines.

Maker3 signed size known only33/61373filled hashes:16at10/17at220, selected sample; one220hash in3789484. Per-level aggregate and private cap unknown. Example captured flow−562→+934, take states−549to+622, maximum across934markets~3000 but only one>=2990 (not a proven cap). At82.838s maker3 cuts positive exposure while we are short: copying its action would add risk for us.

Implemented/tested one unfitted IOC rule at our soft inventory thresholds, with matched100/220size arms and proportional caps200/440 (soft100/220, release50/110); existing opening-only entry unchanged. Causal known-state inputs,10ms effect/100ms notice, reservations/own-cross, depth-limited IOC and2%*min(p,1-p) cash-equivalent fee. Reducing resting orders preserved. Same3consumed markets; baseline parity3/3,12ledger checks,124IOC requests independently reconciled,15synthetic groups and12corruptions. External flow remains exogenous; conservative net-depth budget is a sensitivity, not measured achievable execution. One independent checker mistake (refused orders treated as live) corrected with raw evidence; replay unchanged.

END net USD pooled: PASSIVE100−121.32 /TAKE100−171.75 /PASSIVE220−161.00 /TAKE220−318.15. Mean absolute inventory79.1→53.6 and149.7→115.3; whole-book gross completed turnover worsens58.24/153.65USD, residual improves22.85/14.51, fees15.03/18.00. Both active variants worse before fees too. All89filled takes reduce true inventory in these runs; hidden-fill counterexample tested. Reject this simple threshold rule on these selected examples; do NOT infer selective maker3 taking cannot work or promote220 from two positive examples. All pooled negative; no validation/tuning.

ONE next priority: saved-ledger attribution of costly active closures versus passive continuation, comparing maker3's selective small trims with our automatic soft-limit-to-release actions. Decide economic worth of active reduction before adding a new threshold or expanding risk. Opening first-quote vs first-position scope stays unchanged. Resource upper audit10CPU +pilot110CPU; standing-approved task cap2.35/line5.65/.05reserve, cumulative charged~2.05489/5.36559. No frozen core source edits or push; other-session changes preserved.
<!-- /INVENTORY_TAKE_PILOT_20261124_CODEX -->

<!-- MAKER3_LATE_ACTIVITY_20261124_CODEX -->
## 2026-11-24 — Maker3 late activity and native take direction verified

[Receipt](reviews/maker3_late_activity_20261124/report.md). In3789484, last120s carries52.8% shares and89.3% taker shares; mostly the final minute.319 legs/8,142.595shares, seven takes/205.964shares; passive volume97.47%. All seven native actions BUY (5NO/2YES), not native YES sells. At202.668–202.705s, BUY NO90c109.387sh is chart ask10c, trimming recorded net+553.4→+444.0;248.630s BUY NO84c74.535sh trims+621.5→+547.0. All seven oppose/reduce the absolute captured trade-flow proxy; this is NOT private inventory or identified motive. Captured record order is not exact execution/decision order.

Broader934 observed markets: last2m only30.2% total shares/37.0% taker shares;70/934 have majority volume there. Example late concentration is not a general market-entry timing rule.134 source-status legs/36self legs excluded; registry coverage statuses retained; Oct27 activity stop remains relevant. Checks:319raw/chart legs,9562native takes,60minute cells,4corruptions; chart13native annotations, unchanged embedded research payloads. No replay/model/newdays. All attempts charged45/90CPU seconds; standing-approved cap task2.10/line5.40/.05reserve, approximate usage2.02156/5.33226.

Next priority: align these already observed takes with our contemporaneous inventory and executable prices in this market, before declaring an active-rebalancing rule; use whole-book longer-horizon value. First-quote versus first-position opening scope remains unresolved and unchanged. Do not add a last-two-minute rule or copy all NO buys from this descriptive audit.
<!-- /MAKER3_LATE_ACTIVITY_20261124_CODEX -->

<!-- OPENING_CHART_20261124_CODEX -->
## 2026-11-24 — opening comparison visible; first quote differs from first position

[Chart receipt](reviews/opening_chart_20261124/report.md); [self-contained page](reviews/maker_dashboard_20261124/opening.html), existing localhost8765 tunnel. Saved FIXED_DEFAULT vs OPENING_ONLY, same inventory correction, maker3;3market/3–298s views, actual cached signal, quotes/fills/inventory/value.6arms2227fills2135orders406maker legs verified,6 corruptions refused;desktop/mobile controls pass. No new replay.

Important scope:3789484 gate triggers550ms(+0.32485bps), initial bids49/48 activate560ms, original entries resume600ms. Those initial bids NEVER FILL. The first acquired position is a later default-rule ask55c fill5sh at951ms, from a900ms submission. Thus information gates first quoting, not first-position direction. It avoids default191.24sh ask50/51 fills448ms; first-minute value-22.08→+2.08USD, full-17.40→+9.73. Pooled remainsnegative. Maker3 first passive upper1.755s is not a known private entry time.

ONE next priority: clarify desired opening unit (first submitted batch vs first acquired position) before any new replay; do not silently broaden the gate. Resource packet<=60CPU seconds under standing short-CPU approval, prior charges intact, task2.075/line5.375/.05reserve; failures and browser renderer counted in receipt.
<!-- /OPENING_CHART_20261124_CODEX -->

<!-- MAKER3_ENTRY_SIDE_20261124_CODEX -->
## 2026-11-24 — Maker #3 first-fill side does not identify a favorite-first entry rule

[Receipt](reviews/maker3_entry_side_20261124/report.md), freeze7a8b690c1. All1152 consumed Oct24–27 BTC5m markets;934 have maker3 first passive records. Higher-probability outcome purchases408/934 (43.7%), lower526/934 (56.3%) at nearby public book; all native Bid YES/NO, not necessarily sells of holdings. First passive record median2.858s after opening is not posting latency.233 markets have earlier takes. Opening-reference275higher/560lower/95neutral/4missing. First-fill selection and settlement-upper/public-clock caveats prevent recovery of a first-quote rule.

Only17 first-filled markets have graded post intervals:2bid-before-ask/3ask-before-bid/4overlap/8refused for the first-filled side orders. Never-filled and later-filled earlier quotes remain unknown.3789484's first56c YES buy is consistent with favored-side entry (book55.5–60%) but its1.038–1.755s posting window is G4 scenario-only. No general rule/profit claim.934 raw first-record/book checks and17 posting comparisons pass;6 corruptions refused. New bounded packet upper17.20/90CPU seconds under documented standing short-CPU approval; task2.075/line5.375/.05reserve, prior dashboard179.50s unchanged.

ONE next priority: existing three-market opening-only cycle/relative-price comparison, especially3877472. Keep probability>50 separate from favorable movement/quote edge; no favorite-first rule, expanded entry filter or new replay authorized by this census alone.
<!-- /MAKER3_ENTRY_SIDE_20261124_CODEX -->

<!-- MAKER3_COVERAGE_20261124_CODEX -->
## 2026-11-24 — Maker #3 participates broadly, with an Oct 27 activity stop

[Census](reviews/maker3_market_coverage_20261124/report.md): fixed Oct23 rank3 address has accepted maker fills in 288/288, 288/288, 287/288 and 71/288 BTC5m markets on Oct24–27. First three days 863/864; Oct27 activity covers every opening through05:50UTC, then no recorded fills from05:55. Last market is boundary-censored; no-fill does not prove no quotes/offline/selection. Prior876 decision-path markets excluded58 and was not the full participation count934. Thus routine skipping of many markets does not explain the first-three-day comparison. Existing fill aggregate only, no replay/new data/skill claim; hashes and two count/membership refusals retained. Packet conservative upper179.50/180 CPU seconds, including the terminated raw-leg attempt. Existing opening-only scope and next priority unchanged.
<!-- /MAKER3_COVERAGE_20261124_CODEX -->

<!-- OPENING_ENTRY_PILOT_20261124_CODEX -->
## 2026-11-24 — opening-only scope correction materially changes the answer

[Opening-only receipt](reviews/opening_entry_pilot_20261124/report.md). USER intended only the initial quote batch; assistant's prior all-entry gate was overbroad. New freeze b1898f0b4 gates only through first submission tick, then permanently delegates original entries.23577 later callbacks checked; disabled parity and accounting pass; four scope corruptions refused. Prior receipt remains valid for its different estimand, not as the answer to the USER's opening-only question.

Corrected-inventory baseline -149.58USD pooled -> opening-only -121.32USD, unlike the all-entry +21.27.3789484 improves -17.40 -> +9.73 full-market and -22.08 -> +2.08 first minute; filled shares slightly increase and both-side participation remains close.3702960 improves+1.14;3877472 value unchanged. Opening decisions help the named example but do not rescue the whole three-market policy. No new data, fit or validation; resources and next priority in HANDOFF.
<!-- /OPENING_ENTRY_PILOT_20261124_CODEX -->

<!-- ENTRY_GATE_PILOT_20261124_CODEX -->
## 2026-11-24 — entry gate helps two examples but largely suppresses activity

[Frozen three-market replay and receipt](reviews/entry_gate_pilot_20261124/report.md), fa9d035d2. Both comparison arms share the inventory sign-crossing correction; original saved ledgers reproduce exactly. An unfitted favourable-Binance admission gate gives +21.27USD pooled versus -149.58 fixed default, but only1/3 markets positive and filled shares79.6% lower. Completed FIFO delta+146.47USD, residual delta+24.39. No activity-matched null, so not a demonstrated signal-selection or validation result.

Our discussed3789484 opening no longer posts cheap asks at0ms: first bid at550ms; first-minute value+0.05 instead of-22.08, with only12 matched shares. Maker3's larger profitable early turnover remains unexplained by this rule. The original broken inventory restriction accidentally limited losing trading, especially3877472; do not preserve the bug because its numeric P&L was higher. Full data/code/identity checks and seven planted corruptions pass. No frozen implementation edited; resource and ownership details in HANDOFF.
<!-- /ENTRY_GATE_PILOT_20261124_CODEX -->

<!-- MARKET_DASHBOARD_20261124_CODEX -->
## 2026-11-24 — dashboard exposes sign-crossing inventory restriction trap

[Evidence and source lines](reviews/maker_dashboard_20261124/report.md), [viewer](reviews/maker_dashboard_20261124/dashboard.html). P1: next_mode's absolute reset band can be jumped by grouped fills; old LONG_RESTRICTED survives short inventory between-50and-100 (symmetric SHORT case). Current saved traces:268.15/27.85/165.65s on the wrong side. Every known inventory grid reconciles to raw noticed fills; pure-function positive/control cases reproduce. This affects participation and the interpretation of prior queue/front feedback contrasts; accounting still describes the executed policy. No implementation or replay changed. Next priority: fix release semantics and repeat the same three pairs under a separately bounded replay authorization.
<!-- /MARKET_DASHBOARD_20261124_CODEX -->


<!-- FILL_AGE_20261124_CODEX -->
## 2026-11-24 — posting lead versus longer-horizon good fills

[Report](reviews/maker_fill_age_20261124/report.md). USER asks how early makers must post for good fills. All4149 order-level timing/aggregate-value rows retained; exact fill subset1725 rows,199 top-three,153 enabled G2/G4 timing,87 common-valued. Good at both gross10s/60s:6 G2 +13 G4 fills. All19 min-age<5s;four G4 max-age<=1s;one G4 positive minimum>1s. Not a required lead or continuous rest/front proof. First-fill lower bounds0 by construction; aggregate good-order economics do not label the first fill.

Frozen min-age>=5s vs max-age<=1s comparison haszero common strata after market/maker/side/price/record-class/context matching. No threshold relaxation. Independent source/interval/value/cell/null checks pass;six corruptions refused. No new model/day/strategy/profitability claim. ONE next priority:full13227 top-three valued-fill sequence census using existing1GB artifact,whole sequences and hard windows,before queue counterfactual;needs bounded CPU top-up if beyond remaining resource allowance. Do not mistake median age upper bound for actual resting time.
<!-- /FILL_AGE_20261124_CODEX -->


<!-- PARTIAL_CHOICES_20261124_CODEX -->
## 2026-11-24 — concrete partial chains and observed quote choices

[Report](reviews/maker_partial_choices_20261124/report.md). USER requests concrete partial decisions fulfilled. Full accepted4149 hashes→3286 deduplicated successors;1097 conditionally ordered posting windows. All56 signed positive remainders retained:8 conditional ending→later quote (4 less-aggressive/3 more/1 same),23 ambiguous,21 unavailable,4 no link. Report prints all8 with original/filled amounts,prices,timing and D0/lag contexts. No private pull or successor size inferred.

Frozen matched action-choice test:BTC3vs4 in2markets is insufficient;inventory41vs34 in12markets has mixed day signs and no demonstrated repricing association. None of8 predeclared tests supports a general trigger. Post-to-post offset ranges:15 definite retreats/54 advances/8 unchanged/1020 ambiguous. Do not mistake absolute price changes for a deliberately more defensive quote. Underlying post bounds include G4 scenarios; observed quotes are fill-selected.

Independent identities/physical rows/matched rates/null draws/56-case recount passed;8 falsifiers. Boolean-only checker supersession disclosed;outputs unchanged. No model,new day,replay,queue-value or profitability claim. ONE next priority:ending-anchored market-following-versus-retreat audit on these56 partial cases,not weaker matching or a fitted controller. Must fit remaining allowance or receive a bounded CPU top-up;new days/live not authorized by this packet.
<!-- /PARTIAL_CHOICES_20261124_CODEX -->


<!-- ACTION_POPULATION_20261124_CODEX -->
## 2026-11-24 — action-first expansion and subsequent condition mapping

[Report](reviews/maker_action_population_20261124/report.md). USER proceed instruction fulfilled:146 signed hashes,58 new to the original88;44 new usable posting chains. All146:78 exhausted /56 positive remainders /12 incomplete histories. Independent raw checks218 events/241 feed legs/146 actions/876 contexts,9 falsifiers;14 synthetic groups. Physical table frozen before state mapping and unchanged afterward.

30 successors ordered under full windows,9 from added hashes;22 exhaustion→successor (7 refill/15 reprice),8 inherited conditional ending→successor (1 refill/7 reprice). Uses accepted post_fill.next_hash, unlike the earlier pull-table successor, so30 vs7 is NOT a pure coverage improvement.47 ambiguous/32 unavailable/37 no observed successor. No private pulls or WAITs inferred.

Equal-window phase-matched market-time reference:12,127 windows,500 diagnostic draws/case-clock, all categories retained, independent scalar check/five falsifiers. BTC-flat observed23/30 vs24.61 expected (lag24 vs24.62): raw calm count is not a repost trigger. Offsetting inventory15 vs12.97 expected (lag14 vs12.93); exploratory, not an identified rule. Tight spread26 vs22.78 (lag25 vs22.74), a successor population distinct from fresh-level posting. References can contain unseen actions; posting/nonposting control gate remains unavailable. No model, profit, validation or significance claim.

ONE next priority: One action-choice study on the full already accepted next-order census: classify each observed same-side successor as same-price, more-aggressive-price or less-aggressive-price using identity/price only; retain posting-window grades. Compare these observed action types, with all feasible prior-state values, matching maker/market, starting price position and time remaining. This avoids inventing WAITs from missing fills. Freeze the action population and a support/runtime gate before condition results; if support is thin, stop without fitting a rule. A full run must fit the remaining resource allowance or receive a USER-approved top-up; no new days or live use are authorized here.
<!-- /ACTION_POPULATION_20261124_CODEX -->


<!-- ACTION_CHAINS_20261124_CODEX -->
## 2026-11-24 — action chains reconstructed and independently checked

[Full chain map](reviews/maker_action_chains_20261124/logic_chains.md); [receipt](reviews/maker_action_chains_20261124/report.md). USER continuation fulfilled on all88 signed orders /18 consumed markets. Seven successors ordered after ending under bounds (3 depleted→refill,2 depleted→reprice,2 conditional ending→reprice),35 ambiguous,7 refused,39 absent. Two additional conditional ending bounds tighten;0 private pulls.25 repeated-fill hashes consume one signed budget. Between-fill competing test hasZERO separated opportunities; no claim of continuous queue retention.81 later-take references/68 distinct actions are not order-exit attribution.

Independent check:29,944 competing evidence rows,88 chains,528 contexts;23 synthetic groups/10 corruptions. Declared market-relative extension:42 usable links, D0 5 less-aggressive/3 more-aggressive/34 ambiguous; lag6/5/31. Conditional-ending links3/0/20 at D0. Six synthetic groups,176 independent row checks,5 corruptions. Original direction enums compare prices only; do not infer a retreat from lower bid/higher ask alone. Keep prior neutral condition/action associations and identity gaps; no new profitability/controller claim.

ONE next priority: Coverage-gated expansion of signed order chains to test observed depletion → same-side refill/reprice against partial-fill controls: census existing unused top-maker hashes and complete event membership first; freeze outcome-blind membership only if enough new successor windows can be ordered. Stop if the timing/identity gate fails. Preparation can use current saved data; full computation needs a bounded freeze within the remaining resource allowance, or a USER-approved top-up. New acquisition/days/live use are outside this packet.
<!-- /ACTION_CHAINS_20261124_CODEX -->


<!-- QUANTITY_LINKAGE_20261124_CODEX -->
## 2026-11-24 — normalized indirect linkage built and verified

[Report](reviews/maker_quantity_linkage_20261124/report.md). USER build/verify instruction fulfilled for the first R01–R10 packet: all88 signed hashes/152 raw events,18 markets on consumed Oct24–27. Full independent check passes (550,102 normalized points,5,236 book edges,880 relation rows);21 synthetic controls and10 corruption refusals. Partial fills consume one immutable signed budget;25 hashes have repeated fills.41 exhausted controls,40 conditional withdrawal candidates,7 unresolved remain distinct.

20 orders gain conditional timing information: posting B10/79 (full original size/coverage/full display premise); weaker future-fill posting A0/79; ending17/40. Median post width3.860→3.054s only in B; ending3.161→3.0685s. Posting upper bounds unchanged; no private pulls identified. Three reversal-compatible orders still have uncertain post-before-reversal chronology; fourth timing-only hit is before earliest post. No new behavioural/profitability result. Failed settlement stream, pending per-order allocation, private withdrawals remain unknown.

All resource refusals and watchdog stops retained/charged. Recovery reuses hash-bound normalized cells; independent checker verifies every cell against raw input. Verification-only packet allowance .022coreh under standing CPU authorization, unchanged task2.00/line5.30/.05reserve; final ledger in packet. Future jobs checkpoint markets and project cell multiplicity. No external messaging/push.

ONE next priority: availability at competing executions and successor timing (R11–R16) across same88; distinguish reserved/exhausted/conditionally absent and sequential replenishment vs overlapping ladder. Freeze physical bounds before condition annotation. Count/runtime gate within remaining authorization; no tuned variant/new days/live use. Minor unused auxiliary edge fields deferred.
<!-- /QUANTITY_LINKAGE_20261124_CODEX -->


<!-- INDIRECT_RELATIONS_20261124_CODEX -->
## 2026-11-24 — USER: normalize, enumerate indirect relations, then connect events

[Plan and 20-relation catalog](reviews/maker_indirect_relations_20261124/plan.md). Design only, no new empirical result. Supersedes narrowing only the three reversal examples: preserve all 88 fixed signed orders; three cases are annotations after blind reconstruction. Normalize exact identity/native budget/share and pending USD units/YES side/clock intervals/coverage. Existing code already separates displayed shares from pending values; verify historical raw conventions and avoid converting twice, not a new unit-bug claim.

Relation families: immutable hash and cumulative fills; exhaustion; match/pending/settlement/release; first/later fill bounds; isolated additions and joint capacity; unexplained removal; price/time priority; reappearance; expiry/cancellation; replacement/replenishment/ladder overlap; inventory/turnover; market-condition hypotheses; queue progression. Observed links, conditional constraints, scenario links and behavioural hypotheses remain separate. Quantity conservation and joint allocation prevent counting one change several times. Never use BTC to manufacture the action timestamp later used to test BTC.

ONE next packet: normalization + quantity/pending/book-capacity relations R01-R10 across all88, reusing signed evidence (40 conditional withdrawals,41 exhausted controls,7 unresolved), <=.015 coreh all-in with count/projection gate. Bind complete adapter/checks before measurement; retain all statuses/alternative histories. Old/new intervals and coverage, contradictions, negative-control false pulls, narrowing and assumptions are the deliverables. Later rules remain catalogued where unavailable; no minor-cleanup loop, no full condition rebuild. Current same-day authorization/caps suffice; no USER decision needed within them. Last result ledger task~1.9143/2.00, line~5.2250/5.30 with .05reserve; mt_relplan publication counted once. No new data/model/live activity or push.
<!-- /INDIRECT_RELATIONS_20261124_CODEX -->


<!-- REVERSAL_HYPOTHESIS_20261124_CODEX -->
## 2026-11-24 — USER-directed hypothesis-first action verification

[Report](reviews/maker_reversal_hypothesis_20261124/report.md). USER asks to hypothesize actions from conditions, then independently verify, without a full controller rebuild. Do not infer a cancel timestamp from BTC and then use BTC agreement as proof. One frozen H1: favourable-to-adverse BTC reversal -> withdrawal of that side within 5s; inherited 5s/1bp signal, neutral market-second detection, D0/D1000, wrong-side and 500 timing-placebo controls. No tuned variant or population cancellation-rate claim.

43 reversals over 11,400 market-side seconds. Same fixed 88 signed endings: 40 conditional withdrawals / 41 exhausted / 7 unresolved. D0: 39 withdrawal windows evaluable, four timing-only matches vs three wrong-side; strict post-before-reversal matches zero at both delays. Frozen reading hypothesis_not_demonstrated, not evidence makers never react. Post-run independently declared lower-bound join: three matches remain possible (reversal inside posting window; two G2, one G4); one reversal precedes earliest posting and is not an already-resting reaction under those bounds. D1000 retains two possible plus that early case. Exhausted endings have one timing overlap: proximity alone does not prove pull. No private action or continuous rest certified.

All 704 case/profile rows, 43 events and 5,000 draw rows reconcile; seven real-copy corruptions refused. Source814f8fb5d12543c910355467a0c243b5afba57ab; post-run chronology declaration4014fcf5f. About .0010 coreh, task1.9143/2.00, line5.2250/5.30, .05 reserve; mt_hyp counted once. No network/new days/model/live work or push.

ONE next priority: independently tighten post-before-reversal for the three possible chains using saved book/fill constraints, retaining all40 candidate and41 exhausted control coverage. Never use the signal to force the timestamp; preserve grades and ambiguity, no threshold search if unsupported. <=.015 coreh with projection gate within current USER direction/caps, no new USER decision. This replaces the generic all40-window refinement with a specific hypothesis verification link.
<!-- /REVERSAL_HYPOTHESIS_20261124_CODEX -->


<!-- TIMING_ESTIMATES_20261124_CODEX -->
## 2026-11-24 — USER accepts bounded estimates; incremental post/pull bridge

[Results and cumulative progress](reviews/maker_timing_estimates_20261124/report.md); [all88 signed chains, relative timing ranges](reviews/maker_timing_estimates_20261124/outputs/signed_chain_estimates.csv). USER explicitly asks for estimates of post/pull timing to bridge gaps, not a full condition rebuild. This supersedes a complete private-event source as the only next prerequisite.

Reuses all4,149 accepted posting rows:1,774 bounded-conditional windows (median8.962s,940<=10s),1,800 scenario-only,575 refused; these are inherited bounds now exposed as graded earliest/mid/latest estimates. Midpoints are uncalibrated display conventions, not actual commands. No continuous rest/front claim. New signed-size/expiry join:41/88 fully exhausted suppress terminal-pull estimates;40 conditional withdrawal/cancel-or-invalidation windows pass both priority views, all before contractual expiry;7 incomplete endings refused. Combined width median3.161s,35/40<=10s. Requires complete observed fills and inherited no-reentry/display premises. Ten of40 have bounded posting grades,30 scenario-only.

40 FIFO successor links:2 ordered-after under windows,21 overlap/tied,3 next-post refused,14 no usable successor. No replacement intent inferred. Full-window BTC/inventory categories retained: adverseBTC5s throughout2/40, absent28, timing-sensitive10; inventorybuild9/5/26. Descriptive, not a trigger. All4,149posts,6,640viewrows/3,897uniqueendings,88signedrenderings and summaries pass;5 falsifiers fire. Checker-only missing-value exception superseded in committedv2; original output/source untouched.

ONE next incremental priority: narrow only these40 windows using nearby saved book/partial-fill evidence, with41 exhausted controls to reject false pulls. First verify displayed/pending units and clock bounds; preserve old ranges, report coverage/width/contradictions and context stability. <=.015coreh all-in with projection/count gate, within current USER scope/caps; no full condition rebuild or variant loop if no narrowing. Do not wait for perfect private IDs to do authorized bounded estimates. New data/access/live/higher caps remain separate decisions.

Source6579a3c03e7a2b053480343631bb164d06f08881; checker ce04e043735dae365f433573a5834686973bad65. Ledger task1.9133/2.00h, line5.2240/5.30h with .05reserve; mt_time counted once. No live/network/new-day work or push.
<!-- /TIMING_ESTIMATES_20261124_CODEX -->


<!-- CONDITION_ACTION_MAP_20261124_CODEX -->
## 2026-11-24 — USER corrects scope: population condition/action chains, not examples

[Full population report](reviews/maker_condition_action_20261124/report.md), [all 64 comparisons](reviews/maker_condition_action_20261124/outputs/overview.csv), [source coverage](reviews/maker_condition_action_20261124/source_inventory.md). This supersedes the prior 47-terminal-example next priority. USER wants repeatable market-condition -> maker-action logic across the population.

All 17,100 maker-seconds, 11,400 market-side seconds and 3,796 inherited retreat episodes retained. 224 existing clock/panel comparison rows copied exactly; 7,164 new descriptive joint cells and 90 market/maker/state-matched sequence rows checked independently. New burst(>=3 own maker fills/5s) -> opposing-take difference +1.092pp D0 full, +0.126pp with state lag1s, +1.183pp pending; D0 days4positive, lag2positive/2negative, pending3/1. Timing-sensitive descriptive association, not a trigger. Original size/addition, END and anonymous quoting associations retained with all null/support grades, no new fitted rule or significance.

Bridge now explicit: market quoting opportunity -> [creator/command join missing] -> maker executions -> inventory state -> observed takes -> turnover/residual. Current official docs confirm aggregate/coalesced book updates, own-wallet-only lifecycle events/hash lookup, and off-chain quote removal. Chain archive alone cannot recover ordinary private withdrawals. Documentation read only; no new network data/credentials/live collection.

ONE next priority: obtain an authorized population-level maker/exchange lifecycle export including unfilled adds/cancels, IDs, size, venue sequence/time and pre-action context; coverage gate before another condition/action fit. Own logs validate only our reconstruction. No more example or ambiguous terminal-association loop. Acquiring nonpublic access, new days, live work or more compute needs USER; no external request sent. If unavailable, retain a partial policy map and make simulation of the economic hypotheses a separately declared task, not a claim of recovered competitor strategy.

Freeze02ceb47486928b91c6d78c2df32375f090ed22cc; all cells/contrasts, raw take schedule and original receipt hashes pass; four real-copy falsifiers fire. Task1.9123/2.00h, line5.2230/5.30 with .05 reserve. mt_map tags counted once. This is adaptive consumed-day descriptive research.
<!-- /CONDITION_ACTION_MAP_20261124_CODEX -->


<!-- TERMINAL_CHAIN_20261124_CODEX -->
## 2026-11-24 — signed exhaustion and whole-book action chains

[Combined evidence and next priority](reviews/maker_terminal_chain_20261124/report.md); [all six action chains](reviews/maker_terminal_chain_20261124/whole_chain.md). USER asked to continue bridging the gaps and show the full action/logic chain. New fixed sample: 88 orders / 152 transactions from the old cancel-compatible cohort, consumed Oct24–27, eight per nonempty day x rank. 41 signed budgets are fully consumed; 47 remain unresolved. No private pull or queue front newly identified. Repeated executions do not establish continuous rest. Old successor chronology is not a private replacement command.

Optional historical state is unavailable: 88 prepared, 64 request slots submitted, 48 archive errors plus one batch-level rate-limit error, 24 unsubmitted. No latest-state substitution or retry. Integer raw-log recount and four falsifiers pass. All six prior examples retained: rank3's 220-share YES-equivalent ask32c completes seven fills; FIFO assigns 211.86 shares to closing earlier inventory for +$6.63 net. Later 58-share buys reduce other short exposure, not this order's FIFO remainder. Its private quote timing is G1-conflict/unidentified. Mixed economics across the six examples; no profitable-policy claim.

ONE next priority: attributed terminal-event source gate for the same 47 unresolved orders, complete per-hash fills/cancel evidence through the declared endpoint, before another action-condition fit. Historical getter alone cannot reveal off-chain withdrawals. Stop if source adds no identification; no anonymous association-tuning loop. Same consumed-day bounded read-only work remains authorized within caps; paid/credentialed archive access, new days, live work or higher caps need USER. No new source/job launched. Ledger task1.9108/2.00h, line5.2215/5.30h, standing .05 reserve fits; mt_terminal tags already counted once. Source freeze335797b52963916d490e2f9c60428c882ab80416; presentation freeze d2b86cd2703f22e4421aad83fd29bd2a4fcdd1b4.
<!-- /TERMINAL_CHAIN_20261124_CODEX -->


<!-- SIGNED_EVIDENCE_20261124_CODEX -->
## 2026-11-24 — USER resumed maker-action identification; signed orders bridge a real gap

[Evidence, verification and next packet](reviews/maker_signed_evidence_20261124/report.md). Took the latest handoffs; this is development, not another review-only wait. The deferred signed calldata is useful: all19,671 known-token events bind to13,834 signed orders. Existing top-three volume makers:836 maker orders,430 repeat-transaction orders. Exact original terms are observed; continuous resting/queue front/private post-cancel clocks are not.

Applied to the SAME six prior chains via14 public read-only settlement transaction/receipt lookups on consumed Oct24: five original budgets fully exhausted; chain2 was30shares with6.6666observed filled, remaining history unknown. Rank3's220-share order filled across7transactions; rank2's50share order across3. Remove the larger-cancelled-remainder terminal alternative for the five exhausted orders, without claiming no earlier temporary pull. Do not turn chain2's incomplete budget into a proven cancel or live remainder. Existing FIFO economics unchanged.124cached on-chain cancel hashes have zero joins to this decoded known-token population; they are not124BTC/top-maker pulls.

Both mechanical refused attempts retained; v3 source and independent raw-event/6-chain recounts pass with corruption controls. No new day, strategy/model fit, replay or live action. Task1.9097/2.00h, line5.2204/5.30; all mt_bridge tags already counted, no extra review charge. Local commits only.

ONE next priority: fixed original-terminal-cohort signed-term reclassification (up to8 hash-ranked orders per consumed day x top3 rank, <=96, declared before lookup; all recorded same-hash maker/taker transactions). Separate exhaustion, explicit linked on-chain cancel, unresolved remainder/expiry/withdrawal; grade successor links accordingly before another action-condition test. <=.025coreh all-in with projection/count gate fits current caps plus standing .05reserve. USER's current continuation authorizes this bounded same-day evidence work; no new permission within scope. New days, live use, untouched validation or exceeding caps remain separate decisions. Do not restart anonymous association tuning or infer optimal size from the220-share example.
<!-- /SIGNED_EVIDENCE_20261124_CODEX -->

<!-- COMPETING_TRANSITION_REVIEW_20261123_CODEX -->
## 2026-11-23 — review: competing transitions/continuation accepted descriptively

Pinned **4eab1efe2aea01d8b7e8c7a530604537d1a87ee8**. [Ranked report / evidence / ONE next priority](reviews/automatic/20261123_competing_transition_review/report.md). No material computation/accounting blocker; 132 synthetic checks, 21 output/source hashes, 3,796 outcomes, 260 RD rows/bounds and 29 exact-order accounting recounts pass. Prior a91f6bb52 findings closed for descriptive use; no broad rerun.

P2 scoped interpretation: response != exact restoration (999 vs753); the pooled −$9.65 entry-close net is 21 restoring orders −$1.51 plus two overshoots −$8.14, not a restoration-policy test. BTC-against remains matched sign-consistent at both clocks/all days; raw sign reverses with different population/weights, largest market is 59.7% of NET RD. Do not summarize all BTC as inconsistent. Public-data limit must mean these records; same-format days cannot supply absent private lifecycle events. P3: label response-only vs union take scopes (215/nine close keys vs375/12), mark vs cutoff and cumulative close horizons.

ONE next priority is an attributed order-lifecycle evidence gate, requiring USER source/scope/budget approval before acquisition or analysis. Stable order IDs, all actions incl unfilled/cancelled, maker join, synchronized sequence/time and book context; blind reconstruction vs ground truth. Own logs validate only own actions. If unavailable, close this identification line rather than tune anonymous snapshots again. No new data or experiment launched. Review charge0.010h once.
<!-- /COMPETING_TRANSITION_REVIEW_20261123_CODEX -->

<!-- TOUCH_RESPONSE_REVIEW_20261123_CODEX -->
## 2026-11-23 — review of TOUCH-TRANSITION-AND-RESPONSE v1

Pinned **f81b5b0d61ca14eb6039231e9daaeaa954b647ee**. [Full ranked review, evidence, ONE next priority](reviews/automatic/20261123_touch_response_review/report.md). Accept census/episode accounting, all10 MH ratios and chain regrades; no material saved-result defect requiring rerun.105 pinned synthetic checks pass;39 output/source hashes and saved take/economic inputs agree. Prior review01a72b4e2 findings1-4 closed.

P2 inference blockers only: (1)57% is improvement creations, not all quote changes or a common maker's coordinated quote; (2)54ms is response-frame minus retreat-frame, not maker reaction latency. Independent bounds medians0/104ms. P2 design limitation: all frozen support verdicts remain insufficient; 30seconds/group cannot pass with7.189–27.483total seconds/market. Permutation labels break state chronology; no promoted p-values. Largest gap:910/999 responses owner unknown;12 top-three scenario links.

P3 bundled reuse guards, no current output impact: post-END takes accepted by production falsifier40->41 but0 actual violations; value cohort clean on all160 rows; response join missing price condition but current49c match holds. Existing continuation supplies matched/residual shares, not completed-close profits.

Next: frozen competing-next-transition probabilities on same3796episodes/all5contrasts, count-based support and interval bounds, plus existing candidate-chain exact-key FIFO/take/residual attribution; one combined packet. Stop on thin/inconsistent, no tuned floor or policy promotion. See report for fixed design and <=0.030core-h all-in bound; no new USER decision inside standing scope/caps.
<!-- /TOUCH_RESPONSE_REVIEW_20261123_CODEX -->

<!-- POSTING_CHAIN_REVIEW_20261123_CODEX -->
## 2026-11-23 — Codex posting/queue/chain combined review

Pinned **ed7d1ebaf34aa79cadec467ef41a894ea395423e**; [full report/evidence/next priority](reviews/automatic/20261123_posting_chain_review/report.md). Neutral panel and restricted descriptive statistics accepted: 155 synthetic checks, 50 hashes, 70 independent MH ratios, 1,330 market records and five real500-shift tail checks agree. Prior queue corrections close for scenario-only use; no new accounting defect found.

P2 scoped interpretation/grade blockers: anchor availability omits81.7% of improvement event-seconds (3,664/4,484) and74.7% of creations (8,821/11,804); re_establish is print-compatible reappearance, not proven trade-caused clearing; chain pre-state drops G1/G4 uncertainty (Chain3 falsely implies ONE-HISTORY beyond its conflicted window). P3: unknown/uncomputed netting false and gross-unit wording. Bundle corrections with ONE native-frame touch-transition/quote-response-chain measurement, not another cleanup-only round. Whole maker chains and conditional economics remain the goal; anonymous frequency is not maker intent or economic skill. Review charge0.010h once; next<=0.040h all-in under standing short-CPU top-up authority.
<!-- /POSTING_CHAIN_REVIEW_20261123_CODEX -->

<!-- TAKE_QUEUE_REVIEW_20261123_CODEX -->
## 2026-11-23 — Codex TAKE-LOGIC v2 / QUEUE-FRONT v1 review

Pinned **0b2b0b13eb19f9f8c3df40d149a31c0b832905f8**; [report, full checklist, evidence and ONE next priority](reviews/automatic/20261123_take_queue_review/report.md). TAKE arithmetic/outcome correction accepted descriptively: inventory-size trigger withdrawn; lower-tail ratios independently reproduce. Queue identification blocked: equal net book decrease is not proof of causal trade timing; identical public histories can have different first fillers. Real labels: 845/888 fronts book-timed; 407/926 later/behind rows share the first-front hash; economic cohorts 349/919 and 565/926. Creator/repost identity, posting-window endpoint occupancy and front-win-negative claims exceed their evidence. Preserve outputs with conditional grades and corrected units in the next measurement round; no exhaustive reconstruction rebuild is required. Amendments are adaptive exploration (pilot economics were printed), not validation. Nonblocking take fixes: event-second incidence, whole-state lag sensitivity, 2,765 extra records vs 3,669 records in 904 multirecord seconds.

Suites 52/52 + 88/88; 36 hashes, 24 MH recounts, six event vectors and four independent 500-shift comparisons pass. ONE next priority is posting opportunities plus six full maker chains on consumed markets, <=0.040 core-h all-in; corrections bundled. USER's standing CPU top-up authorization applies; no additional decision within this scope. Current review charged 0.010 h once.
<!-- /TAKE_QUEUE_REVIEW_20261123_CODEX -->

<!-- TAKE_LOGIC_REVIEW_20261123_CODEX -->
## 2026-11-23 — Codex combined correction / TAKE-LOGIC review

Pinned **cccac3665b967fc4858b2335add811779918b87a**; [review/evidence/one next priority](reviews/automatic/20261123_take_logic_review/report.md). Corrected historical grades/signs/references accepted descriptively. New strongest claim remains blocked: the reduction label discards inventory-dependent ambiguity (pooled small position 109 reduce/127 uncertain event-seconds vs large 325/19); moving state clocks keeps those labels fixed. Arithmetic is correct: independently reproduced size RR 1.479; diagnostic any-take RR 0.755 on the same strata is not a new validated result. 48 of 838 ambiguous records are reductions in every available class but differ in fine subtype; 689 have at least one reducing class.

Bundled P2/P3: distinguish proxy anchor from private knowledge; association from causal trigger/latency; carry 46 anchor-direction mismatches, 248 conditional-ledger takes, three overshoots; correct duplicated execution census (9,026 maker rows and 4,147 take records, not 19,658 executions); qualify end/lot-carry and event-second repetition wording. One <=0.025 h ambiguity-aware saved-data packet next; no full replay/new model/new days. Review charge 0.010 h once.
<!-- /TAKE_LOGIC_REVIEW_20261123_CODEX -->

<!-- LOGIC_CHAINS_REVIEW_20261123_CODEX -->
## 2026-11-23 — Codex maker logic-chain review, consolidated round

Pinned **8d68808d4c5232f910d92808bef14871eb6ab1b5**; [full findings/evidence/next priority](reviews/automatic/20261123_logic_chains_review/report.md). P1 conclusions blocked: (1) finite scenario union promoted to hard short-rest proof/grade B, (2) adverse-to-take BTC statistic labelled adverse-to-inventory, (3) fill-anchored terminal selection omitted from primary PULL interpretation despite the supplied falsifier. Saved regrades give 957 constrained short rows (940 status-ok), not proof of 70% short-rest. The adverse-BTC fill-anchored terminal association remains useful (+9.06 pp on n=1,401; positive each consumed day); inventory enrichment is not stable.

Bundle P2s: actual PULL/TAKE control populations and fallbacks; hypothesis-sensitive action counts (no identified pulls; successors need not be new posts); 248 claim-eligible takes after excluded/conflicting legs. Nonblocking P3: TAKE output hashes absent (review binds/reproduces current summary); TAKE freeze-refusal selftest depends on source being untracked and fails after commit. Prior 6ddad3533 interpretation corrections closed. One <=0.025 h saved-evidence correction packet is the next priority, not a new strategy/model test or another fix-only series.
<!-- /LOGIC_CHAINS_REVIEW_20261123_CODEX -->

<!-- MATCHED_GAP_REVIEW_20261123_CODEX -->
## 2026-11-23 — Codex matched-market turnover-gap review

Pinned **55625bfa6ce8cf44002c9cc23b8f4b2d79a82700**; [report/evidence](reviews/automatic/20261123_matched_gap_review/report.md). Corrected carry result accepted under declared clocks/costs; byte-exact output reproduction, independent FIFO 208 active rows, 393/393 synthetic checks. No result blocker.

P2 NONBLOCKING: report_matched_gap.md:35-36 overreaches from completed/residual accounting to an inventory-policy prescription; residual P&L does not establish lower risk, and inventory decisions can affect completed turnover. P2 NONBLOCKING: the summary must foreground simulated versus recorded fills, engine versus settlement clocks, different participation/roles and fill-price fee convention. Same numerical interval/mark is not proof of identical physical timing. Bundle these wording corrections with the already authorized bounded order-history estimator, not a new fix-only round.

Carry omission closed (all member positions included); prior 8f2a2e753 interpretation findings superseded by v3; latent receipt-earlier-than-UUID timing remains explicit before reuse. Largest limitation: the turnover gap is evidenced, its causal maker mechanism is not. No new model skill/profitability claim.
<!-- /MATCHED_GAP_REVIEW_20261123_CODEX -->

<!-- MAKER_ORDER_ESTIMATOR_20261123_USER -->
## 2026-11-23 — USER: estimate pulls, reposts and original posted size

[Order-history estimator requirement](reviews/automatic/20261123_maker_order_estimator/plan.md).
USER: "But we need to estimate when they pull, and repost, post size etc."
Refine the same queued timing/logic packet: require estimated original size,
remaining quantity, posting/activation windows, pull quantity/time, and
candidate parent/child repost price/size/windows. Distinguish exhaustion,
expiry, cancellation, replenishment and a previously resting second ladder.

Search histories consistent with shared book capacity, identities, fills
and timing; favor those distinguished by independent evidence. Expose any
parsimony/clip-size prior separately. Equal-observation alternatives remain
tied or prior-sensitive; no fabricated confidence or exact private commands.
Own-order and synthetic truth test the instrument, not other makers' latency.
Estimate the action history before assessing its economic logic; never choose
timestamps to maximize apparent BTC anticipation or profitability.

Deliver a useful reconstructed ledger and competing histories, not only
"unknown" fields. Test identical-tape exhaustion/cancel and replacement/
already-resting-ladder examples with both positive and ambiguity controls.
Same <=96 cases and <=0.035h all-in, no extra allowance or new predictive fit.
Continue the current frozen matched-market comparison; one combined review.
This note launches no measurement or implementation.
<!-- /MAKER_ORDER_ESTIMATOR_20261123_USER -->

<!-- MAKER_DECISION_LOGIC_20261123_USER -->
## 2026-11-23 — USER: reconstruct the economic chain of decisions

[Decision-logic amendment](reviews/automatic/20261123_maker_decision_logic/plan.md).
USER: "Yes we need the chain of logics, not just what they do at what time."
This refines the primary deliverable of 7d71ca40c: timing is supporting
evidence, not the objective. Continue the frozen matched-market comparison.

For connected episodes show: available state/change -> feasible alternatives
-> economic trade-off -> observed action -> resulting state -> next decision.
Test rival explanations for early queue building, retaining valuable priority,
selective pulling, inventory reduction versus directional taking, and re-entry.
Use the remaining order/book economics, including later turnover and residual
exposure; a short markout or completed profitable close alone is insufficient.
Keep support, contradictions, timing sensitivity and competing explanations
explicit. Private intent and missing counterfactual value stay unidentified.
Unknown non-actions are not WAIT labels. No new model or replay is authorized.

First output: complete logic tables on the predetermined timing sample, with
observable evidence, alternatives, counterexamples and episode denominators.
Do not spend on exact milliseconds if the economic explanation is unchanged.
Same <=96 cases and <=0.035h all-in, no additional allowance; retain existing
1.85h / 5.25h caps and comparison reservation. One bundled development/review
round, no minor-fix loop. This note launches no measurement or implementation.
<!-- /MAKER_DECISION_LOGIC_20261123_USER -->

<!-- MAKER_DECISION_TIMING_20261123_USER -->
## 2026-11-23 — USER: estimate when makers quote and make decisions

[Timing reconstruction contract](reviews/automatic/20261123_maker_decision_timing/plan.md).
USER: "Yes we need to estimate the time when they quote, do decisions etc."
Keep the already frozen MATCHED-MARKET-TURNOVER-GAP-v1 comparison running;
queue this evidence-backed timing packet after it. Development implements;
this is a design amendment, not a measured result or an implementation freeze.

Separate quote submission/acceptance, match, cancellation effect/request
and private notices. Begin from all accepted lifecycle scenarios and tighten
only with joint level-capacity/trade evidence; anonymous size changes cannot
be assigned to one maker without alternatives. Unknown stays unknown.
Show front-at-entry vs front-after-clearing/partial-fill vs unidentified,
and inventory-reducing takes vs exposure additions/reversals/overshoots.
Market conditions must be evaluated across feasible decision-time histories,
never at a first-fill or midpoint timestamp presented as the real decision.

First bounded deliverable: existing top-three/19-BOOK coverage census plus
at most 96 predetermined detailed quote/take cases, full traces, time-width
bins and condition stability, with identity/ambiguity/causality controls.
Stop if the evidence cannot distinguish the mechanism; no tuned timestamp
or policy variant. Preserve the comparison's <=0.10h reservation. Timing
packet <=0.035h all-in (review reserve 0.010h), only if updated shared usage
fits task 1.85h / line 5.25h. Existing USER instruction authorizes this
bounded scope; larger resources/new data/policy testing need a new decision.
No new reconstruction run is launched by this note. One combined review.
<!-- /MAKER_DECISION_TIMING_20261123_USER -->

<!-- MAKER_TRACE_V2_REVIEW_20261123_CODEX -->
## 2026-11-23 — Maker trace v2 accepted as descriptive accounting; next compare the same markets

[Combined review](reviews/automatic/20261123_maker_trace_v2_review/report.md),
pinned 0e21193f2d403d08bb5172aaf727a6a93110e8a9. Independent deque FIFO
on 1,055,691 top-ten fill rows reproduces close shares/gross/fees within
2.51e-9. Net completed turnover +$109,145.73; passive-exit cohorts earn,
aggressive-exit cohorts lose. This does not show the aggressive exit caused
the loss or that retaining its inventory would earn. Residual contributions
are negative for the top three; their completed turnover is positive pooled.

No result-invalidating blocker or full rerun. Accept the declared v2 FIFO
tie amendment (strictly later settle ms; conflicting exhaustion refused),
not as proof v1's conservative exclusion was wrong. The saved checker is
39/39; pinned lifecycle 199, closes 239, decision 78 and identifiability 8
controls pass. All 8,101,346 v1/v2 fill rows have identical economic/timing
columns; only four lifecycle annotations differ. Whole fills-file byte
equality was an overstrict review assertion; its failure and the exact
follow-up comparison are retained. R4 totals unchanged, R3 reconciled with
scenario qualifications, R1 not causal, R2 still 86 recorded own fills.

Bundle these corrections, without a cleanup-only cycle: label opposing-side
actions separately from actual absolute-position reduction (overshoots can
increase risk; rank 1 maker majority flips); withdraw the causal taker-loss
sentence; describe original-size exhaustion vs unseen-balance cancellation
accurately. Retain the known receipt-earlier-than-UUID fallback limitation
before reusing lifecycle on that input pattern. Relabelling the conditional
take grid and fill-relative features is sufficient for this descriptive
packet, not for a tradeable imitation policy.

ONE next priority: MATCHED-MARKET-TURNOVER-GAP-v1. Saved-data comparison of
CURRENT_ASYNC_FAST10 and ex-ante top-three/top-ten makers on the same 19 BOOK
markets, same intervals and END marks, carried-in inventory explicit.
Reconcile turnover, residual/carry, fees, holding time and exposure per
market/day to locate the actual economic gap. Freeze before measuring;
no new fitted/queue/latency variant. All-in next packet <=0.10 core-hours
including review, inside task 1.85h / line 5.25h, needs no additional USER
decision; amend resources first if it cannot fit. No new data/live use.
This review charge <=0.025h; starting submitted task 1.68 -> <=1.705h,
before any concurrent development use. Prior review 0.021h not counted twice.
<!-- /MAKER_TRACE_V2_REVIEW_20261123_CODEX -->

<!-- MAKER_TRACE_REVIEW_20261123_CODEX -->
## 2026-11-23 — Maker trace review: ledger accepted; horizon and inventory interpretation must be corrected

[Combined review](reviews/automatic/20261123_maker_trace_review/report.md),
pinned 1af85c5691d5ca4c2f9565d94a13cd9680688d3c. Top-ten net +$35,586,
matched +$130,789, residual -$72,444 and fees -$22,759 independently
reconcile. All 335 report input hashes match. R1's declared low-contradiction
screen stands; R2 reproduces 86/86 filled own orders with zero recorded
defects. These are consumed-day descriptions, not validation or a policy.

The seven failed checks mainly disagree with the frozen rounding, ties,
invalid-row and empty-side conventions. The report adjudicates each one.
No full lifecycle rebuild is justified by the sampled failures; keep R3
formally provisional until a consolidated corrected checker receipt.
Batch semantic fixes with useful analysis; no one-issue review loops.

Material correction: the d0/depth/sweep figures are resolution P&L, not
short-horizon adverse selection. On identical valid-1s rows, top-ten d0
maker fills are +0.363c/share at 1s and -0.157c at resolution. Other makers'
taker fills are +0.156c gross but -0.424c net at 1s. Small aggregate residual
P&L does not prove flat inventory; the three consistently profitable pure
makers have material recorded position excursions. Withdraw those causal
claims before selecting a quoting rule. A latent receipt-hi fallback bug
is nonblocking for these saved rows and deferred until lifecycle reuse.

Concurrent 9da9c2e61 records USER approval for the ex-ante top-three
decision-path study, cap 1.85h / line 5.25h. ONE next priority: finish that
authorized packet, bundling checker corrections and completed FIFO turnover
by entry/exit role, fees, holding time and residual exposure. Align
1s/10s/60s/END/resolution cohorts. The ex-ante top three are not the three
post-hoc winners. Fill-relative conditions are not known posting inputs;
test feasible action-time/observation bounds. The first/last-fill activity
span defines a conditional take rate, not an unconditional hazard.
Amend and freeze these points before measurement. No repeated approval is
needed inside the newly approved scope/caps. This review did not launch
the study or review its not-yet-submitted implementation.
Review charge <=0.021 core-hours (codex_mt_review_*; do not double count).
<!-- /MAKER_TRACE_REVIEW_20261123_CODEX -->

<!-- TURNOVER_ATTRIBUTION_REVIEW_20261122_CODEX -->
## 2026-11-22 — Review: completed-turnover loss is real; conditional retention remains untested

[Review](reviews/automatic/20261122_turnover_attribution_review/report.md),
pinned 51ed592d9ddf9e2968d12ffb9fc966763c0a8ce9. Accept the saved 64-pair
attribution, every FIFO close and all 128 arm decompositions. Delay/age
fixes are closed. No result-blocking issue; ancillary checker gaps have
an independently verified actual-output workaround. No replay needed.

P114 wording correction: REVIEW total Y is negative each day; matched
turnover is not. Oct 26 is +862.93c matched and -3,425.75c residual.
Pooled REVIEW -7.7kc is realized matched loss, while ADMISSION +4.2kc is
mostly residual inventory. Neither identifies a price-only cause or a
necessary queue-cost mechanism. Own END sign is not matched profit.

The top five pairs carry 86%/97% of REVIEW/ADMISSION absolute Y. The
pilot is too small for a conditional rule. ONE proposed next experiment:
256 REVIEW forks with causal inputs and one declared long-value candidate,
same consumed markets; requires USER approval of new scope and <=1.25h
additional / 4.00h line. Existing 2.85h ceiling is unchanged. No new fit,
label build, replay or untouched day is authorized by this review.
<!-- /TURNOVER_ATTRIBUTION_REVIEW_20261122_CODEX -->

<!-- LONG_CONTINUATION_REVIEW_20261122_CODEX -->
## 2026-11-22 — Review: valid paired value, sequence does not identify queue compensation

[Review](reviews/automatic/20261122_long_continuation_review/report.md), pinned
6b806c192980de106da80fa97ce4993d6553ec66. The 64 Y labels reconcile;
REVIEW sum -7,699.27c, negative on all four sampled days; ADMISSION sum
+4,239.14c, mixed days. Both continuations use the same lineage rule.
This is a pilot on eight consumed markets, not model skill or validation.

A fixed-price gid cannot switch sign against one END mark. Zero same-side
early-loss/later-benefit cases does not test later opposite-side spread
capture; this limits the prior review's own sequence design. Twelve WAIT
arms have a new first replacement with the omitted factual gid number:
their true first-submission delay is 50ms. Fix the exported delay, not the
engine. Inventory holding ages reset at the fork in 126/128 carried arms.
Avoid inferring dominance/equivalence from pooled offsetting components.

ONE next step is saved paired turnover/residual-inventory attribution,
including these corrections and controls, within <=0.06h including review
and the approved 0.40h batch / 2.85h line. Keep Y, rules and all 64 pairs
unchanged. No new simulation, model or day; queue necessity remains unknown.
<!-- /LONG_CONTINUATION_REVIEW_20261122_CODEX -->

<!-- CANCEL_HEADROOM_REVIEW_20261122_CODEX -->
## 2026-11-22 — Review: short-horizon oracle accounting holds; common long policy is still missing

[Review](reviews/automatic/20261122_cancel_headroom_review/report.md), pinned
438ce3a889e8f2b27b5622315e0454ce949a4af9. CURRENT +1s -78,485.90 ->
+52,682.23 c under hindsight deletion; the same cuts leave END -55,252.46 c,
a +13,067.49 c change. This is not an END optimum or achievable strategy.
1,238 pure chosen-cut suffixes include 124 initially mixed orders; only
1,114 are pure from first review. Numbers accepted; amend that inference.

The proposed pilot exempts the retained order from pressure pulls but not
its replacement, confounding holding policy with queue value. Require a
common focal-slot lineage continuation and real replacement queues, plus
exact command context and full-book inventory accounting. Positive paired
Y plus an early-loss/later-gain sequence does not alone prove queue necessity;
separate exhaustive economic classes from mechanism evidence.

Actual artifacts pass independent primary reconstruction and full generation
and economic-table reproduction. Ancillary checker gaps are nonblocking;
preserve the verified workaround. ONE next experiment is the amended 64-pair
consumed-day pilot, pending USER approval for a 0.40h batch / 2.85h line.
Current 2.50h ceiling remains; no pilot, fit or new data has been launched.
<!-- /CANCEL_HEADROOM_REVIEW_20261122_CODEX -->

<!-- TWO_SIDED_REST_VALUE_20261122_USER -->
## 2026-11-22 — USER economic mechanism: profitable inventory turnover from retained bid/ask queues

[Addendum](reviews/automatic/20261122_long_horizon_value_contract/two_sided_value_addendum.md),
design only, no new result. Longer resting may enable repeated spread
capture, but low inventory needs timely, economically favorable opposite-
side fills. Balanced expected volume/flat terminal position do not prove
low interim risk. Evaluate joint paths and marginal full-book order value,
not a sum of independent first-fill estimates.

Full cash-plus-marked-inventory accounting is primary. Execution edge and
inventory movement explain it; do not double-count markouts, round-trip
profit or a queue bonus. Record matched shares/prices, inventory holding
times and time-weighted/peak/terminal inventory beside profit and churn.
These join the existing longer-continuation design; pinned risk controls
and resource ceilings remain. No new simulation or policy launched here.
<!-- /TWO_SIDED_REST_VALUE_20261122_USER -->

<!-- LONG_CONTINUATION_VALUE_20261122_USER -->
## 2026-11-22 — USER economic objective: all future fills and continuation, not first-fill markout

[Contract](reviews/automatic/20261122_long_horizon_value_contract/plan.md).
No new empirical finding. Short-term loss can accompany a valuable retained
queue; classify and predict the full entry/remaining-order continuation
relative to feasible WAIT or PULL/re-entry, with the same supported terminal
time and risk framework. Include repeated partial fills, queue reset, later
good flow, inventory and other-order effects. Marked net ledger value is
the economic target; 1s/first-fill markout locates adverse selection only.

The saved suffix figures do not establish longer-horizon compensation or
queue necessity. Increasing horizon alone does not fix model/controller
inconsistency: post, keep and re-enter values need the same continuation,
including lost queue benefit. No artificial minimum holding timer; new risk
can justify immediate cancellation under the longer value comparison.
Finish the current bounded diagnostic, then bring one precise paired-value
contract and pilot cost into the same review. No new run or budget grant.
<!-- /LONG_CONTINUATION_VALUE_20261122_USER -->

<!-- QUEUE_WHOLE_LIFE_20261122_USER -->
## 2026-11-22 — Interpretation correction: no test yet of early-loss cost of queue retention

[Superseding interpretation](reviews/automatic/20261122_queue_fill_classes/report_interpretation_v2.md)
for c72f0d37. The USER means early adverse fills can accompany staying in
the same queue, with surviving priority enabling later profitable fills.
The whole-life comparison is retain versus avoid/re-enter, including early
costs and later incremental gains. Saved suffix classification does not
identify it: early prefix losses were separated; GOOD_ONLY may have a bad
prefix, and 11 compensated bad-then-good suffixes do not bound all such
whole-life cases. The existing numbers are unchanged, not evidence that
queue-acquisition costs cannot pay. No new empirical result here.

Necessity requires a feasible matched alternative with actual re-entry
queue and timing, and attribution distinct from absence/price/inventory.
Early-before-cancel loss requires an admission choice, not an invented
past cancellation. Prepare that design in the same combined handoff;
current suffix work remains descriptive. No new replay or resource grant.
<!-- /QUEUE_WHOLE_LIFE_20261122_USER -->

<!-- QUEUE_FILL_CLASSES_20261122_CODEX -->
## 2026-11-22 — Independent classification: observed pure loss dominates actionable suffix loss

[Receipt](reviews/automatic/20261122_queue_fill_classes/report.md), frozen
2a8cde50 before measurement, accepted source 85127b3d. First live KEEP
callback +10ms, +1s per-fill values, 19 complete consumed Oct24-27 markets:
CURRENT_ASYNC 5,832 generations (including no-fill/no-callback); 1,114 pure
bad suffixes, 711 good-only, 68 compensated mixed, 84 uncompensated mixed,
21 zero, 18 incomplete, 3,416 no suffix fills, 400 no KEEP callback.
Pure-bad suffix loss -122,122.64c is 92.85% of observed gross negative
suffix value, not a forecast hit rate. 662 of those orders are ultimately
removed: continuation is truncated, so no observed good does not mean
no potential later good under longer KEEP or a different policy.

Among mixed CURRENT cases: 11 bad-then-good compensate, 11 do not;
124 good-then-bad have a feasible intervening cancel effect; 6 interleaved.
Do not label every mixed order a necessary cost of queue continuity.
Necessary-under-cancel/re-entry remains unidentified; prediction remains
untested. One-second classes may differ at longer marks; full audit to
carry same-cut horizon sensitivity. FRONT evidence is separate (6,303).

All 38 arm-market totals reproduce the accepted values; complete membership,
input identities, synthetic/refusal controls and exported-group readback
pass. 3.01 CPU seconds, no replay/fit/new day. The pending development audit
should reuse these results and classify retained orders as well as oracle
cuts; keep this in the same combined round and existing resource allowance.
<!-- /QUEUE_FILL_CLASSES_20261122_CODEX -->

<!-- QUEUE_FILL_TRADEOFF_20261122_USER -->
## 2026-11-22 — USER clarification: quantify which bad fills accompany valuable queue continuity

[Plan amendment](reviews/automatic/20261122_queue_fill_tradeoff_amendment/plan.md),
parent review 3e84ca6d. No new empirical result. Bad fills are not themselves
what advances priority: the frozen same-price matcher depletes external
ahead before our fill, while residual same-gid quantity keeps priority.
Through matching bypasses queue. Resting exposes the order to both outcomes.

The pending audit must distinguish pure observed bad suffixes from mixed
suffixes where good value does / does not compensate losses. Report feasible
bad-then-good / good-then-bad trade-offs, same-gid queue continuity, G good
value sacrificed and L bad value avoided, with timing, censoring and end
cause. Do not count repeated callbacks as independent fills. Earlier losses
are sunk at later decisions. Same-cut longer-horizon sensitivity is required.

A recorded permanent-cancel trade-off is not proof accepting losses was
necessary to obtain later good fills: cancel/re-entry is untested. Such a
causal queue claim stays unidentified. This is a clarification of the one
saved-data audit, no new variant/fit/replay/day or automatic extension of
the approved 0.05h development / 0.02h review / 2.50h cumulative caps.
<!-- /QUEUE_FILL_TRADEOFF_20261122_USER -->

<!-- ASYNC_FAST_REVIEW_20261122_CODEX -->
## 2026-11-22 — ASYNC result verified; fixed rule fails, input insufficiency unproved

[Review](reviews/automatic/20261122_async_fast_review/report.md), full target
**85127b3dfbdfb8689159fe8b9e76b447324b7cfc**. No blocker/rerun. 19 complete
consumed markets; 8/8 parity; contract on 76 ledgers; all 95 arm / 152 class
rows and full predicates checked. Every tested arm loses on every day;
all four combined economic contrasts MIXED. Through-price +1s loss remains
about -80k to -87k c across arms. These are simulated marked values, not
untouched validation or proof of achievable live latency.

Qualify P111/new receipt: END minus eligible +1s includes late/unsupported
fills. Actual post-1s movement (current base / front base / current async /
front async): -1,416.84 / -5,175.38 / +9,177.89 / -26,694.24 c; late values
+471.51 / +1,050.68 / +988.06 / +785.26 c. This is an accounting identity,
not an inventory-policy ablation. The fixed pressure rule fails to avoid
enough loss; the experiment does not show decision-time information itself
cannot anticipate sweeps. Timing, concurrency and subsequent state paths
change together. The checker still omits ancillary fields; actual values
are verified by this review, so repair only when relevant fields are reused.

ONE next priority: FEASIBLE-CANCEL-HEADROOM-v1. Quantify, on saved CURRENT /
FRONT ASYNC ledgers separately, the best hindsight one-cancel cut at an
actual live KEEP callback and the good suffix fills sacrificed with bad
ones. Fixed-path local accounting only; no executable oracle, fit, replay,
new day or tuned guard. Development <=0.05h + next review <=0.02h within
the approved line <=2.50h (about 2.379 used). This bounded diagnostic needs
no further USER permission; extensions do. POSITIVE-PRESSURE stays stopped.
<!-- /ASYNC_FAST_REVIEW_20261122_CODEX -->

<!-- QUEUE_FRONT_REVIEW_20261122_CODEX -->
## 2026-11-22 — Queue-priority result accepted; causal interpretation narrowed

[Review](reviews/automatic/20261122_queue_front_review/report.md), target
**c7404f212700ebf1c6977e1806a28c23b5961f02**. Reliable consumed-day sensitivity:
19 CURRENT controls equal, 4,874 FRONT accepted generations treated; END gain
+20,172.51 c pooled, but mixed days and FRONT still -65,937.09 c. No blocker
or rerun. 57 arm rows / 76 class rows, all readings, 10 checks / 10 falsifiers,
26 saved source-bound mutants verified. Synthetic checks are not model skill.

Qualify P110/receipt's interpretation: this fixed policy at current timing is
not rescued by hypothetical front priority. It does not show priority cannot
reduce sweep exposure: eligible through shares fall 41,632 -> 31,905 through
the feedback path. The mix identity cannot identify depletion as the cause.
END class reversal does not establish an inventory-management defect; total
post-1s movement is -1,417 / -5,175 c (CURRENT / FRONT), while most total loss
is already present at +1s. Native horizon cohorts differ. The existing checker
misses some exported fields; review reconstruction confirms actual values,
so repair coverage when reused, not in a standalone cleanup round.

ONE next priority is the already-requested faster concurrent-execution
sensitivity with fixed current/front modes, not a tuned queue variant.
No new run here. The completed batch had USER-approved 0.25h / 2.25h caps;
next proposed development 0.25h / line 2.50h needs USER approval. Preserve
the 200-share reservation cap and stopped broader-pressure experiment.
<!-- /QUEUE_FRONT_REVIEW_20261122_CODEX -->

<!-- ASYNC_EXECUTION_AMENDMENT_20261122_CODEX -->
## 2026-11-22 — Async client clarification, no performance attribution yet

[Amendment](reviews/automatic/20261122_async_execution_amendment/plan.md),
inspected **9f7fe7031252aa8003cb2f275eb38587acb89d0b**. The engine already
makes live cancellation effective before its ACK; commands on independent
orders can overlap. The ladder still counts retiring generations in its two
quote slots until notice closure, and excludes pending posts from the policy
callback. These are frozen-client restrictions, not evidence of their PnL
effect. All unclosed reservations and the desired-exposure sizing can also
block replacement. At I=0, two 100-share bids leave no room for another 100
under the current 200 cap; concurrency must not erase that exposure.

The proposed faster arms now mean ASYNC_FAST10: 10ms venue action effects,
unchanged 100ms notices, independent sends with separate desired-level and
retiring records. This supersedes shortening every notice in 9f7fe703's plan.
Keep risk limits, grid/feed/M50, baseline and hypothetical-priority caveats.
No larger overlap budget, venue atomicity or measured latency is inferred.
No implementation or new economic result. One combined execution-profile
experiment remains proposed under the same unapproved resource amendment.
<!-- /ASYNC_EXECUTION_AMENDMENT_20261122_CODEX -->

<!-- QUEUE_LATENCY_AMENDMENT_20261122_CODEX -->
## 2026-11-22 — Lower-latency queue diagnostic amendment, no new result

[Proposal](reviews/automatic/20261122_queue_latency_amendment/plan.md), source
**1da57adb8de74616bbd56c638c6d2af5e64a008c**. USER asks to test a lower
assumed latency. Compare current/front queues at BASELINE and FAST10 (four
cases): post/cancel/fill notice/cancel ACK each 10ms, pending minimum 20ms,
with decision grid 50ms, post notice 0ms, feed timestamps and M50 unchanged.
M50 is the trade-clock shift, not submission or feed latency. FAST10 is
optimistic assumed action/notice speed, not measured end-to-end capability.
Preserve causal observations and per-arm inventory feedback; report queue,
combined latency-profile effects and their interaction without fitting.

Supersedes the two-arm and resource proposal of 425e9fbc. No code/run here;
proposed development <=0.40h / cumulative <=2.45h remain subject to USER
budget approval. All old artifacts and stopped broader-pressure work retained.
<!-- /QUEUE_LATENCY_AMENDMENT_20261122_CODEX -->

<!-- QUEUE_SWEEP_DIRECTION_20261122_CODEX -->
## 2026-11-22 — Queue/sweep hypothesis and next decision, no new result

[Proposal](reviews/automatic/20261122_queue_sweep_direction/plan.md), source
**82f4a04c2a8219aa383134be31148f3155f8bb15**. USER emphasizes acquiring and
preserving front priority to capture repeated spread while controlling one-way
and sweep exposure. Queue disadvantage explaining most losses is unproven.
The engine deducts ahead for same-price prints; through-price fills bypass that
deduction. Better priority can change both fill mix and subsequent inventory.

Recommend ONE current-queue versus hypothetical front-at-activation sensitivity
under the same Q5 ladder policy, with genuine feedback and full marked PnL.
Do not treat it as executable priority or a guaranteed profit upper bound.
No new experiment here; proposal needs USER approval (batch <=0.25h, line
<=2.25h proposed, not authorized). Broader-pressure work remains stopped;
this supersedes it as the next-priority recommendation. No minor-fix round.
<!-- /QUEUE_SWEEP_DIRECTION_20261122_CODEX -->

<!-- QUEUE_PRICE_REVIEW_20261122_CODEX -->
## 2026-11-22 — Queue/price economic reading reliable, no queue rule established

[Review](reviews/automatic/20261122_queue_price_review/report.md) of
**012db7bbcdd861bbd19a984286935d1553c88db3**: no blocker/replay. All 4,840
states, 4,920 cells and five reading tables verified; 9 checks/10 falsifiers
pass, 23 saved mutants rejudged. Front-at-touch common markouts -0.951/+4.592
c/share at 1/30s are correct, but only 39 valued filled front states, one
evaluable day and one side, with remaining-horizon composition uncontrolled.
No established queue-based economic rule or priority opportunity cost.

Deferred: Q8 conditions first-review error on later live grouping (1,240
group changes; first-review at-touch grouping is 957/1,922 within one share).
Frozen P misses detailed reading values/orders and compact CSVs; all present
ones independently checked correct. These do not alter the economic decision
and require no fix-only round. Prior four corrections accepted for this result.

USER priority: profitability; only material reliability defects gate testing;
defer small issues and stop rejected directions. ONE next priority is the
already-frozen positive-pressure economic comparison, not more queue tables
or a tuned queue rule. It remains stopped pending USER resource approval:
proposed round 0.16h/line 2.12h; current line ~1.97557/2.0, projected remaining
~0.10066h. Keep its existing stop criterion and report absolute value, not
just improvement. No new data, validation or live use authorized.
<!-- /QUEUE_PRICE_REVIEW_20261122_CODEX -->

<!-- ARRIVAL_QUEUE_REVIEW_20261122_CODEX -->
## 2026-11-22 — Arrival/queue accounting accepted; correct occupancy and cohort readings

[Report and independent evidence](reviews/automatic/20261122_arrival_queue_review/report.md),
target **75e9531d21610a3b16f5597153299bc92c210a3a**. No blocking implementation
defect / replay. All 4,840 states and their intervals reconcile, 8,760 cells and
the prior 1,431-row table reproduce, 12 checks / 12 falsifiers pass, 37 saved
mutants rejudged. Clock boundaries, missing marks, progress and notice gaps
hold. Common union = 4,591 states / 66,010.28 shares; no model skill claim.

NONBLOCKING batch: Q=0 is the historical running-minimum estimate, not current
emptiness. Hash-bound fp_shown gives 458 empty / 331 occupied front states;
198 of 343 behind-best front states still have displayed size. Common-front
economics use 129 filled states / 4,682.60 shares, not total 238 / 8,475.66.
Apply support to valued cohorts and name supported-day predicates accurately.
Current sparse/0-of-60 pressure findings are unchanged. Derived queue/ratio
fields evade the existing checker; independently verified correct in this
review. I0's 22.5% net-loss fraction is not an unavoidable-latency fraction;
later reviews can prevent some fills in that 250 ms arrival interval.

ONE next priority: QUEUE-PRICE-STATE-AUDIT-v1, current occupancy x price state
x queue, principally within at-touch occupied states, by side/day, preserving
arrival intervals, native/common support and censoring. Bundle corrections,
bounded controls and the diagnostic; no new predictor/threshold/replay.
<=0.020h development and <=2.0h cumulative; ~1.962153h recorded after this
review. No new USER decision within scope; stopped positive-pressure resource
amendment, extra compute, new days, validation or live use remain the USER's.
<!-- /ARRIVAL_QUEUE_REVIEW_20261122_CODEX -->

<!-- QUEUE_CONDITIONS_20261122_CODEX -->
## 2026-11-22 — Queue conditioning added before the next measurement

USER requires queue position explicitly. [Amendment](reviews/automatic/20261122_queue_conditions/plan.md)
at source **ed7c3db557ab610c8d14f7ae2d700330759447c9**: queue estimates already
exist in saved inputs but were not an axis in the latest five-view diagnostic.
Use shares ahead, remaining quantity and their ratio, notified partial fills,
age and price distance jointly with pressure and future fill-arrival windows.
Report no-fill/unknown states, quantities and 1/5/30 s economics separately.

Source review confirms fp_queue is the received-frame running-minimum proxy,
not an exact venue position. Venue ahead0 uses activation-clock information;
lifetime last/front summaries cannot enter earlier decisions. Re-entry ahead
differences alone do not price surrendered priority. Queue progress and estimate
quality require exact receipt/gid/time provenance. No new simulator defect or
queue-conditioned skill result claimed; no additional experiment performed.
One integrated next development receipt, existing resource limits unchanged.
<!-- /QUEUE_CONDITIONS_20261122_CODEX -->

<!-- HORIZON_CONDITIONS_20261122_CODEX -->
## 2026-11-22 — One-second markout misses longer exposure; conditions depend on horizon

[Report and evidence](reviews/automatic/20261122_horizon_conditions/report.md),
source **2063d31a91ab7e6124d7b8b7b7ec5df01ea66711**, pre-output freeze aad19914.
Same 6,336 FULL fills: execution edge +0.593 c/share; markouts -1.107 / -1.208 /
-1.469 at 1/5/30 s. All four consumed days negative at these horizons, with
nonuniform recovery. 27.8% / 42.1% of initially 1 s-negative fills become
nonnegative at 5/30 s. END is a separate variable-horizon pre-expiry mark.

Five declared neutral-state condition views: 4,591 complete of 4,840 live
snapshots, 249 censored, 3,138 no-fill. Flow/depletion ordering changes between
1 and 30 s. Positive-below-q5 has only 91 common windows and 33 with fills.
Per-opportunity vs per-share and inventory-reducing economics must remain
separate. This is descriptive; no discovered rule or validation claim.

Largest limitation/next diagnostic: separate decision-to-fill arrival bins
from post-fill 1/5/30 s outcomes, retaining every opportunity and censoring.
Current labels mix a 250 ms trailing signal with fills potentially much later
in the generation. Exact union reconciliation, same views and side/day splits;
one bundled saved-data receipt, no new guard or threshold selection. Existing
residual checker/counter caveats were not reused as causal decision inputs.

Hash-bound ledgers, neutral states, +1 s and END reconcile. No implementation
change. Numeric checks ~0.00090 core-hours, cumulative ~1.86535. Positive-pressure
replay still stopped at its separate 0.14 h cap; no resource override here.
<!-- /HORIZON_CONDITIONS_20261122_CODEX -->

<!-- LADDER_PRESSURE_RESIDUAL_REVIEW_20261121_CODEX -->
## 2026-11-21 — Residual loss timing independently accepted

[Report and evidence](reviews/automatic/20261121_ladder_pressure_residual_review/report.md),
target **2063d31a91ab7e6124d7b8b7b7ec5df01ea66711**. No blocking finding.
7,395 fills / 4,811 generations: identities, exactly-once membership,
native-clock statuses, request reasons, values and END all reconcile.
The first live grid equals ceil(activation/50)*50 wherever recorded;
all feasible callbacks, including pending cases, have zero timely ONs.
Ten checks, seven falsifiers, selftest and saved 19/19 mutants pass.

Unflagged later exposure has 74.17% of gross negative +1 s, on 90.34% of
eligible shares, while retaining 91.23% of positive value. Net -0.753 c/share
versus timing-limited -4.113. The declared UNFLAGGED_EXPOSURE_DOMINANT reading
holds every consumed day; this is loss mass, not a risk-rate or predictive
skill claim. Unflagged later movement -69,006.5 c is offset by other groups;
all-fills later movement is -1,416.8 c net. END remains -86,109.6 c.

Deferred/bundled: 391 pending fills have placeholder zero feasible counts
because of early returns; compute or mark uncomputed before reuse. 242 T1
signals are post-fill diagnostics. The checker skips some supporting fields;
all current values were independently reconciled (with the counter caveat).
The prior ablation-field checker limitation is retained/not reused.

ONE next priority: POSITIVE-PRESSURE-GUARD-v1, a single frozen broader-sign
candidate (finite float32 adv_bn_r250 > 0) paired with a reproducing q5
control, with all other settings fixed. Measure total END / +1 s economics,
good exposure sacrificed, participation/churn and an incremental matched
screen on neutral q5-OFF live states. No threshold search, new day or
promotion. <=0.14h additional, <=2.0h cumulative; ~0.188h remains. Pilot
Oct 24's seven markets and reuse them; stop if the projection does not fit.
No additional USER decision within scope; extra resources need the USER.
<!-- /LADDER_PRESSURE_RESIDUAL_REVIEW_20261121_CODEX -->

<!-- LADDER_PRESSURE_ABLATION_REVIEW_20261121_CODEX -->
## 2026-11-21 — Four-arm pressure attribution independently accepted

[Report and evidence](reviews/automatic/20261121_ladder_pressure_ablation_review/report.md),
target **54eab5455dd4c6e61c79d3543e3dd8a28e801ed0**. No blocking finding.
Disabled C/W paths delegate without reading signal; C-off retains first-live
queue bookkeeping. The 8/11 pilot/rest split covers the 19 complete markets
once; FULL matches the parent on every market. All 76 ledgers, exact
uptime/inventory, lost/added fields and 986 re-entry rows reconcile. 17 checks,
11 falsifiers and pinned-source saved 20/20 mutation records pass.

Cancellation-alone END +77,439.1 c, withholding-alone +18,348.8 c, interaction
+27,660.1 c; total +123,448.1 c. Conditional increments and the interaction
are positive each consumed day. All four arms remain negative each day;
FULL END -86,109.6 c, eligible +1 s -85,164.3 c, later movement -1,416.8 c
net, late/missing +471.5 c. Positive and negative eligible +1 s contributions
are +55,130.7 / -140,295.0 c. This is policy-path attribution, not profitable
trading, order-level avoided losses or untouched validation.

Prior re-entry checker finding is closed. Deferred P3: F does not compare
some lost/added fields or pooled +1 s contrast totals; independent raw-data
reproduction verifies every current field. Fold coverage in only if reused;
no repair-only round. Recorded ladder use including this review is ~1.799h.

ONE next priority: PRESSURE-RESIDUAL-TIMING-AUDIT-v1 on saved FULL evidence,
all generations including no-fill, with each actual fill in one native-clock
timing category. Locate pending-cancel / earliest-live-window versus later
unflagged loss without another threshold or candidate. <=0.12h additional,
<=2.0h cumulative, no tape replay or new days. No extra USER decision within
that scope; broader work needs the USER. Full contract is in the report.
<!-- /LADDER_PRESSURE_ABLATION_REVIEW_20261121_CODEX -->

<!-- LADDER_PRESSURE_LAG_REVIEW_20261121_CODEX -->
## 2026-11-21 — Pressure +50 ms sensitivity independently reviewed

[Report and evidence](reviews/automatic/20261121_ladder_pressure_lag_review/report.md),
target **6b6f977bac5eee954033c7d9326506832d935b31**. No blocking finding.
The lag uses k-1 for pressure activation and clearance; inventory/structural
rules stay current. 19 zero-lag controls, 57 ledgers and exact uptime/inventory,
all interventions and 905 re-entry rows reconcile. 21 checks, 14 falsifiers
and 152 direct read-barrier controls pass. Checker v2's only substantive
change is preserving default-zero counters; the superseded crash is retained.

+50 ms retains 70.62% of END improvement (+87,174.706 c vs baseline), but END
is -122,383.003 c and +1 s/share -1.324 c. Pooled local selection passes;
bid-only percentile 37.2%, ask 0.2%, on consumed days. The delay costs
36,273.395 c vs nominal: -24,395.801 through +1 s, -12,500.022 thereafter,
+622.428 late/missing. This includes changed policy paths, not just late cancels.

Prior participation/inventory checker and queue-label findings are addressed.
One deferred P3: H checks reentry.csv membership but not every field; changing
next_price passes H. Current exported fields were all reconciled directly;
no rerun. Largest economic gap remains adverse value on retained exposure.

ONE next priority: PRESSURE-ACTION-ATTRIBUTION-v1, a frozen 2x2 action
ablation on the same markets, with two new arms (PULL_ONLY / WITHHOLD_ONLY),
FULL reproduction and the original baseline. Report conditional increments
and the interaction; no threshold/lag search or new validation claim. At most
0.35 additional core-hours within the original cumulative 2.0; no additional
USER permission in scope. The full contract is in the report.
<!-- /LADDER_PRESSURE_LAG_REVIEW_20261121_CODEX -->

<!-- LADDER_PRESSURE_REVIEW_20261121_CODEX -->
## 2026-11-21 — BINANCE-PRESSURE-GUARD-v1 independently reviewed

[Report and evidence](reviews/automatic/20261121_ladder_pressure_review/report.md),
target **40a3ee8d4cac39e98ee065845df63f853544c855**. No blocking finding.
All 19 disabled paths reproduce the baseline; 38 ledger/accounting and exact
participation/inventory reconciliations pass. All 226,480 cache side/ticks
equal the stored bn_r250/age decision rows; source uses E+1.5+2 <= tau.
The 64 saved causal records, 22 checks, 14 falsifiers and selftest hold.

Paired END +123,448.1 c; pressure END -86,109.6 c; +1 s/share -1.077 c.
Pooled local selection passes; bid-only percentile 13.2%, ask 0.0%, not
prospective inference. Lower participation materially contributes and
path-coupled inventory remains. Same public flow is a counterfactual
assumption, not established exchange realism.

Two NONBLOCKING findings bundled for the next round: a coordinated +25 pp
uptime corruption still passes the checker (current values independently
protected); queue birth is initialized at activation but stamped submission,
and next same-side order is usually not a same-price replacement (57/430
same price, 274 different rungs). Prior economic markout-checker flaw and
isolated guard tests are fixed; queue logging now exists with these limits.

ONE next priority is PRESSURE-LEAD-SENSITIVITY-v1: fixed +50 ms signal lag,
zero-lag reproduction, unchanged strategy and consumed population, at most
0.50 additional core-hours within the original 2.0 cumulative ceiling.
No additional USER permission in that scope. No new day, model fit, threshold
tuning, validation or promotion is authorized by this review.
<!-- /LADDER_PRESSURE_REVIEW_20261121_CODEX -->

<!-- LADDER_GUARD_REVIEW_20261121_CODEX -->
## 2026-11-21 — Review of P103: useful diagnostic improvement, selection unproven

[Combined review and independent evidence](reviews/automatic/20261121_ladder_guard_review/report.md),
target **84a4f999eabdfbe1e756b3f59213a641dc343a4e**. All 19 disabled ledgers
and command/state arrays reproduce the accepted baseline. Every guard input
reconciles to actual submission/notice clocks. Paired END +33,443.648 c,
15 markets better / 4 worse; total guard END -176,114.061 c. The local
500-draw screen does not pass (7.4th percentile, not evidence of no effect).

Worst market 3838531: END delta -10,779.044 c = -3,869.287 c through +1s,
-7,212.705 c thereafter to END, +302.948 c in late/missing-horizon fills.
Quantity rises 2,224.162 while average |I| falls 16.671 shares. This is an
accounting decomposition, not causal attribution to a single inventory action.

No blocking rerun. The checker still trusts stored markout fields (a coordinated
corruption passes); this review's direct reconciliation protects the current
readings. Queue state at guard pulls/re-entry is missing, and one selftest
header overstates guard coverage. Bundle these NONBLOCKING items with ONE
BINANCE-PRESSURE-GUARD-v1 experiment under the report's frozen-rule contract,
using the original ladder control and same consumed population. Do not stack
or tune the reservation guard. No promotion, new day or validation claim.
<!-- /LADDER_GUARD_REVIEW_20261121_CODEX -->

<!-- LADDER_AUDIT_REVIEW_20261121_CODEX -->
## 2026-11-21 — Review of P102: audit accepted, economic signal still unproven

[Review/evidence](reviews/automatic/20261121_ladder_audit_review/report.md),
target **6b14fbf951a96baebd885f96a93ecd10a7744bd8**. All 14,968 windows and
saved dictionary inputs reconcile; 78 independently recomputed contrasts
preserve the single live/bid-reservation LEAD (-23.138 c/state). Corrected
per-share denominators preserve its sign on four ask days and one bid day.
The feature means opposite-side exposure for asks, own-side exposure for bids.
This is not evidence for a symmetric guard or a market prediction model.

Three NONBLOCKING issues: per-share table includes censored shares in its
denominator; the checker accepts corrupted stored bin means despite a sign
reversal; the unused generation censor counter is -3,195 instead of 13.
Independent recomputation verifies the current headline despite these gaps.
Prior F1-F8 are addressed/superseded; no baseline/audit rerun required.

Proceed with ONE frozen ASK-RESERVATION-GUARD-v1 challenger on the same 19
complete markets (all 96 statuses kept), using the review's exact rule and
control/evaluation contract. Measure full feedback value, lost fills and
inventory; do not delete bad baseline fills to estimate guard profit.
No new day, fitting or validation; <=0.75 additional core-hours, one bundled
receipt. The 19/96 coverage and absence of demonstrated incremental selection
remain the largest limits.
<!-- /LADDER_AUDIT_REVIEW_20261121_CODEX -->

<!-- LADDER_REST_REVIEW_20261121_CODEX -->
## 2026-11-21 — Review qualifies P101's mechanism readings; ledger loss stands

[Combined review and independent evidence](reviews/automatic/20261121_ladder_rest_review/report.md)
at **869fa85ffc158b070e63c1b89af4cea3c82c3abf**: 19-market ledger loss
-209,557.709 c independently reconciled. Same-valid-fill edge/markouts confirm
rapid adverse movement under M50. Only 19/96 contracts have full-path coverage.

Corrections before using the diagnostics for optimization: earliest pending
cancel can take effect at submit+95 (the table uses +137); 235 saved fill rows
fall between those boundaries, positive +32,481.240 c in aggregate. Of 2,132
timestamp-group sweep fill rows, 1,744 are outside multi-level public-trade
events. Sampled-live ever-fill count 2,074 differs from future-fill count 1,702.
Early removal requests include 143 structural cases omitted from the policy-only
first-review pull count of 4. Recovery summaries include 23 direct reversals.
These do not change the aggregate P&L. Minute NEW_FILLS includes later inventory
movement; per-generation END tails are not independently removable losses.

Resume envelope/runtime fields are not fully bound (unused in this run);
the selftest's negative guard fixtures fail after the module is committed and
the pilot exists. Independent saved checks pass; isolated fixture rerun passes.
Bundle repairs with RECEIPT-LEAD-TIME-AUDIT-v1 on the same consumed population,
one combined review. No new policy/model skill or validation is claimed.
<!-- /LADDER_REST_REVIEW_20261121_CODEX -->

<!-- LADDER_PLAN_REVIEW_20261121_CODEX -->
## 2026-11-21 — Baseline design ready; collect evidence for the next change

[Plan review](reviews/automatic/20261121_ladder_plan_review/report.md) at
**e3c2b998ec6a31d8cc682f56e41abe0c74824549**: no blocking plan defect.
The single-open-gid client still needs the extension already required by
the plan. Preserve focused implementation checks before economic acceptance.
Record structural cancel subreasons and reconstructible causal states at
reviews/pulls as well as ordinary/no-fill controls, in the existing batch.

One policy can locate adverse fills, inventory loss or participation limits;
it cannot establish saved-loss or ladder/inventory causal gains. Run the
bounded baseline and use one combined receipt to choose one next comparison.
Static plan review only; no new performance, simulation or validation claim.
<!-- /LADDER_PLAN_REVIEW_20261121_CODEX -->

<!-- LADDER_POST_ANALYSIS_20261121_CODEX -->
## 2026-11-21 — Measure economics alongside participation and queue retention

[Metric contract](reviews/automatic/20261121_ladder_post_analysis/metrics.md),
prepared at **cf4eee757747d9a6e54148e02aa5dfb00ea051c8**. The USER requests
post-analysis for optimization. Separate execution edge, subsequent movement
and inventory exposure; report tail contributions alongside no-fills, actual
shares and quoting time. A lower loss from trading almost nothing is not
demonstrated selection skill. Longer markouts use the existing market path
with coverage, and minute equity increments must not double-count fills.

Queue age and cancel timelines describe mechanisms, not counterfactual P&L.
Saved-loss, ladder and inventory benefits need a later declared comparison.
This is a measurement specification for the existing single experiment, not
a new result or additional experiment. Keep one combined development review.
<!-- /LADDER_POST_ANALYSIS_20261121_CODEX -->

<!-- DEFAULT_POST_LADDER_20261121_CODEX -->
## 2026-11-21 — Queue age requires persistent individual ladder orders

[Current ladder plan](reviews/automatic/20261121_default_post_ladder/plan.md),
prepared at **60f43033fc4f54a8d3be77a18ea4b1bafbd5a7d8**. The USER wants
multiple levels and rejects 50 shares per level. One two-level/100-share
ladder per side shares cap200 and inventory trigger100/recovery50. Pre-posting
can accumulate queue age before a price becomes best; it does not place us
ahead of existing orders or establish profitable queue advantage.

The matching engine has an order list and price/time priority, while the
client's open[side], status, reserve and action guards assume one gid per
side. A reliable ladder needs per-gid lifecycle and aggregate reservations;
one notice must not close another level, and one public trade's quantity
must not fill each level independently. Keep pending slots/prices reserved.

Hard caps do not require pulling already-reserved legal exposure. The soft
inventory trigger and inherited distance/book/crossing requests are declared
policy choices. Their queue/opportunity cost must be reported, not described
as proven danger signals. No best-change-driven ladder rebuild or model-score
cancel is introduced. Planning only; no new execution or result claimed.
<!-- /DEFAULT_POST_LADDER_20261121_CODEX -->

<!-- DEFAULT_POST_FULL_MARKET_20261121_CODEX -->
## 2026-11-21 — Simplified primary experiment: inventory-managed large orders

[The consolidated current plan](reviews/automatic/20261121_default_post_full_market/plan.md)
supersedes the earlier default-post scenario matrices. The USER wants one
large-order strategy with inventory management, measured through each market
rather than stopped after a minute. Use Qmax100/cap100 and the already
specified inventory sizing/restriction mechanism; no additional policy sweep.

Start from the registry market opening, not an old sampled order timestamp.
Preserve continuous queue/inventory/pending state across minutes. The current
supported tape ends at opening+298s; report the omitted last two seconds and
remaining marked inventory. This is not settlement P&L or automatic flattening.
Deduplicate markets and report coverage/statuses. One-strategy observations
can reveal losses and mechanisms but cannot prove a causal inventory-policy
or large-versus-small advantage without a later targeted counterfactual.
Keep necessary correctness checks, defer minor cleanup, and deliver one
combined result review. This is planning only; no new result is claimed.
<!-- /DEFAULT_POST_FULL_MARKET_20261121_CODEX -->

<!-- DEFAULT_POST_INVENTORY_20261121_CODEX -->
## 2026-11-21 — A larger cap permits size; it does not manage inventory economically

[Inventory addendum](reviews/automatic/20261121_default_post_inventory/addendum.md)
to the duration/size experiment. At source a4c0d288, new bids require
I+B+q<=C and asks require -I+A+q<=C. Unacknowledged fills/removals remain
reserved. Fixed-size posting rejects the whole order when room is smaller;
silently clipping it would change the default baseline.

Separate fixed-size Q100, room-clipped Qmax100, and an inventory-aware
Qmax100 rule at the same cap100. The frozen diagnostic rule uses smaller
new risk-increasing orders and a 50-share soft trigger with recovery at 25;
it selectively cancels the risk-increasing side at that trigger while
preserving other resting orders. Its thresholds are not fitted or optimal.
It can sacrifice profitable fills or overshoot zero, so compare full replay
value, exposure, participation and queue effects. No economic benefit is
claimed before the common-world run. Bundle the comparison with the planned
duration/size round; no new dates, larger budget or separate repair review.
<!-- /DEFAULT_POST_INVENTORY_20261121_CODEX -->

<!-- DEFAULT_POST_DURATION_SIZE_20261121_CODEX -->
## 2026-11-21 — Five-second/30-share evidence does not resolve longer queue value

[Superseding USER-directed plan](reviews/automatic/20261121_default_post_duration_size/plan_v2.md).
Planning evidence at **e9e710fd606d96b8ce45f92a219bb4efcc9fac37**:
pf_branch_engine binds END=5000 and global SIZE/CAP in executed order and
reservation logic; pf_r2_labels.world_bind extracts a five-second tape.
The endpoint-aware queue-place path builder can supply a longer path subject
to expiry and coverage checks, but the client/identity/feature configuration
must also change consistently. A report-only horizon change is insufficient.

A larger order can retain the priority of its unfilled remainder through
multiple fills; it does not jump the queue. More filled shares or larger
gross dollars alone do not establish a queue or efficiency benefit. Compare
sizes at a common cap, report cap constraints separately, and preserve no-fill
and right-censored orders. Historical replay remains conditional on external
flow not reacting to our extra displayed quantity.

Measure 60-second continuous default-post scenarios at sizes 30/50/100 plus
legacy size/cap controls before fitting a new guard. Common observation marks
are not forced cancellation times, and filled inventory is not liquidated
for free. Model/guard labels must subsequently match the actual exposure
policy and units. No new result or larger-size advantage is claimed.
<!-- /DEFAULT_POST_DURATION_SIZE_20261121_CODEX -->

<!-- DEFAULT_POST_PLAN_20261121_CODEX -->
## 2026-11-21 — Diagnose a default-post policy before expanding PI0 coverage

[USER-directed development plan](reviews/automatic/20261121_default_post_plan/plan.md)
at source HEAD **8a990d5f2c87de732206aef70eae78cb8a02257a**.
No new result. The default-post experiment must use a jointly replenishing
two-sided branch: prior KEEP_INITIAL/KEEP_SELECTED extensions of one order
and NO_QUOTE/N0 do not establish that policy's behavior. The existing
pf_branch_engine.POST_KEEP supplies the baseline action rule; retain engine
constraints, queue priority, notices and structural pulls.

Measure ordinary gains and tail losses on all opportunities, then identify
danger using information received before an actionable intervention. A
cancel cannot reverse prior fills; post-fill inventory movement is not
automatically a cancellation-model error. Local avoided-loss accounting
excludes fills before the cancel effect and must not be summed as full-policy
P&L. Check actual re-entry/queue/inventory consequences by branch replay.

The USER supersedes the broader-coverage priority with this bounded diagnostic
and at most one supported small protection test. More samples alone will not
resolve a wrong decision population or demonstrate selective protection.
Keep the stopped coverage work as provenance; no silent resume, new dates,
large model search, fixed timer or untouched validation. One combined review.
<!-- /DEFAULT_POST_PLAN_20261121_CODEX -->

<!-- MOVEMENT_SHRINK_REVIEW_20261121_CODEX -->
## 2026-11-21 — Scalar correction is reliable as an experiment, not an economic improvement

Target **530eac3b230659f1d90c630aac9ecd0f80f139e5**.
[Review](reviews/automatic/20261121_530eac3b/report.md) and
[proposed coverage build](reviews/automatic/20261121_530eac3b/next_priority.md).
No BLOCKING finding. Saved fit/rows/aggregates and all draws reproduce;
15 falsifiers and both synthetic suites pass. All four lambda values are 1:
the fitted candidate equals the pooled-prior control. Its two entries do
not fill; its six reviews select one loss and five zeros. Local J=0 and
-0.195936 c/opportunity; no promotion. Preserve INCONCLUSIVE as declared;
it does not authorize another coefficient search or untouched-day testing.

P99's "only reduces posting / keeping" needs the action-set qualification:
the review rule removes all 35 old KEEP decisions and adds six new ones.
The pooled none baseline beats the tested retention rules, but bid hold-all
is +0.995 c at review (+1.464 c at entry) on Oct 27. Neither that side result
nor two days of changing bias proves a new policy or a persistent regime.
The value mapping reconciles; selected-state forecast usefulness is open.

Prior review items 1-4 are closed for this experiment. Remaining NONBLOCKING
reuse item: every saved decision-context field should bind to its source
(changing eval_rows.mid can pass A-J; the real complete rows were separately
reproduced byte for byte). Bundle it with subsequent data work, not a rerun.

ONE next priority is broader neutral-exposure labels on already-consumed
Oct 24-25, Oct 31, Nov 1-3 under the same frozen policy and target. A concrete
eight-core-hour ceiling / fixed-pilot / no-fit proposal is ready. It needs
the USER's go to expand beyond the approved one-hour saved-data experiment;
no new build is authorized by this review. No target change or fresh-day
validation is proposed. Stop tuning this scalar candidate; conditional
longer retention remains a research aim, and stopping the whole research
line is a separate USER choice.
<!-- /MOVEMENT_SHRINK_REVIEW_20261121_CODEX -->

<!-- MOVEMENT_AUDIT_REVIEW_20261121_CODEX -->
## 2026-11-21 — Movement audit verified; concentration is a warning, not a calibration test

Target **f311caaef6ea50b8a7df7ebd6c74a3cf22f39dc1**.
[Review and concrete next candidate](reviews/automatic/20261121_f311caae/report.md).
No BLOCKING finding. Complete membership, all 3,083 eligible stage identities,
2,770 stage-counted fills and ten CSVs reproduce. Prior findings are closed.
Admitted entry V optimism is +11.099 c, primarily movement +11.981 c; the
conditional movement error on neutral fills is +38.57 c versus +3.11 c on
the differently selected forced overlap. The mapping is arithmetically sound.

P98's frozen representation_or_data_needed flag is reproduced and retained.
Its top-five-world threshold (.591 observed versus .5) does not empirically
reject a chronological calibration candidate. All four day/side errors are
positive; marginal strata and the t=0-only reference do not isolate selection,
queue or horizon effects. No model or longer-retention success is established.

NONBLOCKING batch: qualify that inference; validate reported aggregates as
well as counts (three changed aggregate cells can pass A-I; actual cells
independently reproduced); show the weighted 4,429.48-share denominator
beside the unweighted 2,014.73; retain exact prior partition/reference-record
bindings if reused. All current bytes and those bindings check out. Final
saved logs total .282478 core-hours, below the one-hour bound; the receipt's
.275 is an earlier closeout snapshot. No repair-only round is needed.

ONE next priority: PI0-MOVEMENT-SHRINK-v1, a frozen scalar mixture challenger
on the existing admitted neutral-hold targets. Fit Oct 26, measure Oct 27;
four side/head groups, no tail trimming, no teacher refit or new horizon.
Keep P and E[q], separate forecast quality from positive local POST/KEEP
exposure value, and use fixed original/pooled/zero and 500 matched controls.
One aggregate core-hour, no additional USER decision. This is adaptive
consumed-day development; more dates or independent validation needs the USER.
<!-- /MOVEMENT_AUDIT_REVIEW_20261121_CODEX -->

<!-- PI0_ADMISSION_REVIEW_20261121_CODEX -->
## 2026-11-21 — Voluntary-admission comparison verified; movement bias localized

Target **6c2a992d8fc0e3e52b073c694687e674aa562f34**.
[Review and complete next measurement](reviews/automatic/20261121_6c2a992d/report.md).
No BLOCKING finding. 329/329 selected generations and 896 model vectors
reproduce. Prior MSE/mask corrections and immutable pilot accepted. New
independent arithmetic: entry V bias +11.099 c = edge/quantity -0.882 c +
movement +11.981 c; movement bias = probability +0.310 c + conditional head
+11.671 c. Movement MSE still improves on zero movement, so this does not
justify removing the term. The mapping itself reconciles.

Longer selected-gid exposure loses on both consumed days; P has useful Brier
performance but underpredicts fill probability (.230 versus .303). First-review
pulls have no demonstrated selection advantage. Weighted top-five absolute
exposure mass is .520 (the receipt's unweighted .37 is correct for its metric).
Generations are related within worlds; no interval or validation inference.

NONBLOCKING batch: bn_age identifies bookTicker updates, not trades; update
the label and do not attribute churn to arrival alone. qm is quantity-weighted
decision-to-END movement, not exclusively post-fill movement. Keep unconditional
and fill-conditional units distinct. Add weighted/world concentration. Bind
row weights/cells to manifest values when reusing the checker; all current
rows were independently verified exact, so no rebuild is needed.

ONE next priority: PI0-MOVEMENT-CALIBRATION-AUDIT-v1 on these saved cohorts,
with exact moment decompositions and predeclared timing/queue strata. No fit,
new branches/dates or longer END; one core-hour, no additional USER approval.
The full contract defines the tests, clock conventions, no-fill denominators
and decision map. Conditional longer retention remains untested and open.
<!-- /PI0_ADMISSION_REVIEW_20261121_CODEX -->

<!-- ENTRY_RETENTION_REVIEW_20261121_CODEX -->
## 2026-11-21 — Mean-target diagnosis needs correction; artifacts are reusable

Target **a44f7dd807f7d8cf88d8967801652ef26ca93ad8**.
[Ranked findings, evidence and next-round contract](reviews/automatic/20261121_a44f7dd8/report.md).
All saved stages/targets and 2,191 forecast vectors reproduce. First-pull
reconciliation holds on 714 forks. Falsifier v2 and pilot restoration verified;
five review jobs, 45.82 s, peak 397 MiB, no fit/real tape experiment.

P1 BLOCKING for the broad forecast inference, not data reuse: MAE targets the
median. A true -30 c mean for a 30%-chance -100 c payoff has MAE 42 versus
zero's 30, but better MSE (2,100 versus 3,000). The current gate falsely fails
that exact mean. Actual entry MSE(V) is 4,690 versus zero 4,785 / mechanical
4,985; first-review MSE 4,795 versus zero 4,569, with -7.09 c bias. Correct
the reading in band; keep MAE secondary. No new fit/relabel to correct it.
P2 NONBLOCKING: 721 transition rows include four invalid-stage combinations;
the both-modeled count is 717, with 34 flips. P2 NONBLOCKING: market_flow and
fair groups contain clock-driven bnd_age / sens, so changed groups do not
identify new danger. P2 NONBLOCKING: 713/756 forced posts are rejected by
PI0; null non-passes under degenerate/thin controls are not proof of no skill.
P3 NONBLOCKING: restored pilot matches committed values and pre-rest CPU
logs; prevent future overwrites when reusing the script.

ONE next priority: PI0-ADMISSION-EXPOSURE-v1, on actual PI0 admissions from
accepted consumed Oct26-27 traces. Exact hash-ranked sample of 329 out of
689 POST generations, weighted by inverse inclusion, matched PI0 versus
selected-gid retention, original END/inventory/context preserved. Include the
existing exposure-by-shadow-admission table, corrected metrics and all fixes
in one round. One core-hour, existing slots, no fit/new dates. No additional
USER approval and no separate repair review; broader scope needs a decision.
<!-- /ENTRY_RETENTION_REVIEW_20261121_CODEX -->

<!-- ENTRY_EXPOSURE_REVIEW_20261121_CODEX -->
## 2026-11-21 — Exposure loss verified; selective retention remains untested

Target **73f6cfa6f8fd0d1fcb9283e8c7610f43b3b796d7**.
[Ranked checklist and complete next-round contract](reviews/automatic/20261121_73f6cfa6/report.md).
No BLOCKING finding for the narrower comparison: 768 manifest forks, 756 ok,
2,268 arm ledgers and every summary reproduce. Logged-override v2 and NaN
checker v3 are accepted; all 13 falsifiers pass. Independent successful checks
64.44 s, peak 357 MiB; no fit, label build or real-tape replay.

P1 NONBLOCKING: mandatory neutral posts plus overriding every later initial-gid
PULL identify the whole retention-policy effect, not necessity of the first
early cancel or deterioration after an order the model wanted to enter.
P1 NONBLOCKING: PI0 already keeps nonnegative predicted neutral value through
the original END; a new conditional-retention label needs a demonstrated
forecast/target distinction. P2 NONBLOCKING: the row checker accepts a wrong
END; every actual END/settings/mark/callback denominator was independently
verified, so no rebuild. P2 NONBLOCKING: probe calls inflate override counters;
actual logged counts are correct and do not change decisions/values.
P3 NONBLOCKING: stored fill `edge` is END value, not fill-time execution edge.
Fold these into the next measurement where reused, no repair-only cycle.

ONE next priority: ENTRY-RETENTION-DISCRIMINATION-v1. Exact same consumed
768-fork population, saved neutral KEEP outcomes, short POST_PI0 prefixes,
shadow admission and target-matched fill/quantity/movement/value errors at
entry / first review / first pull. Full 107 inputs, statuses and matched
controls; one core-hour, existing slots, no fit/new dates/full continuation.
No additional USER approval. Longer resting conditionally remains compatible
with fast risk updates; this unconditional KEEP result does not reject it.
<!-- /ENTRY_EXPOSURE_REVIEW_20261121_CODEX -->

<!-- ENTRY_AUDIT_REVIEW_20261121_CODEX -->
## 2026-11-21 — Entry-target audit: valid accounting; continuation exposure unresolved

Target **37300cc93c47900e11eb1806eefb4c6febce2ccb**.
[Ranked findings and complete next-round contract](reviews/automatic/20261121_37300cc9/report.md).
No BLOCKING finding for the accounting readings. All 24,416 POST rows and
24,256 ok decompositions reconcile with source fills; all summaries and the
separate 760 reached rows reproduce. Four bounded review jobs: 79.29 seconds,
peak 456 MiB, no fit/label build/tape replay. Writer amendment accepted.

P1 NONBLOCKING: the rare-execution predicate does not identify why fills are
rare. Policy PULL is logged within 100 ms of the forced post in 91.87% of
weighted evaluation rows. This makes initial exposure a useful next test,
but does not prove longer resting would improve value. P2 NONBLOCKING: the
aggregate absolute-mass cancellation flag is not a rowwise offset measure;
independent within-row offsets consume about 6.1% of initial absolute value
on eval and 29.5% on train. P2 NONBLOCKING: checker B accepts compensating
component corruptions; the review independently recomputed every saved
component and source membership, so existing artifacts need no rebuild.
P3 NONBLOCKING: cost formatter misses nested logs (final recursive total
0.03277 core-hours, still below ceiling); top-5 abs(Y) uses unweighted rows.
Bundle these follow-ups when the affected code/report is next used.

ONE next priority: ENTRY-EXPOSURE-v1, a frozen consumed-Oct24-27 comparison
of WAIT_PI0, POST_PI0 and POST_KEEP_INITIAL at neutral original-time forks.
Keep structural safety, all timing, common END and the other/later decisions.
Test additional fills AND their value, with exact baseline reproduction and
synthetic harmful-fill controls. Up to 384 worlds / 768 side forks, two
aggregate core-hours, existing slots, no fit. No additional USER approval;
more label dates, untouched access or expanded scope/resources need USER.
Fill probability plus conditional value remains a legitimate later model,
but 344 initial-filled training rows are thin and its initial-value product
would omit the current paired target's continuation/opportunity-cost terms.
<!-- /ENTRY_AUDIT_REVIEW_20261121_CODEX -->

<!-- R4E_REVIEW_20261121_CODEX -->
## 2026-11-21 — R4E review: reliable negative entry result, target audit next

Target **141e820e4b736c6a8c4f27b0a0dbf53789e95e89**.
[Ranked findings and complete next-round contract](reviews/automatic/20261121_141e820e/report.md).
No BLOCKING finding for the main readings. All 12,088 POST predictions and
tables/controls reproduce; all 1,520 episode ledgers and 760 reached pairs
check, with 1,140 exact R3 control comparisons. Amendments accepted; five
successful bounded review jobs took 102.49 s, peak 349 MiB, no fits/tape runs.

P1 NONBLOCKING for measurement: SMOOTH's selected POST mean is negative in
all four day/side cells; it trails PI0 on both days despite fewer generations.
This remains an entry-selection failure; reduced activity is not proven
timing skill. P2 NONBLOCKING: Y measures POST now minus WAIT one tick, then
PI0 in both branches, including future generations and both sides. Its
near-zero labels do not by themselves show that market information is weak.
The churn table still needs policy-specific score names: paired A at SMOOTH /
ENTRY_ONLY entry, PI0 V_retain at review, PI0 V_post at PI0 entry. The control
column uses mandatory anchors, unlike the all-sampled POST group.
P3 NONBLOCKING: episode check F accepts a rehashed wrong END field; this
review checked actual END/settings/common marks/fill bounds on every trace
and they are correct. Strengthen that checker only when reused; no rerun.

ONE next priority: ENTRY-TARGET-AUDIT-v1, a frozen streaming accounting audit
of existing Oct24-27 POST traces and separately the 760 reached pairs. Explain
zeros and decompose Y into initial-generation and subsequent/cross-side value,
without changing the target or selecting filled-only rows. One combined
measured receipt, one core-hour ceiling, no new fit/labels/tape. No extra USER
approval; more label dates or protected/untouched validation need the USER.
Stop tuning/promoting the current direct entry regressors pending this audit;
this is not a conclusion that all entry models or market making cannot work.
<!-- /R4E_REVIEW_20261121_CODEX -->

<!-- R3_REVIEW_20261121_CODEX -->
## 2026-11-21 — R3 review: valid negative measurement, entry model fails

Target **76be496029ae3180b266bc94a6f8a2b16bf257ff**.
[Ranked combined findings, independent evidence and next candidate](reviews/automatic/20261121_76be4960/report.md).
No blocker to the main readings. All 18,132 evaluation predictions, tables,
matched controls and 380-world replay summaries reproduced. Twelve model
hashes, 81 source hashes, 219 input files and 411 output hashes match. G2's
final-tick correction is legitimate; known-bad callback/binding/cap records
still fail. Prior coverage, meaningful-nonzero and mutation-identity items closed.

P1 NONBLOCKING for measurement: entry MSE/zero is 1.001–1.068 across all four
day/side cells and local POST value is negative in all four. P2 NONBLOCKING:
POST-minus-WAIT and KEEP-minus-PULL scores are different estimands; a 100 ms
sign change is not proof of a temporal forecast reversal. Reached and neutral
populations are differently sampled; their error comparison does not isolate
state shift. High-generation training evidence is thin. P2 NONBLOCKING:
replay stores reconciliation flags/hashes but omits raw ledgers and reached-arm
audit counters; retain these on the next run, without rebuilding old labels.
P3 NONBLOCKING: pooled calibration row-count-weights already weighted means;
pool by weight totals or retain day/side tables. Current per-cell gates unaffected.

ONE next priority: ADV2-ENTRY-SMOOTH-v1, two POST heads (min leaf 1000,
50 rounds; remaining parameters/targets/inputs/weights unchanged), PI0 live
retention, compared with old ENTRY_ONLY on existing consumed-day labels and
the same bounded replay worlds. Full specification in the report; no extra
USER approval, no protected dates, no target change or sweep. Bundle cheap
corrections with the measurement, not another cleanup-only loop.
<!-- /R3_REVIEW_20261121_CODEX -->

<!-- R2F_REVIEW_20261121_CODEX -->
## 2026-11-21 — R2-F independent review: accepted; move to the fixed candidate

Target **f68fd805ca6ba52c411b7d570aaa791f10d17feb**.
[Ranked findings, complete evidence and next experiment](reviews/automatic/20261121_f68fd805/report.md).
No blocking finding. All 96 parts, 18,251 executed pairs (18,249 ok), labels,
cash/quantity/END values, callback counts, accepted hash and source/input
identities checked. The two feature exclusions and all 71 zero-callback arms
are legitimate. Prior status/END and final-tick issues closed. Saved 288-pilot
payload parity independently reproduced; no need to rebuild data.

P2 NONBLOCKING: pooled counts overstate information per model. Bid/ask KEEP has
48/42 nonzero originals on Oct24, 42/40 on Oct25; only 36 pi0 KEEP rows across
both days. Use side/action and reached-state support, never treat teacher
support as candidate calibration. P3 NONBLOCKING: exact Y!=0 counts include
four 1.4e-14..4.6e-13 c residues (r2f_checks.py:170–175); 539 labels exceed the
existing 1e-6 c accounting tolerance. Preserve raw targets and exact readings;
do not count residues toward meaningful-event support. P3 NONBLOCKING:
r2f_checks.py:151–155 consumes suite summary text; this review verifies all
113 mutant record identities/hashes, covering the current receipt. Reuse that
check in the next combined round; no extra mutation campaign just for cleanup.

ONE priority: train the declared four-head ADV2-RICH direct regressor and
FAIR/MECH controls on full Oct24–25; sampled consumed Oct26–27 prediction test,
plus bounded own-state R4 diagnostic. Exact design and limits are in the report.
Keep zeros/tails, weights, teacher, target, pinned 200-round parameters and sign
controller. Measure local selection versus fixed baselines separately from
actual replay value, churn, coverage and inventory. No full R4 qualification,
untouched-day use or model search in this round. One combined delivery, no
intermediate approval; additional USER approval not required.
<!-- /R2F_REVIEW_20261121_CODEX -->

<!-- R2E_REVIEW_20261120_CODEX -->
## 2026-11-20 — R2-E combined review: pilot accepted; production round authorized

Target **714ce75978ab8dfec29c1fc41fd0dd800b982ad8**.
[Complete ranked checklist, reproductions and next priority](reviews/automatic/20261120_714ce759/report.md).
All 288 saved labels and A/B identities independently reconcile; B1 provenance
and prior B2 four-corruption refusals hold. No demonstrated saved-label defect.

P2 BLOCKING only for unprotected production acceptance: sample validator
:545–548 skips pair checks for feature_unavailable/pair_not_ok; copied real
rows with a false reconciliation hidden by status are admitted. :446–448 does
not enforce effective END; changing 5000 to 4000 is admitted. Tighten or use a
verified all-record acceptance audit, including common marks. Actual pilot is
all ok and independently passes those checks. No need to rerun accepted data.

P2 NONBLOCKING for pilot: :464 requires a positive teacher-call count even when
no callback remains. Actual engine/wrapper synthetic k=99 bid KEEP/PULL has
zero callbacks, zero binding failures and Y=+5 c. Handle this boundary in the
production round; no dropped/replaced draws. Eligible pilot pools contain 116
bid KEEP rows at 4950 ms, none selected here.

P3 NONBLOCKING corrections: nonzero-original union is 10 (not 11); 21 fill
paths differ, nine with equal value; coverage horizon_ms is elapsed time;
pair/world cost coefficients are collinear, though the same-ratio 27-hour
projection holds. Mutation summary lacks index/name uniqueness enforcement;
this review independently verified all 135 v1/v2 records, so current counts hold.

ONE next priority: same full sample/weights, bundled acceptance and boundary
handling, optional every-35 continuation audit and hash-bound day cache, exact
288-pilot economic/decision parity, then direct production and one receipt.
No intermediate review or extra USER approval; teacher/target unchanged,
four development slots, existing resource bounds and 40 core-hour planning
ceiling. No candidate fit or untouched-day run yet. Sparse Y is a measurement
of target variation, not proof of prediction skill or profitability.
<!-- /R2E_REVIEW_20261120_CODEX -->

<!-- R2D_BUNDLED_ROUND_20261120_CODEX -->
## 2026-11-20 — Consolidated closure round requested by USER

[Single B1–B7 development package](reviews/automatic/20261120_r2d_bundled_round/plan.md)
consolidates review 4393ad19 of f96c38d01a7f27ed4fd39ddf2ddadeecf162b84b.
All known issues are in scope together: provenance, record admission/finalize,
stop history, live multi-day references/census guards, CLI completion, bounded
test execution and representative sampled-label integration. No new defect or
closed-finding regression is asserted by this planning update.

One freeze plus one bounded distributed result receipt closes the round;
no review between individual repairs and the <=288-pair integration. Require
measured economic variation, population/weight/context coverage and runtime,
with existing corruption/source/binding controls. Candidate fitting and the
remaining production sample stay after this combined review. Frozen teacher,
paired target, sampling/weight contract and reliability classifications remain
as in 4393ad19. Development owns fixes; review-owned documentation only here.
<!-- /R2D_BUNDLED_ROUND_20261120_CODEX -->

<!-- R2D_REVIEW_20261120_CODEX -->
## 2026-11-20 R2-D review: saved labels valid; two production-acceptance blockers

Target **f96c38d01a7f27ed4fd39ddf2ddadeecf162b84b**.
[Report and next priority](reviews/automatic/20261120_f96c38d0/report.md).
P1 BLOCKING: labels :239-242,359-363,379-399,446-449 record but do not enforce
new orchestration hashes; label-day market-feature/clock/metadata input identity
is missing. A synthetic stale-source manifest resumes as PAIRS_DONE and exports.
P1 BLOCKING: labels :430-434,446-463 admit records by manifest/key only and trust
saved flags. Temporary Y+1, wrong fork, reconciliation=false and binding_bad=1
all export; undisposed stop also does not block finalization. Intact positive
control exports; actual 128 records independently reconcile. Add common strict
preflight/admission/publication checks with persisted-corruption falsifiers.

Prior arm-binding P1 CLOSED in per-arm factory and roll-in. Prior diagnostic P3
CLOSED by coherent denominators and separate all-row means. Prior stop P2 PARTLY
closed: content/plan identity and HELD correct; runner :94-98,207-234 watchdog
can erase an unarchived stop before archive_stops. NONBLOCKING for delivered data.
Resource D remains FAIL; labels :341-357 retains world.depth into next-day load
(synthetic weak-reference proof), census lacks a watchdog/checkpoint. Fix with
isolated processes and guards; CLI :472 also needs the declared correction.

All 129,868 candidate rows, exact selection, 128 persisted pairs and A/B identity
checked. Four nonzero labels represent two originals, not four independent
opportunities; selected coverage is eight worlds and one market/day near 00:00.
No forward signal or profit claim. Six bounded successes, 181.38 s / 396 MiB;
no real-data generation or fit. ONE next priority: repaired production launch
gate plus frozen r2_label_sample_v2 (hour-stratified <=18,432 weighted pairs,
first <=288 distributed pairs for review), unchanged teacher/target. No new USER
approval. The report fixes inclusion weights and resource/acceptance requirements.
<!-- /R2D_REVIEW_20261120_CODEX -->

<!-- R2C_REVIEW_20261120_CODEX -->
## 2026-11-20 R2-C review: valid teacher artifacts, paired callback binding blocks labels

Target **4584a3c2696625d27cf87f193a6260997348f85e**.
[Full report](reviews/automatic/20261120_4584a3c2/report.md).
P1 BLOCKING for direct paired-label production: teacher :389-390,398,425-428
uses its stored branch; engine pair :449-462 copies branches without rebinding
that callback. Synthetic actual-interface spy: 98/397 disagreements, versus
0/198 on the positive bound single-branch run. The saved teacher rollout is
correctly bound; frozen models/data remain accepted. Resolve in the new paired
adapter outside the frozen source closure, with arm-order and stale-bind controls.

P2 NONBLOCKING: runner :169-177 dispositions identify status files by basename,
so a new STOP_HARD_RSS in an already-cleared filename inherits approval. The
reproduction changes the bytes and still gets no undisposed event. Bind the
clearance to plan/event/hash; carry exact stopped-run dispositions until fixed.
P3 NONBLOCKING: teacher :495,501,504-510 value means use coherent numerators and
all-row denominators (5,981 incoherent rows). Publish coherent weight and correct
conditional means plus separate all-row realized means; preserve frozen models.

Independent checks verify all 96 training hashes, 16 models and 76 source files;
219,999 sampled extraction rows match exactly; every conditional label/weight
subset and whole-original weight sum passes. Saved rollout aggregates and
per-world reconstructed log identities reconcile. 137,738 short-horizon rows
recomputed from models match the saved diagnostics. No forward skill claim.
Prior finalizer preflight/watchdog findings closed; resource history partially
closed with the new event-identity gap. Nine v1/v2 snapshot files now byte-equal.
ONE next priority: arm-bound R2-D label adapter and bounded Oct24-25 gate under
frozen pi0_50_v1, then review before full paired labels. No refit or new user
permission needed. Tests: eight bounded successes / 82.17 s / peak 1,068 MiB;
synthetic fits only, no real-data fit, tape experiment, untouched data or push.
<!-- /R2C_REVIEW_20261120_CODEX -->

<!-- R2B_REVIEW_20261120_CODEX -->
## 2026-11-20 R2-B review: full teacher data accepted; no new blocker to fitting

Target **294fd172d7712bdfeb4c776a33ba63eaf1b7fc0a**.
[Report / teacher fit contract](reviews/automatic/20261120_294fd172/report.md),
[metadata](reviews/automatic/20261120_294fd172/metadata.json),
[sample](reviews/automatic/20261120_294fd172/sample.json),
[log fix](reviews/automatic/20261120_294fd172/logs.json).
Sharded modulo ownership and market-subset inputs preserve partition values;
gate3 actual bytes match gate2A. All 477 record/parquet hashes, exact 30,466
original population and aggregate readings match; fixed 20-part sample passes
labels/clocks/107-input schema/weights/support/audit keys with falsifiers.
Saved full day: 25,463,127 rows, 5,384,015 sampled ok, 60,176 weight groups,
191,620 audits, zero failures/not-evaluable, 83 retries. v1's sole failed log was
its own unfinished acceptance output. v2 leaves data predicates 1-5 unchanged;
17 build logs, 11 cases and 9/9 log mutants independently verified.

Two previous P2s remain NONBLOCKING for this next step: runner :183,253-258
can lose a resource latch; standalone finalize :232-240 lacks source preflight.
Their external workarounds held: no breached part/stop in this build, all shard
limits checked, saved preflight actual sources equal the pinned producing plan.
Prepared runner v3 is not in the target and remains unreviewed.

All 28 coarse cells pass the original floors, but support is not model skill:
minimum nonzero-original count 39; 62/559 finer diagnostic cells below 200
originals and 88/559 below 20 nonzero originals. Retain category/range/coherence
checks and WAIT/KEEP fallbacks; do not select new fine-cell thresholds after
reading these counts. Existing gross target, J architecture and timing unchanged.
ONE next priority: supported pi0-50 fit/freeze on Oct23 with declared weight
plumbing and bounded causal-policy receipt, before candidate paired labels.
Six bounded successful checks, 83.47 s / 737 MiB peak; no fit or untouched-day
access. Old v1 CSV byte-equality claim lacks two retained snapshots; current
seven support/part CSV views match the frozen JSONs exactly. No rebuild required.
<!-- /R2B_REVIEW_20261120_CODEX -->

<!-- R2_LAUNCH_REVIEW_20261120_CODEX -->
## 2026-11-20 R2-A launch review: prior three issues closed; no blocking finding

Target **c8d8fc8d52faeacb9413b33a679f99de451b3624**.
[Review / full-day acceptance contract](reviews/automatic/20261120_c8d8fc8d/report.md),
[artifacts](reviews/automatic/20261120_c8d8fc8d/artifacts.json),
[controls](reviews/automatic/20261120_c8d8fc8d/controls.json).
Gate2 receipt supported: frozen Oct23 slice 256 originals / 213,349 rows /
44,959 sampled ok / 508 weight groups / 1,598 audits, all failure components zero,
two retries; A and resumed B match and preserve r2av3 parts byte for byte.
Records-only finalization/sentinels, client-visibility perturbation without past
re-execution, and multiplicity guards close 4cd7b45f's three findings. Independent
former leak fixture catches absent/live direct hidden reads, delivered controls
fire; label/clock/weight/support algebra and audit identities reconcile.

P2 NONBLOCKING: runner :169-174 discards previous resource latch; finalize
:243-248 ignores old part breaches when choosing COMPLETE. Copied saved run with
901-second part and STOP_RESOURCE becomes PARTS_DONE/COMPLETE, still breaches=[0].
P2 NONBLOCKING with pinned finalization: :222-230 does not assert actual source
hashes equal the plan before support_merge; different-source wrapper finalizes.
No numerical error demonstrated on current gate. Explicit acceptance checks for
all historical breaches and finalizer source identity prevent silent promotion;
fix these operational gaps next round without discarding otherwise valid data.
Watchdog lifetime excludes initial loading/finalization; VmHWM/launcher peaks
still include them. No prior sourcefinding remains a launch blocker.

ONE next priority: full Oct23 data/support acceptance before pi0-50 fitting.
Records may stay in data/ with a committed hash manifest. Optional prospective
/256 audit needs a new version/frozen plan and unchanged components, weights and
100% sampled-ok per-fill checks. Continue an already-started /64 plan; do not mix.
Both pinned selftests pass; four codex checks 141.22 s / 398 MiB peak. Consumed
teacher day only; no predictive-skill, economic or untouched-validation claim.
<!-- /R2_LAUNCH_REVIEW_20261120_CODEX -->

<!-- R2AV2_REVIEW_20261120_CODEX -->
## 2026-11-20 R2-A v2: saved results pass; full-day finalization and visibility gaps

Target **b565f6714ddf37216ab7061f4bf8a1f64eb08efe**.
[Full review](reviews/automatic/20261120_b565f671/report.md),
[artifact evidence](reviews/automatic/20261120_b565f671/artifacts.json),
[synthetic cases](reviews/automatic/20261120_b565f671/synthetic.json).
Saved Oct23: 256 originals / 213,349 rows / 44,959 sampled ok / 508 weight groups.
All columns/dtypes equal v3 except 289 joint POST refusal flags; every original
represented without duplicate canonical keys. Nine receipt predicates and support
counts reconcile. Stored-vector rebuild, missing-source statuses, refusal flags,
16-context wording, terminal disclosure and support diagnostics fixed. R1 unchanged.

P2: the partitioned census calls read_parts after writing its receipt, loading
all parts into one frame again. Sentinel proves the route is reached. Current
slice peak 1,246 MiB does not establish a bounded full-day return; frame alone
scales to 18.55 GiB. P2: venue-clock preservation is correct for execution, but
leaves unreceived venue-past book fields unchanged in the context's engine path.
A planted direct read at venue 0 / receive 500 / decision 0 passes all causal
components, whereas changing that hidden field changes the input. This is an
instrument blind spot, not a demonstrated current source leak. P2: repeated
source pair within one partition gives 3 status rows for 2 originals but reports
EXACT; sets erase multiplicity. Saved artifacts have no such duplicate.

ONE next priority: full-day launch gate with streaming finalization, restart
contract, client-visibility control and within-partition uniqueness, using the
same frozen slice. The report freezes the prospective audit sample and resource
stops; all-day build/support assessment follows closure, before any teacher fit.
Gross zero fee/rebate convention and 58/37/100 ms engine clocks unchanged.

As-of saved Nov19 23:08:09Z / audit Nov20 00:14:01Z. Synthetic selftest passes;
46 mutation targets/log verified. Five bounded successes (77.95 s, 694 MiB peak),
one interpreter dependency failure. No full-day/tape rerun, fit or validation claim.
<!-- /R2AV2_REVIEW_20261120_CODEX -->

<!-- R2A_REVIEW_20261119_CODEX -->
## 2026-11-19 R2-A: numerical receipt supported; acceptance and scaling remain open

Target **5432f636c63c11e7e04d59be35320589b2cfcf64**.
[Report](reviews/automatic/20261119_5432f636/report.md),
[artifacts](reviews/automatic/20261119_5432f636/artifacts.json),
[cases](reviews/automatic/20261119_5432f636/synthetic.json).
Core neutral targets and saved values reconcile. All 256 originals represented,
213,349 rows / 44,959 sampled ok / 508 equal-total weight groups. Canonical v2/v3
comparison exact; labels/clocks/selection and coarse support counts reproduce.
No saved leakage, missing original or target-sign reversal demonstrated.
R1 accepted source unchanged; this is preparation evidence, not model performance.

P2 acceptance gap: causal_rows tests fresh market/known-state builders but does
not compare the actual stored 91-input vector. Four stored-input corruptions
escape; its context and leaking-builder controls fire. P2 population gap: an
original whose source pair is absent disappears without a status (synthetic
2 selected, 1 represented; all-present control 2). P2 scaling: every episode frame
stays in parts then concat/sort; proportional full-day frame size 18.55 GiB exceeds
the existing limits. Full Oct23 is 30,466 originals, not the bounded 256.
P3: joint POST flags omit engine refusal, so receipt's 312 refusals is incomplete
as an all-source claim; zero labels remain correct. P3 wording: 16 context fields,
not 14; no sampled other-side terminal state. Do not manufacture terminal rows.

ONE next priority: R2-A superseding acceptance/partition closure on the same 256,
no full day or fit yet. Complete support diagnostics and keep 200/20 floors.
Then full Oct23 with all statuses and unchanged sampling, bounded partitions,
per-head support and explicit fallback masks. Gross zero fee/rebate accepted;
engine latency remains modeled. Runtime estimate 33.7 core-hours, not a measured
full-day guarantee. All detailed bounds and support gates are in the report.

As-of saved 19:49:42Z / audit 20:00:05Z on Nov 19. Six bounded runs 24.59 s/783 MiB,
selftest pass; developer 25/25 mutants inspected. No new real tape or untouched day.
<!-- /R2A_REVIEW_20261119_CODEX -->

<!-- R1_PREFLIGHT_REVIEW_20261119_CODEX -->
## 2026-11-19 R1 preflight accepted: effective-state and missing-mark findings closed

Target **5a4242b4a0613523707a3c8c17507a32491de125**.
[Review](reviews/automatic/20261119_5a4242b4/report.md),
[evidence](reviews/automatic/20261119_5a4242b4/synthetic.json),
[artifact audit](reviews/automatic/20261119_5a4242b4/artifacts.json).
No new finding in scope. Prior P2 closed: effective engine END/client/frame count,
supported scenario and ledger logs bound; 20 corrupt contexts refused before any
arm decision. Valid late-fill controls retain Y=10 cents on both sides and exact
direct/context/pickle results. P3 closed: None/NaN/±inf retain missing_mark; no
fabricated zero values. Previous structural-timing and hidden-fill fixes stand.

Pinned unchanged selftest passes; all8 selected mutants caught; developer56/56
log verified. Old/new saved orders, forks and histories byte-identical. Population:
256 orders /138 consumed Oct24 tapes,276 base runs,1066 valid forks,38 not-live
anchors. Saved18:26:45Z/audit18:39:29Z Nov19. These are implementation controls,
not learned timing, net P&L or forward validation.

ONE next priority: R2-A adapter/manifest + all-status first128 original Oct23
opportunities/side census and causal/per-fill fixtures, no teacher fit. Existing
sampling/features/support contract unchanged. Report insufficient support at the
bounded size; never count descendants toward the200-episode floor. R2-A itself
has not been reviewed here. Two successful bounded codex runs,14.89 s,210 MiB;
no fit, full labels, new raw tape or untouched day. Other-session changes preserved.
<!-- /R1_PREFLIGHT_REVIEW_20261119_CODEX -->

<!-- R1_CLOSURE_REVIEW_20261119_CODEX -->
## 2026-11-19 R1 closure: named fixes pass; effective engine END still unbound

Target **c70a5db491075e4e65526ed23b41b65d0618d0e0**.
[Report](reviews/automatic/20261119_c70a5db4/report.md),
[cases](reviews/automatic/20261119_c70a5db4/synthetic.json),
[audit](reviews/automatic/20261119_c70a5db4/artifacts.json).
Nine named identity disagreements refuse before either arm; direct/context/pickle
complete arms agree. Timed structural pull predicate fixed, prior P1 stays closed.
All three saved ledger artifacts are byte-identical to v2: 256 Oct24 orders /
138 tapes, 276 base runs, 1066 valid forks, 38 not-live anchors; 1380 table rows.
Saved as-of18:12:39Z, audit18:16:19Z Nov19. Implementation evidence only.

P2 residual: Engine.end controls trade processing but is absent from fingerprint
and validation (only Branch.end checked). A saved4000-ms engine with reported
END5000 is accepted; a planted4500-ms fill disappears, paired Y10->0 cents,
fingerprint unchanged. Engine.client/nf also omitted. No saved-slice effect shown.
P3 boundary: NaN END mark raises context ValueError; None yields missing_mark.
Canonicalize invalid marks and retain statuses, not silently discarded rows.

ONE next priority: finish the saved-context preflight with effective engine-state
invariants and missing-mark handling; narrow refusal/round-trip closure receipt.
R2 preparation can continue under c68a072c with original-identity metadata,
all-status first128-per-side Oct23 census, and explicit insufficient support
where its200-episode floor cannot be met by the bounded slice. No model/sampling
change; no fit before the preparation gate. Three successful bounded checks,
10 closure mutants caught and unchanged selftest pass; no raw tape/fit/new labels.
<!-- /R1_CLOSURE_REVIEW_20261119_CODEX -->

<!-- R1_V2_REVIEW_20261119_CODEX -->
## 2026-11-19 R1 v2: prior causal leak closed, saved-state identity gap reproduced

Reviewed **fefa5aca63445e7b9d328b50b6f5f35d7702a2e0** and a9303c1f against
043ca403. [Report](reviews/automatic/20261119_fefa5aca/report.md),
[evidence](reviews/automatic/20261119_fefa5aca/artifacts.json),
[cases](reviews/automatic/20261119_fefa5aca/synthetic.json).
Client structural requests now use client-known state (prior P1 fixed), including
both-side full/partial unnoticed fills. Pinned selftest passes; named clocks,
same-state continuation, END-value parity and reservation counters adopted.

Saved slice: exact 128 eligible Oct24 orders per side; 256 total, 138 tapes,
276 base runs, 1066 valid forks and 38 not-live retention anchors. Source / input /
output / decompressed history hashes verified; archived M50 values, every arm's
fill value, paired differences, common fills and request delays reconcile.
Counters / coverage agree. These stand-in policy mechanics do not establish
prediction quality or profitability; cost-free values remain gross research marks.
As-of: slice Nov19 17:49:35Z; independent artifact audit 17:56:23Z.

New P2: a saved pair state validates only tick/episode. A requested cancel50
scenario is reported while actual effect remains37; altering the state's mark
keeps its fingerprint and changes planted Y 10 -> 110 c; a state for the other
side duplicates a bid command at the same tick. The saved slice does not use
that entry point, so no saved-value impact is demonstrated. Bind the full fork
context and derive receipt metadata from the executed state before R2 labels.

ONE next priority: narrow saved-fork identity closure receipt with refusals and
valid round-trip controls. R2 preparation decisions are specified in the report
for the subsequent Oct23 probe/feature/support builder; teacher fitting follows
its correctness/coverage receipt. Five bounded checks ~7 s / 304 MiB peak; no
new raw tape, fit, labels or untouched dates. Other implementation edits preserved.
<!-- /R1_V2_REVIEW_20261119_CODEX -->

<!-- REVIEW_V2_R1_DESIGN_20261119_CODEX -->
## 2026-11-19 Review-v2 findings closed; R1 hidden-fill state leak reproduced

Target **1d72986ffa9cee8285bcef838fe2d054b16b2486**, reviewed after 92d8e52f.
[Report](reviews/automatic/20261119_1d72986f/report.md),
[evidence](reviews/automatic/20261119_1d72986f/artifacts.json),
[synthetic R1 counterexample](reviews/automatic/20261119_1d72986f/wip_design.json).
Committed screen zero/sign/amount now consistently uses episode-balanced means;
NaN/infinity refused; V3 uses absolute 1 us. Nesting, B1a, matched-control
estimands and K7 descriptions corrected. v2 numerical results and 60 prediction
groups/day unchanged; ledger/null draws byte-identical. Prior R0 closure stands.

P1 in separately captured R1 draft: Engine.advance uses actual remaining shares
to suppress the client structural request. At 100 ms, a full match at 80 ms
(noticed at 180 ms) changes client state to live/KEEP instead of cancel_pending,
although received book and acknowledged fills/inventory are unchanged. Partial
fill, no-trigger and after-notice controls distinguish the issue. The old F6's
future-venue-time perturbation misses the unreceived-event window. R1 commit
a9303c1f arrived during review with these functions unchanged; full review of
that newer result remains separate. No historical economic impact is claimed.

Accept R1 baseline cancellation ACK100 after effect/post ACK0 after activation
as assumptions, deterministic stand-ins, submission-time gating and fixed
size30/cap30. Require causal client commands, common-state continuation controls,
and an adaptive bounded ledger check beyond the degenerate old-order slice.
Cap/pending inactivity is separately counted, not model-selected WAIT. ONE next
priority: finish R1 causal execution and its gate before R2 teacher/labels.

Saved consumed Oct26/27 populations: 30242/29820 original, 29832/29338 with path;
outputs as-of Nov19 17:26:07/17:26:44 UTC; artifact audit 17:33:02 UTC. Four
bounded codex checks ~42 s, 719 MiB peak; synthetic only plus saved artifacts.
No fit, new raw tape or untouched day. Review-only work; other edits preserved.
<!-- /REVIEW_V2_R1_DESIGN_20261119_CODEX -->

<!-- R0_CLOSURE_REVIEW_20261119_CODEX -->
## 2026-11-19 R0 closure and four-part review audited; adaptive branch engine is next

Target **0528e1a614d582d92cf3efbcd26d6afdf7ee8686** (range after plan 17850030).
[Report](reviews/automatic/20261119_0528e1a6/report.md),
[evidence](reviews/automatic/20261119_0528e1a6/receipt.json),
[synthetic reproduction](reviews/automatic/20261119_0528e1a6/synthetic.json).
Prior pair_qm and reached-population findings are resolved. All 5,723,835 saved
label identities finite and correct; other label columns, 44 model pairs and
predictions unchanged. Independent A fill accounting and new ledger/null/tail
arithmetic reproduce. New review-module synthetic selftest passes; no fitting.

One P2 checker defect: screen() returns NOT_EVALUABLE on zero raw label sum even
when the episode-balanced label is nonzero and correctly predicted. 200-episode
positive control/counterexample confirms; no saved group affected. Two P2 report
interpretations need narrowing: fixed-admission nesting does not carry over to
plan v2's own-state ENTRY-PA with re-entry; historical B1a age weighting does not
identify this candidate's actual live loss. P3: V3's default relative tolerance
accepts END+0.01 ms; K7 already rejects NaN despite the report saying otherwise.
These do not reverse the current failed candidate or call for a new R0 model fit.

At B A -2032.12 / -11865.45 c; additional retention -979.11 / -4921.64 c. Null
mean -11025.73 / -13431.47 c, sd 2691.74 / 3055.50 c, 1000 draws p 0.000999 /
0.304695. These are conditional random-selection diagnostics on consumed dates,
not day-unit intervals or forward performance. Severe episodes 167 / 182;
largest negative severe-episode component is after earliest cancel effect.
No causal rule to reject a spread/phase is established by these associations.

Populations Oct26/27: 30242 / 29820 originals, 29832 / 29338 with a path,
67776 / 76731 reached rows. Review artifacts as-of Nov19 16:15:22 / 16:15:59 UTC;
independent artifact audit 16:43:38 UTC. Three bounded checks, ~44 seconds,
878 MiB peak; no raw tape, training or untouched dates. R0 closed. Next is R1:
genuine 50 ms WAIT/re-entry branch engine with causal state and common END,
including the small screen correction before later gating. Other-session
implementation and unrelated data deletions preserved; scheduler disabled.
<!-- /R0_CLOSURE_REVIEW_20261119_CODEX -->

<!-- ADAPTIVE_MM_PLAN_V2_20261119_CODEX -->
## 2026-11-19 Prospective plan revision 2; no new experimental result

[Complete plan](handoffs/20261119_adaptive_mm_plan_v2.md) and
[declared parameters](handoffs/20261119_adaptive_mm_plan_v2.yml), requested by the
user. Basis: result edfeda22dd72aacaee0c758e96e6e29fe2667422 and review
0026ab85a124df2aa360e2cb647294a4eca8f6f9. Old candidate verdicts remain failed;
new metric definitions do not retroactively pass them.

The plan closes gaps beyond naming WAIT: supported remaining-horizon probes for
later generations, separate pi0-conditional prediction and own-policy return,
actual admission-aware reach, same-reference movement components, and re-entry
controls that respect different future order histories. Correction receipt
comes first, followed by engine/target verification, one fixed candidate and
conditional diagnosis-driven model changes. G0 is resolved; G1 remains skipped.

New settings/gates are explicitly prospective: 30-share bounded inventory cap;
episode-balanced sampled training; >=200 distinct episodes and >=20 nonzero
label episodes per selected day/side/action group; mean calibration bias within
0.05 c + 20% of absolute mean label. These are engineering screens, not confidence
guarantees. Median lifetime increase is removed as a hard requirement. Report
lifetimes by exit cause, unconditional severe cost and conditional filled/loss
tails with counts. The relative quoting screen does not establish an absolute
venue service level. A continuous extension needs its own state/target support.

Forward evaluation requires the complete executable pipeline frozen and later
untouched complete days, with the interval/multiplicity and stop rules committed
before access. No training, tape, protected data, implementation edits or new
performance numbers in this planning session. YAML/local links verified; other
session changes preserved; scheduler remains disabled.
<!-- /ADAPTIVE_MM_PLAN_V2_20261119_CODEX -->

<!-- PAIRED_RESULT_REVIEW_20261119_CODEX -->
## 2026-11-19 Paired-model review: valid direct values, invalid reached population and movement decomposition

Target **edfeda22dd72aacaee0c758e96e6e29fe2667422**;
[review](reviews/automatic/20261119_edfeda22/report.md),
[reproduction](reviews/automatic/20261119_edfeda22/verify.py),
[evidence](reviews/automatic/20261119_edfeda22/receipt.json).
Two P2 defects: (1) reached-state masks stop at first pull but omit POST admissions,
including 58,287 / 67,329 never-posted rows among 126,063 / 144,060 reported reached
rows (Oct26/27); (2) pair_qm subtracts later/current movement labels with different
mid references. Mismatches POST/RETAIN by day Oct24..27: 1338/22626, 957/16793,
942/13808, 747/10568. Synthetic positive controls and falsifiers confirm both.

Corrected reached population is 67,776 / 76,731 rows. A's KEEP-selected combined
label totals change to +1112.48 / -4758.55 c, reversing the original aggregate
sign on each day; these repeated decision labels are not strategy returns.
Primary calibration still fails. Independent fill accounting verifies 5,723,835
pair_v/pair_q labels and baseline A -2032.12 / -11865.45 c; direct A uses pair_v,
so the unused movement decomposition defect does not explain its losses. Same
admission first-pull values -1053.02 / -6943.81 c establish worse value from A's
extra retention. 57.05% / 57.36% first-review pulls, median live lifetime 79 ms.

Prior review 1adf6a33's coherence and attribution findings are resolved: 12 G0
boundary cases pass; 23 / 15 saved flags corrected, first triggers unchanged;
44 old/new model files hash-identical. The current restricted continuation has
NO_ENTRY after WAIT to END; it does not implement the approved adaptive G2.
G1 was skipped by the user, not reopened by this review.

Next priority: corrected paired-diagnostic receipt, without refit, with common
reference movement components, admission-aware populations, and honest NO_ENTRY
naming. Thereafter genuine 50 ms WAIT/delayed-entry branch continuation is the
unmet target gate. Two consumed evaluation days, point estimates only; pi0
Oct23, training Oct24–25; paired artifact as-of Nov19 11:54:21Z, eval as-of
12:52:32/12:53:15Z, review as-of 13:26:50Z (provenance follow-up 13:30:56Z).
Single-order END marks, no shared inventory; no training, raw tape or untouched
validation in this review. Other-session fixes/development untouched; scheduler off.
<!-- /PAIRED_RESULT_REVIEW_20261119_CODEX -->

<!-- ENTRY_RETENTION_PRIORITY_20261119_CODEX -->
## 2026-11-19 User-directed next-priority plan: value and useful quoting must improve together

[Plan and metric definitions](handoffs/20261119_entry_retention_priority.md),
based on reviewed result 37e8b373 and review 1adf6a33. This is a prospective plan,
not new results. The user rejects near-immediate cancellation of nearly all
orders as a practical strategy. The key symptom is the first-review reversal;
eventual cancellation rate alone is not an adequate performance objective.

Next deliverable: coherence repair and a five-policy, no-fit entry/cancellation
comparison on the same consumed opportunities, preserving zero/no-fill/refusal
outcomes. Distinguish NO_ENTRY from true WAIT. Follow with paired POST/WAIT and
KEEP/PULL targets under a frozen causal continuation, identical absolute END,
branch-local queue/pending/inventory state, and chronological teacher labels.
Retain queue priority through KEEP; model later cancellation explicitly; do not
reward resting with an artificial bonus or enforce a fixed minimum-rest timer.

Success requires economics and useful quoting together: value at matched
participation, two-sided at-best availability, lifetime/first-review reversals,
churn and queue resets, early/pending loss, boundary movement/continuation
calibration, markouts, tail loss and inventory. Counts/statuses/as-of and day/side
splits are mandatory; repeated decision labels are not strategy returns. No
threshold/size/horizon sweep to force a development PASS. Both consumed days
remain consumed; forward validation needs the full pipeline frozen and at least
five later untouched complete days. The other session owns implementation;
this session committed only planning/handoff material.
<!-- /ENTRY_RETENTION_PRIORITY_20261119_CODEX -->

<!-- PIPELINE_V2_RESULT_REVIEW_20261119_CODEX -->
## 2026-11-19 Corrected pipeline: values verified; positive-selection movement error remains

Review target **37e8b373d5ef29beb605573c82d0842dba320a89**. [Report](reviews/automatic/20261119_37e8b373/report.md),
[receipt](reviews/automatic/20261119_37e8b373/receipt.json),
[follow-up](reviews/automatic/20261119_37e8b373/followup.json). Original three
counterexamples are repaired. Remaining P2: quantity clipped to zero can coexist
with nonzero Eqm and J_ok=True (23 / 15 RETAIN rows, Oct26 / Oct27). All occur
after the first model pull: correcting this case changes zero executed triggers
or cents in these runs. It is a real coherence gap, not the measured loss cause.

Baseline MODEL-J values -21780.81 / -23916.10 c reproduce independently from saved
fills. Difference from PULL-ALL +1949.69 / -570.11 c consists of later pulls
+954.33 / -821.85 plus never-pulled orders +995.36 / +251.74. The report wrongly
attributes the whole difference to the never-pulled subset. Most loss is before
the first +137 ms effective cancellation. POST's positive selection predicts
roughly +4 c per order but realizes -5.94 / -5.89 c under the neutral target;
error is predominantly joint fill/movement value, not quantity-spread value.

The report's entry conclusion exceeds this target: the identical positive POST
selections with frozen MODEL-J cancellation mark +276.93 / -823.53 c, versus
-14865.52 / -11642.45 without model cancellation. This post-hoc conditional join
is neither a validated strategy nor a portfolio replay, but demonstrates the
continuation mismatch. Next: entry/no-entry evaluation with frozen cancellation,
common targets and explicit pre-cancel/continuation decomposition, after the
coherence repair; do not infer that larger size or different quote level is
already the required fix.

Both days consumed, 30242 / 29820 original opportunities; benchmark as-of
Nov19 07:39:08.652623Z. Two pinned synthetic selftests, 44 model hashes, 76
policy/scenario rows and eight J diagnostic cells verified; no fit, raw tape or
untouched validation. Gate PASS on Oct26 is not robust generalization (Oct27's
boundary sign fails). Fixed decisions across scenarios; local END marks, not
settlement/portfolio P&L. Other-session development preserved; scheduler off.
<!-- /PIPELINE_V2_RESULT_REVIEW_20261119_CODEX -->

<!-- FIRST_DAY_PIPELINE_REVIEW_20261119_CODEX -->
## 2026-11-19 First-day pipeline: POST look-ahead and two permissive validation gates

Exporter **8e57fd8969ed6a57194b0487c3fb51b584a6e36b**, benchmark/policy WIP
snapshot 04:42:06 UTC; [report](reviews/automatic/20261119_first_day_pipeline/report.md),
[receipt](reviews/automatic/20261119_first_day_pipeline/receipt.json).
P1: order_block passes the future activation to known_steps for POST, so the
complete inputs disclose whether another book frame arrives before +58 ms.
Identical past/book values with next receipt +30 versus +80 ms change five
inputs, including the queue-unknown bit. The existing future test covers market
features only; known-state parity shares the same activation convention.
P2: policy contract exceptions are skipped in parity but their raw predictions
still cause pulls (mixed valid/invalid batch passes P0f). P2: amount plus ranking
can pass the mapping gate with all value signs wrong (synthetic +20 c offset).
No completed fitted results were available at 04:47:42 UTC; these are code and
checker findings, not a measurement of realized model performance.

Both snapshot selftests pass despite these cases. Bounded Oct27 saved-input scan
verifies 12 part hashes and 29,820 POST rows, as-of 04:40:00.751625Z; 28,038
eligible, 1,300 post-only refusals, 460 missing endpoint, 22 stale future book.
The eligible POST unknown flag is zero 3,936 times and one 24,102 times.
Codex 70.34 s / 728 MiB; no fit, raw tape or untouched validation. Current
19-scenario replay holds baseline predictions fixed, including execution-dependent
own state; it tests fixed-decision sensitivity, not same-controller robustness.
The POST predictor is not connected to admission. RETAIN labels/accounting are
not overturned by this POST feature finding alone.

**Next priority:** causal fresh/pending POST state and full-vector future-arrival
falsifier, then superseding exports and affected POST fits. The other session
owns development; validation gates also require correction before an economic
PASS. Prior PULL-ALL output issue is corrected in working formatters, awaiting
superseding result artifacts. Scheduler remains off.
<!-- /FIRST_DAY_PIPELINE_REVIEW_20261119_CODEX -->

<!-- VARIANTS_RESULT_REVIEW_20261119_5578D96F -->
## 2026-11-19 — Six-rule result reproduction and PULL-ALL output qualification

**HOLDS:** result commit 5578d96f684d472b04ed25325295a9a2a6989b2e, all 114
policy/scenario rows and readings reproduce; independent calculations reproduce
18 rule/clock cells. Oct23 consumed, 30,466 neutral opportunities / 28,799
baseline eligible, result as of Nov19 02:49:13.598345Z; check completed Nov19
03:07:28.637278Z. [Evidence](reviews/automatic/20261119_5578d96f/receipt.json).

**QUALIFIED / P2 reporting:** the raw PULL-ALL column is improvement over KEEP,
not absolute value. At B, +389,554 c improvement means -26,689 c total local
value. Existing policy comparisons subtract improvements correctly. Publish both
explicitly in superseding output. [Review](reviews/automatic/20261119_5578d96f/report.md).

**OPEN economic gate:** B rules' larger excess over their own matched controls
coexists with worse absolute value. First-live PULL-ALL beats each score rule in
17/19 scenarios but remains negative at M0/M50/M250. This supports testing entry
and removable retention value together, not concluding that every order is bad,
that market information cannot predict value, or that the new learned model
failed. These were unlearned threshold rules. Next: rich causal features on
corrected neutral action labels, then a chronological economic benchmark before
controller tuning. No new tape/fit/validation; original simulator limits stand.
<!-- /VARIANTS_RESULT_REVIEW_20261119_5578D96F -->

<!-- PIPELINE_CONTRACT_20261119_CODEX -->
## 2026-11-19 — Prediction/value/controller integration gate (implementation only)

**HOLDS (bounded accounting):** the new `pf_pipeline_contract` maps joint
quantity/movement forecasts to per-order retained value, keeps severe excess
whole, and applies the opposite sign for a pull. Exact target matching includes
order, side, decision/effect/endpoint times, execution scenario, reference price
and continuation; economic adjustments carry the same target. Pending pulls
release no capacity. Realized accounting inputs cannot enter policy decisions.

As of Nov19 02:59:01.372286Z, 16 synthetic tests including planted bad inputs pass;
176,214 value identities across M0/M50/M250 reconcile to saved Oct23 outputs,
with 30,466 original orders/statuses accounted in each scenario. Underlying
as-of Nov18 20:28:18.245546Z / 02:53:31.517340Z. These are paired label checks,
not independent return samples or forecast-quality evidence. [Receipt](reviews/pipeline_contract_20261119/saved_check_v3.json),
[report](reviews/pipeline_contract_20261119/report.md).

**OPEN:** rich causal feature export on corrected identities, trained prediction,
full sequential integration, common post/wait continuation, queue value and
portfolio risk, churn and quote availability. The older one-second/six-rung
models are not calibrated predictions for five-second JOIN. No claim that a
common endpoint eliminates churn, or that a passing accounting gate implies
profit. Consumed data only; simulator limitations remain. Next: export aligned
features/labels with sampled kernel parity before another fit.
<!-- /PIPELINE_CONTRACT_20261119_CODEX -->

<!-- READINESS_REVIEW_20261119_A2F13F37 -->
## 2026-11-19 Targeted readiness review: previous three P2 findings closed

Target **a2f13f37d58d546b949bb4919725739978a47c76**;
[report](reviews/automatic/20261119_a2f13f37/report.md),
[evidence](reviews/automatic/20261119_a2f13f37/receipt.json).
The three previous P2 findings are fixed: the original dropped-bound and
permissive-comparison counterexamples now behave correctly; cancellation
acknowledgement bounds remain conditional and dependent K5/lifecycle inferences
no longer assume the acknowledgement dates the effect. Six pinned selftests
pass; known-v7 readings reproduce; the final 19 scenario CSV rows and by-day sums
reconcile, and the final five-day inputs reference settlement v2.

Ready for scenario-conditional research testing, with no new blocker established
in this targeted scope. Known-v7: 99 legs / 86 orders, consumed Nov8, as of Nov18
17:40:18.469938Z; S3 still PASS. Five consumed days Oct23-27 / 149,174 paths,
as of Nov18 20:46:28.060651Z: E changes sign between M50 and M250; no robust
profitability or order-level fill validation. The per-cancel study keeps response
and match order distinct; no cancellation-effect distribution is established.
Oct28's prior access prevents an untouched-validation claim even after rerunning
with guarded readers. **Next:** predeclare a baseline/candidate comparison on
consumed days under the same scenario bank. No full tape/training/validation run
in this review; no implementation changes.

<!-- MANUAL_REVIEW_20261118_541AECA9 -->
## 2026-11-18 Review: clock progress supported; three timing-instrument gaps

Target **541aeca9ad9cefddd6b6346146072ea05692e1ed** (also d7591cb9).
[Report](reviews/automatic/20261118_541aeca9/report.md),
[evidence](reviews/automatic/20261118_541aeca9/receipt.json),
[scope](reviews/automatic/20261118_541aeca9/followup.json).
Three pinned selftests and all saved census/known-v6 readings reproduce. The
original three cases pass exact endpoint and REST identity checks; their book
clock explanation is supported under its stated premises. Synthetic checks
expose three P2 gaps: per-domain split drops constraints before clock conversion
(false PASS); default np.isclose accepts 5,000 ms endpoint / 1 s identity errors;
and cancel-ordering labels contradict the evidence (N3 uses final quantity,
while three saved NOT-ORDERED cases still emit match<=answer as EVIDENCE).
Restoring omitted REST bounds changes 47/131 candidate rows without changing
S3's zero false avoidances on the 99 saved known legs; no observed reversal of
the three original case conclusions is demonstrated.

Consumed Nov8 (99 legs / 86 filled orders, census as of Nov18 16:16:08.017348Z;
known v6 16:16:26.283013Z): the 63 CANCELED/full count and 63 later first notices
are correct. Notice-after-answer does not prove match-after-cancel-effect; these
outcome-selected counts are neither a failure rate per cancel nor a latency
measurement. The three raw lifecycles reconcile. Consumed Oct23 A6 also
reproduces (8,862 removed fills, ledger as of Nov18 12:55:54.945415Z): no
CANCEL_FIRST is certified by the evidence-only window. No new strategy result,
full tape replay, training or untouched validation.

**Next priority:** repair and supersede the timing-evidence receipt using the
review counterexamples, preserving the exact case checks, before the all-cancel
census. That census must distinguish requests/answers/match windows/notices and
retain no-fill orders, retries and censoring. Passing this implementation gate
will not by itself validate assumed lower match bounds or strategy economics.

<!-- MANUAL_REVIEW_20261118_3BF8F3A9 -->
## 2026-11-18 Review: corrected timing receipts reproduce; timing gate remains open

Target **3bf8f3a9332de737514142bdf63b0b59ab272bb5**, including 0e20fa8d.
[Review](reviews/automatic/20261118_3bf8f3a9/report.md) and
[checks](reviews/automatic/20261118_3bf8f3a9/receipt.json). No new blocking
implementation/accounting issue found. Original K7 and conditional K8 gates are
now distinct; default upper-only production paths are rehearsed. Both pinned
selftests, all 19 saved scenario rows and known readings reproduce; no tape replay,
training or untouched validation. The variable-lag inference fix is retained.

Known Nov8 (99 legs / 86 orders; as of 2026-11-18T12:55:18.229011Z): S3 still
fails at K7 on 3 known fills; K8-clock PASS remains conditional on clock alignment.
Consumed Oct23 ledger (17,670 baseline fills / 8,862 removed; as of
2026-11-18T12:55:54.945415Z): ST's 214 CANCEL_FIRST fills account for 1.5013% of
removed gross, all dependent on S3 fallback lower bounds for unmapped legs.
The mapped UUID legs themselves certify none. Public lower match bounds remain
unknown; fixed-fill/identity E bounds [-145,038,+168,157] c are not queue-path or
portfolio bounds. Clarified populations: 50,553 fill-linked candidate events,
90,682 candidate legs / 77,557 UUID-mapped; the latter is the denominator for the
10.1% replay-after-UUID rate. Scenario population is 560,819 events / 30,088 paths.

One consumed day's 19 scenarios (as of 2026-11-18T12:59:49.027151Z): SThi E
+40,687 c versus the matched null, KEEP+score -135,043 c, local END+5s marks;
no profit or generalization conclusion. This evaluates the A+0 fair-edge rule,
not a learned flow/price-to-value controller. **Next priority:** independent
clock/identity lifecycle audit of the three S3 false-avoidance legs, retaining
unknowns and naming missing evidence where necessary, before model tuning.

<!-- SETTLEMENT_LAG_CORRECTION_20261118 -->
## Correction — variable settlement creation lag, 2026-11-18

User-authorized fix of review 52c45d57's P1 is implemented. [Report and checks](reviews/settlement_lag_fix_20261118/report.md);
[supersession receipt](reviews/settlement_lag_fix_20261118/supersession.json).
K8 uses one clock offset plus an independent nonnegative creation lag per leg.
The first identity-linked notice bounds UUID creation; known lifecycles bound
matching. Common-d feasibility is only a conditional diagnostic. Public UUID
windows have no finite lower endpoint by default: the 259 ms transferable
maximum and “10 definite slow cancels” inference are withdrawn. C23's earlier
assertion of validated match-time semantics is not established. The timestamp
is retained as creation evidence under explicit event/clock premises.
Known v4 (consumed Nov8, 99 legs / 86 orders, as of 2026-11-18T11:43:28.451761Z):
65 of 77 confirmed cancels bounded within 100 ms, 12 compatible-unidentified;
zero slow-cancel contradictions from the corrected bounds. The remaining
nine orders have no confirmation. ST's gate now says UNIDENTIFIED-UPPER-BOUND-ONLY;
STlo is omitted; finite lag inputs are explicit sensitivity assumptions.
Two full synthetic suites, 200 variable-lag worlds and 10/10 targeted mutants
pass; no new economic replay, training or validation. Code inference fixed;
venue timing/queue behavior and profitability remain unvalidated. Next gate:
independent timestamp/clock evidence before narrower economic labels.

<!-- MANUAL_REVIEW_20261118_084D5A19 -->
## Manual fix review — timestamp inference, 2026-11-18

Target **084d5a1921460a9a74ba47bef8bb41ff38921676**;
[report](reviews/automatic/20261118_084d5a19/report.md).
Prior K5 interval/unit and contradiction-attribution findings are resolved;
three synthetic self-tests and all 20 saved scenario rows reproduce.
**P1:** K8's feasible common d = UUID time - match time does not bound each
creation lag under a shared clock and merely nonnegative event-specific lags.
A synthetic known-compatible 700 ms lag passes with a claimed 30 ms bound;
the inferred match window and slow-cancel diagnosis exclude compatible truth.
C23 and the unconditional timing/slow-cancel clearance claims below are
therefore not established by K8. UUID creation times remain useful observations;
ST's 259 ms bound and derived notice/cancel ranges are conditional scenarios.
The same-sample ST gate follows from the fitted lifecycle constraints, not
independent confirmation of timestamp semantics. See the report for source
lines, positive/refusal controls, populations and as-of times. No new validation,
training or full tape run. Next priority: separate clock and per-event lag in
K8, preserve admissible uncertainty, and supersede the derived receipts before
further economic/model evaluation.

<!-- MANUAL_REVIEW_20261118_1FD77004 -->
## Manual result review — execution evidence, 2026-11-18

Target **1fd77004be70f436119c9eaf8079a94fe322099f**;
[report](reviews/automatic/20261118_1fd77004/report.md).
Prior multi-event omissions and false exactness labels are fixed; saved Oct23
scenario values and known-order checks reproduce. The gate remains failed:
E changes sign across timing scenarios, while K4 misses 12 / 6 of 93 anchored
known legs (six others have no anchor). This does not isolate model quality.
P2 corrections: K5's p95 ack-bound test ignores the activation lower endpoint
and cannot infer cancellation-effect latency from a long acknowledgment;
use unique orders and distinguish contradiction from insufficient bounds.
The reported REST contradiction totals also include inconsistent leg windows:
S1 all-candidate counts 708 leg-intersection / 37 evidence-cap / three mixed;
S2 all 129 are leg-intersection. Preserve these causal distinctions.
Next priority is raw-identity/clock reconciliation of the known failed cases,
with unknown statuses retained, before more scenario days or model tuning.
No full tape replay, training or untouched validation in this review.

<!-- MANUAL_REVIEW_20261118_C23E6F29 -->
## Manual review finding — execution-window fix, 2026-11-18

Target **c23e6f297c9b822cb3af8247da0b5e1ea99148f5**;
[report/evidence](reviews/automatic/20261118_c23e6f29/report.md).
Prior population and persistence findings are fixed in code, with real-data
receipts pending. Synthetic self-test passes, but independent controls expose
P2 omissions in multi-event contradiction/cap totals and an exactness overclaim:
multi-event extrema use independent times and are outer relaxations. In the
planted cases, totals are 43/59 despite all candidates contradicting; relaxed
bounds [-10,20] contain coherent bounds [0,10] (synthetic cents, no market P&L).
Next priority is candidate-event diagnostic accounting and truthful bound
metadata before the empirical ledger gate. Fixed M50 quantities and unvalidated
clock/windows still prevent an engine-validity or model-performance conclusion.
Consumed Oct23–27 / Nov8 remain development evidence; no validation day read.

<!-- EXECUTION_WINDOWS_REVIEW_20261118 -->
## 2026-11-18 User-directed review addendum: execution windows before new capture

Review target remains d1de75049fdf5a2477e279ca108114b5aef09b27. Added the agreed
window approach and remaining issues to:
reviews/automatic/20261118_d1de7504/execution_windows_addendum.md (linked from report.md).
Exact match times are not required for every event when supported windows make
the economic decision stable. Preserve earliest/latest, evidence versus assumed
range, optional estimated time, source/receipt clocks, identities and input hashes.
Cancellation can have a window too; overlapping or touching intervals remain
uncertain unless a supported tie-order rule resolves them.

ONE refined next priority: persist an evidence-backed execution-window/identity
ledger and validate ordering on known actual-order lifecycles. Retain unknowns
and contradictions; never clip a public trade to a hypothetical order to make
it fill. Additional capture is conditional on unresolved evidence, not a blanket
prerequisite. Full scenario replay must preserve shared-event consistency and
client information availability while recomputing queues, fills and eligibility.

Other open issues: point placement/cancel/notice assumptions; fixed M50 fills in
the current interval audit; missing linked evidence/provenance; removed-versus-
all-pulled-order-fills headline; selection bias if ambiguous actions are dropped.
These are documented limits/required gates, not newly reproduced accounting
bugs. Review docs only; no new results, data read, model/simulator changes, live
actions or test reruns. Development owns implementation. Schedule remains removed.
<!-- /EXECUTION_WINDOWS_REVIEW_20261118 -->

<!-- MANUAL_REVIEW_20261118_D1DE7504 -->
## 2026-11-18 Manual timing review: execution ground truth is the critical block

Pinned target d1de75049fdf5a2477e279ca108114b5aef09b27. Report/evidence:
reviews/automatic/20261118_d1de7504/. Synthetic instruments and saved-baseline
accounting pass (2.32 s / 383 MiB, codex slot); no full source-leg/tape rerun.
The real per-fill interval ledger is not retained, so this review does not
claim independent reproduction of real S1/S2 extrema.

Consumed Oct23–27; result as of 2026-11-18 04:19:44 UTC: 143,134 eligible orders,
151,228 counted, 86,904 M50 fill rows. Reported scenario excess ranges span zero;
they hold M50 quantities/eligibility fixed and are not calibrated live bounds.
They show failure to certify selection under those assumptions, not absence of
all causal skill. Exact match-versus-effective-cancel ordering remains unknown.

P2 findings: (1) the removed-value headline mixes populations: AFTER/BEFORE/
AMBIGUOUS covers all 45,698 fills on pulled orders, including baseline-kept
182,779 c, not just replay-removed 1,169,671 c. S1 ambiguity is 23.4% of those
fills / 36.6% of gross value; an exact removed-value share needs a cross-tab.
(2) candidate leg identities, linked intervals and hashes of new timing/leg
inputs are not persisted. Candidate-anchor coverage is not a unique match ID.
The prior quantity qualification and withdrawal of near-fill exclusion stand.

ONE next priority: verify the proposed capture's event semantics and establish
an order-level execution-ground-truth acceptance test. Require matching-event
identity or tight ordering bounds, source/receipt times and order lifecycle;
reject a delayed status timestamp masquerading as match time, then reconcile
actual fills/remaining quantities with replay on the same orders. Millisecond
precision alone is insufficient. Development/execution owners handle capture;
no live action, model tuning or untouched validation here. Schedule removed.
<!-- /MANUAL_REVIEW_20261118_D1DE7504 -->

<!-- MANUAL_REVIEW_20261118_1A1ABBAA -->
## 2026-11-18 Paired clock audit reviewed: attribution resolved, timing validity still open

Target 1a1abbaa0e9b572a6d71c9150aa530a11f5b7e6f; report and receipt_v1.json:
reviews/automatic/20261118_1a1abbaa/. Bounded independent checks reproduce every
paired cell, per-fill contribution and day/side/source total. No new arithmetic
or implementation discrepancy found; the prior attribution task is complete.

Population: 143,134 eligible / 151,228 counted orders, consumed Oct23–27, result
as of 2026-11-18 03:40:50 UTC. On common opportunities, excess over the exact
STATES mean changes +171,416 to -27,154 c. 89.6% of the full deterioration is
the fill scenario; 10.4% is eligibility. Fill quantities also change for 24,881
orders (17.4%): this is not a pure timestamp perturbation of fixed executions.
Discarding the first 200 ms is not a target repair: it omits real costs/gains,
and the COMMON later-fill excess is negative at both clocks (-65,705/-56,532 c).

ONE next priority: identify or explicitly qualify fill-versus-cancel ordering
by original trade identity and timestamp provenance. Retain ambiguous fills
in full value accounting with justified uncertainty; measure identifiable
label signs before model tuning. No calibrated clock, live-profit claim,
untouched validation or model change follows from this review. Schedule removed.
<!-- /MANUAL_REVIEW_20261118_1A1ABBAA -->

<!-- MANUAL_REVIEW_20261118_717A1A49 -->
## 2026-11-18 Keep/pull results: arithmetic holds; clock sensitivity is the next gate

Reviewed 717a1a49f27320def34cb466ca73b7325daf8ea3 on consumed Oct 23–27
(143,134 eligible / 151,228 counted; result as of 2026-11-18 03:01:27 UTC).
Report: reviews/automatic/20261118_717a1a49/report.md; receipt_v2.json supersedes
v1 only to omit uncomputed review fields. Bounded checks found no new accounting
or implementation discrepancy; prior ledger and unmatched-acceptance fixes hold.

A+0's positive M50 improvement is still an absolute -$7,764.92 five-second marked
sum, versus -$1,049.20 for first-live PULL-ALL. These are isolated-order sums,
not portfolio/settlement P&L. M250 fails the declared selection gates; the exact
STATES-mean excess changes +234,279 to -27,124 c and weakens for WS-timed fills
as well as E2/mixed. The source split is post-hoc descriptive evidence. All
oracle pulls occur at the earliest live decision, so 94% avoidability is a
perfect-foresight ceiling, not proof of timely causal risk detection.

ONE next priority: pair M50/M250 orders and decision opportunities, attribute
changed fills versus changed client eligibility/state-null weights by side and
source, and establish target/control robustness before model tuning. No model
changes or untouched validation in this review. Schedule remains removed.
<!-- /MANUAL_REVIEW_20261118_717A1A49 -->

<!-- SCHEDULE_REMOVED_20261118 -->
## 2026-11-18 Scheduled reviews removed at the user's request

Stopped and disabled predictfun-commit-review.timer, stopped its service, and
removed both installed user-systemd units. Verified both units are not found
and inactive, with no timer listed and no pending review request. Prior review
reports and checkpoint history are retained. Do not reinstall or re-enable the
schedule without a new explicit user request. Manual reviews remain available.
<!-- /SCHEDULE_REMOVED_20261118 -->

<!-- AUTOMATIC_REVIEW_20261118_656F322F -->
## 2026-11-18 02:18 UTC Ledger results reviewed: accounting gate verified

Reviewed pinned target 656f322fab161354f26032a43a2b917138c33a0e. Report and
machine-readable evidence: reviews/automatic/20261118_656f322f/. No new blocking
finding. The prior real-data accounting gap is closed for consumed Oct 23–27:
2,054 excluded states = 1,920 missing_endpoint + 134 stale_future_book; all 60
missing two-second arm values have missing_endpoint status.

Checked all committed result copies, 30 ledger parquet hashes, five original
row-table hashes, source provenance and complete 288-market UTC days. Recomputed
conservation and original-row reconciliation on all five days, all 18 original
readings/means, L4 coverage shifts and L5 payoff bounds. Ten planted artifact
corruptions are refused. Codex check passed in 16.12 s / 1,279 MiB. Only saved
derived tables were read; no raw-tape replay, training or validation run.

Eligible-row losses are unchanged. REST1's robust sign is negative; JOIN and
IMPROVE bounds span zero. Small coverage shifts at two seconds do not establish
small exclusion bias at five seconds. Accounting closure does not validate the
fill model or establish profitability.

ONE next priority: the corrected keep-versus-pull smoke/full measurement on the
five consumed days, retaining KEEP reconciliation, explicit exclusions, separate
trajectory/STATES readings and same-decision latency attribution. Development
owns that run under its existing authorization boundary.
<!-- /AUTOMATIC_REVIEW_20261118_656F322F -->

<!-- REVIEW_MONITOR_DIAGNOSIS_20261118 -->
## 2026-11-18 01:51 UTC Review monitor status corrected; newer fix not visible

The timer has continued successful five-minute checks. Fixed its stale
last_scan_at field: unchanged branches now refresh the timestamp. Six monitor
tests pass; a real service check succeeded and refreshed status at 01:51:06 UTC.
No pending request or delivery error was found. The watcher observes the local
mm-research branch; it does not fetch or scan other repositories.

After fetching, origin/mm-research remains at 323ddd7d; the latest visible
implementation is ebd5c6b3, already reviewed. Its current source and saved evidence
hashes still match that review. User was asked for the newer SHA/branch/path;
no claim is made to have reviewed an unseen fix. Report:
reviews/automatic/20261118_monitor_status.md.

Next research priority remains the ledger smoke/full consumed Oct 23–27
reconciliation, accounting for 2,054 states and 60 missing horizon values.
No market tape read or development implementation changed in this follow-up.
<!-- /REVIEW_MONITOR_DIAGNOSIS_20261118 -->

<!-- AUTOMATIC_REVIEW_20261117_323DDD7D -->
## 2026-11-17 15:38 UTC Scheduled review: unmatched-acceptance fix verified

Reviewed target 323ddd7d224b7b155b0f8873271b0fdc8346cddb, including implementation
ebd5c6b3. Report: reviews/automatic/20261117_323ddd7d/report.md; evidence and
independent reproduction are beside it. Prior P1 unmatched acceptance is closed
for this target; no new blocking defect found in the reviewed changes.

Pinned original selftest and independent report-level reproduction pass. The
1,200-order / 500-draw exhaustion fixture still produces 300.232 unmatched pulls
per draw, but the emitted trajectory K2/K3 are now null; STATES matches 1,200
states and correctly shows no ranking. Equal-lifetime and perfect loser-selection
controls pass; an ineligible state is refused. Synthetic only, no market tape,
training, forward-day read, profitability claim or development-source edit.

STATES is a local decision-state diagnostic: an order may appear at several
steps, so its repeated future-fill values are not executable portfolio P&L.
The report names that estimand separately from trajectory acceptance.

ONE next priority for development: run the queue-place ledger smoke, then the
full consumed Oct 23–27 reconciliation gate. Require L1/L2/L3 and statuses for
all 2,054 formerly missing states and all 60 missing 2 s values. Those real gaps
remain empirically open. The development session owns the run under its existing
authorization boundary; this reviewer did not launch it.
<!-- /AUTOMATIC_REVIEW_20261117_323DDD7D -->

<!-- PREDICTFUN_SCHEDULED_REVIEW_20261117 -->
## 2026-11-17 Scheduled review enabled; this session reviews, the other session develops

User explicitly requested automatic reviews when fix commits arrive. Local
predictfun-commit-review.timer checks mm-research every5 minutes and queues one
request in the existing Codex review thread. No-change checks are silent to the
thread; one durable pending request prevents duplicates. Reports go under
predictfun/reviews/automatic/ and name the reviewed SHA plus one next priority.
The reviewer may add evidence/reports but must not implement fixes or develop
models/strategy. Development stays with the other session.

Setup/docs: automation/README.md; watcher automation/commit_review_watch.py.
State: ~/.local/state/predictfun-commit-review/state.json. Start checkpoint38de5e66;
first queued review includes fixebd5c6b3, pinned through state commit323ddd7d.
Transport successfully queued/resumed this existing review thread; five watcher
control-flow tests pass. The local timer is enabled. Review-only commits carry
Predictfun-Review-Only: true to avoid triggering themselves. Runtime checks and
acknowledgement preserve newer commits for the next review. No research/tape
run or model change in this setup. See README for status/pause/resume commands.
<!-- /PREDICTFUN_SCHEDULED_REVIEW_20261117 -->

<!-- COMMITTED_FIX_REVIEW_20261117 -->
## 2026-11-17 15:07Z Committed fix b6eaa7c2 reviewed: prior repairs pass; unmatched acceptance remains

Review source3cef4993, handoffs/20261117_committed_fix_review.md and
reviews/committed_fix_review_20261117/receipt_v1.json. Both original synthetic
selftests pass. Legal payoff bounds, live/pending separation, numeric paired
latency attribution and per-step missing fair handling address the prior review.
The initial single-step null counterexample is fixed. No tape read or candidate
source change; the real2054-state/60-value reconciliation remains pending.

Remaining P1: null_picks tracks shortages, but report sends all unmatched draws
to K2/K3. In1200 synthetic orders /100 strata /5 days /500 draws, score pulls1200
vs null mean899.768 (300.232 unmatched); every removed share worth -1c. K2 passes,
K3 correctly fails. Equal-eligibility positive control matches1200 on200 draws
and neither passes. Recorded shortages do not establish matched participation.

Next: add explicit UNMATCHED/NOT-EVALUABLE acceptance for unmatched comparisons,
verify counts/timing per stratum and step; preserve failed draws, no retry-until-
matched or future-survival conditioning. Ledger smoke/full reconciliation can
proceed. Keep/pull matched economic claims await this guard or a declared revised
estimand. No new performance, validation or promotion claim.
<!-- /COMMITTED_FIX_REVIEW_20261117 -->

<!-- LEDGER_KEEP_PULL_FIX_REVIEW_20261117 -->
## 2026-11-17 13:58Z Ledger and keep/pull code reviewed; fix the diagnostic gates before interpretation

Reviewed7905b3c1/360c2362. Report handoffs/20261117_ledger_keep_pull_review.md;
review source ab597948; synthetic evidence
reviews/ledger_keep_pull_review_20261117/counterexamples_v2.json (supersedes v1).
Original ledger and keep/pull synthetic selftests pass. The ledger now retains
counted states and arm/horizon statuses; real-tape closure of2054/60 gaps is
still pending. No tape read, no new empirical performance or candidate change.

Remaining issues: L5 compares missing-order tipping points with observed extrema,
which are not payoff bounds (synthetic feasible missing value reverses its
claimed robust sign). Keep/pull's raw-trigger shuffle does not match actionable
pull counts after destination eligibility:1000-order synthetic case,500 draws,
actual500 vs null249.924 pulls; K2 passes with identical value/share, K3 fails.
First decision50ms precedes activation58ms; pending landing95ms binds L=0/25/37.
With a single-price/common-END order the oracle pulls losing orders immediately,
so these latency curves coincide; K1's failure cannot identify37ms as the cause.
Full-future fair availability also selects the score population (source finding).

Next: correct L5 claim, match causal eligible pull risk sets, separate pending
and live decisions, qualify latency labels and handle missing fair per decision.
Then ledger smoke/full reconciliation, followed by the corrected paired keep/pull
loss-versus-gain measurement. Model tuning follows that evidence, not beforehand.
<!-- /LEDGER_KEEP_PULL_FIX_REVIEW_20261117 -->

<!-- LATEST_RESULTS_REVIEW_20261117 -->
## 2026-11-17 Latest results reviewed: numeric readings reproduce; conclusions narrowed

Source7054cd34; report handoffs/20261117_latest_results_review.md; receipts
reviews/latest_results_review_20261117/{receipt_v1,interpretation_v2}.json.
As of07:29:36Z Nov17, saved calibration heads and all acceptance predicates
reproduce; the unchanged information recipe also reproduces exactly. No new
candidate/controller. Queue saved-row hashes and readings reconcile; no new
tape simulation. Dates Oct23-27 consumed, no validation/promotion claim.

Supersedes the interpretation of06:12/06:19/06:46 entries: smoother/calibration
improve probability scores but fail economic acceptance (n17859, Oct26-27).
Both improve RMSE in1/4 cells, including CAL's small Oct26-post improvement.
Information-limit and sole-binding-risk-ranking claims are unproven: one
in-band recipe/five added inputs failed, with training population/history
confounds; the info test uses the old independent severe head. Baseline AUC
.731189 is Oct25-27(n22440,518 severe); four-day Oct24-27 is.713170(n30080,675).

Queue accounting defect:151228 counted causal states versus149174 unique saved
states leaves2054 without row statuses;60 saved arm rows lack2s values/statuses.
Path failures are silently skipped in pf_queue_place_test.py:240-248. Fix the
ledger before a complete-population claim. Eligible means remain negative.
FIRST/LATE/EARLY change exposure as well as queue priority; EARLY is ex post.
Common-endpoint values are not fill-plus5s markouts. Structural cancels persist.
Next: repair statuses, then compare identical neutral resting-order keep/pull
branches at actual latency, separating foregone gains and avoided ordinary/tail
losses with matched participation. Queue value and information sufficiency
remain open; no promotion of another calibration/controller change.
<!-- /LATEST_RESULTS_REVIEW_20261117 -->

<!-- SEVERE_CANDIDATE_REVIEW_20261117 -->
## 2026-11-17 Severe-head options have evidence; independent heads are not always coherent

Review42ca7966; handoffs/20261117_severe_candidate_review.md and
reviews/severe_candidate_review_20261117/receipt_v1.json. As of06:01:01Z Nov17,
saved heads reproduce all seven severe-probability bands on36056 Oct24-27
neutral actions (1310 severe events). Low-p shortfall and high-p overstatement
support a small held-out calibration map and a separate smoother candidate;
neither is fitted here. Current min-leaf200/rounds200; proposed400/100 is an
explicit parameter change, not an optimized setting. Existing controller fixed.

New consistency issue: severe probability exceeds any-loss probability in
2268/36056 actions;640/566/459/603 on day populations9259/8938/8940/8919.
Targets define nested events, but independent fitted heads need not respect
the relation. Do not silently clip or claim a calibrated joint distribution.
Declare joint/nested consistency handling and report its separate effect.
Probability controls include valid and deliberately incoherent examples.

Calibration training must use genuine earlier held-out scores from the same
frozen base model; compare proper scores and economic calibration, not aggregate
count ratio alone. Strong in-sample separation motivates regularization without
proving its sufficiency. Support in15 selected inputs and a pooled kNN O/E do
not eliminate shift or establish better predictive scores. Current dates consumed;
prospective validation requires frozen candidates and5 later untouched days.
<!-- /SEVERE_CANDIDATE_REVIEW_20261117 -->

<!-- GAIN_LOSS_DIAGNOSIS_REVIEW_20261117 -->
## 2026-11-17 Gain/loss diagnosis: reproduced shortfall, unproven missing-day-factor explanation

Source09c7a263/results37017350; report handoffs/20261117_gain_loss_diagnosis_review.md;
receipts reviews/gain_loss_diagnosis_review_20261117/{review_v1,interpretation_v2}.json.
As of2026-11-17T04:38:10Z:17,859 Oct26/27 GL predictions and original diagnostic
ratios/domain AUC reproduce, inputs/artifacts reconcile, falsifiers pass.

Superseding interpretation of347acc7c: leave-one-training-day-out is not uniformly
forward (Oct23 trained24/25, Oct24 trained23/25; only Oct25 trained23/24).
P2 is a cross-day diagnostic, not three next-day tests. P3's failed monotonic
quintile predicate does not rule out coverage. Q1 is relative to the evaluation
set (median domain score.384,n3572), not a support certificate; training median
.035,n27236, separation AUC.927296. No controlled test identifies missing day
intensity as the cause, or shows more history cannot help. Broad strata do not
hold the full input state fixed.

G2 equal day/kind action counts do not match market/side allocation or its null;
its PASS also excludes failed G3 loss calibration. Canonical evaluation checks
are135 sampled actions (12 with positive quantity), not17,859;764 shared labels
match earlier audited actions. Training23971 zero-wealth !=23896 zero-fill
(75 filled zero-wealth rows). These are reporting/control limits, not a found
numeric mismatch in the saved predictions.

New accounting detail on four day/kind cells (n4946/3994/4870/4049): severe-event
count forecasts are.739-.835 of actual; excess per expected severe event is
.890-1.048 of actual. Both event calibration and amounts matter; this is not a
causal decomposition. Next test lagged, fully observed neutral-action residuals
with past-only folds and matched controls before adding running recalibration.
No new policy, protected dates, confidence intervals or promotion.
<!-- /GAIN_LOSS_DIAGNOSIS_REVIEW_20261117 -->

<!-- BANK_TWO_SIDED_REVIEW_20261117 -->
## 2026-11-17 Two-sided bank result survives artifact review; uncertainty interpretation qualified

Reviewed693960d8/f1d53700 and40156970; source607e9cbb/results987c07bc.
Report handoffs/20261117_two_sided_bank_review.md, evidence
reviews/bank_two_sided_review_20261117/review_v1.json. As of03:48:57Z Nov17,
all861 consumed Oct26/27 actions and original readings reproduce, all OLD pilot
fill fields match the archive, and hashes plus falsifiers pass. No new model.
For12 Oct27 markets, minutes1-4 combined markout OLD->TWO: -1.194->-1.134c/sh
at1s and-.989->-.462 at5s (fills493->379; shares4449->3127; no missing marks).
Ask improvement accompanies worse bids and reduced participation. The bank
sampling fix is not sufficient for positive economic value; it does not prove
bid-only sampling caused the entire side asymmetry.

Superseding interpretation of the new confidence language: weighted scenario
SD/sqrt(effective paths) is not calibrated forecast uncertainty. A duplication
control preserves the full outcome distribution but changes nominal z. Zero
posts beyond2 nominal SE is not proof no profitable opportunities exist. Some
value cells are also materially worse than zero, contrary to the broad
within-a-few-percent statement (Oct26 ask cancel n104: TWO12.723c vs zero7.200).
Original frozen results are retained; the review receipt carries these limits.

Next candidate should test expected gain versus loss amount, including severe
loss excess, on the same action target and full neutral population. No-fill
mass/tails retained; controls and policy fixed. Probability/AUC alone is not
cost calibration, and global outcome RMSE is not an entry margin. This is a
proposed experiment, not evidence that target decomposition will succeed.
<!-- /BANK_TWO_SIDED_REVIEW_20261117 -->

<!-- VALUE_DIAGNOSIS_RESULTS_20261117 -->
## 2026-11-17 Value calibration and SOFT controller diagnosis

Results 38c14913, merge 9a9adc97; report
handoffs/20261117_value_diagnosis_results.md and evidence
reviews/value_diagnosis_20261117/{index,audit_v2,publication_v1}.json.
As of 2026-11-17T02:49:32Z, completed independent reconstruction and
post-merge hash verification. Fixed models/targets/policy, consumed dates only.

Four training histories: Oct25 n8,938; Oct24-25 n18,197; Oct23-25 n27,236;
three-day sample matched to H1 kind/side/phase n8,938. Evaluation is exact
418 Oct26/443 Oct27 neutral actions, with original exclusions and no-fill
mass retained. History improves coverage but full-value RMSE improves
monotonically in only Oct26 cancel (n205), not post n213 or Oct27 n221/222.
This does not settle whether substantially longer training helps.

Market features improve affected-fill AUC, Brier and log loss over mechanical
in all four day/action samples. Posting quantity means are close in aggregate,
but fill-weighted signed endpoint motion is too optimistic: predicted/actual
-2.153/-3.123 c/share (n213) and -2.911/-3.286 (n222). Every populated positive
H3 joint-moment posting score band has negative realized mean on both days.
Small heavy-tailed samples; no exact conditional-mean or profitability claim.
Diagnostic fill-probability/quantity heads violate their joint bound on some
rows; the probability head was never used by the previous policy, so this is
not a cause of its historical losses. Global outcome RMSE is not uncertainty
in a conditional mean and must not become an arbitrary decision margin.

SOFT replay reproduces archived decisions/fills on 12 Oct27 markets. Of 10,847
posts, 10,675 have first-review pairs; other statuses:118 prior structural
cancels,51 activation rejects,3 missing contexts. Model-cancels3,838, keeps6,837
(including116 structurally removed at review). For 192 hash-sampled rapid
cancels, market/scenario and forecast changes dominate predicted-value reversal;
170 still cancel with original absolute endpoint,182 with two-second horizon,
189 with old queue. These are sensitivities, not realized economic regret or
proof the cancellations are justified. Balanced sample also has192 keeps.

All384 paired path/state complement controls preserve kernel value. Query-only
complement against the original bid-probe bank changes175/384 preferences.
This supports a fixed-policy bank representation ablation, not a causal claim
that bid conditioning explains ask losses or that mirroring improves profit.
Direct-wealth focal prediction bypasses the bank and still fails across dates,
so the bank is not the whole value-prediction problem. Test side-balanced paths
and coherent joint value/tail calibration; score markout separately from carry,
and do not judge success by fewer cancels alone. No new policy or promotion.
<!-- /VALUE_DIAGNOSIS_RESULTS_20261117 -->

<!-- JOINT_MOMENT_RESULTS_20261117 -->
## 2026-11-17 Joint fill/price moment regressions fail the prediction screen

V2 source5c87a239/freezec659833d, resultsb9753963, merge5b7a8520;
report handoffs/20261117_joint_moment_results.md; receipts and reconstruction
reviews/joint_moment_20261117/v2/{index,publication_v1,reconstruction_v1}.json.
No controller rollout. Frozen and published artifacts verify after merge.

Train27236 eligible neutral actions on Oct23-25 from30673 selected (3435
unavailable client-state posts,2 stale future labels retained as statuses).
No fill-only selection:23896 zero-affected-fill actions,1054 severe outcomes.
All232 sampled canonical training checks and all861 eval checks match.
71 causal market+16 order/depth/portfolio inputs, pinned LGBM/200 rounds.
Predict Q=affected shares and M=affected shares*signed endpoint move directly;
M is a joint product target. Replace focal wealth only; SOFT other-order/risk
terms unchanged. Mechanical and direct-wealth controls; no latent inputs.

Asof2026-11-17T01:42:03.845/01:42:05.464Z, RMSE SOFT->joint (c/action):
Oct26 cancel8.449->10.104(n205), post36.111->35.892(n213);
Oct27 cancel31.826->32.975(n221), post24.829->25.500(n222).
Only1/4 improves; market beats mechanical only1/4. Both frozen screens fail.
The direct-wealth control also fails across dates. Extra market features do not
show consistent incremental value here; this does not prove no market signal.
On Oct27 the zero-threshold posting set expands50->86 of222 actions, selects
0->2 severe losses out of11, selected local values -19.994->-168.983c. These
are overlapping counterfactual sums, NOT P&L;200 count-matched nulls accompany
all action comparisons. Bid/ask and phase results mixed; no post-hoc winner.

Severe-post AUC full/mechanical .707/.684 (12/213 Oct26), .785/.802 (11/222
Oct27); ranking signal exists but incremental calibration is inconsistent.
Pending remainder estimation improves fraction RMSE .10064->.08896 and
.10979->.10813 (n205/221; only3/4 unreceived cases), slightly improves cancel
value RMSE, changes no decisions. Only1 feature value/date outside training
min/max; this does not exclude multivariate or conditional distribution shift.

All saved predictions, economic reconstructions, metrics and nulls reconcile;
positive controls and planted-bad refusals pass. V1 stopped before fitting on
an unavailable path; V2 preserves the status without changing target/features.
Keep SOFT_JOINT as comparison. Mean regression still fails economic severity;
next distributional investigation must retain all actions/no-fill mass and test
loss calibration against mechanical/direct controls. Shared-volume allocation,
portfolio moments, 1s continuation and external realism remain unresolved.
Consumed development dates only; no intervals, promotion, protected-date access
or new strategy/churn/markout/settlement result. All jobs finished on Codex/core8.
<!-- /JOINT_MOMENT_RESULTS_20261117 -->

<!-- VALUE_DECOMPOSITION_RESULTS_20261117 -->
## 2026-11-17 Severe joint fill/price errors dominate posting; pending-fill state overstates some cancellation exposure

Completed exact neutral action diagnostic, sourcef6b59100/freeze6743804b,
results4846cf1e merged0bbee253. Report handoffs/20261117_value_decomposition_results.md;
index reviews/value_decomposition_20261117/index.json; publication_v1.json also
pins supplementary timestamp auditff999de8. All hashes verify after merge.
No new model/policy or continuous replay; SOFT_JOINT retained, no job running.

All418 Oct26 and443 Oct27 action identities/labels/predictions reproduce.
Value splits exactly into current-mid edge, fill-weighted endpoint movement
and inventory-risk difference, with focal/other orders separated. Cancellation
quantity now measures avoidable fills, excluding shared unavoidable exposure.
No-fill actions and all source/evaluation exclusions retained;200 matched nulls.

As of2026-11-17T00:43:16Z/00:47:54Z, SOFT ordinary posting losses below-30c:
12/213 Oct26 actions contribute88.3% of total squared error;11/222 Oct27
contribute86.5%. Joint-motion truth substitution lowers RMSE36.111->16.285c
and24.829->13.423c, while actual quantity alone worsens Oct26 to38.305c and
actual endpoint alone worsens Oct27 to26.047c. Risk-only correction gives
34.530/23.599c. Cancellation Oct27 improves31.826->13.971c with true joint
motion (n221); Oct26 worsens8.449->15.693c (n205) as edge/motion errors offset.
These substitutions use future information and are not usable-model results.

Known coarse pair does not solve it: common420 Oct27 actions (208 cancel,
212 post;23 unsupported retained) show SOFT->conditional affected-quantity MAE
2.497->2.187 /3.875->3.403 shares but motion RMSE32.954->36.508 /29.452
->31.718c. The mapping must model how much fills in the states with adverse
price severity, not just volume means or mean movement independently.

Actual-path/client-state controls: post RMSE.114/.366c, cancel5.498/1.967c
on the full Oct26/27 populations. Post-hoc timestamp check asof00:49:56Z,n6
(3 largest cancellation residuals/day):4 orders had unreceived fills,3 already
fully filled. For one10-share order, fill30ms before decision/notice70ms after
produces estimated54.518c cancellation benefit versus realized0. Four predicted
affected quantities exceed actual remaining;2 residual examples are unresolved
by remainder alone. This confirms state uncertainty in selected cases, not a
population-wide churn attribution. True exchange state must not enter inputs.

Next target: jointly calibrated Q=E[action-affected fills] and M=E[affected
fills*signed endpoint move], conditioned on queue/depth/latency and market state;
retain zero-fill exposures and severe tails, enforce shared volume and portfolio
moments. Also represent causal uncertainty about unconfirmed remaining quantity.
No-fill exposures must not be removed to simplify training.1s zero continuation,
neutral-to-policy transport and external execution realism remain unresolved.
Main/supplementary falsifiers and all accounting/identity checks pass; peak1284MiB,
Codex/core8. Consumed dates only, no intervals or promotion; protected dates unopened.
<!-- /VALUE_DECOMPOSITION_RESULTS_20261117 -->

<!-- CONDITIONAL_MAP_RESULTS_20261117 -->
## 2026-11-17 Expanded state-conditioned responses fail the economic mapping gate

One STATE_CONDITIONAL candidate, source f60e2144/freeze62201b95, resultsbf1aacd2
mergedf86c70bf into mm-research; report handoffs/20261117_conditional_map_results.md,
evidence reviews/conditional_map_20261117/index.json. Keep SOFT_JOINT. No job
running; no candidate full-policy replay or new P&L/churn result.

Same19198 training exposures, bank1929->3597 paired raw futures, all originals
retained, weighted exposure mass preserved.17 causal book/scale/dynamics state
coordinates, fixed training-only robust geometry and kernel. Expanded-only arm
isolates coverage. Both maps exactly preserve baseline ACHIEVED coarse pair
mass, including the inherited projection's errors. Predictor/controller,
execution clocks,1s endpoint,30-share ladder and risk unchanged; no timer.

As of2026-11-17T00:24:05Z Oct26 and00:26:40Z Oct27, all418/443 selected
neutral actions supported, baseline predictions/labels/reference prefixes exact.
Oct27 ordinary SOFT->conditional RMSE: cancel31.826->31.709c (n221),
post24.829->25.342c (n222); rank.339->.287 and.224->.207. Oct26 cancel
8.449->8.991c (n205), post36.111->36.097c (n213). Positive-score realized
totals unchanged on both dates; candidate Oct27 posts48/222 total-19.994c
and cancels136/221 total+955.681c, both within their200 count-matched null
ranges. These are one-action values in cents, not portfolio returns.

True-coarse-pair diagnostic asof00:26:40Z:420 common Oct27 actions (208 cancel,
212 post),23 unsupported retained. SOFT->expanded->conditional RMSE:
cancel25.951->28.245->28.385c; post23.971->26.360->26.514c. Both fail the
frozen gate; no pilot was run. Conditional fill-quantity MAE improves2.528
->2.254 /3.875->3.403 shares, but value errors worsen. Thus greater coverage
and this generic similarity kernel do not repair conditional economics. This
does not establish that the market features lack predictive information.

Next: measure fill-weighted signed price severity and inventory cost on the
same actions, with severe-tail accounting, before another response revision.
Explicit volatility/exact within-phase expiry and queue continuation remain
unmodeled in this mapper; neutral labels omit later learned actions. All source/
artifact, causal-input, probability, queue, accounting and falsifier checks pass;
24 nonempty compiled/canonical paths pass. Peak RSS1086MiB on Codex/core8.
Consumed days only; no confidence intervals, validation or promotion. Protected
dates unopened. All raw results and failed gate retained, shared edits preserved.
<!-- /CONDITIONAL_MAP_RESULTS_20261117 -->

<!-- RESPONSE_BRIDGE_RESULTS_20261116 -->
## 2026-11-16 Richer forecasts improve fill markout but worsen quoting; response mapping is still the bottleneck

Completed, audited and merged experiment; active evidence
`reviews/response_bridge_20261116_v2/latest.json`, full report
`handoffs/20261116_response_bridge_results.md`. V2 source5e67d068,
freezeb5206f6a, results48e6c4d2. SOFT_JOINT retained; no promotion or running job.

Four public response heads add finer quantity, timing, depth and price severity.
The V1 absolute-scale omission was corrected in V2; completed V1 stages and its
interrupted replay remain preserved. Fixed target bins, LGBM parameters,30-share
six-rung controller, risk and latency; no cooldown or new action threshold.
Forecast logloss/Brier improve versus matched frequencies on consumed Oct27
(n118,062 quantity /18,132 price actions; report16:02:23Z), but neutral economic
values remain mixed across418 Oct26 and443 Oct27 actions. Oct27 entry RMSE
24.829->25.063c and rank.224->.159; cancellation RMSE31.826->31.636c, rank
.339->.335. Archived baseline predictions and canonical prefixes reproduce.

Twelve-market full5min Oct27 pilot, asof2026-11-16T16:32:20Z, gross simulated:
SOFT->RICH V2 1s markout-.961->+.020c/share;5s2.650->3.366. But shares7895.73
->5556.47, pulls9775->14247, both quote32.857%->18.345%, first-review model
cancels39.32%->57.40%. Pulls worsen and both quote time falls in all12 markets.
Terminal marked P&L+$367.66->+$187.83; passive settlement+$353.96->+$172.42.
Better fill selection does not establish a better controller.

The same coarse-joint forecast residual rises.09105->.20675 on443 actions
when finer marginals are projected onto the sparse bank. Retrospective true-
category tests on common416 actions (207 cancel/209 post;16:34:00Z) give
RMSE26.011/24.143c with true coarse pair alone,28.930/37.132 with true fine
inputs/current projection, versus2.032/.377 with actual tape/book path and
same client order state. Hard-preserving the known coarse pair (16:39:48Z)
helps cancellation to25.582 but leaves post36.496c: coarse relaxation is only
part of the problem, and conditional responses inside the bins remain poor.
These are diagnostics with future information, never candidate inputs or policy.

Next priority is coherent joint conditional queue/timing/price response and
entry/resting value consistency, not merely more marginal buckets or model-
family tuning. Exact incoming-volume/price associations and queue thresholds
matter to value. Accounting/scale/identity/falsifier audits pass, but external
simulator realism and untouched-day performance remain unestablished. Consumed
dates only; no confidence intervals. All frozen evidence and failed/partial
versions retained; peak RSS1277MiB, Codex/core8 only.
<!-- /RESPONSE_BRIDGE_RESULTS_20261116 -->

<!-- VALUE_BRIDGE_RESULTS_20261116 -->
## 2026-11-16 Valuation bridge: pilot improves, entry response remains weak

As of13:59:08Z, same12 consumed Oct27 markets, same frozen classifier and greedy
controller. Only the economic response mapping changes: soft one-tick spread
conditioning across same-phase paired training paths, relabelled at current
bid/ask, unchanged execution/risk/latency. No retry timer or new action margin.
EXACT->SOFT: terminal+$246.76->+$367.66; settlement+$232.39->+$353.96;
1s markout-1.441->-0.961c/share;5s+1.674->+2.650. Paired value better10/12.
Filled shares8,399.29->7,895.73 (all1s covered;5s8,218.06->7,763.49),
pulls10,896->9,775, orders11,974->10,847. Both quote32.845%->32.857%; median
cancel age92ms unchanged; first-review model cancellations41.76%->39.32%.
Gross simulated pilot, not full-day/live/validated profitability. Churn remains
high; one-second markout negative, mean absolute ending inventory worsens.

Action diagnostics asof13:46:03Z Oct26 and13:48:59Z Oct27:416 and443 common-
support neutral actions, respectively203/213 and221/222 cancel/post. Cancellation
rank .034->.118 and .280->.339. Entry rankings inconsistent; new positive-score
entry actual means-13.815c (n45) and-0.400c (n50). New mapping does not resolve
entry calibration; canonical labels include no subsequent learned cancellation.
All exclusions and count-matched200-draw nulls retained. Exact Oct27 cancellation
predictions/labels match the prior221-action diagnostic. The classifier's Oct26
temperature uses Oct26, so that day is not presented as OOS.

Retrospective diagnostic14:02:08Z, audited14:04:20Z: same443 actions, future
information excluded from the frozen candidate. On common202 cancel/199 post
actions, soft-map RMSE33.222/25.998c; true coarse classes26.314/24.578c;
actual future path with same client state2.057/.009c. Old/new true-class
unsupported counts42/23 retained. Internal target/executor alignment looks
consistent; no proof of external simulation realism or future learnability.
Broad classes and sparse/transplanted responses still omit quantity, depth,
timing and price severity. That conditional economic-response layer, measured
uncertainty and queue continuation are next, not just a different classifier.

One candidate, fixed bandwidth, no threshold search or promotion. All1,929
training donor labels and24 execution parity paths reconcile; main and future-
diagnostic audits reject corrupted values. Source16388b7c/freeze8e3962d0,
results07000288 merged3ce2c534; report handoffs/20261116_value_bridge_results.md;
active artifact index reviews/value_bridge_20261116/index.json. Protected dates
unopened. All numerical work complete; unrelated edits preserved.
<!-- /VALUE_BRIDGE_RESULTS_20261116 -->

<!-- JOINT_FLOW_CHURN_20261116 -->
## 2026-11-16 First-review churn: scenario mapping and thin entry value are key sensitivities

As of11:50:51Z, same12 consumed Oct27 pilot markets, unchanged JOINT policy:
11,974 posts,11,808 paired first reviews,4,545 model cancellations. Remaining
statuses:73 structural cancels before review,76 activation rejections,17 without
eligible context. Entry-to-review100ms, activated age42ms. Every archived trace
and fill ledger reproduced. Of4,545 cancellations, midpoint adverse1,046,
unchanged1,913,favourable1,586. Median predicted entry advantage0.317c/order.

Balanced hash sample192 cancellations+192 model keeps: updated market/book/
scenario inputs contribute-4.330c to mean predicted keep-value change, learned
probabilities-0.333c, other portfolio/inventory-0.254c, target queue-0.046c.
These are input sensitivities, not realized costs. Keeping the original absolute
endpoint still cancels176/192,2s endpoint179/192. Holding entry queue ahead
fixed still cancels189/192. Previous emphasis on horizon/queue as the dominant
first-review explanation is superseded by this diagnostic.

The historical path set changes in97/192 cancellations (92 spread changes).
Bank-only sensitivity asof11:55:45Z holds current book/translation, forecast,
queue, inventory, actions and horizon fixed.91 changes permit the old bank
within payoff bounds;47 become nonnegative keep value. Mean predicted change
from bank switch alone-5.208c/order. Six boundary exclusions retained. This
establishes substantial sensitivity to exact-spread path selection; it does not
establish the older bank as more accurate or justify retaining stale forecasts.
Independent bank audit11:56:38Z recomputes all376 eligible values across both
groups, verifies8 bound exclusions;258 unchanged banks reproduce their values.

Next: conditional scenario mapping and uncertainty in near-zero order value,
with queue continuation economics. Evaluate realized action advantages before
claiming lower churn helps. No fixed retry, policy changes, refits, profitability
claim or confidence intervals. All checks include known-bad refusals; full
attribution/value/sample/null audit passes. Protected dates remain unopened.
Report: handoffs/20261116_flow_controller_churn.md; active diagnostic receipt:
reviews/flow_control_20261116/churn_v1/index.json. Results edeb7e8e committed
and merged into mm-research; all59 frozen controller sources remain unchanged.
<!-- /JOINT_FLOW_CHURN_20261116 -->

<!-- JOINT_FLOW_CONTROLLER_RESULTS_20261116 -->
## 2026-11-16 Coherent joint-flow controller pilot: useful ranking, unresolved churn

As of 2026-11-16T11:00:34Z: 12 preselected Oct27 markets, 48 continuous
five-minute strategy replays, no missing selected market. One consumed day,
no confidence interval, promotion or full-day return claim. The same controller
compares empirical training-path weights (EMPIRICAL) with learned joint-flow/
price weights (JOINT). Shared public volume, latency and queue priority feed
common wealth/inventory accounting for keep/cancel and post/wait. Fixed ladder
six x30 shares/side, net reservation cap180; no fixed retry or minimum rest.

JOINT vs EMPIRICAL: gross terminal marked P&L +$246.76 vs +$129.04; passive
settlement +$232.39 vs +$102.15; 1s markout -1.44 vs -2.59 c/share; 5s +1.67
vs -0.98; both sides quoting32.84% vs26.58%. Quantities8,399.29 vs11,870.08
shares; all have1s marks,5s covered8,218.06 vs11,704.74 (expiry exclusions
retained). Positive paired terminal differences8/12 markets, different exposure.
JOINT still pulls10,896 of11,974 posted orders; 41.76% of10,884 model-driven
cancellations occur at first review. Negative1s markout and churn remain material.
A predeclared2s endpoint also churns and does not improve this pilot's returns.

Corrected bounded-neutral action diagnostic as of11:11:06Z:221 evaluated actions,
all within inventory cap, identical canonical historical and unavoidable prefixes.
JOINT cancellation-advantage rank correlation0.280 vs empirical0.140; predicted/
actual mean2.47/4.14c/action. On137 positive predictions, actual selected advantage
759.73c vs count-matched200-draw null mean624.22c, range[-49.67,1147.37]. Descriptive,
not a significance or strategy-P&L claim. Does not validate fresh entry or own-policy
states. Original222-probe diagnostic is superseded (169 outside cap), not deleted.

Active receipt: reviews/flow_control_20261116/summary_v2_receipt.json; full report
handoffs/20261116_flow_controller_results.md. Source6f1742fc/freeze7fb46122,
results6855f695 merged89a55bf4. Accounting/parity/causality and independent bounded
value/null audits pass; all59 controller source hashes verified after merge.
Queue repairs retain front after confirmed fills, defer pending activation cache,
and retain initial unknown-depth zero. Prior versions preserved. Path mapping
remains approximate (mean unsupported mass4.67%, marginal L1 discrepancy0.126).
Next: action-value calibration, uncertainty of small advantages and continuation
value of queue position on earlier data; this pilot alone does not identify the
classifier as the unique bottleneck or justify a model-family change. Protected
forward dates remain unopened.
<!-- /JOINT_FLOW_CONTROLLER_RESULTS_20261116 -->

<!-- JOINT_FLOW_FIRST_DAY_20261116 -->
## 2026-11-16 First joint-flow prediction day: dependency helps calibration; direct value error remains tied

As of2026-11-16T09:35:10.243484+00:00: Oct27,118,062 eligible neutral actions
from287 markets (288 selected); train Oct23–25, calibrate Oct26; all contract
minutes. One consumed development day, no interval, policy replay or profit claim.
Joint flow/price logloss1.6647 vs independent1.7929, mechanical1.8381. Flow,
adverse-price and severe-loss AUC0.889/0.786/0.811. Aggregate predicted local
value/quantity−1.729c/share vs actual−1.761; independent−0.105. Local-value
decile means increase from−22.025 to+1.215c/order action. Positive predictions:
4,331 actions (3.67%), actual+3.339c/action; this is not quote uptime or a matched
policy gain. Value RMSE44.7796c vs direct regression44.7848c, essentially tied.
Risk still understated (severe3.918% predicted vs4.517% observed), minute5 error
larger, and separate response heads produce108 value/quantity-bound violations
and65 severe-probability-above-fill cases; require coherent forecasts before
using them for action optimization. Ages only roughly first2s of an order,
size30, queueM/M50/estimated timing. No scalar sign inversion is indicated by
these aggregate deciles; profitability and persistent two-sided quoting untested.
Raw/data/model/prediction identities and512 reloads pass,22 synthetic controls
plus consistency falsifiers pass. Results8ebe9f15 merged b73baa33. Details,
coverage, explicit model names, units and audit scope:
[handoffs/20261116_flow_price_first_day.md](handoffs/20261116_flow_price_first_day.md).
Remaining frozen folds continue unchanged; no threshold or target adjusted.
<!-- /JOINT_FLOW_FIRST_DAY_20261116 -->

<!-- STOP_EV_MINUTES_20261116 -->
## 2026-11-16 STOP_EV later-minute comparison: complete

As of 2026-11-16T07:34:10.553138+00:00. Full continuous replay through the
five-minute contract on five consumed dates (Oct 27, Oct 31, Nov 1–3), 1,434
common markets; six Oct31 boundary markets excluded. Frozen corrected-v3
STOP_EV, placement 58 ms / cancellation 37 ms, review 50 ms, M50 / queue M, six 30-share rungs
per side, no cap/cooldown or inventory-policy change. Orders and inventory
carry across minute boundaries; quoting stops at 299.8 s; tail ends at 300 s.
TOP5 = per-date largest raw maker volume during 0–240 s on the same markets,
with the same M50/imputation valuation. Observed vs simulated fills remain
different populations. No inference, untouched validation or promotion.

Pooled one-second markout c/share, minutes 1–5:
STOP_EV [0.501583, 0.077704, 0.153028, 0.044674, 0.356993];
TOP5 [0.378843, 0.179801, 0.161190, 0.007432, 0.381916].
STOP_EV five-second markouts [0.633491, -0.118, 0.254, -0.451, 0.188].
The first-minute advantage does not transfer consistently. In minutes 2 and 4,
initial edge of 1.028 / 1.304 c loses 0.950 / 1.259 c within 1 s; only 2/5 days have
positive STOP_EV 1s markout. At-best STOP_EV is negative in minutes 2–4
(-0.085/-0.122/-0.166c), versus positive TOP5 (+0.146/+0.113/+0.053c).
First-minute WS-only ranking reverses: STOP_EV 0.438 c versus TOP5 0.557 c;
do not interpret the pooled first-minute ranking as live maker superiority.
Full-contract volume: 348,913 simulated shares vs14,347,607 TOP5 (41.12x).
Minute 5 horizon coverage differs: STOP_EV 98.05% / 86.28% at 1 s / 5 s vs
TOP5 99.84% / 98.65%. No expired horizon is replaced with an endpoint mark.

Later phases were not in first-minute training. Eligible known-book rows
fall to 58.89% of scheduled steps in minute 5, while all scheduled base rows
exist and missing cells among eligible rows stay below 0.016% in minutes2–5.
This is a transfer weakness, not proof that training coverage alone causes
loss. Filled orders aged >=500 ms have better observed values, but that is
survival-conditioned and does not validate a fixed wait or blanket keep rule.
Inventory remains separate: terminal marked P&L -$964.95; passive settlement
-$4,143.34; mean absolute ending position 22.41 → 107.81 shares from minute 1 → 5.
Maker fill-basket settlement is not their account P&L.

All 1,434 first-minute feature/replay controls and continuous-prefix controls
passed; 3,097,373 exported fills reconcile to engine, raw books and minute
values. Raw maker legs: 3,064,772 = retained 3,060,620 + 4,137 before start
 + 15 at/after expiry under M50. Positive and known-bad audit controls passed.
Active freeze v3 (f06356ac / source 70ed45d8) supersedes two output-serialization
failures, preserving old freezes/partial outputs; no policy/valuation change.
Results 5fc4a7ea merged to mm-research at d5a31aee; merged freeze/schema verified.
Shared dirty files preserved. Single core 8; all jobs finished.

Report: handoffs/20261116_stop_ev_minutes.md. Results/chart/audit:
reviews/stop_ev_minutes_20261116/results_v3/; full ledgers:
data/predict_fun/research/stop_ev_minutes_20261116_v3/.
Report JSON SHA256: 2930150307aeabd26f414075d43d89034c785ae0d2ca51b3af9440ec7d0df47d.
Next: diagnose minutes 2–4 adverse at-best fills with phase-appropriate
coverage and consistent timestamp sources; replay any changed policy rather
than treating subset accounting or a selected minute restriction as a gain.

Follow-up availability diagnosis (source review of unchanged frozen artifacts):
first-minute neither/one/both-side time = 76.99% / 19.64% / 3.37%.
Same legacy 40/22 ms control: KEEP_ALL both 99.51%, STOP_EV 2.69%;
zero order delays only raise STOP_EV both to 3.75% (zero all: 3.86%).
Policy pulls/blocks entry on a negative local score at every 50 ms review,
with the same zero cutoff and no switching-cost/uncertainty margin. Queue
state is an input; longer-term preservation/replacement value and portfolio
inventory are not in the objective. Entry reuses the resting-value model on
fresh state. Cooldown is zero, although causal confirmation/placement and
same-price holds add downtime. Score magnitude/persistence and per-cause
empty-time shares were not retained, so unnecessary flicker is not quantified.
Full source-grounded explanation and duration partition in the report's
"Why two-sided quoting remains low" section. No policy change or new replay.
<!-- /STOP_EV_MINUTES_20261116 -->

<!-- STRATEGY_SCORECARD_20261116 -->
## 2026-11-16 Common strategy scorecard: complete and independently audited

User requested distinct strategy names and common spread, markout and settlement
metrics. Source 7f0ab3a7, freeze 819e59fe, results/docs d365caa5, merged to
mm-research at 141f2014. No model, threshold or policy change. Canonical IDs:
KEEP_ALL, FILL_GUARD, SWEEP_GUARD, ORDER_EV, STOP_EV, ARRIVAL_EV, FUTURE_ENTRY.
Clock settings are separate; the older QR250/recalibrated study is not QR50.
Guide: predictfun/STRATEGIES.md. Full tables, interpretation and chart:
predictfun/handoffs/20261116_strategy_scorecard.md.

As of 2026-11-16T05:21:47.766093+00:00: ten strategy/clock cases, each with
1,434 first-minute windows across Oct27, Oct31, Nov1-3 (six Oct31 boundary
exclusions), all fills retained. All 14,340 prior strategy-window outputs
reproduced. Raw-source audit completed 2026-11-16T05:22:42.399902+00:00:
259,723 fill records, 124 book-file identities, five settlement registries;
pre-fill prices, modeled fill clocks, four markouts, terminal cash/inventory
and independent Up/Down payouts pass. Positive and known-bad controls pass.

CRITICAL VALUATION DISTINCTION: the earlier positive strategy P&L is marked at
60.2s, not settled profit. At recorded58 (place58/cancel37), STOP_EV captures
+1.124c/share initially, +0.502c/share after1s, +$159.56 terminal but -$735.99
settled; settlement carry is -$895.54. ARRIVAL_EV: +1.151c initial, +0.137c
at1s, +$26.81 terminal, -$747.70 settled. FUTURE_ENTRY is noncausal:
+$488.18 terminal, -$1099.83 settled. STOP_EV zero_all: +$820.92 terminal,
-$307.49 settled. Every STOP_EV clock is settlement-negative on these dates.
These are five-date dollar totals, not daily averages. Settlement holds only
residual inventory after first-minute quoting; no further trading or active
unwind is modeled. Positive short-horizon markouts do not settle the inventory
management question. SWEEP_GUARD's +$61.88 settlement result offsets -$805.51
terminal with +$867.39 carry; it still has negative1s markout.

At recorded58, STOP_EV any/both-side physical quote availability is
23.01%/3.37%, versus ARRIVAL_EV26.78%/3.25%. Orders/guard pulls are
189,968/174,669 versus245,475/227,546; volume48,173 versus26,519 shares.
Guard pulls exclude routine price/end cancellations. Spread is a signed
pre-fill-mid execution-edge proxy; spread+subsequent mid movement=markout.
New markouts use modeled fill time (anchor minus50ms); original anchor-based
markouts also reproduce and remain separately named.

User interpretation recorded after review (f3673c42): keep short-horizon
execution quality and the missing inventory-management layer separate.
The scored replay has cap=None/mode=none and passive residual holding;
settlement losses do not erase positive short-horizon markouts, and inventory
management has not yet been tested as a remedy. Prediction priority remains
the weak ARRIVAL_EV retained edge: initial +1.151c/share plus -1.014c of
1s midpoint movement leaves +0.137c/share, versus +0.502c for STOP_EV at the
same 58/37ms clock and +1.131c for zero_all. The 0.137 figure is a 1s
markout, not initial spread. Same-clock STOP_EV is the direct comparator;
zero_all also changes feeds/cancels/notifications and creates different fills,
so its full gap is not purely entry-forecast error. No new fit, rerun or
inventory policy was authorized or launched by this recording update.

All cases: review50ms, M50, queueM/unknown-depth-zero, six30-share rungs per
side, no cap or fixed cooldown. Gross simulated accounting, no added fees or
rewards; consumed data, no inference, policy promotion or live-profit claim.
Fill/timing realism remains an external limitation. Initial audit development
fixed scalar up_index handling before publication; no frozen replay/result
was changed. Full ledgers: data/predict_fun/research/strategy_scorecard_20261116_v1/.
Results, CSVs, audit and chart: predictfun/reviews/strategy_scorecard_20261116/results_v1/.
Single Codex/core8 run finished; no scorecard process remains. Maximum daily
replay RSS was1396MiB; data disk stayed460GiB free. Existing shared edits preserved.
<!-- /STRATEGY_SCORECARD_20261116 -->

<!-- ENTRY_ARRIVAL_20261116 -->
## 2026-11-16 Entry arrival forecast complete: better score error, worse trading value

As of 2026-11-16T03:35:42.541848+00:00; nine consumed build dates / 387,535 neutral
placement generations. Test dates 20261027, 20261031, 20261101, 20261102,
20261103: 203,153 neutral placements, 203,114 scored targets; 191,442
supported, 11,672 activation rejections retained at zero, 39 missing-book
statuses. Economic replay: 1,434 first-minute windows, six Oct31 boundary
exclusions, all fills. This is chronological development evidence, not
untouched/full-day/live validation.

Same frozen v3 teachers as the positive zero-delay example, no teacher
optimization. Separate bid/ask LightGBM residual forecasts from 83 current
fields plus current score; exact current absolute price at activation t+58ms.
One recipe / ten side-fold fits / no threshold search. Train only on each
teacher fold's original earlier days, calibration date unused. Replay at
place58/cancel37, notice100, review50, M50 queueM, six rungs x30/side;
existing cancellation guard unchanged. No cancellation forecast in this test.

Pooled marked value: existing $+159.56, future-informed entry
$+488.18, causal forecast $+26.81; forecast change
$-132.74, better on 1/5 dates. Cents/share
+0.3312 / +0.7135 / +0.1011.
Forecast teacher MAE 3.8204 -> 2.9280 c/order; weighted
wrong-sign teacher value 38676.08 -> 14797.43 c.
These are proxy score errors, not realized profit or proof of useful entries.

Post-hoc matched-post-count current-score comparator: forecast ranking wins
5/5 dates, but selected teacher value is negative on 3/5; pooled
-1339.89 c. Always-wait teacher disagreement 13457.55 c is lower than the
forecast. Fixed first12 registry windows/date (60 total): forecast-selected
submissions average +0.2108 c predicted versus -0.2582 c arrival teacher;
75.42% have negative arrival teacher scores (not realized loss frequency).
Guard pulls 8,684/11,085 still-exposed forecast orders at first review versus
3,885/6,819 existing. Full replay posts 245,475 vs189,968 orders and fills
26,519 vs48,173 shares. Selected-state calibration and entry/guard disagreement
remain issues; their causal PnL attribution is not established. WS-timed and
age>=100ms attribution also underperform; E2 clocks alone do not explain it.

Checks pass: 1,434 baseline window reproductions, all five uncached trajectory
controls, lane/terminal accounting, 15 teacher identities, all saved prediction
rederivations, exact fixed-price/58ms target, 63,850 client-state comparisons,
positive and known-bad controls. Student-only 12-quote CPU inference p95
0.1313ms (500 calls), not measured end-to-end latency or added replay delay.
The arrival diagnostic is nondeployable, not the whole zero-delay policy or
an attainable upper bound; zero rejection scores can trigger futile requests.
M0/M250, queueL, B1a weighting and untouched validation are not tested here.
No strategy promotion. Next experiment: repair selected-state post/wait
calibration and value consistency with the continuing guard before teacher
optimization; this next experiment has not been run.

Source 1b94ec80; superseding freeze 3ce50516 (v1 memory stop before results,
same recipe; incomplete v1 retained). Results/audit 459a94a0, merged into
mm-research as 33ee3ea3. Review: handoffs/20261116_entry_arrival_review.md.
Receipts: reviews/entry_arrival_20261116/results_v1/report.json and audit_v1.json.
Data/models: data/predict_fun/research/entry_arrival_20261116_v2/.
<!-- /ENTRY_ARRIVAL_20261116 -->

<!-- EV_LAG_GAP_20261116 -->
## 2026-11-16 Recorded latency materially weakens full EV; anticipation remains untested

Complete as of 2026-11-16T01:57:35.556172+00:00: same 1,434 first-minute windows on
five consumed dates (10-27, 10-31, 11-01..03), six October 31 boundary
exclusions, all fills. Source 06fb7d77, freeze 37d61a9d, results f54795de,
integration 193e0440. Full v3 EV only; placement/cancel 40/22 versus the
previously recorded medians 58/37 ms. All other clocks, models, M50 tape,
50 ms review/fresh-entry grid and queue assumptions fixed. No new fits.

40/22: $+397.10, +0.9259c/share, 42,890 shares.
58/37: $+159.56, +0.3312c/share, 48,173 shares.
Value falls 59.82% despite
12.32% more shares. Four dates positive, but
best date 10-27 contributes $+200.40; other four
sum to $-40.85. All dates retained. Prior
same-policy full modeled zero delay +$820.92: gap to medians +$661.36.
These are simulated terminal marks, not whole-day/live/untouched profits.

Verified mechanism: an order activates at 40 ms and first gets the EV guard
at 50 ms (age 10); at 58 ms it first gets the guard at 100 ms (age 42);
zero placement gets first review at 50 ms (age 50). This establishes grid
interaction, not its PnL share. Pending EV review is absent. Timing/queue
assumptions and jitter remain unvalidated by this median-only diagnostic.

Correction to earlier priority: selected inventory losses did not establish
inventory control as the biggest lever. Baseline terminal minus +1s mark
is +$46.50; medians -$92.21; full zero -$148.48. Mark differences are not
executable exit gains. LGBM architecture is not shown to be the main gap.
The keep-value target still doubles as fresh-entry value and omits priced
queue continuation. Its contribution to losses has not been isolated.

Next focused test: bounded per-order act-now vs act-50/100ms-later value,
separate post and cancel, realistic clocks held fixed; explicitly noncausal
lookahead diagnostic then causal forecast. Zero latency proves opportunity,
not predictability. No new forecast or oracle was tested here.

Every baseline window reproduced; 6188 independent
state comparisons and 10 trajectory controls
pass, all source/input identities and accounting checked, planted errors
refused. Review: handoffs/20261116_ev_lag_gap_review.md. Evidence:
reviews/ev_lag_gap_20261116/results_v1/report.json and interpretation_v1.json.
<!-- /EV_LAG_GAP_20261116 -->

<!-- STOP_EV_LATENCY_20261115 -->
## 2026-11-15 Latency matters; full EV earns selectively, churn and inventory remain

COMPLETE as of 2026-11-15T18:58:55.527073+00:00: 1,434 first-minute windows on five
consumed dates, 28,680 rule-clock replays, all fills included. Six established
October 31 boundary windows excluded. Source c7bc4aca, freeze 30b92397,
results 26803af4, integration ebce46a3. Corrected v3 EV/B2/QR heads; saved v6
MD benchmark. Fresh gates and review every 50 ms, 6 x 30 shares per side,
no cap or retry timer. No new fits, threshold search or policy promotion.

Five-date EV trading value: existing replay delays +$397.10 / +0.9259c per
share / 42,890 shares; zero order/notice delay +$642.44 / +0.9252c / 69,439;
zero modeled feed + order delay +$820.92 / +0.9612c / 85,402. Positive dates
4/5, 5/5 and 3/5. Full zero helps 3/5 dates and hurts the last two; its gain
is chiefly more captured volume (1.991x), not much more value/share (1.038x).
The hypothesis that the model cannot earn even without latency is not
supported by this replay. It is not live or untouched validation.

Same-environment rules: existing-delay B2 -$219.70, QR -$818.39, MD1000
-$805.51; full zero B2 -$265.18, QR -$0.19, MD1000 -$65.16. EV/B2 control
supports further use of market inputs, but endogenous exposures differ;
no matched-retention causal skill claim. QR keeps prior fixed thresholds.
Trade-time M0 sensitivity takes full-zero EV to +$913.24, QR to +$478.74,
MD1000 to +$306.08: physical timestamp/queue review remains material.

EV +1s markout is positive on every date in all clocks. Full-zero Nov 2/3
+1s values +$132.45/+$225.88 become -$8.37/-$38.42 at the terminal mark;
later price moves erase short-horizon gains. Maximum net inventory reaches
1,579.71 shares without a cap. Queue retention is still poor: pulls/orders
92.98% -> 92.40%; mean rung exposure 2.82% -> 3.69%, touch rung 2.77% ->
4.18%. These are per-rung measures, not any-order uptime. At cutoff zero,
EV sign is conditional-value sign whenever P(fill)>0: tiny expected losses
can trigger pulls without pricing surrendered queue position.

292,978 independent sampled state comparisons, 60 cached/uncached trajectory
comparisons, all lane/terminal/input checks, five frozen source/fit checks
and 20-cell independent reconciliation pass; planted errors refused.
One core, 4,559.55 s, peak RSS 1,364.02 MiB. Interpretation v4 supersedes
v3's verification summary with computed artifact checks; numbers unchanged.
Next: separate entry and resting-order targets; price queue/re-entry value
and inventory exposure, while the other session verifies physical replay.
No fixed cooldown implied. Review: handoffs/20261115_stop_ev_latency_review.md.
Evidence: reviews/stop_ev_latency_20261115/report.json, attribution_v3.json,
interpretation_v4.json and receipt_*_v3.json.
<!-- /STOP_EV_LATENCY_20261115 -->


<!-- STOP_EV_DYNAMICS_SCALE_20261115 -->
## 2026-11-15 Dynamics exist; marginal scaling does not explain most severe misses

As of 17:01:13Z, nine consumed dates / 149,658 certified actions profiled;
five existing test folds / 81,630 actions, 7,620 fills, 1,014 severe outcomes.
83 current inputs + 22 predefined context/history descriptors; 40 severe
separation diagnostics, all reported. Source 73203849, freeze 79a11db1,
results integration eccbf302. No fits, new policy or protected data.

Current inputs include net OFI, depth/price changes, level ages and relative
activity. They omit much of gross flow and fixed-price replenishment paths.
Zero infinite current fields. None of 87 raw-kept severe cases has a finite
input beyond prior training min/max; only 6 cross a training 0.1/99.9% tail.
This does not rule out joint/regime shift, missingness or timing issues.
Largest absolute 1% of outcomes accounts for 65.45-82.02% of test EV squared
error; v2 L2 already weights tails heavily. Do not trim real losses.

Extra cached histories show modest/unstable severe separation after matching
order state and score bands. Depletion/(remaining+shown) has inverse AUC
0.428, 2,748 matched fills; not a cancellation rule. Existing relative queue
AUC 0.585, 4,083 matched fills. Strict subset has 421 fills / 23 severe;
conditional-history comparisons often cover only 5 fills. Fixed-price 1s
history available for 48,695/81,630 actions. Proposed net-flow/median-net-flow
normalization is ill-conditioned (up to 1.25e15), rejected; it is NOT a current
model input. Next: stable gross-flow/replenishment/short-volatility block,
scale-support indicators, paired ablation and severe-risk calibration.

Positive/refusal controls and source/prediction identities pass. One core,
69 s, 619 MiB. Review: handoffs/20261115_stop_ev_dynamics_scale_review.md;
full evidence: reviews/stop_ev_dynamics_20261115/report_v1.json. All results
descriptive on consumed data; no established model or portfolio improvement.
<!-- /STOP_EV_DYNAMICS_SCALE_20261115 -->

<!-- STOP_EV_ECONOMIC_LAYER_20261115 -->
## 2026-11-15 Per-order economic correction avoids some losses; no tested variant is profitable

As of 16:29:13Z, five consumed test dates / 81,630 primary neutral actions
(7,620 filled), saved LGBM heads unchanged. Four earlier-reserved-day
calibration layers plus raw, three fixed keep-margin sensitivities = 15
variants. Corrections use ALL actions, including no-fills; no tail trimming.
Source 1183afef, freeze f6b82170, integration 78d5b0cd.

Raw nonnegative set: 15,681 actions / 1,121 fills, forecast +$136.56 versus
-$117.57 local value. Good/bad fills 545/573; mean +34.63/-53.45 c/order.
At-price +$64.55, through-price -$182.12. Filled-value term is 91.48% of
retained-set overprediction (identity, not causal attribution).

Side x queue x edge correction at zero cutoff: 9,846 actions / 810 fills,
-$24.67; preserves 79.78% of raw good value, 42.79% less gross loss. At equal
retention counts it beats raw by $25.93, positive 5/5 dates. Highlighted after
inspection, not promoted. It removes 40/87 raw-kept calibration-defined tail
cases ($83.37) but misses 47 ($85.69). Order + pressure gives -$37.64 and
-$0.21 vs order-only at its own counts. This pressure representation adds
little; no general information-ceiling claim.

All 15 variants retain negative pooled local value. Primary pressure + 0.1c
margin retains 59,153 actions / -$811.32; fails declared screen (positive
kept value 0/5, vs matched order-only 3/5), so no new sequential replay.
Margins are sensitivities, not measured queue value. Strict subset: raw
zero-cutoff +$16.76 on 3,368; order correction +$10.67 on 2,251. No uptime,
churn, portfolio or untouched-validation improvement claimed. The existing
activity-only replay is separately reconciled; young-order losses are age
attribution, not a measured causal churn cost.

Both saved heads and calibration reload exact; identity/chronology/label
checks and planted controls pass, known-bad inputs refused. One core, 14s,
324 MiB. Prepared consumed data only. Review:
handoffs/20261115_stop_ev_economic_layer_review.md; evidence:
reviews/stop_ev_economic_layer_20261115/interpretation_v1.json. Remaining
question: improve severe-loss discrimination or measure queue continuation
value; arbitrary pressure penalties/keep margins have not repaired the edge.
<!-- /STOP_EV_ECONOMIC_LAYER_20261115 -->

<!-- FILL_INPUT_SEPARATION_20261115 -->
## 2026-11-15 Inputs distinguish harmful fills modestly; pressure and queue deserve the next check

As of 15:59:26Z, five consumed dates / 81,630 certified-estimated actions:
7,620 filled (2,561 good, 5,027 bad, 32 zero). No new fit or horizon change.
All 83 inputs independently rebuilt from stored event-derived rows and known
order state over 265,373 actions / nine dates: 22,025,959 fields exact,
including times/signs/scaling. Collector tape was not rebuilt; physical feed
and estimated trade timing remain unresolved by this reconstruction check.

Good/bad conditional AUC, matching day/side/rung/edge/fill-probability bands:
queue ahead 0.587 (6,428 covered fills), Binance depth OFI 0.594 and Predict
OFI 0.580 (6,519 each), fair deficit 0.504 (5,323). Adding hour preserves the
queue/OFI associations. Strict timing-invariant evidence is weaker for OFI
(AUC 0.525/0.530, 413 nonzero fills); queue AUC 0.596 (411). All 88 scores
reported; no significance or information-ceiling claim. Near-zero filtering
barely changes the main readings.

Four frozen all-action rules, with exact matched-count analytic expectations:
fair-price-below-order has -$83.38 incremental avoidance; adverse fair move
exceeding edge +$37.88 (2,095 flagged), thin adverse book +$67.00 (10,034).
The latter two have positive incremental avoidance on 5/5 dates, descriptive
only. Every rule leaves negative unflagged local value. No policy promoted.
Next input question: pressure x queue x quote cushion, with freshness and
persistence; the shorter-horizon proposal is not established as the best test.
The other session's committed replay reviews every 250 ms (50 ms grid), so a
future incremental-exposure target must use actual review cadence.

Source af087fdb, freeze 331a8279; integration 4266da46. Controls pass and
known-bad inputs refused. One core / 152 s / 794 MiB. Review:
handoffs/20261115_fill_input_separation_review.md; evidence:
reviews/fill_input_separation_20261115/readings_v1.json. Consumed data only;
no protected data, model fitting, active guard or other-session job changes.
<!-- /FILL_INPUT_SEPARATION_20261115 -->

<!-- STOP_EV_MODEL_CHOICE_20261115 -->
## 2026-11-15 Controlled model comparison favors retaining the hurdle benchmark

As of 15:31:29Z, five consumed test days / 81,630 certified-estimated actions
(7,620 filled): four setups, each raw + one reserved-day mean-offset
calibration; eight variants, no parameter search. Original LGBM hurdle versus
direct LGBM, at-price + through-price LGBM and Extra Trees (one fixed setup).
Same inputs/labels/folds; control predictions and training matrices exact.
Hurdle MSE beats all three alternatives on all five days. At identical group
counts (17,585 selected actions), local value is -$148.73 / -$233.01 /
-$262.55 / -$155.98 respectively; order-only -$328.35. Hurdle and Extra Trees
beat order-only at matched counts all five days, but no raw setup is profitable.

Fill AUC 0.809-0.841; conditional filled-value R2 0.0007-0.0318. Calibration
reduces hurdle mean optimism 1.033 -> 0.320 c/action, but its 4,791 positive
selections lose $41.37. Calibrated Extra Trees makes $5.97 on only 1,115
selected actions (1.37%); this is not measured quote uptime or a promoted
replacement. No controlled evidence here for switching model families.

Target review: agreed one-second neutral local EV is coherent, but does not
isolate urgency before the next 50 ms recheck/cancel (about t+72 ms under
22 ms cancel latency). A shorter incremental-exposure target with good-fill
value, longer risk context and queue-priority costs is a PROPOSED next test;
no horizon or active policy changed. The current zero cutoff is diagnostic,
not the agreed stage-3 default-rest policy with a negative pull margin.

Qualification to the newer E2IZE interpretation: re-timing observed-WS groups
leaves actual E2 groups unchanged. Small mean effect in the selected invariant
subset does not establish timestamp validity for WS-missing trades. It is a
useful negative control, not proof that all E2-associated losses are physical.

Source d32b0ca1, freeze 266f3ee2; merge 10ca931a. All heads save/reload
exactly, positive controls pass and corrupted inputs refused. One core, 176 s,
519 MiB peak; prepared consumed data only. Review:
handoffs/20261115_stop_ev_model_choice_review.md; evidence:
reviews/stop_ev_model_choice_20261115/{report_v1,interpretation_v1}.json.
No new model promoted, protected data read, live code or T5v2 changes.
<!-- /STOP_EV_MODEL_CHOICE_20261115 -->

<!-- STOP_EV_TAIL_DISTRIBUTION_20261115 -->
## 2026-11-15 Tail losses and the training/forward gap independently checked

Distribution as of 15:05:27Z: 137,703 original-model test actions over five
consumed days. Tail threshold fixed to each training first percentile:
1,779 test tail actions; highest-risk 10% contains 39.1% (Huber) / 39.4% (L2),
versus 12.2% / 12.5% expected after matching day/hour/side/rung. Descriptive
ranking only, not a deployable threshold or proof those losses are avoidable.
V2 comparator supersedes v1 by also matching hour; both receipts retained.

Test fill frequency falls every fold; filled size rises modestly but cost
per filled share worsens. Side/rung/price/sigma matching leaves worse
within-cell outcomes all five days. Matching filled size/source additionally
leaves 76-94% of the last four days' matched gap within groups. These are
coarse descriptive controls, not causal identification. Marginal out-of-range
features affect 0.062-4.391% of test actions; not wholesale unseen ranges,
but joint support and unmeasured regime changes remain unresolved.

Saved v2 heads independently replayed at 15:05:47Z (81,630 certified test
actions): all keys, labels, matrices and predictions exact. Training IC
0.204-0.224 is IN-SAMPLE; intermediate reserved-day IC 0.080-0.133 and test
0.081-0.129. The code saves the reserved day's predictions but fits no value
recalibrator. V2 positive set: 15,681 actions, -$117.57 local value, loses
on four of five days. Positive gain vs keep-all is not profitable kept value.

Keep tails in the EV target; conditional expected tail cost matters. Physical
E2 timing, representative conditional coverage and forward calibration are
still unresolved. This does not select a new model or run the other session's
pending T5v2. Controls pass, three prediction corruptions refused. Sources
23eb4c3e / freeze 60732c8e; integration 694ae73e.
Review: handoffs/20261115_stop_ev_tail_distribution_review.md
Evidence: reviews/stop_ev_distribution_20261115/ (report_v2,
generalization_v1, interpretation_v1). No raw/protected reads or new fits.
<!-- /STOP_EV_TAIL_DISTRIBUTION_20261115 -->

<!-- STOP_EV_PERFORMANCE_CAUSES_20261115 -->
## 2026-11-15 Controlled cause analysis confirms loss-objective bias and remaining adverse-fill risk

As of 14:45:39Z, five consumed test days / 137,703 actions: original fold
predictions reproduced exactly. Changing ONLY Huber -> squared error reduces
average overprediction 1.985 -> 0.692 c/action (65.2%, better all days). On the
original top decile (13,771 actions), optimism improves only 19.4%. Both heads'
own positive sets lose: Huber 9,727 actions -$55.41; squared error 17,558 actions
-$82.76. No replacement model selected. This isolates objective choice on v1
labels; it does NOT evaluate the newly committed certified-population v2.

For the original kept set, 93.4% of residual decomposition is filled-value error
(an accounting identity, not independent causal attribution). At-price +$85.12
vs through-price -$140.54. Worst 1% of all actions contribute 50.5% of gross
losses. Test filled-value means are worse than their training samples all five
folds; this is outcome shift, not proof of unseen input support.

Timing audit at 14:46:05Z verifies nine-day E2SEP scenario means -4.159 / -3.053 /
-2.147 c at -250 / 0 / +250 ms, n=268,756 / 265,373 / 266,011. Populations change;
these are not paired causal effects or physical timing truth. All 18,911 strict
nominal actions retain keys/times/values under both shifts. Four model-data and
three timing-audit corruptions refused; saved model heads reload identically.

Source c69a6431, freeze d36e022b, merge 9a642ab7. Review:
handoffs/20261115_stop_ev_performance_causes.md; evidence:
reviews/stop_ev_causes_20261115/ (report_v1, interpretation_v1, timing_v1).
No active pipeline changes or protected raw reads. Other session's b80765a1
landed during this work and addresses target/certificate/validation issues in
code; this study does not establish that v2 fixes the remaining losses.
<!-- /STOP_EV_PERFORMANCE_CAUSES_20261115 -->

<!-- STOP_EV_LATEST_COMMIT_REVIEW_20261115 -->
## 2026-11-15 Model and E2SEP review: validity/target issues remain

Reviewed stage-2 commits through f3fb7e3b and new E2SEP 0b7e30cd. Saved-file
check as of 14:35:33Z reproduces published metrics (source 14:00:57Z; five
consumed test days, 137,703 actions); 3 planted corruptions refused. No model,
policy, label or running E2SEP source changed by this review.

High-priority findings: (1) Huber estimates a robust location, not the mean
required by EV; top decile n=13,771 forecasts +0.4345 c but realizes -0.5266 c.
(2) 56,073 / 137,703 model test actions lack the new estimated-timing
certificate; certified overlap values match exactly. Even 993 / 4,572 reported
strict-WS actions lack the missing-timing certificate (not measured errors).
(3) Oct 31 / Nov 3 fail the original T5 gate; the report reinterprets them under
a post hoc one-sided gate, with only 10 draws rather than the required 200.
(4) E2SEP's future WS-REACHED group does not remove prior E2 queue dependence:
a synthetic earlier E2 shift changes its local value +5 c -> 0 at 14:36:46Z.

Additional issues: R950 compares changing populations; E2SEP source manifest
omits its own builder; exact joins omit decision time/uniqueness; model fitting
saves predictions but not fitted heads or input hashes. Keep MODEL-READY as
exploratory ranking output, not proof that an EV-driven policy is ready.
Read handoffs/20261115_stop_ev_latest_commit_review.md before integration.
Evidence: reviews/stop_ev_model_commit_review_20261115/receipt_v2.json and
e2sep_v1.json; review merge af9478e7. Existing experiments remain untouched.
<!-- /STOP_EV_LATEST_COMMIT_REVIEW_20261115 -->

<!-- STOP_EV_TIMING_COVERAGE_20261115 -->
## 2026-11-15 Timing coverage improved with a side-prefix certificate; historical audit passes

As of 14:02:20Z, nine consumed days / 393,154 neutral probes per variant:
strict eligible 2,809 -> 18,911; conditional E2 point-anchor eligible
72,255 -> 149,658. Development Oct 23–26 / 187,384 probes: strict
969 -> 7,337; estimated 30,076 -> 68,028. These are label coverage counts,
not quote uptime, physical timing validation or model-performance results.
All 75,064 baseline label/feature comparisons match; 9 synthetic checks pass;
5 saved-artifact corruptions are refused. Sources/raw inputs and artifact
hashes reconcile. Full exclusions and bid/ask/day counts are in audit_v2.json.

The filter proves missing/E2 events cannot affect any accepted focal-side order
before the label horizon, including earlier queue drain, partial fills and
order births. Opposite-side independence holds only for the uncapped neutral
reference with fixed external books. Missing timestamps stay unbounded;
strict E2 +/-250 ms bounds remain assumptions. Prior uncertainty and selected
coverage remain unresolved. No actual exchange fill claim.

CAUTION for the active model session: future-only/focal-price filtering can
miss earlier state changes (three synthetic counterexamples). Its 265,373
admissions include 115,715 lacking this certificate; this is NOT a measured
mislabel rate. Keep that user-approved population as a qualified sensitivity.
No active model sources, inputs or fitting jobs were changed here.

New labels: data/predict_fun/research/stop_ev_timing_certified_20261115_v1/.
Do not use certificate/status columns as model inputs. A subsequent experiment
needs an exact decision-time market join and explicit status/timing adapter;
these exports omit k/hour. See the handoff for integration/reproduction.
Review: handoffs/20261115_stop_ev_timing_coverage.md.
Evidence: reviews/stop_ev_timing_20261115/current.json (audit_v2 extends v1).
Builder f0682872; freeze 3bb6773f; checker 1e6c71d2; result merge 79e8f13d.
<!-- /STOP_EV_TIMING_COVERAGE_20261115 -->

<!-- STOP_EV_ACCOUNTING_STATUS_20261115 -->
## 2026-11-15 Historical STOP-EV primary accounting audited: no new defect found

As of 13:37:11Z, all 393,154 saved neutral probes were audited in both timing
variants across nine consumed dates. The 72,255 eligible estimated-timing
labels match E9 counts; day receipts have zero E9 mismatches/ledger failures.
Saved quantity, residual, component, normalization, null-status and unique-key
checks pass. Source identities match. Five planted corruptions are refused.

Strict development coverage remains only 969 / 187,384 probes; estimated timing
has 30,076. Timing/selection and actual fill realism remain open. E7's older
single-order diagnostics (including their mark freshness convention) must not
replace primary order labels. Raw maker identities behind equal-content trade
flags were not independently re-read in this audit. No model/performance claim.
Review: handoffs/20261115_stop_ev_accounting_status.md; artifact:
reviews/stop_ev_accounting_status_20261115/receipt_v1.json. Checker c677eef8.
<!-- /STOP_EV_ACCOUNTING_STATUS_20261115 -->

<!-- STOP_EV_ACCOUNTING_FIX_20261115 -->
## 2026-11-15 STOP-EV accounting fixed and integrated; synthetic checks pass

User authorized resolving the accounting issues. `pf_stop_ev_accounting.py`
uses the corrected joint neutral replay's per-order tranches, shared leg
quantity and partial remainder. It excludes common cancellation-latency fills,
marks each later tranche using valid raw quotes, separates client-known inputs
from outcomes, retains invalid timing/book/mark data as statuses, and evaluates
unique actions with matched nulls. The one-second neutral continuation is
explicit; policy decisions can still repeat every 50 ms without a retry timer.

Source c04370d6, code integration f373310b, receipts integrated bf57feff.
All 16 accounting checks passed as of 2026-11-15T12:54:55Z. Builder integration
passed at 12:55:32Z on 06f80178, catching all nine planted errors. The other
session's builder now uses the adapter for primary neutral-generation labels,
independent E9 reconciliation, explicit statuses and source-hash guards.
See handoffs/20261115_stop_ev_accounting_fix.md and
reviews/stop_ev_accounting_20261115/receipt_v2.json (v1 retained).

Next: validate historical coverage/exclusion counts and the known-time market
feature join, then fit on regenerated labels. These checks establish accounting
correctness on synthetic cases; no historical or economic improvement claim.
The pre-existing entry experiment was resumed and its runner records all stages
complete at 12:54:58Z; its performance report has not been reviewed in this fix.
<!-- /STOP_EV_ACCOUNTING_FIX_20261115 -->

<!-- STOP_EV_PREBUILD_REVIEW_20261115 -->
## 2026-11-15 Revised Stop EV design has label issues before fitting

Review of cae5c88f sections 7-8: direct local EV and data-first staging are
improvements, but window-average markouts can erase front/back queue value;
any through leg still assigns a full residual fill; one-second exposure versus
50-ms continuation is undefined; partial remaining size is unsupported; and
the decision gate still uses unlike percentages/overlapping states. Top-maker
signs must be descriptive comparisons, not data sanity pass conditions.

No STOP-EV builder/dataset/model was visible at this review snapshot; actual
implementation quality is unverified. Pooled side-aligned training with a side
indicator is a permissible design choice, subject to per-side EV checks.
New work must explicitly import the corrected queue lane, preserve causal q/Z,
propagate missing timing to action validity and rebuild affected references.
See handoffs/20261115_stop_ev_prebuild_review.md and
reviews/stop_ev_review_20261115/prebuild_v2.json. Review only; no running source
or the owning session's design was changed.
<!-- /STOP_EV_PREBUILD_REVIEW_20261115 -->

<!-- QUEUE_INITIALIZATION_FIX_20261115 -->
## 2026-11-15 Activation queue initialization fixed for new runs

New entry/STOP engines use the last snapshot at or before activation; later
additions no longer inflate initial queue ahead. Existing queue, partial fills,
repost acknowledgements and unknown-depth scenarios are preserved. The new
pf_queue_activation_replay.py commands explicitly route to corrected engines
and use separate output namespaces. Historical commands and running frozen
experiments retain the old behavior; no completed result is relabelled.

Source/integration 07f287be / a815aa8a. All 12 synthetic tests pass as of
2026-11-15T12:08:34Z, both sides and both engines, including known-bad legacy
controls and command routing. No historical performance rerun or refit yet.
Retraining needs regenerated neutral references and labels. See
handoffs/20261115_queue_initialization_fix.md and
reviews/queue_initialization_20261115/current.json for commands and evidence.
<!-- /QUEUE_INITIALIZATION_FIX_20261115 -->

<!-- STOP_EV_REVIEW_20261115 -->
## 2026-11-15 Stop EV design reviewed before implementation

Read-only review of the other session's design and latest completed STOP-PLAY
v6 receipts. Economic objective is better aligned with profitable queue
retention, but implementation needs quantity conservation, joint fill-value
labels, a distinction between book movement and execution, causal q/remaining-Z
inputs, cancellation-prefix accounting and action-level net-value evaluation.
Recommend one direct signed local keep-value head per side first. Entry remains
separate and evaluates the back of the queue; current resting priority can make
KEEP attractive when a new POST is not. No model or running source changed.

Review: handoffs/20261115_stop_ev_review.md; artifact identities and day-receipt
reconciliation: reviews/stop_ev_review_20261115/evidence.json. The review records
the completed result as of 11:24:12Z and qualifies its consumed-data, no-cap,
queue/timing assumptions. Original draft remains unchanged for its owning session.
<!-- /STOP_EV_REVIEW_20261115 -->

<!-- ENTRY_LOCAL_PREDICTION_20261115 -->
## 2026-11-15 Local entry prediction complete; strategy replay running

User requested a simpler model that avoids recursive downstream targets.
Compact single-order local value is fitted: 36 causal inputs, separate sides,
DIRECT one head versus FACTOR fill fraction plus fill-weighted movement. Count
focal fills over 5 s (bounded by session end), mark each tranche at fill+1 s;
these are measurements, not retry/cancel timers. Entry re-evaluates every 50 ms.
Separate frozen v6 keeper in replay; primitive labels still use neutral KEEP.

Evidence as of 2026-11-15T10:53:36Z: 27,669 eligible actions over seven consumed
label dates / 2,010 windows. Statuses: eligible 27,669, unsampled 65,889,
unreached 2,281, sealed 251 (six excluded windows). Chronological evaluation:
19,306 actions (bid 9,671 / ask 9,635), five consumed dates Oct 27/31, Nov 1/2/3.
DIRECT pooled error reduction versus edge/price/rung baseline is 2.0148% bid /
1.5084% ask; R2 versus prior training mean 0.00535 / 0.01109; both beat baseline
on 5/5 dates. FACTOR error reductions 0.9847% / 0.9242%. Gains are modest;
the changed target and denser evaluation prevent direct attribution versus the
old 9,871-action terminal study. No economic or forward-validation claim yet.

Model source/freeze 0d1b70e9 / cc929f01; runtime source/freeze c32f4197 / 9433f91b.
Checkpoint fc6208d1; integration 85de7ba4. All saved model/prediction/row hashes
verified. Faster inference passed 57,918 prediction comparisons and 24 complete
replay equivalence cases as of 11:02:51Z. Old slow replay explicitly superseded;
labels/models unchanged, prior artifacts retained. Full 30-share strategy replay
and 500-draw matched local tests finish automatically in core8.

Canonical reviews/entry_local_20261115/current.json; details
handoffs/20261115_entry_local_results.md. Authoritative status:
data/predict_fun/research/entry_local_20261115_v4/runner.json; final output
report/result.json under that directory. Service pf-entry-local-v4-20261115.service.
This is a checkpoint: inspect the runner before treating it as current status.
<!-- /ENTRY_LOCAL_PREDICTION_20261115 -->

<!-- ENTRY_REPAIR_COMPLETE_20261115 -->
## 2026-11-15 08:34:59 UTC Entry coverage and history study complete

All stages complete. Eligible labels 13,911 -> 27,669 over seven consumed days;
all 13,911 original features/targets/probe times match. Statuses: eligible
27,669, unsampled 65,889, unreached 2,281, sealed 251 (six windows). Fixed test:
9,871 actions, 4,990 bid /4,881 ask on five consumed chronological dates.

Dense all-history timing MSE improves 2.27% bid /2.38% ask versus sparse;
R2 remains -0.0557 /-0.0134 versus training means. Recent-two timing MSE improves
another 0.50% /1.14% pooled, but only two of four nontrivial days per side;
absolute POST favors all history. Zero of six 500-draw matched economic checks
pass; all selected absolute POST means negative. No promotion or forward claim.

Interpretation: sampling repair helps modestly; simply lengthening training is
not supported as the fix. Neutral KEEP continuation and terminal portfolio
spillovers remain target-design gaps relative to the intended selective keeper.
Capacity/regularization unchanged; causes not uniquely identified. The larger
size results were neutral baseline economics, not a combined learned policy.

Evidence 5a26b127; handoffs/20261115_entry_repair_results.md; canonical
reviews/entry_repair_20261115/current.json now points to completion.json and
full_result.json. All 60 model identities and 49 frozen sources verified;
all stages rc0, max full-run worker RSS 859 MiB. Older owned action-depth driver
resumed. Next experiment should freeze keeper/target alignment and model changes
separately, preserving this dense-data control; no new model launched here.
<!-- /ENTRY_REPAIR_COMPLETE_20261115 -->

<!-- ENTRY_REPAIR_SIZES_20261115 -->
## 2026-11-15 08:19 UTC Entry size results and denser coverage

Neutral POST/KEEP sizing completed: seven consumed dates, 2,010 included
windows, six sealed-lookback windows excluded, same 1,500-share cap. Original
queue assumption at 30/50/100 shares: mean resting time 15.33/15.89/17.02 s;
reposts 71,719/67,128/57,525; gross cents per filled share -1.850/-1.878/-1.917.
Both larger sizes worsen gross total P&L on all seven days under both queue
assumptions. Conservative queue treatment preserves the direction. Hard-cap
blocked decisions increase sharply with size; this includes cap/inventory
effects, not a pure partial-fill queue experiment. These are neutral replays,
not learned WAIT/POST or selective-keeper results; no fees/rewards/own impact.

Six completed dense days: eligible actions 11,918 -> 23,486; later generations
1,630 -> 13,198; all 11,918 old eligible labels/features/timestamps match exactly.
Statuses: eligible 23,486; unsampled 55,819; unreached 1,967; sealed 251. Last day
November 3 building after main driver resumed 08:19:03 UTC; fixed-evaluation
model fits follow. No new prediction-performance claim yet.

Evidence 383cd85b; handoffs/20261115_entry_size_early_results.md;
reviews/entry_repair_20261115/sizes_current.json. Source/inputs frozen separately
for this already-declared summary; full experiment unchanged.
<!-- /ENTRY_REPAIR_SIZES_20261115 -->

<!-- ENTRY_REPAIR_VALIDITY_20261115 -->
## 2026-11-15 07:10 UTC Entry validity complete and coverage build running

Seven consumed days complete: 2,010 included market windows, six sealed-lookback
windows excluded. All 3,982 predeclared action checks reproduce saved targets,
probe times and features; zero missing grid rows. All 30/50/100-share neutral
replays and both queue scenarios finished; size economics are not yet aggregated.
Maximum clock-shift difference from admissible parts is 0.004638671875 ms; the
retrospective clock and fill assumptions remain qualified.

Denser label construction is running (first day 224/288 windows at this snapshot).
No new fit completed yet. Current process remains healthy; the later training
history comparison is queued. Checkpoint evidence 3cd077a6:
reviews/entry_repair_20261115/validity_checkpoint.json. The running status is
still data/predict_fun/research/entry_repair_20261115_v2/runner.json.
<!-- /ENTRY_REPAIR_VALIDITY_20261115 -->

<!-- ENTRY_REPAIR_20261115 -->
## 2026-11-15 Entry repair and larger size study running

User accepted loader/label validity → representative coverage → controlled
training history → model changes, and requested larger sizes. Implemented and
frozen at ce6e645e / edca5c96: strict pre-read loader filtering; old-target and
feature reconciliation; denser later sampling preserving old ages; fixed-test
sparse/dense/history comparisons; 30/50/100-share neutral paths at the same
1,500-share cap and two unknown-queue assumptions. Eight synthetic controls and
the two-window smoke pass (28 eligible actions, all 10 old eligible actions
exact). Full study running in pf-entry-repair-20261115.service, core 8.

Current: reviews/entry_repair_20261115/current.json and
handoffs/20261115_entry_repair_progress.md. Runner:
data/predict_fun/research/entry_repair_20261115_v2/runner.json.
No performance/promotion claim. Clock reconstruction, simulator queue truth,
selective-keeper labels and size-specific learned entry models remain open.
Older owned supervisor 2900451 held; durable runner resumes it on exit.
<!-- /ENTRY_REPAIR_20261115 -->

<!-- ENTRY_TRAINING_ISSUES_20261115 -->
## 2026-11-15 — complete known entry-training issue register and coverage repair specification

User asks data versus training-window cause, repairability, and all current
training issues. Review only: no new labels, models or replay. Snapshot remains
2026-11-15T05:04:52Z, 9,871 evaluation actions on five consumed dates.
Coverage is mainly a dataset/sampling and admissible-date issue, not a rolling
window cap: initial generations sampled 1/2, later 1/32; only 2–6 comparable
training days. Proposed density comparison uses later 1/4, unchanged original
probe ages and evaluation actions, per-row probabilities and correct 2/4 train
versus 2/32 original evaluation weights. Specification only, not implemented.

15 issues span coverage/state scope; loader/upstream lineage; neutral-KEEP
continuation and terminal noise; unknown-depth queue and execution assumptions;
missing observations/proxy signals; model support/generalization; controlled
learning curves and full economic/forward validation. Two code paths verified:
entry builders do not enable SKIP_FOREIGN_PARTS before reads; place() can turn
unknown beyond-five-level queue into zero. The latter's effect on labels/P&L is
unmeasured. Neither establishes that future values entered eligible features.
Missingness-aware inputs do not fix execution-label assumptions. Downstream
future checks do not certify every upstream precomputed field.

Read-boundary disclosure: directory inventory exposed forward-family date names;
no forward file content/outcome was opened in this review. No fresh-validation
eligibility claim. Details and exact source bindings in the receipt.
Review: `handoffs/20261115_entry_training_issues_review.md`.
Receipt: `reviews/entry_training_issues_20261115/current.json`; evidence 7a4aa584.
Next: fix/qualify loader and label assumptions, freeze keeper scope, build denser
representative labels, isolate training-length effects, then model/portfolio tests.
<!-- /ENTRY_TRAINING_ISSUES_20261115 -->

<!-- ENTRY_TRAINING_SUPPORT_20261115 -->
## 2026-11-15 — training-window interpretation checked; cause not established

User asks whether representation is cleared and short training explains failure.
Known coordinate/missingness changes are implemented in CONDITION, not promoted;
missing observations and adequacy of conditional prediction remain unresolved.
Read-only review of the 2026-11-15T05:04:52Z snapshot, 9,871 evaluation actions on
five consumed dates. No new candidate, fit or learning-curve experiment.

Actual expanding training sets contain 2–6 labeled days; per-side training rows
1,975–6,068; weight-concentration effective rows 522.6–1,587.1; later-entry
training rows 284–847. Effective counts discount unequal weights only, not time
or market dependence. All available comparable earlier labels are used; there
is no short rolling cap discarding a larger same-target dataset. Different
folds evaluate different days, so their non-monotone scores cannot identify a
training-size effect. Thirty-second feature coverage is a separate limitation.

Review: `handoffs/20261115_entry_training_support_review.md`.
Receipt: `reviews/entry_training_support_20261115/current.json`; evidence b46f6c7c.
Next discriminating test: fixed evaluation actions, nested earlier training
histories, unchanged representation/targets/learner; denser later-entry sampling
as a separate comparison. No claim that short history is the sole cause.
<!-- /ENTRY_TRAINING_SUPPORT_20261115 -->

<!-- ENTRY_REPRESENTATION_20261115 -->
## 2026-11-15 — condition-preserving entry representation COMPLETE

User: check data and make economically different conditions separable. Completed
2026-11-15T05:04:52Z: 9,871 evaluation probes (4,990 bid / 4,881 ask), 1,434
windows on five consumed dates Oct 27/31 and Nov 1/2/3; all seven label days
13,911 probes / 2,010 windows. Two new candidates, one exact saved RAW control.
RELATIVE replaces 47 public size coordinates while preserving absolute liquidity
and own risk; CONDITION adds 26 history-support, volatility and fair-response
features (351 total). All original rows, labels, weights and model params stay
unchanged. Actual history support reconciles to the saved liquidity scale.

CONDITION timing squared error improves 1.43% bid (5/5 days), worsens 0.95% ask
(0/5 better). RELATIVE alone improves 0.36% bid, worsens 0.73% ask. All arms
remain below prior-mean and price/rung baselines; 0/6 matched economic checks
pass (500 draws, six-way adjustment). Absolute-POST improvement differs from
timing improvement; no policy promotion or forward-validation claim.

Actual coverage: 7,857/9,871 partial liquidity histories, 4,758 unknown start
references, 2,031 unavailable complete 250ms candidate histories. Later entries
are 1,323 rows (13.40%) but 71.23% of inclusion-weight mass. Representation
exposes these support limits without manufacturing missing observations.
Seven synthetic checks, 2,010 future checks, 60 saved model artifacts verified.
Peak worker RSS 859 MiB; completed service exits 0. Initial synthetic assertion
failure preserved; corrected before any historical build/fit. Older size
verification completed and its resumed supervisor exited.

Source a6ee5803, authoritative freeze 2523293e / freeze_v2.json, evidence
5b287084 (summary line endings af777b65). Review:
`handoffs/20261115_entry_representation_review.md`; current receipt:
`reviews/entry_representation_20261115/current.json`.
Next: component-level investigation using explicit condition/support states;
side-specific evaluation and representative later-entry data remain necessary.
Component study not started; WAIT/POST and cancel/keep remain separate.
<!-- /ENTRY_REPRESENTATION_20261115 -->

<!-- ENTRY_NORMALIZATION_20261115 -->
## 2026-11-15 — entry normalization audit COMPLETE; component study not started

User requested normalization review before the next component check. As of
2026-11-15T04:33:04Z: 13,911 eligible label probes; 9,871 evaluation probes on
five consumed dates, Oct 27/31 and Nov 1/2/3. No new candidates or model refits.
All audited units/signs/denominators/target reconciliations pass; all 10 saved
cleanup preprocessors reproduce exactly and test transforms leave state intact.

Liquidity-relative public sizes reduce marginal train/test KS in 178/180
feature/side/fold comparisons, median 0.1322 to 0.0484. This is distribution
alignment, not prediction improvement. Earlier cleanup uses unweighted scaling
statistics despite weighted model fitting. At least 7,815/9,871 actions (79.17%)
cannot have a full nominal 30-second liquidity history. Cleanup loses an extreme
indicator on 15 evaluation actions; 14 duplicate divergences overlap those 15;
zero missing-indicator losses observed. Cleanup defects do not directly affect
the separate raw 325-input information study. Earlier cleanup changed multiple
things together, so its failure does not isolate normalization's effect.

Five synthetic controls pass; supervised audit exits 0; size supervisor resumed.
Source 3db21aec, freeze 0bb344c6, evidence edc910b4. Full evidence and limitations:
`handoffs/20261115_entry_normalization_review.md` and
`reviews/entry_normalization_20261115/current.json`.
Recommended next: controlled normalization-only comparison with unchanged rows,
targets, folds, weights and pinned model parameters. No fixes or promotion yet;
WAIT/POST entry remains separate from cancel/keep. Consumed development only.
<!-- /ENTRY_NORMALIZATION_20261115 -->

<!-- ENTRY_INFORMATION_20261115 -->
## 2026-11-15 — entry-information inventory and contribution measurements COMPLETE

User: list available information and measure influence on the wait/post target.
Entry stays wait/post; cancel/keep remains a separate model. Completed as of
2026-11-15T03:52:15Z: 9,871 evaluation probes (4,990 bid / 4,881 ask), 1,434
windows on five consumed dates, Oct 27/31 and Nov 1/2/3. Seven label days contain
13,911 probes / 2,010 windows. No forward validation or policy promotion.

325 named inputs (284 existing + 41 transforms); complete field inventory and
1,300 feature/side/target screens retained. Nine fixed family probes compare
incremental histories/geometry against current book, contract and order state.
For POST-minus-WAIT, Predict history/pending flow reduces bid squared error by
1.25%; level dynamics 0.73%; fair-value dynamics 0.37%. No addition improves
aggregate ask timing error. Recovered upstream fields worsen timing on both
sides, as does ALL. Every pooled model R2 remains below the prior-mean baseline;
0/18 matched local economic checks pass (500 draws each, multiplicity adjusted).
Weak marginal relationships exist; they do not establish causal or tradable
influence. The four missing inputs alone do not explain the earlier failures.

Six synthetic checks and 2,010 historical future checks pass; 180 saved model
schemas/digests verified; peak worker RSS 902 MiB. Source c6621973, authoritative
freeze 1acaf302 / freeze_v2.json, evidence d97f0b29; merged dd702519 into mm-research.
Completed worker exited 0; older size supervisor resumed. Prior launch attempts
preserved, no historical builds/fits in those attempts. Labels unchanged under
neutral KEEP: separate cancellation benefits are not credited in this study.

Results: `handoffs/20261115_entry_information_results.md`.
Inventory: `handoffs/20261115_entry_information_inventory.md`.
Scores/receipt: `reviews/entry_information_20261115/current.json`.
Next research should use the measured side-specific contributions, not assume
that a larger feature set solves timing. All dates are consumed development.
<!-- /ENTRY_INFORMATION_20261115 -->

<!-- WAIT_POST_STATE_RESULT_20261115 -->
## 2026-11-15 — ladder state and cleanup fail economic gates (QUALIFIED development result)

User: add missing inputs, review the model and improve it; diagnose poor first
prediction and noise filtering. Completed asof2026-11-15T02:59:00Z. Five consumed
test dates Oct27/31,Nov1/2/3:9871 probes (4990bid/4881ask),1434 windows.
Source99173056/freeze42f61bf1; noise20ba3773/068a4382;
cleanup70217846/c9fc924e (authoritative clean_freeze_v2.json metadata correction);
evidenceeeab2486. Merged into mm-research. Results:
`handoffs/20261115_wait_post_state_results.md` and
`reviews/wait_post_state_20261115/current.json`.

Implemented client-known per-rung prices/remaining/fills/ages/pending status,
empty generations and causal public queue estimates in labels and inference.
Added first-order/remaining-portfolio target components with exact reconciliation.
Repaired unavailable start-price gap in inputs and frozen continuation;994of13911
rebuilt eligible labels changed. Six sealed-lookback windows explicitly excluded.
Nineteen synthetic checks pass;2010 historical feature falsifiers;120 fitted
artifacts verified. Three supervised jobs exited0; old size queue resumed.

Five candidates (BASE,LADDER,COMPONENTS,CLEAN_TREE,CLEAN_RIDGE). All pooled POST
and timing R2 remain below the prior-mean baseline.0/10 full local economic
side/candidate tests pass,500 matched draws each; all selected absolute POST
means negative. Rich inputs slightly improve absolute-value error but not timing.
Train-only cleanup and fixed ridge do not improve aggregate error. Cleanup's160
raw fields become318-332 columns with indicators, not fewer encoded columns.

First-fold diagnosis (4040 train/1992 test probes) supports sparse/tail-heavy
labels and overfitting. Failures persist on ordinary-outcome/fresher subsets and
after oracle intercept removal. Filtering alone is not established as the fix;
real adverse outcomes must remain. Main remaining gap: neutral KEEP/terminal
portfolio targets versus intended selective keeper, plus limited later-generation
and joint-waiting support. Relabel under the actual frozen keeper; learn near-term
order influence separately; expand representative states. No model promoted,
portfolio replay/acceptance or forward validation. Old frozen results preserved.
<!-- /WAIT_POST_STATE_RESULT_20261115 -->

<!-- WAIT_POST_STATE_NOISE_20261115 -->
## 2026-11-15 — first-fold state-model noise diagnosis (post hoc, QUALIFIED)

As of02:35:02Z,4040 training probes (Oct25/26),1992 evaluation probes (Oct27).
New ladder inputs improve training fit without reliably improving the first
later-day fit. Labels are sparse/tail-heavy; the remaining portfolio/replacement
contribution has more variance than the first order's contribution. Failures
persist on ordinary-outcome and fresher-data diagnostic subsets and after
oracle intercept correction. This does not prove an irreducible noise floor.
Do not remove real adverse outcomes as noise. Train-only compact preprocessing,
representative later-generation/joint-waiting data, and relabeling under the
intended selective keeper remain necessary research directions. Full comparison and cleanup complete;0/10 economic gates pass across five
candidates. The diagnosis itself added no candidate. No promotion. Source20ba3773,
freeze068a4382, evidence004c7ddc, now merged into mm-research;
reviews/wait_post_state_20261115/noise/{summary,result}.json. Three diagnostic
controls pass, positive cases and known-bad refusals; exact saved inference parity.
<!-- /WAIT_POST_STATE_NOISE_20261115 -->

# P-2026-005 findings register

<!-- WAIT_POST_SIGNAL_DATA_20261114 -->
## 2026-11-14 — distribution, processing and sampling correction COMPLETE

USER: filter noise, generate useful signals, check train/test distribution and
process the data. Complete asof **2026-11-14T16:57:36Z**, five consumed development dates
(Oct27,Oct31,Nov1/2/3), **9,922 held-out action probes /1,440 market windows**.
Evidence: `reviews/wait_post_signal_data_20261114/summary.json` and
`completion.json`; phase1 audit/probes and sampling result retain every cell.
Source04d94d1b/freeze7d177ca0; sampling follow-up3145fc9f/freezea357cbc4;
completed evidence560686a4. Five new candidates total, no forward validation.

The evidence does NOT support "all test data was unseen". The declared market
nearest-distance check flags **605/9922 (6.1%)** outside
its training-calibration95% threshold. Inside that market-support proxy, entry
selection still loses. In coarse order-state bins with >=5 training examples,
**5377 probes /1006 selected** have realized selected POST value
**-2.389c per nominal share**; POST and timing predictions
still lose to prior means. These support checks are descriptive and do not rule
out changing conditional relationships or hidden market regimes.

Of49487 actual VALUE posts, 33086 use unseen joint bins,
but only **3** exceed the min/max of the FIVE audited state
variables (known position, own/other exposure, idle age, price change while
empty). This is new combinations of familiar values, not proof all market
inputs are familiar. Runtime market-feature vectors were not exhaustively
stored; biased saved inference samples were not substituted.

The training builder samples first generations with probability1/2 and later
ones1/32: **16x different inclusion probability**. Initial generations are
84.3..86.7% of training probes; runtime generation share is
33.6% (policy-dependent, a different population). Implemented inverse-inclusion
weights2/32 in both fitting AND evaluation. Weighted initial training share
becomes25.1..29.0%; training effective n is only
522.6..1595.8 per side/fold. Weighting corrects known sampling,
not absent joint states or unreached probes, and does not force runtime shares.

Implemented/tested train-only volatility/spread/lot normalization, missing and
extreme flags, constant/duplicate removal, direct timing-difference learning,
and a fixed regularized linear baseline. Labels and rare losses remain raw;
no test-row removal, test-fitted transforms or outcome-selected training.
Three initial variants plus two sampling-corrected variants were declared and
all reported. The regularized variant reduces prediction error but remains
below the prior-mean baseline overall. No full economic test passes:
**0/8 unweighted side/arm tests** and **0/12 weighted side/arm tests**,
including controls. Every null has500 draws; weighted controls additionally
match initial/later generation and selected weight mass. These are two views
of overlapping candidates, not20 independent experiments.

Fourteen synthetic checks passed (positive controls + refusals),57 frozen
source/artifact files verified,70 fitted LGBM files bound in
`model_artifacts.json` (linear parameters in phase1 receipt). Both supervised
jobs exited0; old size queue resumed. Source exclusions:8361
untimed legs /105159.20 shares; no missing feature-grid rows.

Next data change: label more later-generation and jointly waiting ladder states
on the neutral action reference, with client-known prices/remaining quantities
of the other resting orders. Reweighting scarce examples cannot create that
information. Evaluate signals incrementally to simple price/rung baselines and
use the actual intended frozen keeper/continuation for combined entry labels.
No new portfolio/forward claim; useful economic prediction is still unproven.
<!-- /WAIT_POST_SIGNAL_DATA_20261114 -->

<!-- WAIT_POST_WHY_20261114 -->
## 2026-11-14 — wait/post failure diagnosis COMPLETE

USER: "It looks the model performs really bad, check why." Complete post hoc
explanation as of **2026-11-14T16:21:11Z**, source33925207/freeze3ac6a3b4.
Primary evidence: `reviews/wait_post_diagnosis_20261114/v3/diagnosis.json`;
`raw_report.json` and `completion.json` bind the calculations and artifacts.
Five complete consumed dates, **1440 market windows** and
**9922 held-out neutral-reference probes**;
first60s/window, common60.2s terminal, M50, six rungs/side,30shares/order,
cap1500. Gross simulation, no new candidate, selection or forward validation.

Confirmed generalization failure: POST, WAIT and their difference each lose to
both prior-training-mean and fixed price/rung baselines in **10/10 side-day
cells**. POST trainR2 0.227..0.289,
testR2 -0.113..-0.023; timing rankIC
-0.034..0.055.
Selected local POST predictions vs actual: bid+3.139c vs-0.836c, ask+3.794c
vs-3.656c per nominal share. Original500-draw matched tests fail on both sides.
This failure exists before the closed-loop state shift, not merely calibration.
The timing target is68..73% zero; its largest1% has48..59% of squared-target
magnitude (not residual loss). POST/WAIT target correlation0.861..0.946.

VALUE fill accounting: spread **$5,814.22**, subsequent marked
move **$-17,860.68**, total **$-12,046.47**.
Per filled share, VALUE-1.867c versus ALWAYS-1.676c and TIMER-1.766c;
volume/value decomposition is descriptive, not a matched selection experiment.
The crude guard-exit sensitivity reduces loss on5/5dates,
but causes **14.41x placements**, with only
21.8% of VALUE's filled quantity. It uses the SAME
entry heads trained under neutral KEEP and a historical LODO guard, so it is
not a correctly relabeled combined candidate or evidence of selective keeper
skill. Naive entry/exit disagreement produces severe churn.

At actual VALUE entries, 66.9% of49487
POSTs lie in unseen coarse inventory/exposure/wait-age bins, versus
16.4% of9922 neutral labeled test probes. This is a
support proxy, not causal attribution. Generations advance after posting and
terminal waits are censored: eventual-POST rates do NOT prove failure to abstain.
Code inspection also finds a target/input gap: targets include whole-ladder
interactions, but inputs lack the other resting orders' prices, ages and
remaining quantities. No causal cost is assigned to that omission yet.

Eight diagnostic tests passed, including planted errors;47 frozen files
unchanged; **4320 original market/arm reconciliations**, plus all-fill terminal
accounting. Source exclusions:8361 untimed legs /
105159.20 shares; no missing feature-grid rows or excluded
registry windows. Exact-best/near presence excludes improving quotes and says
nothing about front queue residence. Failed diagnostic attempts1/2 remain
preserved; currentattempt3 completed, service exited, older size queue resumed.

Next: test direct POST-minus-WAIT prediction while retaining positive absolute
POST value; add client-known ladder/joint-waiting state support; label under
the actual frozen order-specific keeper/continuation. Gate prediction skill
before another broad strategy replay. These dates remain development-only;
validation needs later untouched complete days. Larger model/size or fixed
retry timers are not established remedies.


Follow-up to "prediction is totally reverse?" (2026-11-14T16:26:50.436761+00:00; same9,922
probes over5dates, measurements asof2026-11-14T16:21:11Z):
`reviews/wait_post_diagnosis_20261114/v3/sign_followup.json`. Actual-source
terminal accounting passes four bid/ask favorable/adverse sign controls and
refuses four corrupt-position cases. POST target is POST-minus-NEVER, not
its inverse. POST rank correlations are positive in6/10side-day cells and
negative in4/10, range-0.016..+0.082: weak/mixed, no consistent inversion.
Both negative-forecast and nonnegative-forecast cohorts lose on average on
both sides. Those cohorts include all probes, not just the selected POST
subset. This supports overconfident/noisy estimates plus selection of
optimistic errors, not simply flipping the score. No inverted policy was
evaluated, no new skill claim, and the controls do not exclude every other
possible data/model/simulator defect.
<!-- /WAIT_POST_WHY_20261114 -->


<!-- WAIT_POST_V2_20261114 -->
## 2026-11-14 15:01Z — wait/post v2 target fixes complete; five-day candidate REJECTED

USER: "We fix the model first, align the target and fix the issues. Then check
 the performance." Source **990b4e99**, freeze **e4a6ad83**, fix merged
**1ee92421**. Complete evidence **33cce3bf**, merged **3a057b9c** into
`mm-research`. Current result: `reviews/wait_post_v2_20261114/performance.json`;
`raw_report.json`, `daily.json`, `completion.json` bind and reconcile the artifacts.
This supersedes the interim `first_day.json` as the full-study status.

Target repair: POST and WAIT share the same frozen learned continuation, with
both valued against leaving the selected rung empty. WAIT can keep waiting;
POST requires positive absolute value and value at least as high as WAIT.
One delayed probe per sampled neutral generation adds waiting-state examples;
sampling ages are not retry timers. Raw whole-portfolio targets price shared
ladder displacement. Bid/ask POST/WAIT heads are separate, with shared inventory.
No fees/rebates or hyperparameter changes. Neutral KEEP with engine safety is
fixed throughout; combined learned keep/pull performance is not claimed.

16 synthetic checks pass, including causal prefix/feature parity, repeated
waiting, better later entry, shared-fill displacement, chronology, constant-head
refusals and matched-control falsifiers. All fitted heads have actual splits and
varying predictions; the final fold trains11969 actions on six earlier days.
The old constant-ask/small-support defect is repaired, without establishing skill.

Performance as of **2026-11-14T14:57:44Z**: five COMPLETE consumed development dates
(Oct27, Oct31, Nov1/2/3), **1440 market windows**, first60s of each market,
common60.2s terminal. M50 gross simulated terminal cash plus inventory:

| Entry arm; same neutral keeper | PNL, $ | Without <100ms-fill contributions, $ |
|---|---:|---:|
| VALUE | -12,046.47 | -11,850.13 |
| ADMISSION | -13,440.61 | -12,975.81 |
| ALWAYS | -13,832.57 | -13,161.58 |
| SCHEDULED | -11,509.31 | -11,617.62 |
| TIMER | -11,066.00 | -11,197.08 |
| FLAT | +0.00 | +0.00 |

VALUE loses on **5/5 dates at every M0/M50/M250 clock**, also without young-fill
contributions. It beats ALWAYS on4/5 M50 dates but TIMER on only1/5. Its
inventory-square exposure is **5.67% above TIMER**. Both-side quote presence
is **91.535%**, meaning at least one live order
per side, including deep rungs; no at-best/front-of-queue claim.

Pooled local probe diagnostics, cents per nominal30-share order share:

| Side | Eligible probes | Selected POST | Predicted absolute POST | Actual absolute POST | Actual POST-minus-WAIT | Matched-null p95 | Required test |
|---|---:|---:|---:|---:|---:|---:|---|
| bid | 5017 | 954 | +3.139 | -0.836 | -0.184 | +0.355 | FAIL |
| ask | 4905 | 889 | +3.794 | -3.656 | +0.109 | +0.180 | FAIL |

Each local null has500 selections matched on day/side/hour/rung and action count.
Both fail. These are counterfactual labeled states, not the realized policy's
exact entries; local labels are never summed as portfolio PNL. Absolute POST
value is negative for selected probes on both sides despite positive forecasts.
The remaining defect is unreliable admission-value prediction; joint waiting-
state distribution shift is a plausible concern, not a proven sole cause.

Acceptance FALSE: absolute profit, required relative comparisons, inventory risk
and both local tests fail. Only10/24 relative comparison cells pass. The200-draw
portfolio null was explicitly **skipped_basic_screen_failed**, as predeclared;
no incomplete/null-skipped result can accept. UTC-day intervals in the raw report
are descriptive; these consumed dates are not forward validation.

Source exclusions: **8361 untimed trade legs /105159.20 shares**; zero excluded
registry markets, no missing feature-grid rows. M0/M50/M250 shift public trade
anchors while the decision grid stays50ms. The young-fill cut removes those
legs' PNL contributions on the saved path; it is not a new execution replay.
Queue/fill assumptions remain uncalibrated, and terminal marks are not settlement
or realized live PNL. Guard comparators inherit historical LODO inputs.

Completion verified:42 frozen files,5 eval receipts,6 model receipts,9 label
receipts; model hashes/tree structures, daily sums, comparison predicates and
local means reconciled. Service `pf-wait-post-v2-20261114` exited0; older size
queue1576587 resumed with identity checked. No v2 worker remains running.
Raw models/data: `data/predict_fun/research/wait_post_v2_20261114_v1/full/`.

Next research: audit absolute-admission calibration and joint waiting-state
coverage under the frozen learned keeper before integrating entry with keep/pull.
Integration changes continuation values and requires new labels and replay.
No timer or threshold adjustment was selected from these outcomes.
<!-- /WAIT_POST_V2_20261114 -->


<!-- WAIT_POST_REVIEW_20261114 -->
## 2026-11-14 12:43Z — wait/post review complete; bounded pilot loses, candidate not advanced

USER: "Review the model first, then check how it performs." Evidence merged
**3afd62f0**; review source 9308e26e, freeze af5ac39c. Review:
`reviews/wait_post_review_20261114/review.json`. Current result (supersedes v1
summary): `reviews/wait_post_review_20261114/performance_v2.json`; complete
source/result hashes and controls in the same directory.

Main target issue: POST now versus neutral POST next decision can label both
a profitable entry and a losing entry zero. It is a valid one-step queue
advantage diagnostic, but not a complete admission/waiting model. Runtime can
repeatedly wait in states absent from the neutral training population. Bid/ask
routing and client-state accounting controls pass. Acceptance also lacks a
required participation-matched timing test; the local null was diagnostic only.

Predeclared pilot, as of **2026-11-14 12:39:11 UTC**: train first24 eligible
windows each on Oct23/24/25 (72 total), test first12 on Oct27 (one PARTIAL day,
no intervals). 974 training actions, only92 nonzero targets (90.55% zeros).
Bid model:200 two-leaf trees; ask:one constant leaf, so no ask timing learned.
The minimum-row gate allowed this; require capacity/variation diagnostics and
adequate support before interpreting model timing skill.

M50 gross simulated terminal cash+inventory, same neutral keeper for every arm:
VALUE **-$271.53**, ALWAYS **-$310.01**, SCHEDULED guard-clear **-$65.82**,
TIMER guard+250ms **+$66.94**, FLAT $0. VALUE's both-side-at-least-one-live-quote
share99.70%; inventory-square exposure higher than both guard controls.
VALUE loses at M0/M50/M250, also excluding fills younger than100ms. Bid local
selection fails the500-draw matched null; ask posts on all65 labeled test actions.
These prefix results do not estimate full-day or combined keep/pull performance,
and do not select a250ms timer as optimal. Full v1 study was not relaunched.

Operational repair: original queued driver2030852 was absent and never trained
full models; stale status superseded in-band. The bounded run completed under
user service `pf-wait-post-review-20261114`, exit0. ExecStopPost plus finally
resume hooks verified; older size driver1576587 resumed, other session/core9
unchanged. No review job remains running. Raw data/models:
`data/predict_fun/research/wait_post_review_20261114_v1/pilot/`.

Next: define POST and continued-WAIT values under the SAME frozen continuation
policy (including the keeper), an absolute-admission/never-post control, and
causal waiting-state support; preserve test-day exclusion throughout training.
Then retrain and test on complete chronological development days before any
forward validation. No parameter tuning or target repair was mixed into this
frozen-model diagnostic.
<!-- /WAIT_POST_REVIEW_20261114 -->


<!-- WAIT_POST_ENTRY_20261114 -->
## 2026-11-14 12:16Z — separate bid/ask wait-versus-post candidate built; chronological run queued

USER assigned the keep/pull + scheduled repost study to the other session and
requested wait/post here in parallel, with different behavior on the two sides.
Merged **1c030518** (source 7d82571f, freeze 99ba6a63). Separate bid and ask entry
regressors, 69 causal inputs including side-aligned flow/returns and known
inventory, per-rung price/queue features; shared joint position and hard cap.
POST when predicted POST-minus-WAIT value is positive; otherwise reconsider at
each 50 ms decision, with no timer that forces a post. Resting orders use the
same neutral keeper across all entry arms; this does not reproduce or claim the
other session's learned keep/pull policy. Combine only under a new declaration.

Verification: 26 synthetic tests passed. Historical smoke at 2026-11-14
12:13:23 UTC: two consumed 2026-10-23 windows, 147 entry generations, 37 sampled
eligible labels (6 positive, 1 negative, 30 zero), 110 not sampled; no model
performance inference or interval from this smoke. Target is one-step improvement
under neutral continuation, not an optimal waiting value; repeated-wait state
coverage and sparse nonzero labels remain explicit limitations.

Full nine-day labels / five chronological fits and joint replays are **queued**
in codex/core8 after the current older size stage finishes. Driver PID 2030852;
older size queue PID 1576587 is suspended between stages (current worker left
running) and automatically resumes when this driver completes/fails. Claude/core9
continues the other study. Status lives in
`data/predict_fun/research/wait_post_20261114_v1/driver_full/status.json`.
Run executes frozen sources in `/tmp/cta-entry-value-20261114`; do not edit that
checkout while running. No trained model/performance result yet; no forward
validation or protected-date read. Design, freeze and verification:
`reviews/wait_post_20261114/`. No keep/pull outputs changed.
<!-- /WAIT_POST_ENTRY_20261114 -->


<!-- ORDER_HARM_CLIENT50_FIX_20261114 -->
Integration: merged into `mm-research` on 2026-11-14 10:16:29 UTC; no push or research run.

## 2026-11-14 — ORDER-HARM client-state / 50 ms repair complete in code

User requested the fix after the 09:47 review. Source **32da4014**, branch
`research/predict-order-harm-fix-20261114` (checkout `/tmp/cta-order-harm-fix-20261114`);
verified files mirrored into this shared workspace. [Repair record](handoffs/20261114_order_harm_client50_fix.md).
Labels and policy now share the client-state engine; unseen fills cannot end
label decisions before notice. Model/label decisions are every **50 ms**.
Portfolio cash and inventory are marked at **60.2 s**, after the 60 s stop and
cancellation tail; every run reconciles the complete fill value to cash plus
inventory. Frozen JOINT-LADDER v3 is unchanged; old 60 s values remain only for
regression. Fresh client50 directories and artifact-contract checks prevent
reuse of old labels/models. Re-entry cooldown and execution delays unchanged.
Verification as of **10:07:17 UTC**: 9 targeted tests, 12 default-engine parity
cases, 5 joint / 4 target / 5 policy planted defects caught, existing synthetic
selftests and shell syntax pass; zero shared historical-data read attempts.
Receipt: `reviews/order_harm_client50_fix_20261114/verification.json`.
No historical experiment or model fit launched. The earlier no-run instruction
remains in force. Next research step, when separately authorized, is the repaired
label/fit driver followed by policy replay. Upstream guard/FRONT-PULL LODO,
fill-model calibration and a real 50 ms inference benchmark remain unresolved.
<!-- /ORDER_HARM_CLIENT50_FIX_20261114 -->

USER 2026-11-12: "Can we still keep all our findings tracked, otherwise these misfindings happen again and again".

The program's memory of what is known, what is broken and what every new result must be checked against. HANDOFF.md is the
chronological log; this file is the standing state.

**How to use it.**
1. Read it at session start, after HANDOFF.md.
2. Before reporting any number, go through §1. A report that skips an item says which one and why.
3. When a study finishes, add or update its line in §3 in the same commit as its report.
4. When a later check changes an earlier finding, change its status here and point to the check. Never delete a line. Also put a
   note at the top of the old report.

Statuses:
- **HOLDS:** no later check against it.
- **QUALIFIED:** holds with the stated limit.
- **VOID:** a defect invalidates it.
- **SUPERSEDED:** replaced by a later result.
- **OPEN:** not yet tested.

## 1. Checklist for every replay result

| # | Rule | Why (source) |
|---|---|---|
| C1 | Split profit by the order's age at the fill (< 100 / 100-500 / >= 500 ms). Report the headline without fills on orders < 100 ms old and B1a-weighted, beside the headline | Replay fills on orders < 100 ms old were 8-12% real on live's own orders (B1a). 73-77% of v3's and QR2's replay profit is there (AGE) |
| C2 | Report fill clocks M 0 / M 50 / M 250, and say whether the claim holds at M 250 | No constant trade-time shift is valid; signs flip between clocks (B1a, review 2026-11-10) |
| C3 | Report the cancel-pending share of fills, and its $ | The replay credits 2.5x live's cancel-pending shares (B1a); 42% of the frozen v3's replay shares are cancel-pending (FV3) |
| C4 | Treat replay volumes and $ totals as inflated | The replay credits 1.5-2x live's shares (B1a R24) |
| C5 | Rule M primary, L shown; U is a front bound only | M is unvalidated; a fifth of live's fills contradict the shown-size queue (B1a) |
| C6 | Every decision may use only information observable at its time. Write out observation, decision and placement clocks: feed >= 13.2 ms (median ~53), decision 2 ms, placement 40 ms. To model faster placement, change that leg explicitly. Never schedule a price-dependent decision before its information exists | QR's fast entries decided before the level existed (review 2026-11-12 10:42Z, 9053263d) |
| C7 | A whole-market markout is not our order's value: replay one order with queue position before recommending | Pro rata flow reversed the sign once (2026-11-10) |
| C8 | Name the days used. Parameters chosen on seen days are post hoc. A pass is a candidate; validation needs a freeze and >= 5 untouched days | Consumed days: 10-23..27, 10-31, 11-01..03 (9 replay days), 11-07, 11-08. Never read 11-04..06 or 11-09..13 (forward blocks) |
| C9 | When ours is simulated and theirs is real, say so in the table | GAP |
| C10 | No replay number is validated at the order level; only a live run with the A4b capture can validate one | B1a; USER D2 |
| C11 | Name the strategy. Lane J-v3 (one 5-sh order per side, v3's PM90 gate on the 50 ms grid) is NOT the frozen pm_ladder v3 (MICRO side choice, G1-G6 guards, LD2 rung, 25-sh size, CAP10, XMIN1, XV, RO60 / S240, event-driven). Test any candidate on the frozen engine (`pf_step4_ladder_v3.py`) too | Pipeline review 2026-11-12, S1 |
| C12 | Split C1's age table by trade-anchor source (WS-timed / E2-estimated); E2 anchors are uncertain by about +-250 ms | Pipeline review D4 |
| C13 | Every decision in a replay lane uses CLIENT-KNOWN state (own orders: refusal known at activation, fills +100 ms, cancel confirmation at landing +100 ms; caps count every client-live share from submission). Ship a decision-invariance test: change every venue event after a cut; the decision log up to the cut must be identical (with planted leaks that must fail) | USER review 2026-11-14: JOINT-LADDER v2's cap released capacity on a refusal 40 ms before it was known; the S4 rest lane reads venue state (P21) |
| C14 | Compare keep / pull rules at the SAME decision cadence: a rule that reconsiders every 250 ms also cancels less often than one that reconsiders every 50 ms. Run the incumbent at the candidate's cadence (and print the cadence effect alone) | USER review 2026-11-14 of the ORDER-HARM POLICY design (250 ms model arms against FB25 at 50 ms) |
| C15 | Acceptance is a WHOLE-PORTFOLIO criterion declared before the run: every fill on every trade (WS and E2) marked to the window's end, at every fill clock (M 0 / 50 / 250), with and without fills on orders < 100 ms old, against every comparator, pooled and by day. A reading on a favorable subset (WS-timed fills, one clock) is a diagnostic, never acceptance | USER review 2026-11-14: "BETTER / PAYS" on WS fills while broader coverage or timing stress performs poorly |
| C16 | Models and thresholds are fit chronologically (train on earlier days, calibrate on the next, test on later days; comparators refit the same way), and an improvement needs a frozen forward test on >= 5 untouched days after that. Leave-one-day-out fits and thresholds set on all days are development only | USER review 2026-11-14 (thresholds from all nine days; LODO training used later dates) |
| C17 | A keep share is not quote availability. Judge a keep / pull policy on the whole-portfolio value AND the time with live quotes (every rung, during the guard, at the best), whether resting orders survive the guard, and whether more GOOD at-best fills (the taker order stopped at our price) are captured - the evidence for closing the maker gap | USER review 2026-11-14: the guard still blocks new orders and re-entry, then the cooldown, so a policy can keep more orders yet spend too long without quotes |
| C18 | Test a design in its OWN skeleton, and before rejecting it, find where its loss sits (trade source WS / E2, fill clock, timing class); a loss concentrated on E2-timed trades is checked against the E2 anchors' error (P12) before any conclusion. Restate the USER's design at the top of every plan and check the lane against it | COURSE REVIEW 2026-11-14: the USER's stop-price design was tested only inside the guard ladder and rejected on E2-timed losses that were never investigated |
| C19 | Name the population of every split and quote shares on its own denominator. A split of ALL fills of pulled orders is not "removed value": cross-tab the replay's REMOVED / KEPT rows against the class | v1 ordering audit headline (review of d1de7504, P2) |
| C20 | A match time is a WINDOW with bound types (evidence / assumption / unknown / contradictory), never an invented point. A status timestamp bounds the match from ABOVE only (REST executedAt = the Confirmed second, 0-10 s after Matched); touching endpoints are TIE, not ordered; a cancel has a window too | 11-09 fill-clock semantics audit; execution-windows addendum (2026-11-18) |
| C21 | A scenario that moves execution times must RE-SIMULATE, not re-time: re-run the queue / fill / eligibility engine on the complete neutral population (orders unfilled at the baseline included, exclusions as statuses), move each shared event once, keep information on its receipt clock, and claim only "stable in tested scenarios" | Execution-windows addendum items 1-2 (review of d1de7504); review of c23e6f29 |
| C22 | An instrument check (the classifier behaves, a refusal fires) is not an acceptance of the engine or of the windows: the evidence reading (K4-type: the windows against known lifecycles) is read and carried into the verdict | Review of c23e6f29 |
| C23 | A settlementId's UUIDv7 ms is the venue's id-CREATION time, not a match stamp: under creation at/after the match and aligned venue clocks it bounds the match from ABOVE only (ST = (-inf, t_set], capped by the REST evidence). A feasible common offset on own legs is a conditional diagnostic, never a per-event lag bound; no sample maximum transfers to public trades; a finite ST lower end is an explicit, labelled assumption. WS links, E2 drops and the REST second keep their own premises | Settlement times 2026-11-18; CORRECTED after review 52c45d57 (USER fix 9a114cc1): the earlier "match time from the UUID (validated on own legs, K8)" rule and its 259 ms lag bound are withdrawn |
| C24 | Every window endpoint carries its CLOCK DOMAIN (V_status seconds, V_book updateTimestampMs, V_uuid creation, B the bot clock), and a gate's admissible offsets come per domain from that domain's own independent bound: K7 (status floor seconds and notices) does not bound a WS book stamp; the bot's own receipts of identity-matched frames bound the book clock (d >= u - receipt; a declared order statistic, never the max of all pairs). Key every engine id by its scope (market, run) before an identity check | Timing case audit 2026-11-18 (review a50bc529's next priority; v1's verdict came from an id keyed without its market) |

## 2. Data and code pitfalls (each has bitten once)

| # | Pitfall | Fix |
|---|---|---|
| P1 | Step-1 signer ids are per day (order of first appearance), not global | Rank makers per day; a maker cannot be followed across days; our own account is unknown on the replay days |
| P2 | Live cancels sent before the ack can make B13c's re-place match pair two orders both ways | Walk chains only to strictly earlier accepts (QR part C, 4756b27d) |
| P3 | The venue's book arrives in ~50 ms snapshots (p10 / p50 / p90 41 / 50 / 58 ms after a birth frame) | "At the birth" has 50 ms resolution; the raise rule adds the next snapshot's joiners |
| P4 | Research hours padded by +-1 h reach sealed days | Enforce day rules in the loader; exclude boundary windows with a status |
| P5 | Proxy tuple keys merge distinct taker orders | Group by the event's own id (taker hash / legs_tk) |
| P6 | Cancel-pending orders still trade | Include them in price priority, self-cross checks and invariants |
| P7 | Results from before an engine fix | Void; report only fixed-engine numbers |
| P8 | STATUS.yml `updated:` must stay a block scalar | A quoted scalar broke the file (repaired 2026-11-12) |
| P9 | Forward data-day paths printed in a session count as reads | Aggregate at family level; never name the paths |
| P10 | Tie windows (start = end price, paid 50/50) are recorded as "Up" in the registry (`pf_step1.py:57-59`): 14 on the 9 days | Settlement-valued numbers need ties at 50 (fix proposed) |
| P11 | Step-1 day folders include the adjacent days' boundary hour files (sealed 10-28 / 10-30, forward 11-04); the loader keeps frames from ws - 5 s | Filter frames by stamp in the loader with a status; never list or read those files |
| P12 | Trade anchors: E2 estimates (about a third of first-minute shares) differ from WS times by IQR about -250 / +150 ms; a taker order's minimum time can come from a mismatched leg | See C12 |
| P13 | The sim2 family serves our own orders in time order (the frozen engine: best price first) and lets two of them take one trade leg | Matters when two of our orders overlap (CS fast paths: 1-7% of shares) |
| P14 | 10-31's taker ids: the step-1 and txmap signer indexes disagree (13% of first-minute shares unmapped) | Taker-order analyses on 10-31 are weaker |
| P15 | Binance is known at event time + 3.5 ms (a Tokyo-like constant); Binance-side delay spikes are not modelled | Sensitivity once a Tokyo busy-hour capture exists |
| P16 | Raw features (`gap`, `p_bn`) use the window's start price from tau = ws; only the guard value is masked (v = -1) until the price is known | Any model that reads raw features must apply the start-known mask itself |
| P17 | A rank AUC over rows that include NaN scores returns NaN without warning (FA's R341 on 5 of 9 days) | Drop or count NaN rows before any AUC / rank statistic; a NaN reading is an instrument failure, not a result |
| P18 | An order placed at a price beyond the 5 shown levels gets 0 sh queue ahead (sim2 / sim4 place() reads the unknown level as 0), so it starts at the front (NEXT-PRICE posthoc2: rung 5 at 0 sh on 97.8% of its births) | Exclude or flag such orders in queue statistics; in the guard ladder rung 5 is ~0% of at-best fill shares (QUEUE-PLACE, M 50) and sweep fills do not depend on the queue, so earlier ladder results are barely touched (not re-run) |
| P19 | The replay simulator's queue (a0 raised to the next frame up to 100 ms after activation; rule M's cap by frame stamps) uses information after the decision: it is the fill model, never a model input (ORDER-HARM v1 fed it; USER review 2026-11-14) | Build order inputs from frames known by the decision time (pf_order_harm_v2.queue_known) and ship a future-perturbation falsifier on real rows |
| P20 | A soft cap on the KNOWN position does not bound exposure: one sweep fills several resting orders before it reacts (JOINT-LADDER v1: ~2x the cap at p95) | Enforce caps with a pre-trade check on known position + every share able to fill, incl. unseen fills (pf_joint_ladder_v3; v2's hard mode released capacity on a refusal not yet known, P21); run conservation / accounting checks on every run, not only parity on non-interacting cases |
| P21 | Replay-lane decisions read VENUE state the client cannot know yet. (a) JOINT-LADDER v2's hard cap dropped a refused order from the cap's count at submission, 40 ms before the refusal is known, so a replacement could be placed at once (USER review 2026-11-14; conservation checks pass: a timing error, not volume). (b) The S4 rest lane (sim2 'rest', sim_arm, sim4: every per-rung study, ORDER-HARM's pull branch, JOINT-LADDER v1 / v2) decides "our order rests" from the venue's remaining size and the held price from the venue's live orders, so a fill not yet seen changes decisions up to 100 ms early. Size in the joint lane (JOINT-LADDER v3 R615, client-known minus venue-state decisions): LDG / FB25 -0.9 to 0.0 $/day at M 0 / 50 (-0.3 to +5.7 at M 250), the oracle -2.7 to -8.2 | Decide on client-known state: an order is live to the client from submission until its refusal is known (activation), its full fill is known (+100 ms) or its cancel is confirmed (landing +100 ms); caps count every client-live share (pf_joint_ladder_v3). Ship a decision-invariance test (C13). Earlier S4 results not re-run (size above); ORDER-HARM v3's labels now run on the client-state lane (pf_order_harm_client_lane, USER 32da4014) |
| P22 | A cap statistic printed as "max true exposure" measured the largest absolute position only (JOINT-LADDER v3's header; its 'cap' check compared the position with the cap). Position <= exposure, so a position check cannot show that a cap on exposure holds | Measure exposure directly: the position plus every share of ours that can still fill, from submission until the cancel lands or the order is fully filled (pf_joint_ladder_v3_exposure.max_exposure), with a positive control that overshoots (soft 2) and a planted position-only statistic |
| P23 | ORDER-HARM v2's keep branch was the never-pull lane, which also places replacement orders while the guard is on; keeping an order does not (the policy lane blocks placement during the guard). Its label also kept blind for 2 s while the policy reconsiders every 250 ms (USER review 2026-11-14) | Label on the policy's own lane rules (keep-all with the guard as the entry line) and cadence, with the option to cancel later (pf_order_harm_v3) |
| P24 | A fitted-Q model scored against its own bootstrapped target (the target contains the model's next-state prediction) shows skill by construction (caught in ORDER-HARM v3 before its first result) | Score against a realized, model-free outcome (keep-all minus pull) |
| P25 | One-step fitted-Q backups (target T0 + max(0, A_hat(next))) move the end-of-episode value back ONE decision per iteration: with 3 iterations only the last 3 decisions see it - 150 ms at 50 ms decisions, 750 ms at 250 ms. A synthetic 2 s episode worth +1 c/sh to keep read "pull" at its first decision (review of ORDER-HARM v3, 2026-11-14) | Policy iteration on realized continuation returns from a keep-all start: G_j = T0_j + [the policy keeps at the next decision] G_(j+1) (pf_order_harm_v3.continuation_targets, a8e6d473); print the decisions that change between iterations |
| P26 | A 5x finer decision step makes 5x the label rows: ORDER-HARM v3 at 50 ms holds ~1.6 M rows a day (v2: up to 322 k at 250 ms, peak 1.6 GiB); float64 rows plus a vstack copy pass the 2 GiB self-guard, and so do full-day reads in the fit and parity stages | Size memory before a cadence change: rows written in batches with the model inputs as float32, compact keys, sampling and prediction batch by batch (a8e6d473) |
| P27 | A "60 s mark" that counts fills up to 61 s values the fills after the stop (cancel-pending executions to 60.2 s) at the 60 s mid, before they happen: JOINT-LADDER v3's "all fills marked at 60 s" column and ORDER-HARM POLICY v2's first R652 (found by the USER's review 2026-11-14; v3's column not re-run, a few fills a window) | Mark cash plus inventory after every cancellation has landed, refuse post-terminal fills, reconcile per run (pf_order_harm_client_lane.portfolio_terminal, 60.2 s, USER 32da4014) |
| P28 | Leave-one-day-out inside an iterated fit is not out of fold: held-out day A shapes the other days' targets through earlier models trained on A, which then train the model predicting A - from the second iteration A reaches its own decisions (USER review 2026-11-14, reproduced with a synthetic learner through the actual loop; it does not put the test day into training) | Nested exclusion: every day's decisions come from a chain that never saw it (pf_order_harm_v3.chain_model, 06e534e8); falsifier: shift a held-out day's targets, its decisions must not move |
| P29 | The winning arm of one study became the skeleton of every later one: DEEP-PULL's LDG (pull every rung whenever the guard fires; it beat pulling only at the best) framed the label lanes, the decision scope (only inside guard episodes), the benchmark and the re-post rule from 11-13 to 11-14, although the guard is a sweep-cost alarm on a quantile line (MODEL AUDIT) | A benchmark is a comparator, never the frame (C18); the pull line's direction is in HANDOFF START HERE (2026-11-14) |
| P30 | A distribution-shift rule (PSI) drops inputs whose relation to the target is stable relative to a scale: STOP-MODEL's audit v1 would have dropped all 17 book sizes (the strongest inputs; the day's liquidity scale moves ~2x) and sigma (a covariate shift with a stable relation) | Before dropping, measure the relation's stability across dev days (rate of y by input decile minus the day's base rate); normalise scale-shifted inputs by a causal scale (W30: both sides' L1 size over the frames known in the last 30 s); drop only on an unstable relation |
| P31 | A permuted-label model's AUC strays from 0.5 on informative inputs (0.477 with Brier skill -0.005, STOP-MODEL fold 10-27): a two-sided AUC tolerance refuses a clean pipeline, and a permuted-label control cannot see a feature leak at all (the labels it learns from carry no signal) | Judge it one-sided on skill (Brier skill <= 0); cover feature leaks with future-perturbation falsifiers on real rows and brute-force labels |
| P32 | A "harm by label" alignment test can hold by construction: y = "our level was cleared" implies a THROUGH fill under rule M, so "run-over rows lose" cannot fail (STOP-MODEL R701 v1, build review B2) | Test a target by acting on it: an oracle replay against keep-all on the whole portfolio, with a time-shifted-label control at the same pull rate |
| P33 | A model trained and scored on a status population answers a question the policy cannot ask: STOP-MODEL v3.1's heads used only rows where the best had not already moved j ticks before the cancel could land (D0 < j); a policy acts on every state and cannot know D0, and there v3.1 predicted half the risk at 72 ms (3.8% vs 7.2%; 0.70 vs 0.99 on those rows at 1 s) | Train and score a decision model on the decision population (every known state); keep a status only as a diagnostic split (diag Q3, 2026-11-15) |
| P34 | Whole-day pandas reads fragment the heap: each ~110-column x 690k-row read added ~300 MB that was never returned, and the 2 GiB self-guard stopped a 28-min run with no output (STOP-MODEL DIAG 11-15) | Read the needed columns one at a time (pyarrow), build float32 model matrices column by column, malloc_trim before every guard check |
| P35 | A day's step-1 books folder holds the adjacent days' boundary hours (sealed 10-28 00Z in 10-27's, sealed 10-30 23Z in 10-31's, forward-block 11-04 00Z in 11-03's); pf_kp_s4.load_day and step 5 read every part file and filter the frames afterwards (none reached a row of an included window) | Select part files by hour BEFORE reading (pf_kp_s4.SKIP_FOREIGN_PARTS, opt-in, skips counted; STOP-MODEL turns it on); step 5's per-day clock shift is still computed over the folder's frames |
| P36 | A falsifier that perturbs the future but reuses precomputed upstream rows cannot see an upstream leak: STOP-MODEL's covered the 25 model-side inputs, not the 60 from step 5 (code review D1, 2026-11-15) | Recompute upstream inputs from raw data known by t at sampled steps and compare, with planted look-aheads that must fail (review s5check K1: 23 inputs, 100% match) |
| P37 | The pinned LightGBM parameters (since PULL-DEPTH; no L2) overfit rare heads: lambda_l2 = 10 cut the deep heads' log loss 9-15% and left level 1 unchanged (STOP-MODEL reg R3, 2026-11-15) | Check regularization on a dev fold when heads have few positives; flag any change of pinned parameters |
| P38 | Step 5's fair price is biased in the first minute of every HH:00 window: its per-hour Binance passes include each hour's 10 s carry, so the relay prints there are counted in two passes and the 60 s median relay basis is off for steps within 60 s after an hour boundary (24 of 288 windows a day, ~8% of rows; on those rows gap_adv / pbn_dist p99 3.1 c, max 5.6 c; dfv250 p99 0.6 c). Found by recomputing every step-5 input from raw data (STOP-MODEL s5check2, 2026-11-15; 8 of 9 days matched 100% because the sample missed HH:00 windows). A biased statistic, not a look-ahead. Every consumer of rows_rl_d2_pk's p_bn / gap inherits it (incl. the entry model's fair-price inputs) | Count each relay print once; STOP-MODEL's fair_fix applies the corrected basis as a delta on step 5's p_bn (other rows unchanged bit for bit); step 5 itself is shared and not rebuilt. Always sample the boundary cases (HH:00 windows) in a recomputation check |
| P39 | A "timing-clean" group defined by the trades that reach an order in its OWN future window is not timing-independent: earlier uncertain trades drain its queue, change which generation is resting, or split later legs across our rungs differently (Codex counterexamples; E2SEP v1's future-WS-reached group moved -2.5 / -1.1 / -2.9 c under common E2 shifts of -250 / 0 / +250 ms) | Certify against the PATH: an uncertain event is harmless only if it cannot reach any accepted order of the side before the label ends (pf_stop_ev_timing_certificate); compare fixed identities across shifts |
| P40 | A robust (Huber) value head is not an expected value, so its product with P(fill) is not EV and a zero threshold on it is biased (STOP-EV v1: the top prediction decile +0.43 c predicted, -0.53 c realized); and LightGBM's Huber starts from the label mean and barely moves on a homogeneous group, so an aggregate check cannot tell it from squared error | Use a mean target for decisions on value; test the fitted objective and group means where the robust location and the mean differ (two groups, one with outliers) |
| P41 | A local-gain reading "value saved by the pulled actions vs keep-all" is positive whenever the population loses on average, so it cannot fail (STOP-EV v1 / v2 R903 read LOCAL-GAIN while every prediction decile lost); comparing two rules at their own pull shares ranks the one that pulls more | Read the KEPT set's own value (> 0) beside a matched random-keep null at the same count; compare baselines at the same kept count (R903' / R904') |
| P42 | A cadence policy whose entry gate is evaluated only at decision steps and held otherwise lets a rung it just pulled re-post at the next 50 ms step (STOP-EV-PLAY v1: every pull re-posted within ~150 ms at the back of the queue, unchecked) | A pulled rung stays empty until the next decision step; every rung's gate is evaluated fresh at each decision step; test with a stub head that pulls every resting order and count re-posts before the next decision (pf_stop_ev_play2 selftest 3) |
| P43 | A random control matched on how OFTEN an arm acts but not WHERE it acts compares placement, not timing: STOP-EV-PLAY v2's RV took QR's pull and closed-gate rates per window and side, but QR quoted rungs 0-1 0% of the time and RV 26-28% (even 0.26-0.34 on every rung), so "QR beats RV" (R984) can come from avoiding the touch rather than from when it pulls | Match the control per rung as well (window x side x rung x clock) and print the arm's and the control's uptime per rung beside the reading |
| P44 | A full-contract replay's marked P&L can be a few markets' final-minute resolution swings: SOFT_JOINT's pilot made 71% of its $368 in the last minute and 74% in two markets whose mid swung 1.5-93.5 c, where the model-free arm also won - while every arm's fills lost at 1 s and 5 s in minutes 1-4 | Report minutes 1-4 and the final minute separately, the per-market distribution and the best-two share, and the model-free arm on the same markets; treat the final minute as its own regime |
| P45 | A scenario bank sampled at one side's events values the other side with the wrong conditioning: SOFT_JOINT's bank holds bid rung-0 probes only, and every controller variant improved bid fills over keep-all while ask fills stayed as bad or worse | Sample both sides (or mirror YES / NO: price -> 100 - price, sides swapped) and check each side's improvement against keep-all separately |
| P46 | A unit whose primary path failed was skipped with no row and no status (QUEUE PLACE v1, `pf_queue_place_test.py:240-248`: 2,054 of 151,228 counted causal states; 60 saved arm rows without a 2 s value or status) - the saved artifact cannot say why a unit is missing | Every counted unit gets a row with a status per arm and per valuation; conservation identities, every status recomputed from its predicate, reconciliation with the original rows; a planted silent skip must be caught (QUEUE PLACE LEDGER v2, 7905b3c1) |
| P47 | The branch kernel's structural cancel treats a missing opposite book asymmetrically (`pf_flow_control_kernel.cpp:89-90`: the cross test `price >= opp` is true for a resting bid when the ask side is empty, opp = -1, while `price <= opp` is false for a resting ask when the bid side is empty): bids are cancelled on a one-sided book, asks are kept | Count the affected orders by side before comparing bid and ask values or keep / pull branches; frequency not yet measured |
| P48 | A permutation null of raw triggers is not matched on EXECUTED actions when destinations differ in eligibility: shuffled triggers that land on orders already gone are dropped (keep / pull v1: 500 executed vs ~250 null pulls in the review's counterexample; K2 passed with no value ranking) | Draw the null from the causal risk set at each decision step, match executed counts by stratum and step, report unmatched, check the matching after eligibility (keep / pull v2) |
| P49 | A tipping point compared with the observed range was called a bound (ledger L5 v1): unobserved units can exceed every observed value | Label it a sensitivity; a worst case uses legal payoff bounds (30 sh, mark 0-100 c; pairs [lo_x - hi_y, hi_x - lo_y]) |
| P50 | Requiring an input at every future step of a unit selects the population on future availability (keep / pull v1: fair price needed to +4.9 s) | Handle a missing input at the decision that needs it, with a declared fallback (KEEP), and keep the unit's outcome |
| P51 | A decision before the order is live is a pending withdrawal (keep / pull v1 at +50 ms: the 95 ms pending floor made L 0 / 25 / 37 ms coincide); and a paired latency comparison on decisions chosen at the slower latency hides the latency window (the 37 ms oracle keeps orders whose losses fall in +100..+137 ms) | Start live decisions after the client knows the order is live; report the pending withdrawal on its own row; pair latencies on the zero-latency decisions, with a positive control |
| P52 | Recording a matched null's shortfall does not make the comparison matched: a sequential risk-set null runs short when early picks use up the orders a later step needs, and a short draw still passed K2 (keep / pull v2: the review's 1,200-order case, null ~900 pulls) | Gate: any unmatched draw -> NOT-EVALUABLE (keep the draws, never re-draw or force a match); declare a matched-by-construction estimand (decision states per stratum and step) as the fallback before the run |
| P53 | A per-fill hull of candidate legs lets one taker order's single instant move independently per leg and per order (v1 ordering audit) | Intersect a taker order's legs (an empty intersection is CONTRADICTORY: kept, never repaired); move each event once for all the orders it fills; union only over candidate identities, and classify those only where every candidate agrees |
| P54 | A sweep that adds each breakpoint's jump counts a fill's coinciding breakpoints twice (its structural landing on a cancel landing), and reading a state between two jumps at one instant shows a state that never exists | De-duplicate breakpoints per fill and aggregate equal instants across fills before reading states; prove it against a dense grid with integer breakpoints and a planted pair of opposite jumps (pf_keep_pull_exec_windows selftest; caught before any run) |
| P55 | Bounds called exact for one instant per event while each ambiguous fill / candidate pair moved independently - an outer relaxation (the review's case: [-10, 20] vs the coherent [0, 10]) | Solve jointly: enumerate each component's identity assignments (each decouples into one-instant sweeps); where that is too large use the relaxation and LABEL it with its fills and gross; prove the solver against a brute force |
| P56 | Contradiction totals over a restricted population (unique-event fills only) silently drop the ambiguous fills (43 of 59 counted in the review's all-contradictory case) | Aggregate per fill over ALL its candidates (all / some / none / unlinked) and reconcile every split to every fill and its gross |
| P57 | A mirror of the kernel's cancel timing that ignores its order of a grid instant: the kernel takes an instant's trades before its decisions, so at zero latency a structural cancel decided at g still lets a trade at g fill - the first real day was refused by a guard that called that fill a violation | Mirror the kernel's order (at zero latency a cancel acts just after g); run one real day before all days to surface tie cases the synthetic tape lacks |
| P58 | A timing source centred on a STATUS timestamp: REST executedAt is the Confirmed second (0 / 1 / 10 s after Matched on own legs), yet the WS pending link (+-1.5 s), the E2 book-drop search (+-600 ms: 'executedAt is the true time rounded to the second') and S1's imputed window (+-500 ms) are centred on it; a match 1 s earlier is half outside the drop search, a 10 s one outside all three, and the search returns another trade's drop or increment (the 11-09 lower witness: an E2 anchor 10.1 s after the order's last possible match) | Read the stamp's event semantics before building a window on it (C20); search the whole semantics range and carry EVERY value-consistent candidate (S3: pf_keep_pull_exec_windows.sem_windows); test the windows on known lifecycles at every admissible clock offset (K6) |
| P59 | Three instrument readings that said more than their inputs: a lifecycle check of a PROXY (engine anchor +- width) instead of the instrument's own windows; an acknowledgment's upper bound read as a latency and only its p95 tested (the activation range's lower end never checked; legs, not orders, counted); every empty event window labelled 'contradicted by the REST evidence' when 708 of 748 were legs that cannot share one instant | Test the instrument's own windows (K6); per UNIQUE order, intervals with both endpoints: contradicted / compatible-unidentified / certified (K5 v2); split every contradiction by cause with a reconciliation and its falsifier (review of 1fd77004) |
| P60 | A timestamp hidden in an identifier: every REST match record carried a settlementId - a UUIDv7 with the venue's ms creation time - while the timing work built windows from the second-resolution executedAt, value-matched WS increments and book-drop searches | Inventory every field of a raw record and decode id formats (UUIDv7, ULID, snowflake) before building a timing proxy; a creation time bounds the event it records from above only - test it on identity-safe own legs as interval constraints (one shared clock, a nonnegative lag per event), not by a constant-offset fit (P61; corrected after review 52c45d57) |
| P61 | A feasible common fit read as a per-event bound: K8 found one constant d = t_set - match fitting all 99 own legs and turned d_hi - K7.lo into a 259 ms maximum creation lag for every public trade, plus "measured" notice (162-655 ms) and slow-cancel (10 of 77) ranges and "timing cleared"; a two-event world with lags 10 / 700 ms fits the same observations (review 52c45d57; USER fix 9a114cc1) | Existence of one explanation is not identification: model the shared part (clock offset) and the per-event part (lag >= 0) separately, bound each event from its own constraints, plant a variable-lag world as the falsifier of any fitted bound, and when a new constraint narrows a gate's offsets keep the declared basis and report the narrower one as a separate, conditional reading |
| P62 | One clock interval for every endpoint: K6 applied K7's status-clock offsets ([-226.4, +49.3] ms, floor-second resolution) to S3 windows whose binding ends are WS book stamps, so 3 known fills read "avoided" at offsets the book clock never takes; the bot's own frame receipts bound the book clock near -60 ms (timing case audit 2026-11-18) | Give each endpoint its clock domain and each domain its own bound from receipt causality on identity-matched records; a contradiction that appears only at an extreme offset is a clock question before it is a window question - locate the binding endpoint and its domain first |
| P63 | An id unique only within its scope read as global: the audit's v1 keyed pfmm input-journal records by the engine's order id, which recurs per market (id 146 in many markets), so the leg's own Accepted was never compared and A0 failed on all three legs (timing case audit v1, fixed in v2) | A "not exactly one" identity failure is an identity-key question before it is a finding; key ids by their scope and plant a same-id record from another scope as the falsifier. Same family in the census (v1): a settlement's trade id is shared by two own orders - key fills by (order, trade) |
| P64 | A reference field reproduced by an inferred definition: census v1 / v2 compared the case table's confirmed cancel with the first answer, then with the first not-live answer, while the fill-clock audit defines it as the order's first CancelPendingAudit only - 10 legs read as instrument failures each time (2026-11-18) | To reproduce another receipt's field, read its builder's definition (here pf_fill_clock: cancel = t_CancelPendingAudit) and mirror it exactly; a planted case must be consistent with that definition, or the selftest certifies the wrong rule |
| P65 | An audit's population read from a moving path: the case audit selected its legs from the ledger's CURRENT known receipt (OUT_K) although its declaration named known v5; the rerun failed once v7 was due, and would otherwise have silently changed population; and two mutants were "killed" by crashes (a deleted field, an unbound result) that prove nothing about the checks (2026-11-18) | Pin every declared input to its receipt path, never to a module's moving constant; classify every mutant kill by its message and fix crash kills (plant the wrong VALUE the mutant names; guard the selftest's later blocks) |
| P66 | A request count is not a send count, and a reproduction population must match the instrument's: the per-cancel study v1 counted retries from the bot's Control/Cancel (one per order on both runs - 0 retries) while pf-exec's re-sends after refusals (HTTP 429) appear only as kernel outbox entries {"One": {"cid"}}; and its C5 compared census v4's 86 FILLED orders with CANCELLED orders, so the one never-cancelled census order mismatched by construction (2026-11-18) | Count the act where it is journaled (outbox sends, every answer record); compare a reproduction on the population both sides define (the case table's requests), in both directions; read the format of every journal record kind before declaring a count on it |
| P67 | Hour padding inside my OWN new module reached a sealed day: pf_settlement_times v1 padded every day 1 h before / 2 h after with no day rule, so the readiness loop's five-day `all` phase (day 10-27) opened the sealed 10-28 00Z / 01Z REST match hours (670k records, filtered to 10-27's markets; 18 legs' settlement times used them) - with P4 / P11 / P35 already on record; and its mutation harness counted crashes as kills (2026-11-18) | Every reader refuses sealed / forward hours before opening (pf_settlement_times v2 hour_allowed, like part_allowed), boundary legs get a status; before a run touching 10-27 / 10-31 / 11-03 audit every module of the chain for hours_of / extra_after / glob; a mutation kill needs the selftest's own failure message; a void output is set aside and the USER decides deletion |
| P68 | A pre-activation (POST) order state read the activation frame: pf_pipeline_export v1's known_steps (the convention of pf_stop_ev_accounting.known_state) gave a POST row queue values only when no book update arrived in the 58 ms between the decision and activation, so five POST inputs and the queue-unknown flag encoded a FUTURE ARRIVAL (review 89caa74c P1; Oct 27: 3,936 of 28,038 eligible POST rows flagged known); the run's causality falsifier perturbed only the market-feature builder and the parity check compared with the same convention, so both passed. RETAIN rows (after activation) are not affected | Build a pre-activation state only from the frame known at the decision; test the COMPLETE feature vector (market + own-order inputs) against future changes in receipt times as well as values, with a same-time positive control; supersede the export and every POST fit that used it |
| P69 | A coherence flag that hid a moment behind a division guard, a parity that sampled actions, and a reconstruction that broke at a clip: benchmark v2 set the implied move to 0 when E[q] = 0 and accepted a nonzero E[q · move] there (23 / 15 RETAIN rows on Oct 26 / 27, all after the order's first pull, so no trigger or value changed); the keep / pull test compared ACTIONS on 2,000 sampled rows, so it neither met the boundary nor could see an impossible positive value (both keep). Checking every row then found the parity's own rebuild of E[q \| fill] = E[q] / P one ulp above the remaining-size cap on 451 Oct 26 rows, which the contract refused (review 1adf6a33 P2) | Coherence is a round trip: the rebuilt forecast gives back every moment and the mapped value under a declared tolerance, checked on every row; rebuilds snap to their clip bounds within that tolerance; falsifiers cover both signs, nonfinite, tiny and boundary values |
| P70 | Report sentences that no code computed: the v2 result report attributed the whole MODEL-J - PULL-ALL difference to the ~1% of orders never pulled (computed: later pulls +954 / -822 c, never pulled +995 / +252 c on Oct 26 / 27), and read the neutral POST label (the value if never cancelled) as the value of entering under the cancellation rule (review 1adf6a33 P2 x2) | Every attribution comes from code whose groups sum to the total; a label supports a conclusion about a decision only if its continuation is that decision's |
| P71 | Direct regression on paired-advantage labels is noise-dominated: the new candidate's heads (91 inputs, pinned LightGBM, fitted Oct 24-25) predicted -10 to +10 c where the realized values stay near 0 or below in almost every fixed bin; acting on predicted > 0 posted about half of all opportunities and kept orders it should pull (at B -2,032 / -11,865 c on Oct 26 / 27, against pi0 +478 / -2,608); its prediction, economic and practical gates fail. Under the END-mark valuation every fill of an order carries one per-share value, so an order's paired and neutral labels share their sign | A new target needs a head whose structure fits its distribution (e.g. P(fill in the window) x E[value \| fill]), declared and counted before evaluation; judge it by calibration at the decision boundary in fixed bins, not by rank |
| P72 | Two diagnostic defects in the paired receipt (review 0026ab85 P2 x2): (1) "own-policy reached" rows were cut at each order's first predicted pull but never intersected with the head's own POST admissions, so 58,287 / 67,329 of A's 126,063 / 144,060 reached rows (Oct 26 / 27) belonged to orders A never posted, and the KEEP groups' combined label value flipped (Oct 26 -7,374 -> +1,112 c, Oct 27 +5,291 -> -4,759 c); (2) `pair_qm` subtracted two moves referenced to different mids (the decision's and pi0's later pull's), so 942-1,338 POST and 10,568-22,626 RETAIN rows per day failed the value identity, mostly with zero paired quantity. No value, model or verdict changed (rerun from the saved models, compare_v1_v2.py all True) | A diagnostic population joins the head's own executed decisions (admission, generation, liveness) and names the counterfactual separately; every exported component of a value is referenced to the same state as the value and passes its own identity on every row, not only the total |
| P73 | The four-part review of the paired run (R0; module declared and committed before its data run, 38/38 mutants). **Validity:** PASS on Oct 26 and 27, no open defect: labels match the engine's fills; the value identity holds on every row; timing, populations (two sources) and accounting all reconcile to 1e-6 c. **Prediction:** A fails 23 of 24 old-gate groups; POST predicts +1.7..+2.9 c per row and realizes at most +0.02. **Controller:** A is below N0, PI0, NEU, E1 and A-PA on both days. The evaluation's "matched control PASS on both days" compares with the null's MEAN; with its spread (exact variance, 1,000 draws) it passes on Oct 26 only (z +3.34 / +0.51, p 0.001 / 0.30). The practical predicates against the same-admission PULL-ALL hold by construction (nesting). **Risk:** A's severe loss is largest in the continuation window, its loss per episode highest in the market window's last minute, 86-88% of its loss sits at spreads of at most 1 c, the movement component is negative and the spread component positive. Young fills carry 91% / 56% of A's net value, yet under each B1a weighting A stays below PI0, NEU and E1 | A matched null is a distribution: a gate compares with its spread at a declared level with at least 200 draws (rule 6), never with its mean. A comparator that truncates the candidate (same admissions, an earlier pull) makes "more quoting" automatic: compare quoting against a policy that is not nested |
| P74 | The committed keep / pull fills table (keep_pull_20261117 fills.parquet) holds ONE row per distinct trade time: several public trades in the same ms are one row, as SC.fills_g differences cumulative fills over np.unique(trade times). An engine that records one fill per public trade disagrees with it row by row on 47 + 1 of 200 Oct 24 orders while every END value, price and the C-kernel parity agree; summed per trade time all 48 are equal (R1 slice v1 vs v2) | Compare fill tables in the unit the reference records (here per trade time), and keep a value-level check beside a row-level one: a row-count difference without a value difference is a representation mismatch to diagnose, not to absorb |
| P75 | R1 engine (a9303c1f): the structural rule ran in the engine and skipped orders by ENGINE-TRUTH remainder (rem <= EPS), so an unacknowledged full fill changed the client's state (live vs cancel_pending) and the other side's view before the fill notice (review 043ca403 P1, reproduced at the code). The existing causality control perturbed only events AFTER the decision, which cannot see an earlier match with a later notice. Fixed in R1 v2: client structural requests on client-known state (F10: zero / partial / full hidden fills, both sides) | A client rule must read only client-known state. An engine-truth guard, even one that only skips no-op work, leaks private execution truth into decisions. Causality controls must also hide events that happened BEFORE the decision but are not yet notified |
| P76 | R2-A census (Oct 23, first 128 originals per side): a declared positional v1 / v2 comparison FAILED although every row's content was identical; the two no-path rows had moved to the end when the rows began to be collected per episode. That also showed the census was not in the manifest's declared order (c68a072c: stable original identity, offset, generation, decision). Fixed with a canonical sort; v3 = canonical(v2) exactly. Separately, a byte-order mutant of the SHA-256 phase is EQUIVALENT: 256 = 1 mod 5, so an integer mod 5 is its byte sum mod 5 in either order | Comparisons of tables declare their key or order; a positional comparison of an unordered collection tests the collector, not the content. Before chasing a surviving mutant, check whether it can change the output at all (an equivalent mutant needs a proof, not a test) |
| P77 | R2-A v2 (review d10d3698; Oct 23 rehearsal, 8 consumed originals, every row): (a) the R2-A v1 "full-row" causality check never compared the STORED row - it compared a fresh rebuild with a perturbed rebuild, so four stored-field corruptions passed (Codex's counterexamples); the v2 check rebuilds the stored 107 inputs independently (1,372 / 1,372 equal at float32 on the real rehearsal). (b) The first future-only world for the engine cut the tape on the RECEIPT clock (the export's perturbation boundary, the last frame received by the decision): 51 / 1,372 real rows then differed, all through the path (perturbed windows alone 0, unnotified fills alone 0, future fair alone 0, path alone 51), with the generation absent at the decision in the perturbed world - frames received after the decision precede it at the venue, and the engine matches at venue time (a post-only refusal at activation, which the client learns at POST_NOTICE 0). The client view reads the received frame, so nothing leaked: the instrument rewrote the venue's past. Fixed: the engine's world cuts on the venue clock (frames after the last frame at the venue by the decision) and halves every trade whose fill would be unnotified at the decision; the market data keeps the export's receipt-clock perturbation. (c) On the declared 256 run (r2av2), 2 / 2,765 checks failed because one random future draw built no path at all (no valid END mark; the next 7 seeds build): a world the instrument cannot build is NOT EVALUABLE (up to 8 deterministic seeds; PASS requires zero), never a pass and never a leak; r2av3 then read 2,765 / 0 | A causality falsifier must cut each component on its OWN clock: the client's market data at receipt time, the venue (and the client's own-order notices it emits) at venue time. A receipt-clock cut applied to a venue simulation manufactures failures that read exactly like look-ahead; decompose a failure by component before calling it a leak. A randomized falsifier needs a declared not-evaluable status for draws it cannot build. A check that rebuilds is only a check of the stored output when it compares the stored output |
| P78 | R2-A launch gate (review 4cd7b45f; synthetic suites and the frozen 256 of consumed Oct 23): (a) the runner's watchdog mutant (no process exit) PASSED its suite: the watchdog test spawned `pf_r2_runner.py` by its file path, so the child ran the file on disk - the original code - and never the mutant copy under test; fixed with an injectable exit tested in-process (a breach and a quiet control, run first because a broken watchdog ends every later run), the subprocess kept as an end-to-end check of the real `os._exit` path. Two more runner mutants crashed instead of failing a check, at a refusal the selftest had not wrapped. (b) The first gate run on the 256 FAILED its declared resume-identity check: the uninterrupted (A) and interrupted-and-resumed (B) plans differed in exactly one field, `tag` (their output location), so every record differed in its plan hash while the parts, support and readings were identical. The synthetic resume test had used one tag in two directories, sharing the very property that varied in the real run. Fixed: the plan binds content only and finalize derives the receipt names from the directory; the rerun (gate2) is the accepted demonstration | A falsifier must execute the code under test: a test that launches a module by its file runs the file on disk, not the mutant copy - test the logic in-process and keep the subprocess only for the real path. A fixture that holds constant what production varies (here the output tag) cannot test that variation. An identity a plan is meant to certify must exclude everything that is not content |
| P79 | R2-B full-day acceptance (consumed Oct 23): the declared acceptance's run-disposition check (6) FAILED its first full run on the instrument, not the build. It globbed every log in `logs/`, and the production run redirected its own output into `logs/`, so it read its own unfinished log (run_light writes the footer only at exit) as a run without a footer. The dry run on the 256 slice had written its log to the scratchpad, so the rehearsal never met the condition. In v1's own output the 17 build logs all passed. Fixed in v2, which changes only that predicate (v1 kept, with the diff): `accept_logs.py` requires the declared build logs and excludes the acceptance's own logs by name. Its 11 falsifier cases run inside every acceptance, 9 / 9 mutants are caught, and dry runs now write into `logs/`, where a planted rc 1 and a missing declared log each turn (6) FALSE | A dry run must use the production output paths, or it rehearses a different instrument. A checker that reads a directory must exclude its own outputs by name and require the declared inputs, so a missing input fails rather than passing unseen |
| P80 | pi0-50 teacher instruments (synthetic suites). The first mutation run caught 40 / 43: (a) a parquet-hash mutant passed because the identity test truncated the parquet, so the downstream sampled-ok count refused the input anyway; (b) a sampled-ok-count mutant passed because a redundant end-of-run total refused the same input; (c) a "decisions not logged" mutant crashed the selftest (KeyError) instead of failing a check, because the rollout summary returned a stub for zero decisions. Fixed: identity tests change one value and keep every count, so only the guard under test can refuse; the redundant total became a per-part group-assignment guard with its own case and mutant; the summary always returns its full structure (44 / 44). Found by the selftest before that run: pandas 3 keeps an out-of-range `pd.cut` label as NaN under `astype(str)`, so a `'nan'` string test never matched and the horizon status fell through to insufficient support; labels now come from the categorical codes. The first causal falsifier could not reach its condition: a live-order leak, with a synthetic teacher that never posted. It now runs under always-POST stubs, alongside an unreceived-frame leak that applies in every state | A refusal test proves a guard only when every other guard would pass the input: change one property, keep every other invariant. Two guards over one property hide each other from mutation, so give each its own property. A falsifier must provably reach its condition: count the states it ran on. Across library versions, compare categorical codes, not string renderings |
| P81 | pi0-50 teacher fit (consumed Oct 23). (a) Weight scale is a parameter: the census weights sum to 1 per original × side × head, about 1/157 of a retain row each. With the pinned `lambda_l2 = 10`, a 200-row leaf would carry a hessian of about 1.3 against 10, shrinking every leaf about 10× against the unweighted legacy J. So each training set's weights are scaled by n / Σw, declared before the fit; the relative weights are unchanged (synthetic 10-round spread 3.93 against 1.34 raw). (b) A file-backed `lgb.Sequence` fit equals the in-memory fit only up to `bin_construct_sample_cnt` (200,000 rows): measured equal at 150,000 and 199,999, different at 250,000, where the two paths draw different deterministic bin samples. (c) The streamed RETAIN fits peaked at 1,360–1,365 MiB, driven by the 200,000-row float64 bin sample and the binned data: 170 MiB under the 1,536 MiB guard | Weights are not scale-free under L2 or hessian floors: fix the scale explicitly. A streamed construction is a different, deterministic model above the sample size: declare it, never claim equality. Size memory from the sampler and the binned data, not from the raw matrix |
| P82 | R2-D label adapter (review 8cc1dc49 P1; synthetic suites, then consumed Oct 24–25). A stateful policy must be bound to EACH executed branch. The frozen teacher reads its inputs from a bound branch, while `pf_branch_engine.pair` deep-copies the fork per arm and passes one policy object, so the teacher read the wrong arm (review's spy: 98 disagreements in 397 callbacks). Fixed outside the frozen closure: `pair_bound` mirrors `pair` with a per-arm teacher factory and a binding check at every callback, requiring the engine's view to equal the bound branch's own view. A teacher bound to the fork copy and a reused first-arm teacher are both caught. Three more defects were found while writing the adapter, before any real run: (a) a two-day loop that rebinds `pairs, fair, depth = load(day)` holds the previous day's ~1 GB while the next loads, because Python evaluates the right side first; the days are now released explicitly; (b) the label records lacked the arm probes' causal / parity results that the gate needs; (c) a world rollout's census fingerprints carried the bid original's identity, so ask-side pi0 forks never matched; fingerprints are now taken under the focal original's identity. The adapter's first mutation run caught 6 / 9 in one shard: two escapes crashed (refusals not wrapped as check failures), and one was an equivalent mutant (the fork copy before its first view, which `pre_tick` already made immutable at the fork tick) | A policy that holds state is part of the branch it acts on: bind it per executed copy and check the binding at every call. Release a loop's large inputs before the next load, not after it. A mutant that only a broken neighbour can expose is equivalent: document it, never count it |
| P83 | Runner v4 (review 8cc1dc49 P2). A disposition matched by file NAME covered a later stop written to the same file, and a status overwrite could erase a stop entirely. Stops are now immutable events, keyed by the sha256 of the status bytes, in an append-only `stops.jsonl` that every process archives before it writes a status. A disposition covers only identities of its own plan, each with a reason. A run held by an earlier stop now writes `HELD`, not `STOP_RESOURCE`: under content identity, a held run recording a new stop would have demanded a fresh disposition forever. Two v4 mutants first crashed (a selftest step removed a file the held run had correctly not re-created); fixed, 29 / 29 | Identify events by content, never by a reusable name. Keep histories append-only. Give "held because of the past" its own state, so that the waiver chain terminates |
| P84 | R2-D bounded label build (consumed Oct 24–25, 2 × 32 worlds, 128 pairs). (a) **Cost:** 6.06 s per pair (mean, including the causal probe on every 7th arm decision). Labelling every ok candidate of plan v2's every-fifth-tick population is infeasible at that rate: about 9,100 / 12,700 core-hours for Oct 24 / Oct 25 (15k worlds × 350–500 ok candidates per world). The production label set needs a declared, much smaller sample or a cheaper continuation. (b) **Memory:** two-day processes peak at 1,455–1,652 MiB for identical work (run-to-run variance; heap retention across days, with the system Arrow pool and `MALLOC_ARENA_MAX=2` already set). In attempt 1, a 70 MB manifest of every candidate row pushed a resume pass to STOP_RESOURCE; candidates are now streamed to a deterministic gzip, and production should run one process per day. (c) **A control compared a live result with its JSON round trip** and failed on every pair, because integer dict keys become strings; it now compares through the writer's own serialization, with a Y + 1 falsifier | Project the full population's cost from a bounded run before planning it. A multi-day process inherits the previous day's heap, so run one unit per process. When one side of a comparison was serialized, serialize the other the same way, and prove the comparison can fail |
| P85 | R2-E attempt 1 (consumed Oct 24–25, plan step only). A new process step was launched without the guard: the first pilot plan called `real_inputs` for every selected market of both days in one process and peaked at **2,132 MiB, over the 2 GiB rule** (run_light; no label existed). Review 4393ad19 P2 had named the plan path. Fixed: every process of the runner (plan, run, finalize, controls) starts the 2,048 MiB watchdog and the 1,536 MiB checkpoint on its first line; hours and tracked hashes are computed without arrays and checked against `real_inputs` in every run. **Rule: a new process step gets the watchdog before its first allocation, not after its first breach.** |
| P86 | R2-E attempt 2 (consumed Oct 24–25). Every partition latched STOP_RESOURCE while loading (1,595–1,631 MiB against the 1,536 checkpoint; nothing promoted, every stop archived, the other parts HELD). A 2-minute load profile (`load_profile.py`) found the cause: each 8-world partition built all 15,352 worlds of its day (~580 MiB, 55 s). Fixed: a partition builds only its member worlds, and a missing member refuses. Attempt 3 then peaked at 1,119–1,164 MiB. **Rule: profile the per-process load path on a real day before a distributed launch; an O(day) structure in an O(partition) process is the usual culprit.** |
| P87 | R2-E attempt 3 (measurement only). I edited `pf_r2_labels.py`, which is in the runner's source closure, while three partitions ran. The validator refused A4's promotion: "the record was produced by other sources / the executing sources differ from the plan". This was the review's B1 binding firing on real data. A0–A3 and A5 promoted; attempt 3 is superseded and its labels were never read. **Rule: never edit a source a running job reads; the source closure makes the violation fail closed instead of mixing code versions.** |
| P88 | Mutation suites (review 0ca01d1f B6). A harness shard is two processes (itself and its child) for one core, so under the 5-process cap only 2–3 of the 4 cores ever ran mutants. The selftests also ran every block after an early failure: the v1 no-cap mutant labelled every candidate for 70 min. Fixed: fail-fast selftests (v1 raises before its end-to-end block; v2 at the first failed check), and one mutant per `run_light` job (`pf_mutant_one.py` / `pf_mutant_queue.sh` / `pf_mutant_summary.py`: one process per core). The summary refuses a missing record, an escape, a crash, a failed control or mixed sources (its own selftest). |
| P89 | R2-E pilot labels (consumed Oct 24–25; 48 worlds, the first-ranked of each (day, UTC hour) stratum of the frozen r2_label_sample_v2; 288 pairs, all ok; as of 2026-11-20 18:57Z). **The paired labels are sparse:** 276 / 288 are exactly 0 c; 8 positive and 4 negative, from 10 of 96 originals (their union) in 9 worlds. *Corrected 2026-11-21 (review 38febc0b item 3; superseded in the R2-F receipt): the receipt's 11 added the 7 originals with a positive label to the 4 with a negative one; one original has both.* POST: 183 / 192 zero, mean +0.88 c, range −165 to +226 c. KEEP: 93 / 96 zero, mean −0.18 c. The 5 largest \|Y\| carry 88 % of the total. Under the frozen pi0 continuation, a forced POST / KEEP changes the 5 s outcome only when it changes fills. The converse fails: 21 pairs changed their fill lists, 9 of them only the path (Y = 0, equal cash and inventory), 12 the economics (Y ≠ 0). Expect ~4 % nonzero labels (about 770 in the 18,432-pair sample): a candidate has a very sparse regression target. **Validity:** 0 causal mismatches in 9,715 probe checks, 0 parity in 9,183, 0 binding in 66,280; the delivered positive control changed the fork inputs on 191 / 192 rows; all 288 reversed pairs equal. **Cost:** 5.0 s a pair (max 9.6), 55 s loading a partition. The full sample projects at 27.0 core-hours (bound 46.1), under the 40 ceiling. About two thirds of a pair's time is the frozen teacher's causal probe (an independent full feature rebuild every 7th decision). Label-only: no model skill measured. |
| P90 | R2-F instruments (synthetic suites, then sizing the declared checks before they ran; no label read). (a) **A check added in a round can mask an old test.** The first v2 suite on the freeze caught 107 / 114. Five corruptions were refused first by a neighbouring check added in the same round, so the check each one named was never exercised: a NaN mark by the common-mark check; a zero fill at 1e9 ms and a pre-fork fill on a 0 ms fork by the fill-time check; a failed pair without its fingerprint by the fingerprint check; a popped decision by the callback count. One check had no corruption of its own. One mutant is equivalent: the status-against-result check, because three status branches refuse every mismatch. The six tests were fixed in the selftest only; run 2 caught 113 / 113, with the module unchanged. (b) **A checker is a process too.** The declared checks decoded all 96 partitions' rows at once. Decoded rows take 5.32 MB per MB of JSON (measured on the parity output), and production partition 0 held 3.65 MB of row JSON, so ~350 MB over 96 partitions: ~1.9 GB plus the module, over the 2 GiB rule (the declaration's projection, logs/declaration_v1_2.txt). v1.2 holds one partition at a time; v1.1 and v1.2 wrote identical outputs on the parity output (all 7 CSVs byte for byte, checks.json apart from its asof; the comparison has a neutral control and two falsifiers), and v1.2 then peaked at 283 MiB on the production checks | When a round adds checks, rerun the mutation suite and re-isolate every corruption the new checks could refuse first. Size every process of a round from the production byte count before it runs, the checkers included |
| P91 | R2-F production labels (consumed Oct 24–25; the full frozen r2_label_sample_v2, 3,072 worlds, 64 per (day, UTC hour); 18,372 picks, 18,249 ok pairs; as of 2026-11-21 00:29Z; checks A–H all_true = true). **17,706 / 18,249 ok labels are exactly 0 c (97.0 %)**; 203 positive and 340 negative, from 493 of the 6,084 originals with an ok pair (union) in 468 of 3,072 worlds. POST: 11,797 / 12,168 zero, mean −0.42 c, range −720.0 to +940.6 c. KEEP: 5,909 / 6,081 zero, mean −0.40 c, range −510.0 to +525.0 c. The 5 largest \|Y\| carry 11.4 % of the total, the top 1 % 83.5 %. **Fill paths:** 1,473 pairs changed their fill lists: 926 only the path (Y = 0, equal cash and inventory), 543 the economics, 4 other. **Weighted means** (w = 1 / (pi N q); descriptive, no interval): POST −0.48 c (ESS 6,386), KEEP −0.39 c (ESS 6,066). **Validity:** 145,045 causal probe checks (0 mismatches), 138,385 parity (0), 4,435,006 binding (0); 71 zero-callback arms, each reconciled with its decision log. **Cost:** 15.46 core-hours (R2-E projected 26.97 with the probe at every 7th call), 2.52 s a pair, 52.3 s loading a partition, peaks ≤ 1,271 MiB. Label-only: no model skill measured. | Design the candidate stage for the nonzero support (543 labels from 493 originals in 468 worlds), not the ok-pair count: rows of one world or original are not independent opportunities, and two consumed days are below the five-day interval rule |
| P92 | R3 ADV2-RICH v1 (fitted on consumed Oct 24–25, evaluated on consumed Oct 26–27; the declared sample 18,132 ok pairs, the nested replay 380 ok worlds × 8 policies; as of 2026-11-21 06:11Z; checks v2 all_true = true). **Prediction:** RICH's weighted MSE / zero is 1.001–1.068 on the POST head (below zero in 0 of 4 day × side cells) and 0.961–0.993 on the KEEP head (4 of 4); below FAIR in 6 and MECH in 6 of 8 cells. Screens (RICH, 16 groups): PASS 1, FAIL 11, INSUFFICIENT_SUPPORT 4. **Local value** (pi0-conditional): RICH's POST value is negative in 4 of 4 cells (never posting is 0); its KEEP value beats always-keep in 4 of 4 and always-pull (0) in 1 of 4 (always-keep is negative in 4 of 4). Control: lift > 0 in 2 of 4 (day × head), above the draws' p95 in 0 of 4. **Replay (diagnostic):** 10-26: RICH − PI0 -2,951 c, ENTRY_ONLY − PI0 -2,370, RETAIN_ONLY − PI0 -355, FAIR − PI0 -5,084, MECH − PI0 -6,114 (PI0 total -265 c, 188 worlds); 10-27: RICH − PI0 -3,284 c, ENTRY_ONLY − PI0 -2,409, RETAIN_ONLY − PI0 -78, FAIR − PI0 -4,873, MECH − PI0 -5,868 (PI0 total +32 c, 192 worlds). **Churn:** 59 % of RICH's reviewed generations are pulled at the first review, 100 ms after the post; on those, the POST advantage at the post averages +1.43 c and the KEEP advantage at the review -1.78 c: two different targets, not a same-target reversal (review 371aab56 item 2; the hybrid losses are not an additive decomposition). **State shift:** 72.5 % of RICH's own absent-state model decisions are at generation ≥ 3 against 3.0 % of the POST training rows; the reached-state MSE / zero exceeds the neutral one in 3 of 4 day × head cells. Fallbacks: 10 of 18,132 evaluation rows; 1,695 of 23,170 RICH live replay callbacks outside the training range. Cost 18.63 core-hours, peak 1,260 MiB. | The POST head shows no incremental skill here: MSE above zero and a negative local value in all 4 cells. Most of RICH's reviewed generations (59 %) are pulled at the first review, 100 ms after the post. Any next candidate is a new declared one (multiplicity); two consumed days carry no interval. |
| P93 | R4E ADV2-ENTRY-SMOOTH-v1 (one declared smoother POST package: min_data_in_leaf 1,000, 50 rounds; PI0 retention; fitted on consumed Oct 24–25; evaluated on R3's 12,088 Oct 26–27 POST rows, equal to R3's in keys / labels / weights / RICH predictions; the 384-world own-state replay; as of 2026-11-21 07:20Z; checks all_true = true). **Prediction:** SMOOTH MSE / zero 0.996–1.004 (below zero in 2 of 4, below RICH in 4; RICH 1.001–1.068). **Declared entry predicates** (per day × side): selected POST value > 0 in 0, screen PASS in 0, above the draw mean in 1 and p95 in 0; the conjunction in 0 of 4 (4,122 admissions against RICH's 6,350). **Local value:** above never posting in 0 of 4, above RICH in 3. **Replay (diagnostic):** 10-26: SMOOTH − ENTRY_ONLY +164 c (42 above / 41 below), SMOOTH − PI0 -2,207 c, ENTRY_ONLY − PI0 -2,370 c; generations 3,540 against 4,611 (188 worlds); 10-27: SMOOTH − ENTRY_ONLY +884 c (44 above / 33 below), SMOOTH − PI0 -1,525 c, ENTRY_ONLY − PI0 -2,409 c; generations 3,712 against 4,745 (192 worlds). The re-run controls equal R3's episodes in every world: true. **Reached SMOOTH entry states** (both heads on identical inputs): SMOOTH below RICH on 1 and below zero on 0 of 2 days. Cost 1.38 core-hours, peak 1,186 MiB. | No demonstrated entry skill: the declared conjunction (selected POST value > 0, a PASS screen, above the draws' p95) holds in no day × side cell. The smoother package moves the POST error toward the zero baseline (MSE / zero 0.996–1.004 against RICH's 1.001–1.068) and posts less, without positive selected value. A further entry candidate is a new declared one (multiplicity); two consumed days carry no interval. |
| P94 | ENTRY-TARGET-AUDIT-v1 (the existing POST / WAIT labels decomposed; no fit, no new label, no replay; 24,416 POST rows of R2-F's Oct 24–25 and R3's Oct 26–27 accepted datasets with every status, plus R4E's 760 reached pairs; as of 2026-11-21 07:51Z; checks all_true = true). Y = V_initial (the forced generation's fills at the END mark) + D_focal + D_opposite holds on every accounted row. **Oct 24–25 (in-sample):** meaningful share 0.030, initial no-fill share 0.971, Σw|Y| / Σw|V_initial| 0.945, diagnosis rare_execution. **Oct 26–27 (adaptive):** meaningful share 0.028, initial no-fill share 0.974, Σw|Y| / Σw|V_initial| 1.141, diagnosis rare_execution. The sets agree. The frozen models' POST groups carry a higher mean V_initial than their WAIT groups in 3 of 4 cells (SMOOTH) and 2 of 4 (RICH). | Rare execution only: the forced 50 ms deviation rarely changes execution, so relabeling the initial-generation component alone will not solve the entry problem. |
| P95 | ENTRY-EXPOSURE-v1 (the same original-time neutral mandatory POST under WAIT_PI0 / POST_PI0 / POST_KEEP_INITIAL; consumed Oct 24–27, 4 hash-ranked worlds per UTC hour; 768 forks, 756 ok, excluded 12 world:no_path:missing_endpoint; as of 2026-11-21 09:27Z; checks all_true = true under checks v3 after two in-band supersessions: freeze 2b `5ece0c98`, where the KEEP wrapper's override counter also counted the causal probe's decide calls on 424 forks, so the override readings now come from the decision log; and freeze 2c `46a2eabc`, a NaN-aware checker comparison. No value changed). PI0's stored pair reproduced on every evaluable fork: true. **Mean D_EXPOSURE = R(KEEP) − R(POST_PI0), both sides per day:** Oct 24 -9.361 c (190 forks); Oct 25 -9.477 c (190 forks); Oct 26 -11.588 c (186 forks); Oct 27 -19.491 c (190 forks). P(initial fill) PI0 0.0251 → KEEP 0.4021; 286 additional-fill forks (mean D_initial over them -34.460 c, 0.650 negative). Σ D_initial -9855.5 c, Σ D_rest +417.9 c. **Diagnosis `pi0_better`.** Supersedes P94's "rare execution only" wording: changing Y to V_initial alone would retain the observed sparsity under PI0 (review 3d8bf5ad item 1). | PI0's early pull avoids value-losing exposure on every consumed day: keeping the initial order costs value, so later work focuses on adverse-selection discrimination, not longer resting, larger size or unconditional posting. |
| P96 | ENTRY-RETENTION-DISCRIMINATION-v1 (PI0's frozen forecasts at the shadow entry, the first review and the first pull of ENTRY-EXPOSURE-v1's forced initial orders, against matched neutral-hold targets; no fit; consumed Oct 24–27; 768 forks, 756 ok, excluded 12 world:no_path:missing_endpoint; as of 2026-11-21 10:24Z; checks all_true = true). Entry (would_WAIT): 712 of 755 selected, mean value -13.22 c vs matched null -13.27 c, percentile 0.544; MAE V 35.54 vs zero 27.63 vs edge×E[q] 31.49 c. First review (PULL): 697 of 718 selected, mean value -13.87 c vs matched null -13.94 c, percentile 0.608 (thin); MAE V 39.83 vs zero 27.04 vs edge×E[q] 31.32 c. Entry → review: V -13.74 → -20.95 c, flip share 0.050. Restates P95 (review 73f6cfa6 item 1): suppressing every discretionary PULL of the forced initial generation loses on these forced forks; that does not show the first pull was necessary. | `forecasts_fail`: Actual-state value forecasts fail (no better than zero, or a mechanical flip without economic separation): the target / representation / model mismatch should be fixed before another conditional-retention fit. |
| P97 | PI0-ADMISSION-EXPOSURE-v1 (the same keep-the-order contrast on 329 of the 689 POSTs PI0 itself made in the R4E replay, consumed Oct 26–27, four per decision-UTC cell with inclusion weights; no fit; as of 2026-11-21 11:12Z; checks all_true = true). **Weighted mean D_EXPOSURE = R(KEEP_SELECTED) − R(PI0) per day:** Oct 26 -16.901 c (166); Oct 27 -2.872 c (163); pooled -9.367 c (selected generation -9.270); P(fill) 0.066 → 0.303. First-review PULL selection: No first-review selection advantage is demonstrated on this sample (not identified when thin or degenerate). RETENTION v2 (supersedes P96's MAE-gated `forecasts_fail`): At the forced entries, V's squared error is below zero's: the earlier MAE-based failure reading does not hold for the mean forecast. At the forced first reviews, V's squared error is above zero's: retention calibration remains a problem. | `admitted_longer_harmful`: Longer exposure of PI0's own admitted orders loses on both consumed days: later work should focus on admission and remaining-value discrimination, not unconditional duration. |
| P98 | PI0-MOVEMENT-CALIBRATION-AUDIT-v1 (PI0's frozen movement head on the 329 admitted generations, inclusion-weighted, Oct 26–27, against the 768 forced forks as an unweighted neutral reference, Oct 24–27; exact rowwise decomposition, declared decision-state strata, realized fill timing and a pre / post-fill split from fill-time mids; no fit; as of 2026-11-21 12:01Z; checks all_true = true, falsifier 13 / 13). **Admitted entry:** V − value +11.099 c = edge × (E[q] − q) -0.882 + E[qm] − M +11.981, of which probability factor +0.310 and conditional head +11.671. On fills the head forecasts -6.90 c per fill against -45.47 realized (c = +38.57, 88 fills); the forced Oct 26–27 reference forecasts -48.77 against -51.88 (c = +3.11, 153 fills). Per filled share the admitted movement is -2.140 c, of which -1.849 post-fill. u = E[qm] − M by day × side: Oct 26 bid +6.14, Oct 26 ask +34.23, Oct 27 bid +0.46, Oct 27 ask +16.39 c; weighted top-5 world share 0.591. Largest decision-state range of c 65.4 c, delay range 61.1 c. | Computed (entry): (i) concentrated, (ii) both, (iii) material, (iv) populated → `representation_or_data_needed`; first review and first pull give the same recommendation. Declared meaning: a small chronologically fitted calibration candidate is not supported by these cells; more representative data or a different target representation is needed (declaration.md). |
| P99 | PI0-MOVEMENT-SHRINK-v1 (one scalar movement-calibration challenger: per side × head mu = Σ(w M)/Σ(w z) and λ = clip(weighted LS slope of M − E[qm] on prior − E[qm], 0, 1), fitted on the consumed Oct 26 admitted states, measured on the consumed Oct 27 admitted states; a new adaptive experiment, not a retroactive pass of P98's gate; as of 2026-11-21 12:43Z; checks all_true = true, falsifier 15 / 15). Every group has fit support. The raw weighted least-squares slope exceeds 1 in all four groups, so lambda clips to 1 everywhere: the fitted candidate is the pooled-prior control, on every row. **Entry (163 rows):** movement MSE 2,248.6 → 2,125.9 c² (improves; zero 2,313.1); value MSE 2,050.2 → 2,010.8 (improves; zero 2,046.4, mechanical 2,099.3); movement bias +6.62 → -7.72 c (not reduced); side 0: movement MSE does not improve, value MSE does not improve; side 1: movement MSE improves, value MSE improves; the candidate POSTs on 2 of 163 rows (J +0.000 c per opportunity, mean among the chosen +0.00); original 163 rows, J -3.740; all -3.740; none +0.000; prior 2 rows, J +0.000. **First review (148 rows):** movement MSE 1,578.3 → 1,808.5 c² (does not improve; zero 1,838.6); value MSE 1,495.7 → 1,749.9 (does not improve; zero 1,665.5, mechanical 1,714.8); movement bias -0.63 → -11.01 c (not reduced); side 0: movement MSE does not improve, value MSE improves; side 1: movement MSE does not improve, value MSE does not improve; the candidate KEEPs 6 of 148 rows (J -0.196 c per opportunity, mean among the chosen -4.43); original 35 rows, J -0.852; all -3.087; none +0.000; prior 6 rows, J -0.196. | Computed: entry `INCONCLUSIVE` (candidate_mask_equals_prior, inadequate_movable_support), first review `INCONCLUSIVE` (candidate_mask_equals_prior, inadequate_movable_support). The challenger only reduces posting / keeping; it selects no positive exposure (the candidate J does not exceed choosing none). P98's `representation_or_data_needed` flag is a declared research heuristic (review 7ad03681 item 1); the forced cohort's near-zero error is aggregate calibration on that cohort, not conditional calibration of admissions. |
| P100 | Correction to P99 (review 216ff603 item 1; as of 2026-11-21 13:01Z): P99's "only reduces posting / keeping" holds at entry only. Computed decision changes (candidate = prior vs the original sign rule): entry: 161 of 163 original POSTs become WAIT, 0 WAITs become POST, 2 POSTs kept (a strict reduction); first review: 35 of 35 original KEEPs become PULL, 6 PULLs become KEEP, 0 KEEPs kept by both (not a subset: the candidate KEEP loss comes from newly selected exposure). "None beats every rule" is the pooled comparison only: hold-all local value on Oct 27: entry bid +1.464 c, ask -12.002 c; first review bid +0.995 c, ask -10.652 c per opportunity. Hold-all is a local neutral-hold value, not factual PI0 P&L; entry and review values are never summed. | No reading changes (both heads stay INCONCLUSIVE; the candidate is not promoted). The bid-side values are descriptive facts of one consumed day, not a rule to adopt; an all-sides / all-states "never retain" conclusion is too broad. |
| P101 | LADDER_REST_INVENTORY_v1 (one fixed two-level 100-share ladder with inventory hysteresis, full supported markets, consumed Oct 24-27; 19 of 96 selected markets complete; checks all_true = true, falsifier 10 / 10; as of 2026-11-21 17:13Z). Final marked value -209,557.7 c over 19 markets, filled shares 96,991, both-side active 40.3%, severe contribution -1,884,949.6 c; execution edge +39,326.2 c, markouts +50 ms -91,748.0, +1 s -203,083.9, +5 s -214,789.5 c on their valid fills; coverage 19 of 96 complete: missing_endpoint 54 (valid marks stop a median 11.6 s before opening + 298 s, no frame gap > 1 s), stale_future_book 23 (first gap > 1 s a median 274.7 s after the opening). | Computed: strategy_value NEGATIVE_EVERY_DAY, repeated_fills REPEATED_LOSE, loss_source NEW_FILLS_DOMINATE; patterns {"edge_then_adverse": true, "short_positive_later_negative": false, "low_participation": true, "tail_erases_ordinary": true, "deep_level_rarely_filled": false}. Descriptive; one policy; not validation or deployable P&L. |
| P102 | RECEIPT-LEAD-TIME-AUDIT-v1 (review 0065191f's next priority on the accepted 19-market ladder baseline; 5,288 generations; checks v3 all_true = true, falsifier 7 / 7; as of 2026-11-21 17:54Z). The corrected diagnostics equal the review's independent numbers (pending-cancel window 235 fills / +32,481.2 c; public-trade sweep rows 388 of 2,132 timestamp-grouped; live future-window fills 1,702 of 2,074 lifetime; exact both-side 40.70 %). Window +1 s at the first review -185,438.2 c vs fills before its effect -4,130.1 c. | Computed: LEAD live/ctx_bid_reserved_shares sign -1 pooled -23.1 c; per share the lead's sign holds on 4/4 ask days and 1/4 bid days (post-hoc view). A lead for the next experiment, not a guard or profit estimate. |
| P103 | ASK-RESERVATION-GUARD-v1 (one declared candidate - asks only, pull / withhold while client-known bid reservations >= 200 shares - against the frozen ladder on its 19 complete markets; disabled control 19 / 19 equal to the baseline; checks 21 / 21, falsifier 7 / 7 + supplement 22 / 22; as of 2026-11-21 18:32Z). Paired END +33,443.6 c over 19 markets (MIXED; 15 better, 4 worse); +1 s per share IMPROVES_EVERY_DAY (ask IMPROVES_EVERY_DAY, bid MIXED); filled shares -7,220.1, both-side active -9.02 pp. Selection control NO_SELECTION_BEYOND_EXPOSURE (selected -58.0 c vs matched p05 -58.7 c, percentile 7.40 %). | Computed interpretation: mixed. One adaptive candidate on consumed days; not promotion, validation or profitability. |
| P104 | BINANCE-PRESSURE-GUARD-v1 (the second guard candidate of the ladder line - per side, pull / withhold while the builder's adv_bn_r250 is in its frozen Oct 24-25 q5 - against the frozen ladder on its 19 complete markets; disabled control 19 / 19; parity 14,968 rows bit-equal, causal 64 / 64; checks 22 / 22, falsifier 14 / 14; as of 2026-11-21 19:25Z). Paired END +123,448.1 c (IMPROVES_EVERY_DAY; 18 better, 1 worse); +1 s per share IMPROVES_EVERY_DAY (bid IMPROVES_EVERY_DAY, ask IMPROVES_EVERY_DAY); filled shares -17,591.6; selection control SELECTION_BEYOND_EXPOSURE (selected -97.7 c vs matched p05 -58.8 c, percentile 0.00 %; bids alone percentile 13.20 %). | Computed interpretation: better_selection. Consumed-day development evidence: the feature and its edges came from the audit of these markets; not validation, promotion or profitability. |
| P105 | PRESSURE-LEAD-SENSITIVITY-v1 (the frozen pressure rule with one more 50 ms of signal delay on its 19 markets; zero-lag control 19 / 19 equal to the pressure receipt; checks v2 21 / 21, falsifier 14 / 14; as of 2026-11-21 19:58Z). lag1 vs baseline END +87,174.7 c (IMPROVES_EVERY_DAY; 18 better, 1 worse); per share IMPROVES_EVERY_DAY; lagged selection screen SELECTION_BEYOND_EXPOSURE (percentile 0.20 %; bids alone 37.20 %); retained 70.62 % of the zero-lag END gain (75.93 % per share). | Computed reading: survives_50ms_screen. A consumed-day timing-margin sensitivity; no lag chosen, no validation, promotion or profitability claim. |
| P106 | PRESSURE-ACTION-ATTRIBUTION-v1 (a 2 x 2 ablation of the pressure rule's pull C and withhold W on its 19 markets; FULL_11 19 / 19 equal to the pressure arm; checks v2 17 / 17, falsifier 11 / 11; as of 2026-11-21 20:26Z). END totals: BASELINE_00 -209,557.7 c, PULL_ONLY_10 -132,118.6 c, WITHHOLD_ONLY_01 -191,208.9 c, FULL_11 -86,109.6 c. Cancellation alone +77,439.1 c (POSITIVE_EVERY_DAY), withholding alone +18,348.8 c (POSITIVE_EVERY_DAY), cancellation given withholding +105,099.3 c, withholding given cancellation +46,009.0 c, interaction +27,660.1 c (POSITIVE_EVERY_DAY); all_arms_negative True. | Computed contrasts only - no winner or promotion; consumed-day evidence; every arm loses at END. |
| P107 | PRESSURE-RESIDUAL-TIMING-AUDIT-v1 (a saved-evidence timing partition of the full pressure rule's 7,395 fills on its 19 markets; exact-once reconciliation, 0 mismatches; checks 10 / 10, falsifier 7 / 7; as of 2026-11-21 20:49Z). Shares of the gross negative eligible +1 s (-140,295.0 c): unflagged_later 74.17 % (71.67 % / 73.73 % / 80.46 % / 64.83 % by day; its positive +50,294.8 c), timing-limited 25.83 % (its positive +4,835.9 c). | Computed reading: UNFLAGGED_EXPOSURE_DOMINANT. A diagnostic partition on consumed days, not predictive skill or an avoided-loss estimate. |
| P108 | ARRIVAL-QUEUE-DECOMPOSITION-v1 (a saved-data decision-to-fill x post-fill decomposition of the 4,840 neutral BASELINE live states with the queue axis, the USER's ed7c3db5 / 13a70491 priority; frozen 29869269; interval union = the audit window on 4,840 / 4,840; the USER's conditions.csv reproduced 1,431 / 1,431; checks A-I pass, falsifier 12 / 12, mutants 37 / 37; as of 2026-11-22 01:33Z). Union-common per share at fill / 50 ms / 1 s / 5 s / 30 s: +0.38 / -0.89 / -2.23 / -2.45 / -2.89 c. By arrival after the cancel effect: 22.5 % of the 1 s net in I0 (< 250 ms), 56.7 % within 1 s; fills within 1 s partially recover by 30 s (I0 -2.19 -> -1.53), later fills deepen (I2 -2.12 -> -3.79, I3 -1.80 -> -4.88; 64 % of the 30 s net). Queue bands (union 1 s / 30 s): front (Q = 0) -0.93 / +0.32, within_R -2.02 / -1.91, beyond_R -2.61 / -4.27 c/share (order beyond < within < front on each day at 1 s, read after the run); in I0 the front is worst (-2.80). Queue x Binance pressure: 0 / 60 contrasts evaluable (positive pressure in 206 of 4,840 states). Client queue estimate vs the replay's venue queue at the first review: within 1 share 60 %, optimistic by >= 1 share 32 %. | Descriptive on consumed days, point estimates only (4 days < 5); no skill, rule or avoided-loss claim. Material confound: 656 of the 789 front states are alone at their price (313 inside the best, 343 at an empty level behind it); only 133 at the touch - queue position and price-level occupancy are not separated. |
| P109 | QUEUE-PRICE-STATE-AUDIT-v1 (review 72a36de9's priority: the queue estimate against the current price-level occupancy on the same 4,840 neutral BASELINE states, exact-key joined to the original feature rows; frozen 0e20331f; checks A / B / U / G / C / P / I pass, falsifier 10 / 10 incl. the review's two escapes, mutants 23 / 23; as of 2026-11-22 02:02Z). Occupancy: of 789 front (Q = 0) states 458 show zero displayed size (313 inside the best, 145 behind), 331 are occupied (133 at the touch) - superseding P108's "656 alone at their price". At the touch, occupied (union common, 1 s / 30 s c/share; valued filled): front -0.95 / +4.59 (39), within_R -1.51 / -1.27 (357), beyond_R -2.27 / -2.92 (322); order beyond < within < front = the pooled order at both horizons (persists_at_touch_occupied true / true). Days evaluable 1 of 4, sides 1 of 2 (its 1 s order differs), only I0 among intervals; the front at the touch has a median 47.6 s to END (36 % < 30 s) against 130 / 152 s. The pooled front's value changes sign by price state (inside-best zero-display -4.00 c/share at 1 s). Pressure within the principal states: 0 / 6 contrasts evaluable. | Descriptive on consumed days, point estimates only; supports the direction on the pooled union, does not establish it across days / sides at the declared minimum (>= 20 valued filled); time-to-END composition uncontrolled. No queue rule, priority value or keep / cancel valuation. P108's denominators, predicate name and timing sentence corrected in band. |
| P110 | QUEUE-PRIORITY-SENSITIVITY-v1 (the USER's plan 425e9fbc, approved with its caps; the accepted pressure ladder replayed as CURRENT_QUEUE, = the accepted arm on 19 / 19 markets, and FRONT_AT_ACTIVATION, every accepted generation's external queue ahead set to 0 once at activation, 4,874 / 4,874; frozen b4ecbc34; checks v2 A-I pass, falsifier 10 / 10, mutants 26 / 26; as of 2026-11-22 03:55Z). END: CURRENT -86,110 c, FRONT -65,937 c, +20,173 c pooled (23 % of the deficit) but by day +23.9k / +1.1k / -3.0k / -1.9k; eligible +1 s +23,352 c (3 of 4 days); +1 s per share -1.08 -> -0.53 c (every day better); filled shares +48 %. The 1 s loss is through-price sweep fills in both arms (CURRENT -86.9k c at -2.09 c/share; FRONT -2.59), same-price fills about break-even (+0.05 -> +0.25 c/share); the gain is mostly a volume effect (fewer sweep shares). | Computed reading: mixed (economic MIXED). Every arm negative on every day. A hypothetical sensitivity (through-price fills ignore queue; unchanged external flow; END includes directional exposure, class attribution of END not stable); does not support "queue disadvantage explains most of the losses"; no tuned queue variant follows. |
| P110a | P110's causal wording superseded (review b8ab077a; `reviews/ladder_queue_front_20261122/report_interpretation_v2.md`, as of 2026-11-22 04:06Z): the numbers and the MIXED reading stand. Priority directly changes same-price allocation and, through feedback, later sweep / inventory exposure (eligible sweep shares 41,632 -> 31,905; sweep +1 s -86,932 -> -82,694 c). The volume / value split is arithmetic at CURRENT's rates, not causal. The 1 / 5 / 30 s class averages are native-horizon averages; the END class flip is not an inventory diagnosis (policy-level END = eligible +1 s - 1.4k / -5.2k movement + late). | Governing reading: front priority improves the pooled fill mix but does not make this policy profitable at the tested execution settings, mixed by day; whether the residual sweep loss is preventable by faster actions, earlier information, pricing or inventory decisions is not established. Not a monetary upper bound; does not reject queue acquisition in general. |
| P111 | ASYNC-EXECUTION-SENSITIVITY-v1 (review b8ab077a's priority with the USER's amendment c3fe1d4a, USER-approved 0.25 / 2.50: the accepted pressure ladder under ASYNC_FAST10 - activation and live cancel 10 ms, pending-cancel min submit + 20, notices unchanged, a cancel frees the desired slot but keeps its reservation / price lock / own-cross - at the current and the one-time-front queue; parity 8 / 8; the execution contract recomputed with 0 violations on all 4 arms x 19 markets; checks A-I pass, falsifier 12 / 12, mutants 24 / 24; as of 2026-11-22 04:28Z). END: CURRENT_BASELINE -86,110 c, FRONT_BASELINE -65,937, CURRENT_ASYNC -68,320, FRONT_ASYNC -86,961; +1 s per share -1.08 / -0.53 / -0.98 / -0.48 c. EXEC_AT_CURRENT END +17.8k c (by day +10.6k / +6.5k / -6.7k / +7.4k), +1 s +6.7k (Oct 27 worse): MIXED; QUEUE_AT_FAST +1 s better every day (+17.4k) but END -18.6k; through-price sweep fills still -80k to -87k c at 1 s in every arm (about -2.1 to -2.6 c/share). | Computed reading: assumptions_do_not_rescue (every arm negative pooled and on every day). Faster concurrent execution mainly raises quoting activity and occupancy; it barely reduces the sweep loss. A combined profile sensitivity (not wire latency); END contrasts carry directional exposure as large as the contrasts; no tuned speed / queue variant follows. |
| P111a | P111's interpretation superseded in band (review 3e84ca6d P2; `reviews/ladder_async_fast_20261122/report_interpretation_v2.md`, as of 2026-11-22 05:30Z). Numbers and reading unchanged. END - eligible +1 s also holds the END of late / unsupported fills; computed identity per arm (eligible +1 s / subsequent movement / late / END): CURRENT_ASYNC -78,486 / +9,178 / +988 / -68,320 c; FRONT_ASYNC -61,052 / -26,694 / +785 / -86,961 c (= the review's table on 76 / 76 rows). The 27-48 ms gains apply under the combined profile only. | The fixed pressure ladder leaves large adverse through-price exposure even under the tested faster execution and front priority. How much timely, selective decisions can remove without losing good fills and queue value was left open; P112 bounds it under an oracle. |
| P112 | FEASIBLE-CANCEL-HEADROOM-v1 (review 3e84ca6d's ONE next priority with the USER's amendment 6d200317; frozen 2a2f78da; ORACLE fixed-path deletion: one recorded live KEEP -> permanent PULL at +10 ms; 12,135 generations of CURRENT / FRONT_ASYNC_FAST10 on the 19 consumed-day markets; checks A-X pass, including a per-generation match with the Codex classification c72f0d37; falsifier 19 / 19; mutants 38 / 38; round 0.0402 h, line 2.4189; as of 2026-11-22 05:24Z). CURRENT eligible +1 s: KEEP -78,486 c; cutting every order at its first review -9,520; oracle +52,682 (1,254 cuts; removes 131,385 c = 88.7 % of the gross bad value; sacrifices 217 c of good value; 90 % of cuts sit at the first review, 40 ms after activation). Oracle per day +14.7k / +22.2k / +16.6k / -0.9k. FRONT oracle +96,456 (every day positive). First-callback classes: pure-bad suffixes hold 92.85 % of suffix losses. The same cut at 5 s / 30 s / END: CURRENT oracle +42.2k / +7.9k / -55.3k vs KEEP -101.7k / -67.8k / -68.3k; the removed common cohort turns +20.0k c by END (CURRENT). | Computed reading: CURRENT local_cancel_headroom pooled and Oct 24-26, no_local_cancel_rescue Oct 27; FRONT headroom every day. A hindsight bound: the +1 s loss sits in identifiable-in-hindsight generations at their first review. Whether decision-time information can find them is untested. The END value of the cut is small and day-dependent. Bad-then-good on one generation is rare and small in the recorded paths (29 gens, L 629 c), but that is NOT a test of the whole-life queue hypothesis: the continuations are truncated and re-entry is unmodelled. No cancellation-only variant follows. Next: the paired long-continuation contract (design only; its pilot needs a USER resource decision). |
| P112a | P112's wording superseded in band (review 32d102bd finding 3; `reviews/ladder_cancel_headroom_20261122/report_interpretation_v2.md`, as of 2026-11-22 05:46Z). Numbers and readings unchanged. 1,238 CURRENT cuts are pure AFTER the chosen cut; 1,114 of them are pure from the first review, and the other 124 start mixed (71 uncompensated, 53 compensated) and are cut later, keeping their earlier good fills (FRONT 1,560 vs 1,241). +13.1k c is the END gain of the +1 s-selected cuts (CURRENT END -55.3k c), not an END-optimized bound. The 629 c of bad-then-good loss covers the 27 feasible sequence cuts of 29 flagged. | The 90 % first-cut share stands. It points at admission and the first review, but does not make every decision an admission decision. Next: the amended 64-pair long-continuation pilot (contract_v2), pending the USER's resource decision. |
| P113 | LONG-CONTINUATION-PAIRED-VALUE-v1 (review 32d102bd's priority, contract_v2, USER-approved 0.40 / line 2.85; frozen 7407bdf1). 64 paired forks of CURRENT_ASYNC_FAST10 on the 8 consumed pilot markets (32 REVIEW KEEP vs PULL, 32 ADMISSION POST vs WAIT; hash-selected from a 4,783-state census), both arms to the common market END under one focal-lineage pressure-pull exemption. Checks: 64 / 64 ok; base parity 8 / 8; unused-exemption control 18 / 18; lc_checks A-I pass; falsifier 12 / 12; batch 0.2235 h, line 2.6563. Y = Q_retain - Q_alternative: 15 retain-better / 15 alternative-better / 34 ties; Σ Y -3,460 c (median 0); REVIEW -7,699 c (11 / 8 / 13; the other orders carry -8,355 c), ADMISSION +4,239 c (4 / 7 / 21); per-day signs mixed. Per arm the book's Q is about -4.2k c: inventory movement about -6.0k against an execution edge of about +1.8k. Sequence axis: 0 early-loss-then-later-benefit retain arms. | Computed reading: reliable_and_varied. The paired END target is reliable and economically varied, but retaining vs rebuilding is a wash on this sample, and its value flows mostly through the book's inventory path rather than the focal order. No evidence that early losses buy later queue value; queue dependence remains unidentified. Permits only a later causal-discrimination design (no fit, no promotion); 4 consumed days, point estimates. |
| P113a | P113's wording superseded in band (review d799cb77; `reviews/ladder_long_continuation_20261122/report_interpretation_v2.md`). Labels and reading unchanged. REVIEW is NEGATIVE_EVERY_DAY (computed); ADMISSION is MIXED. "Wash" is replaced by coupled, offsetting contributions. The END-signed sequence cannot test two-sided compensation, so its 0 count is no evidence. 12 ADMISSION WAIT-arm replacement delays are corrected to +50 ms (alternative mean 869.8 ms, not 1,361). | Y and every gate stand. |
| P114 | PAIRED-TURNOVER-ATTRIBUTION-v1 (review d799cb77's priority; frozen db044afb; FIFO over the saved 64 pairs, carried lots at the fork-mark basis with actual acquisition times). Every Y unchanged; Q = matched + residual exactly; event identity on every pair; ta_checks A-I pass, L = exactly the review's 12 corrections; falsifier 10 / 10; follow-up about 0.004 h, line 2.6634. REVIEW Y -7.7k c = dMatched -7.7k + dResidual +0.01k (completed turnover). ADMISSION +4.2k = dMatched +0.2k + dResidual +4.1k (residual, mostly Oct 25). The top 5 pairs carry 86 % / 97 % of the absolute Y. The book's round trips lose about 2-3 c per matched share in both arms (8-9 s holding). Focal fills: the own END sign and the round-trip outcome are largely independent. | Descriptive, overlapping pairs; queue mechanism unidentified. Under the common lineage hold, retaining a reviewed order closed round trips worse than pulling and re-entering on every sampled day; posting vs waiting differed mainly through residual exposure on one day. No winner, no rule; FIFO is a convention. |
| P114a | P114's wording superseded in band (review 838f4be2 finding 1; `reviews/ladder_turnover_attribution_20261122/report_interpretation_v2.md`). Numbers unchanged. Total REVIEW Y is negative on all four days; matched turnover explains its POOLED deficit but improves on Oct 26 (dMatched +862.93 c, dResidual -3,425.75). The per-share figures were means of arm ratios; the ratios of sums are REVIEW -3.401 / -3.181 c (retain / alternative) and ADMISSION -2.828 / -2.783 c, with new lots alone similar. The own END sign and the round-trip profit are "not interchangeable" (no independence test declared). | Losing turnover is not an artifact of carried bases or averaging. Inventory risk can still realize as round-trip loss. Queue mechanism unidentified. |
| P115 | MAKER-TRACE-RECONSTRUCTION-v1 (USER task "how top makers make money"; frozen fe0a9cbce, amend1 05177007a cap 1.45, amend2 654cdb06d memory-only; `reviews/maker_trace_20261122/report.md`, every number from `claims.json`). Oct 24-27 point estimates (4 days, no intervals). Ex-ante top 10 by Oct 23 maker shares: net +35,586 USD (+0.178 c/sh; days MIXED), round trip +130,789, residual -72,444, fees -22,759; maker legs +7,509 vs taker legs +28,077. Field makers +110,136 (positive all 4 days; maker legs -26,739, taker legs +136,875); pure takers -427,378 (fees 180,559); sum of net = -fees exactly. Maker legs per share: at the best -0.16 c, 1/2/3+ ticks behind +0.25/+0.81/+0.87 (monotone pooled, 2/4 days); sweeps +1.48 vs single-price -0.58 (4/4 days); first minute +0.81 vs last -1.50 (4/4); own taker legs +1.21 c at 1 s (4/4). Advertised 25% rebate (unverified) = 0.68 of the top 10 net; reward pool 72,000 units/day (units unverified; per-maker unidentifiable). Resolution part within the luck null every day; 3/10 top members positive every day = the pure makers with flat inventory. R1 priority supported (T1 1/18,301, T2 3/15,900, certain 0); R2 Nov 8 own orders 86/86 covered, 0 defects. Independent checker 32/39: economics and extraction checks pass; 7 lifecycle/book-size checks fail -> R3 coverage PROVISIONAL; fix = USER resource decision | Descriptive, consumed days; not a strategy; rebates/rewards unverified |
| P116 | MAKER-TRACE v2 + TOP-3 DECISION PATHS (amendments 3-5; `reviews/maker_trace_20261122/v2/report.md`; checker 39/39; R1 supported T1 1/18,433 T2 5/16,433; R2 86/86 0 defects; R4 unchanged). Ex-ante top 3 (0x6Da6Cb, 0x7d32c5, 0x57FbC8), L = 50 ms, Oct 24-27 pooled, rates per 100 ms: takes ~10x more likely holding inventory than flat and lean to reducing it (P(sell|long) 0.60/0.53/0.62 vs P(sell|short) 0.42/0.36/0.40), cluster within 0.5 s of their own fill (2.26/0.65/0.35% vs 0.53/0.20/0.08% after 60 s), and jump after >5 bps 1-s BTC moves in the move direction (sells 5.41/2.86/5.14% vs 0.92/0.15/0.06% at no move; rank 1 lag_sensitive -> reacts < 250 ms); no fixed stale-gap threshold (ratio < 2x vs >= 10x synthetic control). Quotes centred on a BTC-implied p_fair at fill (within 0.3 c), skewed -0.15..-0.39 c per 100 sh of inventory, reprices track 0.66-0.76 of p_fair changes; ranks 1-2 pull when BTC moves adversely (p = 0.002 vs a phase-matched null), rank 3 on large moves only. Posting-time offsets 2.4-4.5 c above p_fair on both sides = assumption-sensitive level offset | Descriptive, 4 consumed days; p_fair is our reference; unfilled orders unseen |
| P117 | MAKER-TRACE completed-close attribution (review 567f741d9 next priority; frozen cddafa895 + fix e2201c258; `reviews/maker_trace_20261122/v2/report_closes.md`; 15 reconciliation checks vs econ pass). Oct 24-27 pooled, net of fees at fill, c/share: closes that EXIT PASSIVELY earn (top 10 maker->maker +1.93 on 6.20 M sh; taker->maker +3.95), closes that EXIT BY TAKING lose (maker->taker -3.18; taker->taker -1.59); all closes +1.19 (top 10), +0.66 / +0.60 / +1.19 for ranks 1-3; median hold about 18 s. Residual to resolution: rank 1 -8,367 vs closes +18,711 (net +9,706), rank 2 -13,974 vs +6,436 (net -7,556), rank 3 -10,499 vs +14,998 (net +4,491) -> good_turnover_lost_to_residual for all three pooled, 10/12 top-3 address-days (2 turnover_itself_poor); max |position| 3,000-5,126 sh. Identifiability control: identical public tape from different hidden commands -> byte-identical decision outputs (size 5 vs 50, cancel vs exhaust, others' queue place, 40 ms posting shift unidentified) | Descriptive, 4 consumed days; role attribution is not independent strategy value |
| P118 | MATCHED-MARKET-TURNOVER-GAP-v1 (review 8f2a2e753 priority; USER go; contract 46cd3cc56, fix 76921520a; `reviews/maker_trace_20261122/v2/report_matched_gap.md`; the first output with a defective top-10 carry view is kept as evidence). Our CURRENT_ASYNC_FAST10 saved ledger vs the ex-ante top 3 / top 10 on the same 19 BOOK markets and our interval / END mark, one FIFO accounting. Completed-close net c/share: ours -1.78..-2.08 vs theirs +0.75 (rank 1), +2.40 (rank 2), +3.39 (rank 3), +1.71 (top 3), +1.52 (top 10). Residual at END: ours +33..+71 USD vs theirs -476..-2,972. Pooled reading our_turnover_loses for every party (rank 1 11/19 markets; top 10 12/19). The gap is turnover quality, not exposure | Descriptive, 4 consumed days, saved ledgers; not an avoided-loss estimate |
| P119 | TOP-3 MAKER LOGIC CHAINS (USER plans 7d71ca40c / 72c5e5841 / 5cb2f0229 + USER focus; packet frozen 196af3323, budget 0.11 h; `reviews/maker_trace_20261122/v2/report_logic_chains.md`). POST: >= 70% of 4,149 filled orders rested <= 10 s before the first fill (capacity bound), 14% identified <= 1 s, 27% early-or-late unidentified; after a fill, reprice 71% / refill 14%. PULL (2,741 cancel-possible vs matched presence controls, D 250 ms): BTC against within 1 s 34.6 vs 17.7%, inventory built 87.6 vs 71.0%, behind the touch 85 vs 63%, mid against 82.6 vs 70.3% (p 0.005; weaker for exhausted); 57% re-quote within 5 s. TAKE (4,147; rank 1 3,620): reduce 50% / add 29%; rank 1 takes follow own-fill bursts (offsetting shares 64 vs 36 in 5 s) and BTC against its position (5.1 vs 2.7%), p 0.002 | Descriptive, 4 consumed days; early posting, original size, pull vs exhaustion and private times unidentified |
| P120 | TOP-3 MAKER LOGIC CHAINS v2 (`reviews/maker_trace_20261122/v2/report_logic_chains_v2.md`; correction of review 6bb458b30 + USER-directed TAKE-LOGIC v1, contracts 27026e4a6 / 3d9c6b082, tools frozen 12d288cd2 / 5445e58f3). WITHDRAWN: ">= 70% rested <= 10 s" (940 / 4,149 have a bound-constrained window <= 10 s; the rest unknown) and "takes follow BTC against the position" (take-side statistic). PULL: adverse BTC 1 s enriched under both reference families on all 4 days at D 250 (fill-anchored +9.06 pp, n 1,401), timing-sensitive; no stable inventory trigger. TAKE (every market-second, 17,100; 500-shift null): rank 1 holds inventory 97.7% of seconds (median 150 sh) and trims it (median 4% per take); reduce rate rises with |q| (85 -> 146 / 1,000 s; pooled RR 1.48, p 0.010, 16/18 markets, supported) and after own fill bursts (RR 1.40, timing-sensitive); take-profit, stop-loss, edge and directional adds not supported; "sells when BTC rises" = 81 takes (2.2%, 7 of 19 markets); taking peaks 30-60 s before the end and nearly stops in the last 30 s (RR 0.58); 7 / 19 markets carried >= 50 sh into resolution | Descriptive, 4 consumed days, point estimates; private times and unfilled attempts unidentified |
| P121 | TOP-3 MAKER LOGIC CHAINS v3 (`reviews/maker_trace_20261122/v2/report_logic_chains_v3.md`; TAKE-LOGIC v2 ba2833329 + QUEUE-FRONT v1 90e3c848a). TAKE (every raw take, ambiguity-aware): the inventory-size trigger is WITHDRAWN (opposing takes 0.91x pooled / 0.77x rank 1, all six views not supported). Same-direction takes are halved at > 200 sh (0.44-0.58x, p_lo 0.002 in every view). Fill bursts -> opposing takes 1.42x (18/19 markets), timing-sensitive. Last 30 s: opposing 0.44x, same-direction 0.03x. QUEUE: 55% of top-3 filled orders were posted where the price had no queue, 43% joined an existing queue (position at the first fill mostly unidentified). Of 21,385 fresh levels, 888 have an identified front holder (book-decrease record timing); the top 3 hold 2.2-34.8% (bounds) vs 11.7% of the fills there (no excess; p 0.87). Their fronts come from improve 48% / deep 26% / re-establish 25%. Re-establish speed is 129 ms vs 348 ms others, 9/14 markets (unidentified). Front fills beat behind fills by +2.59 vs -1.26 c/sh at 10 s (all identified holders) | Descriptive, 4 consumed days; private times, unfilled orders and most queue positions unidentified |
| P122 | TOP-3 MAKER LOGIC CHAINS v4 (`reviews/maker_trace_20261122/v2/report_logic_chains_v4.md`; POSTING-OPPORTUNITY-AND-CHAIN v1, contract 8e09f3391, frozen b9fde691c). POSTING (11,400 market-side-seconds, 19,991 fresh-level creations): new levels follow a wide spread (1.36x, 16/16 markets) and a thin own best level (1.12x, 17/19); cleared levels are re-posted when fair value is > 1 c inside that side's best (1.38x, 16/19) and after adverse BTC (1.50x, 8/8, partly mechanical); deep placements surge in the last 30 s (7.60x, 19/19). Improving the price: too few spread >= 2 rows for a verdict. 96.5% of creations have no candidate owner; top-3-linked ones lean to improve (73% vs 59%, 73 scenario-graded links). QUEUE v2: no certified holders (masked netting is always possible; 27.6% of 845 candidates could have another first address); front-win unidentified (top 3 2.1-35.3% vs 11.5% fill share); "front pays" withdrawn; endpoint occupancy renamed. Six chains: pre-state / post / queue / ending / repost tied, takes / value agree | Descriptive, 4 consumed days; creators, front holders and posting times unidentified |
| P123 | TOP-3 MAKER LOGIC CHAINS v5 (`reviews/maker_trace_20261122/v2/report_logic_chains_v5.md`; TOUCH-TRANSITION-AND-RESPONSE v1, contract 668e560db, frozen b4fbf5de2). Native frames (117,888 pairs): 57% of the 11,804 price-improvement creations happen in two-side repricing frames (the whole quote shifts); the v4 anchor mask had excluded 8,821. One-side retreats (3,796): within 1 s the other side moves first in 51%, the same side responds in 26% (median 54 ms; 75% exact restorations; 710/999 in the next frame), both sides in 18%, no change in only 7. State conditions: all insufficient_support (the 30-exposure-second floor vs ms episodes); pooled ratios descriptive (BTC moved 1.22-1.34, last 30 s 1.24). 91% of responses have no candidate owner; 12 of 999 are top-3 candidates. Chains v4: grade propagation fixed (chain 3 G1 -> TIED) | Descriptive, 4 consumed days; makers, posting times and queue order unidentified |
| P124 | TOP-3 MAKER LOGIC CHAINS v6 (`reviews/maker_trace_20261122/v2/report_logic_chains_v6.md`; COMPETING-TRANSITION-AND-CONTINUATION v1, contract 9909beacc, frozen bb4e64cf6). After 3,796 one-side retreats the next detected change is: the other side improving 1,853, same-side restoration 999 (26%; 753 exact), both sides 681, further retreat 184, none 7. Same-side restoration is more likely in the last 30 s (34.1 vs 20.2%, matched RD +14.8 pts) and less likely when the own best level was thin (26.2 vs 31.7%, RD -9.7 pts), both adequate and consistent on 4/4 days and both clocks. BTC-against is consistent but fragile (unmatched sign reversed, one market ~60%); BTC-with and fair value are inconsistent. No significance test. Candidate-linked restorations: 23 exact orders, completed closes within the window -$9.65 (top 3 -$12.10). v5 wording corrected (57% is of improvement creations; ms figures are frame endpoints) | Descriptive, 4 consumed days; makers behind most quote changes, posting / cancel times and queue order unidentified; further steps need new evidence (USER decision) |
| P125 | TOP-3 MAKER LOGIC CHAINS v7 (`reviews/maker_trace_20261122/v2/report_logic_chains_v7.md`; corrections of v6 per review 0742bf95e, no computation). The v6 risk differences are for any same-side response (999 = 753 exact + 139 partial + 107 overshoot; exact restoration 19.8%). The pooled -$9.65 is entry-close attribution of 23 candidate response orders (review recount: 21 exact-restoring -$1.51, 2 overshoot -$8.14). BTC-against is sign-consistent on the matched population (+3.10 / +3.14 pts) with composition and concentration caveats; BTC-with and fair-gap are inconsistent. The same-data top-maker identification loop is CLOSED. Next = an attributed order-lifecycle evidence gate (a USER decision) | Descriptive associations only; maker identities, post / cancel times and queue histories remain tied in these records |
| P126 | MAKER-TRACE-RECONSTRUCTION CONCLUSION RECORDED (`reviews/maker_trace_20261122/CONCLUSION.md`; USER "Record first", after review 0742bf95e closed the same-data identification line). It consolidates: the economics (top 10 net +$35,586 = round trip +$130,789, residual -$72,444, fees -$22,759; passive exits earn and taking exits cost; our completed round trips lose where theirs earn on matched markets); the action-logic associations with grades (take: large inventory halves adding seconds, opposing takes after fill bursts, taking falls in the last 30 s; pull: adverse BTC in cancel-compatible windows; post: wide spreads / thin levels; reprice: the other side usually improves first, same-side response +14.8 pts in the last 30 s and -9.7 pts when thin; queue front unidentified); every withdrawn claim; the identification limit; the open USER decisions | Consolidation only; no new computation; 4 consumed days |

## 3. Findings

### A. Is the replay right?

| Finding | Status | Source |
|---|---|---|
| The replay is not validated order by order. It credits 1.47-1.96x live's shares, at precision 0.03-0.25. Orders < 100 ms old are 8-12% real (M 0 / M 50); no constant trade shift is valid. Live's real young fills were not adverse (+0.05 c/sh) | HOLDS (one day, the old churning engine) | B1a, 20261110_b1a_live_orders.md |
| 73-77% of v3's and QR2's replay profit is on orders < 100 ms old. Without them v3 is $3.7 a day at M 50 ($2.5 B1a-weighted); orders >= 500 ms earn about 0; M 250 about 0 | HOLDS | AGE, 20261112_age_recheck_results.md |
| Replay results before round i (2026-11-05) | VOID (USER) | STATUS prefix_results |

### B. v3 and the guard

| Finding | Status | Source |
|---|---|---|
| The frozen pm_ladder v3 (its own engine, 9 replay days, whole window): $60 / $45 a day at 1 s (J / X timing), settlement $99 / $65 with ties at 50; 79-83% of the 1 s profit is on orders < 100 ms old (about $10 a day without them, $9-10 B1a-weighted); orders >= 500 ms lose slightly; 42% of its filled shares are on cancel-pending orders; at the 250 ms fill clock it loses $40 a day (1 of 9 days positive) | QUALIFIED: young and cancel-pending fills unvalidated (B1a); parameters chosen on these days | FV3, 20261112_fv3_results.md |
| A faster order path on the frozen v3 (20 / 10 ms against 40): +$2.0-2.6 / +$4.6-4.7 a day without young fills, 8-9 of 9 days at J and X; not at the 250 ms clock | HOLDS (replay; the speeds are settings, not measurements) | FV3 R332 / R333 |
| The frozen v3 has no inventory price skew (SK / RX / RL / A4 are not in its arm); its inventory logic only withholds quotes: CAP10 (10 sh net), G6 (50 sh, binds only without CAP10), RO60 (reduce-only from 60 s). Only CAP10 touches the first minute: it withholds about a sixth of v3's shares there; without it +$2.7 (J, 8 of 9 days) / +$1.2 (X, 4 of 9) a day w/o young fills, settlement -$20 / -$10 (4 of 9 days above: noise). The J-v3 timing studies carry no inventory logic. Timing base for the frozen engine: first 60 s, CAP10 and G6 off, venue rules kept | QUALIFIED: post hoc, in-sample (CAP10 / RO60 chosen on these days); no arm without G6 exists | INV-RULES, 20261112_inv_rules_results.md |
| v3 without its quoting limits (CAP10, G6, RO60 off; first minute): +$4.5 (J, 8 of 9 days) / +$3.4 (X, 7 of 9) a day w/o young fills, settlement lower (more inventory carried). Improving one tick inside a >= 2-tick spread (IM95) moves us toward the front (filled shares with <= 5 sh ahead 18.7% vs 5.0%, median queue ahead 208 vs 308 sh) but adds only +$1.6 / +$0.4 a day w/o young (6 of 9 days), $0 at the 250 ms clock: being first alone barely pays | QUALIFIED: replay rule M (B1a), consumed days | TB, 20261112_tb_results.md |
| Public tape (no fill model): no missing information in any feed we have. On top of the guard's inputs, Predict's trade tape (incl. a causal taker reputation), book cancels / adds / level age and Coinbase / OKX / Bybit add <= +0.002 AUC for 'the best moves against the side in (t + 24, t + 274] ms'. The guard's inputs fitted on that event reach AUC 0.87 (activity 0.60: they track harm when aimed at it); 29% of those moves happen before a cancel can land (speed lever); the avoidable rest is predicted at AUC 0.84 (9 of 9 days 0.82-0.86), mainly by the guard's own v (53% of gain); among trades that arrive, clearing vs standing at 0.82. Pulling in 11% / 23% of moments catches 50% / 70% of the avoidable level losses | HOLDS (descriptive, consumed days; AVOID / ops post hoc; AUC is not money: the pull's cost is the queue place) | MOVE, 20261112_move_results.md |
| Which live feed carries the avoidable-harm prediction (post hoc, MOVE-AVOID feeds; level still there at t + 24, goes in (t + 24, t + 274] ms): Binance alone AUC 0.762, Predict's book alone 0.767, both 0.841; the guard value v adds nothing on top (-0.0003; v alone 0.779); each feed adds about +0.08 to the other, so a pull needs both | HOLDS (consumed days, first minute, post hoc, public tape) | 20261112_move_results.md; 50227d6e |
| Rest at the best by default and pull on P (the level goes in 24-274 ms) (FRONT-PULL, J-v3 rest lane, 9 days, first minute): beats matched random pulls on 9 / 9 days but loses to the guard trigger v <= -0.10 on 0 / 9 (-$48 vs -$20 a day w/o young at M 50; -1.18 vs -0.37 c/sh) and to J-v3 (-$52 a day); more pulling worsens each remaining fill (top-10% line -0.64, top-50% -1.30 c/sh; swept 48% -> 63%); a front-tier line adds +$1.3 a day (8 / 9); with nothing ahead (rule U) the same policies earn +$171-246 a day: the queue model decides the sign; fills during our cancel 6% of shares (-$6.5 a day) | HOLDS (replay rule M, B1a; L not run; consumed days, design after MOVE) | 20261113_front_pull_results.md; df320ba3 |
| The top makers' order shape in our replay (FRONT-PULL-SIZE, S4 rest lane, 9 days, first minute): size does not change per-share value (FPQ -1.18 / -1.19 / -1.18 c/sh w/o young at 5 / 30 / 100 sh, M 50; R410 NOT-SHOWN), so losses scale (FPQ-30 -$234, FPQ-100 -$562 a day); a 6-rung ladder at 30 sh loses on 9 / 9 days (LFPQ-30 -$5,095 a day, R411 LADDER-HURTS; deep rungs 68% swept, negative even at rule U); our kept 30-100 sh orders are filled 3+ times (41-61%) but 60% of their shares come from level-taking trades against the top makers' ~16%; guard trigger stays the best pull; at rule U single-level resting + guard earns +$213 / +$689 / +$1,203 a day at 5 / 30 / 100 sh: the queue model decides | HOLDS (replay rule M, B1a; L not run; consumed days, design after ORDERS) | 20261113_front_pull_size_results.md; b8e7592a |
| Why real fills behind the best pay and our rungs lose (DEPTH-TIMING: same days, tape and value function; WS-timed exact complete trades): behind the best the top 5 earn +0.89 c/sh at 1 s and the field +0.58 (rising with depth: +0.58 / +0.98 / +1.77 at 1 / 2 / 3+ ticks), our never-pulled 30-sh rungs -1.10; in the same tercile of our P our fills are worth about theirs (low P STOP +1.41 vs +1.45), but half our deep shares fill at high P (-1.35 / -3.64 STOP / THROUGH) against 19% of theirs (R422 PRESENT-WHEN-SAFE; R420 WITHIN-TYPE 73%, 9 / 9 days; R421 64% vs 37% stops): it is the timing of presence / pulls at every rung, not the replay | HOLDS (replay rule M for ours; 62% of our fills excluded as not WS-timed / complete, same rule as real) | 20261113_depth_timing_results.md; 586efcba |
| Pulling every ladder rung when risk is high (DEEP-PULL, 30 sh x 6 rungs, 9 days, first minute): the high-P share of our deep fills falls from 54% to 13% (top makers 19%) and the ladder gains +$4,033 a day over pull-at-the-best (9 / 9 days, R430 DEEP-PULL-HELPS), but no arm is positive (R431 0 of 3; R432 0 of 6 vs J-v3): LD90 -$1,062, LDG (guard trigger on every rung) -$137 at M 50 (-$16 at M 0; deep rungs -0.33 c/sh), +$781 at the front bound; deep shares still 61-69% swept vs the top makers' 36% with ~75k pulls a day: the remaining gap is queue place at the deep levels (each pull re-queues) | HOLDS (replay rule M, B1a; consumed days, design after DEPTH-TIMING) | 20261113_deep_pull_results.md; ffc7e475 |
| Fewer / stickier pulls on the guard ladder (KEEP-PLACE: strong-signal-only, near-best-only, immediate re-entry): none helps (R440 KPS / KPN HURTS 9 / 9 days, KPF NOT-SHOWN; R441 0 of 3, R442 0 of 6); the pulls are needed (near-best-only lets deep fills at high P back to 67%), and our 60-68% swept share does not fall with a third of the pulls: our new orders join behind queues that already exist. Gap review: size, persistence, levels, high-risk exposure, two-sided closed in replay; open = which trades fill us at a level (rung 0 48% / deep 63% level-taking vs the top makers' 20% / 36%), speed / fill clock, taking | HOLDS (replay rule M; consumed days, tuning variants) | 20261113_keep_place_and_gap_review.md; 0a5a6ee6 |
| The guard ladder's loss is on estimated-time trades (TIMING-SPLIT, C12): LDG (30 sh x 6 rungs, guard on every rung) earns +$54 a day w/o young at M 50 (+0.24 c/sh) and +$86 at M 0 on WS-timed trades (7 / 9 days, R451 WS-POSITIVE) and loses -$190 on E2-timed ones (46% of its shares; R450 E2-DRIVEN); its WS-timed fills behind the best earn +0.92 c/sh against the top 5's +0.86; real makers' E2-timed fills are also much lower (top 5 at the best +0.38 -> -0.08); at the best our WS aged fills +0.05 vs +0.38; at M 250 even WS loses (-$936). Qualifies FRONT-PULL-SIZE / DEEP-PULL / KEEP-PLACE totals | HOLDS (replay rule M; consumed days; WS-only is a selection) | 20261113_timing_split_results.md; 298390f7 |
| The gap at the best price is queue place (BEST-GAP, exactly-timed trades, rung 0 with guard pulls, 30 sh): top 5 +0.405 c/sh, ours +0.007 (gap +0.398); their at-best fills are 80% trades that stop at their level, ours 37% (63% level-taking); within type ours are close (STOP +0.47 vs +0.53). Levers: queue place (rule U bound) +0.660 (166%, largest on 9 / 9 days; R464 MAIN: QUEUE), latency FAST +0.111 (28%; ZERO +0.133), size +0.003 (1%), timing -0.133 (we already sit at the best at lower risk than they do) | HOLDS (replay rule M; U / ZERO bounds; consumed days) | 20261113_best_gap_results.md; a4767fc1 |
| Our queue place at the best is lost at entry, not by re-places (QUEUE-PLACE, guard ladder rung 0, M 50, exact trades): of the queue ahead at our fills (14.5 sh) 22% is our own re-places (80% guard pulls; R480 BEHIND-FROM-ENTRY, 7 / 9 days) and 78% was ahead before our first order at that price went live - mostly LATE (40%; R481 LATE-ENTRY, 8 / 9): our first order arrives a median 359 ms after the level becomes the best (5% within 97 ms), when only 12% of the eventual queue was there at the birth. Post hoc: at the birth we are OUT (guard pull + 250 ms clear wait, 60%) or HELD at the old price (38%). Orders already at the price before it became the best (PRE-KEPT) earn +0.20 c/sh (rung 0 +0.29) at 57-63% STOP vs +0.03 / -0.13 and 33-35% for joins after the birth (R482 BEING-THERE-FIRST-PAYS, 7 / 9); only 17% of our at-best shares. Top 5 at-best fills come 0.84 s into a level's life vs ours 2.1 s, same ~60% fallback mix | HOLDS (replay rule M; consumed days; WHY-LATE post hoc) | 20261113_queue_place_results.md; bad57131 / 2f7143ea |
| Pull only the prices at risk (PULL-DEPTH, guard ladder): at guard-on steps the move within 1 s is predictable out of day (AUC 0.75 for >= 1-3 ticks; R490 PREDICTABLE) and most signals are false alarms (60% of onsets: no move in 1 s; 20% one tick). Pulling a rung only if P(move >= its depth) >= 0.10 / 0.25 beats pulling every rung on WS-timed trades: +$23 / +$44 a day at M 50 (+$29 / +$60 at M 0), 9/9 and 8/9 days (R491 HELPS), 39-59% fewer pulls; the gain is behind the best (+$62 -> +$83 / +$103), not at it; fixed-depth keeping loses $600-1,000 a day; on E2 trades PD25 loses more, over all trades only PD10 beats LDG. Two sides after a signal: the hit side's new best already holds 128 sh at its birth (the top 5 take 42% of its fills at +0.30 c/sh vs field -0.11; front proven resting before the signal 18% vs 10%; R493 PROPORTIONAL 1.10); the other side's new best starts at 54 sh and fills in ~250 ms, fills in its first 100 ms earn +0.96 vs +0.45 c/sh (R494 EARLY-PAYS 9/9); the top 5 do not win that race (20% of first fills); our FAST path gets 30% more shares there, per share 6/9 (R495 NOT-SHOWN) | HOLDS at M 0 / M 50 on WS trades; FLIPS at M 250 (FUTURE-BEST post hoc: PD10 -$172, PD25 -$453 a day vs LDG on WS trades, 0/9 days); P model inherits PULL-DEPTH's nested-fold leak (FRONT-PULL score fitted with the held-out day), known-frame move target and missing-frame zeros (other session's review 20261113_pull_depth_model_integration_review.md; magnitude unmeasured) (replay rule M; consumed days; five arms) | 20261113_pull_depth_results.md; 6fa5182e / 7f5f6aa1; 20261113_future_best_results.md |
| Keep the protection side at the future best (FUTURE-BEST, guard ladder, the USER's rule): while the guard is on, pull an order only if the move is likely to go THROUGH its price (P(move >= d + 1) >= tau, PULL-DEPTH's model and tau) and keep the order at the predicted landing price. On WS-timed trades it beats PULL-DEPTH (FB10 +$18, FB25 +$27 a day at M 50; +$21 / +$48 at M 0; 8/9 and 7/9 days, R500 BETTER) and pulling everything (+$41 / +$71, R501 HELPS); the gain is on orders >= 500 ms, mostly behind the best. It does not hold at M 250 (every keeping arm, PD included, below LDG on 9/9 days) or over all trades (FB10 +$4 vs LDG, -$13 vs PD10; FB25 -$134 vs LDG; E2 losses grow). At the hit side's new best FB25 puts us there first (64% of our shares from orders resting before it became the best vs 16%), but those orders are run over half the time (50% STOP, PRE -0.22 c/sh; R502 NOT-SHOWN). With the realized move (OFB, perfect foresight; a diagnostic, not a bound) the same rule makes +$378 a day more than LDG on WS trades and +0.90 c/sh at 88% STOP on the new best (top 5 +0.30, 82% STOP): the rule is limited by predicting where the move stops | FB10 / FB25 gain NOT robust (flips at M 250, all trades); P model inherits PULL-DEPTH's nested-fold leak (FRONT-PULL score fitted with the held-out day), known-frame move target and missing-frame zeros (other session's review 20261113_pull_depth_model_integration_review.md; magnitude unmeasured); 30-fill day rule checked after review (7b5eced4, min 657, labels unchanged); replay rule M; consumed days | 20261113_future_best_results.md; 037ed9de / 6f13eb38 |
| The top makers handle the two sides differently around a move (SIDE-MOVES + post hoc 6e49d5ff, real WS legs with maker / order hash; fills only: public match records carry no order creation or cancel time). Protection side (the side the price moves into: asks in a pump): their orders are mostly ALREADY at the next price before the move: in the trade that pushes the price there they hold 49% / 47% (pump / dump) of the volume filled at that price (their at-best share 34%); >= 16-17% of their later fills there are from orders proven there before (field 9%, 9/9 days); first in its queue (median 0 sh filled ahead vs 6-10); +0.30 / +0.29 c/sh there (field -0.05 / -0.18). Makers quoting the old best are filled at the new best 2.75x as often as the field (15.4% vs 5.6%), which can be a ladder order rather than a requote; run over at the old best proportionally (R513). Other side (the side the price moves away from: bids in a pump): about one in three quote the better price where it trades enough to see it (top 5 32% vs field 28%, ROBUST-CHECK K4; the 6% vs 4-5% over all events, R510, is a visibility artifact); their old order is still there and filled again more often than others' (18.4-18.5% vs 6.9-7.4%; with >= 100 sh traded there after the move 24% vs 9%; R511 9/9), so at least a quarter stay and the rest are gone (cancelled or used up, not separable); kept fills earn +0.52 / +0.64 c/sh about 1.2-1.4 s after the move (field -0.04 / +0.30); when they join the new price they are first (R512 9/9). Same in pumps and dumps and at calm moves: how they quote, not a reaction to a signal. Ours (simulated LDG rung 0): protection side no order at the birth 89%; other side our guard pulls the held order (MOVE-DOWN) RESTATED 2026-11-13 16:15Z by MOVE-CASES: the next-price share was measured only at the price where the move STOPPED; at prices run over in bigger moves the top 5 are also heavily filled (43% of that volume in big trends) and lose -3.6 c/sh there; being at the next price is not an edge by itself. | HOLDS (descriptive; consumed days; fills only). Corrected 2026-11-13 15:13Z: the first version said the top 5 "MOVE down" on the protection side and "mostly KEEP" on the other side | 20261113_side_moves_results.md; e2626a18 / 36637b1f / 6e49d5ff |
| Reaching the protection side's new best faster after a move loses; a faster path in general helps (MOVE-DOWN, rung 0 of the guard ladder). Today our order is there in 35% of events, live 347 ms after the birth (guard still on at the birth 83%, clears 236 ms later, then 250 ms + 40 ms). Entering at once when the move happens (MD) gets us there in 60% at 128 ms, with the fast path (MDF) 78% at 46 ms (R520 FASTER 9/9), but still behind 161-222 sh shown, filled when the move continues (31-37% STOP, -0.66 to -0.70 c/sh; R522 LOWER 9/9): rung 0 -$444 / -$398 a day vs LDG at M 50, every clock (R521 HURTS). The top makers' place there (0 sh filled ahead) comes from being in the queue at or before the birth, not from speed after it. Today's rule with the fast path (FAST, 5 ms order path + fastest feed) helps at every clock: +$19 / +$22 / +$12 a day at M 0 / 50 / 250, 9/9 each, all trades +$44 (R521 HELPS; first gain here that holds at M 250). Other side: our held old-best order is pulled by our own guard on that side within 1 s 52% of the time (drift 11%, still live 34%); the top makers keep theirs | HOLDS (replay rule M; consumed days; rung 0; FAST path hypothetical; MDP arm uninformative: entry not gated, churned) | 20261113_move_down_results.md; 3695d17c |
| The conclusions about the two sides and speed hold under stricter tests (ROBUST-CHECK v1 1ae29bdb, v2 9b218820 after an independent code review; post hoc aaa04b61). Side the price moves into: in taker orders that cross from the old best into the next price the top 5 hold 50.7% of the volume at the next price vs 28-29% at the old best (usual 33.9%; 9/9 days, pump and dump); their orders lead the new best's queue (ratio 1.37 by first fill, 1.19 by first trade, 9/9); proven there >= 250 ms before the move 6.6-6.9% vs 4.1-4.4% (8/9). Side the price moves away from: where the new price trades >= 100 sh, 32% of top makers at the old best also quote it vs 28% of the field (about one in three, not rare; the 6% over all events was a visibility artifact); per order, 24-25% of their old orders fill again when >= 300 sh trade there (field 8-9%; not used up 46% vs 11-12%; 9/9), kept fills +0.53 / +0.60 c/sh at 1 s (9/9). Speed: early entry at the new best after the move, corrected, loses $384-477 a day vs the same path at every clock (9/9); gated by the model it adds nothing at M 0 / 50 and loses $32 at M 250; the fast path on the full ladder +$27 / +$31 a day WS (M 0 / 50, 9/9), +$22 at M 250 (8/9), about +$70 over all trades. Review fixes moved no number materially (0.1% invalid events; hash coverage top 5 99.8% vs field 96.1%) RESTATED 2026-11-13 16:15Z by MOVE-CASES: the next-price share was measured only at the price where the move STOPPED; at prices run over in bigger moves the top 5 are also heavily filled (43% of that volume in big trends) and lose -3.6 c/sh there; being at the next price is not an edge by itself. | HOLDS as measured, C1 restated (replay rule M for ours; fills only for theirs; consumed days; K4 passes its 33% line narrowly) | 20261113_robust_check_results.md; 1ae29bdb / aaa04b61 / 9b218820 |
| Around a move the top makers take adverse selection on the side the price moves into and are paid by the other side (MOVE-CASES, real WS fills valued at 5 s; protection-side events after a guard onset). Cases: 1 tick holds 15.9%, 1 tick reverts 19.1%, 2 ticks 20.9%, big (>= 3 ticks in 2 s) trends 25.8%, partial 4.2%, reverts 14.1%; pumps = dumps. Big trends: run over at the old best (31.5% of the volume, -5.9 c/sh) and at every price on the way (42.9% of the run-over volume, above their usual 33.9%, 9/9 days, R540 THICK-WHERE-RUN-OVER; -3.6 c/sh), stop at a price where they are thickest (58.8%); bids filled during the pump +7.4 / +4.7 c/sh; ask side -$5,924 / day, bid side +$6,168, net +$245 (R541: they lose there 9/9, less than the field 9/9). Big reverts: the same asks win (+$4,394), bids lose (-$1,102), net +$3,292. Small moves +$0.8k to +$2.0k per case. All cases +$7,965 / day (+0.52 c/sh, 9/9, R544); field +$7,103 (+0.30 c/sh) on 1.5x the volume; per share the top 5 are better by about 0.2-0.7 c/sh in almost every segment. As takers they lean into big moves a little (4.9% of the buying vs 3.5%, R542 9/9). Ours (simulated LDG): two-sided like them (away / into volume 0.94 vs 0.90), +0.15 c/sh vs +0.52, worst in big trends (-$33 / day) | HOLDS (descriptive; fills only; 5 s marks; consumed days) | 20261113_move_cases_results.md; 0dd3eb0c / a8cb3141 |
| The top makers avoid TRADES, we avoid PERIODS (LEARN-PULL, public tape: front orders at the best proven by a sole-maker stop, followed to the next trade at that price within 3 s; 193,153 observations). On the same intervals the top 5 pull 27.8% vs our guard 59.8% (2.2x; every interval bucket). They pull 47.0% before trades that go THROUGH their price vs 26.9% before trades that stop (1.74, 9/9 days, R550 AVOID-ADVERSE); a front fill is worth +0.50 c/sh on a stopping trade and +0.07 even when the trade goes through. Where we pull and they stay (38.6% of intervals) the skipped front fill was worth +0.25 c/sh (8/9 days, R552 OUR-EXTRA-PULLS-COST); where both pull, +0.01. Their pulls follow the level's own state (P 18% -> 47% by quintile, thin queue 42% vs thick 19%, own side depleting) and hardly Binance imbalance (26 -> 33%) or volatility (30 -> 27%), which drive ours (35 -> 87%, 48 -> 67%); model AUC 0.78 (v alone 0.59, inventory 0.53; R555 inventory NOT-SHOWN, 1.10). In big moves they quote throughout (top-5 fills at prices run over in 73% of slower moves, 29% of the fastest sweeps) and their share rises with depth (36 -> 44%): no backing off. Their low pull rate rests on being at the front; FRONT-PULL showed their kind of rule loses for us at our queue position (rule M) and wins with nothing ahead (rule U) | HOLDS (fills only; price-time assumed; 5 s marks; ambiguous intervals excluded; consumed days) | 20261113_learn_pull_results.md; e3ad37ff / d4adcdef / 245fbc4c |
| Why the top makers pull (LEARN-PULL-TARGET, post hoc on LEARN-PULL's 78,294 top-5 front-order observations): a trade taking their level is only part of it. Trades that go THROUGH their price are 4% of the next trades there (gone before 37-47% of them); among trades that STOP at their price they are gone 1.77x as often before a fill that loses at 1 s as before one that wins (39.9% vs 22.5%; 1.26 at 5 s, 9/9 days, R557 PULLS-TRACK-FILL-LOSS). Per trade the fills they kept were worth +0.56 c at 1 s and the ones they skipped -0.12; the trade's kind accounts for 6% of that gap (9/9; declared volume-weighted R558 GAP-MOSTLY-WITHIN-KIND, 7/9). Their pulls line up with a ~1 s fill-value target (gains and losses), not the sweep alone. Our guard's label is the sweep alone (pf_badfill_grid_tx: the 1 s loss if the best is swept within 0.5 s, else 0; no credit for good fills; one line at the front and the back). At their pull count our guard value / P keep at least as much per trade as their pulls (+0.58 / +0.61 vs +0.55 c at 1 s, 9/9; post hoc, our signals read 100 ms before the trade); the declared $-weighted comparison is VOID (R560: their pulls above the random p95 on 3/9 days; the volume at the price depends on their own presence). The difference is how often we pull and where our orders sit, not a better signal on their side | HOLDS (post hoc; fills only; GONE includes moves; their pull can break the level; consumed days) | 20261114_learn_pull_target_results.md; a325538c / acbdb7f7 |
| Where we are when the next price becomes the best (NEXT-PRICE, guard ladder, 9 days, first minute; 154,740 fallback births at M 50, e.g. 50c goes and 49c becomes the best): our order is at that price only 7.8% of the time; 59.9% the guard pulled the order we had there a median 0.56 s before (it had rested ~0.4 s); 29.5% we had none there for 5 s (88% with the guard on at the birth). Late because we repost, not on first arrival (R570 LATE-BY-REPOST: 66% vs 32% of the misses, 9/9 days; the same at M 0 / 250). We come back 434 ms after the birth, after the level is gone 72% of the time. Kept, the pulled orders would have had a median 80 sh ahead at the birth (15% at the front) against 469 sh for our next order on the same births (rungs 0-4, post hoc; declared R571 NOT-SHOWN, 2/9 days); orders that were there (age 0.8 s) sit behind ~190 sh (2% front): the queue formed before them. The top makers hold the front of a price that comes from behind: small first trades there are 45% theirs (x1.36 their at-best share, 9/9, R572 THEY-HOLD-THE-FRONT); taker orders running through the old best into it fill a top-5 maker 62% of the time (resting there before). At new better prices they are under their share (x0.66) | HOLDS (replay rule M for ours; fills only for theirs; consumed days; queue pairing post hoc) | 20261114_next_price_results.md; 89b45cac / 2626caae / 0eaa311b |
| How far a danger move goes, and how well we can predict where it stops (STOP-DEPTH, guard-on steps, 9 days, first minute; 1.83 M steps with nothing moved yet; clean target on venue frames after t + 22 ms): within 1 s 59% no move, 20% 1 tick, 8% 2, 13% 3+; a move that starts stops at 1 tick 48% of the time. Its size follows the Binance move against us: with the top third of 250 ms Binance moves against us (2% of steps) 68% of moves go 3+ ticks and 15% stop at 1; with no Binance move (93% of steps) 51% stop at 1 (post hoc). A cleaned and extended model (no fitted inputs; signed directional features, size within 1-5 ticks, recent best moves) beats PULL-DEPTH's on >= 7/9 days but only marginally (AUC 0.725 vs 0.721 for 1 tick, 0.733 vs 0.731 for 2, 0.738 vs 0.736 for 3; R580 PREDICTABLE, R581 BETTER, R582 FEATURES-HELP) and is well calibrated; at FB25's keep count for the order one tick behind it runs over 14.6% of kept steps vs 14.7% (R583 NOT-SHOWN, 6/9), against 0% (and 28% stopped there) with the realized move. The stop is not much more predictable from our inputs: the into-side gain stays FUTURE-BEST's | HOLDS (offline, no replay; our guard's population; 1 s horizon; consumed days, inputs chosen after PULL-DEPTH / FUTURE-BEST) | 20261114_stop_depth_results.md; ebec8cd1 / 4adf3d32 |
| The influence of a Binance move, in price units (INFLUENCE, 9 days, first minute; target reset to the signal's onset and the whole move): when the Binance-implied fair price p_bn moves >= 0.5 c against a side in 250 ms (34,813 events), the Predict mid follows about one tick per cent (0.9-1.25 at 1 s), 70-80% of it within 250 ms, and it stays at 3 s (R590 FOLLOWS, 9/9); a >= 4 c move moves the best >= 3 ticks 85% of the time. But only 2.9% of our guard's onsets come with such a move; at the other 97% (Predict-local signals) the move does not depend on the fair price: 50% no move within 2 s, moves stop at 1 tick 41-44% of the time; with a >= 2 c fair-price move 13% no move and 52% go 5+ ticks. The fair-price gap's level hardly matters (Spearman +0.04-0.08, R591 FOLLOWS). After a guard onset the farthest move within 2 s: 50% none, 21% 1 tick, 10% 2, 19% 3+; peaks take a median 0.6-1.1 s. A model rebuilt on the onset target beats STOP-DEPTH's step model there (AUC 0.701 / 0.685 / 0.675 vs 0.697 / 0.679 / 0.667 for 1 / 2 / 3 ticks, 8/9 days, R593 BETTER), the influence inputs add nothing beyond the Binance inputs (R592 NOT-SHOWN), and the keep decision for the order one tick behind barely moves (24.0% vs 24.1% of kept onsets run over, lower on 9/9, R594) | HOLDS (offline; p_bn basis / sigma as step 5; first minute; our guard's onsets; consumed days) | 20261114_influence_results.md; 19e52dfb |
| Is the move target right, and do the rebuilt models help in the replay (TARGET-TEST, FUTURE-BEST's harness unchanged, 9 days, first minute, WS $/day w/o young at 1 s): perfect knowledge of the move over 1 s or 2 s is worth the same (OFB1 +432, OFB2 +435 vs LDG +54 at M 50; R600 NOT-SHOWN), 3 s is worse (R600b 2S-BETTER, 0/9): the horizon is not the problem. INFLUENCE's onset model applied at every guard step (FBF25 +109) does not beat the old model (FB25 +124; R601 NOT-SHOWN, M 0 0/9 days higher) though it beats LDG at M 0 / 50 (R602 HELPS); STOP-DEPTH's model equals the old one (+120); the influence rule loses (IR -219; R603 HURTS: kept orders run over by Predict-local moves, -0.36 c/sh at the best). Every keep arm turns negative against LDG at M 250 (R604 FLIPS-AT-M250, 0/9) and over all trades (only FBF10 +$10, 7/9). USER's gaps apply: rung 0 blanket-pulled, onset model applied off its population, rungs independent (no shared position) | HOLDS (replay rule M; consumed days; FUTURE-BEST's simplifications) | 20261114_target_test_results.md; 54408bcd |
| The guard ladder with both sides in one lane, a shared position and a cap = K x order size (JOINT-LADDER, 9 days, first minute, WS $/day w/o young at 1 s): keeping (FB25) still beats pulling everything (LDG) at M 0 / 50 at every cap (R611 PAYS: +$41 a day at v3's soft cap 2 x size, +$66 uncapped, at M 50; 7-9 of 9 days) and loses at M 250 (0/9). With perfect foresight of the 2 s move keeping beats LDG by $240-310 a day at every cap AND every fill clock (9/9): the strategy holds under shared inventory; prediction is the limit. The cap at 2 x size costs $22-92 a day at M 0 / 50 (helps at M 250), binds 25-30% of steps, and sweeps overshoot it to ~2x (p95 120 sh for a 60-sh cap). Over all trades and with fills held to 60 s both LDG and FB25 lose (FB25 cap 2: -$167, -$201); only the oracle is positive. Shared legs and price collisions cost the oracle ~$70 a day vs the independent rungs; LDG / FB25 about unchanged. Controls: no-cap parity on non-interacting window-sides (897) and, post hoc, independent-mode parity on all 15,552 checks of 3 days (0 differ) | QUALIFIED by JOINT-LADDER v3: decisions re-run on client-known state move LDG / FB25 by under $1 a day at M 0 / 50 and the oracle by -$3 to -$8 (R615), so the WS numbers stand; but over all trades FB25 is below LDG at M 50 on 7 of 9 days (post hoc PH1) and the WS gain sits in 10-23..10-27 (PH3); a hard cap that counts every resting share is much tighter than this soft cap (replay rule M; consumed days; settlement one outcome per window) | 20261114_joint_ladder_results.md; 0ded5c49 / 879fe15a / 0e60b8e4; 20261114_joint_ladder_v3_results.md |
| Probability and severity of harm per resting order after the cancel could land (ORDER-HARM v2, after the USER's review voided v1: look-ahead in queue inputs, summed overlapping labels, unequal branch ends; 2.29 M decision states of the guard ladder every 250 ms while the guard is on, rung 0 included, M 50): within 2 s a kept order is harmed 18.9% of the time (rung 0 32%, rung 5 11%), -3.1 c per share when harmed; keep minus pull-and-stay-out is negative at every rung (-0.68 rung 0 to -0.21 rung 5; -0.40 all) and worse the longer the guard has been on. The harm is predictable from known information (P(harm) AUC 0.753, 9/9 days >= 0.73, R621 PREDICTABLE; DELTA rank correlation +0.151, 9/9, R620 SKILL; fair-price inputs among the top), but even the best predicted decile realizes -0.06: in this replay no predicted state makes keeping through a signal pay on average. The label keeps blind for 2 s (an adaptive policy can leave later); the economic answer is the policy replay on the repaired joint engine. Controls: future-perturbation falsifier 114,383 rows 0 differ; reference path = sim_arm; censoring | QUALIFIED (USER review 2026-11-14): its keep branch placed replacements during the guard (P23) and kept blind for 2 s while the policy reconsiders every 250 ms; its models are leave-one-day-out. For the keep / pull decision it is superseded by ORDER-HARM v3 (written, not run). The harm statistics stand as descriptions (replay rule M; overlapping rows: per-day diagnostics only; consumed days) | 20261114_order_harm_v2_results.md; abf5638e |
| The joint ladder on client-known decisions with hard pre-trade caps (JOINT-LADDER v3, after the USER's review voided v2: its hard cap released capacity on a refusal 40 ms before it was known; 9 days, first minute, WS $/day w/o young at 1 s): no decision changes when only future venue events change (6,912 checks, 9.8 M decisions, 0 differ; five planted leaks caught). A hard cap counts every resting share, so 2 x size allows two 30-sh orders a side (LDG +$14 vs +$32 under the soft cap at M 50); measured post hoc, true exposure never passes a hard cap (0 of 69,984 runs; soft 2 reached 420 sh for a 60-sh cap) and reaches it briefly in most windows even at 10 x. Keeping (FB25) beats LDG at M 0 / 50 where the cap has room (R613 PAYS at hard 5 / 10: +$33 / +$54 at M 50, 7/9; +$46 / +$73 at M 0, 9/9; NOT-SHOWN at hard 2) and loses at M 250 (0/9); the oracle pays at every cap and clock (+$61 to +$289 a day, 9/9). Post hoc: over all trades FB25 is below LDG at M 50 on 7 of 9 days (hard 10 -$77 a day; on E2-timed trades below on 9/9 days at every cap and clock), and the WS gains sit in 10-23..10-27 (FB25 hard 10 +$164 vs +$20 a day on 10-31..11-03; LDG +$80 vs +$4.5). USER: the real cap will be much larger (multiple ladders) | HOLDS (replay rule M; consumed days; post hoc readings labelled) | 20261114_joint_ladder_v3_results.md; eb735795 / 273bbe8f / 87ebe59c |
| Our current ladder against the top makers on the same trades (TOP-COMPARE, post hoc, descriptive; 9 days, first minute; ours simulated JOINT-LADDER v3 hard 10 / none without young fills, theirs real): the top 5 fill 851,396 sh a day (170,279 per maker) at +0.424 c/sh at 1 s (+0.582 WS-timed), +$3,610 a day; our ladder at M 50 fills 36,387 sh at -0.278 (+0.226 WS) for LDG and 51,588 at -0.346 (+0.351 WS) for FB25. On WS-timed trades our per-share value matches theirs behind the best (1 tick: LDG +0.522 vs +0.559; 2+: +1.414 vs +1.254) but not at the best (+0.004 vs +0.378; their at-best fills 82% STOP, ours 37% in BEST-GAP); over all trades ours turn negative while theirs stay +0.424 (the E2-timed trades). $2,607 of the top 5's $3,471 WS dollars a day come while our guard ladder rests (+0.901 c/sh); while it pulls they still make +0.281 on half their volume, where the rest of the market loses -0.697 | HOLDS (descriptive; ours simulated, rule M, C4 / C9; consumed days; first minute) | 20261114_top_compare_results.md; 6cf0d150 |
| Keep now with the option to cancel later, learned per order (ORDER-HARM v3: 50 ms labels on the client-known lane, policy iteration on a nested out-of-fold chain, chronological folds; ORDER-HARM POLICY v2: the joint ladder replayed with a scheduled re-post at the first step after the guard clears; 5 consumed test days, first minute): the model ranks (R661 SKILL: IC +0.137 pooled, > 0 on 5 / 5 days) but is NOT ACCEPTED on the whole portfolio (R652 REJECT for both arms at every cap). Keep iff A_hat > 0 (OHQ0) beats FB25 at M 50 / 250 (+$100 to +$527 a day, >= 4 / 5 days) but not at M 0 (3 / 5), and loses to pulling everything (LDG) at M 0 w/o young (-$41, 1 / 5) and at M 250 (-$482 to -$667, 0 / 5); at FB25's keep share the model picks worse orders than FB25 (OHQM fails 12 / 12). More good at-best fills (R655 MORE, +$9-16 a day at M 50) but fewer onset orders kept through the guard (R654 FEWER) and less time at the best than LDG (0.34 vs 0.42 of 50 ms steps): R656 NOT-YET. Every non-ceiling arm loses on the whole portfolio at M 50 (LDG -$172 a day) and heavily at M 250; the realized-move ceiling makes +$358 at M 50. Keep share follows the level and the cushion in front (size at better prices); the volatility tercile moves it by <= 0.07; the policy iteration is not converged (21% of decisions flip at iteration 3) | NOT ACCEPTED (replay rule M, C4 / C9; consumed days; development only) | 20261114_order_harm_v3_policy_v2_results.md; c5f4557c / 9ee5cc1b |
| Why the keep-vs-cancel model loses, against the top makers (ORDER-HARM WHY, POST HOC, descriptive; POLICY v2's 5 test days, hard 50; our fills reconcile row for row with POLICY v2; the top makers real): (1) at M 50 the model swaps losses against LDG - it saves $99 a day on orders re-posted right after the guard clears and loses $93 on orders it keeps through the guard (net +$6); at M 250 kept orders lose $1,358 a day against a +$929 re-post saving; the kept-order loss sits on E2-timed trades (M 50 KEPT-ON: E2 -$116, WS +$23 a day). (2) Not a timing-of-presence problem: against the top 5 our state mix (our guard phase x fair-price move x depth) is BETTER at M 0 / 50 (filled less while the guard is on: 26% vs 48% of WS shares) and the whole gap is inside the same state (W2 WITHIN-STATE 24 / 24); a third to a half of it is fewer STOP fills (queue place: at the best 80-85% of their shares are STOP vs our 14-62%), the rest same-type fills that are still worse (WT SAME-TYPE-WORSE 11 / 12); the gap grows steeply with our reaction delay (LDG WS +0.37 / +0.18 / -1.96 c/sh at M 0 / 50 / 250 vs their +0.55). (3) On its labels the model's keeps beat pull-and-re-post on 5 / 5 days (LABEL-OK) but both branches lose (the pull branch -0.25 c/sh): G > 0 means the lesser loss; it keeps through visible moves when the cushion is thick (MISSES-MOVES 4 / 5 days; SEEN -$34 a day at M 50) and cannot see moves after its decision (LATER -$34 at M 50, -$1,101 at M 250) | HOLDS (post hoc, descriptive; replay rule M, C4 / C9; consumed days; E2 anchors +-250 ms, C12) | 20261114_order_harm_why_results.md; 38995519 / a83af1f2 |
| Are the pull models aligned with our goal (MODEL AUDIT, POST HOC, descriptive; 9 consumed days, first 60 s)? The training procedure is sound, the TARGETS are not: (1) the guard (pm_ladder_v1, frozen) predicts only the 1 s markout of being swept through the best within 500 ms (88.6% of its targets exactly 0, 9.2% negative, 2.2% positive; mean -0.226 c/sh), with no credit for fills that stop at our price or for queue place, and pulls on a QUANTILE line (c60 - 0.10: predicted sweep cost <= -0.186 c/sh), not a break-even: it is on in 33.9% of 50 ms steps, 54.5 alarms per side-minute, on spells median 100 ms, off 150 ms, and every alarm pulls every rung (G1; G2 label NOT-COST-ONLY by its declared rule); (2) ORDER-HARM v3's label sees no cost of pulling in most episodes: keep-all = pull within the horizon in 66-87% of rung-episodes by rung (rungs 2-5 84.8%, K1 FREE-PULLS; 55-77% with a 5 s tail), 94.6% of its pull decisions have realized G = 0 (K3), 39% of pulls sit within 0.01 c/sh of the threshold, and an order kept at the onset meets a later pull in 42% / 66% of 0.35-1 s / > 1 s episodes (K2; flip rate 8.1%, STABLE by its rule): neither target contains the value of the queue place | HOLDS (post hoc; code + consumed days) | 20261114_model_audit_results.md; a1b88d8b |
| The keep / cancel model for every ladder order (STOP-MODEL, the USER's stop-price design: per side and level, is the order run over within H after a cancel could land; every 50 ms step, 9 consumed days, chronological folds, test 10-27 / 10-31 / 11-01..03; 85 known-time inputs, book sizes relative to a causal liquidity scale): predictable far above the base rate at every horizon (j1 AUC 0.91 / 0.85 / 0.75 at H 72 / 250 / 1000 ms, Brier skill +0.16 / +0.24 / +0.17, 5 / 5 days; j2-j3 higher), better than the guard's value at every horizon (5 / 5) and equal to STOP-DEPTH refit chronologically on its guard-on rows (better at j2); at the guard's keep count fewer kept orders are run over (rungs 0-4 at 1 s). The target is worth acting on (R701 oracle replay, whole portfolio, w/o young fills): acting on the true 1 s label turns the always-resting 6 x 30 sh ladder from -$5.9k to +$0.8k a day at M 50 (+$0.8k at M 0, +$0.6k at M 250), 5 / 5 days at every clock; the time-shifted control recovers ~1/7 of the gain; shorter targets are worth less (250 ms ~0, 72 ms still negative). The model's top-risk decile marks our orders' harm (V -0.32 vs -0.05 c per order share at M 50, 5 / 5). Short-horizon skill is mostly Predict-local (thin best level; post hoc). VERDICT MODEL-READY at every H | QUALIFIED: consumed days (test-day statistics seen once before the processing choices, B4); replay rule M; oracle gain not split WS / E2 (C12); the oracle is a ceiling; Binance at event + 3.5 ms (P15); 1 s j1 over-predicts 1-4 pp; no policy run yet (STOP-POLICY next) | 20261114_stop_model_results.md; 63a42519 / 52f2ce98 / 8f0b24ee / e69dbf82 |
| STOP-MODEL v4 after the USER's model / data check and input review (2026-11-15; decisions on the dev days 10-23..26; 5 chronological test days): trained and scored on every decision state (v3.1 excluded the ~4% already moving through level 1 and there predicted half the 72 ms risk), 180k rows a day, lambda_l2 = 10 (the pinned parameters overfit the rare deep heads), level projection, 61 inputs (exact duplicates and 20 within-side raw copies dropped; nothing normalized). On every usable row: j1 AUC 0.929 / 0.883 / 0.774 (H 72 / 250 / 1000 ms), Brier skill +0.34 / +0.35 / +0.23; log loss vs v3.1 -11% / -1.2% / -0.1% at j1 and -45% / -10% / -1% at j6; better than the guard and than STOP-DEPTH refit chronologically at j1-j3. Inputs: step-5 inputs recomputed from raw data known by t match 100% (planted look-aheads fail); every input group needed (Binance 27-35% of SHAP, book sizes 19-31%, Predict state 16-23%; removing any worsens all 9 tested heads); imbalance carries the model, flows are weak; VERDICT MODEL-READY | QUALIFIED: consumed days; H1000 j1 over-predicts up to 4.5 pp; lambda_l2 changes the pinned parameters; extra order-flow inputs (Predict OFI, Binance depth) under test; no policy run yet (STOP-PLAY queued) | 20261115_stop_model_input_review.md; fd7f56c5 .. 9220fefc |
| The harm-only keep rule replayed (STOP-PLAY v6, 2026-11-15; the v6 sweep model's own pull / entry decisions in the joint client lane, 6 rungs x 30 sh a side, (tau_on, r) chosen per fold on its calibration day, 5 chronological test days, whole portfolio): the 1 s model loses on 5 of 5 days - M 50 without young fills -$135 a day with the queue beyond the 5th shown level = 0 and -$115 with it = inf (keep-all -$5,874 / -$5,884, the guard LDG -$173 / -$176, the true-label oracle +$795 / +$710); it beats LDG on 3 of 5 days (R802 NOT-SHOWN); M 250 -$1,306 / -$1,303 (LDG -$1,710). The unknown-queue bound changes little. The rule is not selective: at the guard's pull share it avoids 72% of the harm and gives up 75% of the good fill value; surviving orders earn +0.007 c per order share against -1.29 c when run over | HOLDS (old queue initialization with the next-frame uplift; consumed days; replay rule M; the design is superseded by STOP-EV) | reviews/stop_model_20261114/stop_play_v6*.txt; harm-capture check (design section 1) |
| STOP-EV stage 1 data (2026-11-15; 9 consumed days, first 60 s; labels through the Codex accounting contract): every data check passes on 9 / 9 days - keys = the STOP-MODEL rows, every first-minute leg used or untimed (0 unaccounted), types / visible sizes / marks / components 0 mismatches against raw-file recomputations, the single-order rule equals the corrected lane on 5.12M clean order-steps, 72k eligible actions recompute exactly. The label population is set by timing: an E2 leg near the path refuses 99.5% of probes under ws_strict (969 of 187,384 dev probes eligible), the whole-window untimed rule refuses half of all probes (53-85% of windows hold an untimed leg); all_anchors_sensitivity keeps 16%. Over 1 s a 30 sh order loses on average at every rung (all_anchors dev mean -2.45 c per action, 88.9% zero; losses from through-price fills) and even a front order at the best loses (-4.9 c; STOP legs at the best +0.14 c/sh, sweeps -2.35); a third of front fills are E2-anchored | SUPERSEDED (REVIEW 2026-11-15: the counts are pre-rebuild - after the untimed-rule rebuild 68% of probes are eligible; that rule and the strict-WS / certificate populations are selected by trades after the decision, so their means describe quieter states; '0 unaccounted' and '5.12M clean steps' are near-vacuous as cited) | reviews/stop_ev_20261115/stop_ev_data.txt, untimed_rule_counts.json |
| The STOP-EV keep model (2026-11-15; hurdle P(fill) x E[value | fill], Huber; v6's 71 market inputs at the action's own step + client-known order inputs; one probe per neutral order generation, E2 point times, the USER's untimed rule; 5 chronological test days, 137,703 actions; value = the order's own fills in [t + 22 ms, t + 1 s] at fill time + 1 s): it ranks - realized mean by prediction quintile -10.4 / -3.6 / -1.8 / -0.8 / -0.5 c per 30 sh order, IC +0.134 (> 0 on 5 / 5 days, both sides) against +0.087 for the order-state-only baseline (above it on 5 / 5) - but no state is worth keeping at 1 s: every prediction decile loses on average (the top decile realizes -0.53 c), so keep-iff-positive pulls 93% of orders (local gain +$4,628 over 5 days vs keep-all, matched null p 0.002) and its decisions are not better than the order-state baseline's (3 / 5 days). On the strictly WS-timed test actions (4,572) the mean value is -0.12 c and the IC -0.009: the losses and the skill sit in windows with E2-timed trades | SUPERSEDED by the v3 row below (NOT-READY on the corrected labels); QUALIFIED (REVIEW 2026-11-15: R903 cannot fail when every day loses - pulling EVERYTHING beats the model's keep rule, v1 $4,683 vs $4,628, v2 $2,719 vs $2,602; the 'strictly WS-timed' subset is selected by later trades; v1's T5 FAILED as declared; MODEL-READY is not supported) | reviews/stop_ev_model_20261115/stop_ev_model.txt |
| Do the STOP-EV losses on E2-timed trades depend on their assumed time (E2SEP v1, 2026-11-15; stage 1's labels rebuilt with every E2-anchored leg shifted -250 / 0 / +250 ms, the zero shift reproducing stage 1 exactly on 9 / 9 days)? Strongly: actions reached by E2-timed trades average -26.3 / -19.5 / -8.2 c per 30 sh order over 1 s (9 / 9 days the same order), versus -2.5 / -1.1 / -2.9 for the future-WS-reached group; at equal reach activity E2-reached actions lose 10.9 c more (9 / 9 days) | QUALIFIED (the groups follow only the order's future window, P39, and each shift's population is rebuilt - common-offset scenario means, not fixed identities; superseded by E2SEP v2's certificate groups when it runs) | reviews/stop_ev_e2sep_20261115/e2sep.txt |
| Is the replay's loss on E2-timed trades made by the E2 timing method (E2IZE, 2026-11-15; every WS-timed trade re-timed by its own E2 book-time estimate, stage 1's labels rebuilt, fixed identities)? No: on the certified timing-invariant actions (WS times only) the value moves +0.175 -> +0.161 c per 30 sh order over 1 s (-0.01, mixed signs over 9 days: E2-TIMING-NEUTRAL), and the E2 estimator is unbiased at the median on 1.01M WS-timed cells (median error 0 ms; p10 / p90 about -400 / +300 ms; 8-14% later and 12-16% earlier than 250 ms). The losses sit in states that hold E2-timed trades, which lose 13.8 c more than timing-invariant ones at equal reach activity: real adverse flow where the trade feed misses events, within the replay's assumptions | QUALIFIED (REVIEW 2026-11-15: the invariant group is certificate-selected using trades after the decision - quiet states by construction; low power: only 2.2% of them change at all; WS-timed trades may differ in kind) | reviews/stop_ev_e2ize_20261115/e2ize.txt, reviews/stop_ev_e2sep_20261115/e2sep_v2.txt |
| "Rest when quiet, pull when the fill model sees activity" (STOP-EV-PLAY, 2026-11-15; the v2 fill head - the model's real skill, AUC 0.82-0.86 - on the lane's own client-known order state pulls a resting order when P(fill) > theta and blocks re-entry while a fresh order's P(fill) >= r x theta, every 250 ms; corrected queue lane for every arm; 6 rungs x 30 sh; theta chosen on each calibration day; 5 chronological test days, whole portfolio): it beats keep-all (M 50 w/o young -$1,371 vs -$5,812 a day) and its shifted-market control (-$3,786: INFORMED), but LOSES to the guard (-$144) and to the harm-only sweep model (-$129) on 5 / 5 days at M 50 and at M 250 (-$3,218 vs -$1,673 / -$1,303). Every fold chose the most aggressive threshold of the grid (theta 0.10): quoting less is better. An activity signal pulls good fills with bad ones, and its 72.7k pulls a day re-post young orders that lose $1,188 a day on fills < 100 ms old; the sweep model targets the loss itself (the level being run over) and keeps rung 0 mostly out (uptime 0.09 vs QR 0.30) | SUPERSEDED by the STOP-EV-PLAY v2 row below (NOT-PROFITABLE); VOID AS RUN (REVIEW 2026-11-15: QR's re-entry gate was stale - every pull was re-posted within ~150 ms without the declared check, so the churn and young-fill losses are the defect; QRS fed the model the previous window's mid and scale in the ORDER inputs, so R983 is not an information test; QR decided every 250 ms against 50 ms incumbents; theta at the grid floor on 5/5 folds; and the $ ranking is the inverse of the volume ranking - per share every arm loses) | reviews/stop_ev_play_20261115/stop_ev_play.txt |
| REVIEW of the STOP-EV pipeline (2026-11-15, four independent read-only reviews: labels, model, replay, premises; USER: "Review the model thoroughly, from data to model, check if there are bugs first then check how to optimize"): no leak, no join or arithmetic error; label clocks, signs, queue rule, provenance, client-known inputs, folds and the evaluation arithmetic are sound; marking at the 60.2 s mid is sound (settlement - mid -0.35 +- 1.21 c, unpredictable); the exact-content duplicate legs are distinct on-chain fills (one maker's equal clips; already in step 1's (transaction, maker order hash)-keyed table). DEFECTS: (1) outcome-selected populations - the untimed rule refuses probes whose own next second holds an untimed trade at their price (the refused 2% carry 13-24% of the day's keep-all loss), the certificate and strict-WS subsets drop states by later trades; (2) the QR replay's stale re-entry gate, corrupted QRS order inputs, cadence mismatch, theta grid floor; (3) readings that cannot fail (R903, R952v2's sign rule, '0 unaccounted') or compare unlike pull shares (R904), a T5v2 gate that cannot see a feature leak and centres on exactly 0. PREMISES that can flip the best arms' sign: $ a day ranks arms by how little they trade (per share every arm loses); replay latency 40 / 22 ms vs measured medians 58 / 37 ms; unknown queue = 0 (29% of MD1000's filled shares); queue rule M vs U; cancel-pending fills ~2.5x live; missed fills from orders that would cross ours (cancelled as 'cross'); liquidity rewards excluded (100 sh minimum: a 30 sh ladder never qualifies) | DEFECTS CONFIRMED; premises open | handoffs (HANDOFF 2026-11-15 17:00Z); reviewer check scripts in the session scratchpad |
| STOP-EV labels without outcome selection (2026-11-15, REVIEW fix; USER: "Can we fix the critical issues and let the results be correct first"): untimed legs are imputed into the replay tape at their taker group's earliest exec second + the day's median anchor offset (E2-class, +-1500 ms) instead of refusing the probes they could reach (that refusal was selected by the probes' own next-second fills). 9 / 9 days pass E1-E9; 16,154 imputed legs, anchors equal an independent recomputation; 270,767 eligible probes (all_anchors_sensitivity; exclusions: not resting 114,547, feed-gap coverage 4,655, not reached 3,789, stale mark 6) | HOLDS (data; consumed days; imputed times are E2-class estimates) | reviews/stop_ev_20261115/stop_ev_data_imp.txt |
| The STOP-EV keep model v3 on those labels (2026-11-15; hurdle P(fill) x E[value | fill] by squared error; v6's 71 market + 12 client-known order inputs; every eligible status; 5 chronological test days, 140,487 test actions, mean -4.10 c per 30-sh order over 1 s): it RANKS - IC +0.138 (order-only B2 +0.087), > 0 on 5 / 5 days (day-cluster 95% +0.105..+0.162), within-window permutation p 0.001, both sides, quintiles -12.67 / -4.06 / -2.36 / -1.15 / -0.28 c - but no predicted subset earns: keep iff pred > 0 keeps 9.9% and loses $46 over 5 days (-0.33 c per kept order; random keeps of the same count lose $483, p 0.001; B2 at the same count worse on 4 / 5 days); the top decile is predicted +0.93 c and realizes -0.33 c | NOT-READY (R903' no positive keep, R905 miscalibrated; development only: consumed days, replay rule M, a local 1 s value under a neutral continuation) | reviews/stop_ev_model_20261115/stop_ev_model_v3.txt |
| STOP-EV-PLAY v2: "rest when quiet, pull when the fill model sees activity" (QR) replayed after the REVIEW fixes (2026-11-15; v3's fill head on the lane's client-known order state; decisions every 250 ms, a pulled rung empty until the next decision, every rung's entry gate fresh at each decision; corrected queue lane, 6 rungs x 30 sh, the imputed-untimed tape; theta 0.02-0.30 and MD1000 re-chosen on each calibration day; 5 chronological test days, whole portfolio w/o young fills, $ a day M 50 / M 250, c / share at M 50): NO arm is profitable - QR -186 / -516 (-2.40 c/sh on 7.8k sh a day), keep-all -5,845 / -7,260 (-1.78 c), the guard LDG -179 / -1,713 (-0.40 c on 44k), harm-only MD1000 -141 / -1,364 (-0.92 c on 15k), random pulls at QR's rates RV -1,186 / -1,541, shifted-market QRS -622 / -823; at QR's 250 ms cadence the incumbents lose more (LDG250 -1,113, MD250 -708). QR beats keep-all, QRS (INFORMED) and RV, but not LDG (-$7.5, 2 / 5 days) or MD1000 (-$45, 2 / 5) at M 50; at M 250 it beats both on 5 / 5 days because it barely quotes. Its theta sits at the grid floor on 5 / 5 folds with the calibration $ monotone (less resting is always better: the family's limit is not quoting); it never quotes rungs 0-1, so its smaller loss is volume, not better fills (the worst arm per share). LDG earns on WS-timed trades (+$33 a day) and loses on E2-timed ones (-$211). Measured latency 58 / 37 ms worsens every arm; unknown queue = inf changes little | NOT-PROFITABLE (R985); R980 BEATS-KEEP-ALL, R981 / R982 NOT-SHOWN, R983 INFORMED, R984 BEATS-RANDOM QUALIFIED (RV matched per window and side, not per rung - QR sits on deep rungs, RV evenly - so it can be placement, not timing: P43); development only: consumed days, replay rule M, E2 point anchors, imputed untimed times | reviews/stop_ev_play2_20261115/stop_ev_play2.txt |
| STOP_EV against the top makers on the same windows (STOP-EV vs TOP, 2026-11-16, POST HOC, descriptive; the scorecard's STOP_EV / v3 / recorded58 fills, simulated, against every real maker leg in the same 1,434 first-minute windows on 5 consumed dates; one value function, the scorecard's conventions; 9,761 STOP_EV fills reproduced exactly): per share at +1 s ours beat the top 5 (+0.502 c/sh all fills, +0.721 on orders >= 100 ms, vs +0.380; WS-timed +0.638 vs +0.557), at the 60.2 s mark they are level (+0.331 / +0.175 vs +0.354), held to resolution ours lose (-1.528 / -2.607 vs +0.308): our carry (settlement - mark) is -1.86 c/sh, theirs -0.05 - our end-of-minute inventory sits on the wrong side (both-sides availability 3.4%), theirs nets out. Volume 9,635 sh a day (3,449 on orders >= 100 ms) vs 167,745 per top maker; $ a day at the mark +$32 (+$6 w/o young) vs +$593 per maker. At the best ours +0.22 at 1 s (top 5 +0.19) but -0.17 at the mark (+0.24); behind the best ours are paid more; 16.9% of our shares fill inside the public spread (top 5 2.1%) and lose | HOLDS (descriptive; ours simulated - M 50 only, young fills 64% of shares, cancel-pending 23.5%, inside-spread fills counterfactual; theirs real, valued per fill, not account P&L; consumed days) | reviews/stop_ev_vs_top_20261116/stop_ev_vs_top.txt |
| Why STOP_EV quotes both sides only 3.4% of the time (STOP_EV PRESENCE, 2026-11-16, POST HOC, descriptive; the scorecard's recorded58 run re-run window for window, decisions observed, every window equal to the scorecard): mostly the MODEL declines - a fresh order's EV >= 0 on some rung at 12.6% / 13.8% of the 50 ms steps (bid / ask), both sides 3.5%, because the value head expects a fill to lose in 97-99% of states on rungs 0-4 (E[value | fill] -38 to -57 c per 30 sh) and 87% on rung 5; the entry gate is closed in 95.5-99.5% of evaluations. The lane halves the rest (live 58-60% of the steps the model would quote). And it CHURNS: 132 orders and 122 guard pulls a market-minute, 91.9% of orders end in a guard pull, 1.2% fill, median live time 79 ms (pulled at the first review 42 ms after activation), re-posted after p50 550 ms; 55% of the pulls on rung 5, whose EV changes sign 166 times a minute. Entry (fresh EV) and keep (resting EV with the real queue place) disagree | HOLDS (descriptive; simulated, M 50, consumed days) | reviews/stop_ev_presence_20261116/stop_ev_presence.txt |
| The joint flow/price controller pilot (SOFT_JOINT CHECK, 2026-11-17, POST HOC, descriptive; the other session's ledgers, 12 preselected Oct27 markets, full 5-minute contracts, gross simulated): SOFT_JOINT's +$367.7 marked comes 71% from the final minute and 74% from two markets (+$139 / +$118 in their final minute, where the mid swung 1.5-93.5 and 2.5-71.5 c); the model-free EMPIRICAL arm caught the same two swings (+$105 / +$36). In minutes 1-4 every arm's fills lose at +1 s and +5 s (SOFT -1.19 / -0.99 c/sh, EMPIRICAL -2.07 / -2.57, KEEP_ALL_CAP -2.07 / -2.28): the model improves per-share fill quality but does not make it positive. Without the two markets SOFT +$94 over ten (above EMPIRICAL in 8). Split per fill (USER 01:30Z: "the performance is mostly negative for mm, the positive pnl is mainly from settlement" - yes): SOFT_JOINT's minutes 1-4 fills earn +$89 spread but are worth -$53 after 1 s and -$44 after 5 s; the same fills held to the end are worth +$151 (carry +$195); EMPIRICAL -$166 at 5 s, carry +$268; KEEP_ALL_CAP carry -$44 / -$163. Churn 181 orders / 163 pulls a market-minute | HOLDS (descriptive; one consumed day, the variants were chosen on these 12 markets, M 50 only, young fills 32%) | reviews/soft_joint_check_20261117/soft_joint_check.txt |
| SOFT_JOINT model-structure review (2026-11-17, POST HOC; the controller, scenario bank and branch executor read, measured on the pilot ledgers): (1) the scenario bank is built only from BID rung-0 probes (pf_flow_control_paths.build: side == 0) - per share in minutes 1-4 at +1 s every controller improves bids over KEEP_ALL_CAP (-2.01 -> SOFT -0.37, JOINT -0.87, EMPIRICAL -1.50 c/sh) and none improves asks (-2.13 -> -2.14 / -2.71 / -2.78); (2) the objective values an order at zero beyond 1 s and the controller acts on any advantage > 0 - median 0.32 c per order (61% of posts < 0.5 c) against value errors of 25-36 c per order - so it churns (181 orders / 163 pulls a market-minute), never holds queue place, and fills mostly by sweeps (61% of shares through at -2.78 c/sh; 22.5% on orders left inside the spread, 95% through, -6.09); (3) a scenario replaces only the first book frame, then plays a donor's trades and book, so stop-vs-sweep for our queue follows another book's depth; SOFT translates both sides by the bid offset (ask prices and the mid shift by half the spread difference); (4) after the USER's audit (03:00Z: value prediction the clearest gap; 170 / 189 of 192 rapid cancels survive the original endpoint / queue estimate; mirrored queries change 175 / 384 decisions), on the same 861 audited actions: 49% of posts and 60% of cancels have |advantage| < 1 scenario standard error, no post is predicted positive beyond 2 nominal SE (0 / 435; a dispersion diagnostic, not calibrated confidence - descriptive only, USER correction), and the 81 positive posts within 1 SE realize -7.92 c each; confident cancels (|z| >= 2, n 35) realize +5.43 c against +13.10 predicted | HOLDS (code read + descriptive; 12 markets of one consumed day) | reviews/soft_joint_check_20261117/soft_joint_check.txt (parts 6-8) |
| Two-sided scenario bank, controlled (2026-11-17, declared before the run; only SOFT_JOINT's bank changes - OLD bid-time bank vs TWO (bid + ask probe times) vs BID48 (bid, 48 per market); OLD reproduces the archived predictions on the 861 audited actions and the archived 12-market pilot): A1 ASK-CALIBRATION NOT-SHOWN (ask RMSE better in 1 of 4 cells; CORRECTED 04:26Z per the review: several cells sit near the zero predictor but cancellation cells are materially worse - Oct26 asks OLD 9.33 / TWO 12.72 vs zero 7.20 c), A2 descriptive only (0 posts beyond 2 nominal SE; scenario SD / sqrt(effective paths) is a dispersion diagnostic, not calibrated forecast confidence, and must not become an entry threshold - USER 2026-11-17), R1 ASK-MARKOUT NOT-SHOWN (minutes 1-4: asks +1 s -2.14 -> -0.97 c/sh but bids -0.37 -> -1.32; all fills -1.19 -> -1.13 at 1 s, -0.99 -> -0.46 at 5 s on 30% fewer shares; terminal $+368 -> $+47). The bank's one-sidedness shifts quality between the sides; it is not why value prediction fails | HOLDS (exploratory; consumed days; 12 markets of one day; simulated) | reviews/bank_two_sided_20261117/two_sided_bank.txt |
| Gain / loss decomposition of the focal action value (GAIN-LOSS, 2026-11-17, declared before the run; target, inputs, latency and controller unchanged; hurdle heads for gain, loss to 30 c and severe excess kept whole, trained on all 27,236 Oct23-25 decisions incl. 23,971 no-fill; evaluated on every market of Oct26-27, 17,859 actions, and the audited 861): G1 better net calibration than the direct regression (RMSE lower in 3 / 4 cells, quintile calibration error lower in 3 / 4, Spearman higher in 4 / 4; both beat a zero forecast in every cell by 2-6%) and G2 better value at matched participation (3 / 4 cells at 10 / 25 / 50%; Oct27 posts worse at every rate) -> PASS; yet the best selections only reach about zero (top 10% keeps +0.18 / -0.06 c, posts -0.11 / -4.15 c vs random -3.3..-5.6). G3 NOT-GENERALIZED: losses under-predicted out of sample (x0.71-0.85; severe excess x0.66-0.80); the top predicted-post quintile realizes 3x its predicted loss (2.69 vs 0.89 c) and 4.6x its severe loss | PASS on the declared acceptance, LIMITED (USER audit): it excludes the failed loss calibration, and its participation match was by day x kind count only - re-run within market x side strata in RUNNING-ERRORS (still 3 / 4 at 10% and 50%, 2 / 4 at 25%); loss amounts do not generalize (consumed days; neutral decision population; simulated labels) | reviews/gain_loss_20261117/gain_loss.txt |
| Where the gain / loss model's out-of-sample loss shortfall sits (GAIN-LOSS DIAG, 2026-11-17, declared before the run; no model change): realized loss per decision varies about +-25% by day within training (cancels 3.10-3.88 c, posts 4.52-5.86 c); held-out training days are mis-sized too (x0.83 / x1.08 / x0.75, tracking the day's own loss level) - CORRECTED (USER audit 04:40Z): cross-day diagnostics, only the Oct25 fold is forward; the shortfall is broad (every stratum x0.68-0.91 out of sample vs x0.86-1.13 in sample; most in prices 10-25 c from 50, x0.68, 63% of it); training and Oct26-27 states separate at AUC 0.927, mostly by liquidity scale (books about 2x deeper), but the shortfall does not follow familiarity (x0.79 most training-like vs x0.83 least; P3 NOT-SHOWN, P4 YES) | QUALIFIED (USER audit): the underprediction reproduces; 'day-level intensity, not coverage' is NOT established - familiarity was ranked within the test set (no training-support test), the strong train / test separation remains, broad strata do not hold inputs constant | reviews/gain_loss_20261117/gain_loss_diag.txt |
| Do recent, fully observed errors of the gain / loss model predict its next errors (RUNNING-ERRORS, 2026-11-17, declared before the run; past-only expanding folds, the Oct26 fold reproducing GAIN-LOSS; causal same-day ratios from decisions 5-65 min earlier)? Severe-event COUNT errors persist modestly (60-min block lag-1 r +0.26 pooled, positive on 4 / 4 days; forward O/E x1.07 / x1.21 / x1.24 by tercile of the trailing ratio, but no gradient with 30-min or day-so-far windows); SEVERITY errors do not (r +0.06). A running rescale p x R_cnt fixes the level (count O/E x0.80-0.83 -> x0.98-1.00; loss totals -> x0.93-0.99) but raises severe log loss on 4 / 4 days and does not lower loss RMSE. The USER's clue reproduces: severe counts x0.74-0.84, excess per event x0.89-1.05. Matched participation within market x side strata: GL >= DIRECT 3 / 4 at 10%, 2 / 4 at 25%, 3 / 4 at 50% | HOLDS (descriptive; 4 predicted days, no interval; coverage and model error open) | reviews/gain_loss_20261117/running_errors.txt |
| Severe-event probability of the gain / loss model, by band and by training support (SEVERE-SUPPORT, 2026-11-17, declared before the run; past-only fold heads; no model change): out of sample the severe-event shortfall sits in the LOW-probability bands (O/E x1.41-1.54 for p < .05, x0.87-1.06 above), while in sample the same heads separate almost perfectly (O/E x0.00-0.03 below p .02): overconfident low probabilities. Training support (50th same-kind neighbour in the head's top-15 inputs, judged against training decisions' distances to other markets) is like training's own (1.1% beyond its p99, 1% expected) and the model O/E is flat across support (x1.14-1.19): no coverage gap there. In well-supported states the 50 training neighbours' own severe rate fits the outcome better than the model (x1.08 vs x1.18): model error, not a shift | QUALIFIED (descriptive; 4 predicted days, no interval; support only in the head's top-15 inputs; per the other session's review 06:01Z, a pooled kNN O/E closer to 1 does not prove per-decision superiority of the neighbours nor the absence of distribution shift) | reviews/gain_loss_20261117/severe_support.txt |
| Severe-event probability: smoother fit vs calibration map vs baseline (SEVERE-CAL, 2026-11-17, USER design, declared before the run; explicit chain P(severe) = P(any) x P(severe | loss) in every arm, no clipping; train Oct23-24, calibrate Oct25, evaluate Oct26-27): both candidates fix the probability SCALE - severe log loss lower in 3 / 4 cells, O/E closer to 1 in 4 / 4 (BASE x1.08-1.25 -> SMOOTH x1.01-1.21, CAL x1.05-1.23), low-band O/E x1.44 -> x1.21 / x1.14 - but neither improves net-value calibration (RMSE(W) better in 1 / 4 and 0 / 4 cells) or matched participation: NOT-SHOWN for both. After rescaling the lowest bands flip to over-prediction (x0.42-0.70) while 0.01-0.05 stays under-predicted (x1.2-1.3): the ranking of severe risk among low-risk decisions is the binding error | HOLDS (consumed days; two evaluation days; simulated labels; neutral population); QUALIFIED 2026-11-17 by the latest results review: CAL also improves RMSE(W) in 1 / 4 cells (Oct26 posts 32.593 -> 32.586 c), and severe ranking as THE binding error is withdrawn (ranking, amount and gain errors not isolated) | reviews/gain_loss_20261117/severe_cal.txt |
| Is there information that separates severe from safe among the decisions the model calls low-risk (SEVERE-INFO, 2026-11-17, declared before the run; past-only P(severe) < 0.05 on Oct24-27, 30,080 decisions / 675 severe)? The model's own ranking reaches within-band AUC 0.731; new causal candidates carry nothing alone (UTC hour 0.48, the market's earlier closed decisions 0.49-0.53, the cross-market running severe O/E 0.51); an in-band model on the 87 inputs + p trained past-only (0.697) does not beat the global ranking, and adding the candidates adds +0.003 (0.700): I1 / I2 NOT-SHOWN | HOLDS for the tested recipe (consumed days; 3 test days; in-band training size confounds I1; tape / other venues tested earlier, <= +0.002 AUC); QUALIFIED 2026-11-17 by the latest results review: an information limit was NOT tested (one recipe, five inputs, the old independent severe head; AUC is not dollar-weighted) | reviews/gain_loss_20261117/severe_info.txt |
| Does queue place make resting orders pay (QUEUE PLACE, 2026-11-17, declared before the full run; the validated kernel on the actual future tape and book, one 30 sh order held to a common end 5 s ahead, Oct23-27 every market, M50; path parity 2,760 / 0 bad)? No: at births of a new best, posting first loses as much as posting 300 ms later on improvement births (-8.8 vs -9.0 c/order) and more on depletion births (-16.5 vs -11.0, filled 44% vs 31%); an order resting behind the emptied level from 2 s before (ex post) loses most (-18.3, 62% filled); at causal states JOIN -13.1, REST1 -13.9, IMPROVE (one tick inside, spread >= 2) -7.2 c/order - IMPROVE beats JOIN at the same states (+5.6, 4 / 5 days) but on optimistic counterfactual fills and still negative. Every setup loses ~1-1.8 c per filled share; first-100-ms fills are not the driver; M250 worse | HOLDS for the saved eligible rows (replay fill model, queue M; orders held with no pull rule; one order at a time; consumed days); QUALIFIED 2026-11-17 by the latest results review and ACCOUNTED 2026-11-18 by the ledger v2 run: the 2,054 counted causal states without a 5 s value are missing_endpoint 1,920 + stale_future_book 134 (mostly contract minutes 4-5), the 60 arm rows without a 2 s value missing_endpoint; coverage immaterial at 2 s (L4); JOIN / IMPROVE signs not robust at legal payoff bounds (L5b), and FIRST / LATE / EARLY change exposure as well as queue priority | reviews/queue_place_20261117/queue_place.txt |
| Does every counted unit of the queue place test have a row and a status, and do v1's numbers survive (QUEUE PLACE LEDGER v2, 2026-11-18, readings declared before the run; v1 re-walked with its own functions, Oct23-27 every market)? Yes: L1 LEDGER-COMPLETE, L2 V1-REPRODUCED (0 mismatches; v1's eighteen readings re-derive), L3 GAP-ACCOUNTED - the 2,054 counted states v1 skipped are missing_endpoint 1,920 + stale_future_book 134 (1,876 in contract minutes 4-5: near expiry no valid END mark), the 60 arm rows without a 2 s value missing_endpoint. Coverage is immaterial at 2 s (L4: 2 s means move +0.09 / +0.05 / +0.01 c); the excluded JOIN states valued at 2 s average +0.56 c (1,430). L5b: only REST1's sign is robust with the excluded units at legal payoff bounds | HOLDS (consumed days; replay fill model; the excluded states have no 5 s value by definition - L5a is a sensitivity, L5b the only bound) | reviews/queue_place_ledger_20261117_v2/queue_place_ledger.txt |
| Can resting losses be avoided by pulling the same order at the actual cancel latency, and does a causal score pick the pulls (KEEP / PULL, 2026-11-18, declared before the run; the queue place JOIN population, 143,134 resting orders Oct23-27, pulls decided every 50 ms from +100 ms and landing 37 ms later, exact kernel fills, common END +5 s, M50)? Avoidable in principle: the ex-post oracle avoids 94% of KEEP's 3.50 M c loss (97% at 0 ms; posting window 2.7%, cancel latency 2.6% of the loss). Pulling every order at its first live decision gains +1.84 M c (resting past +137 ms loses ~12.9 c an order). The declared fair-edge score (pull when the Binance-implied fair price crosses the order's price; 49% of orders) beats matched random decision states (+1.17 M vs +0.94 M c; removed fills -1.71 vs -1.46 c a share, 5 / 5 days) at M50, M0 and without young fills, NOT at M250; the trajectory comparison is not evaluable (0.5% of pulls unmatched on every draw) | HOLDS as local selection only (STATES null, not a portfolio); fails the M250 clock; consumed days; replay fill model; common END | reviews/keep_pull_20261117/keep_pull.txt |
| Is the keep / pull selection advantage stable across fill clocks on the same opportunities (PAIRED CLOCK AUDIT, 2026-11-18, declared before computing; the committed run's saved tables, exact STATES-null expectation, Shapley split)? No: of the -261,403 c change from M50 to M250, fill timing carries -234,132 and eligibility / null weights -27,271 (FILL-TIMING-DOMINATES, both sides); on the same opportunities the score's excess is +171,416 c at M50 (5 / 5 days) and -27,154 c at M250 (negative 4 / 5) - TARGET-CLOCK-SENSITIVE. At M50 the whole advantage sits in fills within 200 ms after the pull lands (+306k; later fills -72k); WS-timed fills keep a smaller positive part at M250 (+20k vs +108k), E2 and mixed reverse | HOLDS (consumed days; one declared rule; STATES = local selection; replay fills) - model tuning on this target is not justified until the fill clock near the decision is resolved | reviews/keep_pull_clock_audit_20261118/clock_audit.txt |
| Does the timing evidence identify whether the keep / pull score's pulls land before the fills they remove (FILL-VS-CANCEL ORDERING v1, 2026-11-18, declared before computing; all 86,904 M50 fills linked to 446,622 candidate legs at their anchors; match-time intervals per evidence source: S1 the program's declared ranges, S2 measured disagreement envelopes)? No: on ALL 45,698 fills of the score's pulled orders (net +1,352k c: the replay's pulls remove +1,170k and keep +183k), under S1 +684k c is after the landing, +33k before and +635k ambiguous (+503k / +5k / +844k under S2) - a split of the pulled orders' fills, NOT a share of the removed value (review of d1de7504 P2; the REMOVED / KEPT cross-tab is the execution-window ledger's); the bounds on the score's excess over its matched null span zero (S1 [-427k, +613k], S2 [-638k, +814k]; every side, source and day) - SIGN-NOT-IDENTIFIED. The missing evidence is the venue match instant per fill | QUALIFIED (review of d1de7504: population as corrected here; each order's copy of a shared trade moved independently - a per-fill hull, looser than one instant per taker order, so the sign reading holds for that hull only; consumed days; one declared rule; M50 quantities held; S1 / S2 are scenario ranges, not calibrated bounds) | reviews/keep_pull_timing_audit_20261118/timing_audit.txt |
| Which keep / pull decisions does the execution-window evidence already identify, by side / source / day (EXECUTION-WINDOW LEDGER, v2 of the ordering audit, 2026-11-18, declared before any data is read: one instant per taker order, REST executedAt an upper bound only, cancel windows CP / CR, ties unresolved, contradictions per fill over all candidates, exact joint bounds, every endpoint labelled)? On Oct 23 (v5, corrected settlement timing; every non-ST part reproduces v4): of the value the score's pulls remove (+241k c), the gross that is CANCEL_FIRST is 66% under S1, 53% under S2, 33% under S3, 0% under the evidence alone and 1.5% under the upper-only ST (214 fills, all through the S3 fallback of legs without a settlement id; 71.5% UNKNOWN) - the 56% under the withdrawn 259 ms bound is superseded; the exact joint bounds on the score's excess span zero under every scenario and latency (ST [-145k, +168k] at 37 ms) - SIGN-NOT-IDENTIFIED; contradictory timing assumptions on every candidate: ST 5 fills, S3 139, S2 129, S1 748 (708 leg intersection, 37 evidence cap, 3 mixed) | QUALIFIED (Oct 23 only - four days pending; M50 quantities held; ST conditional on creation at/after the match and aligned clocks, no lower bound) | reviews/keep_pull_corrected_day20261023/exec_windows.txt |
| Does the score's selection advantage survive RE-SIMULATED execution (QUEUE-AWARE SCENARIO REPLAY, 2026-11-18, declared before any data is read: every committed state re-run through the branch kernel under 15 scenarios - event timelines, uniform shifts, activation, cancel latency, notice)? Not identified. On Oct 23 (v4, 19 scenarios, corrected timing; 18 reproduce v3 exactly, STlo dropped): with every trade at its settlement id's creation time (SThi, the latest admissible instant under the premises) E is +40.7k c (B +34.9k), with no earliest-admissible counterpart (the lower match bound is unidentified); over all scenarios -13k (M250) .. +41k (Z1 NOT-STABLE-IN-TESTED-SCENARIOS); KEEP negative under SThi (-354k), positive only in S2hi / EVhi; an ASSUMED slow-cancel mixture (13% of orders at 4 s - not a measured tail) cuts E to +30.5k and KEEP by 50k; assumed notice 160 / 660 ms and activation 15 ms move E by under 1k | QUALIFIED (Oct 23 only; one-factor scenarios; the activation / notice / cancel values are posthoc sensitivity settings, chosen after seeing own-order evidence; queue rule M unvalidated on live) | reviews/keep_pull_corrected_day20261023/scenarios_20261023.txt |
| Do the research timing windows and the declared order-path ranges hold on live's own known lifecycles (KNOWN-ORDER CHECK, 2026-11-18, the 11-09 audit's 99 confirmed own maker legs, consumed Nov 8)? Partly (CORRECTED by review 52c45d57, the USER's fix 9a114cc1 and its check; all 99 legs traced): K8 is compatible with one shared clock and a nonnegative creation lag per leg - no universal lag bound; ST is upper-only, its gate UNIDENTIFIED; at K7's offsets (the declared gate, [-226.4, +49.3] ms) S1 / S2 / S3 call 9 / 5 / 3 known fills avoided (all FAIL); at the UUID-derived shared clock ([-147.8, +32.6] ms, conditional on the UUID clock being the windows' clock) 5 / 5 / 0 - S3's pass is that premise, not a repair; the TIMING CASE AUDIT (below) locates S3's 3 at K7: each binds on a WS book stamp of its own settlement, and at the book-clock bound from the bot's own frame receipts none is called avoided - known v6 (USER "Go") makes that the gate of record, and known v7 (review 8e63f178) keeps every window constraint per clock with feasibility - still S3 PASS; v7's lifecycle is evidence-only (the first fill notice; K0 on the 11-09 definition) and K9 bounds 25 of 88 cancelled legs' matches before their cancel request: per clock domain S3 calls 0 known fills avoided (PASS), S1 / S2 still FAIL on their own windows (4 / 5 at offset 0), EV PASS, ST upper-only - every v5 reading unchanged; the replay's own trade times miss 23 of 99 lifecycles; under the K8 premises the fill-notice delay's lower bound exceeds the replay's 100 ms on 87 of 99 (12 unidentified); activation is contradicted on 1 order (accepted within 21.2 ms); the 0-100 ms cancel range: 65 of 77 confirmed cancels certified, 12 compatible-unidentified, 0 contradicted - the earlier "10 slow cancels" is withdrawn | QUALIFIED (one consumed partial day; filled orders only - outcome-selected; the premises of K5 / K7 / K8 stated, not proven) | reviews/keep_pull_corrected_day20261023/known.txt (known v5, the module's pipeline; identical to reviews/settlement_lag_fix_check_20261118/known_readings_corrected.txt) |
| Is there a venue timestamp of each trade's match, and do the research timing sources agree with it (SETTLEMENT TIMES, 2026-11-18: the settlementId of every REST match record is a UUIDv7 whose first 48 bits are the venue's creation time in ms)? CORRECTED (review 52c45d57, USER fix 9a114cc1): it is the settlement id's CREATION time - an upper bound on the match under stated premises (creation at/after the match; UUID, status and book clocks aligned), not a match stamp. On live's 99 own legs it lies inside the Matched second, after placement and before the first notice carrying it (99 / 99 identity-verified), compatible with one shared clock and a nonnegative creation lag per leg (K8 v4; the constant-offset fit is a conditional diagnostic). On Oct 23 every taker order has ONE settlement (0 violations in 682,499 mapped legs, the shuffled control 99.998%) and every settlement precedes its REST second's end; WS pending frames appear a median 14 ms after it (p5 0, p95 +87), E2 book drops also +14 ms - differences that mix clock offset and event delay, so they do not establish clock alignment; the program's S1 windows hold it on 80.6% of legs, S2 92.8%, S3 97.5%; the replay's own trade times sit a median 38 ms before it, and 10.1% of the fills' 77,557 UUID-mapped candidate-event legs (of 90,682) after it (p95 +352 ms; denominator stated per review a50bc529) - after the latest admissible match under the premises (ledger v5). Withdrawn: "the book and settlement clocks agree", the 259 ms lag bound and the replay's 20.7% outside [t_set - 259 ms, t_set] | QUALIFIED (a creation time: an upper bound on the match under stated premises; Oct 23 for public trades; own legs one consumed partial day; 14.9% of legs have no unique settlement id - equal-content legs) | reviews/keep_pull_corrected_day20261023/exec_windows.txt (PART 5); reviews/settlement_lag_fix_20261118/report.md (the correction) |
| Do K6's three S3 known fills called avoided at K7's offsets come from the windows or from the clock (TIMING CASE AUDIT, 2026-11-18, review a50bc529's next priority; legs 20 / 45 / 73, consumed Nov 8)? From the clock: each leg's S3 window binds on u* - 250 ms, where u* is the WS book stamp (updateTimestampMs) of other legs of the SAME transaction and settlement id (REST makers); K7 bounds the REST status clock (floor seconds) and was applied to it. The bot's own receipts of identity-matched book frames (content twins unique both ways within +-5 s, +-10 s of c_hi; 121 / 172 / 214 pairs) bound the book clock at B = -62.0 / -59.3 / -56.0 ms (the median-rank pair; valid if one upper-half pair is a correct identity) against critical offsets -210.3 / -224.8 / -218.8 ms: at every admissible book-clock offset none of the three is called avoided (A5 REMOVED x3; A0 one bot clock, A2 same settlement, A3 reproduced on V_book, the bot clock did not step). v1 read RETAINED on an instrument defect (the pfmm order id is unique per market only), fixed in v2 with readings unchanged | QUALIFIED (three legs of one consumed partial day; premise: a book frame is stamped before the bot receives it and the research tape carries the same stamp; the bound is one-sided; S3's lower ends stay ASSUMPTIONS; the gate of record is unchanged) | reviews/timing_case_audit_20261118/report.md, audit_v2.txt, raw_records_v2.jsonl |
| Does a venue cancel answer order the cancel before a later fill (TIMING CASE AUDIT A1, the same three legs)? No: all three cancels were answered Canceled (pf-exec's CancelPendingAudit at c_hi), all three orders then filled 5 of 5, the venue's post-cancel terminal order snapshot reported 0 matched - on legs 45 / 73 after the bot had already received the Matched notice - and pf-exec flagged all three live (late_fill_beyond_cancel_bound; cancel_quantity_conflict); each settlement id was created within +-2.2 ms of the answer's receipt (nominal clocks). Whether these matches preceded the cancel's effect is unidentified; K5's "effect before confirmation" and the ledger's "CANCEL_FIRST = avoided" are not evidenced for such races. The CENSUS over all 86 known orders (census v4 restates v3's "then filled", review 8e63f178): 63 answered Canceled ended filled in full - the answer is uninformative about order (first notices after the answer on 63/63 are delayed observation); K9 (known v7) bounds 24 of the 72 legs of those orders BEFORE their cancel request, so the venue answered Canceled for orders that had already matched; 62 post-cancel snapshots were below fills the bot had already observed. Earlier counts kept (69 Canceled in all, 1 "already matched", 15 refused, 1 none; any acknowledgement incl. a retry: 71 full), the post-cancel terminal snapshot understated the final fill on 74 (62 received after the fill notice), pf-exec alerted on 73 | QUALIFIED (filled orders only - outcome-selected, not a rate per cancel; one consumed partial day) | reviews/timing_case_audit_20261118/report.md (A1), raw_records_v2.jsonl |
| Is every known leg's venue book clock bounded, and does the ledger's S3 window pass the gate of record per clock domain (CLOCK CENSUS + KNOWN v6, 2026-11-18, USER "Go")? Yes: from the bot's own receipts of identity-matched book frames, every one of the 88 known legs with a cancel confirmation has an identified bound B in [-65.1, -44.7] ms (median -55.3; the census reproduces the case audit's three exactly); with each window end mapped by its own clock (book ends at B, status ends at K7) S3 calls 0 known fills avoided -> K6 GATE S3 (per clock domain) PASS, the gate of record (known v7, review 8e63f178: every constraint kept per clock, feasibility checked - still PASS); S1 / S2 FAIL on their own windows (4 / 5 at offset 0), EV PASS, ST upper-only; K7 on every end (v5 basis) still reads S3 FAIL | QUALIFIED (one consumed partial day; the book-clock premise - a frame is stamped before the bot receives it; S3's lower ends stay ASSUMPTIONS, so S3 is compatible with the known legs, not identified) | reviews/known_clock_gate_20261118/report.md, known_v6.txt, census_v3.txt |
| Does the keep/pull score's value sit on fills of orders < 100 ms old, and how much of it is cancel-pending (SCENARIO REPLAY v5, FINDINGS C1 / C3, Oct 23, 2026-11-18)? No: at the M50 baseline E +34,948 c of which -769 c on fills < 100 ms old (E without them +35,717 c); young fills are 3.6-8% of fills across the 19 scenarios; the cancel-pending fills are 2.3% of the fills' gross at baseline, 7.0% at a 100 ms cancel and 12.6% under the slow-cancel mixture; Z1-NY / Z3-NY (without young fills) NOT-STABLE like Z1-Z3; every scenario value identical to v4 (compare.py R4) | QUALIFIED (one consumed day; the replay's fills are not validated at the order level - C10; scenario values, not P&L) | reviews/review_8e63f178_fixes_20261118/report.md, scenarios_v5/ |
| Does a venue Canceled confirmation stop later matches, how often are cancels refused, and how fast do answers come, over EVERY cancel (PER-CANCEL RACE STUDY v2, Nov 8 to 23:02Z, runs v6 + basis, 30,859 cancelled orders incl. no-fill orders and re-sends, 2026-11-18)? No order matched provably after a Canceled confirmation (C3b NO over 30,563, CONDITIONAL on K7; one-sided - a match within ~1.3 s of it is unorderable); 14 orders matched after their first answer, every one after a REFUSAL (NO-EFFECT, e.g. HTTP 429; 87 refusals = 0.28% of 30,584 answered), the order still live - the simulator lands every pull, so it credits these as avoided; response (not effect) p50 19 / p90 40 / p99 131 ms on Canceled, 8 of 30,584 answers above 4 s (the 13% x 4 s mixture is a stress case); 85 cancelled orders filled (0.28%), 67 of the 70 answered Canceled unorderable at the status clock; C5 reproduces census v4 86 / 86; C4 consistent with K9 on 98 known fills | QUALIFIED (one consumed partial day of the live strategy, not the keep/pull rule; K7 premises; no cancel-effect time is observed - not a failure probability, never a training target) | reviews/cancel_race_study_20261118/report.md |
| Does the declared keep/pull score (lane A+0, fair-edge) improve on its matched null over the five consumed replay days once every FINDINGS check code can meet is in (SCENARIO REPLAY v6 on settlement times v2, Oct 23-27, 143,134 eligible states, 19 scenarios, 2026-11-18)? At the baseline yes on 5 / 5 days: E +234,279 c (w/o < 100 ms fills +230,615; B1a-weighted +114,705 / +94,810 at FV3's M 0 / M 50 weights - C1 HOLDS-SIGN), and on 5 / 5 days under every activation / cancel-latency / notice variant; but NOT at the slow trade clock (M250 -27,124, 1 / 5 days - C2 SIGN-DIFFERS-AT-M250) nor at the early ends of S1 / S2 (S1lo -23,167, S2lo +329): Z1-Z3 / Z1-NY / Z3-NY NOT-STABLE; KEEP + score negative in 17 / 19 scenarios; C12 at B: WS-timed fills +130,296 c (56,763), E2 +21,380 (20,314), mixed +83,032; C3 cancel-pending 2.5% of fill gross (7.5% at L100, 12.4% slow mixture); Z0 and the ledger's V0 controls YES | QUALIFIED (consumed days; scenario values, not P&L; queue rule M only - C5; no order-level validation - C10; the sign rests on the unidentified match timing) | reviews/scenario_checklist_v6_20261118/report.md |
| Does any of the five score variants declared beside A+0 (A+1 / A-1: edge threshold +1 / -1 c; B0.5 / B1 / B2: pull when the fair price moved 0.5 / 1 / 2 c against the order since posting; multiplicity 6) survive the timing scenarios where A+0 changes sign, or beat A+0 in every one (POLICY COMPARISON through the scenario bank, pf_keep_pull_variants.py, ONE consumed day Oct 23, 28,799 eligible 30-sh JOIN orders, 19 scenarios, 2026-11-19; USER's one-day test)? No: SURVIVES-TIMING none (every policy's E is negative at S1lo and M250, all but A-1 also at S2lo; C2 SIGN-DIFFERS-AT-M250 for all six); ABOVE THE BASELINE IN EVERY SCENARIO none (A+1's value above A+0's in 18 / 19, below at EVhi -2,325; A-1 / B0.5 / B1 / B2 below A+0's value in 17 / 19). The B rules' E at B is ~3x A+0's (+95k to +103k vs +34,948) at a lower value (-233k to -268k vs -174,961; 2,217-4,782 pulls vs 14,155); PULL-ALL's value beats every policy's in 17 / 19 scenarios; B1 / B2 beat KEEP in every scenario. Controls V0a (A+0 = the committed scenario report), V0b (= the committed keep / pull run per policy), V0c (= the clock audit), V0d, V0e YES | QUALIFIED (one consumed day, G = 1, point values; multiplicity 6; raw threshold rules, not a learned model; local marks, not P&L; queue rule M only - C5; no order-level validation - C10) | reviews/keep_pull_variants_20261119/report.md |
| Does the corrected learned pipeline - causal export v2 -> joint two-part prediction model with the contract's value mapping -> "pull at the first live step whose contract-coherent predicted keep value is below 0" - beat the fair-edge rule and pulling everything at once (trained Oct 23-25; Oct 26 the declared economic gate's day of record, Oct 27 post hoc; ~28k orders and 1.3-1.4 M keep / pull decisions a day; 19 scenarios, decisions fixed across them; 2026-11-19, after review 89caa74c's three findings were fixed and every suite passed first)? It beats A+0 by far (17 / 19 scenarios both days) but NOT PULL-ALL consistently: it still pulls 99% of orders (96-97% at +100 ms), and the ~1% it keeps add +1,950 c at B on Oct 26 (above PULL-ALL in 15 / 19 scenarios; its E > 0 in 19 / 19) but -570 c on Oct 27 (3 / 19). The KEEP / PULL economic gate passes on Oct 26 (kept decisions realize +0.75 / +0.37 c, pulled -9.2 / -10.1 c; value level 0.93 / 0.95) and its kept-side condition fails post hoc on Oct 27 (-0.07 / -0.92 c). POST: the economic gate fails - the 7-8% of posts the model favours still realize about -5.9 c (all posts -14 to -15 c): entering is the loss | QUALIFIED (two consumed days, G = 2, opposite signs against PULL-ALL; local marks, not P&L; queue rule M only - C5; no order-level validation - C10; own-fill inputs at B's timing in every scenario; one of 8 benchmark candidates; prediction -> keep / pull only, not the full controller) | reviews/pipeline_one_day_v2_20261119/report.md |
| Which of the ledger's ordering classifications are evidence-backed (TIMING CASE AUDIT A6, Oct 23 ledger v5, removed fills 8,862 / 528,493 c, CP)? None of the CANCEL_FIRST: S1 6,769 fills / 349,250 c, S2 5,792 / 277,490 c, S3 3,947 / 175,442 c (all WS pending - WS_DELAY on the book clock), ST 214 / 7,934 c (the S3 fallback's WS_DELAY) rest on assumed lower ends; the evidence-only window certifies 18 MATCH_FIRST fills / 388 c (0.07%); ST's further 99 MATCH_FIRST / 7,949 c rest on t_set (conditional). The removed-value economics are scenario-conditional, not evidence-backed model targets | QUALIFIED (one consumed day; reproduces the ledger cross-tab) | reviews/timing_case_audit_20261118/evidence_tiers.csv |
| The move after a fill at the best: BTC explains a third (out-of-day R^2 Binance 0.34, other venues 0.38) but none of the top makers' edge (2-3%); their edge (+0.21 c at 250 ms) is that fewer of their fills are in trades that take the whole level (57% goes with the book's reaction); in fills that leave the level standing there is no gap (-0.005 c) | HOLDS (descriptive; WS-timed fills only) | MOVE Part A |
| Lane J-v3 (v3's quote line only, NOT the frozen pm_ladder v3, C11) is the only positive simple replay arm (+1.03 c/sh, $14.7 a day at M 50 on the 9 days). The frozen v3 is under a forward test with its own engine | QUALIFIED: 75% of J-v3's value is young-order fills (AGE); every "v3" in S4 / QR / QR2 / AGE / GAP / CS means J-v3 | S4, QR2, AGE, pipeline review S1 |
| The top makers' edge is not in our guard's states | HOLDS | B12 |
| A pressure-feature guard does not change the guard | HOLDS | B14 |
| A queue-aware guard target equals the live guard; adding pressure is better at 1 s, worse at 60 s; not promoted | HOLDS | B16 |
| The guard is on (stay out) in ~90% of resting moments; 94% of its alarms see no harm within its own 500 ms horizon, but after those "false" alarms a resting order loses -1.7 to -1.9 c per moment over the next 4.5 s (9 of 9 days), twice the loss after no-alarm moments: the alarms are mostly early, not false. It separates activity (AUC 0.67-0.72) better than harm (0.60-0.65) | HOLDS (replay, never-pull path, orders >= 100 ms old; the AUC result is post hoc after an instrument fix) | FA, 20261112_false_alarm_results.md |

### C. Resting by default and pulling

| Finding | Status | Source |
|---|---|---|
| Orders held in advance gain no priority (live ~82 ms with the guard, 288-355 sh ahead) | HOLDS | B20 |
| Resting at the touch by default and pulling on a signal loses at every fill clock (eight arms) | HOLDS (11-08) | B21 |
| Zero own latency does not rescue resting; it helps the gated v3 (+0.25 c/sh) | QUALIFIED: the v3 gain is young-order exposed (C1) | B21b |
| A perfect keep / pull decision makes resting pay on 11-08 | HOLDS as a perfect-foresight ceiling only | S1 |
| A learned keep / pull model has skill (9 of 9 days) but its policy loses to the guard trigger and v3; the label is mostly re-entry luck | HOLDS as a negative; its KP numbers are biased in KP's favour (start price before known, P16; fold leakage through v; no decision during the unknown-fill window) | S4, S4 diagnostic, pipeline review F1 / F3 / S3 |
| Default-pull loop (Codex): no candidate keeps trading value at no higher inventory; a learned pull beats random but not the guard margin; a joint fill model improves calibration, not selection | HOLDS | 20261112_default_pull_review.md, 20261112_fill_value_review.md, 20261112_joint_fill_review.md |
| 250 ms danger-pull design | OPEN, never run | bbf0112d |

### D. Queue priority and speed

| Finding | Status | Source |
|---|---|---|
| A new best level holds ~52 sh at birth and ~155 sh 100 ms later; no tested rule buys priority at our latency | HOLDS (11-08) | review 6.5 |
| The queue ahead of our orders mostly joins after we could have been there (v3 41%, live 44%); latency 16% / 27%, re-places 15% / 14% | QUALIFIED: a model-based split (fixed 97 ms boundary, ghost queues, snapshot allowance) | QR parts A / C; review 10:42Z |
| v3's fills on young levels / first orders earn more than on old levels / re-places (+1.59 / +1.16 against about 0, 9 of 9 days) | QUALIFIED: young levels mean young orders (C1); not re-checked by level age | QR |
| QR speed sweep at d = 0 / 15 / 30 ms | **VOID**: the decision is scheduled before the level exists (C6) | QR part B; review 10:42Z |
| QR speed sweep at d = 55 / 97 / 150 ms | QUALIFIED: causal (55 ms assumes the 15.2 ms minimum feed; its decision is 0.2 ms early, immaterial); young orders (C1) | QR part B |
| Joining earlier at today's speed (no old levels, keep through flicker) does not beat v3's $/day | HOLDS | QR2 R290 |
| Keeping orders through guard flicker is worse per share | HOLDS | QR2 K / K2 |
| The 500 ms age cut: same $/day, better per share, less M 250 loss | QUALIFIED: its gain is young-only (AGE R312 GAIN-IS-YOUNG) | QR2, AGE |
| v3 + joining new levels at 30 ms (F30, Y+F30, QR2-fast) beats v3 (+8.7 $/day; +2.6 without young fills) | **VOID** (C6); SUPERSEDED by CS's causal speed test | QR2, AGE R312 / R313; CS |
| With causal clocks, v3 plus event-driven joins at new levels gains only with a faster order path: 10-20 ms paths +1.5 to +4.4 $/day without young fills (M 50, 8-9 of 9 days); a faster feed with today's 40 ms path gains nothing; slowest gaining arm = today's feed + 20 ms path; at M 250 everything still loses; joining at births beats random times | HOLDS (replay, on J-v3 not the frozen v3 (C11); young fills about 70% of the headline; mechanism not established; pending-cancel window ruled out post hoc; own-order overlap fills (P13) are 1-7% of shares and excluding them shrinks the gains by up to 14%, still 8-9 of 9 days) | CS, 20261112_causal_speed_results.md, pf_cs_overlap.py |
| The live engine churns: at-best orders cancelled 23-38 ms after going live, 82.5% re-placed; guard flicker | HOLDS | B13c / B13d |
| The live soft pull is a churn control with value about unchanged; merged (pmmmrust 0c3b115), not deployed | HOLDS | B15 |

### E. The top makers

| Finding | Status | Source |
|---|---|---|
| Their edge is not queue place, not Binance and not trend. It is earned within 250 ms of the trade report, on Predict.fun itself; they stay after being hit; about a quarter is their own taking; it holds to 60 s and settlement | HOLDS (mostly 11-08; B12g 9 days); B12g's settlement values carry the tie error (P10, 14 windows) | B12-B12g, B13b, B18 |
| The top makers' exits before level-taking trades (EXIT, public tape, 9 days, first minute; front orders proven by a sole-maker stop <= 1 s before): they do not leave more often than other makers (GONE 51% vs 46-62%; gap-matched -0.8 points, R390 NOT-SHOWN) but they leave at the right moments - GONE 28% -> 80% from the bottom to the top quintile of our P against 42% -> 63% for the field (9 / 9 days, every gap bin); the choice is made 100-1000 ms before the trade, not in the last 100 ms; they are 42% of first-in-queue volume against 34% of level-taken volume, 52 sh per leg when a level is taken while they are in it | HOLDS (public tape, consumed days; R392 post hoc robust) | 20261113_exit_results.md; 11fb2adc / 5abc1d96 |
| How the top makers work, order by order (ORDERS: raw match records' order hashes joined to step 1's legs, 9 days, first minute): they rest larger orders and keep them through fills - 25.8% of their orders filled by >= 3 trades vs 10.0% (R400, 9 / 9 days), 15.7% first in the queue at >= 2 trades vs 4.9% (R401, 9 / 9), median 30 sh filled per order (p90 100) vs 20 / 10; they do NOT create new levels more than their share (20.7% of creators vs 24.4% of at-best fills, R402 PROPORTIONAL); 6 prices per side per minute (p90 11), two-sided in 89% of windows, end |net| / gross 27%; their takes (12.6% of maker volume) mostly add to their position (R404 DIRECTIONAL at the line, 39.6% reducing). EXIT holds on exact, complete taker orders (EXIT-v2: 29% -> 79% vs 44% -> 64%, 9 / 9) | HOLDS (public tape, consumed days; sizes and lives are lower bounds from fills) | 20261113_orders_results.md; 9f8ec338 |
| Per share, our simulated J-v3 beats their real at-best fills (+1.03 against +0.23) | QUALIFIED by AGE: MIXED without young fills (8 / 6 of 9 days); J-v3, not the frozen v3 (C11) | GAP, AGE R314 |
| They trade 345x our shares; 60% of their money is made while v3's guard is OFF (+0.15 c/sh on 459k sh a day); only 17% of our fills share a taker order with them | HOLDS (theirs real) | GAP |

### F. Live and execution

| Finding | Status | Source |
|---|---|---|
| Live is not running (USER 2026-11-10); live = the user's call | HOLDS | HANDOFF |
| Slow cancels (0.5-5 s) 50-60 s into the window caused 11-08's first-minute loss | HOLDS; handed to the live session | B12b |
| Maker fee 0 in public match records; rebate unverified | OPEN | STATUS maker_fee_public, rebate |

### G. Pipeline review (2026-11-12)

| Finding | Status | Source |
|---|---|---|
| Three independent stage reviews (data / time alignment, features / guard, simulator / valuation): two ERRORs (tie outcomes P10; S4's `gap` before the start price is known P16) and the framing risk that "v3" in the replays is J-v3 (C11); the rest are RISK / NOTE items now in §2 | HOLDS; fixes proposed (user's call) | 20261112_pipeline_review.md |

## 4. Only live can answer

- Whether our young orders really fill, and at what value (C1).
- The fill clock: when trades match relative to their report (C2).
- Our real place in the queue (C5).
- All three need a live run with the A4b capture (USER D2).

<!-- MODEL_UPGRADE_LOCAL_20261112 -->

2026-11-14 09:47Z: [ORDER-HARM v3 / POLICY v2 fix review](handoffs/20261114_order_harm_v3_fix_review.md), source f481b01b.
Same-cadence baseline, separate chronological model/calibration folds and a
broader portfolio gate are present. Two actual-source synthetic defects remain:
legacy label engine sets tc on an unseen fill, dropping a 450 ms decision before
its 500 ms notification; portfolio vend includes a 60.010 s fill but marks it
at 60.000 s. Both defect checkers fire, with positive/repair controls. Generate
labels on client-known state and use a common post-cancellation terminal for
cash/inventory. EVERY=5 still means 250 ms; the discussed 50 ms policy is not
implemented. Upstream guard/FRONT-PULL remain LODO. User's no-run instruction
respected: tiny synthetic cases only, no fit/replay, no new performance result,
no research source or worker changed. Receipt as-of 09:47:14 UTC.


2026-11-14 08:35Z: [v3 repair and ORDER-HARM policy review](handoffs/20261114_joint_v3_policy_review.md).
The prior future-rejection admission defect is superseded by v3: actual-lane
prefix invariance passes the earlier example, the old-bug mutant is caught,
and a known cap increase changes admission as expected. No additional critical
execution-causality defect confirmed. Main evaluation gaps: OH 250 ms versus
FB25 50 ms cadence; all-date/reference-state threshold matching; WS-subset
success criterion despite adverse all-trades/timing sensitivity; blind-keep
labels used for an adaptive policy. Add a cadence-matched baseline and whole
portfolio acceptance criterion; current dates remain development only.
Saved receipts: 6,912 invariance checks, 163,296 replay runs, zero reported
violations. True-exposure check 7/9 dates (72,576 runs), zero hard overshoots;
policy thresholds/results absent as of 08:34:52. New caps 300/600/1,500 shares
and uncapped. No research worker or frozen source changed.


2026-11-14 06:41Z: [ORDER-HARM v2 fixes verified](handoffs/20261114_order_harm_v2_fix_review.md).
Supersedes the three open v1 findings below: earlier future-queue cases now
pass with both mutants caught; R622 is removed; boundary censor is applied.
Historical diagnostic receipts/hashes match, not an independent refit.
NEW: JOINT-LADDER v2 admission uses a future post-only refusal to remove a
pending request from reservation immediately. Same t=0 known book but a
changed t=40 opposite best changes the second t=0 submission; full-lane
synthetic control confirms it and all seven accounting counters stay zero.
Reserve from send through client-known acknowledgement; causal admission needs
its own falsifier. Historical effect unmeasured. Existing workers unchanged.


2026-11-14 05:57Z: [critical ORDER-HARM source review](handoffs/20261114_joint_order_harm_critical_review.md)
confirmed with actual-function synthetic controls: an update at 300 ms changes
queue features at a 250 ms decision; one physical fill contributes to two
summed decision labels; the 59 s pull fork ends at 64 s while KEEP cancels at
60 s. No historical prevalence estimate. Require causal feature snapshots,
action/fill identity and common observed terminal horizons before relying on
ORDER-HARM scores. Joint replay progresses (6 days, zero parity differences at
05:56:43), but most interaction paths skip parity; soft caps are not hard
exposure limits and settlement still inherits the tie issue. No worker/source
mutation or new historical replay.


2026-11-14 05:41Z: [TARGET-TEST operational/result review](handoffs/20261114_target_test_status_review.md).
Nine days completed, receipt controls clean, saved reports match runtime/hash
copies. Model improvement not established; primary gains reverse under timing
stress and on all-trade marks. FULL's missing-score fallback affects 12.12% of
2,290,842 guard steps vs 40 missing OLD scores; match coverage/fallback before
attributing model effects. Joint-ladder/order-harm next steps acknowledged by
the other session; shared taker-volume accounting and fixed-risk comparisons
remain necessary. Source/receipt review only; no new replay or live change.


2026-11-14 05:25Z: [influence alignment review](handoffs/20261114_influence_alignment_review.md)
checks NEXT-PRICE / INFLUENCE report identities and actual labels, fitting,
scoring and per-order decision code. Through-price cancellation preserves a
possible future-best order, but original-best and missing-prediction pulls
remain; onset-to-step transport, future-conditioned eligibility, oracle target
mismatch and independent-rung economics prevent a full objective claim.
The 97% without a >=0.5c fair-price move are not causally identified as local.
Reported model gains are small; TARGET-TEST has no final verdict yet.
No numerical refit/replay or live change; frozen experiments remain intact.


2026-11-13 13:55Z: [FUTURE-BEST source review](handoffs/20261113_future_best_model_integration_review.md)
binds producer037ed9de and43 unchanged inherited artifacts. The one-tick
reaching-versus-passing rule passes six synthetic cases/three mutations; the
inherited depth target and transitive training dependencies remain unchanged.
R500/R501 omit the declared minimum-fill gate (source-loop counterexample);
historical effect is unmeasured. No new performance claim. Native depth bundle
a50aa572 has46 controls queued under2422704 behind owner chain2364799; prior38
component controls pass. Recovery10/18 complete, Nov2/stress2177940 active;
size1576587 waiting. Frozen experiments and live policy unchanged.


2026-11-13 13:39Z: [independent cached-book provenance](handoffs/20261113_action_depth_target_preparation.md)
at d57977b8 passes 38 combined synthetic controls as of 13:38:21.311976 UTC.
Saved book/clock arrays reconstruct from authenticated shards, native clock
configuration and registry starts; rehashed prices/clocks and changed/missing
sources refuse. This does not audit the upstream collector/parser. Composition
with the depth writer, complete historical construction, chronological fitting
and economic comparison remain. Recovery 10/18 complete; Nov 2/stress 2177940
active, size 1576587 waiting. No historical depth result or policy improvement.


2026-11-13 13:32Z: [depth training-table integration](handoffs/20261113_action_depth_target_preparation.md)
at 03cf41a3 passes 30 synthetic checks as of 13:30:53.887887 UTC. Saved depth,
economic targets and causal size features join by exact native action identity;
all sampled rows and separate missingness statuses remain. Future labels are
excluded from the explicit feature allowlist. No historical depth model fit;
raw-source book provenance and complete frozen historical evaluation remain.
Recovery 10/18 complete with Nov 2/stress 2177940 active, size 1576587 waiting.
All frozen experiment sources unchanged; no improved-policy verdict.


2026-11-13 13:25Z: [saved depth evidence](handoffs/20261113_action_depth_target_preparation.md)
at 5c4d2c28 passes 22 synthetic controls as of 13:24:07.993442 UTC. Each label
reconstructs from saved book frames and native captures; every neutral order
and exact original capture link verifies. Rehashed corrupt labels/captures,
omissions and changed external identities refuse. Complete raw-tape provenance,
historical features/fits and policy evaluation remain. Recovery **10/18** full
scenario-days complete: Nov 1/stress 508 inference rows, four policies x 288
windows, 25 artifacts reviewed. Nov 2/stress PID 2177940 active; size driver
1576587 waiting. No new performance verdict or change to frozen experiments.


2026-11-13 13:10Z: [native depth-target integration](handoffs/20261113_action_depth_target_preparation.md)
at a0456b5c passes 13 synthetic tests as of 13:07:48.482668 UTC. Depth labels
use reconstructed PULL cancellation events cross-checked against RESET, the
native book's actual source/known clocks, and complete neutral populations.
Unknown/censored depth and empty windows remain explicit. In-memory only;
historical artifact extraction, features and fits remain outstanding. Recovery
9/18 complete, Nov 1/stress PID 1867188 active; size driver 1576587 waiting.
All frozen sources unchanged; no stronger-model or performance claim.


2026-11-13 12:58Z: [post-intervention depth target preparation](handoffs/20261113_action_depth_target_preparation.md)
adds a recorded-book target primitive at 2f6df830. Eight synthetic tests pass
as of 12:55:40.046611 UTC: recovered pre-deadline moves are excluded, persistent
versus additional depth separated, unknown future coverage retained as statuses.
This is price-depth measurement, not a fill-loss forecast or cancellation rule.
Native action/clock joins and historical fitting remain unimplemented. Existing
recovery/size/computational freezes are unchanged; recovery 9/18 complete,
Nov 1/stress PID 1867188 active, size driver 1576587 waiting.


2026-11-13 12:50Z: recovery **9/18** full scenario-days complete. Oct 31/stress
finished at 12:48:31.107964 UTC, with four policies × 288 windows and 268 sampled
inferences reconstructed. [Artifact review](reviews/model_recovery_20261113/run_stress_20261031_artifact_review.json)
verifies 25 hashes and three receipt copies; reusable instrument 4379a7a3 accepts
the real record and rejects 11 corrupt variants. Numerical checks are inherited
from the frozen runner. Nov 1/stress PID 1867188 continues under driver 3159222;
size driver 1576587 waits for final recovery evidence. Original scientific and
computational sources remain frozen. No final improvement or size verdict.


2026-11-13 12:29Z: [PULL-DEPTH integration review](handoffs/20261113_pull_depth_model_integration_review.md)
binds 200 artifacts from the report as of 12:16:21Z, nine consumed days. Source-bound
synthetic controls reproduce that the depth label can count a move already
recovered before the decision, and codes no valid future frames as zero. A
source-derived dependency audit shows the outer day entering upstream models
used for downstream training features; historical effect size is unknown.
The selected-fill gains motivate a price-level forecasting hypothesis, but
not a validated multilayer advantage: rungs have separate trade budgets,
actual inventory risk is unmatched, and full-timing results differ. Future
work needs intervention-deadline targets and earlier-only upstream training.
Existing scientific and computational freezes unchanged. Recovery 8/18 remains
complete; Oct 31/stress PID 1556263 and queued size driver PID 1576587 continue.


2026-11-13 12:19Z: recovery8/18 full scenario-days complete. Oct27/stress runner
asof12:14:50.600508Z covers four modes x288 windows/393 inference samples;
eighth artifact review verifies25 hashes/three receipt mirrors/correction links.
Oct31/stress1556263 continues. [Size optimization handoff](handoffs/20261113_size_fast_handoff.md)
is complete: supplemental declaration3fb7540f, old idle driver1167074 retired,
replacement1576587 live and waiting for full recovery evidence. Handoff review
binds22 artifacts and five three-way receipt mirrors; original302/385 scientific
sources unchanged. All169 historical size tasks remain; no new model/size
performance claim or live change. PULL-DEPTH is now published; its integration
review remains pending and does not alter this freeze.


2026-11-13 12:00Z: exact-container size inference is implemented and checked,
with8 synthetic controls PASS asof11:56:03Z.400 queries x112 features agree
exactly; four native five/50 policy windows preserve requests/fills/generations
and full score/trade evidence. Component benchmark10.87x; no whole-replay or
strategy performance claim. [Optimization checkpoint](handoffs/20261113_size_fast_execution.md).
Pure preparer1413387 waits for other-owner chain1381042 before a supplemental
computational freeze and verified replacement of the idle size driver. Original
size driver1167074 remains live; no size historical stage started. Recovery7/18
complete, Oct27/stress continues. Scientific302/385 source sets unchanged.


2026-11-13 11:44Z: recovery7/18 complete; Oct26/stress verified at the25
named artifacts/three receipt mirrors/correction chain, runner as-of11:39:37Z.
Oct27/stress continues. Sized model experiment remains frozen and queued.
[Queue placement integration review](handoffs/20261113_queue_place_model_integration_review.md)
binds126 artifacts and reproduces a post-hoc classification defect: the exact
WHY-LATE state_at excludes the first pending target-price order and can call
it OUT. Historical affected count unknown; no replacement percentage claimed.
Queue decomposition conditions on aged at-best fills, not neutral actions;
its KEEP ghost omits finite-size exhaustion and the rungs lack joint trade and
inventory budgets. This does not overturn the partial-fill retention mechanism
or establish a complete size/layer policy advantage. Both scientific freezes
unchanged, no historical sized-model result and no live change.


2026-11-13 11:33Z: complete sized model experiment is frozen and queued,
source8a8f4c18; declaration as-of11:30:43.831598Z, SHA
cea782c5c074158c44b52f302e79907f23808123535e6cbf01a77f5c40b5183c.
Twelve synthetic pipeline controls passed11:28:40.361760Z, receipt SHA
eac19559a35e20122dd043f712f37501a09ee3b24c480870a56c99fb67942948.
Five/50 quotes share cap50; three chronological model heads;50 SELECTIVE primary
versus size-matched HISTORY/earlier-only guard. Separate realized-risk gates
for model improvement and size advantage; three execution scenarios. Native
capture/features/target joins, models, matched nulls, portfolio/presence/taker
accounting and complete report reconstruction are in-repo. All385 source/857
input identities,9 registries and169 ordered stages are frozen. Driver1167074
is confirmed live, waiting for recovery driver3159222 and core8. Recovery6/18
complete; Oct26/stress worker911474 live. No historical size stage, model gain,
larger-order profitability or live change established. See
handoffs/20261113_size_experiment_frozen.md. Goal remains active.


2026-11-13 11:10Z: sized native runtime/accounting verified. Seven runtime
controls pass as-of11:04:36.394501Z; two native integration controls (six
synthetic windows) pass as-of11:09:15.407718Z, source022f6e91, receipt SHA
f355e1a805ff9a1f7a3f4fe087ceab84ab796cf4dbbbdae3fbb885646a6b009f.
Actual five/50 quantities and common50 cap are reflected in native arm labels.
Capture/reference economics match;50 retains a residual through the second
taker while5 exhausts; age0 parity and age500 suppression pass. This verifies
the mechanism/instrument only, not historical profitability or matched risk.
Failed age-construction adapter attempt and incorrect fixture gate argument
remain preserved. See handoffs/20261113_size_runtime.md. No live change.
Recovery Nov3/X completed11:03:48.631717Z:4x288 windows,438 sampled inferences;
25 artifact hashes/correction links/three mirrors checked, not a second replay.
All6 primary dates complete,6/18 total; Oct26/stress worker911474 now active.


2026-11-13 10:52Z: full sized policy now persists original taker/timing
provenance and global native fill order. Five synthetic controls pass, including
five/50 residual-retention mechanism, unchanged learned requests/fills,
same/unknown taker handling, saved corruption refusals and empty windows.
Receipt size_priority_full_policy_trades_controls.json SHA
6a63a5aa148ec4dcc557f7f497c03ec003f3d50b859ecc224f6eb7712f58a9e8,
as-of10:52:25.536251Z; source c9dcfb61. Source/log/three mirrors checked.
This establishes instrumentation/mechanism only; no historical size benefit,
risk-matched gain or live change. Next historical runner/full declaration.

## 2026-11-13 — original model upgrade complete and negative; recovery build running

As of 2026-11-12T22:40:51.901377+00:00, all six primary and six conservative execution dates are complete (1,728 windows per policy/scenario). HISTORY10 versus the chronological guard loses 645.80 USD on 1,517 common marked windows (211 missing; day interval [-767.61, -517.42]) with 84.45% higher inventory-square exposure; under stress it loses 1,153.97 USD on 1,538 common windows (190 missing; interval [-1292.14, -1016.82]) with 30.65% higher exposure. Small gains over STATIC10 are inconclusive and carry higher risk. The declared improvement predicate fails.

The earlier matched-count local gain over STATIC10 did not establish a sequential policy gain. The candidate still has a 132 ms median positive accepted lifetime in primary replay, and its local kept region was miscalibrated. Settlement/carry reporting is corrected in `result_settlement_v3.json`; marked values and predicates are unchanged. Read [the complete three-scenario review](handoffs/20261113_model_upgrade_complete_review.md) for exact populations, caveats and receipt links. Live calibration and recovery-policy performance remain unresolved; no live change or model promotion.

Completion 2026-11-13T02:37:37.072135+00:00: all eighteen original full scenario-day runs are complete, with 7,625 saved inference samples reconstructed and 1,011 artifacts bound by the final integrity check. Primary/stress, age500 and combined improvement predicates are all false. Age500 HISTORY10 versus the chronological guard has -9.34 USD common marked value (1,654 common / 74 missing windows; six-day interval [-53.25, +24.63]) and 219.06% higher inventory-square exposure. Full presence is as of 02:37:22.045021: HISTORY10 has any quote in 25.82% / 31.97% / 26.68% of the entry minute under primary / stress / age500, and both sides in only 2.83% / 4.35% / 3.28% (1,728 windows each).

At 2026-11-13T02:37:37.167875+00:00 the [frozen recovery experiment](handoffs/20261113_model_recovery_plan.md) started its first full Oct23 seed build on core 8. Its fifteen controls and historical seed smoke (279 generations/16 actions) pass; full recovery/value fitting and policy evaluation remain. No new fitted-model gain is established. Prior partial checkpoints remain in the execution history; no frozen source or criterion has changed.

Seed progress, 2026-11-13T03:03:26.769881+00:00: the full Oct23 build and feature attachment pass (receipts as of 03:03:23.002351 and 03:03:26.601858 UTC). All 288 windows, 18,115 neutral generations and 1,939 sampled actions remain accounted for; 1,927 ten-second targets are eligible and 12 missing marks remain explicit. All short targets are available. Oct24 is running; full-day saved-capture reconstruction and fitting/evaluation remain. This is construction evidence, not model-performance evidence. The plan explicitly distinguishes the ten-second endpoint-inventory penalty from the full-path inventory exposure used in the final risk gate.

Recovery update, 2026-11-13T03:30:26.179371+00:00: both full seed days and their 3,741 saved captured targets now pass independent reconstruction (`seed_evidence.json`, as of 03:28:09.487422 UTC, 29 artifacts). All short targets are available; the ten-second targets retain 19 missing-mark statuses. The fixed recovery proxy was fitted at 03:29:15.608728 UTC and its actual four-window integration smoke passes (279 generations / 16 actions, feature receipt as of 03:30:26.011099 UTC). The first full recovery-label build is active. The [proxy forecast audit](handoffs/20261113_recovery_proxy_audit_plan.md) was declared before fitting with seven control groups passed; run it after the recovery data builds. No forecast-quality or strategy-improvement result is established yet. The temporary audit boundary is complete and the same driver has resumed.

Timing supplement as of 2026-11-13T01:50:14.984899+00:00: [descriptive accounting over the same six primary/stress dates](handoffs/20261113_model_cancel_timing_review.md) finds negative realized fill-mark value before the fitted policies' earliest learned cancellation effect (100 ms minimum score age plus configured cancel latency). The guard can withhold before placement. This exposes an entry/re-entry issue, but does not identify counterfactual avoidability, fresh-entry value or an alternative policy gain. All 60 populations and missing-mark counts remain in the receipt; the next frozen experiment is unchanged.

Source review 2026-11-13T02:15:29.597599+00:00: the [guard benchmark includes immediate G1/G2 movement responses and entry gating](handoffs/20261113_model_guard_comparison_review.md); STATIC10/HISTORY10 first score accepted orders at age 100 ms. The incumbent comparison therefore covers whole policies, not only prediction quality. The separate STATIC10/HISTORY10 comparison shares timing. No frozen policy changes.
Training-support audit as of 2026-11-13T03:54:16.600667+00:00: the fixed recovery proxy's exact 3,741 seed actions and serialized model pass five control groups. All 25–500 ms raw/signed Binance returns have zero constructed bins under the pinned settings despite valid, varying inputs. Only 65 of 83 features are available; 64 receive splits. Its 300 trees have four or five leaves. This is a training support limitation, not a forecast-performance result or evidence that lowering the minimum leaf size would help. Read [the descriptive review](handoffs/20261113_recovery_training_support_review.md). No model/settings change; full recovery labels and the declared later-day forecast audit continue.

First full recovery day, as of 2026-11-13T03:57:31.945411+00:00: Oct23 build/data pass (288 windows, 18,115 neutral generations, 1,939 actions; 1,927 eligible ten-second targets / 12 missing marks; all short targets available). `first_recovery_evidence.json` independently reconstructs every full-day and smoke captured target, binding 34 artifacts; recovery gate/send timing is checked from recorded estimates, without independently recomputing each such estimate from market inputs. Oct24 is running. These are construction checks; forecast quality and sequential strategy improvement remain unresolved.

Operational update as of 2026-11-13T04:03:24.911686+00:00: the declared proxy forecast audit has a separate live launcher (PID 1289091, source `2f30cab9`) waiting for all nine recovery-data receipts and a free auxiliary slot; no manual duplicate is needed. Also, the fixed model uses 13 splits on `s_return_accel`, containing the 250 ms return (same 3,741 training actions; audit as of 03:54:16.600667 UTC). Exclusion of direct return inputs must not be interpreted as total absence of short-term return information. Numeric receipts and the frozen experiment are unchanged.

Latest separate front-pull result reviewed (report as of 2026-11-13T03:54:02Z; nine consumed dates, 5,184 window-sides): its saved policy-improvement readings fail. [Integration review](handoffs/20261113_front_pull_integration_review.md) binds the inspected report/source identities and distinguishes its future-survival-conditioned level target, other-date fits, inherited guard-score exposure and S4 queue assumptions from our causal order-value experiment. Its report wording should read zero days **better** than the guard, rather than zero days losing. This is a read-only interpretation of existing results, not an independent rerun or evidence that the recovery candidate works. No score, threshold or variant imported.

Recovery builds 2/9 complete, as of 2026-11-13T04:20:22.652841+00:00: full Oct24 build/data pass (288 windows, 15,372 neutral generations, 1,802 actions; 1,796 eligible ten-second targets / six explicit missing marks; all short targets available). Neutral parity and all KEEP forks reconcile. Oct24 independent saved-capture reconstruction remains in the final verifier; the early independent checkpoint covers Oct23/smoke only. Oct25 is running, and the live proxy-audit launcher waits for seven remaining data days. Forecast and strategy performance are still unresolved; no frozen changes.

Recovery builds 3/9 complete, as of 2026-11-13T04:43:50.233156+00:00: full Oct25 build/data pass (288 windows, 14,973 neutral generations, 1,714 sampled actions; all short and ten-second targets eligible). One separate neutral generation is explicitly `censored_30s`. Neutral parity and all KEEP forks reconcile. Oct24/25 independent saved-capture reconstruction remains in the final verifier; the early checkpoint covers Oct23/smoke only. Oct26 is running and the proxy-audit launcher waits for six remaining data days. Forecast and policy improvement remain unproven.

Recovery builds 4/9 complete, as of 2026-11-13T05:10:46.161300+00:00: full Oct26 build/data pass (288 windows, 19,116 neutral generations, 2,033 sampled actions; 2,020 eligible ten-second targets / 13 explicit missing marks; all short targets available). One separate neutral generation is `censored_30s`. Neutral parity and all KEEP forks reconcile; independent saved-capture reconstruction for Oct24/25/26 remains in the final verifier. Oct27 is running, and the live proxy-audit launcher waits for five remaining data days. No model or policy improvement is established yet.

Recovery builds 5/9 complete, as of 2026-11-13T05:34:38.126849+00:00: full Oct27 build/data pass (288 windows, 15,992 neutral generations, 1,762 sampled actions; 1,759 eligible ten-second targets / three missing marks; all short targets available). One separate neutral generation is `censored_30s`. Neutral parity and all KEEP forks reconcile; independent saved-capture reconstruction for the later dates remains in the final verifier. Oct31 is running and the proxy-audit launcher waits for four remaining data days. Built dates include training/calibration data, not five completed outer evaluation folds. Forecast and policy improvement remain unproven.

Recovery builds 6/9 complete, as of 2026-11-13T05:53:36.246067+00:00: full Oct31 build/data pass (288 windows, 9,475 neutral generations, 1,225 sampled actions; all ten-second and short targets eligible, no missing-target or neutral censoring statuses). Neutral parity and all KEEP forks reconcile. The three copies of each receipt and all eleven saved file hashes match; independent saved-capture reconstruction remains in the final verifier. Nov1 is running and the proxy-audit launcher waits for three remaining data days. Built dates include training/calibration data, not six evaluated outer folds. Forecast and policy improvement remain unproven.

Public-order source review, report as of 2026-11-13T06:04:01Z (nine consumed dates; 911,353 observed order records): [integration review](handoffs/20261113_public_orders_integration_review.md) records the reported repeated-fill and sole-maker-stop differences without equating them to a causal retention gain. Fill spans/gaps are not quote lifetimes or cancel-to-repost delays; groups are ranked by volume and not size-matched. The creator and at-best populations have different coverage. The summary zero for `legs_unmapped` defaults an absent field in all nine daily receipts; it does not show complete identity coverage. The review binds inspected report/source identities; no independent rerun, new model or frozen policy change. Nov1 recovery data are still building; no forecast/strategy gain established.

Recovery builds 7/9 complete, as of 2026-11-13T06:13:02.134922+00:00: full Nov1 build/data pass (288 windows, 10,653 neutral generations, 1,305 sampled actions; 1,301 eligible ten-second targets / four missing marks; all short targets eligible and no neutral censoring). Neutral parity and all KEEP forks reconcile. Receipt copies and all eleven saved file hashes match; independent captured-target reconstruction remains in the final verifier. Nov2 is running and the live proxy-audit launcher waits for two remaining data days. No model, threshold or criterion change; no demonstrated forecast or policy improvement.

Public-order publication clarification, 2026-11-13T06:25:39Z: the [integration review](handoffs/20261113_public_orders_integration_review.md) now binds the published prose and confirms its machine review copy matches the data. The claim that the pull signal is already right exceeds a score/disappearance association; the existing front-pull policy result remains negative. The frozen engine supports partial fills that can leave a five-share order resting, so exhaustion on every first fill does not follow mechanically from size. No empirical depletion frequency or equal-risk larger-size benefit is inferred. No imported size, timer, signal or policy; the Nov2 data worker continues.

Recovery builds 8/9 complete, as of 2026-11-13T06:37:37.850608+00:00: full Nov2 build/data pass (288 windows, 17,944 neutral generations, 1,829 sampled actions; 1,823 eligible ten-second targets / six missing marks; all short targets eligible and no neutral censoring). Neutral parity and all KEEP forks reconcile. Receipt copies and all eleven saved file hashes match; independent captured-target reconstruction remains in the final verifier. Nov3 is running and the proxy-audit launcher waits for its data. Forecast and full-policy evaluations remain pending; no frozen or live change.



## 2026-11-13 07:23 UTC — all data, local fits, and accounting failure preserved

All nine full recovery data days completed at 07:02:13.217731 UTC: 2,592 windows,
138,743 neutral generations, 15,432 sampled actions, 15,382 ten-second eligible /
50 missing marks; all short targets eligible, four separate neutral censored
statuses. All six chronological value fits and saved-model prediction checks
completed by 07:02:38.076419 UTC. Local report as of 07:02:52.217695 covers
9,945 eligible / 32 missing test actions. SELECTIVE10 does not beat DIRECT10
at matched counts; its confidence interval crosses zero. See the local review.

All-data reconstruction passed at 07:08:13.800158 UTC on 15,432 captured targets,
125 artifacts (wrapper rc=0, 180 MiB, 23.46 seconds). This operational checkpoint
used temporarily free core8 while the pure driver was held; no worker was
interrupted. The same driver resumed at 07:08:59.659753 UTC, superseding the
hold receipt. X/stress/age0 integration smokes pass. The age500 smoke simulation
finished but settlement correction raised TypeError on its empty direct10 fill
table. Original driver 3592076 terminated at 07:12:56.478932 UTC. Its log and
partial output are preserved by empty_fill_age500_failure.json. No canonical
age500 success receipt exists. A versioned accounting adapter must prove raw
replay parity before a corrected receipt; no model or strategy change.

The separately queued fixed-proxy audit completed at 07:23:08.921632 UTC,
11,691 saved actions including 9,977 test actions across six dates; all short
labels available. Forecast RMSE 5.19342 vs constant 5.19597 c, equal-day MSE
improvement interval [-0.09024,+0.17810] c². Nonnegative predictions on 3,399
test actions sum to +1,480.99 c vs observed -527.27 c. No reliable forecast gain
is established. Audit and runner receipts, all their bound file hashes, and
three mirrored copies match. No live changes; full policy evaluation pending.



## 2026-11-13 07:31 UTC — corrected smoke exact; full recovery replay started

Supplemental source a4c190ec and declaration c38f6acd preserve the entire
scientific freeze and normalize numeric types only for empty fill tables.
Seven control groups passed at 07:28:02.056099 UTC, including the actual failed
empty case and nonempty original parity. The initial replacement launcher used
system Python and failed import before starting work; its log/failure receipt
are preserved and superseded by the project-venv launcher 3159222.

Corrected age500 smoke raw parity passed at 07:31:17.944617 UTC: 18 raw parquet
tables and the decompressed event stream exactly match the failed attempt.
All four policies retain eight windows; DIRECT10 still has zero fills. The
canonical smoke receipt carries correction provenance and supersedes the old
failure in-band. Wrapper rc=0, 1,893 MiB, 116.36 seconds. Mirrored receipts and
all parity/top-level/presence hashes match; corrupted provenance links refuse.

The same driver started full Oct26 primary replay at 07:31:18.208066 UTC on
core8, worker 3178539. Eighteen full scenario-day runs, report and final verifier
remain. Scientific settings and success predicates are unchanged. No model
improvement or live benefit has been demonstrated. See the correction review.



## 2026-11-13 — size/ladder results integrated without changing the freeze

Reviewed the separate report as of 07:22:49 UTC (nine consumed dates, 2,592
windows / 5,184 window-sides; 15,984 untimed first-minute legs retained as
statuses). Its size-per-share improvement is not shown; the tested ladder
loses on all nine dates. Source inspection identifies summed independent rung
allocation without shared trade volume/inventory, fill-record counts versus
the public study's distinct-event repeat counts, and post-hoc removal of young
fills rather than full-path suppression. R410's machine count is 5/3 dates
improving, not the published 5/4. Negative reported readings are preserved;
no corrected historical result is claimed. Read the size integration review.

Own full Oct26 primary recovery replay remains live under driver 3159222,
worker 3178539 on core8. No frozen model, policy, criterion or live change.


User clarification 2026-11-13: larger orders are intended to preserve earned queue priority across partial fills, reducing exhaustion-driven requeueing. Negative size returns do not refute that mechanism. The current five-share/cap-ten model has no training support for a 50-share residual. [The size-priority objective](handoffs/20261113_size_priority_objective.md) separates residual KEEP versus cancel/repost from practical size comparisons under an explicit common exposure budget, with distinct-event retention and risk reporting. The current frozen replay remains unchanged; a synthetic mechanism check is queued behind the other owner's auxiliary worker.



## 2026-11-13 07:46 UTC — user queue-retention mechanism verified

The user clarified that larger resting orders preserve earned priority through
partial fills, avoiding exhaustion-driven requeueing. The current five-share
training population cannot establish the value of a 50-share residual. Recorded
an explicit next comparison of residual KEEP versus cancel/repost, plus practical
size comparison under a common exposure budget that genuinely permits 50 shares.
The current cap-ten frozen experiment remains unchanged.

Synthetic checker as of 07:46:35.686593 UTC: four cases (five/50 shares, M/U),
two taker events each. Under M the small order exhausts and re-enters behind
new depth; the large residual keeps priority and takes the next fill. Under U,
both receive the same total quantity; a false advantage claim refuses. The
public report's exact repeat-fill counter also counts three same-event legs
as three fills, whereas distinct taker identities number one. The mismatch is
proved on fixtures, not measured historically. All tests pass, wrapper rc=0,
125 MiB, 0.44 seconds. Earlier admission refusal preserved; no work ran on a
busy core. Version-two receipt corrects displayed-versus-modeled queue metadata
in-band, with paths/outcomes unchanged and positive/refusal schema controls.

The full Oct26 primary recovery replay remains live on core8, worker 3178539,
under the single replacement driver 3159222. No model, criterion or live change.


Larger-order integration preparation (2026-11-13 08:20 UTC): source18d25ce1 preserves the installed late-fill reservation wrapper while parameterizing quantity/budget, and records first client-known partial-fill decisions plus every neutral generation. Native notification capture retains exhausted orders before the known slot clears. The v1 quantity helper refuses the installed wrapper; v2 composes beneath it instead of dropping reservations. Eight original controls and 23 new installed-stack/ledger/native controls remain queued; syntax only has passed. No historical size labels, new fit or value claim. See `handoffs/20261113_size_priority_objective.md`.

Recovery first full run completed at 2026-11-13T08:08:19.617350+00:00: Oct26/X, four policies each with 288 windows; published receipt reports default parity and recovery/inference reconstruction. `first_full_run_review.json` checks 25 named artifacts, three receipt copies and the correction provenance. One of eighteen scenario-days complete; Oct27 is active. No multi-day portfolio or model-improvement verdict yet.


2026-11-13 08:48 UTC size preparation: original8 quantity controls pass. The corrected native-observation/reservation/ledger/reset groups pass30 cases, but the36-case attempt failed on six new fork source anchors before fork execution. Both source-indentation defects are now corrected and M/L generated engines compile;38 runtime cases wait under3820900 for keep-place chain3771985/core9. All failed sources/logs remain preserved. Strict residual-value labels are implemented, with seven analytic tests unrun. See `handoffs/20261113_size_priority_native_controls.md`. No historical larger-order labels, new fit or performance claim.

Recovery2/18 full scenario-days complete as of2026-11-13T08:44:10.876717+00:00: Oct27/X covers four arms ×288 windows, exact default parity and457 sampled inference reconstructions;25 artifact hashes/three receipt copies/correction links checked in `second_full_run_review.json`. Oct31/X is active. No change to the frozen experiment or live strategy.

At 2026-11-13T09:07:29.651536+00:00, all 22 synthetic residual target/lifecycle/dataset/artifact checks pass, after the 38 native fork controls passed at09:06:38. Saved captures reconstruct every label, empty windows and late notices remain visible, and corrupt identities/economics refuse. Receipts `size_priority_native_controls_v4.json` and `size_priority_dataset_controls.json` bind sources/logs; historical size labels, fits and full-policy performance remain unbuilt. Partial-only actions cannot prevent the initial exhausting sweep. No strategy improvement or live change is implied.

Recovery 3/18 full scenario-days complete as of2026-11-13T09:17:36.987175+00:00: Oct31/X covers four arms x288 windows, exact default parity and300 sampled inference reconstructions. `third_full_run_review.json` verifies25 hashes, three receipt copies and all correction links; Nov1/X is active. Shared size features262c2ab5 are committed, with10 controls queued under4153363 behind the other owner's timing-split chain. The first direct launch was refused before tests because core9 was busy; no test result was produced then. [KEEP-PLACE integration review](handoffs/20261113_keep_place_model_integration_review.md) preserves its negative trigger variants while explaining why repeated-record counts, independent ladders and population differences do not close the maker gaps. No size history/fits or live changes.

At2026-11-13T09:29:00.835805+00:00, size shared-feature10, native-manager6 and saved-feature5 synthetic controls pass. Features use client-known quantities and the same causal market history at training/inference. Native captured/reference requests, fills and window accounting match; all saved features and unchanged targets reconstruct, including empty populations. Corrupted economic/feature values refuse even with a rehashed output file. These are implementation checks, not historical size performance. Full size runner/fits, pre-fill timing coverage and matched-risk replay remain. No control jobs remain pending; frozen recovery Nov1/X continues on core8.

At2026-11-13T09:59:29.996203+00:00, the new assigned-action, native three-way, capture identity, shared re-entry and linked target suites pass (see [size timing checkpoint](handoffs/20261113_size_timing_pipeline.md) for exact overlapping test counts/as-of/source receipts). Native age actions cover an initial exhausting sweep that has no partial-only action; saved KEEP/RESET/PULL values and features reconstruct. This remains synthetic implementation evidence, with no historical size fit or performance claim. Source inspection finds the existing post-retiming `how`/generic `timed` flag is not original websocket provenance; preserve the original taker group/anchor source before new historical capture. Recovery4/18 runs complete: Nov1/X asof09:52:44.045554 covers four arms x288 windows and503 reconstructed inference rows; fourth-run review verifies25 artifact hashes and correction chain. Nov2/X is active. No live changes.

At2026-11-13T10:19:04.246489+00:00, seven original-taker/timing-provenance controls and four chronological size-fit controls pass. The new size pipeline preserves pre-retiming clock sources, counts distinct identified takers, and verifies native/saved fill linkage; five/50-share samples receive separate identities. Pinned static/history/short fits reconstruct saved forecasts on synthetic data and reject chronological/identity/parameter corruption. Read the [updated checkpoint](handoffs/20261113_size_timing_pipeline.md) for source/receipt identities and limits. No historical size training, policy gain or live change is claimed. Recovery4/18 full runs remain complete; Nov2/X is active under3159222.

At2026-11-13T10:44:22.767727+00:00, the native size-model policy, chronological guard benchmark and complete deterministic inference-sampling controls pass; see [policy checkpoint](handoffs/20261113_size_model_policy.md) for exact overlapping counts and preserved failed attempts. Positive estimates retain partial orders on the native path; learned withdrawals share the target's pressure-clear re-entry and keep native reservations. Strict model profile binding refuses quantity/budget extrapolation. These remain synthetic correctness results. Full-policy taker provenance, historical runner/freeze, historical fitting and matched-risk evaluation remain. Recovery5/18 runs complete: Nov2/X asof10:28:15.667677 covers four arms x288 windows and454 reconstructed inference rows; fifth review verifies25 hashes/three receipt copies/correction links. Nov3/X591257 is active under3159222. No live changes.

At 2026-11-13T14:06:29.638543+00:00, the FUTURE-BEST aggregate audit reconstructed all published comparisons on nine consumed dates (1,383,411 reused variant fill records). The minimum WS cell is 657; applying the missing 30-fill rule changes no observed verdict. Main 1s/5s and level 1s missing counts are zero. WS improvements reverse in combined values versus PD and under timing stress; these selected-fill marks are not joint-portfolio P&L. See [review](handoffs/20261113_future_best_model_integration_review.md). Separately, 46 synthetic source/native/depth/training controls pass; historical depth fitting remains unbuilt. Recovery 11/18 full scenario-days verified, Nov 3/stress running, size experiment queued. No live change.

At 2026-11-13T14:42:09.952078+00:00, the complete saved-native action-depth forecast experiment is frozen at 0e246af6 (416 sources, 26 stages; 76 synthetic controls pass). See [frozen handoff](handoffs/20261113_action_depth_forecast_frozen.md). It reconstructs targets from immutable size captures, trains earlier-only static/history depth heads and reports fixed day-weighted prediction metrics; no historical depth fit or economic benefit exists yet. Driver 2900451 waits for final size evidence. Recovery 12/18 full runs verified; first age500 date is active, size 169 tasks remain queued. Existing freezes and live settings unchanged.

At 2026-11-13T14:51:28.012859+00:00, the [SIDE-MOVES integration review](handoffs/20261113_side_moves_model_integration_review.md) binds exact producer source and 72 artifact identities. Five synthetic counterexamples separate observed MOVE/KEPT/RESTED/ahead patterns from cancellation, one-second survival, pre-birth resting and queue depth at posting; historical affected frequencies are unknown. Asymmetric move/retain is a candidate hypothesis, not an identified maker policy. The current sized KEEP/PULL experiment has no explicit immediate new-best move action. Recovery 12/18 complete; size and depth queues/frozen designs unchanged. No historical depth gain or live change.

At 2026-11-13T15:02:39.250143+00:00, the [MOVE-DOWN integration review](handoffs/20261113_move_down_model_integration_review.md) reconstructs all published R520/R521/R522 readings from 65 bound inputs on nine consumed dates. Immediate moved-price entry raises presence but worsens fill marks; MDP repeats entry/pull and loses heavily on young fills. R521 omits its declared count gate, but zero historical cells fail it and no reading changes. WHY-GONE attributes request time rather than effective order ending; exact controls and 137 negative reported durations among 31,744 held-other rows show the distinction. Full corrected historical reasons remain unknown. These are legacy fill marks, not joint-budget policy P&L. Current freezes/queues remain unchanged.

At 2026-11-13T15:09:44.660504+00:00, recovery advances to **13/18** verified scenario-days: Oct 26/age500, four policies x 288 windows, 410 runner-reconstructed inference rows, 25 artifact hashes and three receipt copies with 11 refusal controls. Oct 27/age500 worker 3143408 is active; size/depth drivers remain queued with 169/26 tasks. All scientific/computational freezes intact; no improved-policy verdict. See [recovery progress](handoffs/20261112_model_recovery_progress.md).

At 2026-11-13T15:19:22.055598+00:00, the [SIDE-MOVES posthoc supplement](handoffs/20261113_side_moves_model_integration_review.md) reconstructs prior same-hash proof and high-future-volume refill fractions from 41 bound identities on nine consumed dates. Proof supports some pre-positioned residuals, not a demonstrated majority. Exact-code controls show the separate preceding-second market-volume share has a different denominator and does not identify the transition-causing taker; future-volume-conditioned non-refills do not directly observe cancellation. Current size/depth designs remain unchanged; recovery 13/18 with Oct 27/age500 live.

At 2026-11-13T15:39:36.887969+00:00, the [recovery primary/stress review](handoffs/20261113_recovery_primary_stress_review.md) reconstructs fixed comparisons on six consumed dates and 1,728 windows per policy/scenario. SELECTIVE10 vs chronological guard: X -$252.57 (1,521 common / 207 missing; day interval [-432.23,-72.31], inventory-square +59.56%); stress -$507.70 (1,516 / 212; [-625.04,-398.12], +38.45%). It also loses to DIRECT10. It improves value over the old HISTORY10 but has less entry presence despite fewer learned pulls. Covered value/risk, uncertainty and participation gates all fail. Partial report only; age500/final evidence continue and no candidate is selected.

At 2026-11-13T15:44:12.197950+00:00, recovery advances to **14/18** verified full scenario-days: Oct 27/age500, four policies x 288 windows, 374 runner-reconstructed inference samples, 25 artifact hashes and three receipt copies with 11 refusal controls. Oct 31/age500 worker 3455831 is live. Completed primary/stress results are negative under all covered frozen gates; age500/final reconstruction and queued size/depth studies remain. See [progress](handoffs/20261112_model_recovery_progress.md) and [partial results](handoffs/20261113_recovery_primary_stress_review.md).

At 2026-11-13T16:00:57.453496+00:00, the [native recovery absence diagnostic](handoffs/20261113_recovery_absence_overlap.md) reconstructs all 13,824 policy-windows in twelve completed X/stress runs. SELECTIVE10 has both recovery gates closed during 76.66% / 69.69% of entry no-quote time (1,728 windows per scenario), equivalent to 61.65% / 54.12% of all entry time. Actual accepted lifetimes include cancellation-pending exposure; all windows and generation statuses remain. This is overlap, not avoidable absence or profit from earlier re-entry. Positive/native and known-bad controls pass; 313 named inputs and three receipt mirrors match. Recovery remains 14/18, with Oct 31/age500 active and size/depth waiting. No live change.

At 2026-11-13T16:09:38.900898+00:00, the [corrected maker-study integration review](handoffs/20261113_robust_v2_model_integration_review.md) exactly reconstructs the v2 K1–K7 text and verdicts from 66 bound inputs on nine consumed dates. At >=300 future old-price shares, top-maker same-hash refills are 251/1,004 UP and 351/1,450 DOWN, versus 234/2,808 and 325/3,731 for the field. Exact-code controls show that pre_q < 10 neither proves remaining quantity nor uses lifetime fills; a fully exhausted five-share order qualifies. Nearby common takers do not uniquely identify the transition, and unknown first takers retain a row-sensitive fallback whose frequency is not saved. These are order-event observations, not cancellation labels or joint-budget PnL. Current size/depth designs remain fixed; recovery 14/18 with Oct 31/age500 active.

At 2026-11-13T16:15:55.857203+00:00, recovery advances to **15/18** verified full scenario-days: Oct 31/age500, four policies x 288 windows, 219 runner-reconstructed inference samples, 25 artifact hashes and three receipt copies with 11 refusal controls. Nov 1/age500 worker 3739610 is live under 3159222. Three age500 dates plus final reporting/reconstruction remain; size/depth drivers 1576587/2900451 wait for full integrity evidence. All four source freezes match. The existing negative portfolio result and descriptive queue/re-entry evidence remain distinct; no improved-model or live claim. See [progress](handoffs/20261112_model_recovery_progress.md).

At 2026-11-13T16:49:45.564260+00:00, recovery advances to **16/18** verified full scenario-days: Nov 1/age500, four policies x 288 windows, 387 runner-reconstructed inference samples, 25 artifact hashes and three receipt copies with 11 refusal controls. Nov 2/age500 worker 4049823 is live under 3159222. Two age500 dates plus final reporting/reconstruction remain; size/depth drivers 1576587/2900451 wait for full predecessor integrity. All four source freezes match. Existing negative primary/stress performance is unchanged; no improved-model or live claim. See [progress](handoffs/20261112_model_recovery_progress.md).

At 2026-11-13T17:23:56.660912+00:00, recovery advances to **17/18** verified full scenario-days: Nov 2/age500, four policies x 288 windows, 375 runner-reconstructed inference samples, 25 artifact hashes and three receipt copies with 11 refusal controls. Nov 3/age500 worker 166333 is live under 3159222. One age500 date plus final reporting/reconstruction remain; size/depth drivers 1576587/2900451 wait for full predecessor integrity. All four source freezes match. Existing negative primary/stress performance is unchanged; no improved-model or live claim. See [progress](handoffs/20261112_model_recovery_progress.md).

At 2026-11-13T17:32:09.017067+00:00, the [primary/stress review](handoffs/20261113_recovery_primary_stress_review.md) adds the unchanged original partial receipt’s DEFAULT comparisons (receipt as of 15:39:36 UTC, six consumed dates, 1,728 windows per policy/scenario). SELECTIVE10 gains paired marked value +$2,153.30 in X / +$1,994.99 in stress, on 1,559 / 1,554 common windows (169 / 174 missing either mark), while inventory-square exposure changes -0.36% / +9.66%. DEFAULT entry presence is 89.01% / 88.60%; less presence does not necessarily mean less inventory risk. Original negative guard/DIRECT10 comparisons remain. This reads existing outputs only; no new fit, replay, selection or frozen-artifact mutation.

At 2026-11-13T17:39:41.719097+00:00, the [LEARN-PULL integration audit](handoffs/20261113_learn_pull_model_integration_review.md) reconstructs the published descriptive report exactly (producer as of 16:48:15 UTC; nine consumed dates; 193,153 observations, 78,294 top-five / 114,859 field). It preserves reported next-trade non-refill fractions but does not interpret them as cancellations: exact producer-code counterexamples admit exhausted/no-cancel and residual/cancel worlds with identical observations, and same-signer replacement as STAYED. The frame predicate does not establish best-price or maker residual identity. Next-trade-relative features may follow the action, gap uses future timing, and classifier folds include later dates. R554 numbers are reused, not independently reproduced. Three original mutation controls and artifact/metadata refusals pass; 39 inputs, eight producer sources, three review sources and three receipt copies match. No frozen model/policy change; size/depth remain queued.

At 2026-11-13T17:46:07.922570+00:00, the [MOVE-CASES integration audit](handoffs/20261113_move_cases_model_integration_review.md) reconstructs its original report and post-hoc table exactly (producer as of 16:12:36 UTC, nine consumed dates, 100,719 events / 1,233,693 real segment records / 21,738 simulated segments). Exact source controls show overlapping event attribution can count the same physical fills twice; saved rows lack event/fill/order/signer IDs needed for historical deduplication or maker-level hedge attribution. Missing future endpoint coverage can also receive a trend label; historical affected counts are unknown. Side offsets remain event-weighted five-second marks, not verified portfolio P&L. The first audit-wrapper failure occurred before declaration/table evaluation and is preserved in the corrected v2 declaration. All source/input hashes and three receipt copies match; no frozen model or policy change.

At 2026-11-13T17:57:20.071955+00:00, recovery reaches **18/18** verified full scenario-days: Nov 3/age500, four policies × 288 windows, 311 runner-reconstructed inference samples, 25 artifact hashes, three receipt copies and 11 refusal controls. Full portfolio report worker 466916 is live under recovery driver 3159222; final evidence reconstruction follows. Size/depth drivers 1576587/2900451 remain waiting for full predecessor integrity. All four source freezes match. Existing negative primary/stress results remain; no improved-model claim. See [progress](handoffs/20261112_model_recovery_progress.md).

Recovery full portfolio report as of **2026-11-13T18:01:17.599349+00:00** is published; final verifier 506024 is running. All three improvement gates are false. On six consumed dates and 1,728 windows per policy/scenario, SELECTIVE10 loses to guard and DIRECT10 in X, stress and age500, with negative day intervals and higher all-window inventory-square exposure. Age500 versus guard: -$53.85 [-$102.13, -$10.01], 1,659 common / 69 missing windows, +246.64% inventory-square exposure; versus DIRECT10: -$30.55 [-$60.16, -$5.02], 1,669 / 59, +286.30%. Fewer learned pulls still coincide with lower presence than old HISTORY10 in every scenario. X/stress values exactly match the earlier partial receipt. [Full review](handoffs/20261113_recovery_complete_review.md) distinguishes report publication from pending final verification. Size/depth declarations unchanged; no promotion or live claim.

Recovery final verification passed at **2026-11-13T18:18:37.057835+00:00** with `objective_pass=false`: 876 named hashes, three receipt copies and accounting links match; 13 build records and 22 replay records (four smoke / 18 full), 7,113 saved inference samples reconstructed. [Complete review](handoffs/20261113_recovery_complete_review.md) preserves failure in every value/risk and participation scenario. The size driver started at 18:18:56 UTC. Its q5/q50 DEFAULT runs and captures each cover four Oct23 windows and pass native reconstruction; q5/q50 capture has 34/43 eligible paired actions. All 12/24/12/24 named artifact hashes, fast-execution provenance and receipt copies match. [Size progress](handoffs/20261113_size_experiment_progress.md) records 4/169 stages as of 18:22:10 UTC; the first full q5 DEFAULT reference run is active; no economic selection from smokes. Goal active through remaining size/depth evidence; no live changes.

Size experiment first full q5 DEFAULT reference completed at **2026-11-13T18:32:06.399938+00:00**: Oct23, 288 windows, 26,808 generations and 16,555 native fill records, with 19 missing marked windows retained. All 12 named hashes, exact artifact coverage, three copies and fast-execution provenance match; the runner reconstructs policy events and original trade provenance. DEFAULT has zero forecast scores/learned pulls, so this is not predictor validation. [Size progress](handoffs/20261113_size_experiment_progress.md) records 5/169 stages; full q5 capture worker 787752 is live under 1576587. No size advantage or improved-model claim; depth remains queued and the goal active.


Size experiment first full q5 capture completed at **2026-11-13T19:06:37.270602+00:00**: Oct23, 288 windows, 26,808 neutral generations and 2,995 paired actions. Exact neutral requests/fills/windows/generation economics match the independent reference; 2,980 targets are training-eligible and 15 missing continuation marks remain explicit (all short targets eligible). The published stage reconstructs targets, features and original trade provenance; review checks all 24 named hashes, exact coverage, three copies and fast-execution provenance. [Size progress](handoffs/20261113_size_experiment_progress.md) records 6/169 stages and receipt SHA `dcfb1b2e7e4874598b3d38bb54f4883963672a51166cb424a9f0de0551b37895`. Full q50 DEFAULT worker 1098260 is live under 1576587; depth remains queued. This one-day construction check establishes no size or model advantage; the goal remains active.


Size experiment first full q50 DEFAULT reference completed at **2026-11-13T19:15:55.564626+00:00**: Oct23, 288 windows, 16,864 generations, 22,861 native fill records and two missing marked windows retained. The stage reconstructs all policy events and original trade provenance; review checks all 12 named hashes, exact coverage, three copies and fast-execution provenance. DEFAULT has no forecast scores or learned pulls but retains 12,725 native cancellation requests; this is not fitted-model validation or an isolated queue-value result. [Size progress](handoffs/20261113_size_experiment_progress.md) records 7/169 stages and receipt SHA `82963848e5bb113c0075fdd739caea32fda936771f2aaab8cb13b197f9655274`. Full q50 capture worker 1185906 is live under 1576587; depth remains queued. No size/model advantage is claimed and the goal remains active.


Size experiment first full q50 capture completed at **2026-11-13T19:42:16.216885+00:00**: Oct23, 288 windows, 16,864 neutral generations and 2,151 paired actions. Exact native requests/fills/windows/generation economics match the independent reference. There are 2,142 training-eligible targets and nine explicit missing continuation marks; all short targets are eligible. The stage reconstructs labels, features, metadata and original fill provenance; the review checks all 24 artifact hashes, exact coverage, three copies and fast-execution provenance. [Size progress](handoffs/20261113_size_experiment_progress.md) records 8/169 stages and receipt SHA `5298fae30d8dd6afb2367394d0070b164b594fc3a66c2f5412c7d95a78e6352f`. Both first-day profile captures are verified but their action populations differ; no causal size/queue benefit or model gain is inferred. Oct24/q5 DEFAULT worker 1419992 is live under 1576587; depth remains queued and the goal active.


Size Oct24/q5 DEFAULT reference completed at **2026-11-13T19:51:48.130995+00:00**: 288 windows, 23,187 generations, 15,215 fill records and 22 missing marked windows retained. Its policy/trade-provenance checks pass; all 12 artifacts, exact coverage, three receipt copies and fast-execution provenance were verified. [Size progress](handoffs/20261113_size_experiment_progress.md) records receipt SHA `8306113b624449db0b7e5bcf614b22299c827074f4ba9f37234b25176d843c64` and 9/169 completed stages. Oct24/q5 capture worker 1507410 is active under 1576587; depth remains queued. No model or size advantage claimed; goal active.

Size Oct24/q5 capture completed at **2026-11-13T20:23:57.288179+00:00**: 288 windows, 23,187 neutral generations and 2,709 paired actions. Exact native requests/fills/windows/generation economics match the independent reference; 2,698 training-eligible targets and 11 missing continuation marks remain explicit, with all short targets eligible. Saved labels, features, metadata and original fill provenance reconstruct. Review at 2026-11-13T20:24:16.622115+00:00 checks all 24 artifact hashes, exact coverage, three receipt copies and frozen fast-execution provenance. [Size progress](handoffs/20261113_size_experiment_progress.md) records receipt SHA `cf2dac0c32fc84c9738128530d76b5057d0945ad6bdc83778fb138a65ead1fdc` and 10/169 completed stages. Oct24/q50 DEFAULT worker 1799173 is active under 1576587; depth remains queued. This is construction evidence, with no size/model improvement established; goal active.

Size Oct24/q50 DEFAULT reference completed at **2026-11-13T20:33:01.076606+00:00**: 288 windows, 14,336 generations, 21,205 fill records and one missing marked window. Policy events and original trade provenance reconstruct; review at 2026-11-13T20:33:13.917199+00:00 verifies all 12 artifact hashes, exact coverage, three receipt copies and frozen fast-execution provenance. DEFAULT has zero model scores/learned pulls and retains 10,537 native cancellation requests. [Size progress](handoffs/20261113_size_experiment_progress.md) records SHA `2a14edc520a258e150443a366e57c0313d929fe53f59cd1d2f1dcb826f7a3b9f` and 11/169 completed stages. Q50 capture worker 1877076 is active under 1576587; depth remains queued. No one-day size or model improvement is inferred; goal active.

Size Oct24/q50 capture completed at **2026-11-13T20:57:18.351444+00:00**: 288 windows, 14,336 neutral generations and 1,927 paired actions. Its native requests/fills/windows/generation economics exactly match the independent reference. The training ledger retains 1,925 eligible targets and two missing continuation marks; all short targets are eligible. Saved labels, features, metadata and original fill provenance reconstruct. Review at 2026-11-13T20:58:07.411944+00:00 verifies all 24 artifact hashes, exact coverage, three receipt copies and frozen fast-execution provenance. [Size progress](handoffs/20261113_size_experiment_progress.md) records SHA `68b9889508dafce31987882964a949bce57f0e8c2c79a8d14e7a79a842934fe1` and 12/169 completed stages. Both sizes now have verified construction on Oct23/24, with distinct action populations and no economic or forecast improvement established. Oct25/q5 DEFAULT worker 2099872 is active under 1576587; depth remains queued and the goal active.

Size Oct25/q5 DEFAULT reference completed at **2026-11-13T21:06:31.745207+00:00**: 288 windows, 22,068 generations, 13,471 fill records and 22 missing marked windows. Policy events and original trade provenance reconstruct; review at 2026-11-13T21:07:28.827713+00:00 checks all 12 artifact hashes, exact coverage, three receipt copies and frozen fast-execution provenance. DEFAULT has zero model scores/learned pulls and retains 14,490 native cancellations. [Size progress](handoffs/20261113_size_experiment_progress.md) records SHA `26d66dcf46385fa22c0f9aa2e2bcc402ead15676514ddf39fcf4bed0a7eb52ba` and 13/169 completed stages. Oct25/q5 capture worker 2185392 is active under 1576587; depth remains queued. No size/model improvement established; goal active.

Size Oct25/q5 capture completed at **2026-11-13T21:37:50.397635+00:00**: 288 windows, 22,068 neutral generations and 2,638 paired actions. Native requests/fills/windows/generation economics exactly match the independent reference. The training ledger retains 2,630 eligible targets and eight missing continuation marks; all short targets are eligible. Saved labels, features, metadata and original fill provenance reconstruct. Review at 2026-11-13T21:38:29.705013+00:00 checks all 24 artifact hashes, exact coverage, three receipt copies and frozen fast-execution provenance. [Size progress](handoffs/20261113_size_experiment_progress.md) records SHA `443cf0f622d40d04f544d64c8b66306aa34d0e444a2886eb8f48c4cdba677724` and 14/169 completed stages. Oct25/q50 DEFAULT worker 2469564 is active under 1576587; depth remains queued. No size/model improvement established; goal active.

Size Oct25/q50 DEFAULT reference completed at **2026-11-13T21:46:39.420688+00:00**: 288 windows, 14,328 generations, 19,151 fill records and three missing marked windows. Policy events and original trade provenance reconstruct; review at 2026-11-13T21:46:49.906409+00:00 checks all 12 artifact hashes, exact coverage, three receipt copies and frozen fast-execution provenance. DEFAULT has no model scores/learned pulls and retains 10,803 native cancellation requests. [Size progress](handoffs/20261113_size_experiment_progress.md) records SHA `b938627e56f50427c9d873b288d7355668250dc7aade28c6bf5cb6b5c7dad312` and 15/169 completed stages. Oct25/q50 capture worker 2547342 is active under 1576587; depth remains queued. No size/model improvement established; goal active.



**2026-11-13T22:13:37.689857+00:00 — Oct25/q50 capture verified; size 16/169.** Receipt as of 2026-11-13T22:11:07.612584+00:00 (SHA `34c7c84a65e5348f2c8a50803ba59be2dbf245fac176ac283e12eb8e4991228e`) retains 288 windows, 1,926 sampled actions, 1,922 eligible withdrawal targets and four missing continuation marks; all short targets eligible. Exact neutral parity covers 14,328 generations, 19,151 fill records and 25,131 requests, with three missing marked windows. All 24 artifact hashes/coverage, three receipt copies and frozen fast provenance checked. The feature KEEP/RESET status has one additional eligible row (`20261025:3763401:default:18`); its PULL path has three missing-mark legs, and the training join correctly retains withdrawal ineligibility. This saved-evidence review is not another numerical replay or a model/size performance result. Both profiles now have verified construction on three consumed dates; Oct26/q5 reference worker 2770179 is active under driver 1576587. Depth driver 2900451 remains waiting. Full comparisons and improvement evidence remain pending. See `handoffs/20261113_size_experiment_progress.md`.


**2026-11-13T22:21:42.846786+00:00 — Oct26/q5 reference verified; size 17/169.** Receipt as of 2026-11-13T22:21:08.892373+00:00 (SHA `0dd58b8fbb05a3f589216662103f765c1d26eed8f7d63d023d040dd1992e9749`) retains 288 windows, 28,107 generations, 16,840 fill records and 11 missing marked windows. Statuses: 23,610 accepted/no-cancel and 4,497 post-only refused. Policy events and original provenance reconstruct against 818,939 source trade legs; DEFAULT has no model scores, learned pulls or guard decisions and retains 19,187 native cancellation requests. All 12 artifact hashes/coverage, three receipt copies and frozen computation provenance checked. This saved-evidence review is not another numerical replay or a model/size performance result. Capture worker 2858592 is active under size driver 1576587; depth 2900451 waits. Remaining datasets, fits and sequential comparisons remain pending. See `handoffs/20261113_size_experiment_progress.md`.


**2026-11-13T22:58:40.578523+00:00 — Oct26/q5 capture verified; size 18/169.** Receipt as of 2026-11-13T22:57:52.254541+00:00 (SHA `d5acb244dfc2cde38dce80058fe41a560b177047603732c165fb0073ae38491d`) retains 288 windows and 3,096 sampled actions: 3,080 eligible withdrawal targets and 16 missing continuation marks. Short targets retain 3,095 eligible actions and one missing mark; training statuses retain 15 withdrawal-only missing marks and one with both targets missing. Exact neutral parity covers 28,107 generations, 16,840 fill records and 47,294 requests, with 11 missing marked windows. Labels/features/original fill provenance reconstruct against 818,939 source trade legs. All 24 artifact hashes/coverage, three receipt copies and frozen fast provenance checked. This saved-evidence review is not another numerical replay or a model/size performance result. Oct26/q50 reference worker 3188647 is active under size driver 1576587; depth 2900451 waits. Remaining datasets, fits and sequential comparisons remain pending. See `handoffs/20261113_size_experiment_progress.md`.


**2026-11-13T23:08:11.465151+00:00 — Oct26/q50 reference verified; size 19/169.** Receipt as of 2026-11-13T23:07:21.228460+00:00 (SHA `81c7c9720dfa53f7932226e3766e2777b06969e1d366f68fd83984bbd8affabc`) retains 288 windows, 17,930 generations, 22,718 fill records and two missing marked windows. Statuses: 16,023 accepted/no-cancel and 1,907 post-only refused. Policy events and original provenance reconstruct against 818,939 source trade legs; DEFAULT has no model scores, learned pulls or guard decisions and retains 14,010 native cancellation requests. All 12 artifact hashes/coverage, three receipt copies and frozen computation provenance checked. This saved-evidence review is not another numerical replay or a model/size performance result. Capture worker 3275815 is active under size driver 1576587; depth 2900451 waits. Remaining datasets, fits and sequential comparisons remain pending. See `handoffs/20261113_size_experiment_progress.md`.


**2026-11-13T23:34:44.662483+00:00 — Oct26/q50 capture verified; size 20/169.** Receipt as of 2026-11-13T23:34:32.558755+00:00 (SHA `7ed79e0564caf1ca4287996ba6a437a17f3ef3115973815aabaa4e9caaeeb22d`) retains 288 windows and 2,225 sampled actions: 2,212 eligible withdrawal targets and 13 missing continuation marks; all short targets eligible. The training join retains all statuses. Exact neutral parity covers 17,930 generations, 22,718 fill records and 31,940 requests, with two missing marked windows. Labels/features/original fill provenance reconstruct against 818,939 source trade legs. All 24 artifact hashes/coverage, three receipt copies and frozen fast provenance checked. This saved-evidence review is not another numerical replay or a model/size performance result. Both profiles now have verified reference/capture construction on four consumed dates. Oct27/q5 reference worker 3519770 is active under size driver 1576587; depth 2900451 waits. Remaining datasets, fits and sequential comparisons remain pending. See `handoffs/20261113_size_experiment_progress.md`.
<!-- /MODEL_UPGRADE_LOCAL_20261112 -->
