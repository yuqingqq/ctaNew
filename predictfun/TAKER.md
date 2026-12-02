# Taker strategy: the chase line

Current state of P-2026-005's taker strategy, as of 2026-12-02 02:16Z. The dated history is in the registers
([FINDINGS.md](FINDINGS.md), [HANDOFF.md](HANDOFF.md), [STATUS.yml](STATUS.yml)); this page points into them. The maker
strategy is on [MAKER.md](MAKER.md). **Rules, plans and held-out days of one line never carry over to the other.**

## What it does

When Binance USD-M BTCUSDT futures move sharply, Predict's Up/Down quotes lag behind. The chase line buys the side the move
favours while the move is under way, and sells it back by taking at the first second of Binance calm once the shares can be
sold. Predict settles a match about 1.9 s after it, so the shares are sellable only from then.

| Part | Name | Meaning |
|---|---|---|
| Entry | `MOVE_top10` | the `MOVE` model scores each Binance tick: predicted Predict move minus the cost of taking. It acts in the top 10% of the training days' scores. |
| Book and price | `AB_s3` | priced on the conservative book (the snapshot after the match, not before), with the order's limit a fixed distance through the best |
| Exit | `TAKE_C1000` | take at the first 1,000 ms Binance calm after the settlement notice |

Thresholds, margins, the model and its hash are model info and live only in pmmmrust (USER 2026-11-28).

## State now

**Stage 4 has run three times on 11-29. Runs 1 and 2 sent 66 BUYs: 2 filled, both lost, net −0.52 USDT. Run 3 is running on
build `99309f8`.** Research has read run 1; run 2 has only research's spot check so far.

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Time (UTC) | 01:14:28 → about 02:39:06 (1.4 h) | 05:57:20 → 07:02:41 (1.1 h) | from 07:03:06; ends at 200 BUYs, or at 19:03 by the 12-hour cap |
| Build | `f608e51`, research's go | `ae9ba8c`: the orders lane kept open, a timed read beside each create, a shorter path from decision to POST | `99309f8`: as `ae9ba8c`, plus rows written on their own thread, the clock read off the loop, faster MARKET signing |
| Ended by | the feed-silence stop: Predict silent 5.9 s (the venue's pause) | Tokyo (SIGTERM), at a moment with nothing open or held, to restart on the faster build at the USER's ask | running at Tokyo's last commit (`b6bad05`, 07:04:57Z) |
| Decision points; acts | 81,791; 20 (14.2 an hour) | 55,627 readable; 46 (42 an hour) | |
| BUYs | 20, all `NotAccepted(NoMarketMatch)` | 46: 44 `NotAccepted(NoMarketMatch)`, 2 filled and sold | |
| Send → accepted, median (true range) | 140 ms (86–163) | 109 ms (78–132) | |
| Send → HTTP answer, median | 185 ms | 157 ms | |
| Tick receipt → POST, median | 0.19 ms | 0.20 ms | |
| Net | 0 | −0.522 USDT | |
| Tokyo's receipt; data | `d489282`; `0c0b144`, `pilot1/` | `b6bad05`; `4fa16d6`, `pilot2/` | `b6bad05` (the start) |
| Research | read (`d82d21c`) | spot check only | |

- **Common to the three runs:**
  - the live wallet, with `pfmm live` (the maker) not running. Run 3 started at 201.81 USDT, run 2's −0.52 below the first two starts;
  - the frozen `move_model.json`;
  - the USER's caps, at research's proposal: 200 BUYs or 12 hours; 2–3 USDT a BUY; one BUY in flight; at most 2 positions; stop at a 20 USDT net loss (shares held to settlement count at 0);
  - the stops: an unexpected venue answer, an order left resting, 5 s of feed silence, a clock bound over 1 ms.
- **Receipts:** Tokyo's are appended to pmmmrust `docs/receipts/20261128_tokyo_chase_live_pilot_request/tokyo/README.md` (starts `84b6e44`, `5479eae`, `b6bad05`). The data is on `origin/data/tokyo-chase-stage1-20261128`.

**Run 2's two fills** (Tokyo's record; both Down):

| | Fill 1 (06:02:42Z) | Fill 2 (06:18:27Z) |
|---|---|---|
| BUY | 5 shares at 33c, limit 40c | 9 shares at 23c, limit 24c |
| Send → accepted; accepted → match | 193 ms; 151 ms | 101 ms; 168 ms |
| Match → settlement notice | 3.21 s | 2.13 s |
| SELL | 4.9 shares at 27c, decided 0.85 s after the notice | 8.82 shares at 22c, 0.30 s after |
| SELL send → accepted | 31.6 ms | 31.8 ms |
| Net | −0.353 USDT | −0.168 USDT |

A BUY pays its fee in shares (0.1 and 0.18 here), so fewer shares are sold than bought.

**Research's spot check of run 2** (11-29, scratch code on the raw record; FINDINGS `STAGE4_RUN2_REPORTED_20261129_CLAUDE`):
- the files' hashes match Tokyo's `MANIFEST.sha256`;
- Tokyo's counts, net, delays and tick → POST reproduce from `probe.jsonl`. Its p10 / p90 of 59 / 278 ms are median-unbiased quantiles;
- the 46 act rows of `decisions.csv.gz` are the 46 BUYs' trigger ticks;
- the venue-minus-Tokyo clock offset is bounded at −22.5 to +31.6 ms, by the latency budget's rule (the same code gives run 1's bound). So the true median send → acceptance is 78–132 ms.

**What run 2 shows so far:**
- **Acceptance was faster than in run 1, still slower than the probe's.** Median 109 against 140 ms, mean 135 against 227; the big-move probe's were 71 and 94.5.
  - Run 1's read priced the line at +$28 over 7 days at run 1's delays, and +$210 at the probe's.
  - The price at run 2's delays is part of the read.
- **10 of 46 delays were past 173 ms** (12 past 160 ms). In run 1's read the per-delay price turned negative between 160 and 173 ms; 6 of run 1's 20 delays were past it.
- **The line acted 42 times an hour,** three times run 1's 14.2 and the forward days' ~16. This is open: the decisions check will show whether research's model acts on the same rows.
- **Our side is not where the time goes.** Tick receipt → POST took 0.2 ms in both runs. The BUY then waits about 110 ms for acceptance and the venue's 150 ms delay.
  - Run 3's build cuts tick → decision over all decision points (median 205 → 92 µs on a 10-minute shadow) and a MARKET BUY's build and signature (144 → 36 µs).
- **Lost at run 2's stop:** the probe has no SIGTERM handler. So there is no summary, the timed reads beside each create (kept for the end) are gone, and the gzip files have no trailer (the decision rows are readable to 07:02:17Z). Reads beside real creates are still unmeasured.

**Run 1, research's read** (pmmmrust `d82d21c`, FINDINGS `STAGE4_RUN1_READ_20261129_CLAUDE`):
1. **No BUY matched, because Predict's price moved past the limit before the venue's match.** Shares were within the limit for all 20 BUYs at the decision, 10 at the acceptance, and none at the match attempt (acceptance + 150 ms). The side moved the way the line bet in all 20, a median +11.0c by the match attempt.
2. **The 5.9 s silence was the venue's.**
3. **Every live decision reproduces** with research's frozen model (81,791 rows), and the 20 acts are the BUYs sent.
4. **At run 1's acceptance delays** the line prices +$28 over the 7 forward days (3/7 days, 4.6% of actions filled), against +$210 at the big-move probe's.

**Next:**
1. **Research's read of run 2:** the stage-4 check below.
   - `chase_pilot_read.py` holds run 1's receipt numbers and requires no fill. It also reads gzip strictly, so run 2 needs a v2.
2. **Research's check of build `99309f8`.** Tokyo's replay of `shadow2h/` gives `f608e51`'s rows on all 243,422. Research's check needs a recording from the new build, such as run 3's `decisions.csv.gz`.
   - Research's read of the code diff from `88988da`: the decision code (`crates/pf-engine`) is unchanged. `chase_line.rs` changes only how rows are written; the rest is the order path (`probe/`, `pf-exec`, `pf-venue`).
3. **Run 3 ended** (Tokyo `103bad5`): 12 h on `99309f8`, 145 BUYs, 5 filled and sold, net +0.458 USDT. Research's read is owed.
4. **Tokyo's intake-load test** (the USER's item c; request pmmmrust `365dc50`): is Predict's order intake slow at moves because everyone reacts at once?
   - Part 1 (Tokyo `103bad5`, 273 orders): at a given move the delay rises with other takers' orders in the same market. In moves ≥ $3.5 / 100 ms it goes 98 → 135 → 206 ms across thirds by taker count (partial +0.39). Tokyo's reading: load from others' reactions.
   - Part 2 (Tokyo `f27f772`, 5,557 non-filling probes; research's read `INTAKE_PART2_READ_20261130_CLAUDE`): the delay rises only after the onset. It is 26–27 ms up to a $3.5+ onset and 44–49 ms in its first 50 ms (125 ms at $15+), back to baseline by 150–200 ms.
   - Our matchable chase BUYs take 85–155 ms at every delay after the onset, the probes 35–64: orders that can match pay extra.
   - **The order-form test** (Tokyo `c08f4ba` / `0feda64`; research's read `ORDER_FORM_READ_20261130_CLAUDE`): the form is not the delay.
     - At every $3.5 move the pilot's MARKET BUY was accepted in 50 ms and filled 35%. At the line's picks: 109–141 ms and 3.4%.
     - The line picks the crowded moves: 17–24 other takers around its sends against 7.
     - LIMIT is not faster; it fills more at the probe's moves.
     - Tokyo proposed an A-or-C pilot at the line's moves. Research's response (pmmmrust `f69bff3`): not recommended now. The USER decides, and research checks any build by replay first.
   - If only the crowd's reaction slows the intake, an order sent ahead of a move gets the quiet 27 ms.
5. **Liquidations (item b), recorded from 11-30 02:24Z** (`data_collectors/liquidation_recorder.py`, `a9e90d8c9`; FINDINGS `LIQUIDATION_SOURCES_20261130_CLAUDE`).
   - No free source holds Binance liquidations for past days. tardis, or another vendor, is the only route there.
   - Public feeds arrive 1 s or more after the fill (Binance 1.0 s, OKX 1.2–1.9 s). A liquidation can label the sweep after a fire, but cannot trigger an order sent before the move, ours or the top taker's.
   - Binance liquidations fill 50–300 ms after each whole-second mark-price update (91% of 126 BTC / ETH). The moves after its ahead fires are not on that clock: 26.2% start in the window, against 26.6% after nearby moments (`LIQUIDATION_CLOCK_20261130_CLAUDE`, NOT_CLOCKED). Anticipating liquidations does not explain groups 1–2.
   - The direct label test on 12-01..12-05 stays as a low-prior confirmation: do the sweeps after its ahead fires carry a liquidation more often than other sweeps?
8. **Predict's top taker stopped trading on 11-18 about 21Z** (no match records since). The Polymarket line is private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/`.
7. **Ask Predict whether any account or order type skips the 150 ms hold** (`HOLD_VISIBILITY_20261130_CLAUDE`). Held taker orders are not in the feed, so the top taker's acceptance is inferred from the hold. Without the hold it would be a fast reactor (about +10 ms after the move), not an anticipator.
6. **Cross-venue flow, recorded from 11-30 10:02Z** (`data_collectors/xflow_recorder.py`, `ec238471e`; the USER's go): Binance BTCUSDC perp, COIN-M BTCUSD_PERP, Deribit BTC options trades, and Hyperliquid BTC trades with both addresses.
   - Added from 13:20Z (`3067657bd`): Binance spot BTCUSDT / BTCFDUSD / BTCUSDC, Upbit and Bithumb KRW-BTC, Aster BTCUSDT perp and Lighter BTC perp.
   - The test at its fires, on complete recorded days: does any of these move first, does one Hyperliquid address trade with its fires (one actor across venues), and do option trades precede the sweep (a delta hedge)?

## Latency budget

From Tokyo's records (FINDINGS `LATENCY_BUDGET_20261129_CLAUDE`; medians). The delays are defined in [STRATEGIES.md](STRATEGIES.md#execution-terms).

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

- **The small hops:** the network (a read: 12–14 ms there and back) and our own decide-to-send (under 1 ms).
- **The big, variable hop:** Predict's order intake, which slows at Binance moves, exactly when the line trades. SELLs, sent about 2 s after their BUY's match once the shares settle, are fast in every run: 40 ms (quiet), 37 and 48 ms (after a move) round trip.
- **What fills depend on:** send → acceptance. The line breaks even at about 160–173 ms, and the pilot's true send → acceptance was 86–163 ms.
- **Tokyo's timed shadow** (11-29; FINDINGS `TIMED_READS_20261129_CLAUDE`): at the line's moves a plain read took 9.6 ms (warm 9.8). So the order's 115–185 ms at moves is Predict's order intake. The kept-open build `88988da` passes research's gate.
- **Stage 4's run 2** (build `ae9ba8c`, which carries `88988da`; Tokyo's figures with research's spot check, not yet in the budget script's table):
  - BUY send → HTTP answer 157 ms; send → accepted 109 ms (true 78–132); accepted → HTTP answer 41 ms; tick receipt → POST 0.20 ms (medians);
  - the two SELLs accepted 31.6 and 31.8 ms after sending;
  - match → settlement notice 3.21 and 2.13 s.
- **Reads beside real creates are still unmeasured:** run 2's timed reads were lost at its stop (SIGTERM). Run 3 records them if it ends on its caps or stops.
- **Is the intake slow because everyone reacts at once?** That is the USER's reading; it fits but is not shown. Requested from Tokyo on 11-29 (pmmmrust `365dc50`):
  - Part 1 relates each order's delay to the Binance move, Predict's book activity and other takers' arrivals;
  - Part 2 maps the delay from 500 ms before to 500 ms after a move with non-filling probes.

## The frozen candidate

- **Frozen:** at `cf00d4fea` before any forward read (cited in the registers as `a50692dfc`, the pre-rewrite hash). Builder:
  `reviews/take_reprice_20261125/chase_forward.py`. Eight cells were in the forward race; the PASS rule applies to the
  primary cell only.
- **Receipts:** v1–v5. The four later ones are procedure-only and were all written before any outcome. v5 is `7e09bfff5`
  (cited as `9588f318f`). The receipts are model info, kept in pmmmrust:
  - v5: under `docs/receipts/20261128_tokyo_chase_live_pilot_request/research/reference/`;
  - all five: `docs/ctanew_freezes/predictfun/chase_forward_1120_1126/`.
- **Live export:** pmmmrust `9cc9321` (stage 2): the MOVE trees as JSON, its evaluator and fixtures.
- **Days:**
  - The candidate's models and cell came from this line's four consumed days (receipt v1).
  - The forward block 2026-11-20..26 was untouched by this line until its read on 11-27. It is now consumed.
  - On 11-27 the maker line read 11-19..23 at 09:05Z, before this freeze at 13:36Z, and 11-24..26 after it. Each read is
    recorded in that line's history.
  - A new test needs later untouched days: at least 5 complete UTC days.

## Evidence so far

| Date | Step | Result | Register (FINDINGS / HANDOFF marker) |
|---|---|---|---|
| 11-27 | Forward test, replay timing | PASS: +$738 over 7 days, 7/7 days > 0, Sharpe 2.67; null 95th percentile −$2,037 | `CHASE_FORWARD_20261127_CLAUDE` (`1be062869`) |
| 11-28 | Extra order latency | +36 ms: +$265; +50 ms: +$208 (7/7 each) | `CHASE_FORWARD_LATENCY_20261128_CLAUDE` (`718e624de`) |
| 11-28 | Tokyo's taker timing (pmmmrust `f3b3db4`) | after-move BUYs accepted 86 ms after sending (median; the replay 22) | `TOKYO_TAKER_CHECK_20261128_CLAUDE` (`0e018b1bc`) |
| 11-28 | Re-priced on the measured execution | +$190, 7/7 days, Sharpe 1.29 | `CHASE_FORWARD_TOKYO_20261128_CLAUDE` (`c704b159d`) |
| 11-28 | Move size | the line enters after a median $7.0 move in 100 ms. The first probe timed move onsets ($0.4), so a big-move probe was requested (pmmmrust `21ae192`) | `TOKYO_BIGMOVE_REQUEST_20261128_CLAUDE` (`a94d69bce`) |
| 11-28 | Big-move answer (pmmmrust `2d53b0b`) | accepted 71.2 ms after sending (median); R1 +$210 (7/7); +$134 to +$146 when matched on the burst after the send | `TOKYO_BIGMOVE_CHECK_20261128_CLAUDE` (`099e0e313`) |
| 11-28 | Pilot request, four stages (pmmmrust `8cd543e`) | signed orders only after research's go and the USER's | `TOKYO_LIVE_PILOT_REQUEST_20261128_CLAUDE` (`0a24d7fa1`) |
| 11-28 | Stage 2 export, stage 2b (pmmmrust `9cc9321`, `ffc2101`) | the port's decision points match research's | `LIVE_EXPORT_…`, `STAGE2B_20261128_CLAUDE` (`e47c49003`, `e1be465fd`) |
| 11-28 | Decision delay | stage 2b's "look-ahead" withdrawn: the late trades arrive with a late tick frame | `DECISION_DELAY_20261128_CLAUDE` (`1a925cd81`) |
| 11-28 | Live rule (USER): decide on what's received | R1 +$184 / R5 +$124 (7/7 each) | `AT_FRAME_20261128_CLAUDE` (`940b28c01`) |
| 11-28 | Port fixes replayed (pmmmrust `ba5aae4`; research `e1b80f2`) | at D, the port equals research's rows exactly. The line that trades (the frame line) keeps 27 of 28 moves (stress R1 +$164) | `REPLAY_FIXES_20261128_CLAUDE` (`9205f4cb3`) |
| 11-28 | The USER's stage-4 terms (pmmmrust `3d13206`) | any date; the live wallet; the USER sets the caps | `PILOT_TERMS_20261128_CLAUDE` (`d96d11044`) |
| 11-28 | Stage 3, a 2-hour live shadow (pmmmrust `3d9756a`) | research's GO (pmmmrust `14b25bf`): G1–G5 hold, R1 +$189 / R5 +$127 on the live delays (7/7) | `STAGE3_GATE_20261128_CLAUDE` (`050be3208`) |
| 11-29 | Stage 4 started (pmmmrust `84b6e44`) | the USER's go and caps | the 2026-11-29 blocks in HANDOFF |
| 11-29 | Stage 4's first run (pmmmrust `d489282`) | stopped after 1.4 h by the feed-silence stop. 20 BUYs, all `NotAccepted(NoMarketMatch)` at the 150 ms delay; no fill | `STAGE4_RUN1_REPORTED_20261129_CLAUDE` |
| 11-29 | Research's read of the first run (pmmmrust `d82d21c`) | the price moved past the limit before the match (20/20 the bet's way); the venue's silence; the decisions reproduce; at this run's delays +$28 (3/7) | `STAGE4_RUN1_READ_20261129_CLAUDE` |
| 11-29 | Tokyo's timed-read shadow (pmmmrust `32b103f`; research `18f4073`) | a plain read at the line's moves takes 9.6 ms, so the order's time at moves is Predict's intake; build `88988da` passes the gate | `TIMED_READS_20261129_CLAUDE` |
| 11-29 | Stage 4's second run (pmmmrust `5479eae`, `b6bad05`; data `4fa16d6`) | build `ae9ba8c`. 46 BUYs: 44 `NotAccepted(NoMarketMatch)`, 2 filled and sold, net −0.52 USDT; accepted a median 109 ms after sending. Stopped by Tokyo to restart on a faster build. Research's spot check: Tokyo's numbers reproduce | `STAGE4_RUN2_REPORTED_20261129_CLAUDE` |
| 11-29 | Stage 4's third run started (pmmmrust `b6bad05`) | build `99309f8` (`995a2e9`, `99309f8`: our side's path cut; Tokyo's replay gives the same rows). Running | the same block |

**Readings.** Each prices the frozen line on the forward days with measured Predict acceptance delays.
- **R1** uses the 20 big-move delays, the same for every action.
- **R5** uses all 30 delays, matched on the Binance burst in the 200 ms after the send.

Definitions: `chase_forward_bigmove.py`. The two pricings bracket the measured execution.

**Two decision rules.**
- **The frame line** is what trades: it decides at each tick frame's receipt plus compute.
- **The D line** is research's comparator: it decides at D = max(t + 3.5 ms, receipt + 2 ms).

They differ when the frame line decides on a provisional frame, an intermediate state of a millisecond.

## Pilot stages

| Stage | What | Status |
|---|---|---|
| 1 | Tokyo records an hour through the port, no orders | done 11-28 (data `origin/data/tokyo-chase-stage1-20261128`) |
| 2, 2b | research's export; research's pipeline on Tokyo's hour against the port | done (pmmmrust `9cc9321`, `ffc2101`) |
| Port fixes | research's Predict path; decide at the frame | done (pmmmrust `3efb306`; checked `e1b80f2`) |
| 3 | 2-hour live shadow, no orders | done 11-28 16:00–18:00Z; GO `14b25bf` |
| 4 | signed pilot, small size | run 1 (`f608e51`) stopped 11-29 at about 02:39Z on the feed-silence stop: 20 BUYs, none matched. Run 2 (`ae9ba8c`) stopped by Tokyo at 07:02Z: 46 BUYs, 2 filled, net −0.52 USDT. **Run 3 (`99309f8`) running** since 07:03Z |
| 4 check | research's read of each run | run 1 done 11-29 (pmmmrust `d82d21c`); run 2 spot check only, the read pending; run 3 when its record lands |

**The stage-4 check:**
- the decisions against research's pipeline (`chase_tokyo_shadow.py`: convert, run, check);
- the fills against the replay's fill rule;
- the exit timing and value per share;
- the line re-priced on the pilot's acceptance delays;
- the frame line's added moves, reported apart.

## Rules for this line

- **Decide on what has been received** (USER 2026-11-28). Live decides at the tick frame's receipt plus compute, on the
  data received by then. Price that rule; never ask the port to wait for data.
- **Any date** (USER 2026-11-28). The December 1–5 block belongs to the maker line's event-pressure study and never applied here.
- **The live wallet, with `pfmm live` stopped** while the pilot trades (USER 2026-11-28). **The USER sets the caps** at the
  start.
- **Orders:**
  - signed orders need research's go and then the USER's;
  - the Tokyo session sends them;
  - nothing is sent from this server.
- **Latency is Tokyo's.** Price on Tokyo's measured clocks, never on this host's (~72 ms to both venues).
- **Model info goes to pmmmrust only.** That covers thresholds, margins, model JSON and hash, and receipts.

## How we got here: closed taker directions

Don't re-explore these without a new reason.

| Dates | Direction | Verdict | FINDINGS marker |
|---|---|---|---|
| 11-10..24 | Takes seen from the maker line's studies | descriptive. About a quarter of the top makers' edge is their own taking (B12d), on the thin side of a lopsided Predict book that has started to move (B12e). Pure takers lost $427,378 over 10-24..27 (`reviews/maker_trace_20261122/CONCLUSION.md`) | HANDOFF 2026-11-11 B12d / B12e; the 11-23 TAKE-LOGIC blocks |
| 11-25 | Signal take; take + maker exit | positive in replay. Under the venue's 150 ms taker speed bump, the venue-matched comparison loses (`c3ee8b5f1`) | `TAKE_EXIT_VENUE_20261125_CLAUDE`, `TAKE_SIGNAL_…`, `SIGNAL_TAKE_REPLAY_…`, `TAKE_EXIT_*` |
| 11-25 | Re-pricing and stream triggers | the winners' rule makes entries positive, but we win too few races and the exit leaks; stream triggers don't pay | `TAKE_REPRICE_20261125_CLAUDE`, `TAKE_STREAM_20261125_CLAUDE` |
| 11-25..26 | The winning takers' signal | Binance futures order-book dynamics in a quiet market; their orders are accepted ~16 ms before the Binance move, sent ~40 ms before it with a quiet intake (corrected 11-30, `FIRE_CLOCK_CORRECTION_20261130_CLAUDE`). Public data doesn't reproduce it. Taking at the public score's top 1% loses (−1.12 c/sh at 1 s) | `WINNERS_SUMMARY_20261126_CLAUDE`, `TIMELINE_…`, `SCORE_REPLAY_20261126_CLAUDE` |
| 11-26 | A model trained on the take's own outcome | finds no paying takes; it memorises (in-sample top 1% +0.99c, unseen day −0.04c) | `TAKE_MODEL_20261126_CLAUDE`, `…_INSAMPLE`, `…_WHY` |
| 11-26 | Exits for those takes | no exit rescues the entry | `EXIT_OPTIONS_20261126_CLAUDE` |
| 11-27 | Cheap-side edge | withdrawn: it was the 'complete'-market selection. On all markets, cheap sides lose | `CHEAP_SIDE_ALL_20261127_CLAUDE` |
| 11-27 | Regimes; drift + time left as a fair value | no regime makes taking pay; Predict already prices the drift | `REGIME_TAKES_20261127_CLAUDE`, `DRIFT_VALUE_20261127_CLAUDE` |
| 11-27 | Chasing every move | every move loses. The model's top deciles pay on the conservative book, which became the forward candidate | `CHASE_TAKES_20261127_CLAUDE`, `FILL_AWARE_20261127_CLAUDE` |
| 11-27 | Exits for the chase | selling back after 1 s had the best Sharpe in 6 of 8 cells. Maker exits don't beat taking at the same calm. The freeze made taking at the first 1 s calm (`TAKE_C1000`) the primary exit | `SHARPE_EXITS_…`, `EXIT_MAKER*_…`, `EXIT_FIXED_READING_20261127_CLAUDE` |
| 11-29 | Anticipating the top taker's ahead fires (its groups 1–2) by forecasting the flow: large-order sequences, the next 150 ms of net flow | SEPARATES_ONLY. The sweep after its fires is not the next child of a visible series: on a series' schedule 0.1% of the time. Natural flow holds such series at 91% of moments. The sequences add +1.4 points to our top 1% (declared bar +3). The 150 ms flow forecasts at Spearman 0.12 | `AGGRESSOR_SEQUENCE_20261129_CLAUDE` |
| 11-30 | Anticipating its ahead fires from liquidations: the mark-price clock they fill on | NOT_CLOCKED. Liquidations fill 50–300 ms after Binance's whole-second mark update; the moves after its fires start there 26.2% of the time, nearby moves 26.6% (uniform 25%). A liquidation is public only ~1 s after the fill | `LIQUIDATION_CLOCK_20261130_CLAUDE` |
| 11-30 | Triggering on the first print of a Binance sweep | NOT_FASTER at a usable precision: a print that eats half the far level is right 52% of the time but only 4 ms ahead of the move. 90–96% of the top taker's fires have no such print near their send. The corrected times are not on the mark clock | `SWEEP_START_20261130_CLAUDE` |
| 11-30 | Liquidations as the driver of the moves it catches | Not supported (exploratory, one quiet partial day): BTC liquidations were small (0.03 BTC sweeps), in 0.46% of big onsets, and followed by reversion (−$3 at 10 s against +$2.5 for matched sweeps). The label test on 12-01..12-05 stays | `LIQUIDATION_IMPACT_20261130_CLAUDE` |
| 11-30 | The order's form as the fix for the slow intake | No: every MARKET form took 50–55 ms at ordinary $3.5 moves, and LIMIT answers as fast. The pilots' 109–141 ms goes with the line's crowded picks (17–24 other takers around its sends against 7) | `ORDER_FORM_READ_20261130_CLAUDE` |
| 11-30 | Polymarket line | Private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/` | `PM_TAKERS_20261130_CLAUDE` |
| 12-01 | Polymarket line | Private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/` | `PM_TOP_TAKERS_20261201_CLAUDE` |
| 12-01 | Polymarket line | Private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/` | `FILL_CALIBRATION_20261201_CLAUDE` |
| 12-01 | Polymarket line | Private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/` | `PM_CAPTURE_FEATURES_20261201_CLAUDE` |
| 12-01 | Polymarket line | Private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/` | `PM_CAPTURE_TEST_20261201_CLAUDE` |
| 12-01 | Polymarket line | Private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/` | `PM_CAPTURE_LATENCY_20261201_CLAUDE` |
| 12-02 | Polymarket line | Private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/` | `PM_CAPTURE_SHADOW_PARITY_20261202_CLAUDE` |
| 12-02 | Polymarket line | Private, in pmmmrust `docs/ctanew_private/predictfun/polymarket/` | `PM_CAPTURE_EXIT_20261202_CLAUDE` |

## Where things are

- **Code and results:** `reviews/take_reprice_20261125/`. This line's ten study folders are listed in
  [reviews/INDEX.md](reviews/INDEX.md) (Taker). The chase line's scripts:
  - `chase_*.py` for the line itself;
  - `tokyo_*_check.py` for the checks on Tokyo's answers;
  - `chase_tokyo_shadow.py`, the pilot gate (commands in HANDOFF `SHADOW_GATE_20261128_CLAUDE`).

  Outputs that carry model values stay untracked (see `.gitignore`).
- **Registers:** FINDINGS blocks `TAKE_SIGNAL_20261125_CLAUDE` through `PM_CAPTURE_EXIT_20261202_CLAUDE`, plus this line's
  HANDOFF blocks and its `*_claude` STATUS keys from 11-25 on.
  - Blocks written before 2026-11-28 cite pre-rewrite hashes; map them with `commit_map_20261128.tsv`, then
    `commit_map_20261128_public.tsv`.
- **pmmmrust** (branch `feature/pfmm-passive-urgency-100`):
  - `docs/receipts/20261128_tokyo_taker_timing_request/`
  - `docs/receipts/20261128_tokyo_bigmove_acceptance_request/`
  - `docs/receipts/20261128_tokyo_chase_live_pilot_request/` (the request; `research/` with the export and the stage-2b and
    stage-3 answers; `tokyo/`)
  - `docs/receipts/20261128_tokyo_chase_port_fixes_request/`

  The data branches are `origin/data/tokyo-taker-timing-20261128`, `origin/data/tokyo-bigmove-acceptance-20261128` and
  `origin/data/tokyo-chase-stage1-20261128`, which also holds the replay-fixes, stage-3 and timed-shadow data and stage 4's
  runs (`pilot1/`, `pilot2/`).

## Limits

- **Before the pilot:** three Tokyo hours of port evidence (stage 1 and the 2-hour shadow) and one 7-day forward block.
- **Unpriced moves:** the frame line's extra moves are not in the price. Pooled churn is 8 of 64; the stress puts R1 at +$166.
- **Replays, not live:** every dollar figure above is a replay on the forward days with measured delays. Stage 4's runs 1 and 2
  are the live measurements so far: 66 BUYs, 2 fills, both lost (net −0.52 USDT). At run 1's acceptance delays the replay
  fills 4.6% of actions; run 2's have not been priced yet.
