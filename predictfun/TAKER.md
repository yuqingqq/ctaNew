# Taker strategy: the chase line

Current state of P-2026-005's taker strategy, as of 2026-11-29 05:26Z. The dated history is in the registers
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

**Stage 4's first run stopped after 1.4 hours with no fill.**
- **Receipts:** Tokyo's start receipt is pmmmrust `84b6e44`, and its run receipt is `d489282`. Both are appended to
  `docs/receipts/20261128_tokyo_chase_live_pilot_request/tokyo/README.md`.
- **Data:** `0c0b144` on `origin/data/tokyo-chase-stage1-20261128`, folder `pilot1/`.

Tokyo's figures are not yet checked by research:

| | |
|---|---|
| Run | 2026-11-29 01:14:28Z → about 02:39:06Z, ended by the feed-silence stop: Predict was silent 5.9 s while Binance and the wallet socket stayed up. The stop ran as specified: no open orders, no positions |
| Build | `f608e51`, the build of research's go, with the frozen `move_model.json` |
| Wallet | the live wallet, with `pfmm live` (the maker) not running. The balance is unchanged |
| Caps (the USER's, at research's proposal) | 200 BUYs or 12 hours; 2–3 USDT a BUY; one BUY in flight; at most 2 positions; stop at a 20 USDT net loss (shares held to settlement count at 0) |
| Stops | an unexpected venue answer, an order left resting, 5 s of feed silence, a clock bound over 1 ms |
| Line | 81,791 decision points and 20 actions (14.2 an hour). From tick receipt to decision: median 0.20 ms |
| Orders | 20 MARKET BUYs at the line's limit, 11 Down and 9 Up. The venue accepted each one a median 140 ms after sending (range 54–1,064 ms); then every one ended `NotAccepted(NoMarketMatch)` at the venue's 150 ms delay |
| Result | no fill, no position, net 0 |

**Research's read** (11-29; pmmmrust `d82d21c`, FINDINGS `STAGE4_RUN1_READ_20261129_CLAUDE`):
1. **No BUY matched, because Predict's price moved past the limit before the venue's match.**
   - Shares were within the limit for all 20 BUYs at the decision, 10 at the venue's acceptance, and none at the match attempt (acceptance + 150 ms).
   - The side moved the way the line bet in all 20, a median +11.0c by the match attempt.
   - Nothing needs fixing in how the orders are sent.
2. **The silence was the venue's.** This server's collector has no book frame stamped inside Tokyo's 5.9 s silence.
3. **Every live decision reproduces** with research's frozen model (81,791 rows), and the 20 acts are the BUYs sent.
4. **The price at this run's acceptance delays:** +$28 over the 7 forward days (3/7 days), with 4.6% of actions filled.
   The mean acceptance was 227 ms, against the big-move probe's 94 ms, where the line priced +$210.
   Break-even falls between 160 and 173 ms of acceptance; 6 of this run's 20 delays were past it. At moves like the big-move probe's, this run was accepted later (median 140 against 71 ms), which is open with Tokyo.

**Next:** the USER decides whether to run again (Tokyo's kept-open build `88988da` passes research's gate), and whether to keep the 5 s feed-silence stop.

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
- **Next:** the USER decides whether to run with orders on `88988da` (reads beside real creates, and the intake's time at moves across hours).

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
| 4 | signed pilot, small size | **first run stopped** 11-29 at about 02:39Z (feed-silence stop): 20 BUYs, none matched |
| 4 check | research's read of the first run | done 11-29 (pmmmrust `d82d21c`) |
| 4, again | a new run | the USER's call |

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
| 11-25..26 | The winning takers' signal | Binance futures order-book dynamics in a quiet market; their orders reach Predict ~49 ms before the Binance move. Public data doesn't reproduce it. Taking at the public score's top 1% loses (−1.12 c/sh at 1 s) | `WINNERS_SUMMARY_20261126_CLAUDE`, `TIMELINE_…`, `SCORE_REPLAY_20261126_CLAUDE` |
| 11-26 | A model trained on the take's own outcome | finds no paying takes; it memorises (in-sample top 1% +0.99c, unseen day −0.04c) | `TAKE_MODEL_20261126_CLAUDE`, `…_INSAMPLE`, `…_WHY` |
| 11-26 | Exits for those takes | no exit rescues the entry | `EXIT_OPTIONS_20261126_CLAUDE` |
| 11-27 | Cheap-side edge | withdrawn: it was the 'complete'-market selection. On all markets, cheap sides lose | `CHEAP_SIDE_ALL_20261127_CLAUDE` |
| 11-27 | Regimes; drift + time left as a fair value | no regime makes taking pay; Predict already prices the drift | `REGIME_TAKES_20261127_CLAUDE`, `DRIFT_VALUE_20261127_CLAUDE` |
| 11-27 | Chasing every move | every move loses. The model's top deciles pay on the conservative book, which became the forward candidate | `CHASE_TAKES_20261127_CLAUDE`, `FILL_AWARE_20261127_CLAUDE` |
| 11-27 | Exits for the chase | selling back after 1 s had the best Sharpe in 6 of 8 cells. Maker exits don't beat taking at the same calm. The freeze made taking at the first 1 s calm (`TAKE_C1000`) the primary exit | `SHARPE_EXITS_…`, `EXIT_MAKER*_…`, `EXIT_FIXED_READING_20261127_CLAUDE` |

## Where things are

- **Code and results:** `reviews/take_reprice_20261125/`. This line's ten study folders are listed in
  [reviews/INDEX.md](reviews/INDEX.md) (Taker). The chase line's scripts:
  - `chase_*.py` for the line itself;
  - `tokyo_*_check.py` for the checks on Tokyo's answers;
  - `chase_tokyo_shadow.py`, the pilot gate (commands in HANDOFF `SHADOW_GATE_20261128_CLAUDE`).

  Outputs that carry model values stay untracked (see `.gitignore`).
- **Registers:** FINDINGS blocks `TAKE_SIGNAL_20261125_CLAUDE` through `STAGE3_GATE_20261128_CLAUDE`, plus this line's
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
  `origin/data/tokyo-chase-stage1-20261128`, which also holds the replay-fixes and stage-3 data.

## Limits

- **Before the pilot:** three Tokyo hours of port evidence (stage 1 and the 2-hour shadow) and one 7-day forward block.
- **Unpriced moves:** the frame line's extra moves are not in the price. Pooled churn is 8 of 64; the stress puts R1 at +$166.
- **Replays, not live:** every dollar figure above is a replay on the forward days with measured delays. Stage 4's first run is
  the first live measurement: 20 BUYs and no fill. At its acceptance delays the replay fills 4.6% of actions.
