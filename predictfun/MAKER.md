# Maker strategy: the passive ladder

Current state of P-2026-005's maker strategy, as of 2026-11-29 03:18Z. The dated history is in the registers and, since
11-25, mainly in each study's own `reviews/<study>/report.md`; this page points into them. The taker strategy is on
[TAKER.md](TAKER.md). **Rules, plans and held-out days of one line never carry over to the other.**

## What it does

The maker posts passive (post-only) BUY orders on both outcome tokens of each 5-minute market. In Up-equivalent terms that
is a bid and an ask. It earns the spread when both sides fill and manages the inventory that one-sided fills leave. Makers
pay no fee, and the 150 ms taker speed bump does not apply to post-only orders. The risk is adverse selection: a fill tends
to come just before the price moves through it.

| Generation | What decides | Status |
|---|---|---|
| The guarded ladder, `pm_ladder_v1`..`v3` (frozen 11-06/07) | rungs per side behind the touch. A guard model's value per side sets a pull line and a size line. v3 adds an opening inventory cap, guarded reduce-only quotes and an earlier stop | v3's continuous-basis build is the installed live build; it last traded 11-08/09 |
| Passive urgency (research 11-25..28) | detailed below the table | research's candidate; Tokyo shadows only |

**Passive urgency, in detail:**
- **Posting:** on a fixed grid, after a quiet spell and an opposite-side Binance pressure onset.
- **Pressure guard:** pulls the threatened side.
- **Inventory allowance:** decides when a distant order is released to reprice toward closing the inventory.
- **Admission:** budgeted by the exit capacity.
- **Window end:** a taper to reduce-only; all exits are passive.
- **Variants:**
  - the *near-open* one tightens inventory when BTC is near its opening price;
  - the *event* one also cancels on Binance updates between grid ticks.

Rule values (sizes, caps, guard thresholds, fitted lookups) are model info and live only in pmmmrust.

## State now

- **Not trading.** `pfmm live` is not running: it was stopped for the taker pilot, whose first run ended 11-29 at about
  02:39Z (TAKER.md). Restarting it is the USER's call.
- **Installed live build:**
  - strategy `pm_ladder_v3_basis_v1`;
  - tag `pfmm-ladder-v3-basis-tokyo-1` (pmmmrust `3c724fe`);
  - config `~/pfmm/pfmm.tokyo.toml` on the Tokyo host.

  The later shadows left it untouched.
- **Live record:** trading P&L without rebates. The review calls it "not a profitability result". Sources: pmmmrust
  `docs/PREDICT_TOKYO_LIVE_REVIEW_20261109.md` (branch `origin/tokyo-live-review-20261109`), and HANDOFF 2026-11-08
  "Tokyo-5 same-window diagnostic".

| Run | Build | Span (UTC) | Complete windows | P&L |
|---|---|---|---:|---:|
| tokyo-5 | `pfmm-ladder-v3-tokyo-5` | 11-07 17:40 → 11-08 02:25 | 105 | −$7.01 |
| tokyo-6 | `pfmm-ladder-v3-tokyo-6` | 11-08 03:27 → 14:14 | 122 | +$14.59 |
| basis-tokyo-1 | `pfmm-ladder-v3-basis-tokyo-1` | 11-08 14:15 → 11-09 09:04 (the recorded prefix) | 218 | −$51.92 |

  The realized loss to date is −52.90 USDC of the 150 USDC total-loss budget.
- **Research's candidate:** `passive_urgency_near50_v1` (pmmmrust `59dff40`), selected 11-27 for forward evaluation
  (`reviews/urgency_near_selected_20261127`).
  - **Its five-day holdout on 11-19..23 did not pass** (`reviews/near_holdout_nov19_23_20261127`).
  - No decision is recorded after that. It is still the control in the later studies and the December candidate.
- **Shadow builds on Tokyo:** no tag and zero signed orders.
  - The builds are `passive_urgency_100_v1` (`8bb75f6`, 11-26), `passive_urgency_near50_v1` (`59dff40`, 11-27) and
    `passive_urgency_near50_event_v1` (`09dc472`, 11-27).
  - A shadow runs with trading off. It simulates no fills and exercises no live-only rule, such as the book-silence hold.
- **Latest research (11-28):**
  - Rejected: a one-tick intake limit and a Binance-only best-level alert.
  - An alert confirmed by Predict's own book passed the development screen on 11-24..26 (`reviews/local_book_confirm_20261128`).
    It was designed after the Binance-only alert failed on those same days, so it is a candidate for untouched days, not
    a result.

## Next

1. **December 1–5, the forward block.** It is unread; the first read is 2026-12-06 02:00 UTC, conditional on coverage.
   Two tests share it:
   - **the near rule's forward replay** (`reviews/urgency_near_selected_20261127`). The new-date input adapter must first
     reproduce the historical inputs on a consumed day;
   - **the paired event-vs-grid pressure-cancel comparison** (`reviews/event_pressure_dec01_05_20261127`: `run.sh` from its
     frozen revision, after the preflight).

   `reviews/event_pressure_nov24_26_20261127/protocol.md` says "The user removed the December wait". The block's status
   needs the USER's word.
2. **Research's open reviews of Tokyo's answers.** All requests are answered; nothing waits on Tokyo.
   - **near50 shadow** (pmmmrust `2ccb9d1`; data `origin/data/tokyo-near50-shadow-20261127`): no review found.
   - **book-silence replay** (`3b941b6`): no review found.
   - **event-pressure pair** (`bc37303`; data `origin/data/tokyo-event-pressure-pair-20261127`): Tokyo asks research to
     check the port against the frozen rule (ctaNew `413544c5a`, cited there as `d5742e7c`). Not done.
   - **urgency100 shadow** (`86d70cd`, `3ddf6de`): question 1, the research fill model on these windows, is unanswered.
3. **The near rule after its failed holdout:** keep, change or drop it. The USER's call.
4. **A funded maker pilot** comes only after a successful forward replay and a matching shadow, and needs the USER's separate
   authorization (`reviews/urgency_near_selected_20261127/report.md`).

## Rules for this line

- **Days.**
  - **Consumed:** 10-23..27, 10-31, 11-01..03, 11-07 and 11-08 (the replay days). Also 11-14..18, 11-19..23 and 11-24..26,
    all read 11-27.
  - **Never read by this line:** 11-04..06 and 11-09..13, the pm_ladder forward blocks. Those forward checks never ran.
    Their raw was deleted on 12-11 except 11-12 and 11-13 (11-11 partial): HANDOFF `PF_RAW_DELETED_20261211_CLAUDE`.
  - **Reserved:** December 1–5, for this line's forward tests. Any other read of those days (for example a taker pilot
    running then) is recorded in this line's history.
  - **Sealed:** 10-28..30 (raw deleted unread on 12-11).
- **Live** runs only from Tokyo, by the Tokyo session, with the USER's go.
  - The total-loss budget (150 USDC across runs and days) and the operator NetCap are live-only.
  - `pfmm live` stays stopped while the taker pilot trades on the shared wallet.
- **Replays over-credit fills.**
  - On the same 11-08 windows, live filled 36–46% of the replay's shares.
  - About 85% of the replay's +1 s profit was on orders under 100 ms old or cancel-pending, which live never gets
    (HANDOFF 2026-11-09 09:50Z and 10:19Z).
  - The engine also over-credits exits against the 11-08 wallet (`reviews/tokyo_execution_comparison_20261126`).

  Read every replay P&L with these in mind.
- **The checklist:** FINDINGS `## 1. Checklist for every replay result` (C1–C24) applies to every result.
  - C1–C5, C7, C11 and C13–C17 are passive-replay rules.
  - Per C11, "v3" in many studies means the lane J-v3, not the frozen `pm_ladder_v3`.
- **Model info goes to pmmmrust only:** receipts, guard models, `params.json`, thresholds, fitted lookups.

## The research so far

| Dates | Phase | Outcome | Where |
|---|---|---|---|
| 11-01..05 | D1 transfer; engine reviews | every result before the fixed engines ("round i") is VOID (USER, 11-05) | HANDOFF 2026-11-05 17:20Z |
| 11-06..07 | pm_ladder v1–v3 frozen | 79–83% of v3's 1 s replay profit is on orders under 100 ms old; the forward checks never ran | freeze receipts (pmmmrust); FINDINGS § 3 |
| 11-07..10 | Tokyo live | the live record above; live fills 36–46% of the replay's shares | HANDOFF 2026-11-08, 11-09 |
| 11-08..11 | optimization loops; soft pull | none promoted. Soft pull merged (pmmmrust `0c3b115`), never deployed | `handoffs/20261109_*`, `handoffs/20261111_*` |
| 11-10..12 | B12–B21 batches | the top makers' edge is Predict-local, earned within 250 ms, not queue place. Our back-of-queue fills lose ~1.7 c/sh in every regime | `handoffs/2026111[0-2]_b*.md` |
| 11-12..14 | keep/pull and fill-value models; guard mechanics | they work as models and fail as policies. The top 5 makers earn +0.42 c/sh; our ladder −0.28 to −0.35 | FINDINGS § 3 |
| 11-14..16 | STOP-EV family; the 11-16 scorecard | no policy is profitable after the pipeline fixes. The scorecard is the common accounting | STRATEGIES.md § Maker |
| 11-16..19 | joint flow/price; queue place; settlement timing | the gates failed. Queue place alone does not make fills pay. The simulator is ready for consumed-day runs | HANDOFF 2026-11-16..19 |
| 11-19..21 | prediction-pipeline rounds (R0–R4E, the r2d bundle) | validity passes; prediction and controller fail. USER stop, 11-21: "more data can't solve our issues now" | `reviews/automatic/20261120_r2d_bundled_round/` |
| 11-21..22 | default-post ladder; pressure and queue guards | the Binance pressure guard selects better on consumed days; every arm still loses | HANDOFF 2026-11-21..22 |
| 11-22..24 | the top makers' traces | the top 10 makers made +$35,586 over 10-24..27. Our completed round trips lose 1.8–2.1 c/sh where theirs earn. Their logic can't be identified without maker-attributed order lifecycles (closed 11-23) | `reviews/maker_trace_20261122/CONCLUSION.md` |
| 11-24..25 | Maker 3 comparisons; inventory rules | inventory urgency adopted (reprice exits only when over the allowance); most inventory variants rejected | `reviews/maker3_*`, `reviews/inventory_*` |
| 11-25..27 | passive urgency: replication, size, the near-open curve | positive on each replay date; the middle size; the near-open curve selected. The 11-19..23 holdout did not pass | `reviews/urgency_*`, `reviews/near_holdout_nov19_23_20261127` |
| 11-27..28 | event-driven pressure cancels; book alerts | event cancels improve on 13 of 14 archive dates (+$1,426 paired); the absolute screen fails on 11-14..18 and 11-24..26. The Binance-only alert is rejected; the Predict-confirmed alert passes the development screen | `reviews/event_pressure_*`, `reviews/book_alert_replay_20261128`, `reviews/local_book_confirm_20261128` |

## Closed maker directions

Don't re-explore these without a new reason:
- **Engines:** results from before the fixed engines (VOID).
- **Guard and pull designs:**
  - the guard as a trigger; pull-everything as the skeleton;
  - a per-order keep/cancel value (ORDER-HARM);
  - rest by default and pull on a signal (B21, FRONT-PULL);
  - held layers, stickier pulls, bigger orders.
- **Model policies:** STOP-EV policies, ARRIVAL_EV, SOFT_JOINT, R3, R4E. Speed or front-queue assumptions don't rescue them.
- **Top makers' logic:** it can't be identified from the same data.
- **Inventory rules:**
  - active (IOC) inventory reduction; exits above cost;
  - the BTC-distance and projected-leftover budgets; unwind shapes;
  - a depth-depletion guard; keeping distant quotes;
  - earlier adding limits; tighter late inventory (taper, veto, a soft cap);
  - a one-tick intake limit.
- **Alerts:** the Binance-only best-level alert.

## Where things are

- **Studies:** `reviews/<study>/`, all listed by date in [reviews/INDEX.md](reviews/INDEX.md). Since 11-25 this line records
  its studies mainly in each study's `report.md` and `protocol.md`, not in the registers. The families:
  - `urgency_*`, `inventory_*`, `maker3_*`;
  - `event_pressure_*`, `near_holdout_nov19_23_20261127`;
  - `book_alert_replay_20261128`, `local_book_confirm_20261128`, `pressure_market_sharpe_20261128`,
    `cancel_loss_clock_20261128`;
  - `tokyo_*_20261126`.
- **Registers:** in FINDINGS, mostly this line's blocks lie below the taker's, from `INVENTORY_EXIT_ATTRIBUTION_20261125_CODEX`
  down; the standing sections §§ 1–4 are at the end. HANDOFF is the same, below the taker blocks.
- **Dated reports:** `handoffs/` (11-09 on), listed in [handoffs/INDEX.md](handoffs/INDEX.md). `handoffs/20261125_mm_profitability_decision.md` stops on 11-26 and is superseded:
  its preferred size and its "November block reserved" no longer hold.
- **pmmmrust:**
  - **Code:** branch `feature/pfmm-passive-urgency-100` (with `feature/pfmm-urgency-near50`). Profiles:
    `config/predict/pfmm.passive_urgency_*_v1.example.toml`. The doc `docs/PREDICT_PASSIVE_URGENCY_100.md` describes the
    first profile only.
  - **Requests and answers,** under `docs/receipts/`:
    - `20261126_urgency100_shadow_review/`
    - `20261126_tokyo_trade_clock_request/`
    - `20261126_tokyo_forward_trade_clock_request/`
    - `20261127_tokyo_near_inventory_shadow_request/`
    - `20261127_tokyo_book_silence_replay_request/`
    - `20261127_tokyo_event_pressure_shadow_request/`
  - **Live docs:** the runbook `docs/PREDICT_TOKYO_RUNBOOK.md` (last changed 11-09) and the plan `docs/PREDICT_FUN_PLAN.md`
    (11-11) predate the urgency work.
  - **Freeze receipts:** `docs/ctanew_freezes/predictfun/` (pm_ladder v1–v3, forward_20261104_08).
  - **Data:**
    - `origin/data/tokyo-live-20261109`
    - `origin/data/tokyo-urgency100-shadow-20261126`
    - `origin/data/tokyo-near50-shadow-20261127`
    - `origin/data/tokyo-event-pressure-pair-20261127`
    - `origin/data/tokyo-forward-trade-clock-20261126`
- **Old hashes:** studies and receipts written before 11-28 cite pre-rewrite ctaNew hashes. Map them with
  `commit_map_20261128.tsv`, then `commit_map_20261128_public.tsv`.

## Known gaps in this line's docs

- The near rule's failed holdout has no recorded decision, and the December block's status is unclear (see Next).
- The port doc describes only the first urgency profile; the near-open and event variants exist only as code and receipts.
- The live runbook and plan in pmmmrust predate the urgency work.
- Since 11-25 this line's studies are not registered in FINDINGS, HANDOFF or STATUS. Its `report.md` files are the record.
