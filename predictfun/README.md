# P-2026-005: Predict.fun BTC 5-minute markets (research)

Research for two strategies on Predict.fun's BTC Up/Down 5-minute markets. This repo holds the research: code, analyses,
results. The execution port, the live runs and all model info live in the private
repo pmmmrust: freeze receipts, fitted models and live thresholds. Orders are sent only from the Tokyo host, by the
Tokyo session, after research's go and the USER's go. Nothing is ever sent from this server.

## The two strategies

**Read the page of the line you work on.** One line's rules, held-out days and plans never carry over to the other.
For example, the December 1–5 block is the maker study's; the taker pilot runs on any date.

| | Maker | Taker (the chase line) |
|---|---|---|
| What it does | posts a passive ladder of quotes on both sides, earns the spread, and pulls quotes when the book turns against them | buys the side a Binance futures move favours while the move is under way, before Predict reprices; sells it back at the first 1 s of Binance calm |
| State page | [MAKER.md](MAKER.md) | [TAKER.md](TAKER.md) |
| State, 2026-11-29 | not trading: `pfmm live` is not running, stopped for the taker pilot (it last traded 11-08/09). Research's candidate is the near-open passive-urgency rule, shadow only; its 11-19..23 holdout did not pass. The December 1–5 forward block is unread | **stage 4's third run is running** (11-29 from 07:03Z, build `99309f8`). Runs 1 and 2 sent 66 BUYs: 2 filled, both lost (net −0.52 USDT); the other 64 ended unmatched at the venue's 150 ms delay. Research's read of run 1: the price moved past the limit before the venue's match, and at that run's acceptance speed the line expects about zero (+$28 over the 7 forward days, against +$210 at the probe's speed). Run 2's read is pending. Anticipating the top taker's ahead fires from the public flow is closed (11-29, `AGGRESSOR_SEQUENCE`). Tokyo is asked whether Predict's intake slows at moves because everyone reacts at once (pmmmrust `365dc50`). Anticipating them from liquidations is closed too (11-30, `LIQUIDATION_CLOCK`); the recorder runs on for a direct label test |
| Live engine (pmmmrust) | `pfmm live`: installed build `pm_ladder_v3_basis_v1` (tag `pfmm-ladder-v3-basis-tokyo-1`). The urgency profiles are shadow-only, on `feature/pfmm-passive-urgency-100` | `pfmm probe --chase-model`: run 3 on build `99309f8` (runs 1–2: `f608e51`, `ae9ba8c`) |
| Research code | `research/` (the shared pipeline), `reviews/<study>/` | `reviews/take_reprice_20261125/` |
| Names and metrics | [STRATEGIES.md § Maker](STRATEGIES.md#maker-strategies-the-2026-11-16-scorecard) | [STRATEGIES.md § Taker](STRATEGIES.md#taker-strategies-the-chase-line) |
| Freeze receipts (pmmmrust `docs/ctanew_freezes/predictfun/`) | `pm_ladder_v1`..`v3`, `forward_20261104_08` | `take_exit_floor_v1`, `chase_forward_1120_1126` (v1–v5) |

## Where things are

| Path | Holds | Notes |
|---|---|---|
| `MAKER.md`, `TAKER.md` | each line's current state, rules, evidence and next step | start here; updated at each milestone |
| `FINDINGS.md` | the register of results, newest first. Its standing sections are at the end: `## 1. Checklist for every replay result`, `## 2. Data and code pitfalls`, `## 3. Findings`, `## 4. Only live can answer` | read the checklist before quoting any number; add a block with every result |
| `HANDOFF.md` | the dated hand-off log, newest first, both lines | done / next / watch-out per step |
| `STATUS.yml` | one machine-readable block per step, with `days_read` | the record of every day read |
| `STRATEGIES.md` | strategy names and the metrics to quote, per family | |
| `reviews/<study>/` | one study each: script, protocol, results, `report.md` | every study by line and date: [reviews/INDEX.md](reviews/INDEX.md). The maker line's studies from 11-25 on are registered mainly here, in their `report.md` |
| `handoffs/` | dated reports, 11-09 on (the maker line's) | [handoffs/INDEX.md](handoffs/INDEX.md). A note at the top marks a superseded or historical report |
| `docs_index.py` | writes the two indexes from each doc's own title and opening line | re-run after adding a study: `python3 -m predictfun.docs_index` (`--check` refuses stale indexes) |
| `research/` | the shared pipeline (`pf_step*`, engines) and `run_light.sh` | |
| `freeze/` | freeze builders. Receipts are ignored here and kept in pmmmrust | |
| `automation/` | the former scheduled commit review | removed 2026-11-18 at the USER's request |
| pmmmrust `docs/receipts/2026112*_tokyo_*` | requests to the Tokyo session and its answers, per line | |

**Hashes in the registers.**
- Blocks written before 2026-11-28 cite pre-rewrite ctaNew hashes. Map them with `commit_map_20261128.tsv`, then
  `commit_map_20261128_public.tsv` (see the repo's `CLAUDE.md`).
- `TAKER.md` and `MAKER.md` cite current hashes.

## Rules for both lines

- **No orders from this server.** Live runs are pmmmrust's, from Tokyo, after research's go and the USER's.
- **Model info goes to pmmmrust only** (USER 2026-11-28): freeze receipts, fitted models, live thresholds and margins.
  This repo is public; the pre-push hook refuses model info.
- **Days:** sealed days 2026-10-28..30 are never read (their raw was deleted unread on 12-11: HANDOFF `PF_RAW_DELETED_20261211_CLAUDE`). Every day read is recorded in `STATUS.yml`. A day a line read is
  consumed for that line's tests.
- **Latency is Tokyo's**, where live runs. This host measures ~72 ms to both venues.
- **Mode:** exploratory by default (USER 2026-11-01). A line that freezes a candidate names its untouched days in the
  freeze receipt, e.g. the chase line's forward test on 11-20..26.

## Venue facts (verified from the tape, 2026-11-01)

| Item | Value |
| --- | --- |
| Settlement | Chainlink BTC/USDT = Binance **spot** top-of-book mid; end = close at window end; strictly higher = Up; equal = 50/50 |
| Start / end price | `variantData.startPrice` / `endPrice` in category metadata |
| Tick | 0.01 (`decimalPrecision 2`) |
| Taker fee | 0.02 x min(p, 1-p) per share (`feeRateBps 200`); some takers pay 90% (invite discount). A buy pays its fee in shares (fee / p of them), a sell in USDT (dev docs, read 2026-11-25) |
| Maker fee | 0 (`makerFeeBps 0`); 25% taker-fee rebate advertised for Up/Down, not verified as paid |
| Liquidity rewards | per-window schedule `hourlyRate 3000`, eligibility `spreadThreshold 0.06`, `shareThreshold 100` (units/payout unverified) |
| Min order | a buy is worth >= 1 USDT; a limit sell >= 1 share; a market sell >= 0.01 share (dev docs, read 2026-11-25) |
| Speed bump (taker delay) | every order except a post-only LIMIT waits `speedBump.delayMs` before it can match and cannot be removed meanwhile (`isRemovalLocked`); makers' removals are not delayed. BTC up/down: `delayMs 150, isRemovalLocked true` on every market object of 2026-11-25. In force since at least 2026-06-26 (changelog: `removalLockedUntil`); the market field exists since 2026-11-10, so earlier values are not recorded. MARKET orders cancel their unfilled part at once |
| Settlement of a match | a taker's shares can be sold only after the match settles: ~1.86 s after the match on Tokyo's measurements (2026-11-28) |
| Book feed | WS full-depth snapshots ~10-20/s per market, ms `updateTimestampMs`, `settlementsPending` side book |
| Trades | REST only: maker order hash/signer/price/amount, `executedAt` whole seconds, first seen p50 ~7 s late |
| Up token | indexSet 1 on every checked market |

Background on the venue and collectors: `docs/PREDICT_FUN_RESEARCH.md` (repo root, as of 2026-10-21).

## Data (read-only inputs)

| Tape | Path | Since |
| --- | --- | --- |
| Predict books / status / matches / categories | `data/predict_fun/runs/20261021T162823Z_0dd45f2d5a/` | 10-21 16:28Z |
| Predict reference relay (Chainlink BTC/USDT, unsigned) | `data/predict_reference/runs/20261022T132901Z_8c043d17b6/` | 10-22 13:29Z |
| Binance USD-M futures bookTicker | `data/mm_hf/raw/bookTicker/BTCUSDT/` | existing |
| Tokyo's own runs (recordings, decisions, orders, fills) | pmmmrust `origin/data/tokyo-*` branches | per run |

Outputs: `data/predict_fun/research/<step>/<day>/` (gitignored).

## Run

Every job goes through the guarded launcher (one process, core 8, 4 GiB cap,
refuses below 8 GiB free memory or 100 GiB free disk; logs measured peak RSS and
disk delta to `research/run_light.log`):

```bash
predictfun/research/run_light.sh <tag> -- python3 -m predictfun.research.pf_step1 20261023
```

## History

The program started on 2026-11-01 as the transfer of P-2026-003's D1 maker to Predict.fun (`pmmmrust/docs/D1_SPEC.md`). The
original plan (USER, 2026-11-01): reconcile sources and measure book structure; check D1's signals on Predict; run a plain
baseline. The exploration note is `docs/EXPLORATION_2026-11-01.md`.
