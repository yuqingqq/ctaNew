# HANDOFF — P-2026-004 movewatch

## Dec 11 2026 07:38Z — data/hist and data/replay DELETED (USER "Clear", disk floor)

On the USER's answer to a disk menu, every file under `data/hist/` (60,108 files, 22.3 GiB) and `data/replay/`
(453 files, 15.3 GiB) was deleted: all were last written at least 30 days ago and none was open. Small text/JSON
results (calibration summaries, logs) are archived in `~/cleanup-archives/old-files-dec11c/small-records.tar.gz`,
with a manifest of every deleted file.
- **Unaffected:** the live service (it reads neither folder) and the forward test v2 (`research/forward_eval.py`
  reads only `data/alerts/`, untouched; so are `state/`, `forward_fade/`, `case_qnt/`).
- **Lost:** the 1m USDM history and replay panels behind calibration (`cal_v4`) and the research studies. A new
  calibration or replay must re-download the history first (`research/download_usdm_1m.py`).

Updated: 2026-10-10 03:14Z (session 1, continued). Single-seat project: this file and
`STATUS.yml` are the state; update both after every completed step.

## State in one paragraph

**Live, and a forward test is running.** `movewatch.service` (user systemd, enabled) streams
~4,500–5,900 markets on 12 venues and sends Telegram alerts with the **strict preset** (logic v4,
`cal_v4`: floor ×3.0, z ×1.25, v ×1.0, liquidity ≥ $5M). The replay rate on Binance USDM was
9.7 NEW / 38.4 messages per day in August; live counts will differ because it covers more venues
and assets. Since **15:54Z the service runs the frozen commit `1536a86`**, which adds:
- a breadth line on NEW alerts;
- a +4 h volume check message for pumps;
- stock/ETF/commodity exclusion;
- silent +4/+24/+72 h follow-up records for the forward test declared in
  `docs/FORWARD_TEST.md`.

Memory is measured: service 308 MB RSS, 356 MB peak vs `MemoryHigh=1G` / `MemoryMax=1536M`,
swap 0.

## Done (session 1)

- **QNT case study**: `docs/QNT_2026-09_CASE_STUDY.md`. $66.87 → $374.50 (5.6×), peak 09-27
  22:56 UTC; catalyst 09-24; perps were 88% of volume; squeeze signature.
- **Live system**: 12 feeds, 1 s engine, shared `signals.py` / `alerts.py` (the replay runs
  the same code), Telegram + JSONL, burst digest, listing + Upbit-flag watcher, funding line,
  state snapshot, `status` command.
- **Calibration**: `docs/CALIBRATION.md`. The protocol was declared first; noise-vs-earliness
  frontier in 2d, QNT per preset in 2e.
- **Research, reviewed and bug-fixed** (commit `bf94a99`):
  - Typical pumps fade (24 h median −11.2% Aug / −7.2% Sep), but the mean is not reliably
    negative.
  - Signals predict size, not direction.
  - Market breadth passes its declared 4 h test narrowly.
  - Nothing validates for 72 h persistence. Heavy post-alert volume is the best candidate
    (holdout heavy − quiet −7.9% [−12.6, −2.9]; discovery means have the opposite sign).
- **Forward test** (commit `1536a86`, the freeze): declaration, recorder (`movewatch/followup.py`
  and engine), evaluator `research/forward_eval.py`.
  - Market adjustment uses price snapshots of the liquid universe: the replays' `mkt_median`,
    and restarts don't affect it.
  - Every start logs a code fingerprint. The evaluator admits only runs of the frozen code and
    gives every excluded row a status per hypothesis.
- **TradFi exclusion** (`movewatch/tradfi.py`): 228 stock/ETF/commodity clusters excluded,
  matched by price against labelled Bitget RWA and OKX stock/commodity instruments, plus Bitget
  tokenized "r" stocks. `bitget_spot` minimum volume is now $1M.
- **Restart path fixed**: `store.load` decompressed the full npz arrays once per instrument,
  ~20 min at 100% CPU, and detection is dead during load. The 10:37 start had no state file, so
  it never showed. Every daily restart would have hit it. Now 0.24 s; the regression test fails
  on the old code.
- **Tests**: 46 pass. Every falsifier was mutation-checked (a deliberately broken instrument
  must fail its test).

## Live check 2026-10-02 14:16Z (4.0 days into the forward test; counts only, no outcome read)

- Healthy: 4 admitted runs (daily restarts, all fingerprint 65c7c892), restore ~0.2 s each,
  0 ERROR lines, max RSS 320–363 MB/day, swap 104 MB (cap 256M), 12/12 feeds up.
- 33 NEW (17 pumps / 16 dumps) = 8.4/day vs replay 7.4–9.7. NEW+ESC+REV 51 (09-30), 47 (10-01)
  vs replay 31–38; Upbit flags add 11–26/day.
- Test counts: H2 30/300, H1 2/200, B1 2/200, complete weeks 0/5. 30/30 4h checks on time
  (max 5 s), 0 gap minutes, 0 price-source changes; 1 row `72H_NO_PRICE` (AIOT).
- **BUG — Binance USDM discovery** (`venues/binance.py` `BinanceUsdm.discover`): it reads
  `!miniTicker@arr` for only 6 s, and that stream carries only symbols that ticked that second.
  Coverage per restart: 574 / 470 / 435 / 347 instruments. Perps that miss the window are
  invisible on Binance for the whole day. AIOT (still trading: $2.2M on 09-30, $1.0M on 10-01)
  dropped at the 09-29 restart, so its 24h/72h records have no price. Fixing it changes code
  and ends the test: **user decision**.
- **Same token, two tickers**: `龙虾` (binance_usdm, bitget_fut) and `LONGXIA` (bybit_linear)
  are one token. 6 NEW between them, one exact duplicate pair (09-30 20:36). This duplicates
  rows (rule 2). An evaluator-side de-dup can be declared before any outcome is read; the
  alert side needs a code change.
- Minor: OKX `ZEC-USD` candle subscribe fails (24× per day); ESCALATE text shows
  "0/6 venues agree" (cosmetic).

## Forward test v2 (2026-10-02 14:40Z, commit 55ae98d)

User approved fixing the 10-02 findings, which ended v1 unread. Fixed: Binance USDM universe now
comes from markPrice (786 instruments vs 347; settled contracts dropped), config aliases (one
token, several tickers), 71 Binance spot tokenized stocks excluded, venue line on NEW only, BTC
leg + `FU_ENTRY` recorded, fingerprint excludes watcher/notify. Declaration
`docs/FORWARD_TEST_v2.md`; admitted 1/1.

**BTC-hedge study (done, `docs/BTC_HEDGE_STUDY.md`):** no candidate at any horizon. BTC does not
hedge post-alert moves (hold correlation 0.00–0.09; the hedge removes ≤ 3% of variance). Fading
pumps wins 60–69% of the time (median +2% at 4 h to +8% at 72 h), but 7–13% of trades lose
> 20%, so the mean is ~0, and costs + funding (shorts pay ~1% per 72 h) make it negative-to-zero.
Even the untradable market hedge sits inside that drag. No forward amendment. The open lever
would be an exit rule for the left tail (a stop): a new hypothesis, forward-only.

**Runners study (done 2026-10-08, `docs/RUNNERS_STUDY.md`):** why ~30% of pumps keep going.
Blind news search (30 runners vs 30 time-matched faders): no difference. 9/30 vs 7/30 had news
before the alert, and about half of all pumps have no findable catalyst. Listings within 3 days
after the pump: 2.8% of runners vs 0.3% of faders, so real but rare. Small consistent tilts:
runners are more often futures-only (no Binance spot), a bit younger, and at +4 h the perp is
still at a premium with more taker buying (runner rate ~15% vs ~9%). Candidates to record live
later (`premium_h4`, `has_spot`) would end test v2, so they wait for a v3 decision.

**Signal search (done 2026-10-08, `docs/SIGNAL_SEARCH.md`):** a careful look for any signal.
- Protocol: declared first, screened on Apr–Sep 2026, frozen, then read once on an UNTOUCHED
  window (Oct 2025–Mar 2026, 3,005 events, downloaded after the declaration).
- **Validated** (Bonferroni, k = 17):
  - market breadth → 4 h fade (IC −0.137);
  - heavy post-alert volume → 4–72 h fade (−0.202);
  - perp premium at +4 h → less fade (+0.121);
  - pumps' median 72 h fade −6.8%.
  - Breadth and post-alert volume are forward-test v2 H2 and H1, which is good news for the live
    test.
- **Every new feature failed or is only suggestive:** OI change 1 h (liquidation flush), distance
  from the 7-day extreme, Korean premium, Upbit listing, trade size, wick, BTC 24 h,
  session/weekend.
- **Economics:** only the breadth fade passes the declared tradable predicate, and 93% of its V P&L
  is one day (2025-10-10 crash). Without it: +1.3% per 4 h trade [+0.07, +2.34]; the S window shows
  the same shape (one flush week).
- No clean trade. Oct 2025–Mar 2026 is now consumed.

**Flush signal (done 2026-10-09, `docs/FLUSH_SIGNAL.md`, freeze cb690cd, receipt
`data/replay/flush_signal/receipt_hist.json`):** the breadth lead restated at market level.
- Signal: half the liquid market (≥ $5M/day) down ≥ 5% within 15 min. Trades: buy the market (M)
  or the hardest-hit fifth (H); E1 = +1 min, E2 = wait for the turn; 4 h hold, 3× slippage; k = 4.
- **Untouched 2022-01 → 2025-08, read once: 49 flushes, 0 / 4 VALIDATED.** The best is E1-H at
  +1.28% [−0.21, +2.87] per flush. It beats random times (p_null 0.0005) and the plateau holds,
  but the CI crosses 0. E2 is worse than E1 everywhere.
- **Candidate (descriptive tier, declared in advance but not a test cell): EXTREME**, the median
  coin down ≥ 10% in 15 min.
  - 15 fires; E1-H +9.33% [+5.59, +12.77]; 13/15 wins; the rehearsal year was 2/2.
  - It fires later in the cascade, where FLUSH buys the first leg (FTX, 2025-02-02).
  - NOT validated: k would have been 8, n = 15, and crash execution is unknown.
  - It is a forward-only candidate at about 4 fires per year.
- Hist window 2022-01 → 2025-08 is now consumed for this question. Data: `data/hist/usdm_1m_hist`
  (11 GB) and panels `data/replay/panel_2022-*`–`panel_2025-*` (~10 GB, re-buildable caches).

**Extreme-crash strategy (VALIDATED 2026-10-09, `docs/EXTREME_CRASH.md`, freeze 4c6a16e, receipt
`data/replay/flush_signal/receipt_extreme_early.json`):**
- **Rule:**
  - trigger when the median liquid Binance perp (≥ $5M/day, ≥ 50 coins) falls ≥ 10% in 15 min;
  - buy the hardest-hit fifth 1 minute later, equal weight, no leverage;
  - sell 4 h later, no stop.
- **Confirmation on untouched 2020–21** (effective Nov 2020 → Dec 2021): 14 crashes,
  **+8.56% [+4.35, +12.40]**, 12 / 14 wins, beats random times, plateau holds, k = 1 → VALIDATED.
- **All periods (descriptive):** 31 crashes, +8.70% mean, 27 / 31 wins, worst −3.9%. But 7 / 31
  baskets fell ≥ 10% during the hold (worst −52% on 2025-10-10, −40% on 2021-05-19).
- **Execution stress: ROBUST** (`exec_stress_extreme.json`). Buying at the entry minute's high
  and selling at the exit minute's low leaves +5.4% (test) / +4.6% (all). Each minute of entry
  delay costs about 1–2 points (t + 5: +3.9% on the test). It must be automated; depth beyond the
  printed range and outages are untested.
- **LIVE ALERT since 2026-10-09 06:16Z** (3a82553): `watchers.py` CrashWatcher on Binance USDM
  `!miniTicker@arr` sends 🚨 EXTREME CRASH with the basket and exit time, plus a 4 h follow-up.
  Alert only. It is outside the forward-test fingerprint; the restarted run carries 2375f81d. Logs:
  `crash watcher health` hourly, and `crash watch` when share_3% ≥ 50%.

**Idea checks (2026-10-09):**
- **Extreme-pump mirror** (`docs/EXTREME_PUMP.md`): every ≥ 7% half-the-market pump in 2022–25
  was a crash rebound, so there is nothing independent to fade. Closed; no outcome read.
- **Upbit listing announcements** (`docs/UPBIT_LISTINGS.md`): the Binance perp pop is +13.5%
  (median) inside the notice minute, flat to 4 h, +5.5% at 24 h. No long cell pays. The 24 h fade
  is +2–3% but noisy. k = 0, so the 2020–25 window is unread. Bithumb's notice feed is
  Cloudflare-blocked from this box.
- **Short heavy-volume pumps** (`docs/HEAVY_FADE.md`, `docs/HEAVY_FADE_V2.md`): CLOSED.
  - v1: stops did not cut the tail (screen k = 0).
  - v2 (heavy & futures discount, 4 h → 24 h) FAILED on the untouched 2020–25 replays: n 548,
    −0.63% [−2.28, +1.01].
  - The post-alert volume ranking replicates at half strength (Spearman −0.11). Shorts lose to the
    runners (worst −175% to −900%).
  - Replays `data/replay/hfv_*` (23 panels, 2020-01 → 2025-08) are now consumed for alert-level
    pump questions.
- **Signal 3, perp premium at +4 h — DEAD (user decision 2026-10-09)** (`docs/SIGNAL_SEARCH.md` post-hoc, `research/premium_posthoc.py`):
  CLOSED as a trade.
  - It ranks pumps (IC +0.10 / +0.12; +0.07 / +0.09 given post-alert volume), but no tercile
    trade keeps its sign across S and V. Shorting discount pumps was negative in 2 of 3 reads.
  - Mirrored on dumps there is no ranking.
  - Angle sweep (`research/premium_angles.py --conf`): 77 angles on S/V, and only 2 hold, both
    losing longs. 16 angles positive in both were carried to the 2020–25 pumps: 3 stay positive
    and none has CI > 0. Discount shorts turn negative there (deepest 10%: −4.2% at 24 h).
  - By coin class (`research/premium_classes.py`; meme, sectors, liquidity, popularity, age):
    none of 30 tries works. The trade direction follows the alt regime: buying premium pumps of
    layer-1 / top-50 coins paid in 2021/23/24, and shorting discount pumps paid in 2025–26.
- **Signal 2 by coin class** (`research/volume_classes.py`, `docs/HEAVY_FADE_V2.md`): none of 30
  tries works.
  - The ranking is negative in every class, strongest in thin, unpopular and old coins.
  - Thin coins with both legs pooled (picked after seeing): +0.94% [−0.21, +1.98] on C at stress
    1 and +0.14% at stress 3. Forward-only at best.
- **Signal 2, regime and book view** (`research/regime_split.py`, `research/fade_portfolio.py`):
  - The fade works in bear and pump-heavy regimes, but that combination is essentially only the
    last year. Alt-bear periods in 2020–25 gave +0.08%.
  - Non-meme heavy-short book at 1% per trade:
    - last year about +14%/yr, Sharpe about 2, max DD −3.3%;
    - 2020–25 +0.3%/yr;
    - stress 3: about +7.5%/yr recent, −1.0%/yr over 2020–25.
  - Scaling multiplies the drawdowns and the runner hit.
  - Per year with CIs: positive every year except 2021 at stress 1, but no year's CI excludes 0,
    and tripled slippage (about 0.5–0.6% per trade) erases 2022–25 (pooled +0.54% → −0.01%).
    Only 2026 survives stress 3.
  - Nothing was declared. The 2020–25 dump replays stay unread and are available for a future
    dump-side question.
- 2020–21 is now consumed for this question. Next: a forward declaration for crashes after
  2026-09-27, evaluated offline from Vision data; no service change.

**Forward test F1 (v1 declared 01:17Z, 79aede2; v2 `docs/FORWARD_FADE_F1_v2.md` supersedes it unread, user request):** short non-meme
heavy-volume Binance pumps from +4 h to +24 h, paper only.
- **Binance futures REST (`fapi.binance.com`) answers HTTP 451 from this box.** Use websockets (`fstream` /public for depth,
  /market for markPrice/klines) and Binance Vision archives. v2: funding from Vision monthly archives (`FUNDING_PENDING`
  until the month is published), cost snapshots from 20-level websocket depth.
- It reads v2's frozen records (identity 2375f81d, unchanged) and covers v2's whole window, since no outcome had been read.
- Net = gross − 0.40% flat + exchange funding (Vision archives, at the read). Pass = mean > 0 with week-CI > 0.
- Read once at ≥ 400 complete rows and ≥ 12 ISO weeks: about June 2027 at ~1.6 rows/day.
  Power is 43% if the 2026 effect holds, 9% at the 2022–25 effect.
- `FadeCostWatcher` (watchers.py, outside the identity) snapshots the order book and funding at each entry and exit.
  It is live from the next service start. `python3 -m research.forward_fade --cost` prints cost fields only and may be
  read any time; the raw `fadecost-*.jsonl` files carry prices, so do not read them before the final read.
- Correction: in the research, shorts paid −0.78% funding per trade, more than the slippage (0.145%/side).
- **Live F1 messages (2026-10-10 02:14Z, user request):** 📉 FADE: SHORT at each F1 entry (+4 h), with price, cover time,
  live spread / $10k cost and funding; 📉 FADE: COVER at +24 h, with no result. They fire on the evaluator's rows (a test
  checks the same ids) and fail closed without the meme list or cut. The F1 declaration said the watcher sends no
  messages; messages change no record, so the test is unaffected. Turn off with `watchers.fade_cost.signals: false`.
- Heavy cut = A2's 0.3525881 (2.2521×); the F1 docs round it to 2.2525×. The evaluator and watcher read the exact value.
- **UNBLINDED (2026-10-10 02:31Z, user decision, `docs/FORWARD_UNBLIND_2026-10-10.md`):** F1's paper P&L is live, and so,
  partly, is v2's H1 (heavy pumps, raw +4→24 h).
  - Ledger `data/alerts/fadebook.jsonl` (PaperBook), backfilled since 10-02. COVER shows the result; daily summary at
    00:05 UTC; `python3 -m research.forward_fade --paper` prints the table and cross-checks it with the evaluator.
  - Funding is polled every 10 min while a short is open, then replaced by Vision's exact rates once published.
  - LOCKED: both tests' hypotheses, minimums and single `--final` reads are unchanged; no early stop or tweak.
    Receipts carry the note.
- **Stops (2026-10-10 03:11Z, `research/fade_stops.py`, descriptive):** every stop lowers F1's mean (none +0.72%, +15% +0.48%,
  +25% +0.23%, +40% +0.39%), but caps the worst trade (−175% → −40 / −48 / −62%). Picked after seeing, so forward-only;
  F1 itself has no stop.
- **Entry timing (2026-10-10 03:14Z, `research/fade_entry_timing.py`, descriptive):** +4 h is the best entry (+0.72%). Delays give
  up the fade (+6 h +0.47% … +24 h −0.38%) without shrinking the tail. Confirmation entries don't help: wait-for-weakness
  misses the first leg; sell-the-next-spike picks runners.
- **Runners (2026-10-10 05:26Z, `research/fade_runners.py`, declared 49e27eb, descriptive):** 198 of 2,271 trades lose ≥ 20% and cost
  3.54%/trade. At entry they look like the big winners: of 15 features × 2 tails, 0 tails lose money in both eras with
  CI < 0. Funding / premium / liquidity tails flip between eras. Post-hoc funding ≤ −50 bp flips too (it is a predictable
  ~−3% funding cost, Spearman +0.81). No filter; the tail levers are size and stops.

## Next (ranked)

0. **F1: counts only** (`python3 -m research.forward_fade`); cost fields any time (`--cost`).
1. **Let the forward test run; read counts only.** `python3 -m research.forward_eval` prints
   counts and statuses. It is allowed any time. Statistics come once, with `--final`, at the
   minimum: H1/B1 ≥ 200 complete pumps, H2 ≥ 300, ≥ 5 complete ISO weeks (earliest
   2026-11-09; likely late Nov–Dec at the replay rate).
2. **7-day live review (due 2026-10-05, STATUS M8)**: messages by kind/day, misses vs ex-post
   big moves, false alarms, memory trend, follow-up statuses (share `VOL_GAP` / `LATE`).
   **Read-only.** Any code or config change ends the forward test, so weigh that before
   touching thresholds.
3. **Preset choice is the user's**, but switching now ends the forward test. Strict caught
   QNT at $177.55 and the blow-off at $308.82; the ≤80 preset caught $147.67 and $237.04, for
   ~2× the messages.
4. **Wake path for calm names (M9, measured, NOT deployed)**: catches QNT 09-24 at $80.18
   (in-sample) but NEW/day 9.7 → 35.0. It needs a fresh window, and deploying it ends the test.
5. Roadmap, after the test or as a declared new test:
   - OI lines;
   - Upbit/Bithumb announcement feeds;
   - MEXC/Gate/KuCoin feeds;
   - sub-second lead-lag;
   - periodic re-discovery instead of the daily restart.

## Watch out for

- **Frozen code.** The forward test ends at the first service start whose code/config
  fingerprint differs from `1536a86`'s (`movewatch/**/*.py` + `config/movewatch.yaml`). Docs,
  research and tests can change freely.
- **Never run a second engine on `data/`.** Smoke tests and rehearsals use `--data-dir <scratch>`
  (or a scratch `data_dir`), otherwise they write into the live state and follow-up files.
  Dry runs are ignored by the evaluator, but they would still corrupt state.
- **Restart rehearsal recipe** (it found the restore bug): production config, dry run, a
  scratch data dir seeded with a copy of `data/state/store.npz`, ~150 s live. Then run
  synthetic alerts through `_schedule_followup` / `_process_followups`. The script from
  2026-09-28 lived in the session scratchpad; recreate it from this description.
- **SIGTERM during startup** only sets the stop flag; the process stops once discovery ends.
  systemd's `TimeoutStopSec=30` bounds it.
- **Same ticker ≠ same asset.** OKX lists equity instruments under crypto tickers (QNT ≈ $48
  stock); `METAUSDT` perps are the Meta stock; Upbit `KRW-META` is Metadium; `ON@bybit` is ON
  Semiconductor. Handled by price clusters plus the TradFi price match.
- **Geo-blocks from this box**: api/fapi.binance.com → 451, api.bybit.com → 403. Use
  `*.binance.vision` and fstream `/market/`, and Bybit WS with one topic per subscribe.
- **Consumed windows**: 09-20..27 (QNT) and 09-01..19 (three looks), plus the Apr–Jul holdout
  (persistence), Oct 2025–Mar 2026 (signal search V, read once) and, for the flush question,
  2022-01 → 2025-08 (flush signal, read once) and 2020-01 → 2021-12 (extreme crash, read once).
  Only forward data is out-of-sample.
- **Memory** (user directive: never break the limit, keep a buffer):
  - Research: `.worktrees/research_slot.sh` at the default 4 GiB cap, `MALLOC_ARENA_MAX=2`, and
    the 2 GiB self-guard.
  - Service: systemd limits above.
  - Check `free -g` before a second heavy job.
- **Cold start**: Bitget backfills ~500 min. A complete volume window needs ≥ 7 h of history,
  which the restore provides after restarts.
- `pgrep -f` / `pkill -f` patterns match your own shell. Anchor with `^python3` or bracket a
  letter.

## Resume

```bash
cd ~/ctaNew/movewatch && cat STATUS.yml HANDOFF.md
python3 -m pytest -q tests/                 # 46 tests
python3 -m movewatch status                 # live health + last alerts
python3 -m research.forward_eval            # forward-test counts (reading rule: counts only)
systemctl --user status movewatch           # memory current / high / max
```
