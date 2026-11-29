# Strategy names and performance accounting

P-2026-005 has two strategy families, each with its own names and metrics:
- **Maker:** passive quotes on a ladder. See [Maker strategies](#maker-strategies-the-2026-11-16-scorecard) below; current
  state in [MAKER.md](MAKER.md).
- **Taker:** taking Predict's quotes when Binance moves. See [Taker strategies](#taker-strategies-the-chase-line) below;
  current state in [TAKER.md](TAKER.md).

Use these names for new comparisons. Historical filenames and frozen artifacts keep their original names. A result never
mixes the two families' metrics: a maker P&L at a 60.2 s endpoint and a taker P&L per action are different quantities.

## Maker strategies (the 2026-11-16 scorecard)

The completed comparison is in
[the strategy scorecard](handoffs/20261116_strategy_scorecard.md); its
[registry](reviews/strategy_scorecard_20261116/freeze_v1.json) pins the cases,
model versions, clock settings, metrics and source hashes.
Machine-readable results are in the
[strategy totals](reviews/strategy_scorecard_20261116/results_v1/strategy_totals.csv)
and [per-date table](reviews/strategy_scorecard_20261116/results_v1/strategy_by_day.csv).
Later maker work (ladder rules, inventory, urgency, event pressure) is listed in [MAKER.md](MAKER.md).

### Strategy names

| ID | What decides entry? | What decides keep/cancel? | Historical alias |
|---|---|---|---|
| `KEEP_ALL` | Post whenever the ladder permits | No learned guard; ordinary price/end handling still applies | KA |
| `FILL_GUARD` | Withhold when predicted fill probability is high | Pull when predicted fill probability is high | QR in the 50ms latency comparison |
| `SWEEP_GUARD` | Withhold when predicted sweep risk is high | Pull individual orders according to sweep risk at their price | MD1000 |
| `ORDER_EV` | Post when the order-state-only EV is nonnegative | Pull when that EV is negative | B2 |
| `STOP_EV` | Post when full STOP-EV is nonnegative | Pull when full STOP-EV is negative | EV, full-EV, arrival-test baseline |
| `ARRIVAL_EV` | Post when the causal forecast of arrival-time STOP-EV is nonnegative | Original STOP_EV guard | forecast |
| `FUTURE_ENTRY` | Uses the actual future arrival-time teacher score | Original STOP_EV guard | arrival_oracle; noncausal diagnostic |

The STOP-EV **model** has two heads: fill probability and conditional mean
filled value. Their product is its expected-value estimate. The corrected v3
full model uses 71 market fields and 12 order fields. The order-only B2 is a
separate model. `FILL_GUARD` uses only the full model's fill head, whereas
`STOP_EV` uses the product of both heads. A negative local model-evaluation
result is not the P&L of either strategy.

`ARRIVAL_EV` has additional, separate bid/ask regressors that forecast the
teacher score for the **same absolute quote price** at activation 58ms later.
Its cancellation rule is unchanged. `FUTURE_ENTRY` supplies future information
to entry; it cannot be deployed and is not an optimal-policy profit bound.

Use `FILL_GUARD_250_RECALIBRATED` when referring to the distinct STOP-EV-PLAY v2
study: its 250ms decision schedule and recalibrated thresholds differ from the
50ms fixed-threshold FILL_GUARD comparison. Never shorten both to “STOP-EV.”
The original stale-gate STOP-EV-PLAY replay was superseded and is not a current
strategy result.

### A strategy name is not an execution scenario

Every quoted result must specify the strategy, model version, clock, review
cadence, fill-clock/queue assumption, order size and valuation endpoint.

| Clock ID | Place / cancel | Fill and cancel notification | Feed assumptions |
|---|---|---|---|
| `legacy40` | 40 / 22ms | 100ms | Original recorded observation clocks |
| `recorded58` | 58 / 37ms | 100ms | Same observations; deterministic previously recorded order medians |
| `zero_orders` | 0 / 0ms | 0ms | Original observations |
| `zero_all` | 0 / 0ms | 0ms | Zero modeled feed delay, recorded events only |

Pending-placement cancellation is 95ms in the first two scenarios and zero
in the latter two. All scorecard cases still review every 50ms. M50 means
the **trade anchor is shifted back by 50ms in replay**; it is not an order
latency or a forecast horizon. Queue M assumes displayed queue at activation,
with the inherited unknown-depth-zero assumption. Six 30-share rungs per
side, no cap, and no fixed repost cooldown are shared by these cases.

Example: **STOP_EV / v3 / recorded58 / review50 / M50 / queueM / 6×30 per side**.

### Metrics to quote together

Use gross values and filled shares, then report both dollars and cents per
filled share. These quantities describe different aspects of a strategy:

1. **Spread capture:** the side-signed execution edge against the last valid
   public midpoint strictly before each modeled fill. It is a proxy for
   spread capture, not a matched round-trip trading profit.
2. **Midpoint movement after filling:** side-signed movement from that midpoint
   to +100ms, +500ms, +1s or +5s. Negative movement is adverse selection.
3. **Markout:** spread capture plus the subsequent midpoint movement. A +1s
   markout is not an executed sale after one second.
4. **Terminal P&L:** cash plus inventory marked at the common 60.2s endpoint,
   after first-minute quoting and the cancellation tail.
5. **Settlement P&L:** cash plus the final inventory's actual recorded binary
   payout, assuming no more trading after the 60.2s endpoint.
6. **Settlement carry:** settlement P&L minus terminal P&L. This identifies
   how much the final inventory's move to resolution contributes.
7. **Activity and risk:** filled shares, submissions, guard pulls, filled-order
   fraction, any/both-side quote availability, mean/max absolute inventory,
   and the per-day distribution of P&L.

Prices and inventory use an Up/YES-equivalent convention: bid fills buy Up;
ask fills sell Up, economically equivalent to buying Down at the complementary
price. The settlement audit also calculates the separate Up/Down token payouts.

Submissions include rejected placements. The filled-order fraction counts
orders with at least one fill divided by submissions. The historical `pulls`
field counts guard-triggered pulls; it excludes ordinary price-management and
end-of-window cancellations. Quote availability measures physical exposure,
including the time an order remains executable while cancellation is pending.

New scorecard markouts start at the **modeled execution time**. Earlier latency
reports start at the unshifted recorded/imputed anchor, 50ms later in M50.
Both are retained and named separately. The old terminal values reproduce
exactly; changes in the displayed short-horizon markout convention are not
strategy improvements.

All fills remain in the headline. Show the young-order, WS/E2, imputed and
cancel-pending partitions as attribution, with population counts, as-of and
mark coverage. Keep gross trading P&L separate from unmodeled fees/rewards.
Do not mix local-label sums with portfolio P&L, total dollars with daily
averages, or first-minute trading with a full five-minute trading simulation.

Settlement results can be dominated by inventory outcomes. Assess them beside
spread capture, short-horizon markouts and inventory exposure. Existing queue,
timing and counterfactual-fill limitations still apply; these consumed-data
comparisons do not establish live profitability.

### Future comparison records

Keep entry and cancellation changes explicit in the strategy description.
Attach a clock ID to each result, even when the policy is unchanged. Use a
new dated registry and output directory for the next experiment; preserve
this frozen comparison and its historical aliases.

The shared accounting implementation is
[`pf_strategy_metrics.py`](research/pf_strategy_metrics.py). It produces
fill-level spread, markouts and settlement values plus window-level cash,
inventory and availability. Reconcile these against the engine before
aggregating. Present the same dates and windows for every comparator,
include all fills, and state exclusions and valuation endpoints alongside
the table. Dollar totals and cents per filled share belong together.

## Taker strategies (the chase line)

Names come from the frozen forward test (`reviews/take_reprice_20261125/chase_forward.py`) and the pilot's checks. Every
threshold, margin and limit value is model info, kept in pmmmrust.

### Strategy names

| Name | Part | What it is |
|---|---|---|
| `MOVE` | score | the model's predicted Predict mid move over the next second, minus the cost of taking at the order's limit: the price through the mid, plus the taker fee |
| `MOVE_top10`, `MOVE_top1` | entry | act when `MOVE` is in the top 10% (or 1%) of the training days' scores. `MOVE_top10` is the frozen primary |
| `DIRECT_TB_s3_top10`, `DECOMP_s10_top1` | entry | the forward race's other selections: the take-back value, directly; and fill probability × net per filled share. Not traded |
| `CONTROL_onset` | control | random Binance move onsets |
| `AB_s<c>` | book and price | the conservative entry book (bracketed by the snapshot after the match), with the order's limit `c` cents through the best |
| `TAKE_C1000` | exit | take at the first 1,000 ms Binance calm after the settlement notice. The frozen primary |
| `TB1S`, `FAV_ONLY`, `HOLD` | exit | sell back after 1 s; keep the favourites to settlement and sell the rest; hold everything to settlement |
| maker exit (`EXIT_FIXED`) | exit | post at the calm, cancel when the trend continues, re-post. The forward test's challenger |
| `R1_BIG` … `R5_BOTH_BURST` | reading | the frozen line priced with Tokyo's measured acceptance delays. R1 uses the 20 big-move delays for every action; R5 uses all 30, matched on the Binance burst in the 200 ms after the send. R2–R4: see `chase_forward_bigmove.py` |
| the frame line | live rule | decides at each tick frame's receipt plus compute, on what has been received. This is the line that trades |
| the D line | comparator | decides at D = max(t + 3.5 ms, the frame's receipt + 2 ms) |
| provisional frame | live rule | a frame that a later frame of the same millisecond supersedes. Research's rows hold each millisecond's last state |
| `EARLY` scope | population | actions that leave the exit its time before the window's end (`exit_maker2.EARLY_MS`) |

### Metrics to quote together

1. **Total over the forward days** in USD, with the **days > 0** (of 7), on the declared cell and book.
2. **Day-equivalent Sharpe:** computed per 5-minute window over every window, with no action counted as 0. It is
   mean / sd × √(windows a day) and assumes independent windows (`sharpe_exits.py`).
3. **Actions and filled:** the actions taken against those that got shares, plus cents per intended share when a per-share
   figure is quoted.
4. **The execution it was priced under:**
   - the order latency or measured acceptance delays, and which reading;
   - the decision rule (frame or D);
   - the exit's settlement gate.
5. **Fees:** the taker fee, 0.02 × min(p, 1 − p) per share, is inside every P&L.
6. **Uncertainty:** 200 seeded draws where quoted; a day-clustered t on the 7 days.
7. **Membership, for a live line:** the moves it adds or loses against research's rows, and the stress in which each changed
   move loses a mean action's gain.

### Execution terms

| Term | Meaning |
|---|---|
| speed bump | the venue holds every taker order 150 ms (`speedBump.delayMs`, removal locked) from its acceptance; then it tries the match |
| acceptance delay | from our send (Tokyo's clock) to the venue's own "Accepted" stamp (the venue's clock, reported later over the wallet socket). It holds the one-way trip in, Predict's processing before it accepts, and the two clocks' offset; per-run bounds on that offset give its true range. The match is attempted 150 ms after it |
| round trip | from our send to the HTTP answer arriving, on Tokyo's clock only: exact. A plain read takes 12–14 ms; an order, 40–185 ms depending on load |
| settlement | a match's shares can be sold only after settlement, about 1.9 s after the match on Tokyo's measurements |
| decision delay | from the Binance tick to the port's decision (mean 2.8 ms in Tokyo's shadow) |
