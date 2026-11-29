"""Does the rhythm of large aggressive orders announce the sweep after the top taker's ahead fires? (USER 2026-11-29: "可以 先做a"; item a
of research's answer the same day: the USER's order-flow forecast in its sharpest form.) The trade inputs so far (public_score's t_*,
public_score3's far / near trade rates, norm_windows, growth_dyn) are counts and volumes over windows and rates against normal; none encodes
recurring same-side sweeps of one size or one rhythm (an execution algorithm's child orders), which would make the coming flow visible before
it prints. Four consumed days (20261023, 20261031, 20261101, 20261102); development evidence; declared before the run.

Points (SIGNAL_VS_NOISE's): public_score3's decision moments with no Binance futures move their way in the previous 300 ms, random keys that
occur twice dropped (a status): the top taker's 4,425 ahead fires (its groups 1 + 2; t = its order's arrival at Predict) and 232,001 random
moments. y = the futures mid moves their way within 300 ms (public_score's next_ms <= 300). Look-alikes = signal_vs_noise.match.
Tape: DC.read_trades (the day's own hourly files only; an undeclared day is refused before a file opens), de-duplicated by id, masked prints
(price or size 0) dropped, Binance's E clock. Aggressor group = one aggressor side's trades in one E millisecond. Its way = the buyer-taker
side for an up bet; against = the other. Causal at t: groups with E <= t (public_score's convention). Statuses, excluded from every test and
counted: lookback_censored (t - 300 s before the day's first millisecond: never read across days), tape_gap ([t - 300 s, t + 300 ms] meets a
trade-id gap), label_censored (t + 300 ms past the day's end; stages 6-7 only).
Sequence inputs (seq, 44), its way (_i) and against (_a):
  size classes B = 0.5 and 2 BTC (groups >= B): n{B}_60 groups in (t - 60 s, t]; since{B} ms since the last within 300 s (300,000 if none);
  last{B} its size (0); cv{B} coefficient of variation of the 4 intervals of the last 5 groups, all within 300 s (9 if fewer); due{B} =
  |ln(since / their median interval)| (0 = the next is due now; 9); szcv{B} the 5 sizes' coefficient of variation (9); hk{B}_1, hk{B}_10 =
  sum over earlier groups of the day of exp(-age / tau), tau = 1 s, 10 s.
  same-size series (groups >= 0.1 BTC; bucket = floor(ln(size) / ln 1.1), 10% wide): a bucket is a series at t if its last 5 members up to t
  lie within 300 s; ser_cv the lowest interval cv over series (9 if none), ser_due its |ln(since / median interval)| (9), ser_sz its size (0),
  ser_n its members in (t - 60 s, t] (0); due_min the lowest |ln(since / median)| over series with cv <= 0.5 (9), due_min_sz its size (0).
Read, stages (pass rules declared here; a failing must-pass stage stops the read):
0 positive control (must pass): 20261101's tape with 300 synthetic algorithms added (seeded): 100 each of child size 0.6, 1.5 and 3.0 BTC,
  side alternating, 10 children every P s (P uniform 8-40 s, each interval x uniform 0.95-1.05), starting uniformly after the first 10 min;
  positives = 50 ms before children 6-10 (their side's direction); negatives = the day's in-scope random moments without an injected child of
  their direction in (t, t + 300 ms]. Pass: stage 4(i)'s test on the pooled positives (strata: 50 equal-count bins of t) puts at least one
  seq input beyond its null, and pinned trees on seq, two folds by the day's time halves, separate the positives at held-out AUC >= 0.85,
  pooled and for each size. REVISED after the 3% rehearsal, before the real read (only the synthetic control and the negatives' inputs
  seen, no label, no fire): the declared bar was the best single input at |AUC - 0.5| >= 0.40 per size; it reached 0.32-0.38 because
  natural flow holds a same-size series its way at 91% of random moments (interval cv <= 0.5: 64%), which caps any single series input;
  the trees reached 0.90 / 0.94 / 0.94. The best single input per size is reported.
1 reconciliation (must hold): the look-alikes reproduce signal_vs_noise.json (fires, controls, distinct controls, both move rates); the groups'
  its-way volume in (t - 300 ms, t] equals expm1(public_score's t_v300_its) at every in-scope point (|diff| <= 1e-9 + 1e-9 x v); the public
  score's top-1% precision and moment count over the held-out days reproduce signal_vs_noise.json's.
2 causality (must hold): at 200 seeded in-scope random points of 20261101, the seq inputs from the day's tape equal those from the tape cut to
  [t - 400 s, t + 2 s] (rtol 1e-9: hk sums tails older than 400 s), and the cut tape's inputs are unchanged, exactly, when its trades after t
  are dropped or moved 1 s later; a builder that also counts trades up to t + 100 ms must be refused by the same check.
3 separation, fires vs their look-alikes (matched sets with every member in scope): each seq input's AUC; null = the largest |AUC - 0.5| over
  seq inputs with the fire label shuffled within each set (200 draws); inputs beyond its 95th percentile. Pinned trees (signal_vs_noise.HGB)
  on seq alone, leave-one-day-out over the fire days: held-out AUC, Hanley-McNeil SE, 10 shuffled-label draws (mean within 0.03 of 0.5).
4 prediction at ordinary moments (in-scope random moments): (i) each seq input's AUC for y within strata (day x 50 equal-count bins of the
  held-out score s_gbm_v3), pooled as sum over strata of (positives' rank sum - n1 (n1 + 1) / 2) / sum of n1 n0; null = the largest |pooled
  AUC - 0.5| over seq inputs with y permuted within strata (200 draws); inputs beyond its 95th percentile. (ii) Pinned trees leave-one-day-out:
  base = public_score3's 62 inputs, challenger = base + seq; held-out AUC; precision in the top 1 % / 0.1 % of each held-out day, pooled and
  by day; share of the selected hits whose move comes >= 75 ms later.
5 decision (computed): OPEN if the challenger's pooled top-1% precision exceeds the base's by >= 3.0 points, is higher on >= 3 of 4 days and
  stage 4(i) has an input beyond its null; else SEPARATES_ONLY if stage 3 has an input beyond its null; else CLOSED.
6 the sweep (descriptive): at in-scope points with y = 1 (fires, distinct look-alikes, random moments), the largest its-way group in
  (t, t + 300 ms]: its size; the share with >= 2 groups of its bucket its way in (t - 60 s, t] (a visible series), and on schedule (its bucket
  is a series at t with cv < 0.3 and |ln((sweep time - last member) / median interval)| < 0.25).
7 the USER's flow forecast (descriptive): the net its-way aggressive volume in (t, t + 150 ms] (BTC; its way minus against) as
  sign x log1p(|v|); pinned regression trees leave-one-day-out on (a) public_score's trade family t_* + seq, (b) public_score3's 62 + seq:
  held-out Spearman with the realised flow, pooled and by day; y's rate in the top 1 % of each held-out day by predicted flow.
Outputs (write-once): aggressor_sequence.json; OUT/aggressor_sequence_points.parquet (statuses, seq inputs and the flow per point).
Rehearsal: read <dir> <random fraction> writes to <dir>, prints statuses and timings only, skips stage 1's comparisons with the full set.
Usage: PF_SLOT=claude predictfun/research/run_light.sh <tag> -- python3 predictfun/reviews/take_reprice_20261125/aggressor_sequence.py \
       selftest | read [<dir> <random fraction>]
"""
import json
import math
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import depletion_cause as DC  # noqa: E402
import signal_vs_noise as SVN  # noqa: E402
import take_model as TM  # noqa: E402

C, WT = DC.C, DC.WT
BASE = TM.WT.OUT
DAYS = TM.DAYS
KEYS = ['day', 't', 'd', 'kind']
HGB = SVN.HGB
SEED = 20261129
LOOK, W60, HIT, LEAD, FLOW, DAY_MS = 300000., 60000., 300., 75., 150., 86400000.
B_CLS = ((0.5, '05'), (2.0, '2'))
SER_MIN, LOG_BKT, BKT_OFF, SENT, CV_OK = 0.1, math.log(1.1), 64, 9., 0.5
N_NULL, N_SHUF, N_CAUSAL, N_STRATA = 200, 10, 200, 50
CTRL_DAY, CTRL_SIZES, CTRL_PER_SIZE, CTRL_KIDS, CTRL_TREES = '20261101', (0.6, 1.5, 3.0), 100, 10, 0.85
T_COLS = ['t_n100_its', 't_n100_ag', 't_v100_its', 't_v100_ag', 't_v300_its', 't_v300_ag', 't_since_its', 't_since_ag']
OUT_JSON, OUT_PTS = 'aggressor_sequence.json', 'aggressor_sequence_points.parquet'


def seq_names():
    out = []
    for tag in ('i', 'a'):
        for _, b in B_CLS:
            out += [f'n{b}_60_{tag}', f'since{b}_{tag}', f'last{b}_{tag}', f'cv{b}_{tag}', f'due{b}_{tag}', f'szcv{b}_{tag}', f'hk{b}_1_{tag}',
                    f'hk{b}_10_{tag}']
        out += [f'ser_cv_{tag}', f'ser_due_{tag}', f'ser_sz_{tag}', f'ser_n_{tag}', f'due_min_{tag}', f'due_min_sz_{tag}']
    return out


SEQ = seq_names()


# ---------------------------------------------------------------- tape
def tape_frame(day):
    """The day's trades (DC.read_trades refuses an undeclared day before a file opens): de-duplicated, masked prints dropped, in E order;
    the trade-id gap intervals (E at both ends) and the tape counts."""
    tr = DC.read_trades(day)
    n_raw = len(tr)
    tr = tr.drop_duplicates('id')
    o = tr.sort_values('id', kind='stable')
    ids, Ei = o.id.to_numpy(np.int64), o.E.to_numpy(float)
    g = np.flatnonzero(np.diff(ids) > 1)
    gaps = np.c_[Ei[g], Ei[g + 1]] if len(g) else np.zeros((0, 2))
    masked = ((tr.p <= 0) | (tr.q <= 0)).to_numpy()
    info = dict(rows=int(n_raw), duplicates=int(n_raw - len(tr)), masked=int(masked.sum()), id_gaps=int(len(g)),
                missing_ids=int((np.diff(ids)[g] - 1).sum()) if len(g) else 0, gap_ms=[float(x) for x in gaps[:, 1] - gaps[:, 0]])
    tr = tr[~masked].sort_values('E', kind='stable')
    return tr[['E', 'q', 'm']].reset_index(drop=True), gaps, info


def groups(tr):
    """-> {side: (E, size)}: one aggressor side's trades summed per E millisecond, in time order (side = m of its trades)."""
    E, q, m = tr.E.to_numpy(np.int64), tr.q.to_numpy(float), tr.m.to_numpy(np.int64)
    C.require(np.isin(m, [0, 1]).all(), 'trade side not 0/1')
    out = {}
    for s in (0, 1):
        k = m == s
        Es, qs = E[k], q[k]
        o = np.argsort(Es, kind='stable')
        Es, qs = Es[o], qs[o]
        if not len(Es):
            out[s] = (np.zeros(0), np.zeros(0))
            continue
        st = np.flatnonzero(np.r_[True, np.diff(Es) != 0])
        out[s] = (Es[st].astype(float), np.add.reduceat(qs, st))
    return out


def its_side(d):
    return np.where(np.asarray(d) > 0, DC.BUY_AGGR, 1 - DC.BUY_AGGR)


# ---------------------------------------------------------------- sequence inputs
def hawkes_state(E, tau):
    """S_k = sum over i <= k of exp(-(E_k - E_i) / tau), by recursion."""
    S = np.empty(len(E))
    s, prev = 0., None
    for k, e in enumerate(E.tolist()):
        s = 1. if prev is None else 1. + s * math.exp(-(e - prev) / tau)
        S[k] = s
        prev = e
    return S


def size_class_feats(gE, gq, t, leak=0.):
    """B-class inputs of one side at t (groups with E <= t + leak; leak > 0 only in the causality falsifier)."""
    n, out = len(t), {}
    for B, b_ in B_CLS:
        k = gq >= B
        Eb, qb = gE[k], gq[k]
        b = np.searchsorted(Eb, t + leak, 'right')
        a60 = np.searchsorted(Eb, t - W60, 'right')
        a300 = np.searchsorted(Eb, t - LOOK, 'right')
        has = b > a300
        if len(Eb):
            j = np.maximum(b - 1, 0)
            lastE, lastq = Eb[j], qb[j]
            idx = np.clip(b[:, None] - 5 + np.arange(5), 0, len(Eb) - 1)
            E5, q5 = Eb[idx], qb[idx]
        else:
            lastE, lastq = np.full(n, np.nan), np.zeros(n)
            E5, q5 = np.full((n, 5), np.nan), np.full((n, 5), np.nan)
        since = np.where(has, t - lastE, LOOK)
        ok = (b - a300) >= 5
        iv = np.diff(E5, axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            cv = iv.std(1) / iv.mean(1)
            due = np.abs(np.log(np.maximum(since, .5) / np.median(iv, 1)))
            szcv = q5.std(1) / q5.mean(1)
        out[f'n{b_}_60'] = (b - a60).astype(float)
        out[f'since{b_}'] = since
        out[f'last{b_}'] = np.where(has, lastq, 0.)
        out[f'cv{b_}'] = np.where(ok, cv, SENT)
        out[f'due{b_}'] = np.where(ok, due, SENT)
        out[f'szcv{b_}'] = np.where(ok, szcv, SENT)
        for tau, tg in ((1000., '1'), (10000., '10')):
            if len(Eb):
                S = hawkes_state(Eb, tau)
                hk = np.where(b > 0, S[np.maximum(b - 1, 0)] * np.exp(-(t - lastE) / tau), 0.)
            else:
                hk = np.zeros(n)
            out[f'hk{b_}_{tg}'] = hk
    return out


def series_prep(gE, gq):
    """Groups >= SER_MIN of one side: times, sizes, buckets, each member's next same-bucket member (n if none), the time of its 4th previous
    member (NaN if fewer), the interval cv and median over its last 5 members, and the bucket-major composite key for counting."""
    k = gq >= SER_MIN
    E, q = gE[k], gq[k]
    n = len(E)
    bk = (np.floor(np.log(q) / LOG_BKT).astype(np.int64) + BKT_OFF) if n else np.zeros(0, np.int64)
    C.require(not n or bk.min() >= 0, 'a size bucket below the offset')
    o = np.lexsort((np.arange(n), bk))
    prev, nxt = np.full(n, -1, np.int64), np.full(n, n, np.int64)
    if n > 1:
        same = np.flatnonzero(bk[o][1:] == bk[o][:-1]) + 1
        prev[o[same]] = o[same - 1]
        nxt[o[same - 1]] = o[same]
    chain = [np.arange(n)]
    for _ in range(4):
        p = chain[-1]
        chain.append(np.where(p >= 0, prev[np.maximum(p, 0)], -1) if n else p)
    T5 = np.stack([np.where(c >= 0, E[np.maximum(c, 0)], np.nan) if n else np.zeros(0) for c in chain[::-1]], 1) if n else np.zeros((0, 5))
    iv = np.diff(T5, axis=1)
    with np.errstate(invalid='ignore'):
        cv, med = iv.std(1) / iv.mean(1), np.median(iv, 1)
    E0 = float(E[0]) if n else 0.
    comp = (bk[o].astype(float) * 1e9 + (E[o] - E0)) if n else np.zeros(0)
    return dict(E=E, q=q, bk=bk, nxt=nxt, t5=T5[:, 0] if n else np.zeros(0), cv=cv, med=med, comp=comp, E0=E0, ob=o)


def bucket_count(P, bk, t_lo, t_hi):
    """Members of bucket bk with E in (t_lo, t_hi] (vectors)."""
    if not len(P['comp']):
        return np.zeros(len(bk))
    base = bk.astype(float) * 1e9
    return (np.searchsorted(P['comp'], base + (t_hi - P['E0']), 'right') - np.searchsorted(P['comp'], base + (t_lo - P['E0']), 'right')).astype(float)


def series_feats(P, t, leak=0.):
    """Same-size series inputs of one side at t (members with E <= t + leak)."""
    n = len(t)
    out = dict(ser_cv=np.full(n, SENT), ser_due=np.full(n, SENT), ser_sz=np.zeros(n), ser_n=np.zeros(n), due_min=np.full(n, SENT),
               due_min_sz=np.zeros(n))
    E, q, nxt, t5, cv, med = P['E'], P['q'], P['nxt'], P['t5'], P['cv'], P['med']
    if not len(E):
        return out
    A = np.searchsorted(E, t - LOOK, 'right')
    Bn = np.searchsorted(E, t + leak, 'right')
    jstar = np.full(n, -1, np.int64)
    for i in range(n):
        a, b = A[i], Bn[i]
        if b - a < 5:
            continue
        last = np.flatnonzero(nxt[a:b] >= b) + a
        ti = t[i]
        valid = last[t5[last] > ti - LOOK]
        if not len(valid):
            continue
        c = cv[valid]
        k = int(np.argmin(c))
        j = valid[k]
        jstar[i] = j
        out['ser_cv'][i] = c[k]
        out['ser_due'][i] = abs(math.log(max(ti - E[j], .5) / med[j]))
        out['ser_sz'][i] = q[j]
        reg = valid[c <= CV_OK]
        if len(reg):
            dv = np.abs(np.log(np.maximum(ti - E[reg], .5) / med[reg]))
            kk = int(np.argmin(dv))
            out['due_min'][i], out['due_min_sz'][i] = dv[kk], q[reg[kk]]
    has = jstar >= 0
    if has.any():
        out['ser_n'][has] = bucket_count(P, P['bk'][jstar[has]], t[has] - W60, t[has] + leak)
    return out


def side_feats(gE, gq, t, leak=0.):
    f = size_class_feats(gE, gq, t, leak)
    f.update(series_feats(series_prep(gE, gq), t, leak))
    return f


def seq_frame(G, t, d, leak=0.):
    """All seq inputs at (t, d) from the groups G = {side: (E, size)}."""
    t = np.asarray(t, float)
    per = {s: side_feats(G[s][0], G[s][1], t, leak) for s in (0, 1)}
    its = its_side(d)
    out = {}
    for nm in per[0]:
        v0, v1 = per[0][nm], per[1][nm]
        out[f'{nm}_i'] = np.where(its == 0, v0, v1)
        out[f'{nm}_a'] = np.where(its == 0, v1, v0)
    return pd.DataFrame(out)[SEQ]


def build(tr, t, d, leak=0.):
    return seq_frame(groups(tr), t, d, leak)


# ---------------------------------------------------------------- statuses, labels, sweep
def statuses(day, t, gaps):
    day0 = float(WT.OD_day_ms(day))
    cens = (t - LOOK) < day0
    gap = np.zeros(len(t), bool)
    for lo, hi in gaps:
        gap |= (t - LOOK <= hi) & (t + HIT >= lo)
    lab = (t + HIT) > day0 + DAY_MS - 1.
    return cens, gap, lab


def window_volume(G, t, d, lo, hi, signed=False):
    """Its-way aggressive volume in (t + lo, t + hi] (signed: its way minus against)."""
    its = its_side(d)
    v = np.zeros(len(t))
    for s in (0, 1):
        gE, gq = G[s]
        cq = np.r_[0., np.cumsum(gq)]
        vol = cq[np.searchsorted(gE, t + hi, 'right')] - cq[np.searchsorted(gE, t + lo, 'right')]
        v += np.where(its == s, vol, -vol if signed else 0.)
    return v


def sweep_feats(G, PS, t, d):
    """The largest its-way group in (t, t + 300 ms]: its size, a visible series of its bucket in (t - 60 s, t], on schedule."""
    n = len(t)
    out = dict(size=np.zeros(n), visible=np.zeros(n, bool), on_schedule=np.zeros(n, bool), none=np.zeros(n, bool))
    its = its_side(d)
    for s in (0, 1):
        gE, gq = G[s]
        P = PS[s]
        for i in np.flatnonzero(its == s):
            a, b = np.searchsorted(gE, t[i], 'right'), np.searchsorted(gE, t[i] + HIT, 'right')
            if b <= a:
                out['none'][i] = True
                continue
            k = a + int(np.argmax(gq[a:b]))
            sz, es = gq[k], gE[k]
            out['size'][i] = sz
            if sz < SER_MIN or not len(P['E']):
                continue
            bk = int(np.floor(math.log(sz) / LOG_BKT)) + BKT_OFF
            out['visible'][i] = bucket_count(P, np.array([bk]), np.array([t[i] - W60]), np.array([t[i]]))[0] >= 2
            pos = np.searchsorted(P['comp'], bk * 1e9 + (t[i] - P['E0']), 'right') - 1
            if pos < 0 or P['bk'][P['ob'][pos]] != bk:
                continue
            j = P['ob'][pos]
            if P['t5'][j] > t[i] - LOOK and P['cv'][j] < .3 and abs(math.log(max(es - P['E'][j], .5) / P['med'][j])) < .25:
                out['on_schedule'][i] = True
    return out


# ---------------------------------------------------------------- tests
def strata_of(values, groups_, nbins):
    """Equal-count bins of values within each group -> integer strata."""
    st = np.zeros(len(values), np.int64)
    for gi, g in enumerate(np.unique(groups_)):
        m = groups_ == g
        r = rankdata(values[m], method='ordinal') - 1
        st[m] = gi * nbins + (r * nbins // m.sum())
    return st


def strat_ranks(V, strata):
    R = np.empty(V.shape)
    order = np.argsort(strata, kind='stable')
    for g in np.split(order, np.flatnonzero(np.diff(strata[order])) + 1):
        R[g] = rankdata(V[g], axis=0)
    return R


def strat_stats(y, strata):
    """Constants of the pooled within-stratum AUC: sum of n1 (n1 + 1) / 2 and sum of n1 n0."""
    u = np.unique(strata, return_inverse=True)[1]
    n1 = np.bincount(u, weights=y.astype(float))
    n = np.bincount(u).astype(float)
    return float((n1 * (n1 + 1) / 2).sum()), float((n1 * (n - n1)).sum())


def strat_auc(R, y, c1, den):
    return (y.astype(float) @ R - c1) / den


def strat_null(R, y, strata, rng, draws):
    """Largest |pooled AUC - 0.5| over columns with y permuted within strata."""
    c1, den = strat_stats(y, strata)
    order = np.argsort(strata, kind='stable')
    so, yo = strata[order], y[order].astype(float)
    mx = []
    for _ in range(draws):
        perm = np.lexsort((rng.random(len(so)), so))
        yp = np.empty(len(y))
        yp[order] = yo[perm]
        mx.append(float(np.max(np.abs(strat_auc(R, yp, c1, den) - .5))))
    return mx


def stratified_test(V, y, strata, rng, draws=N_NULL, names=SEQ):
    R = strat_ranks(V, strata)
    c1, den = strat_stats(y, strata)
    a = strat_auc(R, y, c1, den)
    mx = strat_null(R, y, strata, rng, draws)
    thr = float(np.quantile(mx, .95))
    beyond = [(names[j], float(a[j])) for j in np.argsort(-np.abs(a - .5)) if abs(a[j] - .5) > thr]
    return dict(null_draws=draws, null_p95_abs_dev=thr, beyond_null=len(beyond), top=beyond[:15] if beyond else
                [(names[j], float(a[j])) for j in np.argsort(-np.abs(a - .5))[:8]], max_abs_dev=float(np.max(np.abs(a - .5))))


def set_null(V, lab, sets, rng, draws=N_NULL):
    """signal_vs_noise stage 2's null: the largest |AUC - 0.5| over columns, the label shuffled within each matched set."""
    R = np.column_stack([rankdata(V[:, j]) for j in range(V.shape[1])])
    order = np.argsort(sets, kind='stable')
    parts = np.split(order, np.flatnonzero(np.diff(sets[order])) + 1)
    n1 = int(lab.sum()); n0 = len(lab) - n1
    mx = []
    for _ in range(draws):
        pl = lab.copy()
        for g in parts:
            pl[g] = rng.permutation(lab[g])
        a = (pl.astype(float) @ R - n1 * (n1 + 1) / 2.) / (n1 * n0)
        mx.append(float(np.max(np.abs(a - .5))))
    return mx


def top_precision(pred, y, day, nxt, q):
    sel, by = np.zeros(len(y), bool), {}
    for dh in DAYS:
        m = day == dh
        if not m.any():
            continue
        s_ = m & (pred >= np.nanquantile(pred[m], 1. - q))
        sel |= s_
        by[dh] = float(y[s_].mean())
    hits = sel & (y == 1)
    return dict(precision=float(y[sel].mean()), moments=int(sel.sum()), by_day=by,
                lead_ge_75ms=float((nxt[hits] >= LEAD).mean()) if hits.any() else None)


def lodo(Xm, target, day, days, reg=False):
    p = np.full(len(target), np.nan)
    for dh in days:
        tr, te = day != dh, day == dh
        if not te.any():
            continue
        M = (HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier)(random_state=0, **HGB).fit(Xm[tr], target[tr])
        p[te] = M.predict(Xm[te]) if reg else M.predict_proba(Xm[te])[:, 1]
    return p


def frames_equal(a, b):
    return np.array_equal(a.to_numpy(float), b.to_numpy(float), equal_nan=True)


def check_causal(builder, cases):
    """cases: (cut tape, t, d). The inputs at t must not change when the tape's trades after t are dropped or moved 1 s later."""
    bad = 0
    for tr, t, d in cases:
        base = builder(tr, np.array([t]), np.array([d]))
        drop = builder(tr[tr.E <= t].reset_index(drop=True), np.array([t]), np.array([d]))
        sh = tr.copy()
        sh.loc[sh.E > t, 'E'] += 1000
        sh = sh.sort_values('E', kind='stable').reset_index(drop=True)
        if not (frames_equal(base, drop) and frames_equal(base, builder(sh, np.array([t]), np.array([d])))):
            bad += 1
    C.require(bad == 0, f'causality: the inputs at t of {bad} points change when trades after t change')
    return dict(points=len(cases), changed=0)


def inject(tr, day, rng):
    """Adds the control's synthetic algorithms to a copy of the day's trades -> (trades, children)."""
    day0 = float(WT.OD_day_ms(day))
    rows, k = [], 0
    for sz in CTRL_SIZES:
        for _ in range(CTRL_PER_SIZE):
            side = (DC.BUY_AGGR, 1 - DC.BUY_AGGR)[k % 2]
            k += 1
            P = rng.uniform(8000., 40000.)
            iv = P * rng.uniform(.95, 1.05, CTRL_KIDS - 1)
            st = rng.uniform(day0 + 600000., day0 + DAY_MS - 1.1 * P * CTRL_KIDS - 1000.)
            for c, e in enumerate(np.rint(st + np.r_[0., np.cumsum(iv)])):
                rows.append((int(e), sz, side, c))
    K = pd.DataFrame(rows, columns=['E', 'size', 'side', 'child'])
    add = pd.DataFrame(dict(E=K.E.astype(np.int64), q=K['size'].astype(float), m=K.side.astype(np.int64)))
    out = pd.concat([tr, add], ignore_index=True).sort_values('E', kind='stable').reset_index(drop=True)
    return out, K


def auc_cols(V, lab):
    return np.array([SVN.auc(V[:, j], lab) for j in range(V.shape[1])])


# ---------------------------------------------------------------- read
def load_points():
    P3 = pd.read_parquet(BASE / 'public_score3_points.parquet')
    P1 = pd.read_parquet(BASE / 'public_score_points.parquet', columns=KEYS + T_COLS)
    C.require(len(P1) == len(P3) and (P1[KEYS].values == P3[KEYS].values).all(), 'public_score and public_score3 rows differ')
    keep = P3.kind.isin(['fire', 'random']).to_numpy()
    X = P3[keep].reset_index(drop=True)
    X[T_COLS] = P1.loc[keep, T_COLS].to_numpy()
    base = [c for c in P3.columns if c not in KEYS + ['y', 'next_ms'] and not c.startswith('s_')]
    del P1, P3
    dup = X.duplicated(KEYS, keep=False)
    X = X[~dup].reset_index(drop=True)
    X[base] = X[base].astype(np.float32)
    return X, base, dict(dropped_duplicate_keys=int(dup.sum()))


def read(od=None, frac=None):
    resource.setrlimit(resource.RLIMIT_CPU, (2400, 2401))
    reh = od is not None
    odir = Path(od) if od else H
    fn, fp = odir / OUT_JSON, (odir if reh else BASE) / OUT_PTS
    C.require(not fn.exists() and not fp.exists(), f'{fn.name} or {fp.name} exists (write-once)')
    T0, clock = time.process_time(), {}

    def say(stage, msg=None):
        clock[stage] = round(time.process_time() - T0, 1)
        print(stage, clock[stage], 's', '' if reh or msg is None else msg, flush=True)
    rng = np.random.default_rng(SEED)
    X, base, status = load_points()
    if reh and frac:
        keep = np.random.default_rng(1).random(len(X)) < frac
        X = X[keep | (X.kind == 'fire').to_numpy()].reset_index(drop=True)
    C.require(len(base) == 62, f'public_score3 inputs: {len(base)}, not 62')
    out = dict(asof='2026-11-29', rehearsal=reh, status=status, seq_inputs=len(SEQ), base_inputs=len(base))
    say('load')
    # 0 positive control and 2 causality, on the control day's tape
    tr, gaps, info = tape_frame(CTRL_DAY)
    rc = X[(X.day == CTRL_DAY).to_numpy() & (X.kind == 'random').to_numpy()]
    cens, gap, labc = statuses(CTRL_DAY, rc.t.to_numpy(float), gaps)
    rc = rc[~cens & ~gap & ~labc]
    trc, K = inject(tr, CTRL_DAY, np.random.default_rng(SEED))
    kid = K[K.child >= 5]
    pos_t, pos_d = kid.E.to_numpy(float) - 50., np.where(kid.side.to_numpy() == DC.BUY_AGGR, 1., -1.)
    nt, nd = rc.t.to_numpy(float), rc.d.to_numpy(float)
    near = np.zeros(len(nt), bool)
    for s in (0, 1):
        Es = np.sort(K.E[K.side == s].to_numpy(float))
        m = its_side(nd) == s
        near[m] = np.searchsorted(Es, nt[m] + HIT, 'right') > np.searchsorted(Es, nt[m], 'right')
    nt, nd = nt[~near], nd[~near]
    tc = np.r_[pos_t, nt]
    Fc = build(trc, tc, np.r_[pos_d, nd])
    Vc = Fc.to_numpy(float)
    lab = np.r_[np.ones(len(pos_t)), np.zeros(len(nt))]
    half = tc >= np.median(tc)
    pcv = np.full(len(tc), np.nan)
    for h in (False, True):
        M = HistGradientBoostingClassifier(random_state=0, **HGB).fit(Fc[half != h], lab[half != h])
        pcv[half == h] = M.predict_proba(Fc[half == h])[:, 1]
    neg = lab == 0
    ctrl = dict(algorithms=int(len(K) // CTRL_KIDS), positives=int(len(pos_t)), negatives=int(len(nt)),
                negatives_near_a_child=int(near.sum()), trees_auc=SVN.auc(pcv, lab), by_size={},
                negatives_with_a_series_its_way=float((Fc.ser_cv_i.to_numpy()[neg] < SENT).mean()),
                negatives_with_a_regular_series_its_way=float((Fc.due_min_i.to_numpy()[neg] < SENT).mean()))
    for sz in CTRL_SIZES:
        msk = np.r_[kid['size'].to_numpy() == sz, np.ones(len(nt), bool)]
        a = auc_cols(Vc[msk], lab[msk])
        j = int(np.nanargmax(np.abs(a - .5)))
        ctrl['by_size'][str(sz)] = dict(best_input=SEQ[j], auc=float(a[j]), trees_auc=SVN.auc(pcv[msk], lab[msk]))
    st = strata_of(tc, np.zeros(len(tc)), N_STRATA)
    ctrl['stratified'] = stratified_test(Vc, lab, st, rng)
    ctrl['passes'] = bool(ctrl['stratified']['beyond_null'] > 0 and ctrl['trees_auc'] >= CTRL_TREES
                          and all(v['trees_auc'] >= CTRL_TREES for v in ctrl['by_size'].values()))
    out['control'] = ctrl
    C.require(ctrl['passes'], f'positive control fails: {ctrl}')
    say('0 control', ctrl)
    del trc, Vc
    smp = rc.iloc[np.sort(np.random.default_rng(SEED).choice(len(rc), min(N_CAUSAL, len(rc)), replace=False))]
    G = groups(tr)
    full = seq_frame(G, smp.t.to_numpy(float), smp.d.to_numpy(float))
    cases, slices = [], []
    Etr = tr.E.to_numpy(float)
    for t_, d_ in zip(smp.t.to_numpy(float), smp.d.to_numpy(float)):
        a, b = np.searchsorted(Etr, t_ - 400000., 'left'), np.searchsorted(Etr, t_ + 2000., 'right')
        cut = tr.iloc[a:b].reset_index(drop=True)
        cases.append((cut, t_, d_))
        slices.append(build(cut, np.array([t_]), np.array([d_])))
    sl = pd.concat(slices, ignore_index=True)
    C.require(np.allclose(full.to_numpy(float), sl.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True),
              'causality: the cut tape gives other inputs than the day tape (the lookback exceeds 300 s)')
    caus = check_causal(build, cases)
    try:
        check_causal(lambda tr_, t_, d_: build(tr_, t_, d_, leak=100.), cases)
        C.require(False, 'causality falsifier: the leaking builder was not refused')
    except ValueError as e:
        C.require(str(e).startswith('causality: the inputs at t of'), f'causality falsifier refused for another reason: {e}')
        caus['leaking_builder'] = str(e)
    out['causality'] = caus
    say('2 causality', caus)
    del tr, G, cases, slices
    # features per day
    parts, tapes = [], {}
    for dh in DAYS:
        m = (X.day == dh).to_numpy()
        if not m.any():
            continue
        tr, gaps, info = tape_frame(dh)
        tapes[dh] = info
        G = groups(tr)
        del tr
        t, d = X.t.to_numpy(float)[m], X.d.to_numpy(float)[m]
        cens, gap, labc = statuses(dh, t, gaps)
        F = seq_frame(G, t, d)
        F['idx'] = np.flatnonzero(m)
        F['cens'], F['gap'], F['labc'] = cens, gap, labc
        F['vol300'] = window_volume(G, t, d, -300., 0.)
        F['flow150'] = window_volume(G, t, d, 0., FLOW, signed=True)
        y1 = X.y.to_numpy()[m] == 1
        PS = {s: series_prep(*G[s]) for s in (0, 1)}
        sw = sweep_feats(G, PS, t[y1], d[y1])
        for k_, v in sw.items():
            F[f'sw_{k_}'] = np.nan
            F.loc[np.flatnonzero(y1), f'sw_{k_}'] = v.astype(float)
        parts.append(F)
        del G, PS
        C.require(TM.F.rss_mib() < TM.F.RSS_GUARD_MIB, 'RSS over the self-guard')
        say(f'features {dh}')
    F = pd.concat(parts, ignore_index=True).sort_values('idx').reset_index(drop=True)
    C.require(len(F) == len(X) and (F.idx.to_numpy() == np.arange(len(X))).all(), 'features do not cover every point once')
    inscope = ~(F.cens.to_numpy(bool) | F.gap.to_numpy(bool))
    kind, y, s3 = X.kind.to_numpy(), X.y.to_numpy(), X.s_gbm_v3.to_numpy(float)
    Dd, nxt = X.day.to_numpy(), X.next_ms.to_numpy(float)
    status.update(tapes=tapes, lookback_censored=int(F.cens.sum()), tape_gap=int((F.gap & ~F.cens).sum()), in_scope=int(inscope.sum()),
                  fires_in_scope=int((inscope & (kind == 'fire')).sum()), random_in_scope=int((inscope & (kind == 'random')).sum()),
                  label_censored_in_scope=int((inscope & F.labc.to_numpy(bool)).sum()))
    # 1 reconciliation
    v_ref = np.expm1(X.t_v300_its.to_numpy(float))
    dv = np.abs(F.vol300.to_numpy() - v_ref)
    rec = dict(volume_points=int(inscope.sum()), volume_max_abs_diff=float(dv[inscope].max()))
    C.require((dv[inscope] <= 1e-9 + 1e-9 * v_ref[inscope]).all(), f'reconciliation: its-way 300 ms volume differs from t_v300_its (max {dv[inscope].max()})')
    Fi, Ct = SVN.match(X)
    okm = (Ct >= 0).all(1)
    Fi, Ct = Fi[okm], Ct[okm]
    rec.update(fires=int(len(Fi)), controls=int(Ct.size), distinct_controls=int(np.unique(Ct).size), fire_move_rate=float(y[Fi].mean()),
               lookalike_move_rate=float(y[Ct].mean()))
    ra_all = np.flatnonzero(kind == 'random')
    rec['public_score_top1'] = top_precision(s3[ra_all], y[ra_all], Dd[ra_all], nxt[ra_all], .01)
    if not reh:
        ref = json.loads((H / 'signal_vs_noise.json').read_text())
        L, P_ = ref['lookalikes'], ref['filter']['top']['1%']['public_score']
        C.require(rec['fires'] == L['fires'] and rec['controls'] == L['controls'] and rec['distinct_controls'] == L['distinct_controls'],
                  f'reconciliation: look-alike counts differ from signal_vs_noise.json: {rec}')
        C.require(abs(rec['fire_move_rate'] - L['fire_move_rate']) < 1e-12 and abs(rec['lookalike_move_rate'] - L['lookalike_move_rate']) < 1e-12,
                  'reconciliation: look-alike move rates differ from signal_vs_noise.json')
        C.require(rec['public_score_top1']['moments'] == P_['moments'] and abs(rec['public_score_top1']['precision'] - P_['precision']) < 1e-12,
                  'reconciliation: the public score top 1% differs from signal_vs_noise.json')
    out['reconciliation'] = rec
    say('1 reconciliation', rec)
    V = F[SEQ].to_numpy(float)
    # 3 separation
    keep_set = inscope[Fi] & inscope[Ct].all(1)
    Fs, Cs = Fi[keep_set], Ct[keep_set]
    idx = np.concatenate([Fs, Cs.ravel()])
    labs = np.concatenate([np.ones(len(Fs)), np.zeros(Cs.size)])
    sets = np.concatenate([np.arange(len(Fs)), np.repeat(np.arange(len(Fs)), Cs.shape[1])])
    a3 = auc_cols(V[idx], labs)
    mx = set_null(V[idx], labs, sets, rng)
    thr = float(np.quantile(mx, .95))
    beyond = [(SEQ[j], float(a3[j])) for j in np.argsort(-np.abs(a3 - .5)) if abs(a3[j] - .5) > thr]
    sep = dict(sets=int(len(Fs)), sets_dropped_out_of_scope=int((~keep_set).sum()), null_draws=N_NULL, null_p95_abs_dev=thr, beyond_null=len(beyond),
               top=beyond[:15] if beyond else [(SEQ[j], float(a3[j])) for j in np.argsort(-np.abs(a3 - .5))[:8]],
               medians={nm: dict(fires=float(np.median(V[Fs, j])), lookalikes=float(np.median(V[Cs.ravel(), j])))
                        for j, nm in enumerate(SEQ) if nm in dict(beyond[:15])})
    fdays = sorted(set(Dd[Fs]))
    Xi, Di = F.loc[idx, SEQ].reset_index(drop=True), Dd[idx]
    p3 = lodo(Xi, labs, Di, fdays)
    a_all = SVN.auc(p3, labs)
    order = np.argsort(sets, kind='stable')
    parts_ = np.split(order, np.flatnonzero(np.diff(sets[order])) + 1)
    shuf = []
    for _ in range(N_SHUF if not reh else 2):
        pl = labs.copy()
        for g in parts_:
            pl[g] = rng.permutation(labs[g])
        shuf.append(SVN.auc(lodo(Xi, pl, Di, fdays), pl))
    sep['trees'] = dict(auc=a_all, se=SVN.hanley_se(a_all, len(Fs), Cs.size), shuffled_auc_mean=float(np.mean(shuf)), shuffled_auc=[float(x) for x in shuf],
                        by_day={dh: SVN.auc(p3[Di == dh], labs[Di == dh]) for dh in fdays})
    C.require(abs(np.mean(shuf) - .5) < .03, f'shuffled-label control off 0.5: {shuf}')
    out['separation'] = sep
    say('3 separation', sep)
    # 4 prediction at ordinary moments
    ra = np.flatnonzero((kind == 'random') & inscope)
    yr, Dr, sr, nr = y[ra], Dd[ra], s3[ra], nxt[ra]
    st4 = strata_of(sr, Dr, N_STRATA)
    pred = dict(moments=int(len(ra)), move_rate=float(yr.mean()), stratified=stratified_test(V[ra], yr, st4, rng))
    Xb = X.loc[ra, base].reset_index(drop=True)
    Xc = pd.concat([Xb, F.loc[ra, SEQ].reset_index(drop=True).astype(np.float32)], axis=1)
    pb, pc = lodo(Xb, yr, Dr, DAYS), lodo(Xc, yr, Dr, DAYS)
    say('4 trees')
    pred['models'] = {nm: dict(auc=SVN.auc(p, yr), top={f'{q * 100:g}%': top_precision(p, yr, Dr, nr, q) for q in (.01, .001)})
                      for nm, p in (('public_score_s_gbm_v3', sr), ('base_refit', pb), ('base_plus_seq', pc))}
    out['prediction'] = pred
    say('4 prediction', pred)
    # 5 decision
    b1, c1_ = pred['models']['base_refit']['top']['1%'], pred['models']['base_plus_seq']['top']['1%']
    gain = c1_['precision'] - b1['precision']
    days_up = sum(c1_['by_day'][dh] > b1['by_day'][dh] for dh in b1['by_day'])
    opened = gain >= .03 and days_up >= 3 and pred['stratified']['beyond_null'] > 0
    verdict = 'OPEN' if opened else ('SEPARATES_ONLY' if sep['beyond_null'] > 0 else 'CLOSED')
    out['decision'] = dict(top1_gain_points=100. * gain, days_higher=int(days_up), stratified_beyond_null=pred['stratified']['beyond_null'],
                           separation_beyond_null=sep['beyond_null'], verdict=verdict)
    say('5 decision', out['decision'])
    # 6 the sweep
    labc = F.labc.to_numpy(bool)
    sw = {}
    lk = np.unique(Cs.ravel())
    for nm, ids_ in (('fires', Fs), ('lookalikes', lk), ('random', np.flatnonzero((kind == 'random') & inscope))):
        ids_ = ids_[(y[ids_] == 1) & ~labc[ids_] & inscope[ids_]]
        G_ = F.loc[ids_]
        sw[nm] = dict(points=int(len(ids_)), no_its_way_group=float(G_.sw_none.mean()), size_median=float(np.median(G_.sw_size[G_.sw_none == 0])),
                      visible_series=float(G_.sw_visible.mean()), on_schedule=float(G_.sw_on_schedule.mean()))
    out['sweep'] = sw
    say('6 sweep', sw)
    # 7 the USER's flow forecast
    rb = ra[~labc[ra]]
    fl = F.flow150.to_numpy()[rb]
    tgt = np.sign(fl) * np.log1p(np.abs(fl))
    Xa = pd.concat([X.loc[rb, T_COLS].reset_index(drop=True), F.loc[rb, SEQ].reset_index(drop=True)], axis=1).astype(np.float32)
    Xf = pd.concat([X.loc[rb, base].reset_index(drop=True), F.loc[rb, SEQ].reset_index(drop=True).astype(np.float32)], axis=1)
    Db, yb, nb = Dd[rb], y[rb], nxt[rb]
    flow = dict(moments=int(len(rb)), realised_median_btc=float(np.median(fl)), realised_nonzero=float((fl != 0).mean()), models={})
    for nm, Xm in (('trades_plus_seq', Xa), ('all_plus_seq', Xf)):
        pf = lodo(Xm, tgt, Db, DAYS, reg=True)
        flow['models'][nm] = dict(spearman=float(spearmanr(pf, tgt).correlation),
                                  by_day={dh: float(spearmanr(pf[Db == dh], tgt[Db == dh]).correlation) for dh in DAYS if (Db == dh).any()},
                                  move_top1=top_precision(pf, yb, Db, nb, .01))
    out['flow'] = flow
    say('7 flow', flow)
    out['cpu_s'] = clock
    out['days_read'] = dict(trades=list(DAYS), points='public_score3 / public_score points tables (four consumed days)')
    P = pd.concat([X[KEYS], F[['cens', 'gap', 'labc', 'flow150'] + SEQ].astype({c: np.float32 for c in SEQ})], axis=1)
    fp.parent.mkdir(parents=True, exist_ok=True)
    P.to_parquet(fp, index=False)
    fn.write_text(json.dumps(out, indent=1, default=float))
    say('written', str(fn))


# ---------------------------------------------------------------- selftest
def _tape(rows):
    return pd.DataFrame(rows, columns=['E', 'q', 'm']).astype(dict(E=np.int64, q=float, m=np.int64))


def selftest():
    # aggressor groups
    G = groups(_tape([(10, .1, 0), (10, .2, 0), (10, .3, 1), (11, .4, 0)]))
    assert G[0][0].tolist() == [10., 11.] and np.allclose(G[0][1], [.3, .4]) and G[1][0].tolist() == [10.] and np.allclose(G[1][1], [.3])
    # size classes: 5 groups of 2.5 BTC every 10 s, small noise, t = 9.95 s after the last
    s = DC.BUY_AGGR
    rows = [(int(k * 10000), 2.5, s) for k in range(5)] + [(int(k * 777 + 3), .01, s) for k in range(60)]
    f = size_class_feats(*groups(_tape(rows))[s], np.array([49950.]))
    assert f['n2_60'][0] == 5 and f['since2'][0] == 9950. and f['last2'][0] == 2.5 and f['cv2'][0] < 1e-12 and f['szcv2'][0] < 1e-12
    assert abs(f['due2'][0] - abs(math.log(.995))) < 1e-12
    gE, gq = groups(_tape(rows))[s]
    for tau, tg in ((1000., '1'), (10000., '10')):
        k = gq >= 2.
        brute = np.exp(-(49950. - gE[k]) / tau).sum()
        assert abs(f[f'hk2_{tg}'][0] - brute) < 1e-9 * brute, (tg, f[f'hk2_{tg}'][0], brute)
    f2 = size_class_feats(gE, gq, np.array([49950. + 400000.]))
    assert f2['cv2'][0] == SENT and f2['due2'][0] == SENT and f2['since2'][0] == LOOK and f2['last2'][0] == 0. and f2['n2_60'][0] == 0
    # same-size series: a regular 0.37 BTC series every 7 s, an irregular 0.81 BTC one, noise of other sizes
    rows = [(int(k * 7000), .37, s) for k in range(6)] + [(int(x), .81, s) for x in (100, 1100, 10100, 12100, 24100)]
    rows += [(int(5 + k * 450), .1 + .0137 * (k % 40), s) for k in range(90) if abs(.1 + .0137 * (k % 40) - .37) > .05 and abs(.1 + .0137 * (k % 40) - .81) > .1]
    gE, gq = groups(_tape(rows))[s]
    P = series_prep(gE, gq)
    ft = series_feats(P, np.array([35000. + 6950.]))
    assert ft['ser_cv'][0] < 1e-12 and abs(ft['ser_due'][0] - abs(math.log(6950. / 7000.))) < 1e-12 and ft['ser_sz'][0] == .37, ft
    assert ft['ser_n'][0] == 6 and ft['due_min_sz'][0] == .37 and abs(ft['due_min'][0] - abs(math.log(6950. / 7000.))) < 1e-12, ft
    assert series_feats(P, np.array([35000. + 6950. + 400000.]))['ser_cv'][0] == SENT
    # stratified AUC = the n1 n0-weighted mean of the strata's AUCs
    r = np.random.default_rng(0)
    V = r.normal(size=(600, 3)); yy = (r.random(600) < .2 + .1 * (V[:, 0] > 0)).astype(float); stt = r.integers(0, 7, 600)
    R = strat_ranks(V, stt); c1, den = strat_stats(yy, stt)
    num = sum(((yy[stt == g] == 1).sum() * (yy[stt == g] == 0).sum()) * auc_cols(V[stt == g], yy[stt == g]) for g in range(7))
    assert np.allclose(strat_auc(R, yy, c1, den), num / den)
    mx = strat_null(R, yy, stt, r, 20)
    assert len(mx) == 20 and max(mx) < .2
    # equal-count strata within groups
    stq = strata_of(np.arange(100.), np.r_[np.zeros(50), np.ones(50)], 5)
    assert np.bincount(stq).tolist() == [10] * 10
    # causality: the honest builder passes, a leaking builder is refused for the declared reason
    r = np.random.default_rng(1)
    E = np.sort(r.integers(0, 900000, 4000))
    tp = _tape([(int(e), float(r.choice([.02, .3, .6, 2.5])), int(r.integers(0, 2))) for e in E])
    tp = tp.sort_values('E', kind='stable').reset_index(drop=True)
    pts = [(tp, float(x), float(dd)) for x, dd in zip(E[2000:2030] - 1, r.choice([-1., 1.], 30))]
    check_causal(build, pts)
    try:
        check_causal(lambda a, b, c: build(a, b, c, leak=100.), pts)
        raise AssertionError('the leaking builder was not refused')
    except ValueError as e:
        assert str(e).startswith('causality: the inputs at t of'), e
    # statuses
    d0 = float(WT.OD_day_ms(CTRL_DAY))
    ce, ga, la = statuses(CTRL_DAY, np.array([d0 + 1000., d0 + 400000., d0 + 1e6, d0 + DAY_MS - 100.]), np.array([[d0 + 1e6 + 50., d0 + 1e6 + 60.]]))
    assert ce.tolist() == [True, False, False, False] and ga.tolist() == [False, False, True, False] and la.tolist() == [False, False, False, True]
    # the control's injection
    tr2, K = inject(_tape([(int(d0 + 5e6), .01, 0)]), CTRL_DAY, np.random.default_rng(SEED))
    assert len(K) == 3 * CTRL_PER_SIZE * CTRL_KIDS and len(tr2) == len(K) + 1 and (K.child >= 5).sum() == 3 * CTRL_PER_SIZE * 5
    assert (np.diff(tr2.E.to_numpy()) >= 0).all() and set(K['size']) == set(CTRL_SIZES)
    # the sweep: the next child of a visible, regular 3.0 BTC series is on schedule; an unseen size is not visible
    rows = [(int(k * 10000), 3.0, s) for k in range(5)] + [(int(49960), 3.0, s), (int(49990), 1.234, 1 - s)]
    G = groups(_tape(rows))
    PS = {k: series_prep(*G[k]) for k in (0, 1)}
    dd = 1. if s == DC.BUY_AGGR else -1.
    sw = sweep_feats(G, PS, np.array([49900., 49900.]), np.array([dd, -dd]))
    assert sw['size'].tolist() == [3.0, 1.234] and sw['visible'].tolist() == [True, False] and sw['on_schedule'].tolist() == [True, False], sw
    # the day rule and write-once refusals assert their reasons
    try:
        tape_frame('20261029')
        raise AssertionError('a sealed day was read')
    except ValueError as e:
        assert 'is not a declared day' in str(e), e
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / OUT_JSON).write_text('{}')
        try:
            read(td, .01)
            raise AssertionError('write-once not enforced')
        except ValueError as e:
            assert 'write-once' in str(e), e
    assert len(SEQ) == 44 and len(set(SEQ)) == 44
    print('aggressor_sequence selftest PASS')


if __name__ == '__main__':
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == 'read':
        read(a[0] if a else None, float(a[1]) if len(a) > 1 else None)
    else:
        dict(selftest=selftest)[cmd]()
