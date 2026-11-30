"""What does a Binance BTCUSDT liquidation do to the price, and is anything left once the late public message arrives? (USER 2026-11-30:
"和liquidation没关系吗 我们能不能回测一下 看看有liquidation的情况下影响是啥")

Exploratory, declared before the read. One partial day: 2026-11-30 02:25-08:00Z, the first hours of the liquidation recorder
(data_collectors/liquidation_recorder.py), with the Binance futures tape of the same hours. Reading it consumes 11-30 for the taker line.
- Liquidations: BTCUSDT forceOrder messages (the latest per second; isolated = E - o.T >= 900 ms, the window's first), fill ms T = o.T,
  direction d = +1 for a BUY (shorts liquidated), -1 for a SELL. Its sweep: the aggressor group on its side in T's ms (+-2 ms); none is a
  status.
- Controls: per liquidation the K = 10 aggressor groups on the same side within +-30 min nearest in (log size, the signed mid change of
  the 1 s before), none with a forceOrder message pushed in [t - 3 s, t + 4.1 s] (Binance pushes every liquidation second, so these
  seconds hold none).
- Outcomes, USD signed by d: the mid from T - 1 ms to T + 0 / 100 / 300 / 1,000 / 3,000 / 10,000 ms; and after the message could reach
  Tokyo (A = E + 5 ms; controls at the same delay): from A to A + 300 / 1,000 / 3,000 / 10,000 ms.
- Null: the liquidation label permuted within each matched set (the liquidation and its controls), 200 draws, for the mean
  difference at each horizon; beyond = |difference| above the null's 95th percentile.
- Also: the share of liquidations followed by another BTCUSDT liquidation message within 3 s (same direction), and the share of
  Binance onsets (Tokyo's: the first mid change after 300 ms without one) with a $5+ move in their first 100 ms that hold a
  liquidation fill in [onset - 20, onset + 100] ms in their direction.
- Statuses, never dropped silently: no sweep group, fewer than K controls, outcome past the tape.
Usage: PF_SLOT=claude predictfun/research/run_light.sh <tag> -- python3 predictfun/reviews/take_reprice_20261125/liquidation_impact.py
       selftest | read
"""
import glob
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
REPO = H.parents[2]
RAW = REPO / 'data/mm_hf/raw'
REC = REPO / 'data/liquidations/binance_forceOrder'
OUT_JSON = H / 'liquidation_impact.json'
DAY, H_LO, H_HI = '20261130', 2, 8                 # tape hours read: 02..08 (outcomes reach 10 s past 08:00)
T_LO, T_HI = 1796005500000., 1796025600000.       # 2026-11-30 02:25:00Z .. 08:00:00Z
SEALED = ('20261028', '20261029', '20261030')
BUY_AGGR = 0                                       # m of a buyer-taker trade (it consumes asks)
K, WIN_MS, CLEAN, HOR, HOR_A, TOKYO_MS = 10, 1800000., (3000., 4100.), (0., 100., 300., 1000., 3000., 10000.), (300., 1000., 3000., 10000.), 5.
N_NULL, SEED, BIG, ON_QUIET = 200, 20261130, 5., 300.


def require(ok, msg):
    if not ok:
        raise SystemExit(f'REFUSED: {msg}')


def tape(kind):
    require(DAY not in SEALED, 'sealed day')
    cols = {'bookTicker': ([1, 4, 5, 6, 7], ['E', 'bid', 'bq', 'ask', 'aq']), 'trade': ([1, 3, 4, 5, 6], ['E', 'id', 'p', 'q', 'm'])}[kind]
    parts = []
    for h in range(H_LO, H_HI + 1):
        fn = RAW / f'{kind}/BTCUSDT/{DAY}_{h:02d}.csv.gz'
        if not fn.exists() and h == H_HI:            # the collector's current hour is plain until it rotates; only its first 10 s are used
            fn = RAW / f'{kind}/BTCUSDT/{DAY}_{h:02d}.csv'
        require(fn.exists(), f'missing {kind} hour {h:02d}')
        parts.append(pd.read_csv(fn, header=None, usecols=cols[0], names=cols[1]))
    return pd.concat(parts, ignore_index=True)


def book_states(b):
    b = b.sort_values('E', kind='stable')
    last = np.r_[b.E.to_numpy()[1:] != b.E.to_numpy()[:-1], True]
    b = b[last]
    return b.E.to_numpy(float), ((b.bid + b.ask) / 2.).to_numpy(float)


def mid_at(E, M, x):
    """The mid of the last state at or before x (NaN before the first state)."""
    k = np.searchsorted(E, x, 'right') - 1
    return np.where(k >= 0, M[np.maximum(k, 0)], np.nan)


def agg_groups(tr):
    tr = tr.drop_duplicates('id')
    tr = tr[(tr.p > 0) & (tr.q > 0)]
    out = {}
    for s in (0, 1):
        g = tr[tr.m == s].groupby('E', sort=True).q.sum()
        out[s] = (g.index.to_numpy(float), g.to_numpy(float))
    return out


def side_of(d):
    return BUY_AGGR if d > 0 else 1 - BUY_AGGR


def liquidations():
    rows = []
    for p in sorted(glob.glob(str(REC / '2026*.jsonl*'))):
        f = gzip.open(p, 'rt') if p.endswith('.gz') else open(p)
        for line in f:
            x = json.loads(json.loads(line)['raw'])
            x = x.get('data', x)
            o = x['o']
            if o['s'] == 'BTCUSDT':
                rows.append(dict(tf=float(o['T']), E=float(x['E']), d=1. if o['S'] == 'BUY' else -1., z=float(o['z'])))
    return pd.DataFrame(rows).sort_values('tf').reset_index(drop=True)


def clean_mask(t, pushes):
    """True where no forceOrder message was pushed in [t - 3 s, t + 4.1 s]."""
    p = np.sort(pushes)
    a, b = np.searchsorted(p, t - CLEAN[0], 'left'), np.searchsorted(p, t + CLEAN[1], 'right')
    return b == a


def match(L, G, E, M, pushes):
    """Per liquidation its sweep group size and K controls (same side, +-30 min, nearest in (log size, prior 1 s signed mid move))."""
    sets, st = [], dict(no_group=0, few_controls=0)
    for i, r in L.iterrows():
        gE, gq = G[side_of(r.d)]
        k = np.searchsorted(gE, r.tf - 2., 'left')
        k2 = np.searchsorted(gE, r.tf + 2., 'right')
        if k2 <= k:
            st['no_group'] += 1
            continue
        j = k + int(np.argmin(np.abs(gE[k:k2] - r.tf)))
        size = gq[j]
        prior = r.d * (mid_at(E, M, np.array([r.tf - 1.]))[0] - mid_at(E, M, np.array([r.tf - 1001.]))[0])
        a, b = np.searchsorted(gE, r.tf - WIN_MS), np.searchsorted(gE, r.tf + WIN_MS, 'right')
        cE, cq = gE[a:b], gq[a:b]
        ok = clean_mask(cE, pushes) & (np.abs(cE - r.tf) > CLEAN[1])
        cE, cq = cE[ok], cq[ok]
        if len(cE) < K:
            st['few_controls'] += 1
            continue
        cp = r.d * (mid_at(E, M, cE - 1.) - mid_at(E, M, cE - 1001.))
        dist = np.hypot(np.log(cq / size), (cp - prior) / 5.)
        pick = np.argsort(dist, kind='stable')[:K]
        sets.append(dict(i=int(i), T=r.tf, E=r.E, d=r.d, size=size, prior=prior, cT=cE[pick], cq=cq[pick]))
    return sets, st


def outcomes(E, M, t, d, delay):
    """Signed mid changes from t - 1 to t + HOR, and from t + delay to t + delay + HOR_A (delay = the message's arrival)."""
    base = mid_at(E, M, t - 1.)
    out = [d * (mid_at(E, M, t + h) - base) for h in HOR]
    a = t + delay
    ma = mid_at(E, M, a)
    out += [d * (mid_at(E, M, a + h) - ma) for h in HOR_A]
    return np.array(out)


def onsets(E, M):
    """Tokyo's onsets: a mid change after >= 300 ms without one; the signed move over its first 100 ms."""
    ch = np.flatnonzero(np.abs(np.diff(M)) > 1e-9) + 1
    Ec = E[ch]
    gap = np.r_[np.inf, np.diff(Ec)]
    on = Ec[gap >= ON_QUIET]
    pre = mid_at(E, M, on - 1.)
    mv = mid_at(E, M, on + 100.) - pre
    return on, mv


def read():
    require(not OUT_JSON.exists(), f'{OUT_JSON.name} exists (write-once)')
    rng = np.random.default_rng(SEED)
    E, M = book_states(tape('bookTicker'))
    G = agg_groups(tape('trade'))
    L_all = liquidations()
    pushes = L_all.E.to_numpy()
    L = L_all[(L_all.tf >= T_LO) & (L_all.tf < T_HI)].reset_index(drop=True)
    iso = (L.E - L.tf >= 900.).to_numpy()
    sets, st = match(L, G, E, M, pushes)
    names = [f'fill_{int(h)}' for h in HOR] + [f'after_msg_{int(h)}' for h in HOR_A]
    rows, labs, sid = [], [], []
    for s_, S in enumerate(sets):
        dl = S['E'] - S['T'] + TOKYO_MS
        rows.append(outcomes(E, M, np.array([S['T']]), S['d'], dl)[:, 0]); labs.append(1); sid.append(s_)
        for c in S['cT']:
            rows.append(outcomes(E, M, np.array([c]), S['d'], dl)[:, 0]); labs.append(0); sid.append(s_)
    Y, lab, sid = np.array(rows), np.array(labs), np.array(sid)
    okr = np.isfinite(Y).all(1)
    keep = np.isin(sid, np.unique(sid[(lab == 1) & okr])) & okr
    st['outcome_past_tape'] = int(len(np.unique(sid[(lab == 1) & ~okr])))
    Y, lab, sid = Y[keep], lab[keep], sid[keep]
    order = np.argsort(sid, kind='stable')
    parts = np.split(order, np.flatnonzero(np.diff(sid[order])) + 1)
    diff = Y[lab == 1].mean(0) - Y[lab == 0].mean(0)
    null = []
    for _ in range(N_NULL):
        pl = lab.copy()
        for g in parts:
            pl[g] = rng.permutation(lab[g])
        null.append(Y[pl == 1].mean(0) - Y[pl == 0].mean(0))
    p95 = np.quantile(np.abs(np.array(null)), .95, axis=0)
    tab = {nm: dict(liq_mean=round(float(Y[lab == 1, j].mean()), 2), liq_median=round(float(np.median(Y[lab == 1, j])), 2),
                    ctrl_mean=round(float(Y[lab == 0, j].mean()), 2), ctrl_median=round(float(np.median(Y[lab == 0, j])), 2),
                    diff=round(float(diff[j]), 2), null_p95=round(float(p95[j]), 2), beyond=bool(abs(diff[j]) > p95[j]),
                    liq_share_their_way=round(float((Y[lab == 1, j] > 0).mean()), 3), ctrl_share_their_way=round(float((Y[lab == 0, j] > 0).mean()), 3))
           for j, nm in enumerate(names)}
    # cascades
    Ls = L.sort_values('E')
    nxt_same = [bool(((Ls.E > r.E) & (Ls.E <= r.E + 3000.) & (Ls.d == r.d)).any()) for r in Ls.itertuples()]
    # big moves holding a liquidation
    on, mv = onsets(E, M)
    inwin = (on >= T_LO) & (on < T_HI) & (np.abs(mv) >= BIG)
    on, mv = on[inwin], mv[inwin]
    has = np.zeros(len(on), bool)
    for dv in (1., -1.):
        Tl = np.sort(L.tf[L.d == dv].to_numpy())
        m = np.sign(mv) == dv
        a, b = np.searchsorted(Tl, on[m] - 20., 'left'), np.searchsorted(Tl, on[m] + 100., 'right')
        has[m] = b > a
    res = dict(question='what does a Binance BTCUSDT liquidation do to the price, and is anything left once the late message arrives?',
               day=DAY, window_utc=['02:25', '08:00'], liquidations=dict(in_window=int(len(L)), isolated=int(iso.sum()),
                                                                          buys=int((L.d > 0).sum()), sells=int((L.d < 0).sum()),
                                                                          message_delay_ms_median=float(np.median(L.E - L.tf))),
               statuses=st, sets=int(len(parts)), controls_per_set=K, sweep_size_btc_median=float(np.median([S['size'] for S in sets])),
               outcomes_usd=tab, cascade_same_dir_3s=round(float(np.mean(nxt_same)), 3),
               big_moves=dict(onsets_5usd=int(len(on)), with_liquidation=int(has.sum()), share=round(float(has.mean()), 4) if len(on) else None),
               days_read=[DAY + ' 02:25-08:00Z (tape hours 02-08)'])
    OUT_JSON.write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))


def selftest():
    # book: mid 100 until 1000, then steps up by 1 at 1010, 1100, 1500 (a continuing move)
    E = np.array([0., 1010., 1100., 1500., 5000.])
    M = np.array([100., 101., 102., 103., 103.])
    require(mid_at(E, M, np.array([999., 1010., 1099., 20000.])).tolist() == [100., 101., 101., 103.], 'mid_at')
    o = outcomes(E, M, np.array([1005.]), 1., 0.)[:, 0]
    require(o[:6].tolist() == [0., 2., 2., 3., 3., 3.], f'outcomes from the fill {o[:6]}')
    o = outcomes(E, M, np.array([1005.]), -1., 0.)[:, 0]
    require(o[2] == -2., 'outcomes are signed by d')
    # clean: pushes at 10,000 keep controls in [5,900, 13,000] out (t - 3 s <= push <= t + 4.1 s)
    t = np.array([5800., 5900., 13000., 13100.])
    require(clean_mask(t, np.array([10000.])).tolist() == [True, False, False, True], 'clean window')
    # onsets: changes at 1010 (after >= 300 ms quiet: onset), 1100 (90 ms later: not), 1500 (400 ms later: onset)
    on, mv = onsets(E, M)
    require(on.tolist() == [1010., 1500.] and mv.tolist() == [2., 1.], f'onsets {on} {mv}')
    # matching: same side, never near a push, nearest in size. Exact-size groups sit only near the push (a matcher without the clean
    # window takes them); the first groups in time are far off in size (a matcher without the distance takes them)
    gE0 = np.arange(0., 3600000., 1000.)
    push = 1800000.
    q0 = np.full(len(gE0), 2.1)
    q0[(gE0 >= push - CLEAN[1]) & (gE0 <= push + CLEAN[0])] = 2.
    q0[:K] = .5
    G = {0: (gE0, q0), 1: (np.array([0.]), np.array([1.]))}
    Eb, Mb = np.array([0.]), np.array([100.])
    L = pd.DataFrame(dict(tf=[1799000.], E=[push], d=[1.], z=[2.]))
    sets, st = match(L, G, Eb, Mb, np.array([push]))
    require(len(sets) == 1 and sets[0]['size'] == 2. and len(sets[0]['cT']) == K and (sets[0]['cq'] == 2.1).all(), f'matching {sets} {st}')
    L2 = pd.DataFrame(dict(tf=[1800000.5], E=[1801000.], d=[-1.], z=[1.]))
    sets, st = match(L2, G, Eb, Mb, np.array([1801000.]))
    require(st['no_group'] == 1 and not sets, f'a sell with no sell group in its ms is a status: {st}')
    print('selftest ok')


if __name__ == '__main__':
    {'read': read, 'selftest': selftest}[sys.argv[1]]()
