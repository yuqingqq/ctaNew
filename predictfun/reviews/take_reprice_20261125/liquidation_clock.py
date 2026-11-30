"""Is the Binance move after the top taker's ahead fires timed like a liquidation? (USER 2026-11-30: "Then how do we get these
liquidation predictions? 我看有一些liquidation map, 这数据是怎么拿到的")

Binance's mark price updates on each whole second of its clock (markPrice@1s: E mod 1000 = 0-2 ms on 300 pushes, 11-30), and
liquidations fill right after it. Of the isolated liquidations recorded 11-30 02:24-04:20Z (data_collectors/liquidation_recorder.py:
the pushed order was the window's first, E - o.T >= 900 ms), 90% of 62 on BTCUSDT and 92% of 62 on ETHUSDT filled 50-300 ms into the
second (BTC median 132 ms). A uniform phase puts 25% there. Mark-price stop orders trigger on the same clock, so a move driven by
mark-triggered flow starts in that window.

Declared before the read. The window comes from the recorder only; no fire or move of the four days was looked at.
- Units: unique move onsets (day, onset ms, d). Onset = t + next_ms = the first best-price change their way on bookTicker E
  (public_score3_points, next_ms <= 300). Fires sharing an onset count once. Groups:
  - after the top taker's ahead fires (kind fire with y = 1: its group 2);
  - after nearby moments (the same fires shifted +-5..30 s, same d: the same regime);
  - after random moments.
- Statistic: the share of onsets whose E mod 1000 lies in W = [50, 300) ms; fires minus nearby (primary) and minus random.
- Null: the group label permuted within day over the pooled onsets, 1,000 draws; p = (1 + #null >= observed) / 1,001.
- Verdict (computed): CLOCKED if fires - nearby >= 5 points with p < 0.01 and fires higher on at least 3 of 4 days; else NOT_CLOCKED.
  If a share f of its sweeps were mark-triggered (90% in W) and the rest uniform, 5 points means f about 8 points above nearby's.
- Controls, before the real test (a failure refuses the read):
  - positive (must be CLOCKED): 20% of the fire onsets moved to phases drawn from the recorder's BTC / ETH liquidations;
  - negative (must be NOT_CLOCKED): the nearby onsets split at random into two groups of the fire and nearby sizes.
- Descriptive: 50 ms phase histograms per group; the fires' own t phase (Predict's clock, offset to Binance unknown); next_ms of the
  fire onsets inside and outside W.
Reading: CLOCKED means its ahead signal precedes mark-clock moves (liquidations or mark-price stops) more than the moves around it; the
forward label test with recorded liquidations (FINDINGS LIQUIDATION_SOURCES) then tells which. NOT_CLOCKED means its sweeps are no more
mark-timed than the moves around them, and liquidation prediction is unlikely to explain its groups 1-2.
Consumed days only (10-23, 10-31, 11-01, 11-02): reads the derived points table, no raw tape. The top taker's fires are on 10-31,
11-01 and 11-02 only (10-23 holds random moments), so the days clause needs all three fire days higher.

v2 (2026-11-30, after v1's read; supersedes liquidation_clock.json, which stays as provenance). v1's negative control split the nearby
onsets (1,353) at the fire size (1,799): one group was empty, its difference NaN, and NaN can never flag, so that control was vacuous.
v2 splits the random onsets of the fire days instead, and the test refuses an empty group or a non-finite difference. The random
comparison is restricted to the fire days. The rest is unchanged: window, statistic, null, verdict rule, positive control.

Usage: PF_SLOT=claude predictfun/research/run_light.sh liqclock -- python3 predictfun/reviews/take_reprice_20261125/liquidation_clock.py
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
P3 = REPO / 'data/predict_fun/research/take_reprice_20261125/public_score3_points.parquet'
REC = REPO / 'data/liquidations/binance_forceOrder'
OUT_JSON = H / 'liquidation_clock_v2.json'
DAYS = ['20261023', '20261031', '20261101', '20261102']
W_LO, W_HI, HIT = 50., 300., 300.
N_NULL, MIN_DIFF, P_MAX, MIN_DAYS = 1000, .05, .01, 3
CTRL_SHARE, SEED = .20, 20261130


def require(ok, msg):
    if not ok:
        raise SystemExit(f'REFUSED: {msg}')


def in_w(x):
    ph = np.mod(x, 1000.)
    return (ph >= W_LO) & (ph < W_HI)


def onsets(P):
    """Unique onsets per kind from points (day, t, d, kind, y, next_ms); statuses counted, never dropped silently."""
    out, st = {}, {}
    for kind, g in P.groupby('kind'):
        hit = (g.y.to_numpy() == 1) & np.isfinite(g.next_ms.to_numpy()) & (g.next_ms.to_numpy() <= HIT)
        require(((g.y.to_numpy() == 1) == hit).all(), f'{kind}: y = 1 rows without a move within {HIT:.0f} ms')
        h = g[hit].assign(onset=lambda z: z.t + z.next_ms)
        u = h.drop_duplicates(['day', 'onset', 'd']).reset_index(drop=True)
        out[kind] = u
        st[kind] = dict(points=len(g), moved=int(hit.sum()), no_move=int((~hit).sum()), onsets=len(u), shared=int(len(h) - len(u)))
    return out, st


def shares(days, w, lab):
    """Pooled share in W per label (1 / 0) and the per-day difference."""
    a, b = w[lab == 1].mean(), w[lab == 0].mean()
    per = {}
    for d in np.unique(days):
        m = days == d
        if (lab[m] == 1).any() and (lab[m] == 0).any():
            per[str(d)] = float(w[m & (lab == 1)].mean() - w[m & (lab == 0)].mean())
    return float(a), float(b), per


def test(A, B, rng, n_null=N_NULL):
    """A, B: frames with day and onset. Fires-like group A against B, the label permuted within day."""
    days = np.concatenate([A.day.to_numpy(), B.day.to_numpy()])
    w = np.concatenate([in_w(A.onset.to_numpy()), in_w(B.onset.to_numpy())]).astype(float)
    lab = np.concatenate([np.ones(len(A), int), np.zeros(len(B), int)])
    require(len(A) > 0 and len(B) > 0, f'a group is empty: {len(A)} / {len(B)}')
    sa, sb, per = shares(days, w, lab)
    diff = sa - sb
    require(np.isfinite(diff), f'difference not finite: {sa} / {sb}')
    idx = [np.flatnonzero(days == d) for d in np.unique(days)]
    null = np.empty(n_null)
    for k in range(n_null):
        perm = lab.copy()
        for ix in idx:
            perm[ix] = rng.permutation(lab[ix])
        null[k] = w[perm == 1].mean() - w[perm == 0].mean()
    p = float((1 + (null >= diff).sum()) / (1 + n_null))
    higher = sum(v > 0 for v in per.values())
    verdict = 'CLOCKED' if (diff >= MIN_DIFF and p < P_MAX and higher >= MIN_DAYS) else 'NOT_CLOCKED'
    return dict(n=[len(A), len(B)], share=[round(sa, 4), round(sb, 4)], diff=round(diff, 4), p=round(p, 4),
                null_p95=round(float(np.percentile(null, 95)), 4), days_higher=higher, per_day={k: round(v, 4) for k, v in per.items()},
                verdict=verdict)


def recorder_phases():
    """Fill ms within the second of the isolated BTCUSDT / ETHUSDT liquidations the recorder holds (forward data, 11-30 on)."""
    ph, n_all, t_max = [], 0, 0
    for p in sorted(glob.glob(str(REC / '2026*.jsonl*'))):
        f = gzip.open(p, 'rt') if p.endswith('.gz') else open(p)
        for line in f:
            x = json.loads(json.loads(line)['raw'])
            x = x.get('data', x)
            o = x['o']
            if o['s'] in ('BTCUSDT', 'ETHUSDT'):
                n_all += 1
                t_max = max(t_max, o['T'])
                if x['E'] - o['T'] >= 900:
                    ph.append(o['T'] % 1000)
    return np.array(ph, float), n_all, t_max


def hist50(x):
    return np.histogram(np.mod(x, 1000.), bins=20, range=(0, 1000))[0].tolist()


def with_phases(A, ph, share, rng):
    """A copy of A with a share of its onsets moved to phases drawn from ph, the second kept."""
    A = A.copy()
    k = rng.random(len(A)) < share
    A.loc[k, 'onset'] = np.floor(A.onset[k] / 1000.) * 1000. + rng.choice(ph, int(k.sum()))
    return A


def read():
    require(not OUT_JSON.exists(), f'{OUT_JSON.name} exists (write-once)')
    rng = np.random.default_rng(SEED)
    ph, n_rec, t_rec = recorder_phases()
    require(len(ph) >= 100, f'recorder holds {len(ph)} isolated BTC / ETH liquidations, need >= 100')
    P = pd.read_parquet(P3, columns=['day', 't', 'd', 'kind', 'y', 'next_ms'])
    require(sorted(P.day.unique()) == DAYS, f'days {sorted(P.day.unique())} differ from the consumed four')
    O, st = onsets(P)
    F, N, R = O['fire'], O['nearby'], O['random']
    fire_days = sorted(F.day.unique())
    R = R[R.day.isin(fire_days)].reset_index(drop=True)
    # controls first: the test must find planted mark-clock onsets and must not find a random split
    pos = test(with_phases(F, ph, CTRL_SHARE, rng), N, rng)
    require(len(R) > len(F), f'random onsets on the fire days ({len(R)}) do not exceed the fires ({len(F)})')
    perm = rng.permutation(len(R))
    neg = test(R.iloc[perm[:len(F)]], R.iloc[perm[len(F):]], rng)
    require(pos['verdict'] == 'CLOCKED', f'positive control not detected: {pos}')
    require(neg['verdict'] == 'NOT_CLOCKED', f'negative control flagged: {neg}')
    vs_near, vs_rand = test(F, N, rng), test(F, R, rng)
    fw = in_w(F.onset.to_numpy())
    res = dict(
        question='is the Binance move after the top taker\'s ahead fires timed like a liquidation (50-300 ms into Binance\'s second)?',
        window_ms=[W_LO, W_HI], uniform_share=round((W_HI - W_LO) / 1000., 3),
        recorder=dict(isolated_btc_eth=len(ph), all_btc_eth=n_rec, in_window=round(float(in_w(ph).mean()), 3),
                      as_of_ms=int(t_rec)),
        statuses=st, fire_days=fire_days, random_onsets_on_fire_days=len(R), controls=dict(positive=pos, negative=neg),
        supersedes='liquidation_clock.json (v1: its negative control was vacuous, one group empty)',
        vs_nearby=vs_near, vs_random=vs_rand, verdict=vs_near['verdict'],
        hist50=dict(fire=hist50(F.onset.to_numpy()), nearby=hist50(N.onset.to_numpy()), random=hist50(R.onset.to_numpy()),
                    recorder_btc_eth=hist50(ph), fire_t_predict_clock=hist50(P.t[P.kind == 'fire'].to_numpy())),
        fire_next_ms_median=dict(in_window=round(float(np.median(F.next_ms[fw])), 1) if fw.any() else None,
                                 outside=round(float(np.median(F.next_ms[~fw])), 1) if (~fw).any() else None),
        days_read=DAYS)
    OUT_JSON.write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('statuses', 'vs_nearby', 'vs_random', 'verdict', 'fire_next_ms_median')}, indent=1))
    print('controls', pos['verdict'], pos['diff'], neg['verdict'], neg['diff'])
    print('hist50', json.dumps(res['hist50']))


def selftest():
    rng = np.random.default_rng(1)

    def frame(n, days, phase=None):
        sec = rng.integers(0, 80000, n) * 1000.
        ph = rng.uniform(0, 1000, n) if phase is None else phase
        return pd.DataFrame(dict(day=rng.choice(days, n), onset=sec + ph))
    days = np.array(DAYS)
    # uniform against uniform: not clocked
    r = test(frame(2000, days), frame(8000, days), rng, 300)
    require(r['verdict'] == 'NOT_CLOCKED', f'uniform flagged: {r}')
    # 30% of A in the window's liquidation shape: clocked, and the positive-control path finds 20%
    liq = rng.normal(140, 50, 4000).clip(40, 320)
    A = frame(2000, days)
    A = with_phases(A, liq, .30, rng)
    r = test(A, frame(8000, days), rng, 300)
    require(r['verdict'] == 'CLOCKED' and r['diff'] > .15, f'planted phases missed: {r}')
    # a large pooled effect from two days, the other two slightly below: refused by the days clause alone
    B = frame(8000, days)
    A = frame(2000, days)
    two = A.day.isin(DAYS[:2]).to_numpy()
    sec = np.floor(A.onset / 1000.) * 1000.
    inside = rng.random(len(A)) < .20
    rest = np.where(inside, rng.uniform(W_LO, W_HI, len(A)), np.mod(rng.uniform(W_HI, 1050., len(A)), 1000.))
    A['onset'] = sec + np.where(two, 150., rest)
    r = test(A, B, rng, 300)
    require(r['diff'] >= MIN_DIFF and r['p'] < P_MAX and r['days_higher'] == 2, f'two-day case not built: {r}')
    require(r['verdict'] == 'NOT_CLOCKED', f'a two-day effect passed: {r}')
    # onsets: shared onsets count once, y = 1 without a move is refused
    P = pd.DataFrame(dict(day=['20261023'] * 4, t=[1000., 1010., 5000., 9000.], d=[1., 1., 1., -1.], kind=['fire'] * 4,
                          y=[1, 1, 0, 1], next_ms=[100., 90., np.inf, 20.]))
    O, st = onsets(P)
    require(st['fire'] == dict(points=4, moved=3, no_move=1, onsets=2, shared=1), f'onset counts {st}')
    bad = P.assign(next_ms=[100., 90., np.inf, 400.])
    try:
        onsets(bad)
        require(False, 'y = 1 beyond 300 ms was accepted')
    except SystemExit as e:
        require('without a move within 300 ms' in str(e), f'wrong refusal: {e}')
    require(in_w(np.array([1049.9, 1050., 1299.9, 1300.]).astype(float)).tolist() == [False, True, True, False], 'window edges')
    # known-bad: an empty group is refused, never read as "not clocked"
    try:
        test(frame(100, days), frame(100, days).iloc[:0], rng, 10)
        require(False, 'an empty group was accepted')
    except SystemExit as e:
        require('a group is empty' in str(e), f'wrong refusal: {e}')
    print('selftest ok')


if __name__ == '__main__':
    {'read': read, 'selftest': selftest}[sys.argv[1]]()
