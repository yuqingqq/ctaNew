"""Is the first aggressive print of a Binance sweep a faster signal than the move itself, and do the top taker's fires sit on it?
(USER 2026-11-30: "看扫单第一笔触发 是不是这个信号更快 此外我们修正时间以后 是不是和mark price更新时间 也就是liquidation时间有更高的
相关性")

Declared before the read; four consumed days (the top taker's fires are on 10-31, 11-01, 11-02).
- Book: Binance futures bookTicker, the last state per E ms. A move their way (direction d) is any best price changing in d, as
  fire_breakdown.next_move. Trades: aggressor groups (aggressor_sequence.groups: one side's trades in one E ms).
- Sweep start at tau, direction d: an aggressor group their way at tau with no move their way in (tau - 300, tau], that leaves the far best
  price standing through tau + 1 ms (so it comes before the move), and with no qualifying group of its variant in the 300 ms before.
  Variants: size >= 0.1 / 0.5 / 1.0 BTC (S01, S05, S10); share of the far best level before tau >= 25% / 50% (F25, F50).
- Per variant: events a day, the move within 150 / 300 ms (precision), the lead (move - tau) on hits, the share of hits with a lead of
  25 ms or more. Statuses, never dropped silently: in a trade-id gap, without a book hour, label past the day's end.
  Verdict per variant (computed): FASTER_AND_PRECISE if precision (300 ms) >= 28% (the public score's top 1%) and the median lead on hits
  >= 25 ms; FASTER_NOT_PRECISE if the lead holds but not the precision; NOT_FASTER otherwise.
- Coincidence with its fires: t = settlement - 184 ms (= Accepted - 33; its send is about t + 8 with a quiet intake; clocks aligned to
  about +-20 ms). The share of its ahead fires (groups 1 + 2) with an event of the variant in [t - 20, t + 30], against their
  look-alikes (signal_vs_noise.match, five per fire) and random moments. Null: the fire label permuted within each matched set, 200
  draws. The hit rate of events in such windows against all events. Readout ON_SWEEP_STARTS (computed) for a variant if at least half
  of its group-2 fires have an event in the window and the fires-minus-look-alikes difference exceeds the null's 95th percentile.
- The mark-price clock (USER): the phase within Binance's second (mod 1000 ms; Predict's clock, offset about +-20 ms) of its corrected
  send (t + 8) and acceptance (t + 33), ahead fires and group 2, and of the events (Binance's clock): the share in [50, 300) ms
  (LIQUIDATION_CLOCK's window) against 25%, and 50 ms histograms.
- Controls: the detector on a synthetic tape (an event that leaves the level, a group that empties it in its own ms, a group after a
  move, a second group within 300 ms, the other side) must give exactly the planted events; pseudo-fires placed 8 ms before real events
  must all coincide; mutants of the window, the quiet rule, the first rule and the side must fail the selftest.
Usage: PF_SLOT=claude predictfun/research/run_light.sh <tag> -- python3 predictfun/reviews/take_reprice_20261125/sweep_start.py
       selftest | read
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import aggressor_sequence as AS  # noqa: E402
import fire_events as FE  # noqa: E402

DC, C, WT, SVN = AS.DC, AS.C, AS.WT, AS.SVN
DAYS = AS.DAYS
OUT_JSON = H / 'sweep_start.json'
QUIET, HIT, HIT2, MIN_LEAD, LEAD_OK, PREC_OK = 300., 300., 150., 2., 25., .28
WIN = (-20., 30.)
SEND_OFF, ACC_OFF = 8., 33.
VARIANTS = {'S01': ('size', .1), 'S05': ('size', .5), 'S10': ('size', 1.), 'F25': ('frac', .25), 'F50': ('frac', .5)}
N_NULL, SEED, PH_LO, PH_HI = 200, 20261130, 50., 300.


def day_book(day):
    """The day's bookTicker as the last state per E ms (hour files concatenated; the prepended 2 s tails dropped) and the hours held."""
    parts, hours = [], []
    for h, bk in DC.book_hours(day):
        st = FE.collapse(*bk)
        parts.append(np.column_stack(st))
        hours.append(h)
    B = np.concatenate(parts)
    o = np.argsort(B[:, 0], kind='stable')
    B = B[o]
    last = np.r_[B[1:, 0] != B[:-1, 0], True]
    B = B[last]
    return tuple(B[:, j] for j in range(5)), hours


def move_times(E, bid, ask):
    """Times of best-price changes up (d = +1) and down (d = -1), as fire_breakdown.next_move."""
    db, da = np.diff(bid), np.diff(ask)
    return {1.: E[1:][(db > 1e-6) | (da > 1e-6)], -1.: E[1:][(db < -1e-6) | (da < -1e-6)]}


def detect(gE, gq, d, book, mv, variant):
    """Sweep starts of one variant for direction d from its-way aggressor groups (gE, gq): (tau, size, frac, far, lead)."""
    E, bid, bq, ask, aq = book
    far = aq if d > 0 else bq
    Em = mv[d]
    k = np.searchsorted(Em, gE, 'left')
    prev = np.where(k > 0, Em[np.maximum(k - 1, 0)], -np.inf)
    nxt = np.where(k < len(Em), Em[np.minimum(k, len(Em) - 1)], np.inf)
    j = np.searchsorted(E, gE, 'left') - 1
    fz = np.where(j >= 0, far[np.maximum(j, 0)], np.nan)
    frac = gq / fz
    kind, thr = VARIANTS[variant]
    q = (gq >= thr) if kind == 'size' else (frac >= thr)
    qi = np.flatnonzero(q)
    first = np.zeros(len(gE), bool)
    if len(qi):
        tq = gE[qi]
        first[qi] = np.r_[True, np.diff(tq) >= QUIET]
    lead = nxt - gE
    ok = q & first & (gE - prev >= QUIET) & (lead >= MIN_LEAD) & np.isfinite(fz)
    return pd.DataFrame(dict(tau=gE[ok], size=gq[ok], frac=frac[ok], far=fz[ok], lead=lead[ok], d=d))


def day_events(day, G, book, mv, gaps, hours):
    out = []
    day0 = float(WT.OD_day_ms(day))
    for d in (1., -1.):
        s = int(AS.its_side(d))
        gE, gq = G[s]
        for v in VARIANTS:
            ev = detect(gE, gq, d, book, mv, v)
            ev['variant'] = v
            gap = np.zeros(len(ev), bool)
            for lo, hi in gaps:
                gap |= (ev.tau.to_numpy() - QUIET <= hi) & (ev.tau.to_numpy() + HIT >= lo)
            hr = ((ev.tau.to_numpy() - day0) // 3600000).astype(int)
            hr2 = ((ev.tau.to_numpy() + HIT - day0) // 3600000).astype(int)
            nob = ~np.isin(hr, hours) | (~np.isin(hr2, hours) & (hr2 < 24))
            lab = ev.tau.to_numpy() + HIT > day0 + 86400000. - 1.
            ev['status'] = np.where(gap, 'tape_gap', np.where(nob, 'no_book', np.where(lab, 'label_censored', 'ok')))
            out.append(ev)
    E = pd.concat(out, ignore_index=True)
    E['day'] = day
    return E


def coincide(t, d, ev, lo=WIN[0], hi=WIN[1]):
    """Per point: an event of the same direction in [t + lo, t + hi]; the nearest event offset (tau - t) within +-100 ms."""
    has = np.zeros(len(t), bool)
    near = np.full(len(t), np.nan)
    for dv in (1., -1.):
        m = d == dv
        if not m.any():
            continue
        tau = np.sort(ev.tau.to_numpy()[ev.d.to_numpy() == dv])
        if not len(tau):
            continue
        a, b = np.searchsorted(tau, t[m] + lo, 'left'), np.searchsorted(tau, t[m] + hi, 'right')
        has[m] = b > a
        k = np.searchsorted(tau, t[m])
        cand = np.stack([tau[np.clip(k - 1, 0, len(tau) - 1)], tau[np.clip(k, 0, len(tau) - 1)]]) - t[m]
        best = cand[np.argmin(np.abs(cand), 0), np.arange(cand.shape[1])]
        near[m] = np.where(np.abs(best) <= 100., best, np.nan)
    return has, near


def phase_read(x):
    ph = np.mod(x, 1000.)
    h = np.histogram(ph, bins=20, range=(0, 1000))[0]
    share = float(((ph >= PH_LO) & (ph < PH_HI)).mean()) if len(ph) else None
    z = (share - .25) / np.sqrt(.25 * .75 / len(ph)) if len(ph) else None
    return dict(n=int(len(ph)), share_50_300=share, z_vs_uniform=None if z is None else float(z),
                hist50_pct=[round(100. * v / max(len(ph), 1), 2) for v in h])


def read():
    C.require(not OUT_JSON.exists(), f'{OUT_JSON.name} exists (write-once)')
    rng = np.random.default_rng(SEED)
    X, _, info = AS.load_points()
    C.require(sorted(X.day.unique()) == list(DAYS), 'days differ from the consumed four')
    Fi, Ct = SVN.match(X)
    okm = (Ct >= 0).all(1)
    Fi, Ct = Fi[okm], Ct[okm]
    t_all, d_all, day_all = X.t.to_numpy(float), X.d.to_numpy(float), X.day.to_numpy()
    EV, has, near, tapes = [], {v: np.zeros(len(X), bool) for v in VARIANTS}, {v: np.full(len(X), np.nan) for v in VARIANTS}, {}
    for day in DAYS:
        tr, gaps, tinfo = AS.tape_frame(day)
        G = AS.groups(tr)
        del tr
        book, hours = day_book(day)
        mv = move_times(book[0], book[1], book[3])
        ev = day_events(day, G, book, mv, gaps, hours)
        del G, book
        tapes[day] = dict(tape=tinfo, book_hours=len(hours))
        m = day_all == day
        for v in VARIANTS:
            e = ev[(ev.variant == v) & (ev.status == 'ok')]
            h_, n_ = coincide(t_all[m], d_all[m], e)
            has[v][m], near[v][m] = h_, n_
        EV.append(ev)
        C.require(AS.TM.F.rss_mib() < AS.TM.F.RSS_GUARD_MIB, 'RSS over the self-guard')
        print(f'{day}: {len(ev)} events', flush=True)
    EV = pd.concat(EV, ignore_index=True)
    res = dict(question='is the first aggressive print of a Binance sweep a faster signal than the move, and do the top taker\'s fires '
                        'sit on it?', days=list(DAYS), points=info, tapes=tapes, window_ms=list(WIN), send_offset_ms=SEND_OFF)
    # per variant: rate, precision, lead
    var = {}
    for v in VARIANTS:
        e = EV[EV.variant == v]
        st = e.status.value_counts().to_dict()
        ok = e[e.status == 'ok']
        hit = ok.lead <= HIT
        lead_h = ok.lead[hit]
        prec, med = float(hit.mean()), float(lead_h.median()) if hit.any() else 0.
        verdict = ('FASTER_AND_PRECISE' if prec >= PREC_OK and med >= LEAD_OK else
                   'FASTER_NOT_PRECISE' if med >= LEAD_OK else 'NOT_FASTER')
        far_bins = pd.cut(ok.far, [0, .5, 2., 5., np.inf])
        var[v] = dict(statuses={k: int(x) for k, x in st.items()}, events=int(len(ok)), per_day=round(len(ok) / len(DAYS), 1),
                      precision_300=round(prec, 4), precision_150=round(float((ok.lead <= HIT2).mean()), 4),
                      lead_on_hits_ms=[round(float(x), 1) for x in np.percentile(lead_h, [25, 50, 75])] if hit.any() else None,
                      hits_lead_25_plus=round(float((lead_h >= LEAD_OK).mean()), 4) if hit.any() else None,
                      precision_by_far_btc={str(k): dict(n=int((far_bins == k).sum()), precision=round(float(hit[far_bins == k].mean()), 4))
                                            for k in far_bins.cat.categories if (far_bins == k).any()},
                      verdict=verdict)
    res['variants'] = var
    # coincidence with its fires
    kind, y = X.kind.to_numpy(), X.y.to_numpy()
    sets = np.concatenate([np.arange(len(Fi)), np.repeat(np.arange(len(Fi)), Ct.shape[1])])
    idx = np.concatenate([Fi, Ct.ravel()])
    lab = np.concatenate([np.ones(len(Fi), int), np.zeros(Ct.size, int)])
    order = np.argsort(sets, kind='stable')
    parts = np.split(order, np.flatnonzero(np.diff(sets[order])) + 1)
    ra = np.flatnonzero(kind == 'random')
    co = {}
    for v in VARIANTS:
        hv = has[v][idx].astype(float)
        diff = hv[lab == 1].mean() - hv[lab == 0].mean()
        null = []
        for _ in range(N_NULL):
            pl = lab.copy()
            for g in parts:
                pl[g] = rng.permutation(lab[g])
            null.append(hv[pl == 1].mean() - hv[pl == 0].mean())
        p95 = float(np.quantile(null, .95))
        g2 = Fi[y[Fi] == 1]
        g1 = Fi[y[Fi] == 0]
        nz = near[v][Fi]
        sw = has[v][g2].mean()
        co[v] = dict(fires=round(float(has[v][Fi].mean()), 4), group2=round(float(sw), 4), group1=round(float(has[v][g1].mean()), 4),
                     lookalikes=round(float(has[v][Ct.ravel()].mean()), 4), random=round(float(has[v][ra].mean()), 4),
                     diff=round(float(diff), 4), null_p95=round(p95, 4),
                     nearest_offset_ms_fires=[round(float(x), 1) for x in np.nanpercentile(nz, [10, 25, 50, 75, 90])] if np.isfinite(nz).any() else None,
                     move_rate_fires_with_event=round(float(y[Fi][has[v][Fi]].mean()), 4) if has[v][Fi].any() else None,
                     move_rate_lookalikes_with_event=round(float(y[Ct.ravel()][has[v][Ct.ravel()]].mean()), 4) if has[v][Ct.ravel()].any() else None,
                     on_sweep_starts=bool(sw >= .5 and diff > p95))
    res['coincidence'] = co
    res['fires'] = dict(ahead=int(len(Fi)), group2=int((y[Fi] == 1).sum()), lookalikes=int(Ct.size), random=int(len(ra)))
    # the mark-price clock
    g2 = Fi[y[Fi] == 1]
    res['mark_clock'] = dict(
        send_all=phase_read(t_all[Fi] + SEND_OFF), send_group2=phase_read(t_all[g2] + SEND_OFF),
        accepted_all=phase_read(t_all[Fi] + ACC_OFF), accepted_group2=phase_read(t_all[g2] + ACC_OFF),
        random_t=phase_read(t_all[ra]),
        events_S05=phase_read(EV.tau[(EV.variant == 'S05') & (EV.status == 'ok')].to_numpy()),
        events_S05_hits=phase_read(EV.tau[(EV.variant == 'S05') & (EV.status == 'ok') & (EV.lead <= HIT)].to_numpy()))
    res['days_read'] = list(DAYS)
    OUT_JSON.write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('variants', 'coincidence', 'fires')}, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'hist50_pct'} for k, v in res['mark_clock'].items()}, indent=1))


def selftest():
    # a synthetic book: ask 100 (3 BTC) moving up at 1030, 2000, 3000 and 4500; the bid never moves
    E = np.array([0., 1000., 1030., 2000., 3000., 4500., 6000.])
    bid, bq = np.full(7, 99.9), np.full(7, 5.)
    ask = np.array([100., 100., 100.1, 100.2, 100.3, 100.4, 100.4])
    aq = np.array([3., 2., 4., 4., 4., 4., 4.])
    book = (E, bid, bq, ask, aq)
    mv = move_times(E, bid, ask)
    C.require(mv[1.].tolist() == [1030., 2000., 3000., 4500.] and not len(mv[-1.]), f'move times {mv}')
    # buy groups, each excluded by one rule only:
    #   1000 the event (lead 30); 1100 not first and not quiet; 2000 empties in its own ms (lead 0); 3100 first but 100 ms after a
    #   move (the quiet rule alone); 4000 an event whose move comes 500 ms later (a miss); 4200 quiet but 200 ms after 4000 (the first
    #   rule alone); 5000 under every size
    gE = np.array([1000., 1100., 2000., 3100., 4000., 4200., 5000.])
    gq = np.array([1., 1., 2., 1., 1., 1., .05])
    ev = detect(gE, gq, 1., book, mv, 'S05')
    C.require(ev.tau.tolist() == [1000., 4000.] and ev.lead.tolist() == [30., 500.], f'detector S05: {ev.to_dict("list")}')
    ev = detect(gE, gq, 1., book, mv, 'F25')
    C.require(ev.tau.tolist() == [1000., 4000.] and np.allclose(ev.frac, [1 / 3, .25]), f'detector F25: {ev.to_dict("list")}')
    C.require(detect(gE, gq, 1., book, mv, 'F50').empty, 'F50 kept a group that is not first, not quiet or empties the level')
    C.require(detect(gE, gq, 1., book, mv, 'S10').tau.tolist() == [1000., 4000.], 'S10')
    # the side convention: a buyer-taker trade has m = 0 and consumes the asks (d = +1)
    C.require(int(AS.its_side(1.)) == DC.BUY_AGGR == 0 and int(AS.its_side(-1.)) == 1, 'its_side convention')
    # coincidence: an event at tau is in a point's window iff t in [tau - 30, tau + 20]; same direction only
    evs = pd.DataFrame(dict(tau=[1000., 5000.], d=[1., -1.]))
    t = np.array([992., 4992., 992., 970., 1020., 969., 1021.])
    d = np.array([1., -1., -1., 1., 1., 1., 1.])
    h, n = coincide(t, d, evs)
    C.require(h.tolist() == [True, True, False, True, True, False, False] and n[0] == 8. and n[1] == 8., f'coincidence {h} {n}')
    # phase readout
    r = phase_read(np.array([1050., 2299.9, 3300., 4999.]))
    C.require(r['share_50_300'] == .5 and r['n'] == 4, f'phase {r}')
    print('selftest ok')


if __name__ == '__main__':
    {'read': read, 'selftest': selftest}[sys.argv[1]]()
