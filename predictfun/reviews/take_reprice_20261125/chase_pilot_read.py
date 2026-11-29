"""Stage 4 of the chase live pilot, run 1: research's read of Tokyo's first signed run (pmmmrust d489282; data 0c0b144, pilot1/).
USER 2026-11-29: "Ok read the new commits". P-2026-005; research reads Tokyo's record and sends nothing. Committed before use.
Stages (outputs write-once; results chase_pilot_read_<tag>_<stage>.json here: counts, times, shares and cents relative to each order's limit;
no limits, thresholds or margins):
  orders <pilot dir> <tag>     Tokyo's question 1, why no BUY matched.
     - Every chase BUY in probe.jsonl: its decision, send, HTTP answer, the venue's acceptance and end (the wallet's venue stamps), and the
       match attempt (the order's removal lock: the acceptance + the venue's 150 ms delay). Tokyo's receipt numbers are recomputed and must
       reproduce.
     - Tokyo's own Predict book for the order's market (books.jsonl.gz) at four instants:
       - the frame the decision knew (received by the decision; the order plan's book must be a recorded frame);
       - the last frame stamped by the acceptance, and the last by the match attempt (venue clock);
       - the frame received 1 s after the decision.
       At each: the shares within the order's limit and the side's best price. An Up BUY takes Up asks; a Down BUY takes Up bids at
       100 - bid, the book's Up-equivalent convention, as the port priced it.
     - Classes:
       - GONE_BEFORE_ACCEPT: nothing within the limit by the acceptance;
       - GONE_IN_HOLD: some at the acceptance, none at the match attempt;
       - PRESENT_AT_MATCH: some at the match attempt, so NoMarketMatch is unexplained;
       - NO_ACCEPTANCE: no venue acceptance (a status, never dropped).
     - Controls: a copy of each BUY with its limit at the match attempt's best must classify PRESENT_AT_MATCH; a copy without its acceptance
       must be NO_ACCEPTANCE.
  silence <pilot dir> <tag>    Tokyo's question 2, the Predict silence that stopped the run.
     - Tokyo's side: its Predict frame gaps (by receipt) and its last frame, and Binance's frames inside the silence.
     - This server's own Predict collector (the same venue feed, recorded in us-east-1) over the same minutes: its frames for the markets
       Tokyo followed, by receipt and by venue stamp.
     - The reading: frames stamped inside Tokyo's silence mean the venue was publishing (Tokyo's socket); none means the venue was silent.
  decisions <pilot dir> <tag>  research's frozen model on every live row: the at-frame prediction and MOVE exactly, and the line re-derived
     in Pilot::decide's order (chase_tokyo_shadow.scores_and_line, with its known-bad control). The actions are the BUYs sent. The port's D
     columns' decisions are shown beside them.
  exits <pilot dir> <tag> <day>  the frozen line's exits on one forward day (11-20..26, consumed by this line), with this run's acceptance
     delays in place of the probes' (chase_forward_bigmove's exits and its L0 / L10 / L25 parity). The probes' settlement delays and SELL
     acceptance are kept, as no BUY filled here.
  reprice <pilot dir> <tag>    the frozen line's readings:
     - R_PILOT: every action takes this run's delays;
     - R_PILOT_BURST: matched on the Binance burst in the 200 ms after the send (chase_forward_bigmove's strata rule; the run's BUYs'
       covariates from Tokyo's own Binance stream);
     - 200 seeded draws each, and the price by delay.
Usage: PF_SLOT=claude predictfun/research/run_light.sh <tag> -- python3 predictfun/reviews/take_reprice_20261125/chase_pilot_read.py <stage> ...
"""
import bisect
import collections
import datetime as dt
import re
import gzip
import json
import resource
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import chase_forward as CF  # noqa: E402
import chase_forward_bigmove as CFB  # noqa: E402
import chase_forward_latency as CFL  # noqa: E402
import chase_forward_tokyo as CFT  # noqa: E402
import chase_move_size as CMS  # noqa: E402
import chase_tokyo_replay_fixes as CTRF  # noqa: E402
import chase_tokyo_shadow as CTS  # noqa: E402

E, EF, C, TR = CF.E, CF.EF, CF.C, CF.TR
REPO = H.parents[2]
OUT = CF.FOUT / 'exits_pilot'
SEL = CFB.SEL
DELAY_MS = 150.
COLLECTOR = REPO / 'data' / 'predict_fun' / 'runs' / '20261021T162823Z_0dd45f2d5a' / 'predict_ws'
SHADOW_ROWS = CTS.OUT / 'shadow_20261128' / 'research_rows_20261128.parquet'
AROUND_MS = 60000.
DRAWS, SEED = 200, 20261129
# Tokyo's receipt (pmmmrust d489282), as written there
TOKYO = dict(buys=20, ended='NotAccepted(NoMarketMatch)', accept_to_end=(150., 152.), send_to_accept_median=140., send_to_accept_range=(54., 1064.),
             send_to_http_median=185., down=11, up=9, usdt=(2.01, 2.48), decision_points=81791, actions=20, silent_ms=5895.)
CLASSES = ('GONE_BEFORE_ACCEPT', 'GONE_IN_HOLD', 'PRESENT_AT_MATCH', 'NO_ACCEPTANCE')


def res_fp(tag, stage):
    return H / f'chase_pilot_read_{tag}_{stage}.json'


def fresh(fp):
    C.require(not fp.exists(), f'{fp.name} exists (write-once)')


# ------------------------------------------------------------------------------------------------------------------ Tokyo's record
def probe(pilot):
    with open(Path(pilot) / 'probe.jsonl') as fh:
        return [(r['kind'], int(r['recv_ns']), r['v']) for r in map(json.loads, fh) if r]


def buys(pilot):
    """The chase BUYs of probe.jsonl, each joined to its order plan, in the order sent."""
    P = probe(pilot)
    plans = {v['hash']: v for k, _, v in P if k == 'taker_buy_plan'}
    out = []
    for k, _, v in P:
        if k != 'chase_order':
            continue
        L, w = v['leg'], v['leg']['wallet']
        C.require(v['kind'] == 'BUY' and L['side'] == 'BUY' and not L['dry'], 'a chase order that is not a signed BUY')
        pl = plans.get(L['hash'])
        C.require(pl is not None, 'a BUY without its order plan')
        acc = [e for e in w['events'] if e[0] == 'Accepted']
        end = [e for e in w['events'] if e[0] != 'Accepted']
        cr = L['create'].get('Created') if isinstance(L['create'], dict) else None
        out.append(dict(n=int(pl['chase_buy']), market=int(L['market']), outcome=str(L['outcome']), limit=int(L['limit']), usdt=float(L['usdt']),
                        decided_ns=int(L['decided_ns']), tick_recv_ns=int(pl['tick_recv_ns']), sent_ns=int(L['sent_ns']), answered_ns=int(L['answered_ns']),
                        accepted_ms=float(acc[0][1]) if acc else None, ended_ms=float(end[0][1]) if end else None, ended=str(w['ended']),
                        lock_ms=float(cr['locked_until_ms']) if cr and cr.get('locked_until_ms') is not None else None,
                        accept_to_end_ms=L['timing'].get('accept_to_end_ms'), filled=float(L['amount_filled']), plan_book=pl['book']))
    return sorted(out, key=lambda b: b['n'])


def reproduce(B):
    """Tokyo's receipt numbers, recomputed from the raw record; refuses if any differs."""
    sa = [b['accepted_ms'] - b['sent_ns'] / 1e6 for b in B if b['accepted_ms'] is not None]
    sh = [(b['answered_ns'] - b['sent_ns']) / 1e6 for b in B]
    ae = [float(b['accept_to_end_ms']) for b in B if b['accept_to_end_ms'] is not None]
    us = [b['usdt'] for b in B]
    got = dict(buys=len(B), ended_all=sum(b['ended'] == TOKYO['ended'] for b in B), accept_to_end=[min(ae), max(ae)], send_to_accept_median=float(np.median(sa)),
               send_to_accept_range=[min(sa), max(sa)], send_to_http_median=float(np.median(sh)), down=sum(b['outcome'] == 'Down' for b in B),
               up=sum(b['outcome'] == 'Up' for b in B), usdt=[min(us), max(us)], filled_shares=sum(b['filled'] for b in B))
    ok = dict(buys=got['buys'] == TOKYO['buys'], ended=got['ended_all'] == TOKYO['buys'],
              accept_to_end=TOKYO['accept_to_end'][0] <= min(ae) and max(ae) <= TOKYO['accept_to_end'][1],
              send_to_accept_median=abs(got['send_to_accept_median'] - TOKYO['send_to_accept_median']) <= .5,
              send_to_accept_range=all(abs(a - b) <= .5 for a, b in zip(got['send_to_accept_range'], TOKYO['send_to_accept_range'])),
              send_to_http_median=abs(got['send_to_http_median'] - TOKYO['send_to_http_median']) <= .5,
              sides=got['down'] == TOKYO['down'] and got['up'] == TOKYO['up'],
              usdt=all(abs(a - b) < .005 for a, b in zip(got['usdt'], TOKYO['usdt'])), no_fill=got['filled_shares'] == 0.)
    C.require(all(ok.values()), f"Tokyo's receipt numbers do not reproduce: {ok} {got}")
    return dict(recomputed=got, reproduced=ok)


def book_frames(pilot):
    """Tokyo's Predict book frames -> ({market: frames sorted by receipt}, every frame's receipt sorted, topic counts).
    A frame: (stamp_ms, recv_ns, asks [(cents, shares)], bids [(cents, shares)])."""
    F, allrecv, topics = collections.defaultdict(list), [], collections.Counter()
    with gzip.open(Path(pilot) / 'books.jsonl.gz', 'rt') as fh:
        for ln in fh:
            recv, _mono, raw = json.loads(ln)
            m = json.loads(raw)
            tp = str(m.get('topic', ''))
            topics[tp.split('/')[0] or str(m.get('type'))] += 1
            allrecv.append(int(recv))
            if tp.startswith('predictOrderbook/') and isinstance(m.get('data'), dict):
                d = m['data']
                lv = lambda xs: [(int(round(float(p) * 100)), float(s)) for p, s in xs]  # noqa: E731
                F[int(tp.split('/')[1])].append((float(d['updateTimestampMs']), int(recv), lv(d.get('asks', [])), lv(d.get('bids', []))))
    for k in F:
        F[k].sort(key=lambda f: f[1])
    return F, np.array(sorted(allrecv), np.int64), dict(topics)


def side_state(frame, outcome, limit):
    """(the side's best price in cents or None, the shares within the limit) in the Up-equivalent book."""
    _, _, asks, bids = frame
    if outcome == 'Up':
        best = min((p for p, s in asks if s > 0), default=None)
        return best, float(sum(s for p, s in asks if s > 0 and p <= limit))
    C.require(outcome == 'Down', f'an outcome other than Up / Down: {outcome}')
    bb = max((p for p, s in bids if s > 0), default=None)
    return (None if bb is None else 100 - bb), float(sum(s for p, s in bids if s > 0 and 100 - p <= limit))


def by_receipt(fs, t_ns):
    i = bisect.bisect_right([f[1] for f in fs], t_ns) - 1
    return fs[i] if i >= 0 else None


def by_stamp(fs, t_ms):
    """The last frame stamped at or before t_ms (the latest received among equal stamps)."""
    best = None
    for f in fs:
        if f[0] <= t_ms and (best is None or (f[0], f[1]) > (best[0], best[1])):
            best = f
    return best


def classify(acc_ms, s_acc, s_match):
    if acc_ms is None:
        return 'NO_ACCEPTANCE'
    if s_match > 0:
        return 'PRESENT_AT_MATCH'
    return 'GONE_IN_HOLD' if s_acc > 0 else 'GONE_BEFORE_ACCEPT'


def read_buy(b, fs):
    """One BUY against Tokyo's book frames of its market."""
    f_dec = by_receipt(fs, b['decided_ns'])
    f_1s = by_receipt(fs, b['decided_ns'] + 1_000_000_000)
    f_acc = by_stamp(fs, b['accepted_ms']) if b['accepted_ms'] is not None else None
    f_match = by_stamp(fs, b['lock_ms']) if b['lock_ms'] is not None else None
    st = {k: (side_state(f, b['outcome'], b['limit']) if f is not None else (None, 0.)) for k, f in
          (('decision', f_dec), ('accept', f_acc), ('match', f_match), ('after_1s', f_1s))}
    pb = b['plan_book']
    rec = [f for f in fs if f[1] == int(pb['recv_ns'])]
    plan_ok = len(rec) == 1 and rec[0][0] == float(pb['updateTimestampMs']) and \
        [[p, s] for p, s in sorted(rec[0][2])[:len(pb['asks'])]] == [[int(p), float(s)] for p, s in pb['asks']] and \
        [[p, s] for p, s in sorted(rec[0][3], reverse=True)[:len(pb['bids'])]] == [[int(p), float(s)] for p, s in pb['bids']]
    b0 = st['decision'][0]
    mv = lambda k: None if st[k][0] is None or b0 is None else float(st[k][0] - b0)  # noqa: E731
    past = lambda k: None if st[k][0] is None else float(st[k][0] - b['limit'])  # noqa: E731
    return dict(n=b['n'], outcome=b['outcome'], cls=classify(b['accepted_ms'], st['accept'][1], st['match'][1]),
                send_to_accept_ms=None if b['accepted_ms'] is None else b['accepted_ms'] - b['sent_ns'] / 1e6,
                send_to_http_ms=(b['answered_ns'] - b['sent_ns']) / 1e6, accept_to_end_ms=b['accept_to_end_ms'],
                lock_minus_accept_ms=None if b['accepted_ms'] is None or b['lock_ms'] is None else b['lock_ms'] - b['accepted_ms'],
                shares_within_limit={k: v[1] for k, v in st.items()}, best_past_limit_cents=dict(accept=past('accept'), match=past('match')),
                side_move_cents=dict(to_accept=mv('accept'), to_match=mv('match'), after_1s=mv('after_1s')),
                frame_age_ms=dict(accept=None if f_acc is None else b['accepted_ms'] - f_acc[0], match=None if f_match is None else b['lock_ms'] - f_match[0]),
                plan_book_is_a_recorded_frame=bool(plan_ok), plan_book_is_the_latest_received=bool(f_dec is not None and f_dec[1] == int(pb['recv_ns'])),
                _best_match=st['match'][0])


def stage_orders(pilot, tag):
    fp = res_fp(tag, 'orders')
    fresh(fp)
    pilot = Path(pilot)
    B = buys(pilot)
    rep = reproduce(B)
    F, _, topics = book_frames(pilot)
    rows = [read_buy(b, F[b['market']]) for b in B]
    C.require(all(r['plan_book_is_a_recorded_frame'] for r in rows), "an order plan's book is not one of Tokyo's recorded frames")
    planted, no_acc = [], []
    for b, r in zip(B, rows):
        if r['_best_match'] is not None:
            planted.append(read_buy(dict(b, limit=int(r['_best_match'])), F[b['market']])['cls'])
        no_acc.append(read_buy(dict(b, accepted_ms=None), F[b['market']])['cls'])
    C.require(planted and all(c == 'PRESENT_AT_MATCH' for c in planted), f'the planted control did not classify PRESENT_AT_MATCH: {planted}')
    C.require(all(c == 'NO_ACCEPTANCE' for c in no_acc), f'the no-acceptance control: {no_acc}')
    for r in rows:
        r.pop('_best_match')
    cls = collections.Counter(r['cls'] for r in rows)
    q = lambda xs: CMS.quant([x for x in xs if x is not None])  # noqa: E731
    out = dict(asof=dt.datetime.now(dt.timezone.utc).isoformat(), tag=tag, tokyo=rep, topics=topics, classes={c: int(cls.get(c, 0)) for c in CLASSES},
               summary=dict(send_to_accept_ms=q(r['send_to_accept_ms'] for r in rows), send_to_http_ms=q(r['send_to_http_ms'] for r in rows),
                            lock_minus_accept_ms=sorted({r['lock_minus_accept_ms'] for r in rows}),
                            shares_within_limit_at_decision=q(r['shares_within_limit']['decision'] for r in rows),
                            with_shares_at=dict((k, int(sum(r['shares_within_limit'][k] > 0 for r in rows))) for k in ('decision', 'accept', 'match', 'after_1s')),
                            best_past_limit_at_match_cents=q(r['best_past_limit_cents']['match'] for r in rows),
                            side_move_to_match_cents=q(r['side_move_cents']['to_match'] for r in rows),
                            side_moved_the_bets_way_by_match=int(sum((r['side_move_cents']['to_match'] or 0) > 0 for r in rows)),
                            side_move_after_1s_cents=q(r['side_move_cents']['after_1s'] for r in rows),
                            frame_age_at_match_ms=q(r['frame_age_ms']['match'] for r in rows),
                            plan_book_latest_received=int(sum(r['plan_book_is_the_latest_received'] for r in rows))),
               controls=dict(planted_present_at_match=f'{sum(c == "PRESENT_AT_MATCH" for c in planted)}/{len(planted)}',
                             no_acceptance=f'{sum(c == "NO_ACCEPTANCE" for c in no_acc)}/{len(no_acc)}'),
               buys=rows)
    TR.dump(fp, out)
    print(json.dumps(TR.clean(dict(classes=out['classes'], with_shares_at=out['summary']['with_shares_at'], controls=out['controls']))), flush=True)


# ------------------------------------------------------------------------------------------------------------------ silence
def collector_frames(t0_ns, t1_ns, markets):
    """This server's Predict collector: book frames received in [t0, t1] for the markets -> [(recv_ns, stamp_ms, market)], and
    every frame's receipt in the window (any market)."""
    hours = sorted({dt.datetime.fromtimestamp(t / 1e9, dt.timezone.utc).strftime('%Y%m%d_%H') for t in (t0_ns, t1_ns)})
    got, anyf, files = [], [], 0
    for h in hours:
        fp = COLLECTOR / f'{h}.jsonl.gz'
        if not fp.exists():
            continue
        files += 1
        with gzip.open(fp, 'rt') as fh:
            for ln in fh:
                r = json.loads(ln)
                if r.get('kind') != 'frame' or not (t0_ns <= int(r['recv_ns']) <= t1_ns):
                    continue
                anyf.append(int(r['recv_ns']))
                m = json.loads(r['raw'])
                tp = str(m.get('topic', ''))
                if tp.startswith('predictOrderbook/') and int(tp.split('/')[1]) in markets and isinstance(m.get('data'), dict):
                    got.append((int(r['recv_ns']), float(m['data']['updateTimestampMs']), int(tp.split('/')[1])))
    return sorted(got), np.array(sorted(anyf), np.int64), files


def stage_silence(pilot, tag):
    fp = res_fp(tag, 'silence')
    fresh(fp)
    pilot = Path(pilot)
    P = probe(pilot)
    start = [t for k, t, _ in P if k == 'chase_start']
    end = [t for k, t, _ in P if k == 'chase_end']
    C.require(len(start) == 1 and len(end) == 1, 'expected one chase_start and one chase_end')
    start, end = start[0], end[0]
    stop = [v['summary']['stop'] for k, _, v in P if k == 'chase_end'][0]
    sm = re.fullmatch(r'Predict silent (\d+) ms', str(stop))
    C.require(sm is not None and float(sm.group(1)) == TOKYO['silent_ms'], f"the run's stop is not Tokyo's: {stop!r}")
    F, allrecv, topics = book_frames(pilot)
    run = allrecv[(allrecv >= start) & (allrecv <= end)]
    last = int(run[-1])
    stop_ns = last + int(float(sm.group(1)) * 1e6)                              # the stop's own measure: silent since the last frame
    C.require(stop_ns <= end and not np.any((allrecv > last) & (allrecv <= end)), 'a Predict frame arrived after the last one before the run ended')
    gaps = np.diff(run) / 1e6
    last_frames = {mk: max(fs, key=lambda f: f[1]) for mk, fs in F.items() if fs}
    live = sorted(mk for mk, f in last_frames.items() if f[1] >= last - AROUND_MS * 1e6)
    last_stamp = max(last_frames[mk][0] for mk in live)
    bn = 0
    with gzip.open(pilot / 'binance.jsonl.gz', 'rt') as fh:
        for ln in fh:
            t = int(json.loads(ln)[0])
            bn += last < t <= stop_ns
    status = [(t, v) for k, t, v in P if k == 'taker_status' and last - AROUND_MS * 1e6 <= t <= end + AROUND_MS * 1e6]
    got, anyf, files = collector_frames(last - int(AROUND_MS * 1e6), end + int(AROUND_MS * 1e6), set(live))
    inside_recv = [g for g in got if last < g[0] <= stop_ns]
    inside_stamp = [g for g in got if last_stamp < g[1] <= stop_ns / 1e6]
    cg = np.diff(np.array([g[0] for g in got], np.int64)) / 1e6 if len(got) > 1 else np.array([])
    near = [g for g in got if last - 10e9 <= g[0] <= end + 10e9]
    out = dict(asof=dt.datetime.now(dt.timezone.utc).isoformat(), tag=tag,
               tokyo=dict(frames_in_run=int(len(run)), topics=topics, longest_gap_before_the_last_ms=float(np.sort(gaps)[-1]) if len(gaps) else None,
                          second_longest_ms=float(np.sort(gaps)[-2]) if len(gaps) > 1 else None, stop=str(stop), final_silence_ms=(stop_ns - last) / 1e6,
                          frames_after_the_last_until_the_end=0, end_after_the_stop_ms=(end - stop_ns) / 1e6,
                          last_frame_utc=dt.datetime.fromtimestamp(last / 1e9, dt.timezone.utc).isoformat(), markets_live_at_the_end=len(live),
                          binance_frames_in_the_silence=int(bn), trading_status_frames_near_the_end=[dict(utc=dt.datetime.fromtimestamp(t / 1e9, dt.timezone.utc).isoformat(),
                                                                                                        status=v.get('frame', {}).get('data', {}).get('tradingStatus')) for t, v in status]),
               collector=dict(files=files, frames_in_window_any_market=int(len(anyf)), frames_for_tokyos_markets=len(got),
                              received_inside_tokyos_silence=len(inside_recv), stamped_inside_tokyos_silence=len(inside_stamp),
                              longest_gap_ms=float(cg.max()) if len(cg) else None,
                              any_market_received_inside_tokyos_silence=int(np.sum((anyf > last) & (anyf <= stop_ns))),
                              received_after_the_silence_until_the_end=int(sum(stop_ns < g[0] <= end for g in got)),
                              frames_10s_around=[dict(recv_utc=dt.datetime.fromtimestamp(g[0] / 1e9, dt.timezone.utc).isoformat(), stamp_minus_tokyo_last_stamp_ms=g[1] - last_stamp)
                                                 for g in near[:80]]))
    out['reading'] = ('venue_publishing_tokyo_missed' if out['collector']['stamped_inside_tokyos_silence'] > 0 else
                      'venue_silent_both_hosts' if files and out['collector']['frames_for_tokyos_markets'] > 0 else 'collector_has_no_frames_here')
    TR.dump(fp, out)
    print(json.dumps(TR.clean(dict(tokyo={k: out['tokyo'][k] for k in ('final_silence_ms', 'longest_gap_before_the_last_ms', 'binance_frames_in_the_silence')},
                                   collector={k: out['collector'][k] for k in ('files', 'frames_for_tokyos_markets', 'received_inside_tokyos_silence',
                                                                               'stamped_inside_tokyos_silence', 'any_market_received_inside_tokyos_silence')},
                                   reading=out['reading']))), flush=True)


# ------------------------------------------------------------------------------------------------------------------ decisions
def scorer():
    kf, thr, mo = CTS.model()
    sch = pq.read_schema(SHADOW_ROWS)
    dtypes = {c: (np.float32 if str(sch.field(c).type) == 'float' else np.float64) for c in kf}
    return kf, thr, CTRF.scorer(mo, kf, dtypes)


def stage_decisions(pilot, tag):
    fp = res_fp(tag, 'decisions')
    fresh(fp)
    resource.setrlimit(resource.RLIMIT_CPU, (900, 901))
    CF.frozen()
    pilot = Path(pilot)
    kf, thr, score = scorer()
    T = CTS.read_decisions(pilot / 'decisions.csv.gz', with_d=True)
    o, ok, der, _ = CTS.scores_and_line(T, kf, thr, score, 'pilot')
    Kb = T[kf].copy()
    Kb['its_100_btc'] = 0.
    kb = int(np.sum(~CTRF.exact(score(Kb), score(T))))
    C.require(kb > .01 * len(T), f'the known-bad (its_100_btc zeroed) changed only {kb} predictions')
    B = buys(pilot)
    act = T[T.decision == 'act']
    sent = {b['tick_recv_ns'] for b in B}                                    # an act's row is its trigger tick's (recv_ns = the plan's tick receipt)
    dn = act.recv_ns.astype(np.int64).to_numpy()
    lead = [int(act.dec_ns[act.recv_ns == b['tick_recv_ns']].iloc[0]) - b['decided_ns'] for b in B if b['tick_recv_ns'] in set(dn.tolist())]
    D = T.D_decision.to_numpy(object)                                        # NaN stays NaN (pandas 3 astype(str)); counted with pd.isna
    a = T.decision.to_numpy() == 'act'
    lat = dict(decide_us=CMS.quant(T.decide_us.to_numpy(float)), lag_us=CMS.quant(T.lag_us.to_numpy(float)))
    out = dict(asof=dt.datetime.now(dt.timezone.utc).isoformat(), tag=tag, inputs=dict(decisions_sha256=CTRF.sha(pilot / 'decisions.csv.gz')),
               rows=int(len(T)), rows_reproduce_tokyo=int(len(T)) == TOKYO['decision_points'], G2=o, G2_ok=ok, known_bad_changed=kb,
               actions=dict(file=int(a.sum()), rederived=int(np.sum(der == 'act')), buys_sent=len(B), acts_that_are_buys=int(np.isin(dn, list(sent)).sum()),
                            buys_that_are_acts=int(sum(d in set(dn.tolist()) for d in sent))),
               d_columns=dict(rows_with_d=int(np.sum(~pd.isna(T['D_decision']).to_numpy())), d_acts=int(np.sum(D == 'act')), both=int(np.sum(a & (D == 'act'))),
                              frame_only=int(np.sum(a & (D != 'act'))), d_only=int(np.sum(~a & (D == 'act'))),
                              decisions=dict(collections.Counter('missing' if pd.isna(x) else str(x) for x in D.tolist()))),
               file_decisions=dict(collections.Counter(T.decision.tolist())), latency=lat,
               row_dec_minus_leg_decided_us=CMS.quant(np.array(lead, float) / 1e3) if lead else None)
    C.require(out['actions']['acts_that_are_buys'] == out['actions']['file'] == len(B), f"the live acts are not the BUYs sent: {out['actions']}")
    TR.dump(fp, out)
    print(json.dumps(TR.clean(dict(rows=out['rows'], G2_ok=ok, actions=out['actions'], d_columns={k: out['d_columns'][k] for k in ('both', 'frame_only', 'd_only')}))), flush=True)


# ------------------------------------------------------------------------------------------------------------------ the price at this run's delays
def binance_mid(pilot):
    """Tokyo's Binance futures bookTicker stream of the run -> mid changes (the last state per E ms), as chase_move_size.tokyo_series."""
    rows = []
    with gzip.open(Path(pilot) / 'binance.jsonl.gz', 'rt') as fh:
        for ln in fh:
            recv, _mono, txt = json.loads(ln)
            x = json.loads(txt).get('data', {})
            if x.get('e') == 'bookTicker':
                rows.append((float(x['E']), (float(x['b']) + float(x['a'])) / 2., int(recv)))
    df = pd.DataFrame(rows, columns=['E', 'mid', 'recv']).sort_values(['E', 'recv'], kind='stable').drop_duplicates('E', keep='last')
    Eb, M = df.E.to_numpy(), df.mid.to_numpy()
    k = np.r_[True, np.abs(np.diff(M)) > 1e-9]
    return Eb[k], M[k]


def pilot_measured(pilot):
    """chase_forward_bigmove.measured with this run's BUYs in place of the probes' (A = the venue's acceptance - the send, as the probes'
    accept_wallet_after_send_ms); the probes' settlement delays, hold and SELL acceptance, as no BUY filled."""
    base = CFB.measured()
    B = buys(pilot)
    C.require(all(b['accepted_ms'] is not None for b in B), 'a BUY without its acceptance: the run has no delay for it')
    with gzip.open(Path(pilot) / 'decisions.csv.gz', 'rt') as fh:
        head = fh.readline().strip().split(',')
    T = pd.read_csv(Path(pilot) / 'decisions.csv.gz', usecols=[c for c in ('recv_ns', 't', 'd', 'decision') if c in head])
    T = T[T.decision.astype(str) == 'act'].set_index('recv_ns')
    C.require(T.index.is_unique and all(b['tick_recv_ns'] in T.index for b in B), "a BUY's trigger tick is not one act row")
    t = np.array([float(T.loc[b['tick_recv_ns'], 't']) for b in B])
    d = np.array([float(T.loc[b['tick_recv_ns'], 'd']) for b in B])
    C.require(np.array_equal(d > 0, np.array([b['outcome'] == 'Up' for b in B])), "a BUY's side differs from its decision's direction")
    Eb, Mb = binance_mid(pilot)
    mv = CMS.move_stats(Eb, Mb, t, d)
    rows = [dict(probe='pilot', n=b['n'], A=b['accepted_ms'] - b['sent_ns'] / 1e6, up100=float(mv['up100'][i]), n_post200=float(mv['n_post200'][i]))
            for i, b in enumerate(B)]
    dh = base['hold_live'] - E.HOLD
    return dict(base, rows=rows, A=[r['A'] for r in rows], Le=[r['A'] - E.NET + dh for r in rows])


def stage_exits(pilot, tag, day):
    C.require(day in CF.FWD, f'{day} is not a declared forward day')
    od = OUT / tag
    fp, fj = od / f'{day}.parquet', od / f'{day}.json'
    fresh(fp)
    fresh(fj)
    resource.setrlimit(resource.RLIMIT_CPU, (1800, 1801))
    CF.frozen()
    ms = pilot_measured(pilot)
    ent, ext = CFB.configs(ms)
    CF.forward_mode((day,))
    S = pd.read_parquet(CF.FOUT / 'forward_selections.parquet')
    S = S[S[SEL].to_numpy(bool)]
    Sd = S[S.day == day].reset_index(drop=True)
    Eb, Mb = CF.CT.mid_series(day)
    mv = CMS.move_stats(Eb, Mb, Sd.t.to_numpy(float), Sd.d.to_numpy(float))
    X, st = CFT.exits_day_tokyo(day, S, ent, ext)
    C.require(np.array_equal(X.t.to_numpy(float), Sd.t.to_numpy(float)) and np.array_equal(X.d.to_numpy(float), Sd.d.to_numpy(float)), 'row order')
    old = pd.read_parquet(CF.FOUT / 'exits' / f'{day}.parquet')
    old = old[old[SEL].to_numpy(bool)].reset_index(drop=True)
    par = CFT.parity3(X, old)
    del old
    C.require(par['columns'] > 0 and not par['mismatched'], f'L0 / L10 / L25 parity failed on {day}: {par["mismatched"][:8]}')
    X['mv_up100'], X['mv_n_post200'] = mv['up100'], mv['n_post200']
    st.update(parity=par, grid_drops=dict(CF.GRID_DROPS), measured=ms, rows=SEL)
    od.mkdir(parents=True, exist_ok=True)
    X.to_parquet(fp, index=False)
    TR.dump(fj, st)
    print(day, json.dumps(TR.clean(dict(st, measured=None))), flush=True)


def stage_reprice(pilot, tag):
    fp = res_fp(tag, 'reprice')
    fresh(fp)
    resource.setrlimit(resource.RLIMIT_CPU, (1200, 1201))
    rc = CF.frozen()
    p, sel_p, s_p = CFL.primary(rc)
    C.require(sel_p == SEL, f"the receipt's primary selection is {sel_p}, the rows here are {SEL}")
    ms = pilot_measured(pilot)
    od = OUT / tag
    days = tuple(d for d in CF.FWD if (od / f'{d}.parquet').exists())
    C.require(days == CF.FWD, f'exits_pilot/{tag} has {len(days)} of {len(CF.FWD)} days')
    X = pd.concat([pd.read_parquet(od / f'{d}.parquet') for d in days], ignore_index=True)
    keys, dayk = [], []
    for d in days:
        reg = CF.MM.registry(d).sort_values('ws')
        keys += [f'{d}:{int(m)}' for m in reg.mid]
        dayk += [d] * len(reg)
    keys, dayk = np.array(keys), np.array(dayk)
    CF.SX.DAYS = days
    per_day = len(keys) / len(days)
    cells0 = CF.cells_of(X, keys, dayk, per_day, days, EF.EARLY_MS, CFT.PAR_LATS)
    R0 = json.loads((CF.H / 'chase_forward_result.json').read_text())
    par = {}
    for L in CFT.PAR_LATS:
        tg = f'{SEL}|L{int(L)}_'
        a = json.loads(json.dumps(TR.clean({k: v for k, v in cells0.items() if k.startswith(tg)}), allow_nan=False))
        b = {k: v for k, v in R0['cells'].items() if k.startswith(tg)}
        par[f'L{int(L)}'] = (len(a), sorted(set(a) ^ set(b)) + sorted(k for k in set(a) & set(b) if a[k] != b[k]))
    C.require(all(n > 0 and not bd for n, bd in par.values()), f'parity cells differ from chase_forward_result.json: {par}')
    early = X.cut_minus_act_ms.to_numpy(float) >= EF.EARLY_MS
    m = X[SEL].to_numpy(bool) & early
    wk = (X.day.astype(str) + ':' + X.mid.astype(np.int64).astype(str)).to_numpy()
    nk, nS = len(ms['A']), len(ms['S'])
    s = int(s_p)
    PS = np.stack([np.stack([X[f'D{k}_S{j}_AB_s{s}_TAKE_C1000_pnl'].to_numpy(float) for j in range(nS)]) for k in range(nk)])
    P = PS.mean(axis=1)
    F = np.stack([(np.nan_to_num(X[f'D{k}_AB_s{s}_fill'].to_numpy(float)) > 0).astype(float) for k in range(nk)])
    npost = X.mv_n_post200.to_numpy(float)
    allk = list(range(nk))
    cov = np.array([r['n_post200'] for r in ms['rows']], float)
    every = np.tile(np.ones(nk, bool), (len(X), 1))
    sets, info = {}, {}
    sets['R_PILOT'], info['R_PILOT'] = every, dict(delays=nk)
    sets['R_PILOT_BURST'], info['R_PILOT_BURST'] = CFB.strata_sets(npost, cov, allk, nk, npost[m])
    readings = {}
    for nm, st_ in sets.items():
        if st_ is None:
            readings[nm] = dict(computable=False, **info[nm])
            continue
        pn, ff = CFB.set_mean(P, F, st_)
        readings[nm] = dict(computable=True, **info[nm], **CFT.stats_of(pn, m, ff, wk, keys, dayk, per_day),
                            mean_accept_ms=float(np.mean((st_[m] * np.array(ms['A'])).sum(1) / st_[m].sum(1))))
        readings[nm]['total_positive'] = bool(readings[nm]['total_usd'] > 0)
    by_delay = [dict(k=k, n=ms['rows'][k]['n'], accept_ms=ms['A'][k], n_post200=ms['rows'][k]['n_post200'],
                     **{x: CFT.stats_of(P[k], m, F[k], wk, keys, dayk, per_day)[x] for x in ('total_usd', 'days_positive', 'sharpe_day_equiv', 'filled')})
                for k in range(nk)]
    rng = np.random.default_rng(SEED)
    idx = np.flatnonzero(m)
    draws = {}
    for nm in ('R_PILOT', 'R_PILOT_BURST'):
        if sets[nm] is None:
            continue
        res, cs = [], sets[nm][idx]
        cnt, cum = cs.sum(1), np.cumsum(cs, axis=1)
        for _ in range(DRAWS):
            pos = np.argmax(cum > np.floor(rng.random(len(idx)) * cnt)[:, None], axis=1)
            pn = np.full(len(X), np.nan)
            pn[idx] = PS[pos, rng.integers(0, nS, len(idx)), idx]
            st_ = CFT.stats_of(pn, m, np.zeros(len(X)), wk, keys, dayk, per_day)
            res.append((st_['total_usd'], st_['days_positive'], np.nan if st_['sharpe_day_equiv'] is None else st_['sharpe_day_equiv']))
        dr = np.array(res, float)
        qq = lambda v: dict(p5=float(np.nanquantile(v, .05)), median=float(np.nanmedian(v)), p95=float(np.nanquantile(v, .95)), nan=int(np.isnan(v).sum()))  # noqa: E731
        draws[nm] = dict(n=DRAWS, seed=SEED, total_usd=qq(dr[:, 0]), days_positive=qq(dr[:, 1]), sharpe_day_equiv=qq(dr[:, 2]),
                         share_total_positive=float(np.mean(dr[:, 0] > 0)))
    big = json.loads(CFB.RESULT.read_text())
    prev = {k: {x: big['readings'][k].get(x) for x in ('total_usd', 'days_positive', 'sharpe_day_equiv', 'filled', 'mean_accept_ms')} for k in ('R1_BIG', 'R5_BOTH_BURST')}
    replay = R0['cells'][f'{sel_p}|L0_AB_s{s}|TAKE_C1000']
    stt = {d: json.loads((od / f'{d}.json').read_text()) for d in days}
    out = dict(asof=dt.datetime.now(dt.timezone.utc).isoformat(), tag=tag, receipt=CF.receipt_path().name, primary=p, days=list(days),
               measured={k: ms[k] for k in ('rows', 'hold_live', 'sell_accept', 'Le', 'Lx')}, readings=readings, by_delay=by_delay, draws=draws,
               bigmove_readings=prev, replay_L0={k: replay.get(k) for k in ('total_usd', 'days_positive', 'sharpe_day_equiv', 'filled')},
               parity_cells={k: dict(cells=n, mismatched=b) for k, (n, b) in par.items()},
               statuses={d: dict(actions=v['actions'], unloaded=v['unloaded'], capped_loops=v['capped_loops'], grid_drops=v['grid_drops'], parity=v['parity'])
                         for d, v in stt.items()})
    TR.dump(fp, out)
    print('primary', p, json.dumps(TR.clean({k: {x: v.get(x) for x in ('total_usd', 'days_positive', 'sharpe_day_equiv', 'filled', 'mean_accept_ms', 'split')}
                                             for k, v in readings.items()})), flush=True)


# ------------------------------------------------------------------------------------------------------------------ selftest
def selftest():
    up = (0., 0, [(50, 10.), (52, 5.)], [(48, 7.)])
    C.require(side_state(up, 'Up', 51) == (50, 10.) and side_state(up, 'Up', 49) == (50, 0.), 'Up BUY: Up asks within the limit')
    dn = (0., 0, [(70, 3.)], [(60, 7.), (58, 3.), (55, 0.)])
    C.require(side_state(dn, 'Down', 41) == (40, 7.) and side_state(dn, 'Down', 42) == (40, 10.) and side_state(dn, 'Down', 39) == (40, 0.),
              'Down BUY: Up bids at 100 - bid within the limit')
    C.require(side_state((0., 0, [], []), 'Up', 50) == (None, 0.) and side_state((0., 0, [], []), 'Down', 50) == (None, 0.), 'empty book')
    try:
        side_state(up, 'Yes', 50)
        raise AssertionError('side_state accepted an unknown outcome')
    except ValueError as e_:
        assert 'other than Up / Down' in str(e_), e_
    C.require([classify(None, 5., 5.), classify(1., 0., 0.), classify(1., 3., 0.), classify(1., 0., 2.)] ==
              ['NO_ACCEPTANCE', 'GONE_BEFORE_ACCEPT', 'GONE_IN_HOLD', 'PRESENT_AT_MATCH'], 'classes')
    fs = [(100., 10, [], []), (120., 20, [], []), (110., 30, [], []), (120., 40, [], [])]
    C.require(by_stamp(fs, 119.)[1] == 30 and by_stamp(fs, 120.)[1] == 40 and by_stamp(fs, 99.) is None, 'by_stamp: the last stamp, the latest received')
    C.require(by_receipt(sorted(fs, key=lambda f: f[1]), 35)[1] == 30 and by_receipt(sorted(fs, key=lambda f: f[1]), 5) is None, 'by_receipt')
    b = dict(n=1, outcome='Up', limit=51, decided_ns=15, sent_ns=16_000_000, answered_ns=17_000_000, accepted_ms=105., lock_ms=255., accept_to_end_ms=151.,
             plan_book=dict(recv_ns=10, updateTimestampMs=100., asks=[[50, 10.]], bids=[]))
    fz = [(100., 10, [(50, 10.)], []), (300., 300_000_000, [(53, 4.)], [])]
    r = read_buy(b, fz)
    C.require(r['cls'] == 'PRESENT_AT_MATCH' and r['plan_book_is_a_recorded_frame'] and r['plan_book_is_the_latest_received'], f'read_buy present {r}')
    r = read_buy(b, [(100., 10, [(50, 10.)], []), (200., 300_000_000, [(53, 4.)], []), (250., 400_000_000, [(56, 4.)], [])])
    C.require(r['cls'] == 'GONE_IN_HOLD' and r['best_past_limit_cents']['match'] == 5. and r['side_move_cents']['to_match'] == 6., f'read_buy gone in hold {r}')
    r = read_buy(dict(b, plan_book=dict(b['plan_book'], asks=[[50, 9.]])), fz)
    C.require(not r['plan_book_is_a_recorded_frame'], 'a plan book that differs from the recorded frame must be flagged')
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'x.json'
        p.write_text('{}')
        try:
            fresh(p)
            raise AssertionError('fresh accepted an existing output')
        except ValueError as e_:
            assert 'write-once' in str(e_), e_
    print('chase_pilot_read selftest PASS')


if __name__ == '__main__':
    cmd, a_ = sys.argv[1], sys.argv[2:]
    dict(selftest=selftest, orders=lambda: stage_orders(*a_), silence=lambda: stage_silence(*a_), decisions=lambda: stage_decisions(*a_),
         exits=lambda: stage_exits(*a_), reprice=lambda: stage_reprice(*a_))[cmd]()
