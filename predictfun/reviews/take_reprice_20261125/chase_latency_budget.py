"""The chase BUY's latency budget from Tokyo's own records: every hop from the Binance tick to the venue's answer, per run, each with its
clock. USER 2026-11-29: "Yes figure out all the latencies". P-2026-005; research reads Tokyo's records and sends nothing. Committed before use.

Runs (Tokyo's records on pmmmrust data branches; MANIFEST-checked copies, passed as directories):
  taker_timing  11-28, data/tokyo-taker-timing-20261128 run1: BUY and SELL pairs, Quiet and Move;
  bigmove       11-28, data/tokyo-bigmove-acceptance-20261128 run1: BUYs on Binance moves of at least $3.5 in 100 ms;
  pilot1        11-29, data/tokyo-chase-stage1-20261128 pilot1: the chase line's 20 BUYs (stage 4's first run).
Network baseline: the 11-02 REST round trips in pmmmrust docs/receipts/20261102_pf_tokyo_probe_and_latency_results.json.

Hops, as quantiles per run and per leg (side x the pair's kind):
  feeds   - Binance E -> Tokyo receipt (bookTicker; Binance's clock against Tokyo's);
          - Predict's book stamp -> Tokyo receipt (the venue's clock against Tokyo's).
  decide  - tick receipt -> send (trigger_to_send_us) and the decision -> send (Tokyo's clock);
          - the pilot's decision rows' lag_us and decide_us.
  order   - send -> HTTP answer: Tokyo's clock only, exact;
          - send -> Accepted, and Accepted -> HTTP answer: mixed clocks;
          - Accepted -> the end (NotAccepted) or the match attempt: the venue's clock only;
          - the venue's stamps -> their wallet-socket notice at Tokyo: mixed;
          - for fills, the match -> the settlement notice (Tokyo's timing field; mixed).
  clock   - the venue-minus-Tokyo offset, bounded per run from every leg (on true time, send <= Accepted <= the answer):
            max(Accepted - answer) <= offset <= min(Accepted - send). Each mixed hop also gets its offset-free range.
Tokyo's own timing fields are recomputed from the raw stamps and must agree (send_to_accept_ms, send_to_http_answer_ms, accept_to_end_ms).
Out: chase_latency_budget.json here: quantiles and counts, no order hashes or wallet ids. Write-once.
Usage: PF_SLOT=claude predictfun/research/run_light.sh <tag> -- python3 predictfun/reviews/take_reprice_20261125/chase_latency_budget.py \
       <taker_timing run dir> <bigmove run dir> <pilot1 dir>
"""
import datetime as dt
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import chase_forward as CF  # noqa: E402

C, TR = CF.C, CF.TR
REPO = H.parents[2]
RESULT = H / 'chase_latency_budget.json'
QS = (.1, .25, .5, .75, .9)
NET_RECEIPT = 'docs/receipts/20261102_pf_tokyo_probe_and_latency_results.json'
RUNS = ('taker_timing', 'bigmove', 'pilot1')
TOL_MS = .05
HOLD_MS = 150.


def quant(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(float(v))], float)
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), min=float(x.min()), **{f'p{int(q * 100)}': float(np.quantile(x, q)) for q in QS}, max=float(x.max()), mean=float(x.mean()))


def probe(d):
    with open(Path(d) / 'probe.jsonl') as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def legs_of(run, P):
    """(side, kind, leg) of every order leg in a run's probe.jsonl."""
    out = []
    for r in P:
        if run == 'pilot1' and r['kind'] == 'chase_order':
            out.append(('BUY', 'Line', r['v']['leg']))
        elif run != 'pilot1' and r['kind'] == 'taker_pair':
            for side in ('buy', 'sell'):
                if isinstance(r['v'].get(side), dict):
                    out.append((side.upper(), str(r['v'].get('kind')), r['v'][side]))
    return out


def leg_times(side, kind, L):
    """One leg's hops (ms unless named _us) from its raw stamps, and Tokyo's own timing fields beside them."""
    ev = (L.get('wallet') or {}).get('events') or []
    acc = [e for e in ev if e[0] == 'Accepted']
    nac = [e for e in ev if str(e[0]).startswith('NotAccepted')]
    t = L.get('timing') or {}
    sent = L['sent_ns'] / 1e6
    ans = L['answered_ns'] / 1e6 if L.get('answered_ns') else None
    a = float(acc[0][1]) if acc else None
    lock = ((L.get('create') or {}).get('Created') or {}).get('locked_until_ms') if isinstance(L.get('create'), dict) else None
    d = lambda x, y: None if x is None or y is None else float(x - y)  # noqa: E731
    return dict(side=side, kind=kind, filled=float(L.get('amount_filled') or 0) > 0,
                send_to_answer=d(ans, sent), send_to_accept=d(a, sent), accept_to_answer=d(ans, a), accept_to_lock=d(lock, a),
                accept_to_end=d(float(nac[0][1]) if nac else None, a), accept_notice_lag=d(acc[0][2] / 1e6 if acc else None, a),
                end_notice_lag=d(nac[0][2] / 1e6 if nac else None, float(nac[0][1]) if nac else None),
                tick_to_send_us=L.get('trigger_to_send_us'), decided_to_sent_us=d(L['sent_ns'] / 1e3, L['decided_ns'] / 1e3) if L.get('decided_ns') else None,
                accept_to_match=t.get('accept_to_match_ms'), match_to_settled_notice=t.get('match_to_settled_notice_ms'),
                tokyo=dict(send_to_accept=t.get('send_to_accept_ms'), send_to_answer=t.get('send_to_http_answer_ms'), accept_to_end=t.get('accept_to_end_ms')),
                _a=a, _sent=sent, _ans=ans)


def reproduce(T):
    """Tokyo's timing fields against the raw stamps: (compared, mismatched)."""
    n = bad = 0
    for x in T:
        for k in ('send_to_accept', 'send_to_answer', 'accept_to_end'):
            if x['tokyo'].get(k) is not None and x[k] is not None:
                n += 1
                bad += abs(float(x['tokyo'][k]) - x[k]) > TOL_MS
    return n, bad


def clock_bound(T):
    """The venue-minus-Tokyo offset that every leg allows: send <= Accepted <= answer on true time."""
    lo = [x['_a'] - x['_ans'] for x in T if x['_a'] is not None and x['_ans'] is not None]
    hi = [x['_a'] - x['_sent'] for x in T if x['_a'] is not None]
    if not lo or not hi:
        return dict(legs=0)
    return dict(legs=len(hi), lo_ms=float(max(lo)), hi_ms=float(min(hi)), consistent=bool(max(lo) <= min(hi)))


def feeds(d):
    bn, pf = [], []
    with gzip.open(Path(d) / 'binance.jsonl.gz', 'rt') as fh:
        for ln in fh:
            recv, _m, txt = json.loads(ln)
            x = json.loads(txt).get('data', {})
            if x.get('e') == 'bookTicker':
                bn.append(recv / 1e6 - float(x['E']))
    with gzip.open(Path(d) / 'books.jsonl.gz', 'rt') as fh:
        for ln in fh:
            recv, _m, raw = json.loads(ln)
            m = json.loads(raw)
            if str(m.get('topic', '')).startswith('predictOrderbook/') and isinstance(m.get('data'), dict) and m['data'].get('updateTimestampMs'):
                pf.append(recv / 1e6 - float(m['data']['updateTimestampMs']))
    return dict(binance_E_to_tokyo_ms=quant(bn), predict_stamp_to_tokyo_ms=quant(pf))


def summary_of(d):
    for nm in ('summary.json', 'run1.summary.json'):
        p = Path(d) / nm
        if p.exists():
            s = json.loads(p.read_text())
            return dict(auth_ms=s.get('auth_ms'))
    return dict(auth_ms=None)


HOPS = ('send_to_answer', 'send_to_accept', 'accept_to_answer', 'accept_to_lock', 'accept_to_end', 'accept_notice_lag', 'end_notice_lag',
        'tick_to_send_us', 'decided_to_sent_us', 'accept_to_match', 'match_to_settled_notice')


def by_leg(T):
    out = {}
    for key in sorted({(x['side'], x['kind']) for x in T}):
        g = [x for x in T if (x['side'], x['kind']) == key]
        out[f'{key[0]}_{key[1]}'] = dict(legs=len(g), filled=int(sum(x['filled'] for x in g)), **{h: quant([x[h] for x in g]) for h in HOPS})
    return out


def network_baseline():
    raw = subprocess.run(['git', '-C', str(REPO / 'pmmmrust'), 'show', f'origin/main:{NET_RECEIPT}'], capture_output=True, text=True, check=True).stdout
    R = json.loads(raw)
    rows = [dict(run=r.get('run'), samples=r.get('samples'), rest_rtt_ms_p50=(r.get('result') or {}).get('rest_rtt_ms_p50'),
                 sign_us_p50=(r.get('result') or {}).get('sign_us_p50')) for r in R.get('latency_runs', []) if (r.get('result') or {}).get('rest_rtt_ms_p50')]
    C.require(rows, 'the 11-02 receipt has no REST round trips')
    return rows


def decide_hops(d):
    T = pd.read_csv(Path(d) / 'decisions.csv.gz', usecols=['decision', 'lag_us', 'decide_us'])
    a = T.decision.astype(str) == 'act'
    return dict(rows=int(len(T)), lag_us=quant(T.lag_us), decide_us=quant(T.decide_us), act_lag_us=quant(T.lag_us[a]), act_decide_us=quant(T.decide_us[a]))


def main(dirs):
    C.require(not RESULT.exists(), f'{RESULT.name} exists (write-once)')
    C.require(len(dirs) == len(RUNS), f'expected {len(RUNS)} run directories: {RUNS}')
    out = dict(asof=dt.datetime.now(dt.timezone.utc).isoformat(), runs={}, network_baseline_20261102=network_baseline())
    for run, d in zip(RUNS, dirs):
        P = probe(d)
        T = [leg_times(*x) for x in legs_of(run, P)]
        C.require(T, f'{run}: no order legs')
        n, bad = reproduce(T)
        has_fields = any(L.get('timing') for _, _, L in legs_of(run, P))
        C.require(bad == 0 and (n > 0 or not has_fields), f"{run}: Tokyo's timing fields differ from the raw stamps ({bad} of {n})")
        cb = clock_bound(T)
        C.require(cb.get('consistent'), f'{run}: no constant venue clock offset fits every leg: {cb}')
        r = dict(legs=len(T), by_leg=by_leg(T), tokyo_fields_reproduced=dict(compared=n, mismatched=bad, recorded=bool(has_fields)),
                 clock_offset_bound=cb, **summary_of(d), **feeds(d))
        buys = [x for x in T if x['side'] == 'BUY' and x['send_to_accept'] is not None]
        med = float(np.median([x['send_to_accept'] for x in buys])) if buys else None
        r['buy_send_to_accept_p50_offset_free_ms'] = None if med is None else [med - cb['hi_ms'], med - cb['lo_ms']]
        pf = r['predict_stamp_to_tokyo_ms']
        r['predict_feed_p50_offset_free_ms'] = None if not pf.get('n') else [pf['p50'] + cb['lo_ms'], pf['p50'] + cb['hi_ms']]
        if run == 'pilot1':
            r['decide'] = decide_hops(d)
        out['runs'][run] = r
    TR.dump(RESULT, out)
    print(json.dumps(TR.clean({k: dict(legs=v['legs'], clock=v['clock_offset_bound'],
                                       rt={g: v['by_leg'][g]['send_to_answer'].get('p50') for g in v['by_leg']}) for k, v in out['runs'].items()})), flush=True)


def selftest():
    L = dict(sent_ns=1_000_000_000, answered_ns=1_185_000_000, decided_ns=999_990_000, amount_filled='0', trigger_to_send_us=170,
             create=dict(Created=dict(locked_until_ms=1290.)), timing=dict(send_to_accept_ms=140., send_to_http_answer_ms=185., accept_to_end_ms=151.),
             wallet=dict(events=[['Accepted', 1140., 1_450_000_000], ['NotAccepted(NoMarketMatch)', 1291., 1_455_000_000]]))
    x = leg_times('BUY', 'Line', L)
    C.require((x['send_to_answer'], x['send_to_accept'], x['accept_to_answer'], x['accept_to_lock'], x['accept_to_end']) == (185., 140., 45., 150., 151.)
              and x['accept_notice_lag'] == 310. and x['end_notice_lag'] == 164. and x['decided_to_sent_us'] == 10., f'leg_times {x}')
    C.require(reproduce([x]) == (3, 0), 'reproduce')
    y = leg_times('BUY', 'Line', dict(L, timing=dict(L['timing'], send_to_accept_ms=141.)))
    C.require(reproduce([y]) == (3, 1), 'a differing Tokyo field must be counted')
    z = leg_times('BUY', 'Line', dict(L, sent_ns=1_100_000_000, answered_ns=1_190_000_000))   # accepted 40 after the send, answered 50 after
    cb = clock_bound([x, z])
    C.require(cb == dict(legs=2, lo_ms=-45., hi_ms=40., consistent=True), f'clock bound {cb}')
    p_ = leg_times('BUY', 'Line', dict(L, sent_ns=1_000_000_000, answered_ns=1_130_000_000))   # Accepted 10 ms after its answer: offset >= +10
    q_ = leg_times('BUY', 'Line', dict(L, sent_ns=1_135_000_000, answered_ns=1_190_000_000))   # Accepted 5 ms after its send: offset <= +5
    C.require(clock_bound([p_, q_]) == dict(legs=2, lo_ms=10., hi_ms=5., consistent=False), f'an inconsistent pair must be flagged {clock_bound([p_, q_])}')
    C.require(quant([1., None, float('nan'), 3.])['n'] == 2, 'quant drops None / NaN')
    with tempfile.NamedTemporaryFile(suffix='.json') as tf:
        global RESULT
        keep, RESULT = RESULT, Path(tf.name)
        try:
            main(['a', 'b', 'c'])
            raise AssertionError('main overwrote its result')
        except ValueError as e_:
            assert 'write-once' in str(e_), e_
        finally:
            RESULT = keep
    print('chase_latency_budget selftest PASS')


if __name__ == '__main__':
    if sys.argv[1] == 'selftest':
        selftest()
    else:
        main(sys.argv[1:])
