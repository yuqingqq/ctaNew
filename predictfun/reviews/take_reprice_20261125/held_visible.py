"""Are held (speed-bumped) taker orders visible in Predict's book feed? Tokyo's Part 2 probes: MARKET BUY 50 sh at 2c, Accepted, held
150 ms, ended NoMarketMatch (pmmmrust data branch tokyo-order-intake-20261129, commit 7b4f052, part2/run1 and run2:
books.jsonl.gz and probe.jsonl, extracted as <run>_books.jsonl.gz / <run>_probe.jsonl into the directory given). For each probe, the size at its price (Up-space: Up BUY 2c -> bid 0.02; Down BUY 2c -> ask 0.98) in the
regular book and in settlementsPending, in frames stamped before Accepted, during the hold, and after the end (venue clock).
Usage: python3 held_visible.py <dir>. Run once on 2026-11-30: 5,541 probes checked, its shares in settlementsPending 0, in the book 29."""
import gzip, json, sys, collections
import numpy as np
D = sys.argv[1]
probes, frames = [], collections.defaultdict(list)
for run in ('run1', 'run2'):
    for l in open(f'{D}/{run}_probe.jsonl'):
        d = json.loads(l)
        if d['kind'] != 'intake_probe':
            continue
        leg = d['v'].get('leg') or {}
        cr = (leg.get('create') or {}).get('Created') or {}
        tm = leg.get('timing') or {}
        if not cr.get('locked_until_ms') or tm.get('ended') != 'NotAccepted(NoMarketMatch)':
            continue
        acc = float(cr['locked_until_ms']) - float(tm.get('delay_ms', 150))
        probes.append(dict(m=int(leg['market']), up=leg['outcome'] == 'Up', acc=acc, end=acc + float(tm.get('accept_to_end_ms') or 150), sh=float(leg['shares'])))
    with gzip.open(f'{D}/{run}_books.jsonl.gz', 'rt') as f:
        for l in f:
            recv, seq, raw = json.loads(l)
            m = json.loads(raw)
            d = m.get('data') or {}
            if not isinstance(d, dict) or 'marketId' not in d:
                continue
            frames[int(d['marketId'])].append((float(d['updateTimestampMs']), d))
for k in frames:
    frames[k].sort(key=lambda x: x[0])

def size_at(levels, px):
    return sum(q for p, q in (levels or []) if abs(p - px) < 1e-9)

res = collections.Counter(); deltas_book, deltas_pend = [], []
for pr in probes:
    F = frames.get(pr['m'])
    if not F:
        res['no_frames'] += 1; continue
    ts = np.array([x[0] for x in F])
    side, px = ('bids', 0.02) if pr['up'] else ('asks', 0.98)
    def window(lo, hi):
        i, j = np.searchsorted(ts, lo, 'left'), np.searchsorted(ts, hi, 'right')
        return [F[k][1] for k in range(i, j)]
    before = window(pr['acc'] - 600, pr['acc'] - 1)
    during = window(pr['acc'] + 5, pr['end'] - 5)
    if not before or not during:
        res['no_frame_in_a_window'] += 1; continue
    b0 = size_at(before[-1].get(side), px); p0 = size_at((before[-1].get('settlementsPending') or {}).get(side), px)
    bd = max(size_at(x.get(side), px) for x in during) - b0
    pd_ = max(size_at((x.get('settlementsPending') or {}).get(side), px) for x in during) - p0
    deltas_book.append(bd); deltas_pend.append(pd_)
    res['checked'] += 1
    res['book_plus_its_shares'] += abs(bd - pr['sh']) < .51
    res['pending_plus_its_shares'] += abs(pd_ - pr['sh']) < .51
print('probes', len(probes), dict(res))
db, dp = np.array(deltas_book), np.array(deltas_pend)
print('book delta during hold: share > 0', round(float((db > 0).mean()), 4), 'quantiles', np.percentile(db, [50, 90, 99]).round(2))
print('pending delta during hold: share > 0', round(float((dp > 0).mean()), 4), 'quantiles', np.percentile(dp, [50, 90, 99]).round(2))
