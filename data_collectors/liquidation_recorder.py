"""Record public liquidations: Binance USD-M futures' all-market forceOrder stream and OKX's REST liquidation history.

Why (P-2026-005, taker line, 2026-11-30): research's item b asks whether the Binance sweeps after the top taker's ahead
fires are liquidations. No free archive holds liquidations for past days (Binance Vision has none for USD-M; OKX's REST
keeps about the last day), so they are recorded from now on. Public market data only; nothing is sent but reads.

Measured 2026-11-30 from this host (scratch listeners: 139 Binance and 38 OKX liquidations):
  - Binance pushes a liquidation about 1 s after its fill (E - o.T median 1,004 ms, q10 902) and keeps only the latest
    order per symbol per second. The @trade stream does not flag liquidation fills: X is MARKET, RPI or NA, and 61 of
    61 liquidations printed as MARKET / RPI trades in their own ms.
  - OKX's REST returns every filled liquidation with a ms ts (1,880 of 2,260 gaps under 1 s), about 22 h back. Its WS
    pushes 1.2-1.9 s after ts.
Endpoint pitfall (verified 2026-11-30): !forceOrder@arr delivers only on the routed /market path; the legacy /stream
and /ws paths connect and stay silent.

Storage under data/liquidations/ (gitignored):
  runs.jsonl                                 one manifest line per start
  binance_forceOrder/YYYYMMDD_HH.jsonl[.gz]  {"recv_ns", "raw"}: recv_ns = wall clock ns right after ws.recv, before
                                             any parsing; raw = the message text unchanged. Closed hours are gzipped.
  binance_forceOrder/conn.jsonl              connection opens, closes and stops: a span without an open connection is a
                                             gap, never "no liquidations"
  okx/<instFamily>/YYYYMMDD.jsonl            one filled liquidation per line (UTC day of its ts), de-duplicated, with
                                             instId, instFamily and fetch_ns
  okx/polls.jsonl                            one line per poll and family; reached_known false means the history ran
                                             out before the newest record already held: a gap

Run as the user unit data_collectors/systemd/liquidation-collector.service. Selftest: --selftest.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'liquidations'
SCHEMA = 'liquidations_v1'
BN_URL = 'wss://fstream.binance.com/market/stream?streams=!forceOrder@arr'
BN_SILENCE_S = 900.
OKX_URL = 'https://www.okx.com/api/v5/public/liquidation-orders?instType=SWAP&state=filled&limit=100&instFamily='
OKX_FAMILIES = ('BTC-USDT', 'BTC-USD', 'ETH-USDT')
OKX_POLL_S = 600.
OKX_PAGES = 80
OKX_SLEEP_S = 0.2
DAY_MS = 86400000
UA = {'User-Agent': 'ctaNew-research'}


def jline(f, obj):
    f.write(json.dumps(obj, separators=(',', ':')) + '\n')
    f.flush()


class HourFiles:
    """Append lines to the UTC hour's file; gzip every closed hour, also those a crash left plain."""

    def __init__(self, d: Path):
        self.d, self.hour, self.f = d, None, None
        d.mkdir(parents=True, exist_ok=True)
        self.compress_closed(time.strftime('%Y%m%d_%H', time.gmtime()))

    def compress_closed(self, keep):
        for p in sorted(self.d.glob('*_??.jsonl')):
            if p.stem != keep:
                with open(p, 'rb') as src, gzip.open(str(p) + '.gz', 'ab') as dst:
                    shutil.copyfileobj(src, dst)
                p.unlink()

    def write(self, ns: int, line: str):
        hour = time.strftime('%Y%m%d_%H', time.gmtime(ns / 1e9))
        if hour != self.hour:
            if self.f:
                self.f.close()
            self.hour = hour
            self.compress_closed(hour)
            self.f = open(self.d / f'{hour}.jsonl', 'a')
        self.f.write(line + '\n')
        self.f.flush()


async def binance(out: HourFiles, conn_log):
    import websockets
    backoff = 1.
    while True:
        try:
            async with websockets.connect(BN_URL, max_size=2 ** 22, ping_interval=20, ping_timeout=20) as ws:
                jline(conn_log, {'event': 'open', 'ns': time.time_ns()})
                backoff = 1.
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=BN_SILENCE_S)
                    ns = time.time_ns()
                    raw = raw.decode() if isinstance(raw, bytes) else raw
                    out.write(ns, json.dumps({'recv_ns': ns, 'raw': raw}, separators=(',', ':')))
        except Exception as e:  # CancelledError is not an Exception: a stop propagates
            jline(conn_log, {'event': 'close', 'ns': time.time_ns(), 'reason': repr(e)[:200]})
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2, 60.)


def okx_get(fam, after=None):
    u = OKX_URL + fam + ('' if after is None else f'&after={after}')
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30) as r:
        js = json.loads(r.read())
    if js.get('code') != '0':
        raise ValueError(f"OKX_CODE {js.get('code')} {js.get('msg')}")
    return [dict(d, instId=x['instId']) for x in js.get('data', []) for d in x['details']]


def okx_key(r):
    return (r['instId'], r['ts'], r['side'], r['posSide'], r['sz'], r['bkPx'])


class OkxFamily:
    """Walk OKX's liquidation history from the newest record back until it overlaps what is held (after = ts < after)."""

    def __init__(self, root: Path, fam: str, get):
        self.d, self.fam, self.get = root / fam, fam, get
        self.d.mkdir(parents=True, exist_ok=True)
        self.seen, self.max_ts = {}, None
        for p in sorted(self.d.glob('*.jsonl'))[-2:]:
            for line in open(p):
                r = json.loads(line)
                self.seen[okx_key(r)] = int(r['ts'])
                self.max_ts = max(self.max_ts or 0, int(r['ts']))

    def poll(self, polls_log):
        fetch_ns, new, after, lo, hi, reached, truncated, err, pages = time.time_ns(), {}, None, None, None, None, True, None, 0
        try:
            for pages in range(1, OKX_PAGES + 1):
                page = self.get(self.fam, after)
                if not page:
                    truncated = False
                    break
                ts = [int(r['ts']) for r in page]
                lo, hi = min(ts) if lo is None else min(lo, min(ts)), max(ts) if hi is None else max(hi, max(ts))
                fresh = [r for r in page if okx_key(r) not in self.seen and okx_key(r) not in new]
                new.update((okx_key(r), r) for r in fresh)
                if self.max_ts is not None and min(ts) < self.max_ts:
                    truncated = False
                    break
                # ts <= min again, so records sharing the boundary ms are not skipped; strict once a page adds nothing
                after = min(ts) + 1 if fresh else min(ts)
                time.sleep(OKX_SLEEP_S)
            if self.max_ts is not None:
                reached = lo is not None and lo < self.max_ts
        except Exception as e:
            err, new = repr(e)[:200], {}
        by_day = {}
        for r in sorted(new.values(), key=lambda r: int(r['ts'])):
            day = time.strftime('%Y%m%d', time.gmtime(int(r['ts']) / 1e3))
            by_day.setdefault(day, []).append(dict(r, instFamily=self.fam, fetch_ns=fetch_ns))
        for day, rows in by_day.items():
            with open(self.d / f'{day}.jsonl', 'a') as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(',', ':')) + '\n')
        for k, r in new.items():
            self.seen[k] = int(r['ts'])
            self.max_ts = max(self.max_ts or 0, int(r['ts']))
        if self.max_ts is not None:
            self.seen = {k: t for k, t in self.seen.items() if t >= self.max_ts - 2 * DAY_MS}
        jline(polls_log, {'fam': self.fam, 'fetch_ns': fetch_ns, 'pages': pages, 'n_new': len(new), 'oldest_ts': lo,
                          'newest_ts': hi, 'reached_known': reached, 'truncated': truncated if err is None else None,
                          'error': err})
        return len(new)


async def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(ROOT.parents[1]), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    with open(ROOT / 'runs.jsonl', 'a') as f:
        jline(f, {'schema': SCHEMA, 'pid': os.getpid(), 'started_at_ns': time.time_ns(), 'git_head': head.stdout.strip(),
                  'stamp_point': 'IMMEDIATELY_AFTER_WS_RECV_BEFORE_JSON_PARSE', 'binance_url': BN_URL,
                  'okx_families': list(OKX_FAMILIES), 'okx_poll_s': OKX_POLL_S})
    out = HourFiles(ROOT / 'binance_forceOrder')
    conn_log = open(ROOT / 'binance_forceOrder' / 'conn.jsonl', 'a')
    (ROOT / 'okx').mkdir(exist_ok=True)
    polls_log = open(ROOT / 'okx' / 'polls.jsonl', 'a')
    fams = [OkxFamily(ROOT / 'okx', f, okx_get) for f in OKX_FAMILIES]

    async def okx_loop():
        while True:
            for fam in fams:
                await asyncio.to_thread(fam.poll, polls_log)
            await asyncio.sleep(OKX_POLL_S)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, stop.set)
    tasks = [asyncio.create_task(binance(out, conn_log)), asyncio.create_task(okx_loop())]
    waiter = asyncio.create_task(stop.wait())
    await asyncio.wait(tasks + [waiter], return_when=asyncio.FIRST_COMPLETED)
    for t in tasks:
        t.cancel()
    jline(conn_log, {'event': 'stop', 'ns': time.time_ns()})
    for t in tasks:
        if t.done() and not t.cancelled() and t.exception():
            raise t.exception()


def selftest():
    def fake_get(history, size):
        def get(fam, after=None):
            rows = sorted((r for r in history if after is None or int(r['ts']) < after), key=lambda r: -int(r['ts']))
            return [dict(r) for r in rows[:size]]
        return get

    def rec(ts, sz='1'):
        return {'instId': 'BTC-USDT-SWAP', 'ts': str(ts), 'side': 'buy', 'posSide': 'short', 'sz': sz, 'bkPx': '1'}

    def held(d):
        return [json.loads(line) for p in sorted(d.glob('*.jsonl')) for line in open(p)]

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # Binance writer: every line round-trips, closed hours are gzipped, a crash-left plain hour is gzipped at start
        hf = HourFiles(td / 'bn')
        t0 = 1790000000 * 10 ** 9
        msgs = [(t0 + i * 10 ** 12, json.dumps({'e': 'forceOrder', 'i': i})) for i in range(10)]
        for ns, raw in msgs:
            hf.write(ns, json.dumps({'recv_ns': ns, 'raw': raw}))
        hf.f.close()
        n_hours = len({time.strftime('%Y%m%d_%H', time.gmtime(ns / 1e9)) for ns, _ in msgs})
        assert n_hours >= 3 and len(list((td / 'bn').glob('*.jsonl'))) == 1
        assert len(list((td / 'bn').glob('*.jsonl.gz'))) == n_hours - 1
        HourFiles(td / 'bn')
        assert not list((td / 'bn').glob('*.jsonl'))
        back = [json.loads(line) for p in sorted((td / 'bn').glob('*.gz')) for line in gzip.open(p, 'rt')]
        assert [(b['recv_ns'], b['raw']) for b in back] == msgs, 'binance lines lost or reordered'

        # OKX: the first walk keeps every record once, three sharing one ms included, at every page alignment
        logp = td / 'polls.jsonl'
        log = open(logp, 'a')
        for g in (1100, 1090, 1080, 1070):
            hist = [rec(1000 + 10 * i) for i in range(20)] + [rec(g, '2'), rec(g, '3')]
            fam = OkxFamily(td / f'okx{g}', 'BTC-USDT', fake_get(hist, 4))
            assert fam.poll(log) == 22 and len(held(fam.d)) == 22, f'records sharing a ms lost at {g}'
        # a later poll adds only the new records and reports the overlap
        hist2 = hist + [rec(2000 + i) for i in range(9)]
        fam.get = fake_get(hist2, 4)
        assert fam.poll(log) == 9 and len(held(fam.d)) == 31
        last = json.loads(open(logp).read().splitlines()[-1])
        assert last['reached_known'] is True and last['truncated'] is False
        # a restart reloads what is held and writes nothing again
        fam2 = OkxFamily(fam.d.parent, 'BTC-USDT', fake_get(hist2, 4))
        assert fam2.poll(log) == 0 and len(held(fam.d)) == 31
        # history that ran out before the held records is flagged as a gap
        fam2.get = fake_get([rec(5000 + i) for i in range(6)], 4)
        assert fam2.poll(log) == 6
        last = json.loads(open(logp).read().splitlines()[-1])
        assert last['reached_known'] is False and last['truncated'] is False, last
        # known-bad: an error answer writes nothing, is logged and does not raise
        def bad(fam, after=None):
            raise ValueError('OKX_CODE 50011 Too Many Requests')
        fam2.get = bad
        assert fam2.poll(log) == 0 and len(held(fam.d)) == 37
        last = json.loads(open(logp).read().splitlines()[-1])
        assert last['error'].startswith("ValueError('OKX_CODE 50011") and last['n_new'] == 0, last
        # an error after the first page keeps nothing, so the next walk still reaches the held records (no hole)
        hist3 = [rec(5000 + i) for i in range(6)] + [rec(6000 + i) for i in range(10)]
        calls = []
        def flaky(fam, after=None):
            calls.append(after)
            if len(calls) == 2:
                raise ValueError('OKX_CODE 50011 Too Many Requests')
            return fake_get(hist3, 4)(fam, after)
        fam2.get = flaky
        assert fam2.poll(log) == 0 and len(held(fam.d)) == 37
        fam2.get = fake_get(hist3, 4)
        assert fam2.poll(log) == 10 and len(held(fam.d)) == 47
        assert json.loads(open(logp).read().splitlines()[-1])['reached_known'] is True
        keys = [okx_key(r) for r in held(fam.d)]
        assert len(keys) == len(set(keys)), 'duplicate records held'
    print('selftest ok')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    selftest() if a.selftest else asyncio.run(run())
