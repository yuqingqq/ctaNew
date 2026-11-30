"""Record cross-venue BTC flow the nine-venue report did not cover: Binance USD-M BTCUSDC perp, Binance COIN-M BTCUSD_PERP, Deribit BTC
options trades and Hyperliquid BTC trades with their addresses.

Why (P-2026-005, taker line, 2026-11-30; USER: "我们从现在先开始记录这些数据"): research asks whether the Binance BTCUSDT sweeps after
the top taker's ahead fires start elsewhere first: on Binance's other BTC perps, as a market maker's delta hedge after an option trade,
or by one actor trading several venues at once (Hyperliquid trades name both addresses). Public market data only; nothing is sent but
subscriptions and pings.

Checked from this host on 2026-11-30 (45 s each):
  - BTCUSDC bookTicker and trade deliver only on fstream's legacy /stream path (the routed /market path stays silent);
  - COIN-M btcusd_perp bookTicker, trade and aggTrade deliver on dstream's /stream;
  - Deribit's raw trade channels need a login; trades.option.BTC.100ms is public (each trade keeps its own ms timestamp);
  - Hyperliquid trades carry coin, side, px, sz, time, hash, tid and users [buyer, seller]; it needs an application ping;
  - Binance options (nbstream.binance.com/eoptions) answers 404 here: not recorded.

Storage under data/xflow/<stream>/ (gitignored):
  YYYYMMDD_HH.jsonl[.gz]  {"recv_ns": wall clock ns right after ws.recv, before any parsing, "msg": the message as received}; closed
                          hours are gzipped
  conn.jsonl              open / subscribed / close / stop: a span without an open connection is a gap, never "no flow"
  ../runs.jsonl           one manifest line per start

Run as the user unit data_collectors/systemd/xflow-collector.service. Selftest: --selftest (a local websocket server).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from data_collectors.liquidation_recorder import HourFiles, jline

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'xflow'
SCHEMA = 'xflow_v1'
STREAMS = {
    'binance_usdm_btcusdc': dict(url='wss://fstream.binance.com/stream?streams=btcusdc@bookTicker/btcusdc@trade', sub=None,
                                 app_ping=None, silence_s=120.),
    'binance_coinm_btcusd_perp': dict(url='wss://dstream.binance.com/stream?streams=btcusd_perp@bookTicker/btcusd_perp@trade/'
                                          'btcusd_perp@aggTrade', sub=None, app_ping=None, silence_s=120.),
    'deribit_btc_options_trades': dict(url='wss://www.deribit.com/ws/api/v2',
                                       sub={'jsonrpc': '2.0', 'id': 1, 'method': 'public/subscribe',
                                            'params': {'channels': ['trades.option.BTC.100ms']}}, app_ping=None, silence_s=1800.),
    'hyperliquid_btc_trades': dict(url='wss://api.hyperliquid.xyz/ws', sub={'method': 'subscribe', 'subscription': {'type': 'trades', 'coin': 'BTC'}},
                                   app_ping=({'method': 'ping'}, 30.), silence_s=300.),
}


def line_of(ns: int, raw) -> str:
    raw = raw.decode() if isinstance(raw, bytes) else raw
    raw = raw.strip().replace('\n', ' ')
    if raw[:1] in '{[':
        return f'{{"recv_ns":{ns},"msg":{raw}}}'
    return json.dumps({'recv_ns': ns, 'msg_text': raw}, separators=(',', ':'))


async def stream(name: str, cfg: dict, out: HourFiles, conn_log):
    import websockets
    backoff = 1.
    while True:
        pinger = None
        try:
            async with websockets.connect(cfg['url'], max_size=2 ** 23, ping_interval=20, ping_timeout=20, open_timeout=20) as ws:
                jline(conn_log, {'event': 'open', 'ns': time.time_ns()})
                if cfg['sub']:
                    await ws.send(json.dumps(cfg['sub']))
                    jline(conn_log, {'event': 'subscribed', 'ns': time.time_ns()})
                if cfg['app_ping']:
                    msg, every = cfg['app_ping']

                    async def ping_loop():
                        while True:
                            await asyncio.sleep(every)
                            await ws.send(json.dumps(msg))
                    pinger = asyncio.create_task(ping_loop())
                backoff = 1.
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=cfg['silence_s'])
                    ns = time.time_ns()
                    out.write(ns, line_of(ns, raw))
        except Exception as e:  # CancelledError is not an Exception: a stop propagates
            jline(conn_log, {'event': 'close', 'ns': time.time_ns(), 'reason': repr(e)[:200]})
        finally:
            if pinger:
                pinger.cancel()
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2, 60.)


async def run(root: Path = ROOT, streams: dict = STREAMS, stop_after_s: float | None = None):
    root.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(Path(__file__).resolve().parents[1]), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    with open(root / 'runs.jsonl', 'a') as f:
        jline(f, {'schema': SCHEMA, 'pid': os.getpid(), 'started_at_ns': time.time_ns(), 'git_head': head.stdout.strip(),
                  'stamp_point': 'IMMEDIATELY_AFTER_WS_RECV_BEFORE_JSON_PARSE', 'streams': {k: v['url'] for k, v in streams.items()}})
    outs, logs = {}, {}
    for name in streams:
        outs[name] = HourFiles(root / name)
        logs[name] = open(root / name / 'conn.jsonl', 'a')
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, stop.set)
    tasks = [asyncio.create_task(stream(n, c, outs[n], logs[n])) for n, c in streams.items()]
    async def until_stop():
        if stop_after_s is None:
            await stop.wait()
        else:                                       # the selftest's fixed run time
            await asyncio.sleep(stop_after_s)
    waiter = asyncio.create_task(until_stop())
    await asyncio.wait(tasks + [waiter], return_when=asyncio.FIRST_COMPLETED)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    for name in streams:
        jline(logs[name], {'event': 'stop', 'ns': time.time_ns()})
        if outs[name].f:
            outs[name].f.close()
    for t in tasks:
        if t.done() and not t.cancelled() and t.exception():
            raise t.exception()


def selftest():
    import websockets

    got = {'pings': 0, 'subs': 0, 'conns': 0}

    async def handler(ws):
        got['conns'] += 1
        n = got['conns']
        async def reader():
            async for m in ws:
                d = json.loads(m)
                got['pings'] += d.get('method') == 'ping'
                got['subs'] += d.get('method') == 'subscribe'
        rt = asyncio.create_task(reader())
        if n == 1:                                  # three messages, then the server closes
            for i in range(3):
                await ws.send(json.dumps({'i': i, 'n': n}))
            await asyncio.sleep(.3)
            await ws.close()
        else:                                       # second connection: silent, so the client's silence watchdog must fire
            await asyncio.sleep(2.)
        rt.cancel()

    async def main(td):
        async with websockets.serve(handler, '127.0.0.1', 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            cfg = {'fake': dict(url=f'ws://127.0.0.1:{port}', sub={'method': 'subscribe'}, app_ping=({'method': 'ping'}, .1), silence_s=.6)}
            await run(Path(td), cfg, stop_after_s=3.5)

    with tempfile.TemporaryDirectory() as td:
        asyncio.run(main(td))
        d = Path(td) / 'fake'
        lines = [json.loads(x) for p in sorted(d.glob('*.jsonl')) if p.name != 'conn.jsonl' for x in open(p)]
        lines += [json.loads(x) for p in sorted(d.glob('*.jsonl.gz')) for x in __import__('gzip').open(p, 'rt')]
        assert [m['msg']['i'] for m in lines] == [0, 1, 2] and all(isinstance(m['recv_ns'], int) for m in lines), lines
        ev = [json.loads(x)['event'] for x in open(d / 'conn.jsonl')]
        assert ev[:3] == ['open', 'subscribed', 'close'] and ev.count('open') >= 2 and ev[-1] == 'stop', ev
        reasons = [json.loads(x).get('reason', '') for x in open(d / 'conn.jsonl')]
        assert any('TimeoutError' in r for r in reasons), reasons      # the silent second connection was ended by the watchdog
        assert got['subs'] >= 2 and got['pings'] >= 2, got
        assert json.loads(open(Path(td) / 'runs.jsonl').read())['schema'] == SCHEMA
    assert line_of(5, '{"a": 1}\n') == '{"recv_ns":5,"msg":{"a": 1}}', line_of(5, '{"a": 1}\n')
    assert json.loads(line_of(5, 'not json'))['msg_text'] == 'not json'
    print('selftest ok')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    selftest() if a.selftest else asyncio.run(run())
