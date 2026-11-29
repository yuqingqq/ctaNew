"""Census of same-side Binance midpoint changes preceding a recorded same-side PF retreat."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 'retreat_binance_overlap_20261129'
sys.path.insert(0, str(PRIOR))
import overlap as O

def onset(f, j, side, p):
    bid, ask = f[:, 2], f[:, 12]
    assert 0 <= bid[j] < p < ask[j] <= 100
    valid = (bid >= 0) & (bid < ask) & (ask <= 100)
    beyond = (bid < p) if side == 0 else (ask > p)
    i = j
    while i > 0 and valid[i-1] and beyond[i-1]:
        i -= 1
    if not i:
        return None, 'left_censored'
    if not valid[i-1]:
        return None, 'invalid_predecessor'
    if f[i-1, 0] == f[i, 0]:
        return None, 'ambiguous_source_tie'
    return i, 'crossing'

def moves(k, mid, side, lo, hi):
    a,b = k.searchsorted([int(np.ceil(lo)), int(np.ceil(hi))])
    assert 0 < a <= b < len(k)
    sign = -1 if side == 0 else 1
    path = mid[a-1:b] * sign
    adverse = np.flatnonzero(np.diff(path) > 0)
    return dict(any_adverse=bool(len(adverse)), any_change=b>a,
                net_adverse_usd=round(float(path[-1]-path[0]), 4),
                first_lead_ms=hi-k[a+adverse[0]] if len(adverse) else None)

def fixture():
    k = np.array([1,100,110,120,130,150,180])
    mid = np.array([87.,86.,86.5,87.,85.,84.,83.])
    assert moves(k,mid,0,100,130)==dict(any_adverse=True,any_change=True,net_adverse_usd=0.,first_lead_ms=30)
    assert not moves(k,mid,0,110,130)['any_adverse']
    assert moves(k,mid,1,110,130)['any_adverse']
    f=np.zeros((5,22)); f[:,0]=[0,10,20,30,40]; f[:,2]=[48,47,48,47,46]; f[:,12]=52
    assert onset(f,4,0,48)==(3,'crossing')
    assert onset(f,4,0,49)==(None,'left_censored')
    f[3,0]=20
    assert onset(f,4,0,48)[1]=='ambiguous_source_tie'

def prices(path, sha):
    assert O.B.digest(path)==sha
    d=pd.read_parquet(path,columns=['k_ms','mid'])
    k,mid=d.k_ms.to_numpy(),d.mid.to_numpy()
    assert (np.diff(k)>0).all() and np.isfinite(mid).all()
    return k,mid

def analyze(group, fr, bn):
    k,mid=bn
    fr=np.asarray(fr)
    assert (np.diff(fr[:,0])>=0).all() and (np.diff(fr[:,1])>=0).all()
    for x in group.itertuples():
        j=fr[:,1].searchsorted(x.signal,'right')-1
        assert j>=0
        i,status=onset(fr,j,x.side,x.price)
        quiet=not(x.pressure_now or x.book_now or pd.notna(x.pressure_prior_lead) or pd.notna(x.book_prior_lead))
        row=dict(day=x.day,m=x.m,gid=x.gid,price=x.price,side=x.side,quiet=quiet,status=status,act=x.act,signal=x.signal)
        if i is not None:
            src,rec=fr[i,:2]
            row.update(source=src,receipt=rec)
            for label,hi in [('source',src+x.start),('received',rec+x.start-O.B.DELAY)]:
                stats=moves(k,mid,x.side,hi-300,hi)
                row.update({f'{label}_{name}':v for name,v in stats.items()})
        yield row

def november():
    day=O.T.DAY
    root=O.T.H.BASE
    z=pd.read_csv(PRIOR/'nov_overlap.csv',float_precision='round_trip').assign(day=int(day))
    p=root/f'pressure_{day}.parquet'
    bn=prices(p,json.loads((root/day/'inputs.json').read_text())[p.name])
    directory=root/'step1'/day
    reg=pd.read_parquet(directory/'registry.parquet').set_index('mid')
    reg['hour']=(reg.ws.astype('int64')%86400)//3600
    groups=dict(tuple(z.groupby('m')))
    for m,status,path,info in O.ev.H.worlds(day,directory,reg.sort_values('ws'),False):
        if m not in groups:
            continue
        g=groups.pop(m)
        assert status=='complete' and (g.start==info['t_start']).all()
        ident=O.ev.R.MM.ident_of(day,m,reg.at[m,'ws']*1000,info,path)
        assert (g.tape_id==ident['tape_id']).all()
        yield from analyze(g,path['frames'],bn)
    assert not groups

def october():
    M=O.ev.R.X.M
    z=pd.read_csv(PRIOR/'oct_overlap.csv',float_precision='round_trip')
    p=O.B.DATA/'take_signal_20261125/bn_changes.parquet'
    bn=prices(p,json.loads((HERE.parent/'take_signal_20261125/bn_events.json').read_text())['out_sha256'])
    for day,group in z.groupby('day'):
        path=O.B.DATA/'ladder_rest_v1_20261121/days'/f'{day}.jsonl.gz'
        sha=json.loads((HERE.parent/'ladder_rest_20261121/outputs/days'/f'{day}.json').read_text())['sha256']['gz']
        assert O.B.digest(path)==sha
        rr={r['m']:r for r in map(json.loads,gzip.open(path,'rt')) if r['status']=='complete'}
        src=M.KP.Tape()
        ws={int(w[0]['m']):w for w in src.pairs(src.load(str(day),list(rr),src.offset(str(day))))}
        for m,g in group.groupby('m'):
            r=rr[m]
            path,status,info=M.market_path(ws[m],r['ws'])
            assert status=='complete' and (g.start==info['t_start']).all()
            assert M.BE.tape_id(path['frames'],path['trades'],path['mark'])==r['ledger']['tape_id']
            yield from analyze(g,path['frames'],bn)

if __name__=='__main__':
    fixture()
    for name,fn,n in [('nov',november,699),('oct',october,314)]:
        out=pd.DataFrame(fn())
        assert len(out)==n and not out.duplicated(['day','m','gid']).any()
        out.to_csv(HERE/f'{name}.csv',index=False)
        print(name,out.status.value_counts().to_dict(),flush=True)
