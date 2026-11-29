"""Attach two frozen received-clock Binance signals to actual live retreat decisions."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'retreat_timing_20261129'
sys.path.insert(0,str(OLD))
import transfer as T
import book_signal as B
sys.path.insert(0,str(B.SOURCE))
import public_score
ev=T.ev
edges=ev.R.MM.TR.T.P.frozen_edges()
model=json.loads((B.HERE/'model.json').read_text())
assert B.DELAY==ev.R.MM.B_IN==4 and B.digest(B.HERE/'model.json')==T.H.HASHES[B.HERE/'model.json']

def evidence(t,act,start,side,clock,mask,pclock,px):
    lower=max(t-300,act)
    updates=clock[clock.searchsorted(lower):clock.searchsorted(t)]
    grids=start+50*np.arange(np.ceil((lower-start)/50),np.ceil((t-start)/50))
    times=np.unique(np.r_[updates, grids, [act] if lower<=act<t else [], t])
    assert times[0]>=lower and times[-1]==t
    ret=ev.adverse(pclock,px,times,edges)[side]
    book=(T.H.local.flags(clock,mask,times)&(1<<side))!=0
    def profile(h):
        prev=times[:-1][h[:-1]]
        return bool(h[-1]),float(t-prev[0]) if len(prev) else None
    return *profile(ret),*profile(book)

def fixture():
    c=np.array([0,300,370,405,420,450,480])
    mask=np.array([0,1,0,2,0,1,0])
    px=np.ones(len(c))*4
    assert evidence(420,390,0,0,c,mask,c,px)==(False,None,False,None)
    assert evidence(420,390,0,1,c,mask,c,px)==(False,None,False,15)
    assert evidence(450,415,0,0,c,mask,c,px)==(False,None,True,None)
    # The pre-move book signal may be OFF by the time return pressure appears.
    px[4:]*=.995
    assert evidence(420,390,0,0,c,mask,c,px)[0]
    assert not evidence(420,390,0,1,c,mask,c,px)[0]

def raw_slice(lo,hi,hashes):
    # Raw files are named by recorder hour; include the earlier/later file at boundaries.
    initial=pd.Timestamp(lo-15000,unit='ms',tz='UTC').floor('h')
    end=pd.Timestamp(hi+15000,unit='ms',tz='UTC').floor('h')
    pieces=[]
    for ts in pd.date_range(initial,end,freq='h'):
        stem=ts.strftime('%Y%m%d_%H')
        h=hashes[stem]
        a=B.raw_hour(stem,h['sha256'] if isinstance(h,dict) else h)
        pieces.append(a[a.E.between(lo-3000,hi+1000)].copy())
    f=pd.concat(pieces).sort_values('E',kind='stable').drop_duplicates('E',keep='last')
    st=B.arrays(f)
    ex=st[0]
    assert ex[0]<lo-1000 and ex[-1]>=hi-300
    j=ex.searchsorted(ex[0]+300)
    mm=np.zeros(len(ex),dtype=np.uint8)
    for s,d in [(0,-1),(1,1)]:
        x,prior=B.features(st,ex[j:],d)
        mm[j:]|=((~prior)&(B.linear(x,model)>=model['cutoff'])).astype(np.uint8)<<s
    return ex+B.DELAY,mm,(st[1]+st[3])/2

def measure(rows,clock,mask,pclock,px):
    result=[]
    for o in rows.itertuples(index=False):
        a=o.start+o.signal
        r,pr,b,pb=evidence(a,o.start+o.act,o.start,o.side,clock,mask,pclock,px)
        out=o._asdict()
        out.update(pressure_now=r,book_now=b,pressure_prior_lead=pr,book_prior_lead=pb)
        result.append(out)
    return result

def october():
    folder=B.DATA/OLD.name
    o=pd.read_csv(folder/'orders.csv.gz',float_precision='round_trip')
    z=o[o.sampled|(((o.m==3716727)&(o.gid==175))|((o.m==3699278)&(o.gid==0)))].copy()
    assert z.sampled.sum()==313 and z.signal.notna().all() and not z.duplicated(['m','gid']).any()
    fill=pd.read_csv(folder/'fills.csv.gz',float_precision='round_trip')
    post=fill[fill.lead>=0].groupby(['m','gid']).t.min().rename('first_fill')
    z=z.join(post,on=['m','gid'])
    gold=json.loads((OLD/'exact.json').read_text())
    fs=z[z.sampled].dropna(subset=['first_fill'])
    assert len(fs)==gold['economic_fill_after_signal'] and sum(fs.first_fill-fs.signal>=37)==gold['first_subsequent_fill_preventable']
    hashes=json.loads((HERE.parent/'take_signal_20261125/bn_events.json').read_text())['files']
    out=[]
    for day,g in z.groupby('day'):
        file=B.DATA/'ladder_rest_v1_20261121/days'/f'{day}.jsonl.gz'
        src=HERE.parent/'ladder_rest_20261121/outputs/days'/f'{day}.json'
        assert B.digest(file)==json.loads(src.read_text())['sha256']['gz']
        starts={r['m']:r['ledger']['ident']['start_abs_ms'] for r in map(json.loads,gzip.open(file,'rt')) if r['status']=='complete'}
        for m,group in g.groupby('m'):
            v=group.assign(start=starts[m])
            clk,mask,px=raw_slice(starts[m]+v.signal.min()-300,starts[m]+v.signal.max(),hashes)
            out.extend(measure(v,clk,mask,clk,px))
        print(day,'matched',len(g),flush=True)
    return pd.DataFrame(out)

def november():
    z=pd.read_csv(HERE/'nov_events.csv',float_precision='round_trip')
    cached=B.OUT/T.DAY/'alerts.npz'
    assert B.digest(cached)==T.H.HASHES[cached]
    with np.load(cached) as a:
        clock,mask=a['clock'],a['mask']
    path=T.H.BASE/f'pressure_{T.DAY}.parquet'
    assert B.digest(path)==json.loads((T.H.BASE/T.DAY/'inputs.json').read_text())[path.name]
    pressure=pd.read_parquet(path)
    pclock=pressure.k_ms.to_numpy()+B.DELAY
    mids=pressure.mid.to_numpy()
    # Rebuild every score in one actual November market slice as a cross-implementation check.
    v=z[z.m.eq(z.m.min())]; ts=v.start+v.signal
    hashes=json.loads((T.H.BASE/f'grid_{T.DAY}.json').read_text())['inputs']
    clk,raw,px=raw_slice(ts.min()-300,ts.max(),hashes)
    idx=(clk>=ts.min()-300)&(clk<=ts.max())
    jj=clock.searchsorted(clk[idx])
    np.testing.assert_array_equal(clock[jj],clk[idx])
    np.testing.assert_array_equal(mask[jj],raw[idx])
    print('November raw vs archived Binance bit parity',int(idx.sum()))
    return pd.DataFrame(measure(z,clock,mask,pclock,mids))

def summary(z):
    pr=z.pressure_prior_lead.notna()
    pb=z.book_prior_lead.notna()
    either=z.pressure_now|z.book_now
    late=z.first_fill.notna()&((z.first_fill-z.signal)<37)
    pad=z.first_fill-z.signal-37
    timely=late&((pad+z.pressure_prior_lead>=0)|(pad+z.book_prior_lead>=0))
    return dict(n=len(z),pressure_now=int(z.pressure_now.sum()),book_now=int(z.book_now.sum()),both_now=int((z.pressure_now&z.book_now).sum()),
        either_now=int(either.sum()),prior_pressure=int(pr.sum()),prior_book=int(pb.sum()),prior_only=int((~either&(pr|pb)).sum()),
        none_now_or_prior=int((~(either|pr|pb)).sum()),late=int(late.sum()),earlier_actionable=int(timely.sum()))
if __name__=='__main__':
    fixture()
    octo=october()
    nov=november()
    octo.to_csv(HERE/'oct_overlap.csv',index=False)
    nov.to_csv(HERE/'nov_overlap.csv',index=False)
    out={k:summary(v) for k,v in [('oct313',octo[octo.sampled]),('nov699',nov),('nov_bid',nov[nov.side.eq(0)]),('nov_ask',nov[nov.side.eq(1)])]}
    assert out['oct313']['late']==33 and out['nov699']['n']==699
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
    print(octo[octo.price.eq(48)&octo.gid.isin([0,175])&octo.m.isin([3699278,3716727])][['m','gid','pressure_now','book_now','pressure_prior_lead','book_prior_lead']])
