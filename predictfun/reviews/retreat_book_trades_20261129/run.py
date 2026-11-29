"""Matched top-of-book and trade flow on recorded Predict.fun retreats."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'retreat_raw_lead_20261129'
sys.path.insert(0,str(PREV.parent/'retreat_binance_overlap_20261129'))
import overlap as O

def controls(rows):
    root=O.T.H.BASE
    directory=root/'step1'/O.T.DAY
    reg=pd.read_parquet(directory/'registry.parquet').set_index('mid')
    reg['hour']=(reg.ws.astype('int64')%86400)//3600
    groups=dict(tuple(rows.groupby('m')))
    for m,status,path,info in O.ev.H.worlds(O.T.DAY,directory,reg.sort_values('ws'),False):
        if m not in groups:
            continue
        g=groups.pop(m)
        ident=O.ev.R.MM.ident_of(O.T.DAY,m,reg.at[m,'ws']*1000,info,path)
        assert status=='complete' and (g.tape_id==ident['tape_id']).all()
        fr=np.asarray(path['frames']); t=fr[:,0]
        bid,ask=fr[:,2],fr[:,12]
        valid=(bid>=0)&(bid<ask)&(ask<=100)
        for x in g.itertuples():
            i=t.searchsorted(x.source)
            assert i>0 and t[i]==x.source and fr[i,1]==x.receipt
            best=bid if x.side==0 else ask
            ok=(best>=x.price) if x.side==0 else (best<=x.price)
            assert valid[i-1] and ok[i-1] and not ok[i]
            candidates=np.flatnonzero(valid[1:]&valid[:-1]&ok[1:]&(best[:-1]==best[i-1])&
                (t[1:]>t[:-1])&(np.r_[t[2:]!=t[1:-1],True])&
                (t[1:]>=max(x.act+50,x.source-30000))&(t[1:]<=x.source-300)&
                ((x.start+t[1:])//3600000==(x.start+x.source)//3600000))+1
            if x.source-50<x.act or not len(candidates):
                continue
            pick=int.from_bytes(hashlib.sha256(f'bt-v1:{m}:{x.gid}'.encode()).digest()[:8],'big')%len(candidates)
            rec=x._asdict(); rec.update(origin=x.start+t[candidates[pick]],kind='control')
            yield rec
    assert not groups

def population():
    frames=[]
    for name in ['nov','oct']:
        p=pd.read_csv(PREV/f'{name}.csv',float_precision='round_trip')
        if name=='oct':
            p=p[((p.m==3699278)&(p.gid==0))|((p.m==3716727)&(p.gid==175))]
        z=pd.read_csv(O.HERE/f'{name}_overlap.csv',float_precision='round_trip')
        cols=['m','gid','start','first_fill']+(['tape_id'] if name=='nov' else [])
        p=p.merge(z[cols],on=['m','gid'],validate='one_to_one')
        assert len(p)==(699 if name=='nov' else 2)
        p=p[p.status.eq('crossing')].copy()
        p['origin']=p.start+p.source
        p['kind']='retreat'
        frames.append(p)
        if name=='nov':
            frames.append(pd.DataFrame(controls(p)))
    return pd.concat(frames,ignore_index=True).drop(columns=['Index'],errors='ignore')

RAW=O.B.RAW.parents[1]
ERA=1787579334881534478
def load_stream(stream,times):
    names=(['recv','E','T','id','bid','bq','ask','aq'] if stream=='bookTicker'
           else ['recv','E','T','id','price','q','maker'])
    stems=set()
    for t in times:
        for h in (t-31000,t,t+31000):
            stems.add(pd.Timestamp(h,unit='ms',tz='UTC').strftime('%Y%m%d_%H'))
    parts=[]; hashes={}
    for stem in sorted(stems):
        path=RAW/stream/'BTCUSDT'/f'{stem}.csv.gz'
        hashes[stem]=O.B.digest(path)
        for a in pd.read_csv(path,names=names,chunksize=250000):
            e=a.E.to_numpy()
            j=np.searchsorted(times,e-30000)
            keep=(j<len(times))&(times[j.clip(max=len(times)-1)]<=e+30000)&(a.recv>=ERA)
            if keep.any():
                parts.append(a.loc[keep])
    dat=pd.concat(parts).drop_duplicates('id').sort_values(['E','id'])
    if stream=='bookTicker':
        dat=dat[(dat.bid>0)&(dat.ask>dat.bid)&(dat.bq>0)&(dat.aq>0)].drop_duplicates('E',keep='last')
    else:
        assert dat.maker.isin([0,1]).all() and (dat.q>=0).all()
    return dat,hashes

def feature(book,tr,lo,hi,side):
    e,bid,bq,ask,aq=book
    te,signed=tr
    l,r=e.searchsorted([lo,hi]); u,v=te.searchsorted([lo,hi])
    if not (0<l<=r<len(e) and 0<u<=v<len(te)):
        return None
    if max(lo-e[l-1],e[r]-hi,lo-te[u-1],te[v]-hi)>29000:
        return None
    # Separate liquidity changes while each respective best price remains fixed.
    s=slice(l-1,r)
    of=np.sum(np.diff(bq[s])*(np.diff(bid[s])==0))-np.sum(np.diff(aq[s])*(np.diff(ask[s])==0))
    sign=1 if side==1 else -1
    book_btc=round(float(sign*of),8)
    trade_btc=round(float(sign*signed[u:v].sum()),8)
    return book_btc,trade_btc

def fixture():
    e=np.array([0,50,90,100,140,190]); p=np.array([48,48,48,47,47,47]); q=np.array([9,9,3,50,50,50])
    book=e,p,q,p*0+51,q*0+3
    tr=e,np.array([0,0,-2,-100,0,0])
    assert feature(book,tr,60,100,0)==(6,2) and feature(book,tr,60,100,1)==(-6,-2)
    assert feature(book,tr,95,120,0)==(0,100) and feature(book,tr,-2,20,0) is None

def run():
    fixture()
    pop=population()
    times=np.unique(pop.origin.to_numpy())
    manifests={}; chunks=[]
    for day,rows in pop.groupby('day'):
        print('Reading',day,'rows',len(rows),flush=True)
        ts=np.unique(rows.origin.to_numpy())
        b,bt=load_stream('bookTicker',ts); t,tt=load_stream('trade',ts)
        manifests[str(day)]={'book':bt,'trade':tt}
        book=tuple(b[c].to_numpy() for c in ['E','bid','bq','ask','aq'])
        tr=t.E.to_numpy(),(t.q*(1-2*t.maker)).to_numpy()
        for x in rows.itertuples():
            e,bid,bq,ask,aq=book
            lo,hi=e.searchsorted([x.origin-300,x.origin])
            assert lo>0 and hi<len(e)
            mids=(bid[lo-1:hi]+ask[lo-1:hi])/2
            adverse=np.flatnonzero(np.diff(mids)*(1 if x.side else -1)>0)
            if x.kind=='retreat':
                assert bool(len(adverse))==x.source_any_adverse and bool(np.any(np.diff(mids)))==x.source_any_change
            first=e[lo+adverse[0]] if len(adverse) else None
            for label,end in [('lead50',x.origin-50),('pre_mid',first)]:
                if end is None:
                    continue
                v=feature(book,tr,end-250,end,x.side)
                chunks.append(dict(day=day,m=x.m,gid=x.gid,kind=x.kind,side=x.side,quiet=x.quiet,
                        flat=not np.any(np.diff(mids)),first_fill=x.first_fill,signal=x.signal,act=x.act,
                        anchor=x.origin-x.start,measure=label,asof=end-x.start,evaluable=v is not None,
                        book_btc=v[0] if v else np.nan,trade_btc=v[1] if v else np.nan))
    z=pd.DataFrame(chunks)
    z['joint']=(z.book_btc>0)&(z.trade_btc>0)
    assert not z.duplicated(['m','gid','kind','measure']).any()
    z.to_csv(HERE/'observations.csv',index=False)
    (HERE/'inputs.json').write_text(json.dumps(manifests,indent=2)+'\n')
    print('Measured',len(z),flush=True)

if __name__=='__main__':
    run()
