"""Direct joint-flow alert on the recorded Binance event clock."""
import json
from inspect import getclosurevars
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import importlib.util

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'retreat_book_trades_20261129'
spec=importlib.util.spec_from_file_location('joint_measurement',PRIOR/'run.py')
flow=importlib.util.module_from_spec(spec)
spec.loader.exec_module(flow)
O=flow.O
T=O.T
E=T.ev
BASE=T.H.BASE
DAY=T.DAY
KEYS=T.H.KEYS
reference=pd.read_csv(T.HERE/'nov25_markets.csv',float_precision='round_trip').set_index('tape_id')
native=T.real

def cumulative(t,x):
    return t,np.r_[0,np.cumsum(x,dtype=np.int64)]

def rolling(stream,ts):
    t,c=stream
    return c[t.searchsorted(ts,'right')]-c[t.searchsorted(ts-250,'right')]

def side_state(b,t):
    return np.where((b<0)&(t<0),1,np.where((b>0)&(t>0),2,0))

def rises(s):
    return (s!=0)&(s!=np.r_[s[0],s[:-1]])

def fixture():
    b=cumulative(np.array([4,6,7,255]),np.array([2,-1,-2,1]))
    np.testing.assert_array_equal(rolling(b,np.array([3,4,254,255])),[0,2,-3,-2])
    states=side_state(np.array([0,-1,-1,1,0,2,-1]),np.array([-1,-2,-1,1,0,-1,-2]))
    assert states.tolist()==[0,1,1,2,0,0,1] and np.flatnonzero(rises(states)).tolist()==[1,3,6]
    assert not rises(np.array([1,1])).any()

def prep():
    fixture()
    reg=pd.read_parquet(BASE/'step1'/DAY/'registry.parquet').set_index('mid')
    ids=reference.m.to_list()
    ws=reg.loc[ids,'ws'].astype('int64')*1000
    old=pd.read_csv(PRIOR/'observations.csv',float_precision='round_trip').query("day==20261125 and kind=='retreat' and measure=='lead50'").set_index('m')
    original=pd.read_csv(O.HERE/'nov_overlap.csv',float_precision='round_trip').groupby('m').start.first()
    expected=json.loads((PRIOR/'inputs.json').read_text())[DAY]
    hashes={'book':{},'trade':{}}
    checked=0; tape={}
    for _,sub in ws.groupby(ws//3600000):
        ranges=np.unique(np.concatenate([np.arange(w-2000,w+310000,15000) for w in sub]))
        book,bh=flow.load_stream('bookTicker',ranges); trades,th=flow.load_stream('trade',ranges)
        for mapping,key in [(bh,'book'),(th,'trade')]:
            for h,d in mapping.items():
                assert expected[key].get(h,d)==d and hashes[key].get(h,d)==d
                hashes[key][h]=d
        bt,bp,bq,ap,aq=[book[c].to_numpy() for c in ['E','bid','bq','ask','aq']]
        to_int=lambda x: np.rint(x*1e6).astype(np.int64)
        delta=np.diff(to_int(bq))*(np.diff(bp)==0)-np.diff(to_int(aq))*(np.diff(ap)==0)
        bs=cumulative(bt,np.r_[0,delta])
        tt=trades.E.to_numpy()
        ts=cumulative(tt,to_int(trades.q.to_numpy())*(1-2*trades.maker.to_numpy()))
        for m,w in sub.items():
            a,c=w-1500,w+300000
            assert bt[0]<a-250 and tt[0]<a-250 and bt[-1]>c-2000 and tt[-1]>c-2000
            ticks=np.union1d(bt[bt.searchsorted(a):bt.searchsorted(c)],tt[tt.searchsorted(a):tt.searchsorted(c)])
            state=side_state(rolling(bs,ticks),rolling(ts,ticks))
            r=rises(state)
            tape[m]=(ticks[r]+O.B.DELAY,state[r]-1)
            if m in old.index:
                z=old.loc[[m]]
                # Prior analysis used [end-250,end) on integer exchange milliseconds.
                q=np.ceil(original.at[m]+z['asof'].to_numpy()).astype(np.int64)-1
                sign=2*z.side.to_numpy()-1
                np.testing.assert_allclose(sign*rolling(bs,q)/1e6,z.book_btc,rtol=0,atol=1e-8)
                np.testing.assert_allclose(sign*rolling(ts,q)/1e6,z.trade_btc,rtol=0,atol=1e-8)
                checked+=len(z)
    assert checked==698 and set(tape)==set(ids)
    (HERE/'raw_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    return tape

def mark30(ex,path,end):
    f=path['frames']; val=qty=0.
    for (it,s,p),q in ex.items():
        at=path['trades'][it,0]+30000
        j=f[:,1].searchsorted(at,'right')-1
        if j>=0 and at<=end and 0<=f[j,2]<f[j,12]<=100:
            val+=q*(1-2*s)*((f[j,2]+f[j,12])/2-p)/100
            qty+=q
    return val,qty

def measure(tape):
    rows=[]
    def augmented(args,limits,feed):
        prior_cancel=E.cancel_live
        if prior_cancel.__name__!='on_tick':
            return native(args,limits,feed)
        path,info,ident,_,_,payout=args
        key=ident['tape_id']; m=reference.at[key,'m']
        base,bf=native(args,limits,feed)
        baseline_log=getclosurevars(prior_cancel).nonlocals["log"]
        base_requests=len(baseline_log)
        assert base_requests==reference.at[key,"pulls"]
        for k in KEYS:
            assert abs(base[k]-reference.at[key,'retreat_'+k])<1e-6
        start,end=info['t_start'],info['end_rel']
        c,s=tape[m]; lo,hi=c.searchsorted([start,start+end])
        alerts=set(zip((c[lo:hi]-start).tolist(),s[lo:hi].tolist()))
        existing=set(feed); live=T.cls.live
        sent=[]
        def offgrid(b,t,side):
            pulled=prior_cancel(b,t,side) if (t,side) in existing else []
            if (t,side) not in alerts:
                return pulled
            if any(b.E.o[g]['req'] is None and b.E.o[g]['act']<=t for g in b.unclosed[side]):
                b.E.advance(t); b.notices(t)
                for g in b.unclosed[side]:
                    if b.gid_state(g,t)=='live':
                        b.E.request(g,t,'event_pressure')
                        assert b.E.o[g]['remove']==t+37
                        sent.append((g,t,side)); pulled.append((g,t,side))
            return pulled
        def ongrid(pol,v,o):
            action=live(pol,v,o)
            if action[0]=='KEEP' and (v['t'],v['side']) in alerts:
                sent.append((o['gid'],v['t'],v['side']))
                return 'PULL','joint_flow'
            return action
        events=sorted(existing|{a for a in alerts if a[0]%50})
        with patch.object(E,'cancel_live',offgrid),patch.object(T.cls,'live',ongrid):
            cand,cf=native(args,limits,events)
        candidate_retreats=baseline_log[base_requests:]
        assert len(candidate_retreats)==len(set(g for g,t in candidate_retreats))
        del baseline_log[base_requests:]
        assert len(sent)==len(set(g for g,t,s in sent)) and all((t,s) in alerts for g,t,s in sent)
        row=dict(m=m,tape_id=key,alerts=len(alerts),direct_pulls=len(sent))
        a,b=E.exposures(bf,path),E.exposures(cf,path)
        for label,x in [('base',a),('direct',b),('removed',a-b),('added',b-a)]:
            v=E.valued(x,path,end,payout)
            row.update({label+'_'+k:val for k,val in v.items()})
            row[label+'_mark30'],row[label+'_q30']=mark30(x,path,end)
        for label,arm in [('base',base),('direct',cand)]:
            for k in KEYS:
                row[label+'_'+k]=arm[k]
            assert abs(arm['settle']-arm['turnover']-arm['residual'])<1e-6 and abs(arm['settle']-row[label+'_payout_win']-row[label+'_payout_loss'])<1e-6
        for k in ('adverse','favorable','censored'):
            assert abs(row['base_'+k]-reference.at[key,'retreat_'+k])<1e-6
        for k in ('shares','adverse','favorable','censored','payout_win','payout_loss','mark30','q30'):
            assert abs(row['direct_'+k]-row['base_'+k]-row['added_'+k]+row['removed_'+k])<1e-6
        rows.append(row)
        return base,bf
    with tempfile.TemporaryDirectory(dir=T.H.DATA) as tmp,patch.object(T.H,'HERE',Path(tmp)),patch.object(T,'real',augmented),patch.object(E,'simulate',T.compare):
        T.H.run(DAY)
    assert len(rows)==len(reference)==62 and set(reference.index)=={r['tape_id'] for r in rows}
    pd.DataFrame(rows).to_csv(HERE/'markets.csv',index=False)
if __name__=='__main__':
    measure(prep())
