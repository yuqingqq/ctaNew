from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
from unittest.mock import patch
import tempfile
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'local_book_confirm_20261128'
sys.path.insert(0,str(OLD))
spec=spec_from_file_location('confirmed_original',OLD/'run.py')
H=module_from_spec(spec);spec.loader.exec_module(H)
ev=H.ev
DAY='20261125'
gold=pd.read_csv(OLD/'paired_markets.csv',float_precision='round_trip')
gold=gold[gold.day==int(DAY)].set_index('tape_id')
real=ev.simulate
cls=ev.H.pilot['ConditionalSize']
seen=set()
rows=[]

def compare(args,limits,feed):
    path,info,ident,_,_,payout=args
    tape=ident['tape_id']
    if tape not in seen:
        seen.add(tape)
        return real(args,limits,feed)
    control,prevfills=real(args,limits,feed)
    for k in H.KEYS:
        assert abs(control[k]-gold.at[tape,'alert_'+k])<1e-6
    fr=path['frames']; rec=fr[:,1]
    end=info['end_rel']
    existing=set(feed)
    # 58 ms after a grid command is the only possible off-grid activation.
    ticks=np.unique(np.r_[rec,np.arange(58,end,50)])
    events=sorted(existing|{(float(t),s) for t in ticks if 0<t<end and t%50!=0 for s in (0,1)})
    log=[]
    cancel=ev.cancel_live
    live=cls.live
    def on(bid,p,ask):
        return 0<=bid<p<ask<=100
    def on_live(pol,v,o):
        result=live(pol,v,o)
        if result[0]=='KEEP' and on(v['bid'],o['price'],v['ask']):
            log.append((o['gid'],v['t']))
            return 'PULL','book_retreat'
        return result
    def on_tick(b,t,s):
        pulled=cancel(b,t,s) if (t,s) in existing else []
        if not b.unclosed[s]:
            return pulled
        frame=fr[rec.searchsorted(t,'right')-1]
        candidates=[gid for gid in b.unclosed[s] if b.E.o[gid]['req'] is None and
                    b.E.o[gid]['act']<=t and on(frame[2],b.E.o[gid]['price'],frame[12])]
        if not candidates:
            return pulled
        b.E.advance(t);b.notices(t)
        for gid in candidates:
            if gid in b.unclosed[s] and b.gid_state(gid,t)=='live':
                assert b.E.known==rec.searchsorted(t,'right')-1
                b.E.request(gid,t,'event_pressure')
                assert b.E.o[gid]['remove']==t+37
                log.append((gid,t));pulled.append((gid,t,s))
        return pulled
    with patch.object(cls,'live',on_live),patch.object(ev,'cancel_live',on_tick):
        new,newfills=real(args,limits,events)
    assert len(log)==len(set(g for g,t in log))
    row=dict(m=int(gold.at[tape,'mid']),tape_id=tape,pulls=len(log))
    for label,arm,fl in [('baseline',control,prevfills),('retreat',new,newfills)]:
        v=ev.valued(ev.exposures(fl,path),path,end,payout)
        assert abs(v['shares']-arm['shares'])<1e-6 and abs(v['payout_win']+v['payout_loss']-arm['settle'])<1e-6
        assert abs(arm['settle']-arm['turnover']-arm['residual'])<1e-6
        row.update({label+'_'+k:arm[k] for k in H.KEYS})
        row.update({label+'_'+k:v[k] for k in ('adverse','favorable','censored')})
        if label=='baseline':
            for k in ('adverse','favorable','censored'):
                assert abs(v[k]-gold.at[tape,'candidate_'+k])<1e-6
    rows.append(row)
    return control,prevfills

if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=H.DATA) as tmp,patch.object(H,'HERE',Path(tmp)),patch.object(ev,'simulate',compare):
        H.run(DAY)
    assert len(rows)==len(gold)==len(seen) and set(gold.index)==seen
    pd.DataFrame(rows).to_csv(HERE/'nov25_markets.csv',index=False)
