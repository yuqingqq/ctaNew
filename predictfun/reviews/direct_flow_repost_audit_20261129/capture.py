"""Read-only observers on the frozen paired replay and its joint-flow state."""
from inspect import currentframe, getclosurevars
from pathlib import Path
from unittest.mock import patch
import importlib.util
import json

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'direct_flow_cancel_20261129'
s=importlib.util.spec_from_file_location('direct_replay',PARENT/'replay.py')
D=importlib.util.module_from_spec(s);s.loader.exec_module(D)
DEST=D.T.H.DATA/HERE.name
DEST.mkdir(exist_ok=True)
GOLD=pd.read_csv(PARENT/'markets.csv',float_precision='round_trip').set_index('m')
ORD=['gid','side','rung','price','req','remove','submit','act','refused']
def capture():
    rises=D.rises
    def states(x):
        f=currentframe().f_back
        if f.f_code is not D.prep.__code__:
            return rises(x)
        ticks=f.f_locals['ticks']; m=f.f_locals['m']
        assert len(ticks)==len(x) and np.all(np.diff(ticks)>0)
        idx=np.r_[True,x[1:]!=x[:-1]]
        clk=ticks[idx]+D.O.B.DELAY
        np.savez_compressed(DEST/f'{m}_signals.npz',clock=clk,state=x[idx].astype(np.int8))
        return rises(x)
    with patch.object(D,'HERE',DEST),patch.object(D,'rises',states):
        tape=D.prep()
    assert json.loads((DEST/'raw_hashes.json').read_text())==json.loads((PARENT/'raw_hashes.json').read_text())
    base={}; done=set()
    actual=D.native
    def observe(args,limits,feed):
        cancel=D.E.cancel_live
        path,info,ident,_,_,payout=args
        m=int(D.reference.at[ident['tape_id'],'m'])
        if cancel.__name__!='offgrid':
            row,fills=actual(args,limits,feed)
            if cancel.__name__=='on_tick':
                base[m]=D.E.exposures(fills,path)
            return row,fills
        bag=[]
        finish=D.E.R.LB.finish
        def save(b):
            bag.append(b)
            return finish(b)
        with patch.object(D.E.R.LB,'finish',save):
            row,fills=actual(args,limits,feed)
        assert len(bag)==1 and m not in done
        b=bag.pop(); start,end=info['t_start'],info['end_rel']
        sent=getclosurevars(cancel).nonlocals['sent']
        assert len(sent)==GOLD.at[m,'direct_pulls'] and len(b.E.o)==GOLD.at[m,'direct_posts']
        orders=np.array([[float(o[k]) if o[k] is not None else np.nan for k in ORD] for o in b.E.o])
        logs=np.array(sent,dtype=float).reshape(-1,3)
        for gid,t,side in sent:
            o=b.E.o[gid]
            assert o['req']==t and o['remove']==t+37 and o['side']==side
        # Store direct fills, the corresponding baseline exposure, native markouts and payout per share.
        baseline=base.pop(m); fr=path['frames']; fs=[]
        for t,g,side,q,p,it in fills:
            assert tuple(path['trades'][it,:2])==(t,side)
            vals=[]
            for h in [1000,30000]:
                at=t+h; j=fr[:,1].searchsorted(at,'right')-1
                valid=at<=end and j>=0 and 0<=fr[j,2]<fr[j,12]<=100
                vals.append((1-2*side)*((fr[j,2]+fr[j,12])/2-p)/100 if valid else np.nan)
            fs.append([t,g,side,q,p,it,baseline[it,side,p],*vals,(1-2*side)*(100*payout-p)/100])
        np.savez_compressed(DEST/f'{m}_trace.npz',start=start,end=end,orders=orders,sent=logs,
                            fills=np.array(fs,dtype=float).reshape(-1,10))
        done.add(m)
        return row,fills
    with patch.object(D,'HERE',DEST),patch.object(D,'native',observe):
        D.measure(tape)
    assert done==set(GOLD.index) and not base
    comp=pd.read_csv(DEST/'markets.csv',float_precision='round_trip').set_index('m').sort_index()
    pd.testing.assert_frame_equal(comp,GOLD.sort_index(),check_exact=False,rtol=0,atol=1e-8)
    print('Identities, economics, fills, clock and pull counts reproduced for',len(done),'markets',flush=True)
if __name__=='__main__':
    capture()
