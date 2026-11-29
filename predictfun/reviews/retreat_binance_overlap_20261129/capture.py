"""Observe the frozen November retreat replay, without changing its decision or clock."""
from pathlib import Path
from inspect import getclosurevars
from unittest.mock import patch
import sys
import tempfile
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'retreat_timing_20261129'
sys.path.insert(0,str(PRIOR))
import transfer as t
frozen=t.real
R=t.ev.R
records=[]

def observe(args,limits,events):
    if t.ev.cancel_live.__name__!='on_tick':
        return frozen(args,limits,events)
    source=getclosurevars(t.ev.cancel_live).nonlocals['log']
    finish=R.LB.finish
    start=args[1]['t_start']
    tape=args[2]['tape_id']
    def collect(b):
        val=finish(b)
        for gid,at in source:
            order=b.E.o[gid]
            assert order['req']==at and order['remove']==at+37 and order['act']<=at
            ff=[f[0] for f in b.E.fills if f[1]==gid and f[0]>=at]
            first=min(ff) if ff else np.nan
            assert not ff or first<at+37
            records.append(dict(m=int(t.gold.at[tape,'mid']),tape_id=tape,start=start,gid=gid,side=order['side'],
                                act=order['act'],signal=at,price=order['price'],first_fill=first))
        return val
    with patch.object(R.LB,'finish',collect):
        return frozen(args,limits,events)

with tempfile.TemporaryDirectory(dir=t.H.DATA) as tmp,patch.object(t.H,'HERE',Path(tmp)),patch.object(t,'real',observe),patch.object(t.ev,'simulate',t.compare):
    t.H.run(t.DAY)
ref=pd.read_csv(PRIOR/'nov25_markets.csv',float_precision='round_trip').set_index('tape_id').sort_index()
actual=pd.DataFrame(t.rows).set_index('tape_id').sort_index()
pd.testing.assert_frame_equal(actual,ref,check_exact=False,rtol=0,atol=1e-6)
r=pd.DataFrame(records)
assert len(r)==699 and not r.duplicated(['tape_id','gid']).any()
np.testing.assert_array_equal(r.groupby('tape_id').size().reindex(ref.index,fill_value=0),ref.pulls)
r.to_csv(HERE/'nov_events.csv',index=False)
print('all archived arms and per-market retreat counts reproduced',len(r))
