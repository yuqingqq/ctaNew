"""Tabulate paired contexts separately from unconditional coverage."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
def stats(g):
    z=g[g.evaluable]
    return dict(n=len(g),valid=len(z),book=int(z.book_btc.gt(0).sum()),trade=int(z.trade_btc.gt(0).sum()),joint=int(z.joint.sum()))

def matched(g):
    w=g.pivot(index=['m','gid'],columns='kind',values=['joint','evaluable','book_btc','trade_btc']).dropna()
    w=w[w.evaluable.eq(True).all(axis=1)]
    rng=np.random.default_rng(20261129)
    diff=(w.joint.retreat.astype(int)-w.joint.control.astype(int)).groupby(level='m').sum()
    draws=(rng.choice([-1,1],size=(1000,len(diff)))@diff.to_numpy())/len(w)
    return dict(n=len(w),markets=len(diff),joint_case=int(w.joint.retreat.sum()),joint_control=int(w.joint.control.sum()),
            book_case=int((w.book_btc.retreat>0).sum()),book_control=int((w.book_btc.control>0).sum()),
            trade_case=int((w.trade_btc.retreat>0).sum()),trade_control=int((w.trade_btc.control>0).sum()),
            case_only=int((w.joint.retreat&~w.joint.control.astype(bool)).sum()),control_only=int((w.joint.control&~w.joint.retreat.astype(bool)).sum()),
            diff_pp=100*diff.sum()/len(w),swap_p95_pp=100*np.quantile(draws,.95))
if __name__=='__main__':
    df=pd.read_csv(HERE/'observations.csv',float_precision='round_trip')
    nov=df[(df.day==20261125)&df.kind.eq('retreat')]
    g=nov[nov.measure=='lead50']
    late=g[g.first_fill.ge(g.signal)&g.first_fill.lt(g.signal+37)]
    timed=late[late.evaluable&late.joint&(late['asof']+4>=late.act)&(late['asof']+4+37<late.first_fill)&(late['asof']+4<late.signal)]
    ans=dict(all=stats(g),quiet=stats(g[g.quiet]),flat=stats(g[g.flat]),quiet_flat=stats(g[g.quiet&g.flat]),late=stats(late),
             timely=int(len(timed)),pre_first_adverse_mid=stats(nov[nov.measure=='pre_mid']),
             paired=matched(df[(df.day==20261125)&df.measure.eq('lead50')]))
    for mask,name in [(g.side.eq(0),'bid'),(g.side.eq(1),'ask')]:
        ans[name]=stats(g[mask])
    print(json.dumps(ans,indent=2))
    (HERE/'counts.json').write_text(json.dumps(ans,indent=2)+'\n')
    print(df[df.day!=20261125].to_string(index=False))
