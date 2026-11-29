from pathlib import Path
import sys
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/'data/predict_fun/research'
OUT=DATA/HERE.name
KEY=['day','m','gid']
o,f,m=(pd.read_csv(OUT/(s+'.csv.gz')) for s in ['orders','fills','markets'])
assert not o.duplicated(KEY).any() and len(m)==19
def fills(x):
    out=dict(generations=len(x[KEY].drop_duplicates()),fills=len(x),shares=x.q.sum(),vend=x.vend.sum())
    for k in ('v1','v30'):
        a=x[x[k].notna()]
        out[k]=a[k].sum()
        out[k+'_censored_sh']=x.loc[x[k].isna(),'q'].sum()
        out[k+'_good']=a.loc[a[k]>0,k].sum()
        out[k+'_bad']=a.loc[a[k]<0,k].sum()
        out[k+'_per_share']=a[k].sum()/a.q.sum() if a.q.sum() else None
    return out
def summarize(a,b):
    signal=a[a.signal.notna()]
    touch=b[b.category=='preventable']
    ids=touch[KEY].drop_duplicates()
    after=b.merge(signal[KEY],on=KEY)
    sigfills=after[after.t>=after.signal]
    later=sigfills.groupby(KEY,as_index=False).first()
    return dict(orders=len(a),refused=int(a.refused.sum()),signals=len(signal),economic_fill_after_signal=len(later),
        first_subsequent_fill_preventable=int((later.lead>=37).sum()),lead_first_ms=later.lead.quantile([.25,.5,.75]).to_dict(),
        first_retreat_ticks=signal.retreat_ticks.value_counts().sort_index().to_dict(),
        median_spread=signal.spread.median(),median_frame_age=signal.frame_age.median(),
        cond={str(k):dict(signals=len(v),timely=fills(touch.merge(v[KEY],on=KEY))) for k,v in signal.groupby('opposite_followed')},
        tids=len(ids),parts={k:fills(v) for k,v in b.groupby('category')})
cohort=f[f.sampled&f.in_union&f.common]
ref=fills(cohort)
assert ref['generations']==41 and round(ref['v1_per_share'],3)==-3.998 and round(ref['v30_per_share'],3)==.005
assert np.isclose(f.q.sum(),m.base_q.sum()) and np.isclose(f.v1.sum(),m.base_1s.sum())
example=f[(f.side==0)&(f.price==48)&(f.category=='preventable')&f.sampled].sort_values(KEY+['t']).head(1)
for sample,a,b in [('exact',o[o.sampled],f[f.sampled]),('full',o,f)]:
    out=summarize(a,b)
    print(sample,json.dumps(out,default=float))
    (HERE/(sample+'.json')).write_text(json.dumps(out,default=float,indent=2)+'\n')
print('original41',json.dumps(ref,default=float),'preventable',json.dumps(fills(cohort[cohort.category=='preventable']),default=float))
print('inunion',f[f.sampled&f.in_union].groupby('category').q.sum().to_dict())
print('sample side',f[f.sampled&(f.category=='preventable')].groupby('side')[['q','v1','v30','vend']].sum().to_dict('index'))
print('example',example.to_dict('records'))
m.to_csv(HERE/'oct_markets.csv',index=False)
print(m.groupby('day')[['base','pull','extra_pulls','base_q','pull_q','base_1s','pull_1s']].sum().round(2))
print('positive markets',(m.pull>m.base).sum())
