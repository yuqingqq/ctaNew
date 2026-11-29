from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
prior=HERE.parent/'retreat_binance_overlap_20261129'
for name in ['nov','oct']:
    raw=pd.read_csv(HERE/f'{name}.csv')
    old=pd.read_csv(prior/f'{name}_overlap.csv')
    raw=raw.merge(old[['m','gid','first_fill']+(['sampled'] if name=='oct' else [])],on=['m','gid'],validate='one_to_one')
    if name=='oct':
        print(raw[((raw.m==3699278)&(raw.gid==0))|((raw.m==3716727)&(raw.gid==175))].to_string(index=False))
        raw=raw[raw.sampled]
    for label,g in [('all',raw),('quiet',raw[raw.quiet]),('in flight',raw[raw.first_fill.ge(raw.signal)&raw.first_fill.lt(raw.signal+37)])]:
        z=g[g.status.eq('crossing')]
        print(name,label,len(g),len(z),'unique market-side-source',len(z.drop_duplicates(['m','side','source'])))
        for mode in ['source','received']:
            a=z[mode+'_any_adverse'].eq(True)
            ch=z[mode+'_any_change'].eq(True)
            net=z[mode+'_net_adverse_usd']
            print(mode,'any adverse',a.sum(),'net adverse',(net>0).sum(),'flat throughout',(~ch).sum(),'favorable only',(ch&~a).sum(),'median net adverse USD when positive',net[net>0].median())
