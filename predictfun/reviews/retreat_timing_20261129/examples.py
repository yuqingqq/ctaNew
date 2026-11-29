"""Reconstruct actual 48-cent bid examples from the saved clocks; order by chronological market and generation."""
from pathlib import Path
import pandas as pd
here=Path(__file__).resolve().parent
raw=here.parents[2]/'data/predict_fun/research'/here.name
f=pd.read_csv(raw/'fills.csv.gz')
s=f[f.sampled&(f.side==0)&(f.category=='preventable')]
for k,g in s.groupby('opposite_followed'):
    print('sample bids',k,g[['q','v1','v30','vend']].sum().to_dict(),g.loc[g.v1.notna(),'q'].sum(),g.loc[g.v30.notna(),'q'].sum())
key=['day','m','gid']
# First subsequent fill, including partial fills, of each actual 48c bid with a visible retreat.
b=f[(f.side==0)&f.price.eq(48)&f.signal.notna()&f.lead.ge(0)].sort_values(key+['t']).drop_duplicates(key)
lines=['','## Actual 48¢ bids from the older ladder','','First chronological example per timing category among bids that saw a retreat and then filled. Times are milliseconds from replay start. The two examples illustrate the clocks. The population estimates above use all prices.','','| Timing | Market / order | Resting bid | External bid / ask at decision | Could send | Effective | First subsequent fill | Lead | One-second markout ¢/share |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for cat,g in b.groupby('category'):
    a=g.iloc[0]
    bid=a.price-a.retreat_ticks
    ask=bid+a.spread
    lines.append(f'| {cat.replace("_"," ")} | {a.m} / {a.gid} | 48 | {bid:.0f} / {ask:.0f} | {a.signal:.1f} | {a.signal+37:.1f} | {a.t:.1f} | {a.lead:.1f} | {a.v1/a.q:+.2f} |')
print('\n'.join(lines))
if len(b):
    with (here/'report.md').open('a') as fp:
        fp.write('\n'.join(lines)+'\n')
s=f[f.sampled & f.category.eq('preventable') & f.v1.notna() & f.v30.notna()]
lines=['','## Same shares at both horizons','',
       'This comparison holds the filled shares fixed across marks. Later fills lacking 30 seconds of follow-up are excluded. Opposite-side direction is measured from submission to the retreat decision.','','| Population | Opposite best moved adversely | Filled shares | 1 s ¢/share | 30 s ¢/share |','|---|---|---:|---:|---:|']
for label,ss in [('Bid and ask',s),('Bid only',s[s.side.eq(0)])]:
    for followed,g in ss.groupby('opposite_followed'):
        lines.append(f'| {label} | {followed} | {g.q.sum():,.1f} | {g.v1.sum()/g.q.sum():+.3f} | {g.v30.sum()/g.q.sum():+.3f} |')
print('\n'.join(lines))
with (here/'report.md').open('a') as fp:
    fp.write('\n'.join(lines)+'\n')
