from pathlib import Path
import json
import numpy as np
import pandas as pd
p=Path(__file__).resolve().parent
data=p.parents[2]/'data/predict_fun/research'/p.name
o=pd.read_csv(data/'orders.csv.gz')
f=pd.read_csv(data/'fills.csv.gz')
m=pd.read_csv(p/'oct_markets.csv')
n=pd.read_csv(p/'nov25_markets.csv')
key=['day','m','gid']
def fmt(x):
    return f'{x:,.2f}'
def stats(g):
    return [(g.q.sum()),g.v1.sum()/g.loc[g.v1.notna(),'q'].sum(),g.v30.sum()/g.loc[g.v30.notna(),'q'].sum(),g.vend.sum()/100]
def dq(v):
    return ' | '.join(fmt(x) for x in stats(v))
a=o[o.sampled]
u=f[f.sampled]
s=u[u.category.eq('preventable')]
lat=u[u.signal.notna()&(u.t>=u.signal)].sort_values('t').drop_duplicates(key)
co=u[u.in_union&u.common]
x=json.loads((p/'exact.json').read_text())
assert len(n)==62 and not n.m.duplicated().any()
lines=['# Can we cancel a resting order when the external best retreats?',
       '', 'November 29, 2026 UTC. Diagnostic on the original 19 complete October markets and a paired policy stress test on 62 eligible November 25 markets. All dates were previously studied. The modeled live cancellation delay is 37 ms.',
       '',f'The prior 41-state result starts its valuation window **after** the sampled live decision plus 37 ms. It excludes earlier fills. We reproduced the 41 valued states and their {stats(co)[1]:+.3f}¢ one-second and {stats(co)[2]:+.3f}¢ thirty-second markouts. {co.loc[co.category.eq("preventable"),"q"].sum():,.1f} of {co.q.sum():,.1f} shares in that original window also meet the stricter received-book retreat rule on the full order history.',
       '', '## Reconstructed clock', '',
       f'Of the 313 sampled orders, {a.signal.notna().sum()} had a strictly inside-spread quote with a new cancel still available. There were {len(lat)} orders with at least one fill at or after their first such decision. The first subsequent fill had at least 37 ms of lead in {sum(lat.lead>=37)}. Median lead to that first subsequent fill was {lat.lead.median():,.0f} ms. The other orders are included in the census.',
       '', '| Fill timing on the 313 orders, entire lifetime | Shares | Net 1 s ¢/valued share | Net 30 s ¢/valued share | END-mid value USD |','|---|---:|---:|---:|---:|']
for k,g in u.groupby('category'):
    lines.append(f'| {k.replace("_"," ")} | {dq(g)} |')
lines+=['',f'For the preventable shares, the gross one-second components were {s.loc[s.v1<0,"v1"].sum()/100:+,.2f} USD adverse and {s.loc[s.v1>0,"v1"].sum()/100:+,.2f} USD favorable. At 30 seconds they were {s.loc[s.v30<0,"v30"].sum()/100:+,.2f} USD adverse and {s.loc[s.v30>0,"v30"].sum()/100:+,.2f} USD favorable. Missing marks exclude {s.loc[s.v1.isna(),"q"].sum():,.1f} shares at one second and {s.loc[s.v30.isna(),"q"].sum():,.1f} at 30 seconds.',
'','The timing split checks receipt times and order eligibility, including acceptance, outstanding requests and delivered fill notices. An order observed inside the spread can already have traded at the venue. A source-clock retreat without an actionable receipt and an actual original request in flight are reported separately. A later fill after the first feasible removal counts as preventable even if the market subsequently recovered.',
'','## Market conditions at the first actionable retreat','',
f'The median spread was {x["median_spread"]:.0f}¢ and the median age of the external source frame at decision was {x["median_frame_age"]:.0f} ms. The distance between the resting quote and the new external best was one tick in {x["first_retreat_ticks"].get("1.0",0)} of {x["signals"]} cases. The opposite-side best is compared with what was visible at submission. For a bid, a lower ask means the opposite side also moved down. Groups are descriptive.',
'', '| Opposite best also moved adversely | Signals | Preventable shares | Net 1 s ¢/valued share | Net 30 s ¢/valued share | END-mid value USD |','|---|---:|---:|---:|---:|']
for k,g in a[a.signal.notna()].groupby('opposite_followed'):
    z=s.merge(g[key],on=key)
    lines.append(f'| {k} | {len(g)} | {dq(z)} |')
lines+=['','## Whole-policy results','','The two arms have independent fills, queue positions, inventory and reposts. October ends at the original market END mid and November uses the resolved payout. The two sets of dollar results should be read separately.',
'','| UTC | Markets | Baseline USD | Immediate pull USD | Change USD | Extra retreat-triggered pulls |','|---|---:|---:|---:|---:|---:|']
for day,g in [('Oct '+str(d)[-2:],v) for d,v in m.groupby('day')]+[('Oct pooled',m)]:
    lines.append(f'| {day} | {len(g)} | {g.base.sum()/100:+,.2f} | {g.pull.sum()/100:+,.2f} | {(g.pull-g.base).sum()/100:+,.2f} | {g.extra_pulls.sum():,} |')
lines.append(f'| Nov 25 | {len(n)} | {n.baseline_settle.sum():+,.2f} | {n.retreat_settle.sum():+,.2f} | {(n.retreat_settle-n.baseline_settle).sum():+,.2f} | {n.pulls.sum():,} |')
lines+=['',f'November 25 completed FIFO changed by {(n.retreat_turnover-n.baseline_turnover).sum():+,.2f} USD. Residual payout P&L changed by {(n.retreat_residual-n.baseline_residual).sum():+,.2f} USD. Net one-second markout changed from {100*(n.baseline_adverse+n.baseline_favorable).sum()/(n.baseline_shares-n.baseline_censored).sum():+.3f} to {100*(n.retreat_adverse+n.retreat_favorable).sum()/(n.retreat_shares-n.retreat_censored).sum():+.3f}¢ per valued share. The October rule improved END in {sum(m.groupby("day").pull.sum()>m.groupby("day").base.sum())} of 4 dates and {(m.pull>m.base+1e-7).sum()} of 19 markets. November improved in {(n.retreat_settle>n.baseline_settle+1e-7).sum()} of 62 markets.',
'', 'All 19 original October fill ledgers, submit/request clocks and END values reproduced. The November baseline matched the confirmed guard on all 62 tape identities, nine accounting/order metrics and its gross markout components. Both arms reconcile fill payouts to FIFO plus residual. Public flow stays fixed, the book excludes our orders, and the match and feed clocks are modeled. Coverage exclusions were 54 missing endpoints and 23 stale books in October, and 158 missing endpoints and 68 stale books on November 25. There is no untouched validation or live-fill claim.',
'', '[Original-cohort protocol](protocol.md) · [November transfer](transfer.md) · [October market pairs](oct_markets.csv) · [November market pairs](nov25_markets.csv)']
(p/'report.md').write_text('\n'.join(lines)+'\n')
