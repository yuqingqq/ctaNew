from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
z=pd.read_csv(HERE/'markets.csv',float_precision='round_trip')
ref=pd.read_csv(HERE.parent/'retreat_timing_20261129/nov25_markets.csv',float_precision='round_trip')
assert len(z)==62 and not z.m.duplicated().any()
q=z.merge(ref,on=['m','tape_id'],validate='one_to_one')
assert len(q)==len(ref)==len(z)
def reconcile(q):
    for k in ['settle','turnover','residual','closed','shares','posts','requests','abs_end','reposts','adverse','favorable','censored']:
        np.testing.assert_allclose(q['base_'+k],q['retreat_'+k],rtol=0,atol=1e-6)
    for k in ['shares','adverse','favorable','censored','win_sh','loss_sh','flat_sh','mark30','q30']:
        np.testing.assert_allclose(q['direct_'+k]-q['base_'+k],q['added_'+k]-q['removed_'+k],rtol=0,atol=1e-6)
    for arm in ['base','direct']:
        np.testing.assert_allclose(q[arm+'_settle'],q[arm+'_turnover']+q[arm+'_residual'],rtol=0,atol=1e-6)
reconcile(q)
bad=q.copy()
bad.loc[0,'removed_adverse']+=10
try:
    reconcile(bad)
except AssertionError:
    pass
else:
    raise AssertionError('accepted corrupted removed value')

lines=['# Direct Binance flow-triggered cancellation','',
       'Consumed November 25 stress replay, as of November 29, 2026. The comparison includes all 62 complete five-minute markets. Coverage exclusions were 158 missing endpoints and 68 stale future books. Both branches use identical public order flow and modeled feed and venue timing.','',
       '| Metric | Existing guard plus Predict.fun retreat | With direct Binance pull | Change |',
       '|---|---:|---:|---:|']
def table(name,a,b):
    lines.append(f'| {name} | {a:,.3f} | {b:,.3f} | {b-a:+,.3f} |')
for name,k in [('Settlement P&L, USD','settle'),('Completed-turnover P&L, USD','turnover'),('Residual inventory P&L, USD','residual'),('Filled shares','shares'),('Submitted generations','posts'),('Cancel requests','requests'),('Reposts','reposts'),('Gross negative 1 s markout, USD','adverse'),('Gross positive 1 s markout, USD','favorable')]:
    table(name,z['base_'+k].sum(),z['direct_'+k].sum())
for key in ['base','direct']:
    a=lambda k:z[key+'_'+k].sum()
    z.attrs[key]=(100*(a('adverse')+a('favorable'))/(a('shares')-a('censored')),100*a('mark30')/a('q30'),z[key+'_settle'].mean()/z[key+'_settle'].std())
for i,n in enumerate(['1 s net markout, cents/valued share','30 s net markout, cents/valued share','Five-minute P&L mean / sample SD, unannualized']):
    table(n,z.attrs['base'][i],z.attrs['direct'][i])
delta=z.direct_settle-z.base_settle
lines+=['',f"The feed produced {z.alerts.sum():,} side-specific alert onsets during the replay windows and {z.direct_pulls.sum():,} additional rule-triggered order cancels on the candidate path. Settlement improved in {(delta>1e-6).sum()} markets and worsened in {(delta< -1e-6).sum()}, with {(delta.abs()<=1e-6).sum()} ties. Median paired change was {delta.median():+.2f} USD.",'',
        '| Fill difference against the control | Shares | Positive 1 s shares | Negative 1 s shares | Flat / censored shares | Positive / negative 1 s USD |',
        '|---|---:|---:|---:|---:|---:|']
for name,k in [('Removed','removed'),('Added after changing the order path','added')]:
    a=lambda x:z[k+'_'+x].sum()
    lines.append(f"| {name} | {a('shares'):,.1f} | {a('win_sh'):,.1f} | {a('loss_sh'):,.1f} | {a('flat_sh'):,.1f} / {a('censored'):,.1f} | {a('favorable'):+,.2f} / {a('adverse'):+,.2f} |")
lines+=['','The alert fires on the first received Binance update where the preceding 250 ms show both adverse displayed top-level liquidity flow and adverse net aggressive trade volume. A YES bid is exposed to selling and weakening relative bid liquidity. A YES ask uses the opposite signs. Each fresh alert cancels live orders on that side, with 4 ms modeled Binance delivery and 37 ms cancel latency. The existing entry rules decide when to repost. The 50 ms retrospective landmark was used to identify leads in the earlier study. The replay listens to the received Binance stream throughout the market.','',
        'All 698 historical feature snapshots reproduced. Control metrics and fill differences reconciled on all 62 market identities. The before/after fill comparison matches quantity at the same public trade, side and fill price. Later changes in inventory and quoting are included. The original stress day was selected for its losses and gives no forward validation.','',
        '[Protocol](protocol.md) · [Market-level results](markets.csv) · [Raw feed hashes](raw_hashes.json)']
(HERE/'report.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[4:27]))
