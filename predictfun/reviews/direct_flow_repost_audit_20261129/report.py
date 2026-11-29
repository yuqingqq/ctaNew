import json
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
z=pd.read_csv(HERE/'fill_groups.csv')
f=pd.read_csv(HERE/'funnel.csv').set_index('submit_state')
d=json.loads((HERE/'counts.json').read_text())
orig=z[z.submit_state=='original']
linked=z[z.submit_state!='unlinked']
cont=orig[orig.fill_state=='original']
baseline=pd.read_csv(HERE.parent/'direct_flow_cancel_20261129/markets.csv')
def summed(frame,name):
    return frame[name].sum()
score=lambda x:x.added_adverse.sum()+x.added_favorable.sum()
def p(a,b): return f'{a:,} / {b:,} ({100*a/b:.1f}%)'
n=int(f.reposted.sum()); nh=int(f.filled.sum())
lines=['# Did the direct-cancel strategy repost into the original Binance pressure?','',
    'As of November 29, 2026 UTC. Same 62 complete markets on the consumed November 25 stress day. Order chains are linked to the immediate next submitted generation on the same side and birth rung. It may quote a different price. The Binance state is the latest observed 250 ms joint book-and-trade direction on the replay’s received update clock. A change to neutral or the other side ends the original episode, even if the adverse direction subsequently returns.','',
    f"Of {d['pulls']:,} unique direct Binance pull requests, {n:,} had a linked repost ({d['same_price']:,} at the identical price). {d['status'].get('no_successor',0):,} had no following same-slot generation, and {d['status'].get('overlap_unlinked',0):,} had an intervening same-slot submission already in place before the pull. Repost latency from the request was {d['median_repost_ms']:.0f} ms at the median; {d['submit_before_removal']:,} submissions preceded the prior order’s removal. The median time to the first observed clear on linked requests with an observed clear was {d['median_first_clear_ms_linked']:.0f} ms ({d['linked_without_observed_clear']:,} without one before market END).",'',
    '| State at repost | Submitted | Accepted | Identical price | Filled at least once | First fill within original episode |',
    '|---|---:|---:|---:|---:|---:|']
names={'original':'Original pressure uninterrupted','returned':'Cleared, then adverse again','off':'Adverse pressure off','unlinked':'Other generations'}
for name,row in f.iterrows():
    lines.append(f'| {names[name]} | {row.reposted:,.0f} | {row.accepted:,.0f} | {row.exact_price:,.0f} | {row.filled:,.0f} | {row.repeat_with_original_on:,.0f} |')
lines+=['',f"The same pressure was still active for {p(int(f.loc['original','reposted']),n)} immediate reposts. Of {nh:,} linked reposts that filled, {int(f.repeat_with_original_on.sum()):,} took their first fill before the original episode cleared, including {d['same_price_original_first_fill']:,} at the identical price. Among all linked reposts, the old order had already received a fill by its pull request in {d['old_partfilled_by_pull_with_repost']:,} cases; the replacement also filled in {d['old_filled_by_pull_and_repost_filled']:,} of those cases. Including fills on the old order during cancel flight, both orders filled in {d['old_and_repost_both_filled']:,} cases. Most uses of ‘hit again’ refer to a replacement taking a fill, without requiring a prior fill on the canceled order.",'',
    '| Where candidate-only shares filled | Added shares | Negative 1 s shares | Gross negative 1 s USD | Net 1 s USD | Net 30 s USD |',
    '|---|---:|---:|---:|---:|---:|']
for name,g in [('Reposted and filled in uninterrupted pressure',cont),('Reposted in original episode, filled after it cleared',orig[orig.fill_state!='original']),('Pressure had returned at repost',z[z.submit_state=='returned']),('Pressure was off at repost',z[z.submit_state=='off']),('Other generations',z[z.submit_state=='unlinked']),('All candidate-only shares',z)]:
    lines.append(f'| {name} | {g.added_shares.sum():,.1f} | {g.added_loss_sh.sum():,.1f} | {g.added_adverse.sum():+,.2f} | {score(g):+,.2f} | {g.added_mark30.sum():+,.2f} |')
lines+=['',f"Uninterrupted pressure through the fill accounts for {100*cont.added_loss_sh.sum()/z.added_loss_sh.sum():.1f}% of candidate-only negative-markout shares and {100*cont.added_adverse.sum()/z.added_adverse.sum():.1f}% of their gross negative dollars. Counting every later fill of orders submitted while original pressure remained on gives {100*orig.added_loss_sh.sum()/z.added_loss_sh.sum():.1f}% of candidate-only negative-markout shares. The full replay also removed {baseline.removed_loss_sh.sum():,.1f} negative-markout shares. A category’s gross loss on added fills cannot be equated to a causal share of the settlement P&L difference.",'',
    f"Original feed hashes, 62 tape identities, all parent per-market replay metrics, original pull clocks and marked added shares reconcile. Incremental quantity uses the baseline and candidate at the identical public trade, side and price. {d['ambiguously_allocated_added_shares']:,.2f} added shares required proportional allocation across multiple candidate generations sharing such a key. Times use the replay’s 4 ms Binance delivery and 37 ms removal delay. On simultaneous fills the state is read immediately before that millisecond’s update. The first capture stopped in a synthetic fixture before reading markets. A scope correction let the fixture run normally. The initial summary reduced mixed-type equality flags incorrectly; the reported identical-price counts use integer counts independently checked against row selection. Results use observed signal persistence; no new entry policy was simulated.",'',
    '[Protocol](protocol.md) · [Pull and fill counts](counts.json) · [Repost funnel](funnel.csv) · [Full state cross-tab](fill_groups.csv) · [Market reconciliation](market_fill_groups.csv)']
(HERE/'report.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[4:24]))
