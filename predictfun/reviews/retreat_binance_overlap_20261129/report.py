import json
from pathlib import Path
import pandas as pd

here=Path(__file__).resolve().parent
r=json.loads((here/'results.json').read_text())
octo=pd.read_csv(here/'oct_overlap.csv')
nov=pd.read_csv(here/'nov_overlap.csv')
lines=['# Did Binance warn before a Predict.fun retreat?','',
       'As of November 29, 2026 UTC. The new retreat rule can pull a single live order whenever its price lies strictly inside the valid received external spread. It also operates when the Binance warnings are quiet. The original price-pressure cancel and the Binance book alert with its earlier Predict.fun confirmation checks retain precedence.',
       '', '| Same-side signal at first actionable retreat or at actual additional pull | October sampled orders | November 25 additional pulls |',
       '|---|---:|---:|']
a,b=r['oct313'],r['nov699']
for label,k in [('Orders','n'),('250 ms Binance price pressure ON at decision','pressure_now'),('Binance best-book classifier ON at decision','book_now'),('Both ON at decision','both_now'),('At least one ON at decision','either_now'),('Quiet at decision but a warning earlier','prior_only'),('Quiet at decision and throughout the measured live lookback','none_now_or_prior')]:
    def value(x):
        return f'{x[k]} ({100*x[k]/x["n"]:.1f}%)' if k!='n' else str(x[k])
    lines.append(f'| {label} | {value(a)} | {value(b)} |')
for v in (a,b):
    assert v['either_now']==v['pressure_now']+v['book_now']-v['both_now']
    assert v['n']==v['either_now']+v['prior_only']+v['none_now_or_prior']
lines+=['','A downward warning threatens a YES bid and an upward one threatens an ask. Earlier means strictly before the retreat and within 300 ms, beginning no earlier than activation, checked at received Binance updates, activation and the ordinary grid. The best-book score carries its original 300 ms expiry. An active warning is distinguished from a cancel command or a standing order that would actually have escaped.',
        '',f'On November 25, {b["late"]} of the additional retreat-pulled orders still received a fill within the modeled 37 ms cancel flight. On {b["earlier_actionable"]} of those orders an earlier same-side Binance observation while live offered at least 37 ms before that first fill. October had {a["earlier_actionable"]} of {a["late"]} such opportunities. This is a timing calculation with unchanged fills; it does not measure the economics of using every earlier warning.',
        '', '| October 48¢ bid example | Same-side pressure at decision | Same-side book alert at decision | Earlier pressure in live lookback | Earlier book alert in live lookback |','|---|---|---|---|---|']
for m,gid in [(3699278,0),(3716727,175)]:
    z=octo[(octo.m==m)&(octo.gid==gid)].iloc[0]
    def earlier(x):
        return f'{x:.1f} ms before retreat' if pd.notna(x) else 'None'
    lines.append(f'| {m} / {gid} | {bool(z.pressure_now)} | {bool(z.book_now)} | {earlier(z.pressure_prior_lead)} | {earlier(z.book_prior_lead)} |')
lines+=['','October covers the original 313 selected orders on 19 complete markets. The two example bids are separately identified. The older ladder did not trade either Binance overlay. Its best-book scores are a retrospective reconstruction using model training dates through November 2. November covers all 699 additional pulls on the 62 previously studied complete markets of November 25. Pressure and the earlier book-confirmation guard already had the opportunity to act on that path. Their overlap here measures incremental pulls. It cannot be read as the fraction of all market-wide retreats predicted by Binance.',
       '', 'November order memberships and counts reconcile to each saved market, and both policy arms reproduce their archived economics. Rebuilding one November market from raw Binance best-level updates reproduced the archived score mask bit-for-bit. Source-file hashes, direction, exact receipt cutoff, expiry and fills before cancel effect were checked. The Binance clock uses exchange time plus the replay’s 4 ms modeled delivery; the live-cancel assumption is 37 ms. These are consumed-day diagnostics. No candidate was fit or compared for profit.',
       '', '[Protocol](protocol.md) · [Computed counts](results.json) · [October decisions](oct_overlap.csv) · [November decisions](nov_overlap.csv)']
(here/'report.md').write_text('\n'.join(lines)+'\n')
