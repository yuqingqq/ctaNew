"""Recount stored observations without the pandas selection or pivot."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def validate(r):
    assert r['evaluable']=='True'
    flag=float(r['book_btc'])>0 and float(r['trade_btc'])>0
    assert flag==(r['joint']=='True')
    if r['measure']=='lead50':
        assert float(r['anchor'])-float(r['asof'])==50
    return flag

rows=list(csv.DictReader((HERE/'observations.csv').open()))
counts=json.loads((HERE/'counts.json').read_text())
for r in rows:
    validate(r)
bad=dict(rows[0],joint='False' if rows[0]['joint']=='True' else 'True')
try:
    validate(bad)
except AssertionError:
    pass
else:
    raise AssertionError('bad joint flag accepted')
nov=[r for r in rows if r['day']=='20261125' and r['measure']=='lead50']
cases={(r['m'],r['gid']):r for r in nov if r['kind']=='retreat'}
ctl={(r['m'],r['gid']):r for r in nov if r['kind']=='control'}
assert ctl.keys()<=cases.keys()
assert len(ctl)==counts['paired']['n'] and len(cases)==counts['all']['valid']
assert sum(validate(cases[key]) for key in ctl)==counts['paired']['joint_case']
assert sum(validate(r) for r in ctl.values())==counts['paired']['joint_control']
assert sum(bool(r['first_fill']) and float(r['signal'])<=float(r['first_fill'])<float(r['signal'])+37 and
    float(r['act'])<=float(r['asof'])+4<float(r['signal']) and float(r['asof'])+41<float(r['first_fill']) and validate(r)
    for r in cases.values())==counts['timely']
print('row flags, measurement times, paired counts, timely notices, flipped-flag refusal passed')
