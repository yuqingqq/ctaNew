from pathlib import Path
from collections import defaultdict
import gzip
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'predictfun/research'))
import pf_ladder_rest as M
L=M.LB
DATA=ROOT/'data/predict_fun/research'
OLD=HERE.parent/'ladder_queue_price_20261122'
BASIS=HERE.parent/'ladder_rest_20261121/outputs/days'


def inside(frame, price):
    return 0 <= frame[2] < price < frame[12] <= 100


def check_now(b,t):
    b.E.advance(t)
    b.notices(t)
    frame=b.E.f[b.E.known]
    for side in (0,1):
        for gid in b.unclosed[side]:
            o=b.E.o[gid]
            if b.gid_state(gid,t)=='live' and inside(frame,o['price']):
                b.E.request(gid,t,'book_retreat')
                assert o['remove']==t+37


def feedback(path,ident,enable):
    b=L.LadderBranch(path,L.LADDER,end=ident['end_rel'],episode=0,ident=ident)
    pol=L.LadderInventory(b)
    original=pol.live
    def live(v,o):
        result=original(v,o)
        if enable and result[0]=='KEEP' and 0<=v['bid']<o['price']<v['ask']<=100:
            return 'PULL','book_retreat'
        return result
    pol.live=live
    frames=b.E.f[:,1]
    for k in range(L.n_ticks(b)):
        t=k*50
        L.step(b,k,pol)
        if enable:
            stop=min(t+50,b.end)
            events=set(frames[frames.searchsorted(t,'right'):frames.searchsorted(stop)].tolist())
            for ids in b.unclosed.values():
                for gid in ids:
                    at=b.E.o[gid]['act']
                    if t<at<stop:
                        events.add(at)
            for at in sorted(events):
                check_now(b,at)
    result=L.finish(b)
    n=sum(o['why']=='book_retreat' for o in b.E.o)+sum(c[7:]==('PULL','book_retreat') for c in b.cmd_log)
    return b,result,n


def first_inside(fr, clock, price, lo, hi):
    if lo>=hi:
        return None
    j=clock.searchsorted(lo,'right')-1
    if j>=0 and inside(fr[j],price):
        return lo,j
    j+=1
    while j<len(fr) and clock[j]<hi:
        # Duplicate-clock group delivers only its last frame.
        j=clock.searchsorted(clock[j],'right')-1
        if inside(fr[j],price):
            return clock[j],j
        j+=1
    return None


def action_time(fr,o,ff,end):
    full_known=end
    if ff and sum(f[3] for f,_ in ff)>=o['size']-1e-9:
        full_known=min(end,ff[-1][0][0]+M.NOTICE)
    stop=min(full_known,end if o['req'] is None else o['req'])
    return first_inside(fr,fr[:,1],o['price'],o['act'],stop) if not o['refused'] else None


def timing(t,venue,signal,req):
    if signal is not None and t>=signal+37:
        return 'preventable'
    if signal is not None and t>=signal:
        return 'cancel_in_flight'
    if req is not None and req<t:
        return 'prior_request_in_flight'
    if venue is not None and venue<=t:
        return 'venue_retreat_no_action_yet'
    return 'before_any_venue_retreat'


def fixture():
    f=np.zeros((4,22));f[:,0]=[0,100,110,130];f[:,1]=[0,190,190,200]
    f[:,2]=[48,47,48,47];f[:,12]=51
    assert first_inside(f,f[:,1],48,58,201)==(200,3)
    assert first_inside(f,f[:,0],48,58,201)==(100,1)
    assert first_inside(f,f[:,1],48,58,200) is None
    assert first_inside(f,f[:,1],48,205,206)==(205,3)
    assert [timing(t,100,200,None) for t in (99,100,199,200,236.9,237)]==['before_any_venue_retreat','venue_retreat_no_action_yet','venue_retreat_no_action_yet','cancel_in_flight','cancel_in_flight','preventable']
    assert timing(175,100,None,170)=='prior_request_in_flight'


def main():
    fixture()
    states=pd.read_csv(OLD/'outputs/states.csv.gz').query("price_state=='inside_best'").set_index(['day','m','gid'],verify_integrity=True)
    vint=DATA/'ladder_arrival_queue_v1_20261122/intervals.csv'
    manifest=json.loads((OLD/'manifest.json').read_text())
    assert hashlib.sha256(vint.read_bytes()).hexdigest()==manifest['inputs']['intervals.csv']
    common=pd.read_csv(vint).groupby(['day','m','gid']).common.all()
    assert len(states)==313 and (states.queue_band=='front').all()
    orders=[]; fills=[]; markets=[]
    for day in M.DAYS:
        raw=DATA/'ladder_rest_v1_20261121/days'/f'{day}.jsonl.gz'
        assert hashlib.sha256(raw.read_bytes()).hexdigest()==json.loads((BASIS/f'{day}.json').read_text())['sha256']['gz']
        rr=[r for r in (json.loads(line) for line in gzip.open(raw,'rt')) if r['status']=='complete']
        src=M.KP.Tape()
        ws={int(w[0]['m']):w for w in src.pairs(src.load(day,[r['m'] for r in rr],src.offset(day)))}
        for r in rr:
            m=r['m']; ledger=r['ledger']; ident=ledger['ident']
            path,status,info=M.market_path(ws[m],r['ws'])
            assert status=='complete' and M.BE.tape_id(path['frames'],path['trades'],path['mark'])==ledger['tape_id']
            fr=path['frames']; fr=np.asarray(fr);end=ledger['end']
            assert (np.diff(fr[:,1])>=0).all() and (np.diff(fr[:,0])>=0).all()
            ff=defaultdict(list)
            for f,mm in zip(ledger['fills'],ledger['fill_mids'],strict=True):
                ff[f[1]].append((f,mm))
            b,old,_=feedback(path,ident,False)
            assert [list(f) for f in b.E.fills]==ledger['fills'] and abs(old['value']-ledger['value'])<1e-6
            assert [(o['submit'],o['req'],o['price']) for o in b.E.o]==[(o['submit'],o['req'],o['price']) for o in ledger['orders']]
            cand,val,n=feedback(path,ident,True)
            def arm_marks(fs,mids):
                vals=[(1-2*f[2])*f[3]*(mm[6]-f[4]) for f,mm in zip(fs,mids) if mm[6] is not None]
                return sum(vals)
            markets.append(dict(day=day,m=m,base=old['value'],pull=val['value'],extra_pulls=n,base_q=sum(f[3] for f in b.E.fills),pull_q=sum(f[3] for f in cand.E.fills),
                                base_1s=arm_marks(b.E.fills,ledger['fill_mids']),pull_1s=arm_marks(cand.E.fills,M.mids_of(fr,cand.E.fills,end))))
            for o in ledger['orders']:
                gid=o['gid']; key=(int(day),m,gid); sample=key in states.index
                price=o['price'];side=o['side'];sg=1-2*side
                obs=action_time(fr,o,ff[gid],end)
                signal,j=obs if obs else (None,None)
                venue=first_inside(fr,fr[:,0],price,o['act'],min(o['remove'],end)) if not o['refused'] else None
                tven=venue[0] if venue else None
                js=fr[:,1].searchsorted(o['submit'],'right')-1
                assert js>=0 and sg*(price-fr[js,2+10*side])<=0
                row=dict(day=day,m=m,gid=gid,side=side,price=price,act=o['act'],req=o['req'],why=o['why'],signal=signal,venue=tven,sampled=sample,
                         snapshot=states.at[key,'t'] if sample else None,common=bool(sample and common.at[key]),refused=o['refused'])
                if obs:
                    row.update(retreat_ticks=sg*(price-fr[j,2+10*side]),spread=fr[j,12]-fr[j,2],
                         opposite_followed=sg*(fr[j,12-10*side]-fr[js,12-10*side])<0,frame_age=signal-fr[j,0])
                orders.append(row)
                for f,mm in ff[gid]:
                    t,_,_,q,p,_=f
                    cat=timing(t,tven,signal,o['req'])
                    fills.append(dict(**row,t=t,q=q,category=cat,lead=(t-signal if obs else None),in_union=bool(sample and t>=row['snapshot']+37),
                          v1=sg*q*(mm[6]-p) if mm[6] is not None else None,v30=sg*q*(mm[10]-p) if mm[10] is not None else None,
                          vend=sg*q*(ledger['mark']-p)))
        print(day,len(rr),'reconciled tapes and policy pairs',flush=True)
    out=DATA/HERE.name;out.mkdir(exist_ok=True)
    for name,rows in [('orders',orders),('fills',fills),('markets',markets)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv.gz'),index=False)
    assert sum(o['sampled'] for o in orders)==313 and len(markets)==19

if __name__=='__main__':
    main()
