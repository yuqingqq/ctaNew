"""Link immediate same-slot successors and reconcile state-classified added fills."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/'data/predict_fun/research'/HERE.name
GOLD=HERE.parent/'direct_flow_cancel_20261129/markets.csv'
def episode(idx,state,target,origin):
    if idx<0 or state[idx]!=target:
        return 'off'
    if idx==origin:
        return 'original'
    assert idx>origin
    return 'returned'
def added_fraction(candidate,control):
    return np.maximum(candidate-control,0)/candidate
def fixture():
    c=np.array([4,9,20,30,40]); s=np.array([1,0,1,2,0]); src=0
    get=lambda t,bound:episode(c.searchsorted(t,bound)-1,s,1,src)
    assert [get(9,'left'),get(9,'right'),get(20,'right'),get(31,'right')]==['original','off','returned','off']
    assert added_fraction(50,20)==.6 and added_fraction(50,60)==0
    try:
        episode(0,s,1,2)
    except AssertionError:
        pass
    else:
        raise AssertionError('reversed lineage accepted')
def market(m,ref):
    with np.load(DATA/f'{m}_signals.npz') as a:
        c,s=a['clock'],a['state']
    with np.load(DATA/f'{m}_trace.npz') as a:
        start,end=float(a['start']),float(a['end'])
        orders,sent,fills=a['orders'],a['sent'],a['fills']
    c=c-start
    assert np.all(np.diff(c)>0) and np.all(s[1:]!=s[:-1])
    n=len(orders); gid=orders[:,0].astype(int); np.testing.assert_array_equal(gid,np.arange(n))
    assert (np.diff(orders[:,6])>=0).all()
    f=pd.DataFrame(fills,columns=['t','gid','side','q','price','it','base_q','v1','v30','payout'])
    assert (f.q>0).all()
    f.gid=f.gid.astype(int)
    key=['it','side','price']
    groups=f.groupby(key)
    assert groups.base_q.nunique().max()==1
    total=groups.q.transform('sum')
    f['added']=f.q*added_fraction(total,f.base_q)
    partial=(f.base_q>0)&(f.base_q<total)&(groups.gid.transform('nunique')>1)
    ambiguous=f.loc[partial,'added'].sum()
    direct={int(g):(t,int(side)) for g,t,side in sent}
    first=f.groupby('gid').t.min().to_dict()
    next_gid={}; previous={}
    for g,side,rung in orders[:,:3].astype(int):
        k=(side,rung)
        if k in previous:
            next_gid[previous[k]]=g
        previous[k]=g
    records=[]; link={}; idxs={}
    for g,(t,side) in direct.items():
        j=c.searchsorted(t,'right')-1
        assert j>=0 and c[j]==t and s[j]==side+1 and orders[g,4]==t and orders[g,5]==t+37
        h=next_gid.get(g)
        status='no_successor' if h is None else 'overlap_unlinked' if orders[h,6]<t else 'reposted'
        out=dict(m=m,old_gid=g,t=t,side=side,status=status)
        if status=='reposted':
            assert h not in link
            sub,act=orders[h,6:8]
            state_at=lambda v,bound:episode(c.searchsorted(v,bound)-1,s,side+1,j)
            post=state_at(sub,'right')
            ft=first.get(h)
            out.update(gid=h,dt=sub-t,effect_to_submit=sub-orders[g,5],same_price=orders[g,3]==orders[h,3],
                       old_filled_by_pull=g in first and first[g]<=t,old_ever_filled=g in first,
                       first_clear_ms=(c[j+1]-t if j+1<len(c) and c[j+1]<=end else np.nan),
                       submit_state=post,act_state=state_at(act,'left'),refused=bool(orders[h,8]),hit=ft is not None,
                       fill_state=state_at(ft,'left') if ft is not None else 'no_fill',submit_to_fill=ft-sub if ft is not None else None)
            assert ft is None or (ft>=act and not orders[h,8])
            link[h]=post; idxs[h]=j
        records.append(out)
    f['submit_state']=[link.get(g,'unlinked') for g in f.gid]
    f['fill_state']=[episode(i,s,int(side)+1,idxs[g]) if g in link else 'unlinked'
                     for g,i,side in zip(f.gid,c.searchsorted(f.t,'left')-1,f.side)]
    assert not ((f.submit_state!='original')&(f.fill_state=='original')).any()
    req=orders[f.gid,4]; rem=orders[f.gid,5]
    pending=(req<f.t)&(f.t<rem)
    f['in_direct_cancel']=pending & f.gid.isin(direct)
    assert len(direct)==ref.direct_pulls and len(link)==sum(x['status']=='reposted' for x in records)
    rows=[]
    for (sub,st),z in f.groupby(['submit_state','fill_state']):
        item=dict(m=m,submit_state=sub,fill_state=st)
        for name in ['q','added']:
            x=z[name]
            metrics=dict(shares=x.sum(),win_sh=x[z.v1>0].sum(),loss_sh=x[z.v1<0].sum(),flat_sh=x[z.v1.eq(0)].sum(),censored=x[z.v1.isna()].sum(),
                         favorable=(x*z.v1.clip(lower=0)).sum(),adverse=(x*z.v1.clip(upper=0)).sum(),
                         mark30=(x*z.v30).sum(),q30=x[z.v30.notna()].sum(),payout_win=(x*z.payout.clip(lower=0)).sum(),
                         payout_loss=(x*z.payout.clip(upper=0)).sum(),
                         direct_pending_loss_sh=x[z.in_direct_cancel & z.v1.lt(0)].sum())
            item.update({name+'_'+k:v for k,v in metrics.items()})
        rows.append(item)
    tab=pd.DataFrame(rows)
    for prefix,tag in [('q','direct'),('added','added')]:
        for k in metrics.keys()-{'direct_pending_loss_sh'}:
            assert abs(tab[prefix+'_'+k].sum()-ref[tag+'_'+k])<1e-6,(m,tag,k)
    return records,rows,ambiguous
def main():
    fixture()
    gold=pd.read_csv(GOLD,float_precision='round_trip').set_index('m')
    full=pd.read_csv(DATA/'markets.csv',float_precision='round_trip').set_index('m')
    pd.testing.assert_frame_equal(full.sort_index(),gold.sort_index(),rtol=0,atol=1e-8)
    orders=[]; marks=[]; amb=0.
    for m,ref in gold.iterrows():
        oo,mm,sh=market(m,ref);orders.extend(oo);marks.extend(mm);amb+=sh
    r=pd.DataFrame(orders)
    r.to_csv(DATA/'links.csv.gz',index=False)
    v=pd.DataFrame(marks)
    v.to_csv(HERE/'market_fill_groups.csv',index=False)
    groups=v.drop(columns='m').groupby(['submit_state','fill_state']).sum()
    groups.to_csv(HERE/'fill_groups.csv')
    z=r[r.status=='reposted'].copy()
    for key in ['hit','refused','same_price','old_filled_by_pull','old_ever_filled']:
        assert z[key].notna().all()
        z[key]=z[key].astype(bool)
        assert int(z[key].sum())==sum(1 for b in z[key] if b)
    h=z[z.hit.eq(True)]
    funnel=z.groupby('submit_state').agg(reposted=('gid','size'),accepted=('refused',lambda s:s.eq(False).sum()),exact_price=('same_price','sum'),
             filled=('hit','sum'),median_ms=('dt','median'))
    funnel['repeat_with_original_on']=[(h[h.submit_state==s].fill_state=='original').sum() for s in funnel.index]
    assert int(funnel.exact_price.sum())==len(z[z.same_price])
    funnel.to_csv(HERE/'funnel.csv')
    out={'pulls':len(r),'status':r.status.value_counts().to_dict(),'median_repost_ms':z.dt.median(),
         'median_repost_ms_filled':h.dt.median(),'median_repost_to_fill_ms':h.submit_to_fill.median(),
         'submit_before_removal':int((z.effect_to_submit<0).sum()),'same_price':int(z.same_price.sum()),
         'old_and_repost_both_filled':int(h.old_ever_filled.sum()),
         'old_filled_by_pull_and_repost_filled':int(h.old_filled_by_pull.sum()),
         'same_price_original_first_fill':int((h.same_price & h.fill_state.eq('original')).sum()),
         'old_partfilled_by_pull_with_repost':int(z.old_filled_by_pull.sum()),
         'median_first_clear_ms_linked':z.first_clear_ms.median(),
         'linked_without_observed_clear':int(z.first_clear_ms.isna().sum()),
         'ambiguously_allocated_added_shares':amb,'hit':len(h)}
    more=z.groupby(['submit_state','fill_state']).size().to_dict()
    out['first_fill_counts']={f'{a}/{b}':n for (a,b),n in more.items()}
    (HERE/'counts.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2)); print(funnel.to_string())
    print(groups[['added_shares','added_loss_sh','added_adverse','added_favorable','added_mark30','added_payout_win','added_payout_loss']].round(2).to_string())
if __name__=='__main__':
    main()
