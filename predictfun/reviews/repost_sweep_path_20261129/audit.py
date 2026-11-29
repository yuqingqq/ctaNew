"""Trace queue ahead, final trade price and receipt-time cues on the existing off-state cohort."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'direct_flow_repost_audit_20261129'
sys.path.insert(0,str(HERE.parent/'retreat_binance_overlap_20261129'))
import overlap as O
DATA=O.B.DATA/OLD.name
EPS=1e-9

def hist(n,clamp,init):
    if n>=2: return 'multiple_prior_print_times'
    if n==1: return 'one_prior_print_time'
    if clamp>EPS: return 'display_reduction_only'
    return 'front_or_unknown_at_birth' if init<=EPS else 'no_prior_reduction'

def cue(t,req):
    return t if t<req else np.inf
def timely(t,fill):
    return t+37<=fill

def fixture():
    assert hist(0,0,10)=='no_prior_reduction' and hist(0,5,10)=='display_reduction_only'
    assert hist(1,5,10)=='one_prior_print_time' and hist(2,0,10)=='multiple_prior_print_times'
    assert timely(cue(50,60),87) and not timely(cue(50,50),100) and not timely(51,87)

def market(m,path,info,z,pubs):
    fr,tr=np.asarray(path['frames']),np.asarray(path['trades'])
    vt,rt=fr[:,0],fr[:,1]
    with np.load(DATA/f'{m}_trace.npz') as a:
        assert a['start']==info['t_start']
        oo,f=a['orders'],a['fills']
    # Earlier own fills on the same trade reduce available quantity, in engine priority order.
    prior_used={}; at_gid=defaultdict(dict); by_key=defaultdict(float)
    for t,g,s,q,p,it,base,v1,v30,settle in f:
        g,it,s=int(g),int(it),int(s)
        assert tr[it,0]==t and tr[it,1]==s and it not in at_gid[g]
        prior_used.setdefault(it,[]).append(((s,p*(2*s-1),oo[g,7],g),q))
        at_gid[g][it]=(q,base,v1,v30,settle)
        by_key[it,s,p]+=q
    tt=tr[:,0]
    by_side=[np.flatnonzero(tr[:,1]==s) for s in range(2)]
    recv_last=np.r_[np.flatnonzero(np.diff(rt)!=0),len(rt)-1]
    rc=rt[recv_last]
    local=O.T.H.local
    ds={};client={}; rows=[];orders=[]
    increments=O.T.H.get_local(fr,info['t_start'],pubs)
    for rec in z.itertuples(index=False):
        g=int(rec.gid);_,s,rung,p,req,remove,sub,act,refused=oo[g];s=int(s)
        req=np.inf if np.isnan(req) else req
        own=at_gid[g]; first_t=tt[min(own)] if own else np.inf
        assert (bool(own)==bool(rec.hit)) and (not refused or not own)
        if (s,p) not in ds:
            pos=2+10*s; levels=fr[:,pos:pos+5]; sizes=fr[:,pos+5:pos+10]
            shown=np.where(levels==p,sizes,0).sum(1)
            outside=(levels[:,-1]>=0)&((p<levels[:,-1]) if s==0 else (p>levels[:,-1]))
            ds[s,p]=np.where(outside,np.nan,shown)
            client[s,p]=local.displayed(fr,s,p)[recv_last]
        display=client[s,p]; depth=ds[s,p]; j=rc.searchsorted(act,'right')-1
        birth=display[j]; finish=min(req,info['end_rel'],tt[max(own)] if own else np.inf)
        stop=rc.searchsorted(finish,'left'); obs=display[j+1:stop]
        half=np.flatnonzero(obs<=birth/2) if np.isfinite(birth) and birth>0 else []
        book=rc[j+1+half[0]] if len(half) and not refused else np.inf
        pub=np.unique(np.asarray(increments.get(int(p),[]),float))
        ix=pub.searchsorted(act)
        trade=cue(pub[ix],min(req,info['end_rel'])) if ix<len(pub) and not refused else np.inf
        notice=cue(first_t+100,req)
        firstcue=min(book,trade)
        orders.append(dict(m=m,gid=g,accepted=not bool(refused),hit=bool(own),book_pre=book<first_t and np.isfinite(book),
                           pub_pre=trade<first_t and np.isfinite(trade),any_pre=firstcue<first_t and np.isfinite(firstcue),
                           timely_first=bool(own) and timely(firstcue,first_t)))
        if not own: continue
        key=(s,p*(2*s-1),act,g)
        rem=sum(x[0] for x in own.values())
        j=vt.searchsorted(act,'right')-1
        init=depth[j] if np.isfinite(depth[j]) else 0.
        ahead=low_shown=init; prior_times=set(); last_time=-np.inf; past_through=False
        ii=by_side[s]; st=tt[ii]; ix0=st.searchsorted(act); ix1=st.searchsorted(tt[max(own)],'right')
        first=True; n_initial=None
        for it in ii[ix0:ix1]:
            t,_,tp,vol=tr[it]
            if rem<=EPS: break
            assert t<remove
            if t!=last_time:
                # Simultaneously stamped legs cannot give advance notice of another leg in the group.
                nj=max(j,vt.searchsorted(t,'left')-1)
                for a in depth[j+1:nj+1]:
                    if np.isfinite(a):
                        low_shown=min(low_shown,a)
                j=nj; last_time=t
                history='prior_through' if past_through else hist(len(prior_times),init-low_shown,init)
                prior_lead=t-min(prior_times) if prior_times else np.nan
            actual=own.get(it)
            left=vol-sum(q for priority,q in prior_used.get(it,()) if priority<key)
            assert left>=-EPS
            through=(tp-p)*(1-2*s)<0
            if tp==p:
                drain=min(max(left,0),ahead)
                ahead-=drain
                if drain>EPS: prior_times.add(t)
                q=min(max(left-drain,0),rem)
            elif through:
                q=min(max(left,0),rem);ahead=0.;past_through=True
            else:
                q=0.
            assert abs(q-(actual[0] if actual else 0))<1e-7,(m,g,it,q,actual)
            if not actual: continue
            rem-=q
            kind='through' if through else 'at_price'
            if first: n_initial=history
            aq=q*max(0,by_key[it,s,p]-actual[1])/by_key[it,s,p]
            rows.append(dict(m=m,gid=g,first=first,price_class=kind,history=history,birth_history=n_initial,
                             shares=q,added=aq,v1=actual[2],v30=actual[3],payout=actual[4],
                             book=timely(book,t),publication=timely(trade,t),own_notice=timely(notice,t),
                             timely=timely(min(firstcue,notice),t),pending=req<t,age=t-act,prior_drain_lead=prior_lead))
            first=False
        assert rem<EPS
    return rows,orders

def main():
    fixture()
    links=pd.read_csv(DATA/'links.csv.gz',float_precision='round_trip').query("submit_state=='off'")
    assert len(links)==34481 and not links.duplicated(['m','gid']).any()
    groups=dict(tuple(links.groupby('m'))); rows=[];orders=[]
    ref=pd.read_csv(HERE.parent/'direct_flow_cancel_20261129/markets.csv').set_index('m')
    day=O.T.DAY; d=O.T.H.BASE/'step1'/day
    reg=pd.read_parquet(d/'registry.parquet').set_index('mid');reg['hour']=(reg.ws.astype(int)%86400)//3600
    pubs=O.T.H.publications(day,list(groups))
    for m,status,path,info in O.ev.H.worlds(day,d,reg.sort_values('ws'),False):
        if m in groups:
            assert status=='complete' and O.ev.R.MM.ident_of(day,m,reg.at[m,'ws']*1000,info,path)['tape_id']==ref.at[m,'tape_id']
            fs,oo=market(m,path,info,groups.pop(m),pubs.get(m,[]));rows+=fs;orders+=oo
    assert not groups
    f=pd.DataFrame(rows);o=pd.DataFrame(orders)
    f['bad']=f.added*(f.v1<0); f['good']=f.added*(f.v1>0)
    f['adverse']=f.added*f.v1.clip(upper=0).fillna(0);f['favorable']=f.added*f.v1.clip(lower=0).fillna(0)
    f['net1']=f.adverse+f.favorable; f['net30']=f.added*f.v30.fillna(0)
    f['qty1']=f.added*f.v1.notna();f['qty30']=f.added*f.v30.notna()
    gold=pd.read_csv(OLD/'market_fill_groups.csv').query("submit_state=='off'").groupby('m').sum(numeric_only=True)
    vals=['shares','added','bad','good','adverse','favorable','qty1','net1','qty30','net30']
    v=f.groupby('m')[vals].sum().reindex(gold.index,fill_value=0)
    for k,exp in [('shares',gold.q_shares),('added',gold.added_shares),('bad',gold.added_loss_sh),
                  ('good',gold.added_win_sh),('adverse',gold.added_adverse),('favorable',gold.added_favorable),
                  ('qty1',gold.added_shares-gold.added_censored),('qty30',gold.added_q30),('net30',gold.added_mark30)]:
        np.testing.assert_allclose(v[k],exp,rtol=0,atol=1e-6)
    assert len(o)==34481 and o.hit.sum()==f['first'].sum()==1269
    f.to_csv(HERE/'fills.csv.gz',index=False)
    o.groupby(['accepted','hit'])[['book_pre','pub_pre','any_pre','timely_first']].sum().assign(orders=o.groupby(['accepted','hit']).size()).to_csv(HERE/'cues.csv')
    out=[]
    for axes in [['price_class'],['birth_history'],['price_class','history'],['timely'],['book'],['publication'],['own_notice'],['price_class','timely']]:
        g=f.groupby(axes);a=g[vals+['first']].sum();a['fills']=g.size();a=a.reset_index()
        a.insert(0,'group','/'.join(axes));out.append(a)
    table=pd.concat(out);table.to_csv(HERE/'results.csv',index=False)
    print(table[['group','price_class','history','birth_history','timely','book','publication','own_notice','first','fills','added','bad','net1','net30']].round(2).to_string(index=False))
if __name__=='__main__':
    main()
