"""Classify the external book for already traced Binance-off replacements."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'direct_flow_repost_audit_20261129'
sys.path.insert(0,str(HERE.parent/'retreat_binance_overlap_20261129'))
import overlap as O
DATA=O.B.DATA/OLD.name
def book(fr,j,side,p):
    assert (j>=0).all()
    b=np.where(side==0,fr[j,2],fr[j,12])
    valid=(fr[j,2]>=0)&(fr[j,12]<=100)&(fr[j,2]<fr[j,12])
    d=(1-2*side)*(p-b)
    labels=np.select([~valid,d>0,d==0],['invalid','past_best','at_best'],default='behind_best')
    ix=2+10*side[:,None]+np.arange(5)
    shown=np.where(fr[j[:,None],ix]==p[:,None],fr[j[:,None],ix+5],0.).sum(axis=1)
    return b,labels,shown
def fixture():
    f=np.zeros((2,22)); f[:,0]=[1,20];f[:,1]=[5,35]; f[:,2]=[48,47];f[:,12]=[52,53];f[:,7]=[10,20];f[:,17]=[15,25]
    s=np.array([0,1]);p=np.array([48,52])
    jr=np.array([f[:,1].searchsorted(25,'right')-1]*2)
    jv=np.array([f[:,0].searchsorted(25,'right')-1]*2)
    assert list(book(f,jr,s,p)[1])==['at_best','at_best'] and list(book(f,jv,s,p)[1])==['past_best','past_best']
    assert list(book(f,jr,s,p)[2])==[10,15]
    assert list(book(f,jr,s,np.array([47,53]))[1])==['behind_best','behind_best']
def classify(m,path,info,links):
    fr=np.asarray(path['frames']); venue,receipt=fr[:,0],fr[:,1]
    with np.load(DATA/f'{m}_trace.npz') as a:
        assert a['start']==info['t_start']
        orders,ff=a['orders'],a['fills']
    z=links.copy(); ids=z.gid.to_numpy(int); o=orders[ids]
    side=o[:,1].astype(int); p=o[:,3]; sub=o[:,6];act=o[:,7]
    assert np.array_equal(side,z.side) and np.array_equal(o[:,0],ids)
    assert np.all(act-sub==58) and np.array_equal(orders[z.old_gid.to_numpy(int),4],z.t)
    look=lambda clk,time:clk.searchsorted(time,'right')-1
    b,label,sh=book(fr,look(receipt,sub),side,p)
    z['received_best']=label;z['display']=np.where(sh>0,'shown','not_shown')
    old,lp,_=book(fr,look(receipt,z.t),side,p)
    z['vs_pull']=np.select([lp=='invalid',(1-2*side)*(b-old)<0,b==old],['unknown','worse','same'],default='better')
    bv,lv,_=book(fr,look(venue,sub),side,p)
    ba,la,_=book(fr,look(venue,act),side,p)
    z['venue_submit']=lv;z['venue_act']=la
    z['path']=np.select([(lv=='invalid')|(la=='invalid'),(lv=='past_best')&(la=='past_best'),la=='past_best',lv=='past_best'],
                        ['invalid','already_past_and_still_past','became_past_by_activation','already_past_then_recovered'],default='at_or_behind_both')
    z['is_filled']=z.hit.astype(bool).astype(int)
    with np.load(DATA/f'{m}_signals.npz') as a:
        c=a['clock']-info['t_start']; s=a['state'][look(c,sub)]
        assert (s!=side+1).all()
        z['binance']=np.where(s==0,'neutral','opposite')
    f=pd.DataFrame(ff,columns=['t','gid','side','q','price','it','base','v1','v30','payout'])
    total=f.groupby(['it','side','price']).q.transform('sum')
    f['added']=f.q*(total-f.base).clip(lower=0)/total
    f['net1']=f.added*f.v1.fillna(0);f['net30']=f.added*f.v30.fillna(0)
    f['qty1']=f.added*f.v1.notna(); f['qty30']=f.added*f.v30.notna()
    f['good1']=f.added*(f.v1>0); f['bad1']=f.added*(f.v1<0)
    agg=['added','qty1','qty30','net1','net30','bad1','good1']
    g=f.groupby('gid')[agg].sum()
    z=z.join(g,on='gid')
    z[agg]=z[agg].fillna(0)
    return z
def main():
    fixture()
    g=pd.read_csv(DATA/'links.csv.gz',float_precision='round_trip')
    g=g[g.submit_state.eq('off')].copy()
    ref=pd.read_csv(HERE.parent/'direct_flow_cancel_20261129/markets.csv').set_index('m')
    assert len(g)==34481 and not g.duplicated(['m','gid']).any()
    root=O.T.H.BASE; day=O.T.DAY; d=root/'step1'/day
    reg=pd.read_parquet(d/'registry.parquet').set_index('mid')
    reg['hour']=(reg.ws.astype('int64')%86400)//3600
    grouped=dict(tuple(g.groupby('m')));out=[]
    for m,status,path,info in O.ev.H.worlds(day,d,reg.sort_values('ws'),False):
        if m in grouped:
            assert status=='complete' and O.ev.R.MM.ident_of(day,m,reg.at[m,'ws']*1000,info,path)['tape_id']==ref.at[m,'tape_id']
            out.append(classify(m,path,info,grouped.pop(m)))
    assert not grouped
    z=pd.concat(out)
    stats=['added','qty1','qty30','net1','net30','bad1','good1']
    ref=pd.read_csv(OLD/'market_fill_groups.csv').query("submit_state=='off'").groupby('m').sum(numeric_only=True)
    y=z.groupby('m')[stats].sum().reindex(ref.index,fill_value=0)
    for k,expected in [('added',ref.added_shares),('qty1',ref.added_shares-ref.added_censored),('qty30',ref.added_q30),
                       ('net1',ref.added_adverse+ref.added_favorable),('net30',ref.added_mark30),('bad1',ref.added_loss_sh),('good1',ref.added_win_sh)]:
        np.testing.assert_allclose(y[k],expected,rtol=0,atol=1e-6)
    tables=[]
    for axis in ['received_best','display','vs_pull','venue_submit','venue_act','path','binance']:
        by=z.groupby(axis)
        a=by[stats+['is_filled']].sum()
        a['orders']=by.size();a['c1']=100*a.net1/a.qty1;a['c30']=100*a.net30/a.qty30
        a.index.name='state';a=a.reset_index();a.insert(0,'axis',axis)
        assert a.orders.sum()==len(g)
        tables.append(a)
    result=pd.concat(tables)
    result.to_csv(HERE/'results.csv',index=False)
    print(result[['axis','state','orders','is_filled','added','net1','net30','c1','c30']].round(2).to_string(index=False))
if __name__=='__main__':
    main()
