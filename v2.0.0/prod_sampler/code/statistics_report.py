from env import *
import pandas as pd
out=R/'results'
def read(k):return pd.read_csv(out/(k+'.csv'),float_precision='round_trip',keep_default_na=False)
def save(k,t):t.to_csv(out/(k+'.csv'),mode='x',index=False)
def main():
    ref=read('reference_checks').query('version=="v2"')
    st=read('strata').query('version=="v2" and final==True')
    st=st[(st.mass>=1e-6)|((st.region=='yes')&(st['sample']=='05FW008'))]
    p=ref[ref.pilot_cell>=0].copy()
    p['speed_ratio']=p.pilot_sec.astype(float)/p.warm_total.astype(float)
    save('pilot_pairs',p)
    a=read('ablation');rep=read('replay')
    splits=read('splits')
    val=read('fits').query('version=="v2"')
    warm=val[val.study=='warm'];cold=val[val.study=='cold']
    k=(warm.n_modes.to_numpy()-cold.n_modes.to_numpy())
    r=dict(replay_n=len(rep),replay_max=rep.difference.max(),pilot_s=p.pilot_sec.astype(float).mean(),
        warm_first_s=p.warm_first.astype(float).mean(),warm_total_s=p.warm_total.astype(float).mean(),
        pairs=len(p),n_abl=len(a),rw_win=(a.hybrid_bulk>a.pure_bulk).sum(),hybrid_ratio=np.median(a.hybrid_bulk/a.pure_bulk),
        eff_ratio=np.median((a.hybrid_bulk/a.hybrid_seconds)/(a.pure_bulk/a.pure_seconds)),
        kernel_time_ratio=np.median(a.hybrid_seconds/a.pure_seconds),pure_median_bulk=a.pure_bulk.median(),hybrid_median_bulk=a.hybrid_bulk.median(),
        tail_ratio=np.median(a.hybrid_tail/a.pure_tail),pure_worst=a.pure_bulk.min(),hybrid_worst=a.hybrid_bulk.min(),
        pure_max_gap=a.pure_weight_gap.max(),hybrid_max_gap=a.hybrid_weight_gap.max(),
        warm_more=(k>0).sum(),warm_less=(k<0).sum(),eq=(k==0).sum(),
        max_se_p=ref.se_p.max(),max_se_w=ref.se_w.max(),min_ref_ess=st.ess.min(),max_ref_share=st.max_share.max(),
        n_strata=len(st),max_ref_se_logZ=st.se_logZ.max(),ref_refined=(ref.levels==2).sum(),
        ref_first_unreliable=(ref.first_issues!='').sum(),max_abcd=ref.abcd.max(),min_small_ess=ref[ref.small].conditional_ess.min(),
        min_distance=ref.start_distance.min(),max_008=ref[ref['sample']=='05FW008'].ref_p.max(),
        split_checks=len(splits),split_ok=splits.check.sum(),split_samples=splits[splits.check]['sample'].nunique())
    save('summary',pd.DataFrame([r]));print(r)
    print(splits[['sample','b','i','j','cell','tag','left','right','cut','ratio','p','estimate','se','check']].to_string(index=False))
    print(p[['sample','pilot_cell','w1','w2','w3','prod_p','ref_p','ref_w1','pilot_p','carbon_p','dw','dm']].to_string(index=False))
    print(a[['sample','b','i','j','pure_bulk','hybrid_bulk','pure_weight_gap','hybrid_weight_gap']].sort_values('pure_bulk').head(5).to_string(index=False))
    markers=[]
    for name,g in ref.groupby('sample'):
        z=g.loc[g.ref_p.idxmax()]
        markers.append(dict(sample=name,n=len(g),event=z.event,p_min=g.ref_p.min(),p_max=g.ref_p.max(),
            b_max=z.b,i_max=z.i,j_max=z.j,w1_min=g.w1.min(),w1_max=g.w1.max(),dw_max=g.dw.max(),dm_max=g.dm.max()))
    save('samples',pd.DataFrame(markers))
if __name__=='__main__':main()
