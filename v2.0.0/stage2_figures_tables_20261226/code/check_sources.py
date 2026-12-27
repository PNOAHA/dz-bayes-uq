"""Source-level checks for supplementary analyses and data transformations."""
from core import *
def run():
    cols=['w_'+k+'_mean' for k in axes]
    base=pd.read_parquet(verified(PROD),columns=['sample_name','bootstrap_idx','mean_shift','sigma_shift','passed','retried','failure','first_failure']+cols+[f'{p}_{k}_mean' for k in axes for p in ('mu','sig')])
    base['sample']=base.sample_name.str.split('__').str[-1]
    central=base[(base.mean_shift==0)&(base.sigma_shift==0)].sort_values(['sample','bootstrap_idx'])
    assert not central.duplicated(['sample','bootstrap_idx']).any()
    sensitivity=read(T/'sensitivity.csv','sample').set_index('sample')
    fail=read(E/'r23_unmet_142_and_s12652_9cells.csv','sample bootstrap_idx i_grid j_grid')
    join=merge(base[~base.passed],fail,'sample bootstrap_idx mean_shift sigma_shift')
    for col in ['failure','first_failure']:assert join[col+'_x'].eq(join[col+'_y']).all()
    for (s,k),g in checks.groupby(['sample','weight']):
        assert (g.grade==g.sd.map(grade)).all()
        assert val(f'T1.{s}.{k}.grade_new')==grade(val(f'T1.{s}.{k}.scan_sd_new'))
    for s,g in base.groupby('sample'):
        keep=g[g.passed]
        assert len(keep)==sensitivity.loc[s,'passed']
        for k,c in zip(axes,cols):
            close(keep[c].mean()-g[c].mean(),sensitivity.loc[s,k+'_delta'])
            assert grade(keep[c].std(ddof=0))==val(f'T1.{s}.{k}.grade_new')
    def module(i,keys,extra):
        d=pd.read_parquet(verified(R/f'results/mr{i}/mr{i}_merged.parquet'),columns=['sample','bootstrap_idx']+cols+keys+extra)
        assert not d.duplicated(['sample','bootstrap_idx']+keys).any()
        return d
    pri=module('11',['alpha'],[])
    alt=module('21',['alt_model'],['w_J_mean','passed','ppc_ks_obs','ppc_in_sim95_band','ppc_sim95_band_halfwidth'])
    surf=module('22',['u1_shift','u2_shift'],[])
    surface=summary('mr22_response','sample u1_shift u2_shift')
    for s,c in central.groupby('sample'):
        for k in axes:
            for field in ['mu','sig']:
                close(c[f'{field}_{k}_mean'].mean(),val(f'Shape.{s}.new.{field}_{k}'))
        b=c[cols].to_numpy()
        for t in checks[checks['sample']==s].itertuples():
            i=axes.index(t.weight)
            if t.alpha=='indep':
                sub=surf[(surf['sample']==s)&(surf.bootstrap_idx>=0)]
                z=np.r_[sub[cols[i]].to_numpy(),b[:,i]]
                close(z.std(),t.sd)
                close(z.mean()-val(f'T1.{s}.{t.weight}.mean_new'),t.delta_mean)
            else:
                sub=pri[(pri['sample']==s)&(pri.bootstrap_idx>=0)&(pri.alpha==float(t.alpha))].sort_values('bootstrap_idx')
                v=b[:,i] if float(t.alpha)==1 else sub[cols[i]].to_numpy()
                close(v.std(ddof=1),t.sd)
                close((v-b[:,i]).mean(),t.delta_mean)
        for t in surface[surface['sample']==s].itertuples():
            part=surf[(surf['sample']==s)&(surf.bootstrap_idx>=0)&(surf.u1_shift==t.u1_shift)&(surf.u2_shift==t.u2_shift)]
            use=b if t.u1_shift==t.u2_shift==0 else part[cols].to_numpy()
            assert len(use)==len(c)
            close(use.mean(axis=0),[getattr(t,'boot100_'+k) for k in cols],5.01e-7)
        for t in ppc[ppc['sample']==s].itertuples():
            part=alt[(alt['sample']==s)&(alt.alt_model==t.model)]
            y=part[part.bootstrap_idx>=0].sort_values('bootstrap_idx')
            orig=part[part.bootstrap_idx==-1].iloc[0]
            assert len(part)==t.n_total and int((~y.passed).sum())==t.boot_unmet
            assert int(not orig.passed)==t.orig_unmet
            assert int(orig.ppc_ks_obs<=orig.ppc_sim95_band_halfwidth)==int(t.ppc_in_sim95_band)
            close([orig[k] for k in cols]+[orig.w_J_mean],[t.orig_w_S1,t.orig_w_S2,t.orig_w_S3,t.orig_w_J],5.01e-7)
            g=curves[(curves['sample']==s)&(curves.model==t.model)]
            assert np.all(np.diff(g.ecdf_obs)>=0) and np.all(np.diff(g.cdf_pred_mean)>=0)
            assert (g.ecdf_sim95_lo<=g.cdf_pred_mean).all() and (g.cdf_pred_mean<=g.ecdf_sim95_hi).all()
            if t.model=='M0':
                assert not len(y) and pd.isna(t.boot100_dW3_craton_vs_M0)
                continue
            assert np.array_equal(y.bootstrap_idx.to_numpy(),c.bootstrap_idx.to_numpy())
            mean=(y[cols].to_numpy()-b).mean(axis=0)
            j=y.w_J_mean.mean()
            close([mean[2],j],[t.boot100_dW3_craton_vs_M0,t.boot100_w_J_mean],5.01e-7)
            for k,alloc in [('',[0,0,0]),('_J_half',[.5,.5,0]),('_J_to_arc',[1,0,0]),('_J_to_base',[0,1,0])]:
                close(max(abs(mean+j*np.array(alloc))),getattr(t,'boot100_max_abs_dW'+k+'_vs_M0'),5.01e-7)
    assert (ladder.max_4run_w_range<=val('LongRule.ladder_range_le')).eq(ladder.range_le_0p005_pass).all()
    assert (ladder.max_split_rhat<val('LongRule.ladder_rhat_lt')).eq(ladder.rhat_lt_1p002_pass).all()
    assert np.array_equal(np.where(ladder.max_diff_vs_psq.isna(),'UNCHECKED',np.where(ladder.max_diff_vs_psq<=val('LongRule.psq_le'),'PASS','FAIL')),ladder.psq_le_0p003_status)
    for x in primary.itertuples():
        key=f'Claim.{x.scenario}.{x.k}.'
        assert x.verdict==val(key+'pooled') and x.decision==val(key+'risk')
        code='missing' if x.hard==0 else 'small_h' if x.hard<minh else 'supported' if x.upper95<=val('Rule.cp_le') else 'not_supported'
        assert x.decision==code
        assert x.verdict==('above_band' if x.wilson_lo>high else 'below_band' if x.wilson_hi<low else 'inconclusive')
    return dict(grade_checks=len(checks),model_checks=len(ppc),shift_cells=len(surface),nonpassing_positions=len(join),rungs=len(ladder),selection_decisions=len(primary))
if __name__=='__main__':print(run())

