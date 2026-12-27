"""Secondary deterministic reconstructions for the freeze. No production or simulation jobs."""
from prepare_freeze import *
import importlib.util
def details():
    settings=R/'deploy/data/m13_conditions_30.json'
    m=src(settings.parent/'DATA_SHA256SUMS.txt')
    expected.update(manifest(m))
    cond=json.loads(src(settings).read_text())
    p=M/'mr13_pairwise_by_seed.csv';d=read(p)
    hi=d.filter(like='wasserstein1_d').max(axis=1)>.05
    ids=set(d.loc[hi,'cond_id'])
    # Read only the SHA-verified stateless model class. No sampling, launcher or environment module.
    model_path=src(P/'prod_sampler/code/model.py')
    assert sha(model_path)==json.loads((X/'production_meta.json').read_text())['code']['model.py']
    spec=importlib.util.spec_from_file_location('frozen_density',model_path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    rows0=[];parents=[p,settings,model_path,R/'code/core_sampler.py',R/'analysis_20261226/checks/verify_m3_logpost_modes.py']
    assert '0.5 * np.linalg.slogdet(cov)[1] + 0.5 * d * L2' in parents[-2].read_text()
    assert 'lp_enc + 0.5 * 8 * np.log(2 * np.pi) + 0.5 * logdet' in parents[-1].read_text()
    for c in cond['conditions']:
        if c['cond_id'] not in ids:continue
        fn=c['sample_name'];b=c['bootstrap_idx']
        f=src(B/'data/realdata_k1_samples'/f'{fn}.csv');parents.append(f)
        a=pd.read_csv(f,comment='#',float_precision='round_trip').age_Ma.to_numpy(float)
        if b>=0:
            seed=int(hashlib.sha1(f'{fn}:{b}'.encode()).hexdigest()[:8],16)
            a=np.random.default_rng(seed).choice(a,size=len(a),replace=True)
        model=mod.Model(a,c['mean_shift'],c['sigma_shift'])
        init=model.anchors()
        modes=model.search(init)
        for j,(x,cov,logz) in enumerate(modes):
            w,mu,sig=model.decode(x[None,:])
            lp=float(model.lp(x[None,:])[0])
            corr=.5*(len(x)*math.log(2*math.pi)+np.linalg.slogdet(cov)[1])
            assert abs(lp+corr-logz)<1e-9 and abs(lp+model.eval(x,True)[0])<1e-9
            rows0.append(dict(log_posterior=lp,correction=corr,repeated_score=logz+corr,condition=c['cond_id'],rank=j,anchors=len(init),laplace_logZ=logz,d=(w[0,0]-w[0,1])/np.sqrt(2),
                              **{t+'_'+k:arr[0,i] for i,k in enumerate(K) for t,arr in [('mu',mu),('sig',sig),('w',w)]}))
    assert set(r['condition'] for r in rows0)==ids
    save('laplace_check.csv',rows0,parents,'check_details: any W1(d)>0.05. SHA1 bootstrap if b>=0. Production Model.search(anchors()), descending approximate local Laplace scores, clipped Hessian. No MCMC.')
    geo=read(X/'sample_check.csv');var=read(X/'variance.csv');sd=read(X/'grade_check.csv');t=read(TB)
    keep=read(T/'sensitivity.csv');fg=read(X/'fig6_recompute.csv')
    a=read(E/'r12_existing_baseline_and_anova_15samples.csv')
    s=read(M/'mr22_indep_shift_summary_15.csv')
    q=read(M/'mr23_longrun_ladder_summary.csv')
    pc=read(M/'mr21_ppc_and_alt_models_15.csv')
    sum0=dict(grains=int(geo.n.sum()),sites=len(geo[['lat','lon']].drop_duplicates()),ncc_grains=int(geo[geo.basin=='NCC_north_margin'].n.sum()),
       n_axes=t.weight.nunique(),max_NMF_abs_change=fg.nmf_change.abs().max(),NMF_check_max_abs=(fg.nmf_archive-fg.nmf_rebuilt).abs().max(),NMF_changed=int((fg.nmf_change!=0).sum()),
       pdf_max_abs=max((fg.pdf_x-fg.nmf_submitted).abs().max(),(fg.pdf_y-fg.old_mean).abs().max()),
       median_prior_between=var.prior_between.median(),median_prior_total=var.prior_total.median(),
       median_indep_pct=s.indep_5x5_prior_share_pct.median(),inward_flags=int(s.inward_max_abs_dW_ge_0p03.sum()),
       grade_flips_prod=int(keep.filter(like='grade_change').to_numpy().sum()),prod_max_keep_shift=keep.max_abs_delta.max(),
       paired_high_conditions=len(ids),paired_high_seed_groups=int(hi.sum()),paired_other_conditions=d.cond_id.nunique()-len(ids),
       paired_other_max=d[~d.cond_id.isin(ids)].filter(like='wasserstein1_d').max().max(),
       central_dir_max=sd[sd.alpha!='indep'].delta_mean.abs().max(),
       ladder_cells=q.cell_id.nunique(),ladder_rungs=q.ladder_steps.nunique(),m3_original_unmet=int((pc[pc.model=='M3'].orig_passed==0).sum()),
       n_model=pc.model.nunique(),curve_grid=read(M/'mr21_ppc_curves_all.csv').age_Ma.nunique(),
       arms=read(M/'mr15_ablation_summary.csv').arm.nunique(),n_m_per_sample=int(read(M/'mr12_scaling_curves.csv').groupby('sample').size().min()))
    save('overview.json',sum0,[X/'sample_check.csv',X/'variance.csv',X/'grade_check.csv',TB,T/'sensitivity.csv',X/'fig6_recompute.csv',p,E/'r12_existing_baseline_and_anova_15samples.csv',M/'mr22_indep_shift_summary_15.csv',M/'mr23_longrun_ladder_summary.csv',M/'mr21_ppc_and_alt_models_15.csv',M/'mr21_ppc_curves_all.csv',M/'mr15_ablation_summary.csv',M/'mr12_scaling_curves.csv'],'details(): sums, distinct counts, maxima and linear medians. Descriptive W1 threshold applies to any of three sampler pairs.')
    imp=E/'r14_r16_implementation_seeding.csv';it=read(imp).set_index('aspect')
    def val(aspect,pattern,cpu=False):
        x=it.loc[aspect,'revised_cpu_isir_sampler' if cpu else 'submitted_gpu_sampler']
        return parse_num(re.search(pattern,x)[1])
    def parse_num(x):return float(x) if '.' in x else int(x.replace(',',''))
    ker='mcmc_transition_kernel';bat='batch_and_chunk_layout'
    fields=dict(gpu_batch=val(bat,r'B=([\d,]+)'),gpu_batches=val(bat,r'(\d+) batches'),gpu_validation_batch=val(bat,r'default B=(\d+)'),
      gpu_walkers=val(ker,r'(\d+) interacting'),gpu_steps=val(ker,r'x ([\d,]+) steps'),gpu_burn=val(ker,r'burn_in=([\d,]+)'),
      gpu_thin=val(ker,r'thin=(\d+)'),gpu_retained=val(ker,r'([\d,]+) retained'),
      gpu_batch_seed=val('rng_stream_and_per_fit_seeding_R1_6',r'fixed seed=(\d+)'),
      gpu_validation_reported=val('floating_point_precision',r'Historical ([\d.]+) validation'),
      cpu_t_df=val(ker,r'(\d+)-df',True),cpu_defensive_pct=val(ker,r'(\d+)%',True),cpu_RW_period=val(ker,r'every (\d+)th',True),
      cpu_first_states=val(ker,r'([\d,]+) states',True),cpu_retry_states=val(ker,r'redo .*?-> ([\d,]+)',True),
      cpu_seed_bits=val('rng_stream_and_per_fit_seeding_R1_6',r'(\d+)-bit',True),cpu_tile=val(bat,r'<=([\d,]+)',True))
    save('implementation.json',fields,[imp],'details(): named regex captures from implementation CSV. Prior GPU validation is historical only.')

    alt=R/'code/run_mr21.py';module=alt.read_text()
    pars=[ast.literal_eval(line.split('np.array(')[1].split(', dtype')[0]) for line in module.splitlines() if 'self.mc = np.array([' in line]
    ladd=R/'code/merge_results.py'
    z=ladd.read_text()
    defs=dict(m1_centres=pars[0],m3_centres=pars[-1],m2_df=float(re.search(r'rng.chisquare\(([.0-9]+),',module)[1]),
       ladder_range_le=float(re.search(r'max_4run_ptp <= ([.0-9]+)',z)[1]),ladder_rhat_lt=float(re.search(r'max_rhat < ([.0-9]+)',z)[1]),psq_le=float(re.search(r'max\(psq_diffs\) <= ([.0-9]+)',z)[1]))
    save('module_rules.json',defs,[alt,ladd],'Extract numerical constants from alt-model constructors and long-run check logic')
    ep=B/'data/results/m3_nscaling_results.csv';em=read(ep).set_index('sample')
    lead=[]
    for ver,parq in [('old',O),('new',N)]:
        y=pd.read_parquet(parq,columns=['sample_name','mean_shift','sigma_shift']+['w_'+j+'_mean' for j in K])
        for fn,zz in y[(y.mean_shift==0)&(y.sigma_shift==0)].groupby('sample_name'):
            sample=fn.split('__')[-1]
            v=zz[['w_'+j+'_mean' for j in K]].to_numpy()
            axis=np.linalg.svd(v-v.mean(axis=0),compute_uv=False)[0]/np.sqrt(len(v)-1)
            den=em.loc[sample,'sigma_soft_fulln']
            lead.append(dict(sample=sample,version=ver,axis_sd=axis,em_sd=den,ratio=axis/den,near_zero=int(den<np.finfo(float).eps*10)))
    save('legacy_axis.csv',lead,[O,N,ep],'SVD of centred sample by three weights at central grid, leading singular value divided by sqrt(B-1). EM baseline from archive. Flag numerical-zero denominators.')
