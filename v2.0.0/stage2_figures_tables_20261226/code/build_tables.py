"""CSV preserves raw precision. Multiple record types use a section column.
English print tables are split horizontally or paginated with repeated keys."""
from core import *
import html
N=val('Prod.n_boot')
def fmt(x):
    if pd.isna(x):return 'NA'
    if isinstance(x,(float,np.floating)):
        if x.is_integer():return str(int(x))
        if abs(x)<.001:return f'{x:.4g}'
        return f'{x:.6f}'.rstrip('0').rstrip('.')
    return str(x).replace('|','&#124;').replace('\n',' ')
# Bind table cells to exact source locators. Dimension columns without a ledger
# entry retain source labels. Only print copies use the display rule.
def pack(data,cols,labels,prefixes=''):
    out=data[cols.split()].copy()
    if prefixes:
        for prefix in prefixes.split():
            loc=tableloc[prefix]
            filters=filtercols[prefix]
            for col in out:
                if col not in printcols[prefix] or not pd.api.types.is_float_dtype(out[col]):continue
                cells=[]
                for row in data[filters+[col]].itertuples(index=False,name=None):
                    key=tuple(map(str,row[:-1]))+(col,)
                    e=loc.get(key)
                    if e is None:cells.append(fmt(row[-1]))
                    else:
                        assert (e['raw_value'] is None and pd.isna(row[-1])) or e['raw_value']==row[-1],(e['id'],row[-1],e['raw_value'])
                        cells.append(e['display_value'])
                out[col]=cells
    out.columns=labels.split('/')
    return out
from collections import defaultdict
tableloc=defaultdict(dict)
filtercols={}
printcols=defaultdict(set)
for e in L.values():
    prefix=e['id'].split('.')[0]
    loc=e['locator']
    if prefix not in 'Geo Time Boot T1 Soft Mode PPC ModelGate Shift Keep Convergence Failure Ladder Cov Pair Risk Est SimGate Pilot'.split() or loc['kind']!='csv':continue
    ids=list(loc['filters'])
    if ids!=filtercols.setdefault(prefix,ids):continue
    printcols[prefix].add(loc['column'])
    tableloc[prefix][tuple(loc['filters'].values())+(loc['column'],)]=e
def write(stem,ext,s):
    path=ROOT/('tables_supp' if stem.startswith('TableS') else 'tables_main')/(stem+'.'+ext)
    if os.getenv('CHECK_STAGE2'):assert path.read_text()==s,path
    else:path.write_text(s)
def table(stem,title,data,sections,foot=''):
    print(stem)
    if isinstance(data,dict):
        assert all('section' not in d for d in data.values())
        data=pd.concat([d.astype(object).assign(section=k) for k,d in data.items()],ignore_index=True)
        data=data[['section']+[k for k in data if k!='section']]
    write(stem,'csv',csvtext(data))
    heading=stem.split('_')[0].replace('Table','Table ')
    parts=[f'# {heading}. {title}']
    for sec,df,note in sections:
        size=20 if len(df)==len(ppc) else 15 if len(df)%15==0 else 24 if len(df)%24==0 else 20 if len(df)%20==0 else 18 if len(df)>30 else 30
        count=math.ceil(len(df)/size)
        for i in range(count):
            a=df.iloc[i*size:(i+1)*size]
            parts.append(f'## {sec}'+(f'  ·  {i+1}/{count}' if count>1 else ''))
            if note:parts.append(note)
            rows=[a.columns,['---:' if pd.api.types.is_numeric_dtype(dtype) else ':---' for dtype in a.dtypes],*a.itertuples(index=False,name=None)]
            parts.append('\n'.join('| '+' | '.join(map(fmt,row))+' |' for row in rows))
    if foot:parts.append(foot)
    write(stem,'md','\n\n'.join(parts)+'\n')
def records(rows):return pd.DataFrame(rows,columns=['Item','Specification'])
def series(data,cols):return data[cols.split()].apply(lambda r:' / '.join(map(fmt,r)),axis=1)
def period(row):
    return {'Longmen':'Middle Jurassic','Jiulongshan':'Jurassic–Cretaceous boundary','Tuchengzi':'Late Jurassic–Early Cretaceous','Denglouku':'Early Cretaceous','Quantou':'Early Cretaceous'}.get(row,'Cretaceous, stage unknown')
def table1():
    a=geo[['sample','md_group','md_formation','depositional_age_ma','lon','lat','n','source_db','source_doi','uid_unique']].copy()
    a.insert(3,'age_context',a.md_formation.map(period))
    a['md_formation']=a.md_formation.replace('—',pd.NA)
    b=a.copy()
    a=pack(a,'sample md_group md_formation age_context depositional_age_ma lon lat n','Sample/Region/Formation/Age context/Tag (Ma)/°E/°N/Grains','Geo')
    w=pd.DataFrame({'Sample':samples})
    for key in axes:
        u=weights[weights.weight==key].sort_values('row')
        for f in ['mean_new','scan_sd_new','grade_new','central_mean','central_q05','central_q95']:b[key+'_'+f]=u[f].to_numpy()
        def cell(t):
            j='T1.'+t.sample+'.'+key+'.'
            sd=show(j+'scan_sd_new')
            ref=f'Central.{t.sample}.{key}.'
            return f'{show(j+"mean_new")} ± {sd} · {t.grade_new}<br>[{show(ref+qlo)}, {show(ref+qhi)}]'
        w[key]=[cell(t) for t in u.itertuples()]
    counts=' / '.join(str(val('Grade.new.all.'+k)) for k in ['hard','soft','very_soft'])
    table('Table1_posterior_weights_stability','Sample context, posterior mixing weights and stability under the specified scan',b,[
        ('A. Localities and age information',a,'Coordinates follow the WGS84 compilation. The numerical age tag is a database attribute. Age context follows the manuscript or formation assignment. NA indicates an unresolved formation.'),
        ('B. Scan summaries and original-sample intervals',w,f'Upper line, mean of fit-specific posterior means ± population scan SD, followed by grade. Lower line, central-fit {nom:.0%} equal-tailed posterior interval on the original grains.')],
        f'Hard, s < {hard:g}. Soft, {hard:g} ≤ s ≤ {very:.2f}. Very soft, s > {very:.2f}. Counts in this order are {counts}. S3 is hard in {val("Grade.new.S3.hard")}/{len(samples)} samples. All grades use unrounded s. Shangyi counts preserve database rows and repeated identifiers. Formation and well assignments for R31370-S12653 remain unresolved.')
def cpu():
    seed=js(E/'r14_r16_implementation_seeding.json')['production_table1_seeding']
    s=lambda k:val('Spec.'+k)
    e=lambda k:val('Engine.'+k)
    p=lambda k:val('Prod.'+k)
    r=lambda k:val('Impl.r14_runtime_numbers.cpu_'+k)
    a=records([
        ('Platform',f"{e('host')} · {e('kernel')} · {e('dtype')} · {p('workers')} single-thread workers"),
        ('Software',f"Python {e('python')}, NumPy {e('numpy')}, SciPy {e('scipy')}, Arrow {e('arrow')}"),
        ('Target','Gaussian centres, moment-matched lognormal widths, symmetric unit Dirichlet weights'),
        ('Proposal',f"Frozen Student t mixture ({s('cpu_t_df')} df), {e('fresh')} fresh proposals, {s('cpu_defensive_pct')}% defensive component, RW step every {s('cpu_RW_period')} iterations"),
        ('Checkpoint',f"{e('chunk')} cells per block, {p('blocks'):,} blocks, tiles up to {s('cpu_tile'):,} points"),
        ('Chains',f"{e('chains')} independent chains, {e('burn_in')} warm-up steps per chain, thinning factor {e('thin')}"),
        ('First / redo',f"{e('steps.0'):,} / {e('steps.1'):,} steps per chain, {s('cpu_first_states'):,} / {s('cpu_retry_states'):,} retained states per fit"),
        ('Resampling',seed['bootstrap_formula']),
        ('Training',seed['proposal_training_formula']),('Chain stream',seed['chain_stream_formula']),
        ('Key encoding',f"Base {e('base')}, first {s('cpu_seed_bits')} SHA-256 bits in big-endian order for training and chains"),
        ('Archived',', '.join(seed['archived_columns'])),
        ('Replay',f"{seed['verified_order_invariance_replay_cells']} cells in changed order, maximum absolute difference {seed['verified_replay_max_abs_diff']:g}")])
    b=records([('Wall time',f"{r('wall_s'):,.2f} s total, {r('worker_wall_s'):,.2f} s sampling and commit, {r('merge_wall_s'):,.2f} s merge and verification"),
        ('CPU time',f"{r('total_core_h'):.2f} core h"),('Peak RSS',f"{r('max_worker_rss_MiB'):g} MiB for one worker, {r('sum_12_workers_rss_GiB'):.3f} GiB summed over worker maxima at potentially different times")])
    c=records([(k[5:],rules['op_'+k[5:]]+' '+fmt(v)) for k,v in rules.items() if k.startswith('gate_')]+[('finite','All diagnostic values finite'),('conditional','Reject if '+rules['conditional'])])
    d=records([('Production positions',f"{p('total'):,} total, {p('retried'):,} redone, {p('recovered'):,} recovered"),
        ('Final outcome',f"{p('passed'):,} passed ({p('pass_rate'):.3%}), {p('unmet')} unmet"),
        ('Passed-only check',f"Maximum absolute mean shift {val('Summary.prod_max_keep_shift'):.6f}, {val('Summary.grade_flips_prod')} grade changes"),
        ('Additional calculations',f"{val('Suite.scientific_gate_summary.isir_gate_unmet'):,} unmet in {val('Suite.scientific_gate_summary.isir_fits_total'):,} i-SIR fits. Integrity checks cover {val('Suite.compute_verification.verified_total_rows'):,} rows including external samplers.")])
    times=timing.copy()
    times['short_steps']=np.where(times.sampler=='isir_rw',e('steps.0'),val('Bench.stretch_steps_short'))
    times['long_steps']=np.where(times.sampler=='isir_rw',e('steps.1'),val('Bench.stretch_steps_full'))
    timeprint=pack(times,'sampler n_runs short_steps long_steps mean_wall_5k_or_first_s median_wall_5k_or_first_s mean_wall_full_s median_wall_full_s','Sampler/Runs/First steps/Long steps/First mean/First median/Full mean/Full median','Time')
    timeprint['Sampler']=timeprint.Sampler.replace({'isir_rw':'i-SIR+RW','pytorch_stretch_cpu':'PyTorch stretch'})
    timenote='Single-core wall times in seconds on the same benchmark node. For i-SIR+RW the long budget applies only on redo. Full times include any required redo. Run times do not establish speed at matched precision.'
    print_a=a.copy()
    prefix=int(re.search(r'hexdigest\(\)\[:(\d+)\]',seed['bootstrap_formula'])[1])
    print_a.loc[print_a.Item=='Resampling','Specification']=f"Use the first {prefix} hex digits of SHA-1(full_name:b) as the NumPy seed. Draw the observed grain count with replacement."
    for item,field in [('Training','proposal_training_formula'),('Chain stream','chain_stream_formula')]:
        key=re.search(r'json.dumps\((\[.*?\]), separators',seed[field])[1]
        print_a.loc[print_a.Item==item,'Specification']='Compact UTF-8 JSON '+key
    table('Table2_cpu_isir_implementation','CPU i-SIR+RW implementation, cost and diagnostic criteria',{'implementation':a,'production':b,'benchmark':times,'gate':c,'outcome':d},[
        ('A. Model, fitting and random streams',print_a,f'b indexes resamples, i and j index the shape grid, and r indexes chains from zero to {e("chains")-1}. The CSV gives the exact seed formulas.'),
        ('B. Production resources',b,'Times are independently rounded.'),('B. Single-core benchmark',timeprint,timenote),
        ('C. Per-fit gate',c,'All conditions must hold. Names match the production kernel.'),
        ('C. Fit accounting',d,'Each position contributes its final attempt once. The primary analysis retains all computable final fits.')])
    return times,timeprint,timenote
def table3():
    d=main.copy()
    a=pack(d,'scenario spectrum n k truth valid','ID/Model/n/Axis/Truth/N')
    a.Axis='S'+a.Axis.astype(str)
    for method,label in [('central','Central'),('boot','Boot'),('pooled','Pooled')]:
        prefixes=[f'Cov.{q.scenario}.{q.k}.all.{method}.' for q in d.itertuples()]
        a[label]=[show(k+'coverage')+' / '+show(k+'mean_width') for k in prefixes]
    a['Wilson']=d.verdict.map({'above_band':'Above','below_band':'Below','inconclusive':'Unclear','within_band':'Within'})
    a['h/N']=[f'{r.hard}/{r.valid}' for r in d.itertuples()]
    a['f/h']=[riskphrase(r) if r.hard else 'NA' for r in d.itertuples()]
    a['U']=[pct(r.upper95) if r.hard else 'NA' for r in d.itertuples()]
    a['Risk']=d.decision.map({'small_h':'Small h','supported':'Supported','not_supported':'Unsupported','missing':'NA'})
    assert not a.isna().any().any()
    note=f'All fits retained. Each method gives coverage / mean width. n counts grains and N counts valid replicates. Wilson class refers to pooled coverage against [{low}, {high}]. h counts hard grades and f counts those with absolute error > {delta}. U is the one-sided {confidence} Clopper–Pearson upper limit. Support requires h ≥ {minh} and U ≤ {val("Rule.cp_le"):.2f}.'
    sections=[(g+' · '+label,a[a.Model==g],note) for g,label in [('G0','Matched sources'),('G1','Joint misspecification')]]
    table('Table3_sim_coverage_false_hard','Known-truth coverage, interval width and conditional errors among hard grades',d.rename(columns={k:'pooled_'+k for k in ['valid','hits','coverage','mean_width','verdict','wilson_lo','wilson_hi','mcse','truth_below','truth_above']}),sections,
          f'Of {len(d)} pooled Wilson intervals, {int(((d.wilson_lo>=low)&(d.wilson_hi<=high)).sum())} were within the band, {int((d.wilson_lo>high).sum())} above and {int((d.wilson_hi<low).sum())} below. The remaining {int((d.verdict=="inconclusive").sum())} were inconclusive. At true S3 = {target.truth.min():g} under G1, conditional error rates at n = {" and ".join(map(str,target.n))} were {riskline}, respectively. Every such error placed the entire {nom:.0%} pooled interval above truth. Interval exclusion was assessed separately from the grading error.')
def stability():
    b=read(X/'bootstrap_summary.csv','version b scope')
    t=tab['sample weight mean_old scan_sd_old grade_old mean_new scan_sd_new grade_new changed'.split()]
    b1=pack(b,'version scope b n q25 median q75','Version/Subset/b/Pairs/Q1/Median/Q3','Boot')
    cutoff=float(re.search(r's100>([.\d]+), linear',frozen('code/prepare_freeze.py').read_text())[1])
    b1.Subset=b1.Subset.replace('above002',f's({N}) > {cutoff:g}')
    a=pack(t,'sample weight mean_old scan_sd_old grade_old mean_new scan_sd_new grade_new changed','Sample/Axis/Old mean/Old SD/Old grade/New mean/New SD/New grade/Changed','T1')
    table('TableS1_bootstrap_stability_version_check','Central-grid resampling stability and cross-version comparison',{'prefix':b,'version':t},[
        ('A. Ordered prefixes',b1,f'Sample SD of the first b posterior means divided by the sample SD of all {N} at the central shape setting (ddof = 1). The subset uses the full-prefix SD, independently of grade.'),
        ('B. Full scan by weight',a,'SD is the population SD of fitted means across the full scan. Old estimates document the submitted analysis.')],
        f'The {val("T1.changes")} changes involve S1 and S2 of 05FW008. Versions differ in both width prior and computation.')
    direct=summary('mr11')
    rows=[]
    for (s,alpha),g in checks[checks.alpha!='indep'].groupby(['sample','alpha'],sort=False):
        x=direct.set_index('sample').loc[s]
        tag='a'+alpha.replace('.','p')
        row=dict(sample=s,alpha=float(alpha),d=x['orig_'+tag+'_d'],width=x['orig_'+tag+'_d_ci90_width'],floor=x['pseudocount_floor_'+tag],sd_d=x['boot100_'+tag+'_sd_d'])
        for t0 in g.itertuples():
            k=t0.weight
            row[k]=x[f'orig_{tag}_w_{k}']
            for c in ['sd','grade','delta_mean','flip']:row[k+'_'+c]=getattr(t0,c)
            assert grade(t0.sd)==t0.grade
            if alpha!='1.0':close(t0.delta_mean,x['boot100_'+tag+'_minus_a1_dW'+k[-1]],5.01e-7)
        rows.append(row)
    u=pd.DataFrame(rows)
    orig=pack(u,'sample alpha floor S1 S2 S3 d width sd_d','Sample/α/Floor/S1/S2/S3/d/Width/SD(d)')
    for k in axes+['d','width','floor','sd_d']:
        def display_dir(row):
            tag='a'+str(row.alpha).replace('.','p')
            cname={'width':'orig_'+tag+'_d_ci90_width','floor':'pseudocount_floor_'+tag,'sd_d':'boot100_'+tag+'_sd_d','d':'orig_'+tag+'_d'}.get(k,'orig_'+tag+'_w_'+k)
            key='Dir.'+row.sample+'.'+cname
            assert getattr(row,k)==val(key)
            return show(key)
        orig[{'width':'Width','floor':'Floor','sd_d':'SD(d)'}.get(k,k)]=[display_dir(row) for row in u.itertuples()]
    boot=pack(u,'sample alpha','Sample/α')
    for k in axes:
        boot[k+' · Δ / SD / grade']=[f'{fmt(d)} / {fmt(sd)} / {g}'+(' *' if change else '') for d,sd,g,change in u[[k+'_'+c for c in ['delta_mean','sd','grade','flip']]].values]
    table('TableS2_weight_prior_perturbation','Symmetric Dirichlet perturbations at fixed central shape settings',u,[
        ('A. Original-sample weights and contrast',orig,f'Width is the original {nom:.0%} interval width for d = (w₁ − w₂)/√2. SD(d) is the sample SD across {N} resamples. Floor denotes the pseudocount floor.'),
        ('B. Paired resamples',boot,f'Δ is the mean paired weight shift from α = 1 across {N} resamples. SD uses ddof = 1. An asterisk marks a grade change from the central reference.')],
        f'The largest absolute mean shift was {val("Summary.central_dir_max"):.6f} for 05FW007. The near-boundary solution for 05FW008 is sensitive to the pseudocount floor. SL0929 changes grade on S1 at the lower α and S2 at the higher α. The module retained {val("Suite.modules.mr11.gate_unmet")} unmet fits among {val("Suite.modules.mr11.total_fits"):,}.')


def sampler(times,timeprint,timenote):
    q=quant.copy()
    for i,r in q.iterrows():
        g=seeds if r.regime=='all' else seeds[seeds.regime==r.regime]
        for j,p0 in zip(['median','p90','p95','maximum'],[.5,.9,.95,1]):
            close(r[j],g[r.pair+'_wasserstein1_d'].quantile(p0))
            q.loc[i,'signed_'+j]=g[r.pair+'_signed_dd'].quantile(p0)
    a=pack(q,'regime pair n conditions above005 median p90 p95 maximum','Shape/Pair/N/Cases/Above/Median/P90/P95/Max','Soft')
    b=pack(q,'regime pair n signed_median signed_p90 signed_p95 signed_maximum','Shape/Pair/N/Median/P90/P95/Max')
    for df in (a,b):df['Pair']=df.Pair.str.replace('_vs_',' − ').str.replace('isir','I').str.replace('emcee','E').str.replace('pt','P')
    modes=read(X/'laplace_check.csv','condition rank').drop(columns='repeated_score')
    highset=seeds[seeds.filter(regex='_wasserstein1_d$').max(axis=1)>delta]
    assert len(highset)==val('Summary.paired_high_seed_groups') and set(highset.cond_id)==set(modes.condition)
    modes['gap_from_top']=modes.groupby('condition').laplace_logZ.transform('first')-modes.laplace_logZ
    for key in [x for x in L if x.startswith('Mode.') and x.endswith('.gap')]:
        close(modes[(modes.condition==key.split('.')[1])&(modes['rank']==2)].gap_from_top.item(),val(key))
    m=pack(modes,'condition rank anchors d mu_S1 mu_S2 mu_S3 laplace_logZ gap_from_top','Condition/Rank/Starts/d/μ₁/μ₂/μ₃/log Z/Gap','Mode')
    m['Gap']=m.Gap.map(lambda x:f'{x:.3f}')
    spec=lambda k:val('Spec.gpu_'+k)
    old=records([('Production',f"Batch size {spec('batch'):,}, {spec('batches')} batches. Default validation batch {spec('validation_batch')} with masking."),
        ('Stretch move',f"{spec('walkers')} walkers × {spec('steps'):,} steps, burn-in {spec('burn'):,}, stride {spec('thin')}, {spec('retained'):,} draws per fit"),
        ('Precision','float64 calculations, weight draws stored in float32 then converted to float64'),
        ('Memory',f"{val('GPU.tensors'):,} B minimum for the two coexisting weight tensors. No CUDA peak log survives."),
        ('Elapsed time',f"{val('Impl.r14_runtime_numbers.gpu_wall_s'):,} s for historical production"),
        ('Random streams',f"Resampling by sample and bootstrap index. Batch seed {spec('batch_seed')} for MCMC. Slot and batch size affect streams, which differ from emcee."),
        ('Validation',f"Historical value {spec('validation_reported'):.3f} lacks an independent run log. Settings describe code defaults only.")])
    for panel in (a,b):panel['Shape']=panel['Shape'].str.replace('_',' ')
    note='I, i-SIR+RW. P, PyTorch stretch on CPU. E, emcee. Each row pairs a condition and seed index across samplers. N counts pairs within each stratum.'
    table('TableS3_soft_axis_samplers_local_modes_legacy_gpu','Sampler differences on the soft contrast, candidate modes and historical implementation',
        {'summary':q,'timing':times,'modes':modes,'historical':old},[
        ('A. Wasserstein distance on d',a,note+f' Above counts distances exceeding {delta:g} for description only.'),
        ('A. Signed mean differences on d',b,note+' Subtraction follows the displayed order.'),
        ('A. Single-core timings',timeprint,timenote),('B. Candidate local modes',m,'Centres are in Ma. Gaps in nats subtract each curvature-corrected log Z from rank zero within the condition. These are local approximations. No second curvature correction is applied.'),
        ('C. Historical GPU calculation',old,'The historical width prior was a positive truncated normal. The current cross-sampler comparison uses the revised model.')])
def models_table():
    p=ppc.drop(columns='row').copy()
    p['baseline_reused']=p.model=='M0'
    p.loc[p.baseline_reused,'boot_unmet']=np.nan
    a=pack(p,'sample model ppc_ks_obs ppc_sim95_halfwidth ppc_kuiper_obs ppc_wasserstein1_Ma ppc_in_sim95_band orig_w_S1 orig_w_S2 orig_w_S3 orig_w_J','Sample/Model/KS/Band/Kuiper/W₁ (Ma)/Inside/S1/S2/S3/J','PPC')
    a.Inside=a.Inside.map({0:'No',1:'Yes'})
    b=pack(p,'sample model boot100_dW3_craton_vs_M0 boot100_w_J_mean boot100_max_abs_dW_vs_M0 boot100_max_abs_dW_J_half_vs_M0 boot100_max_abs_dW_J_to_arc_vs_M0 boot100_max_abs_dW_J_to_base_vs_M0','Sample/Model/ΔS3/J/Separate/Split/J to S1/J to S2','PPC')
    alloc=pack(p[p.model=='M3'],'sample orig_w_S1_J_half_split orig_w_S2_J_half_split orig_w_S1_J_to_arc orig_w_S2 orig_w_S1 orig_w_S2_J_to_base','Sample/Split S1/Split S2/To S1 · S1/To S1 · S2/To S2 · S1/To S2 · S2','PPC')
    c=pack(p,'sample model orig_unmet boot_unmet n_boot unmet n_total','Sample/Model/Original unmet/Resample unmet/New resamples/Total unmet/New fits')
    assert (p.orig_unmet==1-p.orig_passed).all()
    assert p[p.model=='M3'].unmet.sum()==val('Suite.modules.mr21.by_model_gate.M3.gate_unmet')
    table('TableS4_ppc_alt_sources_gates','Predictive discrepancies, alternative spectra and fit diagnostics',p,[
        ('A. Original samples',a,f'Band is the simultaneous {ppc_level} half-width. Inside uses the KS check. W₁ is the first Wasserstein distance. J is structurally absent outside M3.'),
        ('B. Mean changes from the M0 reference',b,f'Each alternative uses {N} paired resamples. J is its mean weight. The last four columns give the maximum absolute mean change over S1–S3 under each assignment. NA denotes the reused baseline.'),
        ('B. Allocation of J in original M3 fits',alloc,'Each pair gives the resulting S1 and S2 weights. S3 is unchanged.'),
        ('C. Diagnostic outcomes',c,'One new original fit per row. M0 uses archived central-grid resamples and contributes no new resampling gate decisions.')])
def shift():
    d=summary('mr22_indep').set_index('sample').loc[samples].reset_index()
    a=pack(d,'sample coupled_11x11_prior_share_pct indep_5x5_prior_share_pct inward_109Ma_dW1_mean inward_109Ma_dW2_mean inward_109Ma_dW3_mean inward_109Ma_dd_mean inward_109Ma_dd_mcse inward_interaction_dd_mean','Sample/Coupled %/Independent %/ΔS1/ΔS2/ΔS3/Δd/MCSE/Interaction','Shift')
    b=pd.DataFrame({'Sample':samples})
    for k in axes:
        c=checks[(checks.alpha=='indep')&(checks.weight==k)].set_index('sample').loc[samples]
        t=weights[weights.weight==k].set_index('sample').loc[samples]
        close(d['indep_'+k+'_sd'],c.sd,5.01e-7)
        d['indep_'+k+'_sd']=c.sd.to_numpy()
        d['coupled_'+k+'_sd']=t.scan_sd_new.to_numpy()
        d['coupled_'+k+'_grade']=t.grade_new.to_numpy()
        d[k+'_flip']=c.flip.to_numpy()
        b[k+' · coupled → independent']=[f'{fmt(x)} {y} → {fmt(z)} {v}'+(' *' if y!=v else '') for x,y,z,v in zip(t.scan_sd_new,t.grade_new,c.sd,c.grade)]
    gap=summary('mr22_response','sample u1_shift u2_shift').prior_gap_Ma.min()
    table('TableS5_shift_and_coupled_grid_grades','Independent peak shifts and the coupled shape scan',d,[
        ('A. Shape share of between-fit variance and inward shifts',a,f'The inward corner has a reference separation of {gap:g} Ma. Shifts are relative to the centre. MCSE refers to Δd. Interaction is the joint shift in d less the two separate shifts.'),
        ('B. Population scan SD and grade',b,'An asterisk identifies a change. The independent design moves the first two centres only and reuses the production central resamples.')],
        '05FW007 is the only flagged inward response. The two designs differ in range and dimensionality.')
def convergence():
    s=merge(read(E/'r23_sample_convergence_15.csv','sample'),read(T/'sensitivity.csv','sample'),'sample')
    fail=read(E/'r23_unmet_142_and_s12652_9cells.csv','sample bootstrap_idx i_grid j_grid')
    assert len(fail)==val('Prod.unmet')==s.unmet_fits.sum()
    fail['focus']=fail['sample']=='R31370-S12652'
    a=pack(s,'sample total_fits retried_fits recovered unmet_fits passed_fits S1_delta S2_delta S3_delta','Sample/Fits/Redone/Recovered/Unmet/Passed/ΔS1/ΔS2/ΔS3','Keep')
    b=pack(fail,'sample bootstrap_idx i_grid j_grid first_failure failure rhat bulk tail','Sample/b/i/j/First failure/Final failure/R̂/Bulk/Tail','Failure')
    b['Sample']=b.Sample.where(~fail.focus,'**'+b.Sample+'**')
    c=pack(fail,'sample bootstrap_idx i_grid j_grid seed_range sd start_gap is_ess min_chain_is_ess max_chain_share weight_gap mass_gap','Sample/b/i/j/Range/SD/Start/IS ESS/Min ESS/Share/Weights/Mass','Failure')
    f=pack(fail,'sample bootstrap_idx i_grid j_grid psq_w_S1 psq_w_S2 psq_w_S3 psq_max_abs_err','Sample/b/i/j/PSQ S1/PSQ S2/PSQ S3/Max gap','Failure')
    d=pack(ladder,'cell_id ladder_steps n_independent_runs max_4run_w_range max_split_rhat min_bulk_ess min_tail_ess runs_gate_unmet unmet_reasons','Cell/Steps/Runs/Range/R̂/Bulk/Tail/Unmet/Reasons','Ladder')
    e=pack(ladder,'cell_id ladder_steps range_le_0p005_pass rhat_lt_1p002_pass max_diff_vs_psq psq_le_0p003_status','Cell/Steps/Range pass/R̂ pass/Max PSQ gap/PSQ','Ladder')
    note='The position key comprises sample, resample b and shape indices i and j. Multiple reasons may apply to one fit.'
    table('TableS6_nonpassing_longchain_quadrature','Nonpassing production positions, independent chains and quadrature checks',{'sample':s,'unmet':fail,'ladder':ladder},[
        ('A. Production outcomes',a,f'Δ is the passed-only mean minus the all-fit mean. Grade changes across all weights total {val("Summary.grade_flips_prod")}.'),
        ('B. Gate failures and effective sample sizes',b,note+f' Bold identifies the {fail.focus.sum()} focus positions.'),
        ('B. Additional final diagnostics',c,note+' Min ESS and Share refer to the least chain ESS and largest chain share.'),
        ('B. One-dimensional quadrature',f,note+' NA indicates unavailable quadrature.'),
        ('C. Independent runs with automatic redo disabled',d,'Range is the maximum across weights. R̂ is the largest split statistic. Bulk and tail are minimum effective sample sizes.'),
        ('C. Range, split statistic and quadrature',e,f'Pass flags require range ≤ {val("LongRule.ladder_range_le")} and R̂ < {val("LongRule.ladder_rhat_lt")}, respectively. PSQ requires a maximum difference ≤ {val("LongRule.psq_le")}. Unchecked comparisons are unresolved.')])


def simulations():
    paired=read(S/'paired_methods.csv','scenario k grid keep method1 method2')
    a=pack(cov,'scenario spectrum n k truth keep method planned valid hits coverage mcse','ID/Model/n/k/Truth/Set/Method/Plan/N/Hits/Coverage/MCSE','Cov')
    b=pack(cov,'scenario k keep method valid wilson_lo wilson_hi truth_below truth_above mean_width verdict','ID/k/Set/Method/N/Lower/Upper/Below/Above/Width/Decision','Cov')
    c=pack(paired,'scenario k keep method1 method2 pairs only_first only_second delta_coverage mcse_paired delta_width','ID/k/Set/First/Second/Pairs/First only/Second only/Δ coverage/MCSE/Δ width','Pair')
    table('TableS7_full_sim_coverage_width_paired_diff','Coverage, width and paired differences for all formal scenarios',{'coverage':cov,'paired':paired},[
        ('A. Hit counts and Monte Carlo uncertainty',a,f'ID identifies the scenario, k the weight, n the grain count and N the valid denominator. All methods use nominal {nom:.0%} intervals.'),
        ('A. Wilson limits and interval width',b,f'Wilson limits are two-sided {confidence}. Below and above count truths below and above the interval. Width is the mean in weight units. Pooled decisions use [{low}, {high}].'),
        ('B. Matched replicates',c,'Differences are first minus second on common valid replicates. MCSE refers to the paired coverage difference. A missing central fit contributes no pair.')])
    est=read(S/'estimation.csv','scenario k grid keep grade')
    gates=read(X/'sim_gates.csv','scope kind')
    pilot=read(H/'bridge_audit.csv','scenario k keep')
    assert pilot.passed_legacy.sum()==val('Bridge.legacy_passed') and pilot.passed_strict.sum()==val('Bridge.strict_passed')
    a=pack(risk,'scenario k keep delta valid hard false_hard hard_rate joint conditional upper95 decision','ID/k/Set/δ/N/h/f/h ÷ N/f ÷ N/f ÷ h/U/Decision','Risk')
    a['f ÷ h']=[pct(t.conditional) if t.hard else 'NA' for t in risk.itertuples()]
    a.U=[pct(t.upper95) if t.hard else 'NA' for t in risk.itertuples()]
    b=pack(est,'scenario k keep grade valid count bias mae rmse mean_excluded_mass','ID/k/Set/Grade/N/Count/Bias/MAE/RMSE/Excluded mass','Est')
    c=pack(gates,'scope kind fits retries recovered unmet passed pass_rate','Group/Type/Fits/Redone/Recovered/Unmet/Passed/Pass rate','SimGate')
    d=pack(claims,'scenario k pooled_main pooled_subset pooled risk_main risk_subset risk','ID/k/Coverage all/Passed/Final/Risk all/Passed/Final')
    e=pack(pilot,'scenario k keep pairs central_denominator expected_both_missing one_sided_missing value_mismatch unexpected_both_missing boot_equal passed_legacy passed_strict','ID/k/Set/Pairs/Central/Both NA/One NA/Unequal/Unexplained/Boot equal/Original/Revised')
    f=pack(pilot,'scenario k keep pairs max_abs_d_mean max_abs_d_sd max_abs_d_pool_lo max_abs_d_pool_hi max_abs_d_pool_width flips false_hard_changes coverage_changes','ID/k/Set/Pairs/Mean/SD/Lower/Upper/Width/Grades/Events/Hits','Pilot')
    audit=pd.DataFrame([(k,val(k)) for k in L if k.startswith(('Bridge.','Parity.','Sense.'))],columns=['metric','value'])
    table('TableS8_multitolerance_selection_pilot_bridge','Error tolerances, selection sensitivity and the pilot grid comparison',
        {'risk':risk,'estimation':est,'gates':gates,'claims':claims,'pilot':pilot,'audit':audit},[
        ('A. Risk by tolerance',a,f'N is the valid count, h counts hard grades and f counts hard errors beyond δ. U is the one-sided {confidence} upper limit for f/h. Only δ = {delta} uses the primary decision rule. Small h denotes 0 < h < {minh}. Missing denotes h = 0.'),
        ('A. Estimation by grade',b,'Bias is mean estimate minus truth. Metrics use the grade count. Excluded mass is the mean removed design weight. NA marks an empty group.'),
        ('B. Fit accounting',c,'Weighted denotes scan positions, central the original sample. Scope totals include both. Redo replaces the first attempt.'),
        ('B. Coverage and risk decisions',d,f'All and passed are paired by replicate. Among {val("Sense.n"):,} pairs, {val("Sense.flips")} grades, {val("Sense.false_changes")} hard-error events and {val("Sense.pool_changes")} pooled hits changed. All {val("Sense.same_claims")} final cell decisions agree.'),
        ('C. Pilot controls and gate history',e,f'The initial gate passed {val("Bridge.legacy_passed")}/{len(pilot)} groups. After the pilot and before formal sampling, the clarified check passed {val("Bridge.strict_passed")}/{len(pilot)}. Both NA counts verified paired absences, excluded from the central denominator.'),
        ('C. Pilot differences',f,'Full and weighted grids. Mean, SD and pooled endpoints and width are maximum absolute differences. The last columns count changes in grade, false-hard event and pooled hit.')],
        f'The implementation change reduced copying. Numerical fields and histograms matched bit for bit in {val("Parity.compared"):,} pilot block pairs, excluding process and timing metadata. The subsequent gate clarification allowed {val("Bridge.expected_both_missing")} paired central absences only for passed fits after a failed common redo, with identical all-fit controls and nonempty within-group comparisons. No missing observation was imputed. Pilot data were excluded from formal inference. The comparison addresses approximation in this design alone.')
def build():
    table1()
    timing_args=cpu()
    table3()
    stability()
    sampler(*timing_args)
    models_table()
    shift()
    convergence()
    simulations()
if __name__=='__main__':build()
