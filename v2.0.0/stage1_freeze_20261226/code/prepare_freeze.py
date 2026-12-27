"""Read-only reconstruction. Outputs are deterministic intermediate tables under inputs."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import ast, csv, re, json, hashlib, zlib, math
from functools import lru_cache
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore",message="The .float_precision. argument is deprecated.*")
import pyarrow.parquet as pq
from scipy.stats import beta
W=Path(__file__).resolve().parents[1]
X=W/'inputs'
P=W.parent
T=P/'table1_compare_20261225'
R=P/'remaining_compute_20261226'
M=R/'results/summary'
E=R/'extract'
S=P/'sim_validation/formal_results_20261226/summary'
H=P/'sim_validation/bridge_audit_20261226'
A=P/'external/manuscript'
B=P/'external/dz-bayes-uq'
G=B.parent/'dz-global-db/data/curated/ne_china_k1_real.csv'
O=B/'data/grains_bayes_gpu.parquet'
N=P/'prod_sampler/results/full_paperE1/merged.parquet'
TB=T/'table1_reproduction_45.csv'
F=A/'FigY_nmf_comparison_data.csv'
U=B/'data/results'/F.name
PDF=A/'submission_package/figures/Fig6_nmf_comparison.pdf'
PAPER=A/'08_manuscript_full.md'
REVIEW=P/'external/review/review_context.txt'
MR=lambda i:R/f'results/mr{i}/mr{i}_merged.parquet'
K=['S1','S2','S3']
FOCUS=['SL0932','05FW007','R31370-S12652']
sources={};expected={};lineage={}
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest(p):
    tab={}
    for line in p.read_text().splitlines():
        if re.match('^[a-f0-9]{64}  ',line):
            k=(p.parent/line[66:]).resolve()
            assert k not in tab or tab[k]==line[:64]
            tab[k]=line[:64]
    return tab
def src(p):
    if p not in sources:
        h=sha(p)
        if p in expected:assert expected[p]==h,('SHA mismatch',p)
        sources[p]=dict(path=p.relative_to(P).as_posix(),sha256=h,verification='manifest' if p in expected else 'generated' if p in lineage else 'hashed')
        if p in lineage:sources[p].update(lineage[p])
    return p
def check_inputs():
    stage=manifest(W/'inputs_sha256_before.txt')
    for p in [W/'inputs_sha256_before.txt',T/'inputs_sha256_before.txt',T/'SHA256SUMS_table1_astra.txt',R/'results/RESULTS_SHA256SUMS.txt',E/'EXTRACT_SHA256SUMS.txt',S.parent/'SHA256SUMS_inputs.txt']:
        for k,h in manifest(p).items():
            if k in expected:assert expected[k]==h,(k,p)
            expected[k]=h
        src(p)
    assert manifest(T/'inputs_sha256_before.txt')[N]==stage[N]==sha(N)
    assert manifest(T/'inputs_sha256_before.txt')[O]==stage[O]==sha(O)
    for p in stage: assert sha(p)==stage[p],p
    for p in [PAPER,REVIEW,PDF,F,U,A/'FigY_nmf_comparison.py',A/'fig_bayes_vs_firstpaper.py',A/'figures/FigY_bayes_vs_nmf.pdf',A/'FigY_nmf_comparison.pdf',B/'figures_rendered/FigY_nmf_comparison.pdf',B/'figures/FigY_nmf_comparison.py',B/'code/run_scan_gpu.py',B/'code/bayes_gpu.py',B/'code/validate_gpu.py',B/'MANIFEST.md',A/'_corestub/dz_unmixing_experiment.py',A/'sigma_err_scan.py',B/'figures/m3_mu_sigma_posterior_figure.py',A/'submission_package/figures/Fig1_sample_locations.pdf',B/'figures_rendered/Fig1_sample_locations.pdf',H/'DEVIATION_20261225.md',H/'DEVIATION_20261226_bridge_gate.md',T/'compare_audit.py',R/'code/merge_results.py',R/'code/run_mr21.py',P/'prod_sampler/code/kernel_v2.py',P/'prod_sampler/code/launch.py',P/'sim_validation/protocol_sim_validation.md',P/'sim_validation/code/engine.py',P/'sim_validation/code/summarize.py',G,N,O,TB,MR(11),MR(21),MR(22)]:
        src(p)
    assert all(p in expected for p in (MR(11),MR(21),MR(22)))
    return len(stage)
def read(p):return pd.read_csv(src(p),float_precision='round_trip',keep_default_na=False)
def save(name,data,parents,recipe):
    p=X/name
    lineage[p]=dict(upstream=[src(q).relative_to(P).as_posix() for q in parents],recipe=recipe)
    if p.suffix=='.json': out=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    else:out=pd.DataFrame(data).to_csv(index=False,lineterminator='\n')
    if p.exists() and p.read_text()==out:pass
    else:p.write_text(out)
    return src(p)
def grade(v):return 'hard' if v<.03 else 'very soft' if v>.10 else 'soft'
def const(p,name):
    return next(ast.literal_eval(node.value) for node in ast.parse(src(p).read_text()).body if isinstance(node,ast.Assign) and any(getattr(z,'id','')==name for z in node.targets))
def config():
    meta=json.loads(pq.read_metadata(N).metadata[b'paper_e_isir'])
    pc=P/'prod_sampler/code'
    for f in ['kernel_v2.py','launch.py','model.py']:
        assert sha(src(pc/f))==meta['code'][f]
    save('production_meta.json',meta,[N],'Arrow footer key paper_e_isir, parsed as UTF-8 JSON')
    eng=P/'sim_validation/code/engine.py'
    sm=eng.with_name('summarize.py')
    ref=B/'figures/m3_mu_sigma_posterior_figure.py'
    c={k:const(eng,k) for k in ('Q','G0','G1','H','L','BASE')}
    c.update({k:const(ref,k) for k in ('REF_MU','REF_SIG')})
    def pick(p,pat):
        m=re.search(pat,p.read_text());assert m,pat
        return float(m[1])
    c.update(hard_lt=pick(eng,r"if s<([.\d]+)"),very_soft_gt=pick(eng,r"if s>([.\d]+)"),
             wilson_lower=pick(sm,r'if lo>=([\d.]+)'),wilson_upper=pick(sm,r'and hi<=([\d.]+)'),
             min_h=int(pick(sm,r'if h<(\d+)')),cp_le=pick(sm,r'if bound<=([.\d]+)'),
             delta_main=pick(P/'sim_validation/protocol_sim_validation.md',r'δ=([.\d]+)'),
             bandwidth=const(A/'sigma_err_scan.py','BW_DEFAULT'))
    c['nominal']=pick(eng.parent.parent/'protocol_sim_validation.md',r'等尾 (\d+)%')/100
    for line in (pc/'kernel_v2.py').read_text().splitlines():
        for k,op,v in re.findall(r"(\w+)=d\['\w+'\]([<>]=?)([.\d]+)",line):
            c['gate_'+k]=float(v);c['op_'+k]=op
    c['conditional']=re.search(r'conditional=not \(([^)]+)\)',(pc/'kernel_v2.py').read_text())[1]
    c['G0']=list(c['G0'])
    save('rules.json',c,[eng,sm,eng.parent.parent/'protocol_sim_validation.md',ref,A/'sigma_err_scan.py',pc/'kernel_v2.py'],'config(): literal assignments and regex extraction of operators and constants, no report values')
    return meta,c
def ages_and_geo(t,meta):
    g=read(G); out=[];inputs=[G,TB,PAPER,N];arrs={}
    for row in t[t.weight=='S3'].itertuples():
        s=row.sample;name=row.sample_name;z=g[g.sample_id==s];b=z.best_age.to_numpy(float)
        path=B/'data/realdata_k1_samples'/f'{name}.csv';inputs.append(src(path))
        a=pd.read_csv(path,comment='#',float_precision='round_trip').age_Ma.to_numpy('<f8')
        h=hashlib.sha256(a.tobytes()).hexdigest()
        assert h==meta['ages'][name] and len(z)==len(a)==row.n_zircons,(s,h,meta['ages'][name])
        assert np.allclose(a,b,rtol=0,atol=.000501),s
        assert all(z[k].nunique()==1 for k in ['basin','formation','depositional_age_ma','source_db','source_doi','lat','lon'])
        md=[v.strip() for v in PAPER.read_text().splitlines()[row.md_line-1].strip('|').split('|')]
        assert md[0]==s and int(md[5])==len(a)
        arrs[s]=a
        out.append(dict(sample=s,**{k:z.iloc[0][k] for k in ['basin','formation','depositional_age_ma','source_db','source_doi','lat','lon']},
           md_group=md[1],md_formation=md[2],uid_example=z.grain_uid.iloc[0],uid_unique=z.grain_uid.nunique(),disc_flag=int(z.qc_flags.str.contains('recomputed_disc_gt10').sum()),n=len(z),age_sha256=h,age_max_delta=max(abs(a-b)),age_min=a.min(),age_max=a.max(),n_gt2500=int((a>2500).sum()),s3=row.mean_new,s3_le_010=int(row.mean_new<=.10)))
    save('sample_check.csv',out,inputs,'ages_and_geo: unique metadata by sample_id, preserve CSV order and multiplicity; compare <f8 age_Ma bytes to production footer ages; MD line from table1_reproduction_45')
    return arrs
def nmf(a,c):
    # Independent transcription of documented numpy mirror (sigma_err_scan.py 124-159).
    grid=np.arange(50.,2500.1,5.)
    h=np.exp(-.5*((grid[None,:]-np.array(list(c['REF_MU'].values()))[:,None])/np.array(list(c['REF_SIG'].values()))[:,None])**2)
    h/=np.trapezoid(h,grid,axis=1)[:,None]
    bw=c['bandwidth'];u=(grid[:,None]-a[None,:])/bw
    x=(np.exp(-.5*u*u)/math.sqrt(2*math.pi)).sum(1)/(len(a)*bw)
    x=(x/np.trapezoid(x,grid))[None,:]
    w=np.random.default_rng(0).uniform(.1,1.,(1,3));eps=1e-10;prev=np.inf
    for it in range(500):
        w=w*((x/(w@h+eps))@h.T)/(h.sum(1)[None,:]+eps)
        if it%25==0:
            wh=w@h+eps
            loss=np.sum(x*np.log((x+eps)/wh)-x+wh)
            if abs(prev-loss)<1e-7*max(1.,abs(prev)):break
            prev=loss
    return (w/w.sum())[0]
def compare(t,arrs,c,old,new):
    assert sha(PDF)==sha(A/'FigY_nmf_comparison.pdf')==sha(B/'figures_rendered/FigY_nmf_comparison.pdf')
    z=zlib.decompress(PDF.read_bytes().split(b'stream\n',1)[1]).decode('latin1')
    ox,oy,w,h=map(float,re.search(r'([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n',z).groups())
    assert w==h
    xy={}
    for j,k in enumerate(K):
        vals=np.array(re.findall(r'1 0 0 1 ([-.\d]+) ([-.\d]+) cm /M'+str(j)+r' Do',z),float)
        assert vals.shape==(4,2)
        xy[k]=(vals.cumsum(axis=0)-[ox,oy])*1.06/w-.03
    a=read(F);b=read(U);samples=a['sample'].drop_duplicates().tolist()
    assert len(samples)==4 and len(a)==len(b)==12 and samples==list(arrs)[:4]
    data=[];deps=[F,U,PDF,TB,O,N,A/'sigma_err_scan.py',A/'_corestub/dz_unmixing_experiment.py',X/'rules.json',X/'sample_check.csv']
    for i,s in enumerate(samples):
        v=nmf(arrs[s],c)
        name=t.loc[t['sample']==s,'sample_name'].iloc[0]
        deps.append(B/'data/realdata_k1_samples'/f'{name}.csv')
        for j,k in enumerate(K):
            u=a.set_index(['sample','em']).loc[(s,k)];r=b.set_index(['sample','em']).loc[(s,k)]
            q=t.set_index(['sample','weight']).loc[(s,k)]
            x,y=xy[k][i]
            assert max(abs(x-u.nmf),abs(y-u.bayes))<1e-10
            assert max(abs(v[j]-r.nmf),abs(u.bayes-r.bayes),abs(u.bstd-r.bstd),abs(q.mean_old-u.bayes),abs(q.sd_ddof1_old-u.bstd))<1e-12
            d=dict(sample=s,em=k,nmf_submitted=u.nmf,nmf_archive=r.nmf,nmf_rebuilt=v[j],pdf_x=x,pdf_y=y,old_mean=q.mean_old,old_fig_sd=u.bstd,old_scan_sd=q.scan_sd_old,new_mean=q.mean_new,new_scan_sd=q.scan_sd_new,new_grade=q.grade_new,delta_mean=q.delta_mean,delta_sd=q.delta_scan_sd,nmf_change=r.nmf-u.nmf)
            for tag,x1,y1 in [('submitted',u.nmf,u.bayes),('archive_old',r.nmf,r.bayes),('submitted_new',u.nmf,q.mean_new),('unified',r.nmf,q.mean_new)]:
                d['abs_'+tag]=abs(x1-y1)
            d['inside_new_sd']=int(d['abs_unified']<=q.scan_sd_new)
            data.append(d)
    p=save('fig6_recompute.csv',data,deps,'compare: decode PDF marker matrices, CSV keyed by sample,em, independently verify KDE/KL against archive, compare Table 1 ddof=0 with historical ddof=1')
    out=[];d=read(p)
    for cat,z1 in [('all',d),('S3',d[d.em=='S3']),('S12',d[d.em!='S3'])]:
        for tag in ['submitted','archive_old','submitted_new','unified']:
            u=z1['abs_'+tag];out.append(dict(group=cat,version=tag,n=len(u),sum_abs=u.sum(),mae=u.mean(),maximum=u.max()))
    save('fig6_mae.csv',out,[p],'group by all, S3, S1+S2. Equal-weight arithmetic mean of per-point absolute differences.')
    print(pd.DataFrame(out).to_string(index=False))
def scan(t,meta):
    A11=pd.read_parquet(MR(11));A21=pd.read_parquet(MR(21));A22=pd.read_parquet(MR(22))
    for df in [A11,A21,A22]:
        orig=df[df.bootstrap_idx.eq(-1)]
        assert all(meta['ages'][row.sample_name][:16]==row.ages_sha256_16 for row in orig.itertuples())
    pc=read(M/'mr21_ppc_curves_all.csv')
    assert len(pc)==12900 and not pc.duplicated(['sample','model','age_Ma']).any()
    vs=[];sh=[];bs=[];dst=[];mg=[];metrics={}
    ac=read(E/'r12_existing_baseline_and_anova_15samples.csv').set_index('sample')
    ds=read(M/'mr22_indep_shift_summary_15.csv').set_index('sample')
    da=read(M/'mr11_dirichlet_summary_15.csv').set_index('sample')
    oldb=read(B/'data/results/m3_bootstrap_convergence_table.csv')
    for ver,p in [('old',O),('new',N)]:
        d=pd.read_parquet(p); assert len(d)==181500 and not d.duplicated(['sample_name','mean_shift','sigma_shift','bootstrap_idx']).any()
        assert set(d.sample_name)==set(t.sample_name)
        if ver=='new':
            metrics.update(total=len(d),unmet=int((~d.passed).sum()),passed=int(d.passed.sum()),retried=int(d.retried.sum()),
                n_samples=d.sample_name.nunique(),grids=len(d[['mean_shift','sigma_shift']].drop_duplicates()),n_boot=d.bootstrap_idx.nunique(),blocks=len(d)//meta['chunk'],
                workers=d.pid.nunique(),mu_min=d.mean_shift.min(),mu_max=d.mean_shift.max(),sig_min=d.sigma_shift.min(),sig_max=d.sigma_shift.max(),
                **{f'n_{c}':d[c].nunique() for c in ['mean_shift','sigma_shift']})
            assert metrics['unmet']==len(read(E/'r23_unmet_142_and_s12652_9cells.csv'))
        for name,g in d.groupby('sample_name'):
            s=name.split('__')[-1];assert len(g)==12100
            central=g[(g.mean_shift==0)&(g.sigma_shift==0)].sort_values('bootstrap_idx')
            assert central.bootstrap_idx.tolist()==list(range(100))
            sv=dict(sample=s,version=ver,**{k:central[k+'_mean'].mean() for k in [q+'_'+i for q in ('mu','sig') for i in K]})
            sh.append(sv)
            within=boot=prior=between=0.
            for k in K:
                col='w_'+k+'_mean'
                v=g[col].to_numpy()
                q=t.set_index(['sample','weight']).loc[(s,k)]
                assert max(abs(v.mean()-q['mean_'+ver]),abs(v.std()-q['scan_sd_'+ver]),abs(v.std(ddof=1)-q['sd_ddof1_'+ver]))<1e-12
                assert grade(v.std())==q['grade_'+ver]
                z=central[col].to_numpy();std=z.std(ddof=1)
                for b in sorted(oldb.b.unique()):
                    bs.append(dict(sample=s,weight=k,version=ver,b=b,s100=std,ratio=z[:b].std(ddof=1)/std))
                if ver=='old':continue
                within+=np.mean(g['w_'+k+'_std'].to_numpy()**2)
                cells=g.sort_values(['mean_shift','sigma_shift','bootstrap_idx'])[col].to_numpy().reshape(121,100)
                prior+=cells.mean(axis=1).var();boot+=cells.var(axis=1).mean();between+=v.var()
                for alpha,tag in [(.5,'a0p5'),(1.,'a1p0'),(2.,'a2p0')]:
                    xx=z if alpha==1 else A11[(A11['sample']==s)&(A11.alpha==alpha)&(A11.bootstrap_idx>=0)].sort_values('bootstrap_idx')[col].to_numpy()
                    assert len(xx)==100
                    sd=xx.std(ddof=1)
                    dst.append(dict(sample=s,weight=k,alpha=alpha,sd=sd,grade=grade(sd),delta_mean=(xx-z).mean(),flip=int(grade(sd)!=grade(std))))
                    if alpha!=1:assert (grade(sd)!=grade(std))==(k in da.loc[s,'boot100_'+tag+'_grade_flips_vs_a1'])
                xx=A22[(A22['sample']==s)&(A22.bootstrap_idx>=0)][col].to_numpy()
                xx=np.r_[xx,z]  # production centre is reused for (0,0)
                assert abs(xx.std()-ds.loc[s,"indep_"+k+"_sd"])<5.1e-7
                assert len(xx)==2500 and grade(xx.std())==ds.loc[s,'indep_'+k+'_grade']
                dst.append(dict(sample=s,weight=k,alpha='indep',sd=xx.std(),grade=grade(xx.std()),delta_mean=xx.mean()-v.mean(),flip=int(grade(xx.std())!=grade(v.std()))))
            if ver=='new':
                assert abs(prior+boot-between)<1e-13 and abs(prior/between*100-ac.loc[s,'prior_share_between_pct'])<.000051
                vs.append(dict(sample=s,within=within,bootstrap=boot,prior=prior,between=between,total=within+between,
                        prior_between=prior/between,prior_total=prior/(within+between),within_total=within/(within+between)))
                for model,z in A21[A21['sample']==s].groupby('alt_model'):
                    b=z[z.bootstrap_idx>=0];o=z[z.bootstrap_idx==-1]
                    assert len(o)==1
                    ca=pc[(pc['sample']==s)&(pc.model==model)]
                    ag=np.sort(pd.read_csv(B/'data/realdata_k1_samples'/f'{name}.csv',comment='#').age_Ma)
                    assert np.max(abs(ca.ecdf_obs-np.searchsorted(ag,ca.age_Ma,side='right')/len(ag)))<5.1e-7
                    mg.append(dict(sample=s,model=model,n_total=len(z),passed=int(z.passed.sum()),unmet=int((~z.passed).sum()),n_boot=len(b),boot_unmet=int((~b.passed).sum()),orig_unmet=int((~o.passed).sum())))
    save('scan_stats.json',metrics,[N],'all production rows, count, boolean sums, distinct keys and extrema, chunk from footer')
    save('variance.csv',vs,[N],'scan(): per-sample sum across k, within=mean(std²), between=var(mean), boot=mean within-cell variance, prior=variance of cell means. ddof=0')
    shapes=pd.DataFrame(sh)
    for ver,z in shapes.groupby('version'):
        sh.append(dict(sample='median',version=ver,**z.drop(columns=['sample','version']).median().to_dict()))
    save('central_shapes.csv',sh,[O,N],'central grid cell, mean over 100 resamples per sample, componentwise median over samples')
    bs=pd.DataFrame(bs);z=bs[bs.version=='old'].copy();z['weight']='w_'+z.weight
    m=z.merge(oldb,on=['sample','weight','b'],validate='1:1')
    assert len(m)==len(oldb) and max(abs(m.ratio_x-m.ratio_y))<1e-8
    p=save('bootstrap_ratios.csv',bs,[O,N,B/'data/results/m3_bootstrap_convergence_table.csv'],'central grid, bootstrap_idx ascending, std of first b / std of 100, both ddof=1. Historical rows verified.')
    rows=[]
    for (ver,b),z in bs.groupby(['version','b']):
        for scope,q in [('all',z),('above002',z[z.s100>.02])]:
            rows.append(dict(version=ver,b=b,scope=scope,n=len(q),q25=q.ratio.quantile(.25),median=q.ratio.median(),q75=q.ratio.quantile(.75)))
    save('bootstrap_summary.csv',rows,[p],'by version and b, all pairs or s100>0.02, linear quantiles')
    save('grade_check.csv',dst,[N,MR(11),MR(22),TB],'alpha: central 100 bootstraps ddof=1 vs production central. indep: 2500 fits ddof=0 vs full new. No rounding before grade.')
    save('model_gates.csv',mg,[MR(21)],'count passed and unmet separately for original and bootstrap, by sample,alt_model')
    ss=read(M/'mr13_pairwise_by_seed.csv')
    rows=[]
    for scope,df in [('all',ss),*list(ss.groupby('regime'))]:
        for pair in ('isir_vs_emcee','isir_vs_pt','pt_vs_emcee'):
            v=df[pair+'_wasserstein1_d']
            rows.append(dict(regime=scope,pair=pair,n=len(v),conditions=df.cond_id.nunique(),above005=int((v>.05).sum()),median=v.median(),p90=v.quantile(.9),p95=v.quantile(.95),maximum=v.max()))
    save('soft_quantiles.csv',rows,[M/'mr13_pairwise_by_seed.csv'],'per-seed W1(d), linear quantiles. threshold >0.05 descriptive only')
    print('scan',metrics,'grade counts',t.grade_new.value_counts().to_dict())
def verify_sim():
    d=read(S/'intervals.csv');bl=read(S/'blocks.csv');un=read(S/'unmet.csv')
    ds=read(S/'datasets.csv')
    assert len(ds)==2400 and ds.complete.all() and not ds.duplicated(['scenario','rep']).any()
    assert len(bl)==242400 and len(d)==14400 and not d.duplicated(['scenario','rep','k','keep']).any()
    assert d.sd.map(grade).eq(d.grade).all() and not d.sd.isin([.03,.10]).any()
    k=['scenario','rep','b']
    assert not bl.duplicated(k).any() and not un.duplicated(k+['i','j']).any()
    assert (bl.set_index(k).unmet==un.groupby(k).size().reindex(bl.set_index(k).index,fill_value=0)).all()
    status=json.loads(src(S/'status.json').read_text())
    assert bl.retries.sum()==status['redo'] and bl.unmet.sum()==status['unmet'] and bl.rows.sum()==status['central']+status['scan']
    gates=[]
    for key,t in [('all',bl),*list(bl.groupby('spectrum')),*list(bl.groupby('scenario'))]:
        for kind,z in [('all',t),*list(t.groupby('kind'))]:
            n=int(z.rows.sum());f=int(z.unmet.sum());u=int(z.retries.sum())
            gates.append(dict(scope=key,kind=kind,blocks=len(z),fits=n,retries=u,recovered=u-f,unmet=f,passed=n-f,pass_rate=(n-f)/n))
    save('sim_gates.csv',gates,[S/'blocks.csv',S/'unmet.csv',S/'status.json'],'Rows, retries and unmet sums by spectrum or scenario and kind. Recovered=retries-unmet. One denominator per original cell.')
    keys=['scenario','k','keep'];groups={idx:g for idx,g in d.groupby(keys)}
    cov=read(S/'coverage.csv');risk=read(S/'hard_risk.csv')
    assert len(cov)==len(risk)==216
    for a in cov.itertuples():
        z=groups[a.scenario,a.k,a.keep];hit=pd.to_numeric(z[a.method+'_hit']);wid=pd.to_numeric(z[a.method+'_width'])
        assert hit.count()==a.valid and hit.sum()==a.hits and abs(hit.mean()-a.coverage)<1e-12 and abs(wid.mean()-a.mean_width)<1e-12
        assert len(z)==a.planned and (z.truth==a.truth).all()
    for a in risk.itertuples():
        z=groups[a.scenario,a.k,a.keep];h=z.sd<.03;f=(h&(abs(z.error)>a.delta)).sum()
        assert len(z)==a.valid and h.sum()==a.hard and f==a.false_hard
        if a.hard:
            up=1. if f==a.hard else beta.ppf(.95,f+1,a.hard-f)
            assert abs(float(a.conditional)-f/a.hard)<1e-13 and abs(float(a.upper95)-up)<1e-12
        else:assert a.conditional==a.upper95==''
    cl=read(S/'claims.csv')
    for col in ('pooled','risk'):assert (cl[col+'_main']==cl[col+'_subset']).all() and (cl[col]==cl[col+'_main']).all()
    bp=read(H/'bridge_audit.csv');st=json.loads(src(H/'audit_status.json').read_text())
    assert len(bp)==st['groups'] and bp.passed_legacy.sum()==st['legacy_passed'] and bp.passed_strict.sum()==st['strict_passed']
    assert bp.expected_both_missing.sum()==st['expected_both_missing'] and st['results_identical']
    a=read(S/'sensitivity.csv')
    save('sim_sensitivity.json',dict(n=len(a),flips=int(a.flip.sum()),false_changes=int(a.false_hard_change.sum()),pool_changes=int(a.d_pool_hit.abs().sum()),
         max_abs_mean=a.d_mean.abs().max(),max_abs_sd=a.d_sd.abs().max(),max_excluded=d.excluded_mass.max(),same_claims=len(cl),boundary_equal=int(d.sd.isin([.03,.10]).sum())),
         [S/'sensitivity.csv',S/'intervals.csv',S/'claims.csv'],'passed vs all: all 3 weights; row-level events and max absolute changes. Claims equality tested for risk and pooled.')
    print('sim checked',len(groups),cl.pooled.value_counts().to_dict())
def prepare():
    n=check_inputs();m,c=config();t=read(TB);arr=ages_and_geo(t,m)
    scan(t,m);compare(t,arr,c,None,None);verify_sim()
    return n
if __name__=='__main__':prepare()
