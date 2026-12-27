"""Fail closed. Replay frozen locators in memory and recompute independent checks."""
from core import *
from collections import Counter
from scipy.stats import beta, norm

def replay():
    """Check all ledger links and rehash the available public data."""
    kinds=Counter()
    checked=set()
    for k,e in L.items():
        path=source_file(e['source_path'])
        assert historical[path]==e['source_sha256'], k
        kinds[e['locator']['kind']]+=1
        if path.is_file() and path not in checked:
            verified(path)
            checked.add(path)
    return dict(entries=len(L),checked_sources=len(checked),kinds=kinds)

def real():
    frame=read(G)
    meta=json.loads(pq.read_metadata(verified(PROD)).metadata[b'paper_e_isir'])
    nmf=runpy.run_path(str(frozen('code/prepare_freeze.py')))['nmf']
    rebuilt=[]
    for s in samples:
        g=frame[frame.sample_id==s]
        assert len(g)==val(f'Geo.{s}.n')
        for col in ['basin','lat','lon','formation','depositional_age_ma']:
            assert g[col].eq(val(f'Geo.{s}.{col}')).all()
        if s in ncc:
            name=weights[weights['sample']==s].sample_name.iloc[0]
            a=read(B/'data/realdata_k1_samples'/f'{name}.csv',comment='#').age_Ma.to_numpy('<f8')
            assert len(a)==len(g)
            assert hashlib.sha256(a.tobytes()).hexdigest()==meta['ages'][name]==val(f'Geo.{s}.age_sha256')
            new=nmf(a,rules)
            for k,x in zip(axes,new):
                y=val(f'Fig7Source.{s}.{k}.nmf')
                close(y,x,1e-14)
                rebuilt.append(abs(x-y))
    assert len(fig7)==val('Fig7.n') and fig7.inside_new_sd.sum()==val('Fig7.inside')
    for field in ['nmf_archive','new_mean']:close(fig7.groupby('sample')[field].sum(),1)
    for name,group in [('all',fig7),('S3',fig7[fig7.em=='S3']),('S12',fig7[fig7.em!='S3'])]:
        close(group.abs_unified.mean(),val(f'MAE.unified.{name}.mae'))
    z=read(X/'fig6_recompute.csv','sample em')
    compare=merge(fig7,z,'sample em')
    for c in ['nmf_archive','new_mean','new_scan_sd','abs_unified','inside_new_sd']:close(compare[c+'_x'],compare[c+'_y'])
    keys=['sample_name','mean_shift','sigma_shift','bootstrap_idx']
    boot=read(X/'bootstrap_ratios.csv','sample weight version b')
    for ver,path in [('old',B/'data/grains_bayes_gpu.parquet'),('new',PROD)]:
        fields=[f'w_{ax}_{q}' for ax in axes for q in ['mean','std']]
        d=pd.read_parquet(verified(path),columns=keys+fields+(['passed','retried'] if ver=='new' else []))
        assert len(d)==val('Prod.total') and not d.duplicated(keys).any()
        if ver=='new':
            assert d.passed.sum()==val('Prod.passed') and d.retried.sum()==val('Prod.retried')
        for name,g in d.groupby('sample_name'):
            s=name.split('__')[-1]
            cells=g.sort_values(keys)
            center=cells[(cells.mean_shift==0)&(cells.sigma_shift==0)]
            assert len(center)==val('Prod.n_boot')
            v=np.zeros(3)
            for k in axes:
                c='w_'+k+'_mean'
                y=g[c].to_numpy()
                close([y.mean(),y.std()],[val(f'T1.{s}.{k}.mean_{ver}'),val(f'T1.{s}.{k}.scan_sd_{ver}')])
                x=center[c].to_numpy()
                for t in boot[(boot.version==ver)&(boot['sample']==s)&(boot.weight==k)].itertuples():
                    close(x[:t.b].std(ddof=1)/x.std(ddof=1),t.ratio)
                a=cells[c].to_numpy().reshape(val('Prod.grids'),len(center))
                v+=[(g['w_'+k+'_std']**2).mean(),a.var(axis=1).mean(),a.mean(axis=1).var()]
            if ver=='new':close(v,[val(f'Var.{s}.{field}') for field in ['within','bootstrap','prior']])
    return dict(sites=val('Summary.sites'),grains=geo.n.sum().item(),scan_positions=len(d),nmf_grains=int(geo[geo['sample'].isin(ncc)].n.sum()),nmf_max_abs=float(max(rebuilt)),truncated=int(weights.truncated.sum()))

def simulation():
    close(points['mean']-points.truth,points.error)
    assert (points.sd.map(grade)==points.grade).all()
    idx=points.groupby(['scenario','k','keep'])
    level=float(confidence.rstrip('%'))/100
    z=norm.ppf((1+level)/2)
    for t in cov.itertuples():
        g=idx.get_group((t.scenario,t.k,t.keep))
        hits=g[t.method+'_hit']
        assert t.planned==len(g) and t.valid==hits.count() and t.hits==hits.sum()
        close([hits.mean(),g[t.method+'_width'].mean()],[t.coverage,t.mean_width])
        p,n=hits.mean(),hits.count()
        err=math.sqrt(p*(1-p)/n)
        mid=(p+z*z/(2*n))/(1+z*z/n)
        half=z*math.sqrt(err**2+(z/(2*n))**2)/(1+z*z/n)
        close([err,mid-half,mid+half],[t.mcse,t.wilson_lo,t.wilson_hi])
        for side in ['below','above']:assert g[t.method+'_truth_'+side].sum()==getattr(t,'truth_'+side)
    for t in risk.itertuples():
        g=idx.get_group((t.scenario,t.k,t.keep))
        h=g[g.is_hard]
        f=h[h.abs_error>t.delta]
        assert len(h)==t.hard and len(f)==t.false_hard and len(g)==t.valid
        close([len(h)/len(g),len(f)/len(g)],[t.hard_rate,t.joint])
        if len(h):
            close(len(f)/len(h),t.conditional)
            close(beta.ppf(level,len(f)+1,len(h)-len(f)) if len(f)<len(h) else 1,t.upper95)
        else:assert pd.isna(t.conditional) and pd.isna(t.upper95)
    pairs0=read(S/'paired_methods.csv','scenario k grid keep method1 method2')
    for r in pairs0.itertuples():
        g=idx.get_group((r.scenario,r.k,r.keep))
        a,b=g[r.method1+'_hit'],g[r.method2+'_hit']
        d=(a-b).dropna()
        assert len(d)==r.pairs and (d>0).sum()==r.only_first and (d<0).sum()==r.only_second
        close([d.mean(),d.sem(),(g[r.method1+'_width']-g[r.method2+'_width']).mean()],[r.delta_coverage,r.mcse_paired,r.delta_width])
    directions=[]
    for t in target.itertuples():
        g=idx.get_group((t.scenario,t.k,t.keep))
        h=g[g.is_hard]
        f=g[g.false_hard]
        assert len(f)>0 and f.false_high_miss.all() and (f.pooled_hi>=f.pooled_lo).all()
        assert f.pooled_truth_below.eq(1).all() and f.pooled_truth_above.eq(0).all()
        directions.append(dict(scenario=t.scenario,n=t.n,f=len(f),h=len(h),positive_hits=int(((h.error>0)&(h.pooled_hit==1)).sum()),min_margin=float((f.pooled_lo-f.truth).min())))
    a,b=[points[points.keep==c].set_index(['scenario','rep','k']).sort_index() for c in ['all','passed']]
    for k,v in [('grade','flips'),('false_hard','false_changes'),('pooled_hit','pool_changes')]:
        assert (a[k]!=b[k]).sum()==val('Sense.'+v)
    return dict(cells=len(main),coverage_rows=len(cov),risk_rows=len(risk),paired_rows=len(pairs0),points=len(points),direction_checks=directions)
if __name__=='__main__':
    result={}
    for func in ([replay,real,simulation] if os.getenv('CHECK_EXTERNAL_PARQUET')=='1' else [replay,simulation]):
        result[func.__name__]=func()
        print(func.__name__,result[func.__name__],flush=True)
    (W/'numeric_audit.json').write_text(json.dumps(result,indent=2)+'\n')

