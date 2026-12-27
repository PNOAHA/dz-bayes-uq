"""Reconstruct the 45 Table 1 cells and check the matched-moment quadrature."""
import csv, hashlib, json, math, os, sys
from pathlib import Path
P = Path(__file__).resolve().parent
R = P.parent
os.environ['TMPDIR'] = str(R)
for key in 'OMP MKL OPENBLAS NUMEXPR BLIS'.split():
    os.environ[key+'_NUM_THREADS']='1'
os.environ['VECLIB_MAXIMUM_THREADS']='1'
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
def csvout(name,rows):
    with (P/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def grade(x):
    return 'hard' if x<.03 else ('very soft' if x>.10 else 'soft')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(cond):
    if not cond: raise ValueError('grid or input check failed')
T=R.parent/'table1_compare_20261225'
with (T/'table1_reproduction_45.csv').open() as f:
    ref={(r['sample_name'],r['weight']):r for r in csv.DictReader(f)}
csvout('reference45.csv',[{k:v for k,v in r.items() if k in ('sample','weight','n_zircons','mean_old','mean_new','scan_sd_old','scan_sd_new','grade_old','grade_new')} for r in ref.values()])
with (T/'review_metrics.csv').open() as f:
    csvout('review_reference.csv',list(csv.DictReader(f))[:3])
src=[('new',R.parent/'prod_sampler/results/full_paperE1/merged.parquet','e04e7d016fc032de38b5df7f0a8d3925e76be3690548dfca5f0f37fe80668457'),
     ('old',R.parent/'external/dz-bayes-uq/data/grains_bayes_gpu.parquet','70ea7506f87d3dd27cd8e3192ade1f29e79bbe533c6463c22516a51d19c9ef6e')]
q=np.array([11,0,25,0,0,28,0,0,25,0,11])
axis=np.arange(-5,6)/5
moments=[(float((axis**m).mean()),float(q@axis**m/100)) for m in range(5)]
check(np.allclose(*zip(*moments)))
out=[]
meta={'moments':moments}
for ver,path,h in src:
    check(sha(path)==h)
    cols=['sample_name','bootstrap_idx','mean_shift','sigma_shift','n_zircons','w_S1_mean','w_S2_mean','w_S3_mean']
    if ver=='new':cols+=['passed','retried']
    table=pq.ParquetFile(path,page_checksum_verification=True).read(columns=cols,use_threads=False)
    check(len(table)==181500 and not any(c.null_count for c in table.columns))
    a={k:table[k].to_numpy() for k in cols}
    names=np.unique(a['sample_name'])
    check(len(names)==15)
    meta[ver]={'sha256':h,'rows':len(table),'samples':len(names)}
    cross=0.
    for sn in names:
        mask=a['sample_name']==sn
        b,u,v=(a[c][mask] for c in cols[1:4])
        i,j=np.rint(50*u).astype(int),np.rint(25*v).astype(int)
        check(np.allclose(u,i/50,atol=1e-12,rtol=0) and np.allclose(v,j/25,atol=1e-12,rtol=0))
        check(set(zip(b,i,j))=={(bb,ii,jj) for bb in range(100) for ii in range(-5,6) for jj in range(-5,6)} and len(b)==12100)
        weights=q[i+5]*q[j+5]
        check(weights.sum()==1000000 and np.count_nonzero(weights)==2500)
        passed=a['passed'][mask] if ver=='new' else np.ones(len(b),bool)
        err=float(np.max(abs(sum(a[k][mask] for k in cols[5:8])-1)))
        meta[ver]['max_closure']=max(meta[ver].get('max_closure',0),err)
        check(err<(1e-10 if ver=='new' else 1e-7))
        for k in [1,2,3]:
            w='S'+str(k)
            rr=ref[sn,w]
            check(np.all(a['n_zircons'][mask]==int(rr['n_zircons'])))
            x=a['w_'+w+'_mean'][mask]
            for keep in (['all','passed'] if ver=='new' else ['all']):
                ok=passed if keep=='passed' else np.ones(len(b),bool)
                mu=x[ok].mean()
                sd=x[ok].std(ddof=0)
                if keep=='all':
                    check(abs(mu-float(rr['mean_'+ver]))<1e-12 and abs(sd-float(rr['scan_sd_'+ver]))<1e-12 and grade(sd)==rr['grade_'+ver])
                wt=weights*ok
                m=np.average(x,weights=wt)
                s=np.sqrt(np.average((x-m)**2,weights=wt))
                # Independent scalar reduction over the 25 cells per resample.
                lut={-5:11,-3:25,0:28,3:25,5:11}
                pairs=[(float(y),lut[p]*lut[t]) for y,p,t,z in zip(x,i,j,ok) if z and p in lut and t in lut]
                tot=sum(t for y,t in pairs)
                m2=math.fsum(y*t for y,t in pairs)/tot
                s2=math.sqrt(math.fsum((y-m2)**2*t for y,t in pairs)/tot)
                cross=max(cross,abs(m2-m),abs(s2-s))
                out.append(dict(version=ver,keep=keep,sample=rr['sample'],weight=w,n=int(rr['n_zircons']),full_cells=int(ok.sum()),weighted_cells=int(np.count_nonzero(wt)),weighted_mass=tot/1e6,
                   full_mean=mu,weighted_mean=m,abs_mean=abs(m-mu),full_sd=sd,weighted_sd=s,abs_sd=abs(s-sd),rel_sd=abs(s-sd)/sd if sd else None,
                   full_grade=grade(sd),weighted_grade=grade(s),flip=int(grade(sd)!=grade(s))))
    check(cross<1e-12)
    meta[ver]['crosscheck_max']=cross
    if ver=='new':meta[ver].update(redo=int(a['retried'].sum()),unmet=int((~a['passed']).sum()))
csvout('grid_all.csv',out)
main=[r for r in out if r['version']=='new' and r['keep']=='all']
csvout('grid45.csv',main)
csvout('focus.csv',[r for r in out if r['sample'] in ('R31370-S12652','05FW008') and r['keep']=='all'])
csvout('flips.csv',[r for r in out if r['flip']] or []) if any(r['flip'] for r in out) else (P/'flips.csv').write_text(','.join(out[0])+'\n')
summary=[]
for ver,keep in [('new','all'),('new','passed'),('old','all')]:
    sub=[r for r in out if (r['version'],r['keep'])==(ver,keep)]
    check(len(sub)==45)
    for metric in ['abs_mean','abs_sd','rel_sd']:
        top=max(sub,key=lambda r:r[metric])
        summary.append(dict(version=ver,keep=keep,metric=metric,maximum=top[metric],median=np.median([r[metric] for r in sub]),worst=top['sample'],weight=top['weight'],flips=sum(r['flip'] for r in sub)))
meta['pass_real']=all(r['abs_mean']<=.005 and r['abs_sd']<=.005 and not r['flip'] for r in main)
meta['protocol_sha256']=sha(R/'protocol_sim_validation.md')
meta['grid45_sha256']=sha(P/'grid45.csv')
csvout('summary.csv',summary)
(P/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
(P/'summary.md').write_text('# 实测样品配对复核\n\n误差为绝对值。相对误差以完整网格 SD 为分母。all 含未过格，passed 在保留格上重新归一。\n\n'+'\n'.join(
    f"- {r['version']} / {r['keep']} / {r['metric']}，最大 {r['maximum']:.9g}（{r['worst']} {r['weight']}），中位 {r['median']:.9g}，翻级 {r['flips']}/45。" for r in summary)+'\n')
print(meta)
