"""Frozen inputs and shared model views. No simulation or production sampler is run."""
from pathlib import Path
import os, sys, math, ast, json, hashlib, warnings, re, runpy
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
W=ROOT/'work'
DATA=W/'figure_data'
QC=W/'qc'
for folder in [DATA,QC,W/'mpl',W/'cache']:
    folder.mkdir(parents=True,exist_ok=True)
os.environ.update(MPLCONFIGDIR=str(W/'mpl'),XDG_CACHE_HOME=str(W/'cache'),TMPDIR=str(W),MPLBACKEND='Agg')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from functools import lru_cache
P=ROOT.parent
F=P/'stage1_freeze_20261226'
X=F/'inputs'
T=P/'table1_compare_20261225'
R=P/'remaining_compute_20261226'
M=R/'results/summary'
E=R/'extract'
S=P/'sim_validation/formal_results_20261226/summary'
H=P/'sim_validation/bridge_audit_20261226'
A=P/'external/manuscript'
B=P/'external/dz-bayes-uq'
G=P/'external/dz-global-db/data/curated/ne_china_k1_real.csv'
PROD=P/'prod_sampler/results/full_paperE1/merged.parquet'
NMF=ROOT/'figure_inputs/Fig7_nmf_vs_bayes_unified.csv'
def sha(p):
    with open(p,'rb') as h: return hashlib.file_digest(h,'sha256').hexdigest()
manifest={line[66:]:line[:64] for line in (F/'SHA256SUMS_stage1.txt').read_text().splitlines()}
# Keep the historical freeze and source hashes distinct from sanitized bytes.
import csv
with (P/'COPY_SOURCES.tsv').open(encoding='utf-8',newline='') as fp:
    copies={P/r['bundle_path']:(r['original_sha256'],r['bundle_sha256'])
            for r in csv.DictReader(fp,delimiter='\t')}
def current(path,original):
    if path not in copies:
        return original
    previous,public=copies[path]
    assert previous==original,path
    return public
def frozen(name):
    path=F/name
    if name=='numbers_ledger_v1.json':
        assert manifest[name]=='f5a093e5f6a109fe99faccea91a890395a13be173b49bc632a945442fc5a7a61'
        expected='1f3e73a2631d5f7842309414719dc1f65e5be29afaaa63e355b5e4ef835894d3'
    else:
        expected=current(path,manifest[name])
    assert sha(path)==expected,name
    return path
ledger=json.loads(frozen('numbers_ledger_v1.json').read_bytes())
L={e['id']:e for e in ledger['entries']}
assert len(L)==len(ledger['entries'])==ledger['entry_count']
def source_file(name):
    path=Path(name)
    assert not path.is_absolute() and '..' not in path.parts and path.parts,name
    return P/path
historical={source_file(s['path']):s['sha256'] for s in ledger['sources']}
assert len(historical)==len(ledger['sources'])
src={p:current(p,d) for p,d in historical.items()}
src[NMF]=copies[NMF][1]
@lru_cache(None)
def verified(p):
    assert sha(p)==src[p],p
    return p
def val(k):return L[k]['raw_value']
def show(k):return L[k]['display_value']
def js(p):return json.loads(verified(p).read_bytes())
def read(p,keys='',**opts):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',FutureWarning)
        df=pd.read_csv(verified(p),float_precision='round_trip',**opts)
    if keys:
        assert not df.duplicated(keys.split()).any(),(p,keys)
    return df
def merge(l,r,keys,how='1:1'):
    x=l.merge(r,on=keys.split(),how='outer',indicator=True,validate=how)
    assert x._merge.eq('both').all(),x[x._merge!='both']
    return x.drop(columns='_merge')
def close(a,b,tol=2e-13):np.testing.assert_allclose(a,b,atol=tol,rtol=0,equal_nan=True)
def csvtext(d):return d.to_csv(index=False,na_rep='NA',lineterminator='\n')
exported={}
def export(name,d):
    exported[name]=len(d)
    s=csvtext(d)
    dest=DATA/(name+'.csv')
    if os.getenv('CHECK_STAGE2'):
        assert dest.read_text()==s,dest
    else:dest.write_text(s)
rules=js(X/'rules.json')
hard=val('Rule.hard_lt')
very=val('Rule.very_soft_gt')
delta=val('Rule.delta_main')
nom=val('Rule.nominal')
low=val('Rule.wilson_lower')
high=val('Rule.wilson_upper')
minh=val('Rule.min_h')
def grade(sd):return 'hard' if sd<hard else ('very soft' if sd>very else 'soft')
geo=read(X/'sample_check.csv','sample')
tab=read(T/'table1_reproduction_45.csv','sample weight')
samples=geo['sample'].tolist()
axes=list(rules['REF_MU'])
ncc=geo.loc[geo.basin=='NCC_north_margin','sample'].tolist()
assert samples==tab['sample'].unique().tolist() and len(samples)==val('Prod.n_samples')
assert len(geo.drop_duplicates(['lon','lat']))==val('Summary.sites')
weights=tab[['sample','weight','sample_name','mean_new','scan_sd_new','grade_new']].copy()
for key in ['mean','q05','q95']:
    weights['central_'+key]=[val(f'Central.{a}.{b}.{key}') for a,b in weights[['sample','weight']].values]
for r in weights.itertuples():
    assert r.grade_new==grade(r.scan_sd_new)
    for k in ['mean_new','scan_sd_new','grade_new']:assert getattr(r,k)==val(f'T1.{r.sample}.{r.weight}.{k}')
weights['row']=weights['sample'].map(samples.index)
weights['lo']=weights.mean_new-weights.scan_sd_new
weights['hi']=weights.mean_new+weights.scan_sd_new
weights['width']=weights.central_q95-weights.central_q05
weights['truncated']=(weights.lo<0)|(weights.hi>1)
weights['draw_lo']=weights.lo.clip(lower=0)
weights['draw_hi']=weights.hi.clip(upper=1)
tern=weights.pivot(index='sample',columns='weight',values='mean_new').loc[samples].reset_index()
close(tern[axes].sum(axis=1),1)
tern['x']=tern.S2+tern.S3/2
tern['y']=np.sqrt(3)*tern.S3/2
tern['region']=geo.basin
def summary(name,keys='sample'):return read(next(M.glob(name+'*.csv')),keys)
cov=read(S/'coverage.csv','scenario k grid keep method')
risk=read(S/'hard_risk.csv','scenario k grid keep delta')
claims=read(S/'claims.csv','scenario k')
pts=read(S/'intervals.csv','scenario rep k grid keep')
for d in (cov,risk,pts):
    assert d['mode'].eq('formal').all() and d.grid.eq('weighted').all()
basekeys='scenario k spectrum n truth grid keep'
pool=cov[cov.method=='pooled'].copy()
primary=merge(pool,risk[risk.delta==delta],basekeys+' valid mode')
main=primary[primary.keep=='all'].sort_values(['spectrum','scenario','k']).copy()
for meth in ['central','boot']:
    sub=cov[(cov.keep=='all')&(cov.method==meth)]
    main=merge(main,sub[basekeys.split()+['valid','coverage','mean_width','hits']].rename(columns={col:meth+'_'+col for col in ['valid','coverage','mean_width','hits']}),basekeys)
main=main.sort_values(['spectrum','scenario','k']).reset_index(drop=True)
points=merge(pts,primary[basekeys.split()], 'scenario k truth grid keep','m:1')
points['abs_error']=points.error.abs()
points['is_hard']=points.sd<hard
points['false_hard']=points.is_hard & (points.abs_error>delta)
points['high_miss']=(points.pooled_lo>points.truth)&(points.pooled_hit==0)
points['false_high_miss']=points.high_miss&points.false_hard&(points.error>delta)
main=merge(main,points[points.keep=='all'].groupby(['scenario','k'],as_index=False).false_high_miss.sum(),'scenario k')
main=main.sort_values(['spectrum','scenario','k']).reset_index(drop=True)
s3=main[main.k==len(axes)]
target=s3[(s3.spectrum=='G1')&(s3.truth==s3.truth.min())&(s3.n>s3.n.min())].sort_values('n')
controls=s3[(s3.spectrum=='G0')&(s3.truth==s3.truth.min())&s3.n.isin(target.n)].sort_values('n')
def pct(x,d=2):
    from decimal import Decimal,ROUND_HALF_UP
    return f'{(Decimal(str(x))*100).quantize(Decimal(1).scaleb(-d),rounding=ROUND_HALF_UP):.{d}f}%'
def range3(s):return f'{s.min():.3f}–{s.max():.3f}'
def riskphrase(r):return f'{pct(r.conditional)} ({r.false_hard}/{r.hard})'
riskline=' and '.join(riskphrase(z) for z in target.itertuples())
ppc=merge(summary('mr21_ppc_and','sample model'),read(X/'model_gates.csv','sample model'),'sample model')
ppc['row']=ppc['sample'].map(samples.index)
ppc=ppc.sort_values(['row','model'])
models=ppc.model.unique().tolist()
curves=read(M/'mr21_ppc_curves_all.csv','sample model age_Ma')
curves=merge(curves[['sample','model','age_Ma','ecdf_obs','cdf_pred_mean','ecdf_sim95_lo','ecdf_sim95_hi']],ppc[['sample','model','ppc_in_sim95_band','orig_unmet','row']],'sample model','m:1').sort_values(['row','model','age_Ma'])
assert curves.groupby(['sample','model']).size().eq(val('Summary.curve_grid')).all()
assert len(curves)==val('PPC.grid_rows')
checks=read(X/'grade_check.csv','sample weight alpha')
ladder=summary('mr23','cell_id ladder_steps')
seeds=summary('mr13_pair','cond_id seed_idx')
quant=read(X/'soft_quantiles.csv','regime pair')
pairs=quant.pair.unique().tolist()
timing=summary('mr14','sampler')
def nmf_data():
    x=read(NMF,'sample em')[['sample','em','nmf_archive']]
    y=weights[weights['sample'].isin(ncc)].rename(columns={'weight':'em','mean_new':'new_mean','scan_sd_new':'new_scan_sd','grade_new':'new_grade'})
    out=merge(x,y[['sample','em','new_mean','new_scan_sd','new_grade','lo','hi']],'sample em')
    out['abs_unified']=(out.nmf_archive-out.new_mean).abs()
    out['inside_new_sd']=(out.abs_unified<=out.new_scan_sd).astype(int)
    return out
fig7=nmf_data()


# Read design labels from the registered protocol, kernel and interval columns.
protocol=verified(P/'sim_validation/protocol_sim_validation.md').read_text()
confidence=re.search(r'(\d+%) Wilson',protocol)[1]
assert confidence==re.search(r'(\d+%) Clopper',protocol)[1]
ppc_level=re.search(r'simultaneous (\d+%) ECDF',verified(R/'code/run_mr21.py').read_text())[1]
assert ppc_level==confidence
scale_level=next(c[-2:]+'%' for c in summary('mr12_scaling_slopes') if c.endswith('_ci'+confidence[:-1]))
qlo,qhi=[f'q{round(v*100):02d}' for v in ((1-nom)/2,(1+nom)/2)]
assert all('Central.'+samples[0]+'.S1.'+k in L for k in [qlo,qhi])

