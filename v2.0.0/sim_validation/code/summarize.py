"""Aggregate only a complete, homogeneous stage. No fit is started here."""
from engine import *
from run import root,final,readfinal,locked
from collections import defaultdict
from scipy.stats import beta
import argparse,csv,math,itertools

def table(path,rows,fields=None):
    safe(path)
    a=io.StringIO()
    writer=csv.DictWriter(a,fieldnames=fields or list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,a.getvalue().encode(),True)

def records(mode):
    sig=signature()
    check(json.loads((root(mode)/'manifest.json').read_bytes())==sig,'stage signature')
    key=sha(encode(sig))
    for r in range(REPS[mode]):
        for s in range(1,13):
            d=(mode,s,r)
            obj=readfinal(d,key)
            for v in obj['results']:
                check([v['mode'],v['scenario'],v['rep']]==list(d),'cross-mode contamination')
            yield obj

def group(rows,*fields):
    a=defaultdict(list)
    for r in rows: a[tuple(r[f] for f in fields)].append(r)
    return a

def mean(xs):
    v=list(xs)
    return float(np.mean(v)) if v else None

def rate(x,n): return x/n if n else None

def wilson(f,n):
    if not n: return None,None
    z=1.959963984540054
    p=f/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    return max(0.,mid-rad),min(1.,mid+rad)

def upper(f,h):
    return None if h==0 else (1. if f==h else float(beta.ppf(.95,f+1,h-f)))

def coverage_status(lo,hi):
    if lo is None:return 'missing'
    if lo>=.85 and hi<=.95: return 'within_band'
    if hi<.85: return 'below_band'
    if lo>.95: return 'above_band'
    return 'inconclusive'

def performance(rows):
    grade_rows=[]; intervals=[]; risks=[]; contrasts=[]
    for (mode,s,k,grid,keep),rr in sorted(group(rows,'mode','scenario','k','grid','keep').items()):
        n,w,g=spec(s)
        head=dict(mode=mode,scenario=s,n=n,spectrum='G%d'%g,k=k,truth=w[k-1],grid=grid,keep=keep)
        valid=[r for r in rr if r['grade'] is not None]
        N=len(valid)
        for grade0 in ['all','hard','soft','very soft']:
            sub=[r for r in valid if r['grade']==grade0 or grade0=='all']
            errors=np.array([r['error'] for r in sub])
            grade_rows.append(dict(**head,grade=grade0,planned=len(rr),valid=N,count=len(sub),frequency=rate(len(sub),N),
               bias=mean(errors),mae=mean(abs(errors)),rmse=np.sqrt(mean(errors**2)) if len(sub) else None,
               abs_p90=np.quantile(abs(errors),.9) if len(sub) else None,
               mean_excluded_mass=mean(r['excluded_mass'] for r in sub),
               **{m+'_coverage':mean(r[m]['hit'] for r in sub if r[m]) for m in ('central','boot','pooled')}))
        hard=[r for r in valid if r['grade']=='hard']
        h=len(hard)
        for delta in [.03,.05,.10]:
            f=sum(abs(r['error'])>delta for r in hard)
            bound=upper(f,h)
            verdict='missing' if not h else ('small_h' if h<50 else ('supported' if bound<=.10 else 'not_supported'))
            risks.append(dict(**head,delta=delta,valid=N,hard=h,hard_rate=rate(h,N),false_hard=f,joint=rate(f,N),conditional=rate(f,h),
                   upper95=bound,decision=verdict if mode=='formal' and delta==.05 else 'descriptive',
                   stronger_5pct=(h>=50 and bound<=.05) if mode=='formal' and delta==.05 else None))
        for method in ['central','boot','pooled']:
            sub=[v[method] for v in rr if v[method]]
            hits=sum(v['hit'] for v in sub)
            den=len(sub)
            p=rate(hits,den)
            lo,hi=wilson(hits,den)
            intervals.append(dict(**head,method=method,planned=len(rr),valid=den,hits=hits,coverage=p,
                mcse=math.sqrt(p*(1-p)/den) if den else None,wilson_lo=lo,wilson_hi=hi,
                truth_below=sum(v['truth_below'] for v in sub),truth_above=sum(v['truth_above'] for v in sub),
                mean_width=mean(v['width'] for v in sub),flag_outside=not .85<=p<=.95 if den else None,
                excludes90=not lo<=.90<=hi if den else None,
                verdict=coverage_status(lo,hi) if mode=='formal' and method=='pooled' else 'descriptive'))
        for a,b in [('pooled','central'),('pooled','boot'),('boot','central')]:
            pairs=[(r[a],r[b]) for r in rr if r[a] and r[b]]
            diff=[x['hit']-y['hit'] for x,y in pairs]
            contrasts.append(dict(**head,method1=a,method2=b,pairs=len(pairs),delta_coverage=mean(diff),
               mcse_paired=np.std(diff,ddof=1)/np.sqrt(len(diff)) if len(diff)>1 else None,
               only_first=diff.count(1),only_second=diff.count(-1),delta_width=mean(x['width']-y['width'] for x,y in pairs)))
    return {'estimation':grade_rows,'coverage':intervals,'hard_risk':risks,'paired_methods':contrasts}

def comparisons(rows,grid=True):
    key='grid' if grid else 'keep'
    other='keep' if grid else 'grid'
    first,second=('full','weighted') if grid else ('all','passed')
    ans=[]
    for (mode,s,r,k,c),rr in sorted(group(rows,'mode','scenario','rep','k',other).items()):
        a={z[key]:z for z in rr}
        if first not in a: continue
        check(set(a)=={first,second} and len(rr)==2,'unpaired data')
        x,y=a[first],a[second]
        def hard_bad(z): return z['grade']=='hard' and abs(z['error'])>.05
        ok=all(z['grade'] and z['pooled'] for z in (x,y))
        row=dict(mode=mode,scenario=s,rep=r,k=k,**{other:c},valid=int(bool(ok)),
                 first_grade=x['grade'],second_grade=y['grade'],
                 same_central=int(x['central']==y['central'] and x['central'] is not None),
                 same_boot=int(x['boot']==y['boot'] and x['boot'] is not None),
                 d_mean=y['mean']-x['mean'] if ok else None,d_sd=y['sd']-x['sd'] if ok else None,
                 flip=int(x['grade']!=y['grade']) if ok else None,
                 false_hard_change=int(hard_bad(x)!=hard_bad(y)) if ok else None)
        for f in ('lo','hi','width','hit'):
            row['d_pool_'+f]=y['pooled'][f]-x['pooled'][f] if ok else None
        ans.append(row)
    return ans

def bridge(rows):
    ans=[]
    for (mode,s,k,keep),rr in sorted(group(rows,'mode','scenario','k','keep').items()):
        pairs=[x for x in rr if x['valid']]
        mx={f:max((abs(v[f]) for v in pairs),default=None) for f in ['d_mean','d_sd','d_pool_lo','d_pool_hi','d_pool_width']}
        grade_diff=sum(v['flip'] for v in pairs)
        bad_diff=sum(v['false_hard_change'] for v in pairs)
        coverage_diff=sum(abs(v['d_pool_hit']) for v in pairs)
        match=all(v['same_central'] and v['same_boot'] for v in pairs)
        passed=(len(pairs)==len(rr)==20 and match and max(grade_diff,bad_diff,coverage_diff)<=1 and
                mx['d_mean']<=.005 and mx['d_sd']<=.005 and max(mx['d_pool_'+f] for f in ['lo','hi','width'])<=.01)
        ans.append(dict(mode=mode,scenario=s,k=k,keep=keep,pairs=len(pairs),**{'max_abs_'+k:v for k,v in mx.items()},
                 flips=grade_diff,false_hard_changes=bad_diff,coverage_changes=coverage_diff,controls_identical=match,
                 passed=passed if mode=='pretest' else None))
    return ans

def real_ok():
    p=R/'weighted_grid_recheck'
    a=json.loads((p/'summary.json').read_bytes())
    check(a['protocol_sha256']==signature()['protocol'] and a['grid45_sha256']==sha(p/'grid45.csv'),'real check fingerprint')
    with (p/'grid45.csv').open() as f: rows=list(csv.DictReader(f))
    return a['pass_real'] and len(rows)==45 and all(float(z['abs_mean'])<=.005 and float(z['abs_sd'])<=.005 and int(z['flip'])==0 for z in rows)

def confirm_bridge():
    """Rebuild gate from actual completed pretest checkpoints. Never trust an editable pass flag."""
    check(real_ok(),'real paired check failed')
    rows=[v for obj in records('pretest') for v in obj['results']]
    stats=bridge(comparisons(rows))
    check(len(stats)==72 and all(v['passed'] for v in stats),'pretest paired check failed')

def flatten(v):
    row={k:x for k,x in v.items() if k not in ('central','boot','pooled')}
    for m in ('central','boot','pooled'):
        for f in ('lo','hi','width','hit','truth_below','truth_above'):
            row[m+'_'+f]=v[m][f] if v[m] else None
    return row

def summarize(mode,observed_only=False):
    if observed_only:
        from observed import observed
        check(mode=='smoke','observed-only is forbidden for primary analyses')
    start=clock()
    path=safe(root(mode)/'summary')
    path.mkdir(exist_ok=True)
    rows=[]; exacts=[]; blocks=[]; cells=[]; unmet=[]; sums=[]
    for obj in (observed(True) if observed_only else records(mode)):
        rows.extend(obj['results'])
        _,s,r=obj['d']
        n,w,g=spec(s)
        B,paired=design(obj['d'])
        for meta in obj['blocks']:
            b=meta['b']
            blockrows=meta['rows']
            exacts.extend(meta['audit'])
            first=sum(v['first_s'] for v in blockrows)
            redo=sum(v['extra_s'] for v in blockrows)
            extract=sum(v['extract_s'] for v in blockrows)
            header=dict(mode=mode,scenario=s,n=n,spectrum='G%d'%g,rep=r,b=b,kind='central' if b<0 else ('paired' if paired else 'weighted'))
            blocks.append(dict(**header,pid=meta['pid'],end=meta['end'],elapsed=meta['elapsed'],audit_s=meta['audit_s'],
               bank_s=meta['bank_s'],mix_s=meta['mix_s'],first_s=first,extra_s=redo,extract_s=extract,rows=len(blockrows),
               retries=sum(v['retried'] for v in blockrows),unmet=sum(not v['passed'] for v in blockrows)))
            for v in blockrows:
                if mode!='smoke' and v['passed']:continue
                entry=dict(**header,**{k:v[k] for k in ('i','j','first_s','extra_s','extract_s','retried','passed','first_failure','failure',
                    'n_steps','rhat','bulk','tail','weight_gap','mass_gap','trace_sha')})
                if mode=='smoke': cells.append(entry)
                if not v['passed']: unmet.append(entry)
        sums.append(dict(mode=mode,scenario=s,rep=r,paired=paired,B=B,committed_B=sum(m['b']>=0 for m in obj['blocks']),
                         complete=bool(obj['results']),aggregate_s=obj['aggregate_s'],bytes=final(obj['d']).stat().st_size if obj['results'] else None))
    nscan=sum(x['rows'] for x in blocks if x['b']>=0)
    if observed_only:
        check(nscan==10585 and len(rows)==288 and len(blocks)==145,'unexpected interrupted subset')
    else:
        check(nscan==dict(smoke=14868,pretest=2904000,formal=6000000)[mode],'missing scans')
    table(path/'datasets.csv',sums)
    table(path/'blocks.csv',blocks)
    table(path/'intervals.csv',list(map(flatten,rows)))
    table(path/'unmet.csv',unmet,list(entry) if mode=='smoke' or unmet else ['mode','scenario','rep','b','i','j','failure'])
    if cells: table(path/'cells.csv',cells)
    if exacts: table(path/'exact_cdf.csv',exacts)
    for k,v in performance(rows).items(): table(path/(k+'.csv'),v)
    table(path/'sensitivity.csv',comparisons(rows,False))
    status=None
    if mode!='formal':
        pairs=comparisons(rows)
        stats=bridge(pairs)
        table(path/'grid_pairs.csv',pairs)
        table(path/'bridge.csv',stats)
        if mode=='pretest': status=real_ok() and len(stats)==72 and all(r['passed'] for r in stats)
    if mode=='formal':
        # Collapse the two fit-inclusion policies conservatively at the claim level.
        perf=performance(rows)
        implications=[]
        def get(metric,aux):
            return {(r['scenario'],r['k'],r['keep']):r for r in perf[metric] if aux(r)}
        cov=get('coverage',lambda r:r['method']=='pooled')
        risk=get('hard_risk',lambda r:r['delta']==.05)
        for s,k in itertools.product(range(1,13),range(1,4)):
            a,b=[cov[s,k,z]['verdict'] for z in ('all','passed')]
            c,e=[risk[s,k,z]['decision'] for z in ('all','passed')]
            implications.append(dict(scenario=s,k=k,pooled_main=a,pooled_subset=b,pooled=a if a==b else 'sensitive',
                          risk_main=c,risk_subset=e,risk=c if c==e else 'sensitive'))
        table(path/'claims.csv',implications)
    out=dict(mode=mode,observed_only=observed_only,complete_sets=sum(x['complete'] for x in sums),scan=nscan,central=sum(x['b']==-1 for x in blocks),redo=sum(b['retries'] for b in blocks),unmet=len(unmet),
             bridge_pass=status,seconds=clock()-start)
    atomic(path/'status.json',encode(out),True)
    print(out)
if __name__=='__main__':
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--mode',choices=MODES,required=True)
    ap.add_argument('--observed-only',action='store_true')
    a=ap.parse_args()
    with locked(R/'.simulation.lock',True): summarize(a.mode,a.observed_only)
