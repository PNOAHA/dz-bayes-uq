"""Rebuild six formal simulation summaries from the released replicate intervals.

The scenario function, aggregations, paired comparisons and decision rules below
are taken directly from code/engine.py and code/summarize.py. This entry point
needs neither a scheduler nor access to individual chain checkpoints.
"""
import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "formal_results_20261226" / "summary"

def check(ok, reason="invalid input"):
    if not ok:
        raise ValueError(reason)

def spec(s):
    check(s in range(1,13))
    return (31,91,111)[(s-1)//4],((.48,.50,.02),(.24,.31,.45))[(s-1)//2%2],(s-1)%2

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


def read_intervals():
    rows = []
    keys = set()
    with (SUMMARY/"intervals.csv").open(newline="",encoding="utf-8") as stream:
        for rec in csv.DictReader(stream):
            row = {k: rec[k] for k in ("mode","grade","grid","keep")}
            for k in ("scenario","rep","k"):
                row[k] = int(rec[k])
            for k in ("mean","sd","error","excluded_mass","truth"):
                row[k] = float(rec[k])
            key = tuple(row[k] for k in ("scenario","rep","k","keep"))
            check(key not in keys, "duplicate interval key")
            keys.add(key)
            check(row["mode"]=="formal" and row["grid"]=="weighted")
            check(row["truth"]==spec(row["scenario"])[1][row["k"]-1])
            for method in ("central","boot","pooled"):
                values = {}
                for field in ("lo","hi","width","hit","truth_below","truth_above"):
                    v = rec[method+"_"+field]
                    if v:
                        values[field] = float(v) if field in ("lo","hi","width") else int(v)
                check(len(values) in (0,6), "partial interval")
                row[method] = values or None
            rows.append(row)
    check(keys == set(itertools.product(range(1,13),range(200),range(1,4),("all","passed"))),
          "incomplete formal grid")
    return rows

def rebuild(out):
    check(not out.resolve().is_relative_to(ROOT.parent.parent), "use a new external directory")
    rows = read_intervals()
    perf = performance(rows)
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
    perf["claims"] = implications
    perf["sensitivity"] = comparisons(rows,False)
    out.mkdir(parents=True)
    for name, records in perf.items():
        path = out/(name+".csv")
        with path.open("x",newline="",encoding="utf-8") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        reference = SUMMARY/path.name
        if path.read_bytes() == reference.read_bytes():
            print(path.name, len(records), "rows, byte match")
            continue
        # Some numerical libraries differ in the last bits of a beta quantile.
        # Retain the calculated numbers. Compare counts and decisions exactly.
        changes = []
        with reference.open(newline="",encoding="utf-8") as f, path.open(newline="",encoding="utf-8") as g:
            for lhs,rhs in zip(csv.reader(f),csv.reader(g),strict=True):
                for col,(a,b) in enumerate(zip(lhs,rhs,strict=True)):
                    if a==b:
                        continue
                    field = list(records[0])[col]
                    check(field=="upper95", "unexpected mismatch in "+name+"."+field)
                    x,y = float(a),float(b)
                    check(abs(x-y)<=4*math.ulp(x), "beta quantile mismatch")
                    changes.append(abs(x-y))
        check(changes, "unexpected CSV formatting difference")
        print(path.name, len(records), "rows,",len(changes),
              "upper95 differences within four ULP, maximum",max(changes))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="fresh directory outside this release")
    rebuild(parser.parse_args().output)
