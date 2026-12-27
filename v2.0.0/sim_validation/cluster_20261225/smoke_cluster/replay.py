"""Predeclared cluster smoke replay. Called only by cluster.py after the Linux/Slurm checks."""
import json
import math
import os
from pathlib import Path
import resource
import socket
import time
from collections import Counter
import engine as e
import run
import core
import stage

ROOT=e.R/'smoke_checks'
REF=stage.SMOKE/'reference'
IDS=[(12,3,-1),(4,0,1)]+[(s,3,0) for s in (1,2,5,8,9,12)]
EXACT='sample_name n_zircons bootstrap_idx i j mean_shift sigma_shift n_steps n_walkers warm alt_start primary base_seed training_seed chain_seeds first_chain_seeds retried passed first_failure failure'.split()
WEIGHTS=[f'w_S{k}_{s}' for k in (1,2,3) for s in ('mean','std','q05','q95')]
SKIP={'attempt_s','prep_s','first_s','extra_s','extract_s','trace_sha'}

def cases():
    stage.verify(REF/'SHA256SUMS.txt',REF)
    refs=json.loads((REF/'cases.json').read_bytes())
    e.check([(c['meta']['d'][1],c['meta']['d'][2],c['meta']['b']) for c in refs]==IDS,'sample list')
    return refs

def folder(n,job,rank):
    e.check(n in (1,32) and str(job).isdigit() and 0<=rank<n,'smoke keys')
    return e.safe(ROOT/f'n{n}-{job}'/f'rank{rank:02}')

def affinity():
    ids=[]
    for cpu in sorted(os.sched_getaffinity(0)):
        path=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        ids.append(tuple(int((path/key).read_text()) for key in ('physical_package_id','core_id')))
    e.check(len(set(ids))==1,'bind each task to one physical core')
    return ids[0]

def replay(n,job,rank,sig):
    out=folder(n,job,rank)
    refs=cases()
    core_id=affinity()
    out.mkdir(parents=True,exist_ok=False)
    blocks=[]
    start=time.monotonic_ns()
    for t,c in enumerate(refs):
        d=tuple(c['meta']['d'])
        b=c['meta']['b']
        a,z=e.generate(d)
        age,_=e.resample(d,b)
        before=time.monotonic_ns()
        m,h=e.block(d,b)
        path=out/f'{t}.npz'
        core.save(path,d,b,sig,m,h)
        core.read_at(path,d,b,sig)
        blocks.append(dict(original=a.tolist(),labels=(z+1).tolist(),age=age.tolist(),
                           data_seed=f"{e.seed(d,'data'):032x}",sec=(time.monotonic_ns()-before)*1e-9))
    rec=dict(start=start,end=time.monotonic_ns(),host=socket.gethostname(),core=core_id,
             job=job,n=n,rank=rank,sig=sig,criteria=stage.CRITERIA,blocks=blocks,
             peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    core.write_new(out/'timing.seal',e.seal(e.encode(rec)))
    print('smoke committed',n,job,rank,core_id,(rec['end']-start)*1e-9,flush=True)

def same(a,b):
    return type(a) is type(b) and a==b

def delta(a,b):
    e.check(len(a)==len(b)>0 and all(math.isfinite(v) for v in a+b),'age length or value')
    return max(abs(x-y) for x,y in zip(a,b))

def compare_block(ref,meta,info,baseline,tag,errors,counts,details):
    old=ref['meta']
    d=tuple(old['d'])
    b=old['b']
    def test(ok,key):
        if not ok:
            errors.append([*tag,key])
    for key in ('d','b','seed','index_sha'):
        test(same(meta[key],old[key]),key)
    for key in ('data_seed','labels'):
        test(same(info[key],ref[key]),key)
    for key in ('original','age'):
        diff=delta(info[key],ref[key])
        test(diff<=1e-10,key)
        counts['max_'+key]=max(counts['max_'+key],diff)
    test(e.sha(e.data_bytes(info['age']))==meta['age_sha'],'captured age')
    test(meta['age_sha']==baseline['age_sha'],'Linux age_sha')
    counts['equal_mac_age_sha']+=int(meta['age_sha']==old['age_sha'])
    test(meta['audit']==old['audit']==[] and meta.keys()==old.keys(),'block fields')
    for row,x,y in zip(meta['rows'],old['rows'],baseline['rows'],strict=True):
        i,j=x['i'],x['j']
        key=[*tag,i,j]
        counts['cells']+=1
        counts['retry']+=row['retried']
        counts['unmet']+=not row['passed']
        counts['equal_mac_trace_sha']+=row['trace_sha']==x['trace_sha']
        if row.keys()!=x.keys():
            errors.append([*key,'row fields'])
        wrong=[k for k in EXACT if not same(row[k],x[k])]
        if wrong:
            errors.append([*key,'different fields',wrong])
        if row['trace_sha']!=y['trace_sha']:
            errors.append([*key,'Linux trace_sha'])
        errs={}
        for k in WEIGHTS:
            a,v=row[k],x[k]
            if type(a) not in (float,int) or not math.isfinite(a) or not math.isfinite(v):
                errors.append([*key,k,'nonfinite'])
                continue
            err=abs(a-v)
            errs[k]=err
            counts['max_weight']=max(counts['max_weight'],err)
            if err>1e-10+1e-10*abs(v):
                errors.append([*key,k,a,v])
        diag={}
        for k in sorted(row.keys()-SKIP-set(EXACT)-set(WEIGHTS)):
            if k in x and not same(row[k],x[k]):
                diag[k]=(row[k]-x[k]) if type(x[k]) in (int,float) and type(row[k]) in (int,float) else [x[k],row[k]]
        details.append(dict(key=key,status=[row[k] for k in ('retried','passed','first_failure','failure')],
                      abs_errors=errs,mac_trace=x['trace_sha'],linux_trace=row['trace_sha'],
                      diagnostic_changes=diag,first_training_seed='%032x'%e.env.seed(e.BASE,e.name(d),b,i,j,0,'train')))

def estimate(M,T1,T32):
    e.check(all(math.isfinite(x) and x>0 for x in (M,T1,T32)),'invalid timing')
    factor=T32/M
    def table(f):
        return {str(c):dict(pretest=98.8*12*f/c,formal=212.3*12*f/c,total=311.1*12*f/c)
                for c in (500,1000,1500)}
    return dict(M=M,T1=T1,T32=T32,single_per_s=272/T1,node_per_s=32*272/T32,
                speedup=32*T1/T32,factor=factor,hours=table(factor),equal_core_hours=table(1))

def evaluate(jobs,sig,report=None):
    one,full=jobs
    e.check(one!=full,'distinct allocations required')
    refs=cases()
    errors,baseline,details,times=[],[],[],[]
    stats=Counter()
    T={}
    for n,job in ((1,one),(32,full)):
        starts,ends,hosts,cores=[],[],set(),set()
        for rank in range(n):
            root=folder(n,job,rank)
            a=json.loads(e.unseal(root/'timing.seal'))
            e.check((a['n'],a['job'],a['rank'],a['sig'],a['criteria'])==(n,job,rank,sig,stage.CRITERIA),'timing identity')
            hosts.add(a['host'])
            cores.add(tuple(a['core']))
            starts.append(a['start'])
            ends.append(a['end'])
            times.append({**{k:v for k,v in a.items() if k!='blocks'},'path_seconds':[v['sec'] for v in a['blocks']]})
            for t,(ref,info) in enumerate(zip(refs,a['blocks'],strict=True)):
                d,b=tuple(ref['meta']['d']),ref['meta']['b']
                meta=core.read_at(root/f'{t}.npz',d,b,sig)
                if n==1:
                    baseline.append(meta)
                compare_block(ref,meta,info,baseline[t],[n,rank,*d[1:],b],errors,stats,details)
        e.check(len(hosts)==1 and len(cores)==n and max(starts)<min(ends),'placement or overlap')
        T[n]=(max(ends)-min(starts))*1e-9
    e.check(stats['cells']==33*272,'incomplete replay')
    result=dict(signature=sig,criteria=stage.CRITERIA,jobs=jobs,stats=dict(stats),errors=errors,passed=not errors)
    if not errors:
        result['estimate']=estimate(sum(c['meta']['elapsed'] for c in refs),T[1],T[32])
    if report:
        core.write_new(report/'detail.json.z',e.seal(e.zlib.compress(e.encode(details),1)))
        core.write_new(report/'timings.json',e.encode(times))
        core.write_new(report/'report.json',e.encode(result))
        print(json.dumps({**result,'errors':errors[:10]},indent=2))
    e.check(not errors,f'{len(errors)} smoke differences outside criteria')
    return result

def compare(jobs,job,sig):
    path=e.safe(ROOT/f'compare-{job}')
    path.mkdir(parents=True,exist_ok=False)
    e.atomic(ROOT/'latest.json',e.encode(dict(id=job,jobs=jobs)),replace=True)
    evaluate(jobs,sig,path)

def approved(sig):
    rec=json.loads(e.safe(ROOT/'latest.json').read_bytes())
    e.check(rec['id'].isdigit(),'compare id')
    p=e.safe(ROOT/('compare-'+rec['id'])/'report.json')
    # Recompute from the sealed blocks, not a user-editable pass flag.
    e.check(evaluate(rec['jobs'],sig)==json.loads(p.read_bytes()),'changed smoke comparison')
    return e.sha(p)
