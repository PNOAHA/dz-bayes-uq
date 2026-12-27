"""Independent arithmetic checks over every finished smoke checkpoint."""
from engine import *
from observed import observed
from summarize import records,table,group
from run import locked,root
from collections import Counter
from math import fsum,sqrt

def key_hash(*args):
    enc=json.dumps(list(args),separators=(',',':')).encode('utf8')
    return hashlib.sha256(enc).hexdigest()[:32]

def audit():
    testdir=root('smoke')/'summary'
    err=Counter()
    detail=[]; sample=[]; flags=[]; pairs=[]; thin=0
    q={-5:0.11,-3:0.25,0:0.28,3:0.25,5:0.11}
    for obj in observed(True):
        d=tuple(obj['d'])
        mode,s,r=d
        n,w,g=spec(s)
        name0=f'PE-SIM-v1/smoke/s{s:02d}/r{r:03d}'
        ref=obj['blocks'][0]['rows'][0]
        check(ref['bootstrap_idx']==-1)
        scan=[]
        for m in obj['blocks']:
            b=m['b']
            check(m['seed']==key_hash('PE-SIM-v1',*d,*(['data'] if b==-1 else ['boot',b])))
            for row in m['rows']:
                for a in range(int(row['retried'])+1):
                    key=('PE1',20261225,name0,b,row['i'],row['j'],a)
                    col='first_chain_seeds' if not a else 'chain_seeds'
                    check(row[col]==','.join(key_hash(*key,'chain',k) for k in range(8)))
                check(row['training_seed']==key_hash(*key,'train'))
                if b>=0:scan.append(row)
                for when,label in [('first','first_failure'),('last','failure')]:
                    for reason in filter(None,row[label].split(',')):
                        flags.append(dict(when=when,reason=reason,scenario=s,b=b,rep=r))
        hh=dict(scenario=s,n=n,g=g,rep=r)
        detail.append(dict(**hh,complete=bool(obj['results']),grids='both' if r<3 else 'weighted',cells=len(scan),redo=sum(x['retried'] for x in scan),
               unmet=sum(not x['passed'] for x in scan),central_redo=int(ref['retried']),central_unmet=int(not ref['passed'])))
        for item in obj['results']:
            k=item['k']
            is_full=item['grid']=='full'
            label='w_S%d_'%k
            actual=[]
            for row in scan:
                t=1. if is_full else q.get(row['i'],0.)*q.get(row['j'],0.)
                if t and (item['keep']=='all' or row['passed']):actual.append((row,t))
            mass=fsum(a for x,a in actual)
            check(len(actual)==item['cells'])
            if not actual:
                check(item['mean'] is None and item['pooled'] is None)
                continue
            mean0=fsum(x[label+'mean']*a for x,a in actual)/mass
            sd0=sqrt(fsum((x[label+'mean']-mean0)**2*a for x,a in actual)/mass)
            err['mean']=max(err['mean'],abs(mean0-item['mean']))
            err['sd']=max(err['sd'],abs(sd0-item['sd']))
            check(item['grade']==('hard' if sd0<.03 else 'very soft' if sd0>.10 else 'soft'))
            bs=sorted(x[label+'mean'] for x,a in actual if x['i']==x['j']==0)
            def lin(p):
                j,frac=divmod((len(bs)-1)*p,1)
                return bs[int(j)]*(1-frac)+bs[min(int(j)+1,len(bs)-1)]*frac
            if bs:
                err['boot']=max(err['boot'],abs(item['boot']['lo']-lin(.05)),abs(item['boot']['hi']-lin(.95)))
            else: check(item['boot'] is None)
            if ref['passed'] or item['keep']=='all':
                check(item['central']['lo']==ref[label+'q05'] and item['central']['hi']==ref[label+'q95'])
            else: check(item['central'] is None)
            p=item['pooled']
            if min(abs(w[k-1]-p['lo']),abs(w[k-1]-p['hi']))>.5/H:
                check(p['hit']==int(p['lo']<=w[k-1]<=p['hi']),'membership away from bin boundary')
            else: thin+=1
        for (grid,k),rr in group(obj['results'],'grid','k').items():
            x,y=sorted(rr,key=lambda v:v['keep'])
            ok=x['grade'] is not None and y['grade'] is not None
            sample.append(dict(**hh,grid=grid,k=k,excluded=y['excluded_mass'],n_boot_excluded=x['n_boot']-y['n_boot'],
                     abs_mean=abs(y['mean']-x['mean']) if ok else None,abs_sd=abs(y['sd']-x['sd']) if ok else None,
                     flip=int(x['grade']!=y['grade']) if ok else None,
                     pooled_hit_change=int(x['pooled']['hit']!=y['pooled']['hit']) if ok else None,
                     pooled_endpoint=max(abs(x['pooled'][f]-y['pooled'][f]) for f in ['lo','hi']) if ok else None))
    check(max(err.values())<1e-12)
    table(testdir/'diagnostic_by_dataset.csv',detail)
    table(testdir/'exclusion_detail.csv',sample)
    reasons=Counter((v['when'],v['reason']) for v in flags)
    table(testdir/'diagnostic_reasons.csv',[dict(stage=a,reason=b,count=v) for (a,b),v in sorted(reasons.items())],['stage','reason','count'])
    summary=dict(max_abs_crosscheck=dict(err),checked_combinations=2*len(sample),near_endpoint=thin,seed_derivation='ok',
               with_unmet=sum(x['unmet']>0 for x in detail),max_block_dataset=max(detail,key=lambda x:x['unmet']),
               scan_cells=sum(v['cells'] for v in detail),scan_retries=sum(v['redo'] for v in detail),scan_unmet=sum(v['unmet'] for v in detail),
               central_retries=sum(v['central_redo'] for v in detail),central_unmet=sum(v['central_unmet'] for v in detail))
    for key in ['full','weighted']:
        a=[v for v in sample if v['grid']==key and v['flip'] is not None]
        summary[key]=dict(valid=len(a),flips=sum(v['flip'] for v in a),hits_changed=sum(v['pooled_hit_change'] for v in a),
             **{'max_'+f:max(v[f] for v in a) for f in ['abs_mean','abs_sd','excluded','pooled_endpoint']})
    atomic(testdir/'crosscheck.json',encode(summary),True)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    with locked(R/'.simulation.lock',True): audit()
