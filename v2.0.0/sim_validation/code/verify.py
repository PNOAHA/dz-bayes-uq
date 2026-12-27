"""Deterministic consistency tests. No sampler is launched."""
from engine import *
from run import schedule,root,locked
from summarize import records,upper,wilson,bridge,comparisons,performance,real_ok
from observed import observed
from collections import Counter
import signal

def test():
    counts={}
    for mode in MODES:
        scans=original=0
        for d,b in schedule(mode):
            if b<0: original+=1
            else: scans+=121 if design(d)[1] else 25
        counts[mode]=(scans,original)
    check(counts==dict(smoke=(14868,48),pretest=(2904000,240),formal=(6000000,2400)))
    check(len(set(Q))==5 and sum(Q.values())==100)
    check([grade(z) for z in (.029999,.03,.1,.100001)]==['hard','soft','soft','very soft'])
    check(real_ok())
    check(upper(0,0) is None and abs(upper(0,59)-(1-.05**(1/59)))<1e-12 and upper(5,5)==1)
    check(wilson(0,0)==(None,None) and wilson(180,200)[0]>.84)
    seeds=set()
    for s in range(1,13):
        for mode in MODES:
            d=(mode,s,0)
            seeds.add(seed(d,'data'))
            seeds.update(seed(d,'boot',b) for b in range(3))
            for a in (0,1):
                seeds.add(env.seed(BASE,name(d),0,0,0,a,'train'))
                seeds.update(env.seed(BASE,name(d),0,0,0,a,'chain',c) for c in range(8))
    check(len(seeds)==12*3*22,'cross-stage collisions')
    # Unequal lengths, equal component mass, atoms exactly on the truth and endpoints.
    truth=(.48,.50,.02)
    w0=np.tile(np.array(truth),(L//8,1))
    w1=np.tile(np.array([.8,.1,.1]),(L,1))
    w2=np.tile(np.array([0.,0.,1.]),(L//8,1))
    raw=[(-5,-5,w0),(0,0,w1),(5,3,w2)]
    audit=[]
    for key in ['full','weighted']:
        h=sum(histogram(w,truth)*factor(key,i,j) for i,j,w in raw)
        bad=histogram(w1,truth)*factor(key,0,0)
        audit.extend(exact(raw,truth,key,h))
        audit.extend(exact([raw[0],raw[2]],truth,key,h-bad))
    check(quant(histogram(w0,truth)[0])['hit']==1)
    # Pretest and formal gates can be tested with artificial, known answers without scheduling a single fit.
    fake=[]
    for r in range(20):
        for grid in ('full','weighted'):
            v=dict(lo=.005,hi=.06,hit=1,truth_below=0,truth_above=0,width=.055)
            fake.append(dict(mode='fixture',scenario=2,rep=r,k=3,keep='all',grid=grid,grade='hard',mean=.02,sd=.01,
                             central=v,boot=v,pooled=v,error=0.,excluded_mass=0.))
    pairing=comparisons(fake)
    for z in pairing:z['mode']='pretest'
    check(bridge(pairing)[0]['passed'])
    pairing[0]['d_sd']=.005001
    check(not bridge(pairing)[0]['passed'])
    for z in fake:z.update(mode='formal',grade='soft')
    check(all(x['conditional'] is None for x in performance(fake)['hard_risk']))
    # Directly exercise all-unmet and central-unmet handling with counts, including re-normalization.
    d=('smoke',1,0)
    central={'bootstrap_idx':-1,'passed':False,**{f'w_S{k}_q{q}':v for k in range(1,4) for q,v in [('05',.01),('95',.7)]}}
    rows=[central]
    hist={}
    for k in groups(True):
        hist[k]=np.zeros((3,H+2),np.int64)
        hist[k+'_bad']=np.zeros_like(hist[k])
    hc=histogram(w0,truth)
    for b in range(3):
        for i,j in FULL:
            rows.append(dict(i=i,j=j,passed=False,retried=False,**{f'w_S{m+1}_{key}':val for m,v in enumerate(truth) for key,val in [('mean',v),('std',0.)]}))
    for k in groups(True):
        hist[k]=hc*3*(121 if k=='full' else 10000)
        hist[k+'_bad']=hist[k].copy()
    fixture=results(d,rows,hist)
    check(all(x['mean'] is None and x['boot'] is None and x['central'] is None and x['pooled'] is None for x in fixture if x['keep']=='passed'))
    rows[1]['passed']=True
    for k in groups(True):hist[k+'_bad']-=hc*factor(k,-5,-5)
    subset=results(d,rows,hist)
    check(all(x['cells']==1 and x['sd']==0 and x['pooled']['hit'] and x['boot'] is None and x['central'] is None for x in subset if x['keep']=='passed'))
    return dict(plan_counts=counts,seed_count=len(seeds),mixed_length_checks=len(audit),
                mixed_max_error=max(x['max_error'] for x in audit),mixed=audit,
                grade_boundaries=True,zero_denominator=True,all_unmet=True,subset=True,bridge_fixtures=True)

def main():
    path=root('smoke')
    t=time.time()
    out=test()
    logs=sorted(path.glob('run_*'))
    events=[json.loads(line) for d in logs for f in d.glob('worker*.jsonl') for line in f.read_text().splitlines()]
    blocks=[e for e in events if e['event']=='block']
    starts=[e for e in events if e['event']=='start']
    skips=[e for e in events if e['event']=='skip_block']
    check(len(skips)==1 and skips[0]['sha']==min(blocks,key=lambda v:v['time'])['sha'])
    check(len({(*e['d'],e['b']) for e in blocks})==len(blocks)==145)
    check(all(set(x['threads'].values())=={'1'} for x in starts))
    check(len([x for x in events if x['event']=='planned_interrupt'])==1)
    check(not any(x for x in events if x['event']=='exception'))
    out.update(skip_sha=skips[0]['sha'],skip_count=len(skips),unique_blocks=len(blocks),all_single_thread=True,
               completed_skips=max(json.loads((d/'config.json').read_text())['skip_complete'] for d in logs))
    audits=[]; seen=set(); retries=[]; unmatched=[]; ordinary=[]
    for obj in observed(True):
        d=tuple(obj['d'])
        a,z=generate(d)
        check(np.array_equal(a,obj['ages']) and np.array_equal(z+1,obj['labels']))
        for meta in obj['blocks']:
            b=meta['b']
            audits.extend(meta['audit'])
            for row in meta['rows']:
                i,j=row['i'],row['j']
                args=(d,b,i,j)
                if b>=0:
                    if not row['passed']: unmatched.append(args)
                    elif row['retried']: retries.append(args)
                    else: ordinary.append(args)
                for turn,skey in enumerate(['first_chain_seeds','chain_seeds'] if row['retried'] else ['first_chain_seeds']):
                    base=(BASE,name(d),b,i,j,turn)
                    ids=[env.seed(*base,'chain',u) for u in range(8)]
                    check(','.join('%032x'%v for v in ids)==row[skey],'saved chain seeds')
                    for v in ids+[env.seed(*base,'train')]:
                        check(v not in seen,'duplicated seed')
                        seen.add(v)
    check(len(audits)==6 and max(x['max_error'] for x in audits)<=.5/H)
    out.update(real_cdf_checks=len(audits),real_cdf_max_error=max(x['max_error'] for x in audits),unique_fit_seeds=len(seen))
    out['replay']='data, resampling, training and chain seeds only; no additional sampling after the time limit'
    out['original_retained_digest']=next(observed())['blocks'][1]['rows'][0]['trace_sha']
    out.update(end=time.time(),elapsed=time.time()-t,analysis_only=True)
    atomic(path/'verification.json',encode(out),True)
    print(json.dumps({k:v for k,v in out.items() if k!='mixed'},indent=2))
if __name__=='__main__':
    with locked(R/'.simulation.lock',True):
        signal.setitimer(signal.ITIMER_REAL,120)
        main()
