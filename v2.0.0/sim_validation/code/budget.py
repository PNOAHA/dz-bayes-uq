"""Engineering projection from balanced smoke strata. Never fits a model."""
from engine import *
from observed import observed,times
from run import root,locked
from summarize import records,table,mean,group,wilson
from collections import defaultdict,Counter
from math import sqrt
import csv

def main():
    base=root('smoke')
    dest=safe(base/'timing')
    dest.mkdir(exist_ok=True)
    runs=sorted(base.glob('run_*'))
    configs=[json.loads((p/'config.json').read_bytes()) for p in runs]
    main_idx,=[i for i,c in enumerate(configs) if c['workers']==12 and c['tasks']]
    mainrun=runs[main_idx]
    timing=times()
    wall=timing['wall_parallel_to_last']
    all_events=[(p,json.loads(line)) for p in runs for f in p.glob('worker*.jsonl') for line in f.read_text().splitlines()]
    evt=[e for p,e in all_events if p==mainrun]
    blocks={(*e['d'],e['b']):e for e in evt if e['event']=='block'}
    packs={tuple(e['d']):e for e in evt if e['event']=='compact'}
    check(len(blocks)==144 and len(packs)==24,'wrong scheduling coverage')
    busy=sum(e['elapsed']+e.get('io_s',0) for e in list(blocks.values())+list(packs.values()))
    eta=busy/(12*wall)
    check(.50<eta<=1.001,'timing inconsistency')
    peaks=defaultdict(int)
    for v in blocks.values(): peaks[v['pid']]=max(peaks[v['pid']],v['peak_bytes'])
    cells=[]; tasks=[]; packsizes=[]; audit=0.
    for obj in observed(True):
        d=tuple(obj['d'])
        _,s,r=d
        n,w,g=spec(s)
        B,paired=design(d)
        label='paired' if paired else 'weighted'
        pack=packs.get(d)
        header=dict(scenario=s,n=n,g=g,r=r)
        if pack: packsizes.append(dict(**header,path=label,bytes=pack['bytes'],B=B,compact_s=pack['elapsed'],aggregate_s=pack['aggregate_s']))
        for meta in obj['blocks']:
            b=meta['b']
            event=blocks.get((*d,b))
            if event is None:
                check((s,r,b)==(1,3,0),'unexpected missing timing')
                continue  # one single-worker interrupt probe is not a 12-worker speed measurement
            nr=len(meta['rows'])
            hdr=dict(**header,b=b,path='central' if b<0 else label)
            audit+=meta['audit_s']
            a=meta['rows']
            first=sum(x['first_s'] for x in a)
            extra=sum(x['extra_s'] for x in a)
            extract=sum(x['extract_s'] for x in a)
            misc=meta['elapsed']-meta['bank_s']-first-extra-extract-meta['mix_s']-meta['audit_s']
            check(misc>=-1e-5)
            tasks.append(dict(**hdr,rows=nr,bank=meta['bank_s'],io=event['io_s'],mix=meta['mix_s'],other=misc,
                    first=first,extra=extra,extract=extract,retries=event['redo'],unmet=event['unmet']))
            for x in a:
                cells.append(dict(**hdr,sub=int(x['i'] in Q and x['j'] in Q),first=x['first_s'],extra=x['extra_s'],
                             prep=x['prep_s'],extract=x['extract_s'],redo=int(x['retried']),unmet=int(not x['passed'])))
    table(dest/'task_costs.csv',tasks)
    def stats(a):
        n=len(a)
        retry=[v for v in a if v['redo']]
        return dict(cells=n,redo=len(retry),redo_rate=len(retry)/n,unmet=sum(x['unmet'] for x in a),
                    first_mean=mean(x['first'] for x in a),first_median=np.median([x['first'] for x in a]),
                    first_p95=np.quantile([x['first'] for x in a],.95),extra_per_retry=mean(x['extra'] for x in retry),
                    mean_including_redo=mean(x['first']+x['extra'] for x in a))
    scans=[x for x in cells if x['b']>=0]
    table(dest/'by_scenario.csv',[dict(scenario=s,n=spec(s)[0],g=spec(s)[2],**stats(a)) for (s,),a in sorted(group(scans,'scenario').items())])
    table(dest/'by_n_spectrum.csv',[dict(n=n,g=g,**stats(a)) for (n,g),a in sorted(group(scans,'n','g').items())])
    table(dest/'by_path.csv',[dict(path=p,**stats(a)) for (p,),a in sorted(group(cells,'path').items())])
    table(dest/'packing.csv',packsizes)
    table(dest/'by_repeat.csv',[dict(rep=k,**stats(v)) for (k,),v in sorted(group(scans,'r').items())])
    elapsed0=float((base/'started.txt').read_text())
    measured=dict(wall_12_s=wall,busy_12_s=busy,efficiency=eta,all_scan_timed=len(scans),original_timed=len(cells)-len(scans),
               rate_12=len(cells)/wall,peak_sum_GiB=sum(peaks.values())/2**30,peak_workers=len(peaks),
               first_s=sum(x['first'] for x in tasks),extra_s=sum(x['extra'] for x in tasks),
               bank_s=sum(x['bank'] for x in tasks),hist_s=sum(x['mix'] for x in tasks),extract_s=sum(x['extract'] for x in tasks),
               other_s=sum(x['other'] for x in tasks),io_s=sum(x['io'] for x in tasks),sort_validation_s=audit,
               packing_s=sum(x['compact_s']-x['aggregate_s'] for x in packsizes),
               aggregate_s=sum(x['aggregate_s'] for x in packsizes),elapsed_through_last_commit_s=timing['last_commit']-elapsed0,within_worker_eta=busy/timing['sum_worker_windows'],
               total_checkpoints_bytes=sum(x['bytes'] for x in packsizes))
    atomic(dest/'measured.json',encode(measured),True)
    # Separate n and G strata. Equal weight per truth and outer dataset, using only the two fully paired repeats.
    model=[]
    for phase in ('pretest','formal'):
        path='paired' if phase=='pretest' else 'weighted'
        K=121 if path=='paired' else 25
        for n in [31,91,111]:
            for g in [0,1]:
                fit=[x for x in scans if x['r']<2 and x['n']==n and x['g']==g and (x['path']=='paired' if K==121 else x['sub'])]
                sets=group(fit,'scenario','r')
                def balanced(fn):return mean(mean(fn(x) for x in block) for block in sets.values())
                re=balanced(lambda x:x['redo'])
                first=balanced(lambda x:x['first'])
                extrad=balanced(lambda x:x['extra'])
                source='stratum'
                if re:
                    extra=extrad/re
                else:
                    extra=mean(x['extra'] for x in scans if x['n']==n and x['redo'])
                    source='same_n'
                    if extra is None:
                        extra=mean(x['extra'] for x in scans if x['redo']) or 9*first
                        source='overall_or_9x'
                # Wider of a cluster dispersion term and a binomial reference (engineering stress only).
                rates=defaultdict(list)
                for (s,r),a in sets.items():rates[s].append(mean(x['redo'] for x in a))
                se=sqrt(sum(np.var(a,ddof=1)/len(a) for a in rates.values()))/len(rates)
                N=len(fit)
                lo,hi=wilson(sum(x['redo'] for x in fit),N)
                low=max(0.,min(re-1.96*se,lo))
                high=min(1.,max(re+1.96*se,hi))
                direct=[x for x in tasks if x['n']==n and x['g']==g and x['path']==path]
                orig=[x for x in tasks if x['n']==n and x['g']==g and x['path']=='central']
                packing=[x for x in packsizes if x['path']=='paired' and x['n']==n and x['g']==g]
                # Costs below expressed per scan cell, except the separate central control.
                hist=balanced(lambda x:x['extract'])+mean(x['mix']/K for x in direct)
                bankcost=mean(x['bank']/K for x in direct)
                misc=mean(x['other']/K for x in direct)
                io=mean(x['io']/K for x in direct)
                # Only paired sets completed. Proxy both grids with per-block paired finish timings.
                # This is conservative for a 25-fit block, especially at 100 bootstraps.
                pack=mean((x['compact_s']-x['aggregate_s'])/(x['B']*K) for x in packing)
                agg=mean(x['aggregate_s']/(x['B']*K) for x in packing)
                central=mean(sum(x[v] for v in ['first','extra','extract','other','bank','io']) for x in orig)
                prep=mean(x['prep'] for x in fit if not x['redo'])
                row=dict(phase=phase,n=n,g=g,datasets=len(sets),observed=N,redo_observed=sum(x['redo'] for x in fit),rate=re,
                    rate_low=low,rate_high=high,cluster_se=se,extra_source=source,extra_if_redo=extra,first=first,
                    prep_nonredo=prep,extra=extrad,hist=hist,bank=bankcost,misc=misc,io=io,pack=pack,agg=agg,central_per_set=central,
                    bytes_per_cell=mean(x['bytes']/(x['B']*121+1) for x in packing),K=K)
                model.append(row)
    table(dest/'model.csv',model)
    def cost(ph,reps,B=100,gg=(0,1),case='center'):
        data=[x for x in model if x['phase']==ph and x['g'] in gg]
        scale,eff={'low':(.90,1.),'center':(1.,eta),'high':(1.20,min(.95,eta))}[case]
        pieces=defaultdict(float)
        for x in data:
            # Two truth structures per (n, spectrum) per replicate.
            factor=2*reps*x['K']*B*scale/(3600*12*eff)
            for k in ['first','bank','hist','misc','io','pack','agg']:
                pieces[k]+=x[k]*factor
            pieces['redo']+=x['extra_if_redo']*x[{'low':'rate_low','center':'rate','high':'rate_high'}[case]]*factor
            pieces['central']+=x['central_per_set']*factor/(x['K']*B)
            pieces['step_saving_proxy']+=max(0,x['first']-x['prep_nonredo'])*(2048/4352)*factor
            pieces['disk_GiB']+=x['bytes_per_cell']*(B*x['K']+1)*2*reps/2**30
        pieces['scan_h']=sum(pieces[k] for k in ['first','bank','hist','misc','io','pack','agg','redo'])
        pieces['hours']=pieces['scan_h']+pieces['central']
        pieces['days']=pieces['hours']/24
        return dict(pieces)
    scenarios=[]; totals={}
    for case in ['low','center','high']:
        p=cost('pretest',20,case=case)
        f=cost('formal',200,case=case)
        both={k:p[k]+f[k] for k in p}
        totals[case]=both
        for ph,x in [('pretest',p),('formal',f),('total',both)]:
            scenarios.append(dict(case=case,phase=ph,**x))
    table(dest/'forecast.csv',scenarios)
    pre=cost('pretest',20)['hours']
    formal=cost('formal',200)['hours']
    both=totals['center']['hours']
    options=[('pretest_10',pre-cost('pretest',10)['hours'],1452000),
             ('formal_B50',formal-cost('formal',200,B=50)['hours'],3000000),
             ('formal_100_then_review',formal-cost('formal',100)['hours'],3000000),
             ('pretest_full_only_G1',cost('pretest',20,gg=(0,))['hours']-cost('formal',20,gg=(0,))['hours'],1152000),
             ('formal_150',formal-cost('formal',150)['hours'],1500000),
             ('shorten_initial_to_2304_proxy',totals['center']['step_saving_proxy'],0)]
    table(dest/'options.csv',[dict(option=o,saved_h=h,remaining_h=both-h,scan_cells_saved=cf) for o,h,cf in options])
    print(json.dumps(measured,indent=2))
    for v in scenarios:print(v['case'],v['phase'],v['hours'],v['days'])
    print(options)
if __name__=='__main__':
    with locked(R/'.simulation.lock',True):main()
