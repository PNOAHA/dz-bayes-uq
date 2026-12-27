"""Read-only inventory of a stopped smoke. Never promote incomplete sets to paired results."""
from engine import *
from run import root, readfinal, readpart, part, final
from collections import Counter
from datetime import datetime

def observed(all_blocks=False):
    base=root('smoke')
    sig=signature()
    check(json.loads((base/'manifest.json').read_bytes())==sig,'smoke signature')
    key=sha(encode(sig))
    for r in range(REPS['smoke']):
        for s in range(1,13):
            d=('smoke',s,r)
            if final(d).exists():
                obj=readfinal(d,key)
                check(all((x['mode'],x['scenario'],x['rep'])==d for x in obj['results']))
                check(r in [0,1],'unexpected balanced subset')
                yield obj
            elif all_blocks:
                blocks=[readpart(d,b,key)[0] for b in range(-1,design(d)[0]) if part(d,b).exists()]
                if blocks:
                    a,z=generate(d)
                    yield dict(d=list(d),ages=a.tolist(),labels=(z+1).tolist(),blocks=blocks,results=[],aggregate_s=None)

def logdata():
    base=root('smoke')
    runs=sorted(base.glob('run_*'))
    configs=[json.loads((d/'config.json').read_bytes()) for d in runs]
    mainrun,=[d for d,c in zip(runs,configs) if c['workers']==12 and c['tasks']]
    logs=[(d,json.loads(line)) for d in runs for f in sorted(d.glob('worker*.jsonl')) for line in f.read_text().splitlines()]
    return mainrun,logs

def times():
    b=root('smoke')
    main,logs=logdata()
    init=float((b/'started.txt').read_text())
    start=json.loads((main/'config.json').read_bytes())['start']
    secs=lambda x:datetime.strptime(x[:25],'%Y-%m-%d %H:%M:%S %z').timestamp()
    sleep,wake=map(secs,(b/'sleep_evidence.txt').read_text().splitlines())
    stop=secs('2026-12-25 14:15:32 +0800')
    ends={}
    for d,v in logs:
        if d==main:
            check(v['time']<sleep,'post-sleep commit')
            ends[v['pid']]=max(ends.get(v['pid'],0),v['time'])
    end=max(ends.values())
    return dict(start=init,parallel_start=start,last_commit=end,wall_parallel_to_last=end-start,
        sum_worker_windows=sum(t-start for t in ends.values()),sleep=sleep,wake=wake,stop_command=stop,
        natural_s=stop-init,suspended_s=wake-sleep,awake_s=stop-init-(wake-sleep),
        before_sleep_s=sleep-init,post_wake_s=stop-wake,exit_status=143)

if __name__=='__main__':
    path=root('smoke')
    metrics=times()
    objs=list(observed(True))
    check(len(objs)==48 and sum(bool(v['results']) for v in objs)==24)
    keys={(tuple(v['d']),b['b']) for v in objs for b in v['blocks']}
    main,logs=logdata()
    logkeys=[(tuple(v['d']),v['b']) for d,v in logs if v['event']=='block']
    check(len(logkeys)==len(keys)==145 and set(logkeys)==keys,'journal mismatch')
    metrics.update(committed=len(keys),planned_blocks=228,complete=24,partial=24,planned_sets=48,
        mode='smoke',planned_fits=14916,committed_fits=sum(len(b['rows']) for v in objs for b in v['blocks']))
    atomic(path/'observed_status.json',encode(metrics),True)
    print(json.dumps(metrics,indent=2))
