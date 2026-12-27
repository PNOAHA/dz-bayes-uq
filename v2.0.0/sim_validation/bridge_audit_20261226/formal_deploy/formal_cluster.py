"""Paper E formal v1. Staged node operations only. See provenance/cluster.diff."""
import json
import os
from pathlib import Path
import resource
import socket
import sys
import time
from argparse import Namespace
import stage
import formal_gate

def grid():
    job=os.environ['SLURM_JOB_ID']
    rank=int(os.environ['SLURM_PROCID'])
    n=int(os.environ['SLURM_NTASKS'])
    stage.require(job.isdigit() and 0<=rank<n and int(os.environ['SLURM_JOB_NUM_NODES'])==1,'Slurm step required')
    return job,rank,n

def check_manifest(mode):
    path=e.safe(run.root(mode)/'manifest.json')
    e.check(json.loads(path.read_bytes())==info['signature'],'wrong manifest')

def sealed(path):
    return json.loads(e.unseal(path))

def initialize(path,obj):
    if not e.safe(path).exists():
        core.write_new(path,e.seal(e.encode(obj)))
    e.check(sealed(path)==obj,'stale '+str(path))

def check_node():
    e.check(n==rank+1==1,'one task')
    replay.affinity()
    replay.cases()
    p=e.R/f'.check-{job}'
    e.atomic(p,e.seal(b'link-test'))
    e.check(e.unseal(p)==b'link-test')
    e.atomic(p,e.seal(b'rename-test'),replace=True)
    e.check(e.unseal(p)==b'rename-test')
    initialize(e.R/'node_check.seal',info)
    print(json.dumps(info),socket.gethostname(),sys.version,e.env.pa.__version__,flush=True)
    e.np.show_config()
    e.scipy.show_config()

def snapshot(mode):
    check_manifest(mode)
    root=run.root(mode)
    summary=e.safe(root/'summary')
    status=json.loads(e.safe(summary/'status.json').read_bytes())
    sets=12*e.REPS[mode]
    e.check(status['mode']==mode and status['observed_only'] is False and
            status['complete_sets']==status['central']==sets and
            status['scan']==sets*100*25,'incomplete summary')
    files=[run.final((mode,s,r)) for r in range(e.REPS[mode]) for s in range(1,13)]
    files.extend(sorted(p for p in summary.iterdir() if p.is_file() and not p.name.startswith('.')))
    return dict(signature=sig,mode=mode,files={str(p.relative_to(root)):stage.digest(e.safe(p)) for p in files})

def prepare(mode,authorization):
    e.check(mode=='formal' and authorization=='APPROVED-PAPER-E-FORMAL','missing explicit authorization')
    smoke=replay.approved(sig)
    proof=formal_gate.verify()
    # The unchanged guard re-enters the same verifier via summarize.confirm_bridge().
    run.guard(Namespace(mode=mode,authorize=authorization,probe=False))
    base=run.root(mode)
    base.mkdir(exist_ok=True)
    manifest=e.safe(base/'manifest.json')
    if not manifest.exists():
        e.atomic(manifest,e.encode(info['signature']))
    check_manifest(mode)
    initialize(base/'approval.seal',dict(mode=mode,signature=sig,smoke=smoke,**proof))
    ready(mode)
    print('preflight passed',mode,sig,proof,flush=True)

def ready(mode):
    e.check(mode=='formal' and sig==formal_gate.FORMAL_SIG,'wrong stage or signature')
    check_manifest(mode)
    permit=sealed(run.root(mode)/'approval.seal')
    rec=json.loads(e.safe(replay.ROOT/'latest.json').read_bytes())
    e.check(rec['id'].isdigit(),'compare ID')
    report=e.safe(replay.ROOT/('compare-'+rec['id'])/'report.json')
    data=json.loads(report.read_bytes())
    e.check(data['passed'] is True and data['signature']==sig and data['jobs']==rec['jobs'],'smoke identity')
    proof=formal_gate.verify()
    e.check(permit==dict(mode=mode,signature=sig,smoke=e.sha(report),**proof),'changed approval or bridge')
    return run.root(mode)

def array_task(action,mode,args):
    base=ready(mode)
    shard=int(os.environ['SLURM_ARRAY_TASK_ID'])
    if action=='compute':
        e.check(n==core.WIDTH and args==['APPROVED-PAPER-E-'+mode.upper()],'compute authorization')
        replay.affinity()
        tasks=core.blocks(mode,shard,rank)
    else:
        e.check(n==1 and not args,'merge task')
        tasks=((d,None) for d in core.datasets(mode,shard))
    print('worker',job,shard,rank,socket.gethostname(),os.sched_getaffinity(0),flush=True)
    for d,b in tasks:
        start=time.monotonic()
        try:
            event=core.compute(d,b,sig) if action=='compute' else core.merge(d,sig)
        except Exception:
            print('failed',job,shard,rank,d,b,flush=True)
            raise
        print(json.dumps(dict(d=d,b=b,rank=rank,event=event,seconds=time.monotonic()-start,
              peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)),flush=True)

def summary(mode):
    base=ready(mode)
    receipt=base/'summary.seal'
    if e.safe(receipt).exists():
        e.check(sealed(receipt)==snapshot(mode),'changed summary or datasets')
    else:
        # Single owner. Bypass only the CLI's fcntl wrapper, never the checks in records().
        summarize.summarize(mode)
        initialize(receipt,snapshot(mode))


def export(mode):
    base=ready(mode)
    e.check(sealed(base/'summary.seal')==snapshot(mode),'changed formal summary or datasets')
    files=[e.R/'deployment.json',e.R/'node_check.seal',stage.WORK/'engine.diff',stage.BASE/'payload.sha256']
    files.extend(stage.BASE/rel for _,rel in stage.filelist(stage.BASE/'payload.sha256'))
    files.extend(stage.WORK/rel for _,rel in stage.filelist(stage.BASE/'source.sha256'))
    files.extend(run.final((mode,s,r)) for r in range(e.REPS[mode]) for s in range(1,13))
    files.extend(p for p in base.iterdir() if p.is_file() and not p.name.startswith('.'))
    for directory in [base/'summary',replay.ROOT,stage.WORK/'logs']:
        files.extend(p for p in directory.rglob('*') if p.is_file() and not p.name.startswith('.') and
                     not (directory==stage.WORK/'logs' and p.name.startswith(f'export-{job}-')))
    for p in files:
        e.check(p.resolve()==p and p.is_relative_to(stage.BASE),p)
    manifest=''.join(f'{stage.digest(p)}  {p.relative_to(stage.BASE)}\n' for p in sorted(set(files)))
    core.write_new(e.R/f'return-{mode}-{job}.sha256',manifest.encode())

def main(action,*args):
    e.check(sig==formal_gate.FORMAL_SIG and stage.BASE==formal_gate.F,'wrong deployment')
    if action not in ('compute','merge','summary','export','prepare'):
        formal_gate.verify()
    if action=='check' and not args:
        return check_node()
    e.check(sealed(e.R/'node_check.seal')==info,'node check required')
    if action in ('smoke1','smoke32') and not args:
        e.check(n==int(action[5:]),'wrong allocation')
        return replay.replay(n,job,rank,sig)
    if action in ('compute','merge'):
        return array_task(action,args[0],list(args[1:]))
    e.check(n==1 and rank==0,'one rank required')
    if action=='compare' and len(args)==2 and all(x.isdigit() for x in args):
        return replay.compare(list(args),job,sig)
    if action=='prepare' and len(args)==2:
        return prepare(*args)
    if action in ('summary','export') and len(args)==1 and args[0]=='formal':
        return (summary if action=='summary' else export)(args[0])
    raise ValueError('unexpected action or arguments')

if __name__=='__main__':
    job,rank,n=grid()
    e,run,summarize,info=stage.load()
    sig=info['signature_sha256']
    import core
    import replay
    e.check(Path(core.__file__)==stage.BASE/'code/core.py' and
            Path(replay.__file__)==stage.SMOKE/'replay.py','module provenance')
    main(*sys.argv[1:])
