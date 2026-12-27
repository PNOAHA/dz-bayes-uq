"""Slurm chain for the installed, approved package. No polling or automatic cancellation."""
import argparse
from pathlib import Path
import os
import re
import shlex
import subprocess
import sys

import formal_gate as gate
from audit_bridge_gate import F, check
import stage

EXCLUDE = tuple(os.getenv('PAPER_E_EXCLUDE_NODES','').split(','))
PARTITION = os.getenv('PAPER_E_PARTITION','')
RUN_CONFIRMATION = 'APPROVED-PAPER-E-FORMAL'


def idle_nodes(raw):
    names = set()
    for line in raw.splitlines():
        if not line.strip():
            continue
        host,state,cpus,mem,available = [s.strip() for s in line.split('|')]
        if host in EXCLUDE or state.lower()!='idle' or available.lower()!='up':
            continue
        check(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*',host),'need sinfo -N with one physical name per line')
        if int(cpus)>=32 and int(mem)>=65536:
            names.add(host)
    check(names,'no eligible idle nodes')
    return names


def capacity(names,limit):
    check(1<=limit<=79 and names,'cap must be 1..79 and idle count must be positive')
    return min(limit,len(names))


def steps(cap):
    # Each item depends on the entire previous job (including both arrays).
    # Smoke is sequential as specified in the frozen replay criteria.
    yield 'check',1,4,[],['check']
    yield 'smoke1',1,4,['--time=00:55:00'],['smoke1']
    yield 'smoke32',32,64,['--exclusive','--time=00:55:00'],['smoke32']
    yield 'compare',1,8,[],['compare','{smoke1}','{smoke32}']
    yield 'prepare',1,8,[],['prepare','formal',RUN_CONFIRMATION]
    yield 'compute',32,64,['--exclusive',f'--array=0-191%{cap}'],['compute','formal',RUN_CONFIRMATION]
    yield 'merge',1,8,[f'--array=0-95%{min(cap,8)}'],['merge','formal']
    yield 'summary',1,32,[],['summary','formal']
    yield 'export',1,8,[],['export','formal']


def commands(cap,dry,submit):
    ids = {}
    previous = None
    for name,n,mem,extras,args in steps(cap):
        cmd = ['sbatch','--parsable','--partition='+PARTITION,'--nodes=1','--exclude='+','.join(EXCLUDE),
               '--cpus-per-task=1','--threads-per-core=1',f'--ntasks={n}',f'--ntasks-per-node={n}',
               f'--mem={mem}G',f'--chdir={F}',f'--job-name=PE1540-F-{name}','--open-mode=append',
               f'--output={F}/work/logs/{name}-%j-%a.log']
        if previous:
            cmd.extend(['--dependency=afterok:'+previous,'--kill-on-invalid-dep=yes'])
        cmd.extend([*extras,'slurm/job.sh',*(x.format_map(ids) for x in args)])
        print(shlex.join(cmd),flush=True)
        if dry:
            jid = f'<{name}>'
        else:
            value = submit(name,cmd)
            check(re.fullmatch(r'[1-9][0-9]*(;[^;\s]+)?',value),f'unexpected sbatch response: {value!r}')
            jid = value.split(';')[0]
            check(jid not in ids.values(),'duplicate job ID')
            print(name,jid,flush=True)
        ids[name] = previous = jid
    return ids


def preflight():
    check(Path.cwd()==stage.BASE==F and Path(__file__)==F/'code/submit_chain.py','physical package only')
    check(not os.environ.get('SLURM_JOB_ID'),'submit on login')
    stage.verify(F/'payload.sha256',F)
    e,run,summarize,info = stage.load()
    check(info['signature_sha256']==gate.FORMAL_SIG,'unexpected formal signature')
    stage.verify(stage.SMOKE/'reference/SHA256SUMS.txt',stage.SMOKE/'reference')
    check(summarize.confirm_bridge()==gate.verify(),'guard integration')
    print('PASS deployment, audit, Carbon and formal signature',info['signature_sha256'],flush=True)


def output(cmd):
    return subprocess.run(cmd,text=True,stdout=subprocess.PIPE,check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--verify-only',action='store_true')
    ap.add_argument('--cap',type=int,default=79)
    options = ap.parse_args()
    check(os.getenv('PAPER_E_CLUSTER_ENABLE')=='1' and os.getenv('PAPER_E_DEPLOY_ROOT'),
          'explicit cluster configuration required')
    preflight()
    if options.verify_only:
        return
    check(all(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*',v) for v in (*EXCLUDE,PARTITION)),
          'set PAPER_E_EXCLUDE_NODES and PAPER_E_PARTITION')
    check(not any(k.startswith('SBATCH_') for k in os.environ),'remove SBATCH_* overrides')
    queue = output(['squeue','-h','-u',os.environ['PAPER_E_CLUSTER_USER'],'-o','%j'])
    check(not any(line.strip().startswith('PE1540-') for line in queue.splitlines()),'active Paper E jobs')
    journal = stage.WORK/'logs/formal-chain'
    check(not os.path.lexists(journal),'chain already recorded; inspect job IDs, do not resubmit')
    for path in ('formal_run','node_check.seal','smoke_checks'):
        check(not os.path.lexists(stage.S/path),'not a fresh submission: '+path)
    nodes = idle_nodes(output(['sinfo','-N','-h','-p',PARTITION,'-t','idle','-o','%N|%T|%c|%m|%a']))
    cap = capacity(nodes,options.cap)
    print('eligible idle nodes',len(nodes),'compute CAP',cap,'merge CAP',min(8,cap),flush=True)
    if not options.dry_run:
        journal.mkdir(mode=0o700)
        (journal/'idle.txt').write_text('\n'.join(sorted(nodes))+'\n')
    def submit(name,cmd):
        with (journal/(name+'.txt')).open('x') as log:
            print(shlex.join(cmd),file=log,flush=True)
            value = output(cmd)
            print(value,file=log,flush=True)
            os.fsync(log.fileno())
            return value
    commands(cap,options.dry_run,submit)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        sys.exit(f'STOP: {exc}. Inspect work/logs/formal-chain before any retry.')
