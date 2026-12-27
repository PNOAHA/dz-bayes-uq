"""Bounded simulation runner. 11 child interpreters + the computing parent at most."""
import time
T0=time.time()
from engine import *
import argparse, fcntl, subprocess, signal, resource
from contextlib import contextmanager

@contextmanager
def locked(path,nonblock=False):
    with safe(path).open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|(fcntl.LOCK_NB if nonblock else 0))
        try: yield f
        finally: fcntl.flock(f,fcntl.LOCK_UN)

def root(mode):
    check(mode in MODES)
    return safe(R/(mode+'_run'))

def dataset(d):
    return safe(root(d[0])/'data'/('s%02d_r%03d'%(d[1],d[2])))

def part(d,b):
    return safe(dataset(d)/('b%03d.npz'%b))

def final(d):
    return safe(dataset(d)/'complete.z')

def schedule(mode):
    # Direct 5x5 blocks at both ends of smoke reduce idle time at the tail.
    runs=[(r,b) for r in range(REPS[mode]) for b in range(-1,design((mode,1,r))[0])]
    if mode=='smoke':
        runs=[(3,0),(3,-1)]+[(r,b) for r,b in runs if r!=3]+[(3,b) for b in range(1,6)]
    for r,b in runs:
        for s in range(1,13): yield (mode,s,r),b

def log(file,**kw):
    with safe(file).open('ab') as f:
        f.write(encode(dict(time=time.time(),pid=os.getpid(),**kw))+b'\n')

def validate(meta,d,b):
    check(meta['d']==list(d) and meta['b']==b,'identity')
    a,idx=resample(d,b)
    check(meta['index_sha']==idx and meta['age_sha']==sha(data_bytes(a)),'data mismatch')
    rows=meta['rows']
    expected=[(0,0)] if b<0 else FULL if design(d)[1] else SMALL
    check([(r['i'],r['j']) for r in rows]==expected,'incorrect keys')
    for r in rows:
        check(r['sample_name']==name(d) and r['bootstrap_idx']==b and r['n_steps']==kernel.STEPS[int(r['retried'])]
              and r['n_walkers']==8 and r['passed']!=bool(r['failure']) and r['retried']==bool(r['first_failure']),'cell identity')
        check(r['training_seed']=='%032x'%env.seed(BASE,name(d),b,r['i'],r['j'],int(r['retried']),'train'),'seed mismatch')

def writepart(d,b,sig,meta,hist):
    validate(meta,d,b)
    file=io.BytesIO()
    np.savez_compressed(file,meta=np.frombuffer(encode(dict(signature=sig,meta=meta)),np.uint8),**hist)
    atomic(part(d,b),seal(file.getvalue()))

def readpart(d,b,sig):
    with np.load(io.BytesIO(unseal(part(d,b))),allow_pickle=False) as z:
        a=json.loads(z['meta'].tobytes())
        check(a['signature']==sig,'incompatible block')
        validate(a['meta'],d,b)
        return a['meta'],{k:z[k] for k in z.files if k!='meta'}

def readfinal(d,sig,validate_all=True):
    rec=json.loads(zlib.decompress(unseal(final(d))))
    check(rec['signature']==sig and rec['d']==list(d),'incompatible dataset')
    B,paired=design(d)
    check(len(rec['blocks'])==B+1 and len(rec['results'])==6*len(groups(paired)),'bad count')
    if validate_all:
        for b,meta in enumerate(rec['blocks'],-1): validate(meta,d,b)
    return rec

def compact(d,sig,B):
    start=clock()
    blocks=[]; hist={}; rows=[]
    for b in range(-1,B):
        rec,counts=readpart(d,b,sig)
        blocks.append(rec)
        rows.extend(rec['rows'])
        for k,v in counts.items():
            if k not in hist: hist[k]=v
            else: hist[k]+=v
    t=clock()
    summary=results(d,rows,hist)
    agg=clock()-t
    a,z=generate(d)
    combined=dict(signature=sig,d=list(d),ages=a.tolist(),labels=(z+1).tolist(),results=summary,blocks=blocks,aggregate_s=agg)
    atomic(final(d),seal(zlib.compress(encode(combined),1)))
    check(readfinal(d,sig)['results']==summary,'compact roundtrip')
    # Only our own verified, now-redundant transient blocks are removed.
    for b in range(-1,B): part(d,b).unlink()
    return clock()-start,agg

def job(d,b,sig,logfile):
    folder=dataset(d)
    folder.mkdir(parents=True,exist_ok=True)
    B,paired=design(d)
    with locked(folder/'.lock'):
        if final(d).exists():
            readfinal(d,sig)
            log(logfile,event='skip_dataset',d=d,b=b)
            return
        exists=part(d,b).exists()
        if exists:
            meta,_=readpart(d,b,sig)
            log(logfile,event='skip_block',d=d,b=b,sha=sha(part(d,b)))
    if not exists:
        meta,hist=block(d,b)
        start=clock()
        writepart(d,b,sig,meta,hist)
        io_s=clock()-start
        log(logfile,event='block',d=d,b=b,sha=sha(part(d,b)),io_s=io_s,elapsed=meta['elapsed'],
            rows=len(meta['rows']),redo=sum(r['retried'] for r in meta['rows']),unmet=sum(not r['passed'] for r in meta['rows']),
            peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with locked(folder/'.lock'):
        if not final(d).exists() and all(part(d,j).exists() for j in range(-1,B)):
            elapsed,agg=compact(d,sig,B)
            log(logfile,event='compact',d=d,elapsed=elapsed,aggregate_s=agg,bytes=final(d).stat().st_size)

def allocate(run):
    with locked(run/'counter') as f:
        f.seek(0)
        i=int(f.read() or 0)
        f.seek(0);f.truncate()
        f.write(str(i+1).encode());f.flush()
        return i

def worker(run,w):
    params=json.loads((run/'config.json').read_text())
    mode=params['mode']
    sig=sha(encode(signature()))
    check(params['signature']==sig,'code mismatch')
    if mode=='smoke':
        signal.setitimer(signal.ITIMER_REAL,max(.001,params['deadline']-time.time()))
    tasks=[(tuple(d),b) for d,b in params['tasks']]
    logfile=run/f'worker{w:02d}.jsonl'
    log(logfile,event='start',worker=w,threads={k:os.environ[k] for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','OMP_THREAD_LIMIT']})
    while time.time()<params['soft']:
        i=allocate(run)
        if i>=len(tasks): break
        d,b=tasks[i]
        try:
            job(d,b,sig,logfile)
        except Exception as e:
            log(logfile,event='exception',d=d,b=b,error=repr(e))
            raise
        if params['probe']:
            log(logfile,event='planned_interrupt',after=1)
            return
    log(logfile,event='end',worker=w)

def guard(a):
    mode=a.mode
    if mode=='smoke':
        check(not a.authorize,'unnecessary unlock')
    else:
        check(not a.probe and a.authorize=='APPROVED-PAPER-E-'+mode.upper(),'locked '+mode)
    if mode=='formal':
        from summarize import confirm_bridge
        confirm_bridge()
    p=json.loads((R/'prior_check.json').read_text())
    check(p['source']==sha(R.parent/'code/bayes_gpu_lognormal.py') and p['model']==sha(PROD/'model.py') and p['points']==121 and max(p['differences'].values())<1e-12,'prior verification required')

def main():
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--mode',choices=MODES,required=True)
    ap.add_argument('--workers',type=int,choices=range(1,13),default=12)
    ap.add_argument('--probe',action='store_true',help='smoke only: controlled stop after committing one block')
    ap.add_argument('--authorize')
    a=ap.parse_args()
    guard(a)
    mode=a.mode
    base=root(mode)
    workers=1 if a.probe else a.workers
    with locked(R/'.simulation.lock',True) as lock:
        base.mkdir(exist_ok=True)
        sigdata=signature()
        sig=sha(encode(sigdata))
        manifest=base/'manifest.json'
        if manifest.exists(): check(json.loads(manifest.read_bytes())==sigdata,'run fingerprint changed')
        else: atomic(manifest,encode(sigdata))
        first=base/'started.txt'
        if not first.exists(): atomic(first,str(T0).encode())
        start=float(first.read_text())
        deadline=start+2580 if mode=='smoke' else 1e15
        soft=start+2320 if mode=='smoke' else 1e15
        tasks=[]; done=set()
        for d,b in schedule(mode):
            if d in done: continue
            if final(d).exists():
                readfinal(d,sig)
                done.add(d)
            else: tasks.append((d,b))
        run=safe(base/('run_%d'%time.time_ns()))
        run.mkdir()
        atomic(run/'config.json',encode(dict(mode=mode,workers=workers,probe=a.probe,signature=sig,deadline=deadline,soft=soft,
                      start=T0,skip_complete=len(done),tasks=tasks)))
        print('started',mode,T0,workers,len(tasks),'blocks pending,',len(done),'datasets skipped',run,flush=True)
        if not tasks:
            atomic(run/'finish.json',encode(dict(status='already_complete',end=time.time())))
            return
        check(time.time()<soft,'smoke time budget exhausted')
        ps=[]
        try:
            for w in range(1,workers):
                ps.append(subprocess.Popen([sys.executable,'-B','-c',
                    'import sys;from run import worker,Path;worker(Path(sys.argv[1]),int(sys.argv[2]))',str(run),str(w)],
                    cwd=R/'code',pass_fds=(lock.fileno(),)))
            worker(run,0)
            codes=[p.wait() for p in ps]
            check(not any(codes),repr(codes))
        finally:
            for p in ps:
                if p.poll() is None: p.terminate()
            for p in ps: p.wait()
        total=sum(final((mode,s,r)).exists() for s in range(1,13) for r in range(REPS[mode]))
        status='interrupted' if a.probe else ('complete' if total==12*REPS[mode] else 'time_budget')
        finish=dict(status=status,datasets=total,end=time.time(),elapsed=time.time()-T0)
        atomic(run/'finish.json',encode(finish))
        print(finish,flush=True)
        if status=='interrupted': raise SystemExit(75)
        check(status=='complete','incomplete run')
if __name__=='__main__': main()
