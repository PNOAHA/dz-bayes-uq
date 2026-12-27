"""Guarded bounded studies and production. Run with P/.venv/bin/python -B."""
from env import *
from model import bank
from faces import selection2 as selection,verify2 as verify
from kernel_v2 import fit,STEPS,M,BURN,FRESH
import argparse,subprocess,tempfile,fcntl,re
from contextlib import contextmanager
from collections import defaultdict
from time import monotonic as tick
FULL_GRID_SIZE=181500
# The original scan supplies the first 33 fields for comparisons and restart tests.
SCHEMA_FILE=D/'grains_bayes_gpu.parquet'
ORIG=pq.read_schema(SCHEMA_FILE).remove_metadata() if SCHEMA_FILE.is_file() else None
KEY=['sample_name','bootstrap_idx','mean_shift','sigma_shift']
def args_for(argv):
    ap=argparse.ArgumentParser(allow_abbrev=False)
    opt=ap.add_mutually_exclusive_group(required=True)
    opt.add_argument('--study',choices=['warm','cold','other','bench'])
    opt.add_argument('--full-run',action='store_true')
    ap.add_argument('--confirm-fits',type=int,help='acknowledge the number of fits for a full scan')
    ap.add_argument('--workers',type=int,choices=range(1,13),default=12)
    ap.add_argument('--base-seed',type=int)
    ap.add_argument('--run-id',default='ordered')
    ap.add_argument('--part',type=int,help=argparse.SUPPRESS)
    a=ap.parse_args(argv)
    if a.full_run and a.confirm_fits!=FULL_GRID_SIZE:ap.error('full run locked')
    if not a.full_run and (a.confirm_fits is not None or a.base_seed is not None):ap.error('invalid study option')
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',a.run_id):ap.error('invalid id')
    if a.part is not None and not 1<=a.part<a.workers:ap.error('bad part')
    if a.study=='bench' and a.workers!=12:ap.error('12 only')
    if a.base_seed is None:a.base_seed=20261225 if a.study=='other' else 20260609
    if not 0<=a.base_seed<2**63:ap.error('bad seed')
    return a
def groups(a,names):
    if a.full_run:
        if a.confirm_fits!=FULL_GRID_SIZE:raise ValueError('locked')
        return [(s,b,[(i,j) for i in range(-5,6) for j in range(-5,6)]) for s in names for b in range(100)]
    if a.study=='bench':
        # Each worker cycles all 15 samples. Latin diagonals sample both grid axes.
        rng=np.random.default_rng(61825)
        bs=[b for b in range(100) if b not in {t[1] for t in selection()}|{0,7,24,28}]
        order={s:rng.permutation(bs) for s in names}
        out=[]
        for t in range(90):
            for w in range(12):
                s=names[(t+w)%15]
                b=int(order[s][(t//15)*12+w])
                shift=int(rng.integers(11))
                out.append((s,b,[(k-5,(3*k+shift)%11-5) for k in range(11)]))
        return out
    g=defaultdict(list)
    for s,b,i,j,_ in selection():g[(s,b)].append((i,j))
    return [(s,b,v) for (s,b),v in g.items()]
@contextmanager
def atomic(path):
    if path.is_symlink() or path.exists() or not path.parent.resolve().is_relative_to(R):raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.partial-',delete=False) as f:tmp=Path(f.name)
    try:
        yield tmp
        with tmp.open('rb') as f:os.fsync(f.fileno())
        os.link(tmp,path)
    finally:tmp.unlink(missing_ok=True)
def meta(a,data):
    hashes={k:sha(R/'code'/k) for k in ['env.py','model.py','diagnostics.py','kernel.py','launch.py','faces.py','kernel_v2.py','plan.py']}
    ages={k:sha256(age.astype('<f8').tobytes()).hexdigest() for k,age in data.values()}
    prot=dict(kernel='i-SIR+RW',base=a.base_seed,study=a.study or 'full',device='cpu',dtype='float64',match='nominal',
        burn_in=BURN,thin=1,steps=STEPS,chains=M,fresh=FRESH,chunk=11,python=platform.python_version(),
        numpy=np.__version__,scipy=scipy.__version__,arrow=pa.__version__,host=platform.machine(),code=hashes,ages=ages,
        registration=sha(R/'registration/preregistered_v2.sha256'))
    return {b'paper_e_isir':json.dumps(prot,sort_keys=True).encode()}
def read(path,metadata,keys):
    if path.is_symlink():raise ValueError('symlink')
    a=pq.ParquetFile(path,page_checksum_verification=True).read(use_threads=False)
    if a.schema.metadata!=metadata or a.schema.names[:33]!=ORIG.names or not a.select(ORIG.names).schema.equals(ORIG):
        raise ValueError(f'incompatible checkpoint {path}')
    if list(zip(*(a[k].to_pylist() for k in KEY)))!=keys:raise ValueError(f'key mismatch {path}')
    if any(c.null_count for c in a.columns):raise ValueError(f'nulls {path}')
    for v in a.select(['passed','retried','n_steps','n_walkers','failure']).to_pylist():
        if v['n_steps']!=STEPS[int(v['retried'])] or v['n_walkers']!=M or v['passed']==bool(v['failure']):
            raise ValueError('inconsistent status')
    return a
def commit(rows,path,metadata,keys):
    tab=pa.Table.from_pylist(rows)
    tab=tab.select(ORIG.names+sorted(set(tab.column_names)-set(ORIG.names))).replace_schema_metadata(metadata)
    with atomic(path) as tmp:
        pq.write_table(tab,tmp,compression='zstd',write_page_checksum=True)
        if not read(tmp,metadata,keys).equals(tab):raise ValueError('round trip mismatch')
def chunks(dest,data,s,b,grid):
    for u in range(0,len(grid),11):
        pairs=grid[u:u+11]
        yield dest/f'{s}_b{b:02d}_{u//11:02d}.parquet',pairs,[(data[s][0],b,i/50,j/25) for i,j in pairs]
def worker(a,w,dest,data,jobs,md):
    start=tick();wall=time.time()
    bench=a.study=='bench'
    total=0
    print('start',utc(),w,os.getpid(),wall,flush=True)
    for s,b,grid in jobs[w::a.workers]:
        if bench and tick()-start>=615:break
        pool=None;created=False
        for path,pairs,keys in chunks(dest,data,s,b,grid):
            if path.exists():
                read(path,md,keys);print('resume',w,path.name,flush=True);continue
            t=tick()
            if not created:
                age=resample(data[s],b)
                pool=None if a.study=='cold' else bank(age)
                created=True
            bank_s=tick()-t;rows=[]
            for i,j in pairs:
                row=fit(data[s][0],age,b,i,j,a.base_seed,pool,a.study=='other')
                row.update(worker=w,pid=os.getpid(),bank_s=bank_s if not rows else 0.,
                           end_epoch=time.time(),peak_rss=rss())
                rows.append(row)
            stamp=tick();commit(rows,path,md,keys);total+=len(rows)
            print('block',utc(),w,path.name,len(rows),sum(d['retried'] for d in rows),sum(not d['passed'] for d in rows),
                  tick()-stamp,tick()-t,tick()-start,rss(),flush=True)
    print('finish',utc(),w,total,tick()-start,rss(),wall,time.time(),flush=True)
def merge(dest,data,jobs,md,expected):
    t=tick();path=dest/'merged.parquet'
    if path.exists():
        allkeys=[k for s,b,g in jobs for _,_,keys in chunks(dest,data,s,b,g) for k in keys]
        read(path,md,allkeys)
        print('checked merged',len(allkeys),flush=True);return
    seen=set();writer=None;bad=0;buf=[]
    with atomic(path) as tmp:
        try:
            for s,b,g in jobs:
                for part,_,keys in chunks(dest,data,s,b,g):
                    chunk=read(part,md,keys)
                    if writer is None:writer=pq.ParquetWriter(tmp,chunk.schema,compression='zstd',write_page_checksum=True)
                    buf.append(chunk)
                    if len(buf)>=110:
                        writer.write_table(pa.concat_tables(buf).combine_chunks())
                        buf.clear()
                    bad+=chunk['passed'].to_pylist().count(False)
                    seen.update(keys)
            if buf:writer.write_table(pa.concat_tables(buf).combine_chunks())
        finally:
            if writer is not None:writer.close()
        if len(seen)!=expected or pq.ParquetFile(tmp).metadata.num_rows!=expected:raise ValueError('grid mismatch')
    print('merged',utc(),expected,bad,tick()-t,rss(),flush=True)
def main(argv):
    a=args_for(argv);verify()
    if ORIG is None:
        raise FileNotFoundError('Point PAPER_E_SAMPLE_DATA at the v1 data directory with grains_bayes_gpu.parquet')
    data=inputs()
    jobs=groups(a,list(data))
    n=sum(len(g) for s,b,g in jobs)
    if not a.full_run and n>11880:raise RuntimeError('study cap')
    if a.full_run and n!=181500:raise RuntimeError('bad grid')
    dest=R/'results'/((a.study or 'full')+'_'+a.run_id)
    if dest.is_symlink() or dest.parent.resolve()!=R/'results':raise ValueError('unsafe')
    dest.mkdir(exist_ok=True)
    md=meta(a,data)
    if a.part is not None:
        worker(a,a.part,dest,data,jobs,md);return
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.study=='bench' and any(dest.iterdir()):raise FileExistsError('new bench id required')
        ps=[]
        if a.full_run and len({(s,b,i,j) for s,b,grid in jobs for i,j in grid})!=n:raise ValueError('duplicate keys')
        try:
            for k in range(1,a.workers):
                ps.append(subprocess.Popen([sys.executable,'-B',__file__,*argv,'--part',str(k)]))
            worker(a,0,dest,data,jobs,md)
        finally:codes=[p.wait() for p in ps]
        if any(codes):raise RuntimeError(codes)
        if a.study!='bench':merge(dest,data,jobs,md,n)
if __name__=='__main__':main(sys.argv[1:])
