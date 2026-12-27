"""Paper E simulation. All modules must import this before numerical libraries."""
import os, sys, time, json, hashlib, tempfile, platform, io, zlib
from pathlib import Path
from time import perf_counter as clock
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1]
if str(R)!=os.environ.get('PAPER_E_SIM_ROOT'):
    raise RuntimeError('PAPER_E_SIM_ROOT must name this physical simulation workspace')
if Path(sys.prefix).resolve()!=R.parent/'.venv':
    raise RuntimeError('use ../.venv/bin/python -B')
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS VECLIB_MAXIMUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS TORCH_NUM_THREADS ARROW_NUM_THREADS OMP_THREAD_LIMIT NUMBA_NUM_THREADS'.split():
    os.environ[k]='1'
for k in ('TMPDIR','TEMP','TMP','XDG_CACHE_HOME','TORCH_HOME','MPLCONFIGDIR'):
    os.environ[k]=str(R)
os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',OMP_DYNAMIC='FALSE')
tempfile.tempdir=str(R)
PROD=R.parent/'prod_sampler/code'
sys.path[:0]=[str(PROD),str(R.parent/'code')]
import env  # unmodified production seed function, imports Arrow with 1 CPU / 1 I/O
os.environ['TMPDIR']=str(R)  # production env points at its log folder
import numpy as np
import scipy
import kernel_v2 as kernel
from model import bank,Model

def check(ok, why='unexpected state'):
    if not ok: raise ValueError(why)

def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else x.read_bytes()).hexdigest()

def data_bytes(x):
    return np.asarray(x,dtype='<f8').tobytes()

def native(v):
    if isinstance(v,np.generic): return v.item()
    raise TypeError(str(type(v)))

def encode(d):
    return json.dumps(d,default=native,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()

def safe(p):
    check(p.is_absolute() and p.resolve()==p and p.is_relative_to(R),'unsafe output '+str(p))
    return p

def atomic(p,raw,replace=False):
    safe(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,prefix='.partial-',delete=False) as f:
        temp=Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            if replace: os.replace(temp,p)
            else: os.link(temp,p)
        finally: temp.unlink(missing_ok=True)

def seal(raw):
    return hashlib.sha256(raw).digest()+raw

def unseal(p):
    raw=safe(p).read_bytes()
    check(len(raw)>32 and hashlib.sha256(raw[32:]).digest()==raw[:32],'bad checksum '+str(p))
    return raw[32:]

def signature():
    lock=R/'protocol_sha256_before_smoke.txt'
    prot=sha(R/'protocol_sim_validation.md')
    check(prot==lock.read_text().split()[0]=='f27bdccf58591633a6c25f5b3cc1a274711d990a82bf75e14988998974d42a8c','protocol changed')
    inputs={}
    for line in (R/'inputs_before.sha256').read_text().splitlines():
        h,path=line.split('  ')
        if path.endswith('.py'):
            check(sha(R/path)==h,'input changed '+path)
            inputs[path]=h
    check((kernel.M,kernel.STEPS,kernel.BURN,kernel.FRESH)==(8,(4352,33024),256,12),'configuration mismatch')
    return dict(protocol=prot,inputs=inputs,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                arrow=env.pa.__version__,machine=platform.machine(),engine=sha(Path(__file__)),runner=sha(R/'code/run.py'))
BASE=20261225
MODES=('smoke','pretest','formal')
REPS=dict(smoke=4,pretest=20,formal=200)
Q={-5:11,-3:25,0:28,3:25,5:11}
FULL=[(i,j) for i in range(-5,6) for j in range(-5,6)]
SMALL=[(i,j) for i in Q for j in Q]
H=65536
L=262144
G0=(((1.,130,15),),((1.,280,30),),((1.,1900,100),))
G1=(((.9,143,15),(.1,1900,100)),((.6,205,12),(.4,252,30)),((.6,1850,100),(.4,2500,100)))
def spec(s):
    check(s in range(1,13))
    return (31,91,111)[(s-1)//4],((.48,.50,.02),(.24,.31,.45))[(s-1)//2%2],(s-1)%2

def design(d):
    mode,s,r=d
    check(mode in MODES and 1<=s<=12 and 0<=r<REPS[mode],'invalid dataset')
    paired=mode=='pretest' or (mode=='smoke' and r<3)
    return ((3 if paired else 6) if mode=='smoke' else 100),paired

def name(d):
    return 'PE-SIM-v1/%s/s%02d/r%03d'%tuple(d)

def seed(d,*sub):
    return int.from_bytes(hashlib.sha256(encode(['PE-SIM-v1',*d,*sub])).digest()[:16],'big')

def generate(d):
    n,w,g=spec(d[1])
    rng=np.random.Generator(np.random.PCG64(seed(d,'data')))
    z=rng.choice(3,size=n,p=w)
    src=(G0,G1)[g]
    a=np.empty(n)
    for k,mixture in enumerate(src):
        p,m,sd=np.asarray(mixture).T
        u=rng.choice(len(p),size=int((z==k).sum()),p=p)
        a[z==k]=rng.normal(m[u],sd[u])
    return a,z

def resample(d,b):
    a,z=generate(d)
    if b<0: return a,None
    u=np.random.Generator(np.random.PCG64(seed(d,'boot',b))).integers(0,len(a),size=len(a))
    return a[u],sha(u.astype('<i8').tobytes())

def cell(d,b,i,j,age,pool):
    last=[]
    def capture(*args):
        row,(tr,_,_,_)=kernel.attempt(*args,save=True)
        last[:]=[tr]
        return row
    row=kernel.fit(name(d),age,b,i,j,BASE,pool,runner=capture)
    t=clock()
    x=last.pop()[:,kernel.BURN:].reshape(-1,8)
    w=Model(age,i/50,j/25).decode(x)[0]
    check(w.shape==((L if row['retried'] else L//8),3) and np.isfinite(w).all() and w.min()>=0 and w.max()<=1,'invalid retained states')
    check(np.allclose(w.mean(0),[row[f'w_S{k}_mean'] for k in (1,2,3)],atol=2e-13,rtol=0),'mismatched means')
    row.update(i=i,j=j,trace_sha=sha(data_bytes(w)))
    # gate has already labelled nonfinite diagnostics. Keep their positions, never mask invalid draws.
    for key,v in list(row.items()):
        if isinstance(v,(float,np.floating)) and not np.isfinite(v): row[key]=str(v)
    row['extract_s']=clock()-t
    return row,w

def factor(grid,i,j):
    return 1 if grid=='full' else Q.get(i,0)*Q.get(j,0)

def groups(paired):
    return ['full','weighted'] if paired else ['weighted']

def grade(s):
    return 'hard' if s<.03 else ('very soft' if s>.10 else 'soft')

# Last two columns hold counts strictly below, and at or below truth.
def histogram(w,truth):
    counts=np.empty((3,H+2),dtype=np.int64)
    for k,t in enumerate(truth):
        x=w[:,k]
        counts[k,:H]=np.bincount(np.minimum((x*H).astype(np.int64),H-1),minlength=H)
        counts[k,H:]=np.count_nonzero(x<t),np.count_nonzero(x<=t)
    check(len(w) in (L,L//8))
    return counts*(L//len(w))

def quant(h):
    c=h[:H].cumsum()
    n=int(c[-1])
    check(n and 0<=h[H]<=h[H+1]<=n,'mixture mass invalid')
    a,b=np.searchsorted(c,[(n+19)//20,(19*n+19)//20])
    below=20*int(h[H+1])<n
    above=20*int(h[H])>=19*n
    return dict(lo=(a+.5)/H,hi=(b+.5)/H,width=(b-a)/H,hit=int(not (below or above)),
                truth_below=int(below),truth_above=int(above))

def exact(raw,truth,grid,hist):
    """Independent sorted inverse empirical CDF. Only for a bounded validation block."""
    take=[(x,factor(grid,i,j)) for i,j,x in raw if factor(grid,i,j)]
    wt=np.concatenate([np.full(len(x),g*(L//len(x)),np.int64) for x,g in take])
    checks=[]
    for k in range(3):
        y=np.concatenate([x[:,k] for x,g in take])
        idx=y.argsort()
        c=np.cumsum(wt[idx])
        n=int(c[-1])
        ab=y[idx[np.searchsorted(c,[(n+19)//20,(19*n+19)//20])]]
        est=quant(hist[k])
        err=np.abs(ab-[est['lo'],est['hi']])
        check(err.max()<=.5/H and int(ab[0]<=truth[k]<=ab[1])==est['hit'],'inverse CDF verification')
        checks.append(dict(grid=grid,k=k+1,N=len(y),exact_lo=ab[0],exact_hi=ab[1],max_error=err.max(),**est))
    return checks

def block(d,b):
    start=clock()
    B,paired=design(d)
    check(-1<=b<B)
    n,truth,g=spec(d[1])
    age,idx=resample(d,b)
    t=clock()
    pool=bank(age)
    bank_s=clock()-t
    audit=tuple(d)==('smoke',1,0) and b==0
    raw=[]; rows=[]; mix_s=0.
    hist={}
    if b>=0:
        hist={key:np.zeros((3,H+2),np.int64) for key in groups(paired)}
    for i,j in ([(0,0)] if b<0 else (FULL if paired else SMALL)):
        row,w=cell(d,b,i,j,age,pool)
        rows.append(row)
        if b<0: continue
        t=clock()
        h=histogram(w,truth)
        for key in groups(paired):
            f=factor(key,i,j)
            if f:
                hist[key]+=h*f
                if not row['passed']:
                    if key+'_bad' not in hist: hist[key+'_bad']=np.zeros_like(h)
                    hist[key+'_bad']+=h*f
        mix_s+=clock()-t
        if audit: raw.append((i,j,w))
    t=clock()
    audit_rows=[row for key in groups(paired) for row in exact(raw,truth,key,hist[key])] if audit else []
    audit_s=clock()-t
    meta=dict(d=list(d),b=b,age_sha=sha(data_bytes(age)),index_sha=idx,
              seed=f"{seed(d,'data') if b<0 else seed(d,'boot',b):032x}",
              rows=rows,bank_s=bank_s,mix_s=mix_s,audit=audit_rows,audit_s=audit_s,
              elapsed=clock()-start,pid=os.getpid(),end=time.time())
    return meta,hist

def interval(endpoints,t):
    a,b=endpoints
    return dict(lo=a,hi=b,width=b-a,hit=int(a<=t<=b),truth_below=int(t<a),truth_above=int(t>b))

def results(d,rows,hist):
    B,paired=design(d)
    truth=spec(d[1])[1]
    central=rows[0]
    check(central['bootstrap_idx']==-1)
    out=[]
    for key in groups(paired):
        source=[(r,factor(key,r['i'],r['j'])) for r in rows[1:] if factor(key,r['i'],r['j'])]
        total=sum(f for r,f in source)
        check(total==B*(121 if key=='full' else 10000))
        for keep in ('all','passed'):
            a=[(r,f) for r,f in source if keep=='all' or r['passed']]
            mass=sum(f for r,f in a)
            h=hist[key]
            if keep=='passed': h=h-hist.get(key+'_bad',0)
            check((h[:,:H].sum(1)==mass*L).all() and h.min()>=0,'pooled mass mismatch')
            for k,t in enumerate(truth):
                lab=f'w_S{k+1}_'
                cc=interval([central[lab+'q05'],central[lab+'q95']],t) if keep=='all' or central['passed'] else None
                bs=[r[lab+'mean'] for r,f in a if r['i']==r['j']==0]
                boot=interval(np.quantile(bs,[.05,.95]),t) if bs else None
                item=dict(mode=d[0],scenario=d[1],rep=d[2],grid=key,keep=keep,k=k+1,truth=t,B=B,
                          cells=len(a),excluded_mass=1-mass/total,central=cc,boot=boot,n_boot=len(bs),
                          grade=None,mean=None,error=None,sd=None,within_var=None,total_var=None,pooled=None)
                if mass:
                    x=np.array([r[lab+'mean'] for r,f in a])
                    wt=np.array([f for r,f in a],float)/mass
                    mu=wt @ x
                    s=np.sqrt(wt @ ((x-mu)**2))
                    within=wt @ np.array([r[lab+'std']**2*(1-1/(L if r['retried'] else L//8)) for r,f in a])
                    item.update(mean=mu,sd=s,grade=grade(s),error=mu-t,within_var=within,total_var=within+s*s,pooled=quant(h[k]))
                out.append(item)
    return out
