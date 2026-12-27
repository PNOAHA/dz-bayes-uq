"""Stratified bounded optimisation, multiple-scale defensive IS. No production q or trajectories."""
from independent_model import *
from plan import FO
from scipy.special import expit
import subprocess
def event(s):
    if s=='05FW008':return 'role'
    if s in ('R31354-S12518','R31370-S12654'):return 'down'
    return 'high'
def sides(s):
    return list('ABCD') if s==FO else ['yes','no']
def limits(post,s,r):
    e=event(s);bounds=[(-20.,20.)]*2+[(-25.,25.)]*3+[(-16.,16.)]*3
    if s==FO or e=='high':
        c=post.z_cut_mu1
        bounds[2]=(c,25) if r in ['B','D','yes'] else (-25,c)
    if s==FO or e=='down':
        c=post.z_cut_mu3
        bounds[4]=(-25,c) if r in ['A','D','yes'] else (c,25)
    if e=='role' and r=='yes':
        bounds[1]=(0,20)
        bounds[3]=(-25,(190-post.mu_c[1])/post.mu_s[1])
    return bounds
def maskof(post,s,r,x):
    high=x[:,2]>=post.z_cut_mu1;down=x[:,4]<post.z_cut_mu3
    if s==FO:return dict(A=~high&down,B=high&~down,C=~high&~down,D=high&down)[r]
    role=(x[:,1]>0)&(x[:,3]<(190-post.mu_c[1])/post.mu_s[1])
    mask=dict(high=high,down=down,role=role)[event(s)]
    return mask if r=='yes' else ~mask
def transform(x,role):
    if not role:return x
    z=x.copy();z[...,1]+=np.logaddexp(0,z[...,0])
    return z
def search(post,s,r,round_id,rng):
    role=event(s)=='role'
    def target(x):
        val,g=post.neg_log_post_and_grad(transform(x,role))
        if role:g[0]+=expit(x[0])*g[1]
        return val,g
    bounds=limits(post,s,r)
    lower,upper=np.array(bounds).T
    a=post.uniq_ages
    young=a[a<600]
    if not len(young):young=a
    l,p,m,h,t=np.quantile(young,[.08,.26,.5,.80,.98])
    old=np.median(a[a>=600]) if any(a>=600) else post.mu_c[2]
    starts=[]
    for third in [old, max(320,t),700]:
        for w,one,two,a1,a2 in [([.72,.26,.02],p,h,20,65),([.05,.85,.10],130,m,12,14),
                ([.3,.3,.4],l,p,12,24),([.85,.14,.01],m,280,10,65),
                ([.4,.2,.4],p,h,17,32),([.04,.55,.41],130,m,14,60),
                ([.96,.03,.01],m,260,12,30),([.2,.7,.1],p,l,40,18)]:
            starts.append(post.to_z(w,[one,two,third],[a1,a2,195 if third>=900 else 95]))
    starts+=[np.zeros(8)]
    if round_id:
        starts+=list(np.array(starts)+rng.standard_normal((len(starts),8))*1.4)
    modes=[]
    for x in starts:
        if role:x[1]-=np.logaddexp(0,x[0])
        op=minimize(target,np.clip(x,lower,upper),jac=True,method='L-BFGS-B',bounds=bounds,
                    options={'maxiter':300,'ftol':1.e-13,'gtol':1e-6})
        if not np.isfinite(op.fun) or any(np.linalg.norm(op.x-e[0])<.025 for e in modes):continue
        x=op.x
        H=np.array([(target(x+d)[1]-target(x-d)[1])/.0002 for d in .0001*np.eye(8)])
        # Scale for an active face with a nonzero one-sided slope.
        H=(H+H.T)/2+np.diag((.75*op.jac)**2)
        v,Q=np.linalg.eigh(H)
        V=(Q/np.maximum(v,.05)) @ Q.T
        modes.append((x,V,-op.fun+.5*np.linalg.slogdet(V)[1]))
    modes=sorted(modes,key=lambda e:-e[2])[:10]
    p=.72*softmax([x[2] for x in modes])+.28/len(modes)
    comps=[]
    for (x,V,_),prob in zip(modes,p):
        for scale,f,df in [(1.04,.72,9),(2.8,.23,5),(6.,.05,3)]:
            comps.append((x,V*scale,prob*f,df))
    return comps
def integrate(post,s,r,comps,n,rng,train=False):
    loc,cov,p,df=map(np.array,zip(*comps))
    L=np.linalg.cholesky(cov)
    x,q=student_t_mixture_draw_and_logpdf(rng,n,loc,L,np.linalg.inv(L),np.linalg.slogdet(L)[1],p/p.sum(),df)
    sel=maskof(post,s,r,x)
    z=transform(x[sel],event(s)=='role')
    lp=np.concatenate([sum(post.log_prior_and_lik(y)) for y in np.array_split(z,1+len(z)//2048)])
    w,_,_=post.to_phys(z)
    lw=lp-q[sel];a=softmax(lw)
    if train:
        mu=a @ x[sel];y=x[sel]-mu
        V=(y.T*a) @ y
        wide=[(mu,V+np.eye(8)*1e-5,.20,10)]
        u=y @ np.linalg.eigh(V)[1][:,-1]
        for take in (u<=0,u>0):
            v=a[take]
            if v.sum()<.01:continue
            b=v/v.sum();k=x[sel][take];m=b @ k
            wide.append((m,((k-m).T*b) @ (k-m)+.08*V+np.eye(8)*1e-5,.25*v.sum(),9))
        return [(x,c,.55*f,d) for x,c,f,d in comps]+wide
    return dict(n=n,inside=int(sel.sum()),logZ=float(logsumexp(lw)-math.log(n)),
        ess=float(1/(a @ a)),share=float(a.max()),w=(a @ w).tolist())
def combine(s,raw):
    regs=sides(s);z=np.array([[a['logZ'] for a in raw[r]] for r in regs])
    w=np.array([[a['w'] for a in raw[r]] for r in regs])
    e=np.array([[a['ess'] for a in raw[r]] for r in regs])
    top=np.array([[a['share'] for a in raw[r]] for r in regs])
    p=softmax(z,axis=1);u=softmax(logsumexp(z,axis=1))
    ev=np.array([r in ['yes','B','D'] for r in regs])
    wrep=(softmax(z,axis=0)[:,:,None]*w).sum(0)
    prep=ev @ softmax(z,axis=0)
    out=dict(w=(softmax(z)[:,:,None]*w).sum((0,1)).tolist(),logZ=float(logsumexp(z)-np.log(z.shape[1])),
        prob=float(u[ev].sum()),opposite=float(u[~ev].sum()),se_p=float(prep.std(ddof=1)/2),
        se_w=float(wrep.std(axis=0,ddof=1).max()/2),strata={})
    bad=[]
    for j,r in enumerate(regs):
        d=dict(mass=float(u[j]),ess=float(1/(p[j]**2/e[j]).sum()),max_share=float((p[j]*top[j]).max()),
               se_logZ=float(z[j].std(ddof=1)/2),logZ=float(logsumexp(z[j])-math.log(4)),
               weights=(p[j] @ w[j]).tolist())
        out['strata'][r]=d
        if (u[j]>=1e-6 or (s=='05FW008' and r=='yes')) and (d['ess']<400 or d['max_share']>.02 or d['se_logZ']>.1):
            bad.append(r)
    if max(out['se_p'],out['se_w'])>.005:bad.append('se')
    out['issues']=bad
    return out
def compare(s,main,ref):
    k=event(s)
    gap=max(abs(main['w_S%d_mean'%(i+1)]-v) for i,v in enumerate(ref['w']))
    q=ref['prob'];o=ref['opposite']
    small=1e-6<=min(q,o)<.02
    odds=math.log(q/o) if q>0 and o>0 else None
    a=main['is_'+k];b=main['is_not_'+k]
    delta=abs(math.log(a/b)-odds) if a>0 and b>0 and odds is not None else None
    eff=main[('ess_' if q<o else 'ess_not_')+k]
    md=abs(a-q);mc=abs(main['mc_'+k]-q);dz=abs(main['logZ']-ref['logZ'])
    abcd=max(abs(main['is_'+r]-v['mass']) for r,v in ref['strata'].items()) if s==FO else 0.
    why=dict(reference=bool(ref['issues']),gate=not main['passed'],weight=gap>.01,logZ=dz>.10,
        IS_mass=md>.02,chain_mass=mc>.02,region=abcd>.02,odds=small and (delta is None or delta>.5),
        conditional=small and eff<100)
    return dict(dw=gap,dz=dz,dm=md,dmc=mc,abcd=abcd,small=small,delta_logit=delta,conditional_ess=eff,
                failed=[k for k,v in why.items() if v])
def run(s,b,i,j,main):
    path=R/'results'/'reference'/f'{s}_{b}_{i}_{j}.json'
    if path.exists():raise FileExistsError(path)
    t=time.monotonic()
    post=ExactNormalizedPosterior(get_boot_ages(s,b),i/50,j/25)
    out=[]
    for level,n in enumerate([32768,131072]):
        raw={};counts={}
        for r in sides(s):
            key=('sbdis',s,b,i,j,level,r)
            rng=np.random.default_rng(seed(*key,'design'))
            comps=search(post,s,r,level,rng)
            comps=integrate(post,s,r,comps,32768 if level else 12288,rng,True)
            counts[r]=len(comps)
            raw[r]=[integrate(post,s,r,comps,n,np.random.default_rng(seed(*key,k))) for k in range(4)]
        ref=combine(s,raw)
        test=compare(s,main,ref)
        out.append(dict(raw=raw,summary=ref,test=test,counts=counts,elapsed=time.monotonic()-t))
        if not test['failed']:break
    with path.open('x') as f:json.dump(out,f,allow_nan=False)
    print(utc(),s,b,i,j,len(out),test,ref['issues'],out[-1]['elapsed'],flush=True)
def worker(k):
    verify()
    rows=pq.ParquetFile(R/'results/warm_v1/merged.parquet').read(use_threads=False).to_pylist()
    lookup={(a['sample_name'].split('__')[-1],a['bootstrap_idx'],round(a['mean_shift']*50),round(a['sigma_shift']*25)):a for a in rows}
    for s,b,i,j,_ in selection()[k::12]:run(s,b,i,j,lookup[s,b,i,j])
if __name__=='__main__':
    if len(sys.argv)==1:
        (R/'results/reference').mkdir(exist_ok=True)
        ps=[subprocess.Popen([sys.executable,'-B',__file__,str(k)]) for k in range(1,12)]
        try:worker(0)
        finally:codes=[p.wait() for p in ps]
        if any(codes):raise RuntimeError(codes)
    else:worker(int(sys.argv[1]))
