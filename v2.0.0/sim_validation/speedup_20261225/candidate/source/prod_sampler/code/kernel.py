"""Fixed-proposal i-SIR followed every eighth transition by a symmetric RW."""
import env
import numpy as np
from scipy.special import logsumexp,softmax,gammaln
from model import Model,find
from diagnostics import diag
from time import perf_counter
BURN=256
STEPS=(4352,33024)
FRESH=12
M=8
EVENTS=['high','down','role','A','B','C','D']
def flags(w,m):
    h=m[:,0]>=170
    d=m[:,2]<900
    return [h,d,(w[:,1]>.5)&(m[:,1]<190),~h&d,h&~d,~h&~d,h&d]
class Mix:
    def __init__(self,means,covs,p):
        self.loc=np.stack(means)
        self.L=np.linalg.cholesky(np.array(covs))
        self.inv=np.linalg.inv(self.L)
        self.p=np.array(p)/sum(p)
        self.df=7.
        d=8; f=self.df
        self.const=np.log(self.p)+gammaln((d+f)/2)-gammaln(f/2)-d/2*np.log(f*np.pi)-np.linalg.slogdet(self.L)[1]
    def draw(self,rng,n,*,out=None):
        j=rng.choice(len(self.p),n,p=self.p)
        noise=rng.standard_normal((n,8))/np.sqrt(rng.chisquare(self.df,(n,1))/self.df)
        x=np.empty_like(noise) if out is None else out
        for k,loc in enumerate(self.loc):
            mask=j==k
            x[mask]=loc+noise[mask]@self.L[k].T
        return x
    def pieces(self,x):
        # Same component-major C layout without the final list-to-array copy.
        parts=np.empty((len(self.loc),len(x)),dtype=np.float64)
        for row,loc,A,c in zip(parts,self.loc,self.inv,self.const,strict=True):
            u=(x-loc)@A.T
            r2=np.einsum('ij,ij->i',u,u)
            np.subtract(c,(self.df+8)*.5*np.log1p(r2/self.df),out=row)
        return parts
    def lq(self,x):
        y=self.pieces(x)
        a=y.max(0)
        y-=a  # private result of pieces(); proposal() still gets unshifted pieces
        return a+np.log(np.exp(y).sum(0))
def proposal(model,modes,rng,retry):
    loc=[e[0] for e in modes];cov=[e[1]*1.08 for e in modes]
    raw=softmax([e[2] for e in modes])
    probs=list(.70*raw+.25/len(raw))
    # 5% independent, broad prior-centred t even if the entire mode search missed a region.
    broad=np.diag([9.,9.,6.,6.,9.,4.,4.,4.])
    base=Mix(loc+[np.zeros(8)],cov+[broad],probs+[.05])
    x=base.draw(rng,49152 if retry else 12288)
    pieces=base.pieces(x)
    lw=model.batch(x)-logsumexp(pieces,axis=0)
    groups=pieces[:-1].argmax(0)
    extra=[]
    # Discard the training sample. Weighted local moments allow skew beyond the Hessian.
    for k in range(len(loc)):
        mask=groups==k
        if mask.sum()<100:continue
        a=softmax(lw[mask]);z=x[mask]
        if 1/(a@a)<30:continue
        mean=a@z
        V=((z-mean).T*a)@(z-mean)
        extra.append((mean,.91*V+.10*cov[k],logsumexp(lw[mask])))
        if retry and len(a)>1000:
            v=np.linalg.eigh(V)[1][:,-1]
            for cut in [(z-mean)@v>0,(z-mean)@v<=0]:
                b=a[cut]/max(a[cut].sum(),1e-300);y=z[cut]
                if b.sum()<.99 or b@b>.02:continue
                u=b@y
                extra.append((u,((y-u).T*b)@(y-u)+.12*cov[k],logsumexp(lw[mask][cut])))
    if not extra:return base
    return Mix(loc+[r[0] for r in extra]+[np.zeros(8)],cov+[r[1] for r in extra]+[broad],
               list(np.array(probs)*(.50/.95))+list(.45*softmax([r[2] for r in extra]))+[.05])
def simulate(model,q,starts,seeds,steps,local=True):
    """Each chain has a separate PCG64 stream. Batch only the density evaluations."""
    streams=[np.random.default_rng(v) for v in seeds]
    now=starts.copy()
    lp=model.fast(now);old=lp-q.lq(now)
    trace=np.empty((steps,M,8));replace=accept=0
    rw=q.L[0]*.68
    stats=[]
    for off in range(0,steps,1024):
        n=min(steps-off,1024)
        # Fill exactly the old concatenate ranges, in the same per-chain RNG order.
        x=np.empty((M*n*FRESH,8),dtype=np.float64)
        unif=[];odds=[];walk=[];mh=[]
        for k,rng in enumerate(streams):
            q.draw(rng,n*FRESH,out=x[k*n*FRESH:(k+1)*n*FRESH])
            unif.append(rng.random(n));odds.append(rng.logistic(size=n))
            walk.append(rng.normal(size=(n//8,8))@rw.T)
            mh.append(-rng.exponential(size=n//8))
        p=model.batch(x);lw=p-q.lq(x)
        W=lw.reshape(M,n,FRESH)
        ls=logsumexp(W,axis=2)
        if not np.isfinite(ls).all():raise FloatingPointError('non-finite i-SIR')
        cdf=np.cumsum(np.exp(W-ls[:,:,None]),axis=2)
        jj=np.minimum((cdf<np.array(unif)[:,:,None]).sum(2),FRESH-1)+FRESH*np.arange(M*n).reshape(M,n)
        odds=(ls-np.array(odds)).T
        jj=jj.T
        walk=np.swapaxes(walk,0,1);mh=np.array(mh).T
        for t in range(n):
            move=odds[t]>old
            idx=jj[t]
            now=np.where(move[:,None],x[idx],now)
            lp=np.where(move,p[idx],lp)
            old=np.where(move,lw[idx],old)
            replace+=move.sum()
            if local and t%8==7:
                y=now+walk[t//8]
                py=model.fast(y)
                ok=mh[t//8]<(py-lp)
                now=np.where(ok[:,None],y,now);lp=np.where(ok,py,lp)
                old=np.where(ok,py-q.lq(y),old)
                accept+=ok.sum()
            trace[off+t]=now
        # Stable per-chain block sufficient statistics, fresh draws only.
        a=lw.reshape(M,-1);z=a.max(1)
        t=np.exp(a-z[:,None]);t2=t*t
        w,mu,_=model.decode(x)
        sums=[z,t.sum(1),t2.sum(1),*np.einsum('ij,ijk->ki',t,w.reshape(M,-1,3))]
        for mask in flags(w,mu):
            mask=mask.reshape(M,-1)
            for f in (mask,~mask):
                sums.extend([np.einsum('ij,ij->i',t,f),np.einsum('ij,ij->i',t2,f)])
        stats.append(np.stack(sums,axis=1))
    a=np.stack(stats)
    factor=np.exp(a[:,:,0]-a[:,:,0].max(0))
    totals=(a*factor[:,:,None]).sum(0)
    totals[:,0]=a[:,:,0].max(0)
    for k in [2]+list(range(7,a.shape[2],2)):totals[:,k]=(a[:,:,k]*factor**2).sum(0)
    return trace.transpose(1,0,2),totals,float(replace/(M*steps)),float(accept*8/(M*steps))
def diagnostics_is(t,steps):
    z=t[:,0].max();a=np.exp(t[:,0]-z);s=a@t[:,1]
    out=dict(logZ=z+np.log(s/(M*steps*FRESH)),is_ess=s*s/(a**2@t[:,2]),max_share=1/s,
             min_chain_is_ess=min(t[:,1]**2/t[:,2]),max_chain_share=max(1/t[:,1]))
    for k,v in enumerate(a@t[:,3:6]/s):out['is_S'+str(k+1)]=v
    for k,key in enumerate(EVENTS):
        u,v,r,f=t[:,6+4*k:10+4*k].T
        out['is_'+key]=(a@u)/s
        out['is_not_'+key]=(a@r)/s
        for pre,b,d in [('ess_',u,v),('ess_not_',r,f)]:
            den=a**2@d
            out[pre+key]=(a@b)**2/den if den>0 else 0.
    return out
def summary(model,tr,stats,move,rw):
    steps=tr.shape[1];x=tr[:,BURN:].reshape(-1,8)
    w,mu,sig=model.decode(x)
    out=dict(n_steps=steps,n_walkers=M,acceptance_fraction=move,rw_accept=rw,
             log_evidence_proxy=max(model.physical(block).max() for block in np.array_split(x,1+len(x)//2048)))
    out.update(diagnostics_is(stats,steps))
    for k in range(3):
        lab=f'S{k+1}'
        for prefix,Y in [('w',w),('mu',mu),('sig',sig)]:
            out[f'{prefix}_{lab}_mean']=Y[:,k].mean()
            out[f'{prefix}_{lab}_std']=Y[:,k].std(ddof=int(prefix=='w'))
        out[f'w_{lab}_q05'],out[f'w_{lab}_q95']=np.quantile(w[:,k],[.05,.95])
        y=w[:,k].reshape(M,-1)
        d=diag(y)
        for name in ['seed_range','sd','rhat','bulk','tail']:out[name+'_'+lab]=d[name]
        out['start_gap_'+lab]=abs(y[:4].mean()-y[4:].mean())
    for key,f in zip(EVENTS,flags(w,mu)):out['mc_'+key]=f.mean()
    for key in ['seed_range','sd','rhat','bulk','tail','start_gap']:
        out[key]=(min if key in ['bulk','tail'] else max)(out[key+f'_S{k}'] for k in (1,2,3))
    out['weight_gap']=max(abs(out[f'w_S{k}_mean']-out[f'is_S{k}']) for k in (1,2,3))
    out['mass_gap']=max(abs(out['is_'+k]-out['mc_'+k]) for k in EVENTS[:3])
    return out
def gate(d):
    checks=dict(range=d['seed_range']<=.02,sd=d['sd']<=.01,start=d['start_gap']<=.01,
        rhat=d['rhat']<1.01,bulk=d['bulk']>=400,tail=d['tail']>=400,
        ess=d['is_ess']>=3200,share=d['max_share']<=.01,
        chainess=d['min_chain_is_ess']>=400,chainshare=d['max_chain_share']<=.02,
        weights=d['weight_gap']<=.01,mass=d['mass_gap']<=.02,
        finite=all(np.isfinite(v) for v in d.values() if isinstance(v,(int,float,np.number))))
    return ','.join(k for k,v in checks.items() if not v)
def attempt(name,age,b,i,j,base,pool,alt,idx,save=False):
    t=perf_counter();model=Model(age,i/50,j/25)
    key=(base,name,b,i,j,idx)
    train=np.random.default_rng(env.seed(*key,'train'))
    modes=find(model,i,j,pool,idx,train)
    q=proposal(model,modes,train,idx)
    a=modes[0][0];z=modes[1][0] if len(modes)>1 else model.anchors()[3]
    seeds=[env.seed(*key,'chain',r) for r in range(M)]
    starts=np.stack([a]*4+[z]*4)
    if alt:starts=np.vstack([model.anchors()[[2,3,4,5]],model.anchors()[[6,7,8,10]]])
    pre=perf_counter()-t
    tr,st,mv,rw=simulate(model,q,starts,seeds,STEPS[idx])
    d=summary(model,tr,st,mv,rw)
    d.update(n_modes=len(modes),n_components=len(q.p),prep_s=pre,
        chain_seeds=','.join(f'{k:032x}' for k in seeds),training_seed=f"{env.seed(*key,'train'):032x}",
        start_distance=float(np.linalg.norm(starts[0]-starts[4])),attempt_s=perf_counter()-t)
    if save:return d,(tr,st,starts,q)
    return d
def fit(name,age,b,i,j,base,pool,alt=False,runner=attempt):
    first=runner(name,age,b,i,j,base,pool,alt,0);initial=gate(first)
    d=runner(name,age,b,i,j,base,pool,alt,1) if initial else first.copy()
    reason=gate(d)
    d.update(sample_name=name,n_zircons=len(age),bootstrap_idx=b,mean_shift=i/50,sigma_shift=j/25,
        base_seed=base,warm=pool is not None,alt_start=alt,first_s=first['attempt_s'],
        extra_s=d['attempt_s'] if initial else 0.,first_failure=initial,retried=bool(initial),
        passed=not reason,failure=reason,first_range=first['seed_range'],first_share=first['max_chain_share'],
        first_ess=first['min_chain_is_ess'],first_rhat=first['rhat'],first_chain_seeds=first['chain_seeds'])
    return d
