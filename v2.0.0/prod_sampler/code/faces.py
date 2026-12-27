"""Fixed-coordinate approximation of conditional contours for proposal design only."""
from env import *
from scipy.optimize import minimize
from scipy.special import softmax
from kernel import Mix,proposal
def slice_mode(model,x,k,cut):
    free=np.arange(8)!=k
    y=x.copy()
    y[k]=cut
    def fn(t):
        y[free]=t
        a,g=model.eval(y,True)
        return a,g[free]
    op=minimize(fn,x[free],jac=True,method='BFGS',options={'gtol':5e-5,'maxiter':120})
    if not np.linalg.norm(op.jac)<.01:return None
    y[free]=op.x
    v,g=model.eval(y,True)
    H=np.stack([(model.eval(y+h,True)[1]-model.eval(y-h,True)[1])/.0002 for h in np.eye(8)*1.e-4])
    H=(H+H.T)/2
    # Gaussian regression for tangential displacement; width covers a one-sided decaying tail.
    eig,Q=np.linalg.eigh(H[free][:,free])
    if min(eig)<=0:return None
    V=(Q/np.maximum(eig,.03)) @ Q.T
    r=np.zeros(8);r[k]=1;r[free]=-V @ H[free,k]
    sd=1.25/np.sqrt(max(.6,H[k] @ r)+(.85*g[k])**2)
    cov=np.outer(r,r)*sd**2
    cov[np.ix_(free,free)]+=V*1.12
    return y,cov,-v+.5*np.linalg.slogdet(cov)[1]
def fixed(model,modes,rng,retry):
    base=proposal(model,modes,rng,retry)
    slices=[]
    for k,c in [(2,(170-model.mc[0])/13),(4,(900-model.mc[2])/190)]:
        group=[]
        for x,cov,z in modes[:(6 if retry else 3)]:
            if z<modes[0][2]-30:continue
            item=slice_mode(model,x,k,c)
            if item is not None and not any(np.linalg.norm(item[0]-v[0])<.04 for v in group):group.append(item)
        if group:
            for item,p in zip(group,.8*softmax([v[2] for v in group])+.2/len(group)):
                slices.append((*item[:2],.04*p))
    if retry:
        ridge=[]
        for x,cov,z in modes[:3]:
            if z<modes[0][2]-12:continue
            for v in [-1.8,-.8,.8,1.8]:
                item=slice_mode(model,x,0,x[0]+v)
                if item is not None:ridge.append(item)
        if ridge:
            for item,p in zip(ridge,.6*softmax([v[2] for v in ridge])+.4/len(ridge)):
                slices.append((*item[:2],.16*p))
    if not slices:return base
    # Preserve the global 5% component and reduce only the local mixture.
    p=base.p.copy()
    p[:-1]*=(1-p[-1]-sum(v[2] for v in slices))/(1-p[-1])
    return Mix(list(base.loc)+[v[0] for v in slices],list(base.L @ base.L.transpose(0,2,1))+[v[1] for v in slices],
               list(p)+[v[2] for v in slices])
def event(s):
    if s=='05FW008':return 'role'
    if s in ('R31354-S12518','R31370-S12654'):return 'down'
    return 'high'
def verify2():
    verify()
    for line in (R/'registration/preregistered_v2.sha256').read_text().splitlines():
        h,p=line.split('  ')
        if sha(R/p)!=h:raise ValueError(p)
def selection2():
    verify2()
    with (R/'cells_v2.csv').open() as f:
        return [(s,int(b),int(i),int(j),int(c)) for s,b,i,j,c in list(csv.reader(f))[1:]]
