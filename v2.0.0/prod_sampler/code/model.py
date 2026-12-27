"""Normalized model in ALR weights and six standardized Gaussian coordinates."""
import numpy as np
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
L2=np.log(2*np.pi)
class Model:
    def __init__(self,age,u,v):
        self.a,self.c=np.unique(age,return_counts=True)
        self.c=self.c.astype(float)
        self.n=len(age)
        self.mc=np.array([130.,280.,1900.])*(1+u)
        self.ms=np.array([13.,28.,190.])
        self.lsd=np.sqrt(np.log1p((.2/(1+v))**2))
        self.lc=np.log(np.array([15.,30.,100.])*(1+v))-.5*self.lsd**2
    def encode(self,w,m,s):
        return np.r_[np.log(np.array(w[:2])/w[2]),(np.array(m)-self.mc)/self.ms,(np.log(s)-self.lc)/self.lsd]
    def decode(self,x):
        w=softmax(np.column_stack((x[:,:2],np.zeros(len(x)))),axis=1)
        return w,self.mc+x[:,2:5]*self.ms,np.exp(self.lc+self.lsd*x[:,5:])
    def eval(self,x,grad=False):
        # One observation per distinct age, exact multiplicities.
        x=np.atleast_2d(x)
        logw=np.column_stack((x[:,:2],np.zeros(len(x))))
        logw-=logsumexp(logw,axis=1,keepdims=True)
        m=self.mc+x[:,2:5]*self.ms
        ls=self.lc+self.lsd*x[:,5:]
        prior=np.log(2)-3*L2+logw.sum(1)-.5*(x[:,2:]**2).sum(1)
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            ds=(self.a-m[:,:,None])*np.exp(-ls[:,:,None])
            ar=(logw-ls-.5*L2)[:,:,None]-.5*ds**2
            if grad:
                ll=logsumexp(ar,axis=1)
                r=np.exp(ar-ll[:,None,:])*self.c
                g=-x.copy()
                g[:,:2]=r[:,:2,:].sum(2)+1-(self.n+3)*np.exp(logw[:,:2])
                g[:,2:5]+=self.ms*np.exp(-ls)*(ds*r).sum(2)
                g[:,5:]+=self.lsd*((ds**2-1)*r).sum(2)
                return -float((prior+ll@self.c)[0]),-g[0]
            t=np.maximum(np.maximum(ar[:,0],ar[:,1]),ar[:,2])
            ll=(t+np.log(np.exp(ar[:,0]-t)+np.exp(ar[:,1]-t)+np.exp(ar[:,2]-t)))@self.c
        return np.where(np.isfinite(ll),ll,-np.inf),prior
    def lp(self,x):
        a,b=self.eval(x)
        return a+b
    def physical(self,x):
        w,m,s=self.decode(x)
        like,_=self.eval(x)
        return like-.5*(x[:,2:]**2).sum(1)-np.log(s).sum(1)-3*(np.log(self.lsd)+.5*L2)
    def fast(self,x):
        # Avoid reductions through generic logsumexp for the frequent small RW batches.
        a,b=x[:,0],x[:,1]
        logw=np.column_stack((a,b,np.zeros(len(x))))-np.logaddexp(np.logaddexp(a,b),0)[:,None]
        ls=self.lc+self.lsd*x[:,5:]
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            ds=(self.a-(self.mc+x[:,2:5]*self.ms)[:,:,None])*np.exp(-ls[:,:,None])
            ar=(logw-ls-.5*L2)[:,:,None]-.5*ds**2
            t=np.maximum(np.maximum(ar[:,0],ar[:,1]),ar[:,2])
            ll=(t+np.log(np.exp(ar[:,0]-t)+np.exp(ar[:,1]-t)+np.exp(ar[:,2]-t)))@self.c
        return np.where(np.isfinite(ll),ll,-np.inf)+np.log(2)-3*L2+logw.sum(1)-.5*(x[:,2:]**2).sum(1)
    def batch(self,x):
        return np.concatenate([self.fast(x[t:t+1536]) for t in range(0,len(x),1536)])
    def anchors(self):
        ages=np.repeat(self.a,self.c.astype(int))
        y=ages[ages<600]; old=ages[ages>=600]
        if len(y)==0:y=ages
        l,p,m,h,t=np.quantile(y,[.10,.32,.5,.82,.975])
        far=np.median(old) if len(old) else self.mc[2]
        tail=max(t,h+40)
        sy=np.clip(np.std(y),20,90); so=np.clip(np.std(old),80,260) if len(old) else np.exp(self.lc[2])
        young=len(y)/(len(ages)+2); z=max(.01,1-young)
        out=[np.zeros(8)]
        # Quantile centres, swapped young roles, broad and compact assignments, third-component descent.
        for r,a,b,c,sa,sb,sc in [
            (.50,p,h,far,18,32,so),(.08,self.mc[0],m,far,14,sy,so),
            (.82,m,self.mc[1],self.mc[2],16,sy,so),(.12,self.mc[0],m,tail,14,14,95),
            (.72,p,h,tail,25,30,95),(.85,m,l,tail,12,24,90),
            (.96,m,self.mc[1],far,9,28,so),(.04,self.mc[0],m,far,15,10,so),
            (.7,p,h,far,12,55,so),(.35,l,p,t,12,18,90),
            (.75,m,h,(t+900)/2,9,45,100),(.6,m,p,far,45,15,so),
            (.33,l,m,self.mc[2],12,70,110),(.6,p,t,far,30,25,so),
            (.5,p,m,tail,12,15,100),(.8,p,h,self.mc[2],11,75,100)]:
            c3=.13 if c<900 else z
            out.append(self.encode([(1-c3)*r,(1-c3)*(1-r),c3],[a,b,c],[sa,sb,sc]))
        return np.array(out)
    def search(self,starts):
        candidates=[]
        for start in starts:
            op=minimize(self.eval,start,args=(True,),jac=True,method='BFGS',
                        options={'gtol':3e-5,'maxiter':160})
            if not np.isfinite(op.fun) or not np.linalg.norm(op.jac)<.01:continue
            x=op.x
            if any(np.linalg.norm(x-a[0])<.02 for a in candidates):continue
            h=1.e-4
            H=np.array([(self.eval(x+d,True)[1]-self.eval(x-d,True)[1])/(2*h) for d in np.eye(8)*h])
            e,Q=np.linalg.eigh((H+H.T)/2)
            if e.min()<=0:continue
            cov=(Q/np.maximum(e,.025))@Q.T
            candidates.append((x,cov,-op.fun+.5*np.linalg.slogdet(cov)[1]+4*L2))
        return sorted(candidates,key=lambda a:-a[2])
def bank(age):
    # Canonical points independent of requested subset, chunk boundaries and completion order.
    pool=[]
    for i,j in [(0,0),(-5,-5),(-5,5),(5,-5),(5,5)]:
        model=Model(age,i/50,j/25)
        modes=model.search(model.anchors())
        for x,cov,z in modes[:9]:
            w,m,s=model.decode(x[None,:])
            pool.append((i,j,w[0],m[0],s[0]))
    return pool
def find(model,i,j,pool,retry,rng):
    anchors=model.anchors()
    starts=list(anchors) if pool is None or retry else list(anchors[:8])
    if pool is not None:
        hot=[]
        for a,b,w,m,s in sorted(pool,key=lambda e:(i-e[0])**2+(j-e[1])**2):
            x=model.encode(w,m,s)
            if not any(np.linalg.norm(x-o)<1.35 for o in hot):hot.append(x)
            if len(hot)>= (28 if retry else 12):break
        starts+=hot
    if retry:starts+=list(anchors+rng.normal(size=anchors.shape)*.65)
    modes=model.search(starts) or model.search(anchors)
    if not modes:raise RuntimeError('no positive-curvature mode')
    return modes
