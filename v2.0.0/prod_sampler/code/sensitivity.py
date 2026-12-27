"""Exploratory sensitivity audit only. Rebuild the reference proposals in each replicate.
Integrate on both sides of the original face; enrich components by narrow bins of w1."""
from sbdis import *
import pandas as pd
cases=[('SL0929',13,3,2),('R31370-S12654',28,-5,-5),('SL0929',26,3,-1),('SL0929',93,0,4),
       ('SL0931',85,1,5),('R31370-S12652',6,-2,-5)]
def refine(post,s,r,comps,rng):
    loc,cov,p,df=map(np.array,zip(*comps));L=np.linalg.cholesky(cov)
    x,q=student_t_mixture_draw_and_logpdf(rng,49152,loc,L,np.linalg.inv(L),np.linalg.slogdet(L)[1],p/p.sum(),df)
    ok=maskof(post,s,r,x);z=x[ok]
    lp=np.concatenate([sum(post.log_prior_and_lik(y)) for y in np.array_split(z,1+len(z)//2048)])
    w,_,_=post.to_phys(z);a=softmax(lp-q[ok])
    bins=np.digitize(w[:,0],[.03,.09,.17,.25,.33,.41,.5,.65,.8])
    add=[]
    for k in np.unique(bins):
        t=bins==k;mass=a[t].sum()
        if mass<1.e-6:continue
        b=a[t]/mass
        if b@b>.2:continue
        m=b@z[t];v=z[t]-m
        V=(v.T*b)@v
        add.append((m,V*1.2+np.eye(8)*.003,mass**.6,8))
    if not add:return comps
    return [(x,c,.55*f/sum(p),d) for x,c,f,d in comps]+[(x,c,.45*f/sum(y[2] for y in add),d) for x,c,f,d in add]
def task(k):
    s,b,i,j=cases[k]
    post=ExactNormalizedPosterior(get_boot_ages(s,b),i/50,j/25)
    raw={}
    for r in sides(s):
        a=[]
        for l in range(4):
            rng=np.random.default_rng(seed('sensitivity',s,b,i,j,r,l))
            comps=search(post,s,r,1,rng)
            comps=integrate(post,s,r,comps,24576,rng,True)
            comps=refine(post,s,r,comps,rng)
            a.append(integrate(post,s,r,comps,196608,rng))
        raw[r]=a
    result=combine(s,raw)
    with (R/f'results/flag_checks/sensitivity_{k}.json').open('x') as f:json.dump(dict(raw=raw,summary=result),f,allow_nan=False)
    print(s,b,result,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:task(int(sys.argv[1]))
    else:
        ps=[subprocess.Popen([sys.executable,'-B',__file__,str(k)]) for k in range(1,len(cases))]
        try:task(0)
        finally:codes=[p.wait() for p in ps]
        if any(codes):raise RuntimeError(codes)
