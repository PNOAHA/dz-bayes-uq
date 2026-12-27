"""Post-registration exploration. No changes to the registered fit, thresholds or classifications."""
from env import *
import subprocess
from kernel_v2 import attempt,gate
from kernel import simulate,summary,STEPS,BURN,FRESH,M
from faces import selection2
from model import bank,Model
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sbdis import sides,ExactNormalizedPosterior,search,integrate,student_t_mixture_draw_and_logpdf,maskof,transform,event
from scipy.special import softmax,logsumexp
out=R/'results/exploration'
def valleys(x,h,lo,hi):
    edges=np.arange(lo,hi+h/4,h/4);centers=.5*(edges[1:]+edges[:-1])
    y=np.histogram(x,bins=edges)[0].astype(float)
    sm=gaussian_filter1d(y,4)
    peaks=find_peaks(sm,prominence=sm.max()*.015,distance=16)[0]
    choices=[]
    for k,l in zip(peaks,peaks[1:]):
        j=k+np.argmin(sm[k:l+1])
        q=centers[j];ratio=sm[j]/min(sm[k],sm[l]);p=(x<q).mean()
        if ratio<.55 and .02<=p<=.98:
            choices.append(dict(left=centers[k],right=centers[l],cut=q,ratio=ratio,p=p))
    return choices
def independent(s,b,i,j,probes,age):
    # New streams, fixed independent constructions. Accumulate masses for marginal split checks.
    post=ExactNormalizedPosterior(age,i/50,j/25)
    reps=[];masses=[];eff=[]
    for r in sides(s):
        key=('check_splits',s,b,i,j,r)
        rng=np.random.default_rng(seed(*key,'design'))
        comps=search(post,s,r,1,rng)
        comps=integrate(post,s,r,comps,32768,rng,True)
        loc,cov,p,df=map(np.array,zip(*comps))
        L=np.linalg.cholesky(cov)
        a=[];d=[];ee=[]
        for n in range(4):
            x,q=student_t_mixture_draw_and_logpdf(np.random.default_rng(seed(*key,n)),65536,loc,L,np.linalg.inv(L),np.linalg.slogdet(L)[1],p/p.sum(),df)
            mask=maskof(post,s,r,x);z=transform(x[mask],event(s)=='role')
            lp=np.concatenate([sum(post.log_prior_and_lik(y)) for y in np.array_split(z,1+len(z)//2048)])
            w,m,sd=post.to_phys(z)
            vals=np.column_stack([w[:,0],m[:,0],m[:,2]])
            lw=lp-q[mask];pr=softmax(lw)
            ee.append(1/(pr@pr))
            a.append(logsumexp(lw)-np.log(65536))
            d.append([pr[vals[:,e['idx']]<e['cut']].sum() for e in probes])
        reps.append(a);masses.append(d);eff.append(ee)
    z=np.stack(reps);m=np.array(masses)
    replicate=(softmax(z,axis=0)[:,:,None]*m).sum(0)
    ix=softmax(logsumexp(z,axis=1))>1e-6
    emin=np.min((1/(softmax(z,axis=1)**2/np.array(eff)).sum(1))[ix])
    for v,p,se in zip(probes,(softmax(z)[:,:,None]*m).sum((0,1)),replicate.std(0,ddof=1)/2):
        v.update(estimate=p,se=se,ess=emin,check=bool(se<=.005 and emin>=400 and abs(p-v['p'])<=.02))
def worker(k):
    records=pq.ParquetFile(R/'results/warm_v2/merged.parquet').read(use_threads=False).to_pylist()
    data=inputs();rows=[]
    for s,b,i,j,c in selection2()[k::12]:
        t=time.monotonic();name=data[s][0];age=resample(data[s],b);pool=bank(age)
        match=next(a for a in records if a['sample_name']==name and a['bootstrap_idx']==b and a['mean_shift']==i/50 and a['sigma_shift']==j/25)
        idx=int(match['retried'])
        d,(tr,st,starts,q)=attempt(name,age,b,i,j,20260609,pool,False,idx,True)
        dif=max(abs(v-match[f]) for f,v in d.items() if isinstance(v,(int,float,np.number)) and f not in ('attempt_s','prep_s'))
        assert dif<=1e-10 and match['chain_seeds']==d['chain_seeds']
        model=Model(age,i/50,j/25)
        w,m,sg=model.decode(tr[:,BURN:].reshape(-1,8))
        probes=[]
        for tag,x,h,lo,hi in [('S1',w[:,0],.012,-.1,1.1),('mu1',m[:,0],2,0,450),('mu3',m[:,2],45,-500,4000)]:
            for v in valleys(x,h,lo,hi):
                v.update(tag=tag,idx=['S1','mu1','mu3'].index(tag),h=h)
                left=x<v['cut']
                v.update(left_w=w[left].mean(0).tolist(),right_w=w[~left].mean(0).tolist())
                probes.append(v)
        if probes:independent(s,b,i,j,probes,age)
        # Pair identical random numbers, independent of method ordering; alternate order of timing.
        modes={}
        if c>=0 or s=='SL0929':
            seeds=[int(a,16) for a in match['chain_seeds'].split(',')]
            for local in ([False,True] if b%2==0 else [True,False]):
                k0=time.monotonic()
                trace,sums,mv,rw=simulate(model,q,starts,seeds,STEPS[idx],local=local)
                kernel_s=time.monotonic()-k0
                x=summary(model,trace,sums,mv,rw)
                assert np.array_equal(sums,st)
                modes['hybrid' if local else 'pure']={a:float(x[a]) for a in ['rhat','bulk','tail','seed_range','start_gap','rw_accept','w_S1_mean','w_S2_mean','w_S3_mean','weight_gap']}
                modes['hybrid' if local else 'pure']['seconds']=kernel_s
        row=dict(sample=s,b=b,i=i,j=j,cell=c,difference=float(dif),splits=probes,local=modes)
        rows.append(row)
        print(utc(),s,b,i,j,'splits',len(probes),time.monotonic()-t,flush=True)
    with (out/f'worker{k}.json').open('x') as f:json.dump(rows,f,allow_nan=False)
def collect():
    import pandas as pd
    data=[r for k in range(12) for r in json.loads((out/f'worker{k}.json').read_text())]
    assert len(data)==153
    splits=[];local=[]
    for row in data:
        ids={k:v for k,v in row.items() if k not in ('splits','local')}
        for x in row['splits']:splits.append(dict(ids,**x))
        if row['local']:
            e=dict(ids)
            for method,d in row['local'].items():e.update({method+'_'+k:v for k,v in d.items()})
            local.append(e)
    for dest,items in [('splits',splits),('ablation',local),('replay',[{k:v for k,v in r.items() if k not in ('splits','local')} for r in data])]:
        pd.DataFrame(items).to_csv(out.parent/(dest+'.csv'),index=False,mode='x')
if __name__=='__main__':
    if len(sys.argv)==1:
        out.mkdir()
        ps=[subprocess.Popen([sys.executable,'-B',__file__,str(k)]) for k in range(1,12)]
        try:worker(0)
        finally:codes=[p.wait() for p in ps]
        if any(codes):raise RuntimeError(codes)
        collect()
    else:worker(int(sys.argv[1]))
