from kernel import *
from faces import fixed,event
def gate(d):
    k=d['primary']
    left=d['is_'+k]<.5
    side=d[('is_' if left else 'is_not_')+k]
    eff=d[('ess_' if left else 'ess_not_')+k]
    checks=dict(conditional=not (5e-7<=side<.02 and eff<100),range=d['seed_range']<=.02,sd=d['sd']<=.01,start=d['start_gap']<=.01,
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
    q=fixed(model,modes,train,idx)
    a=modes[0][0];z=modes[1][0] if len(modes)>1 else model.anchors()[3]
    seeds=[env.seed(*key,'chain',r) for r in range(M)]
    starts=np.stack([a]*4+[z]*4)
    if alt:starts=np.vstack([model.anchors()[[2,3,4,5]],model.anchors()[[6,7,8,10]]])
    pre=perf_counter()-t
    tr,st,mv,rw=simulate(model,q,starts,seeds,STEPS[idx])
    d=summary(model,tr,st,mv,rw)
    d.update(primary=event(name.split('__')[-1]),n_modes=len(modes),n_components=len(q.p),prep_s=pre,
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
