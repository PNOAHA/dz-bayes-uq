from kernel import *
from faces import fixed,event
from model import L2


class BatchModel(Model):
    """Tile only pointwise work inside one original Model.batch slice."""
    def fast(self, x):
        # Keep starts, random walks, partial batches and other layouts on Model.fast.
        if (x.shape != (1536, 8) or x.dtype != np.float64 or
                not x.flags.c_contiguous or self.a.dtype != np.float64 or
                not 1 <= len(self.a) <= 111):
            return super().fast(x)

        # One model per attempt, one caller. No returned value aliases the workspace.
        if not hasattr(self, '_workspace'):
            width = len(self.a)
            # Exact divisors, multiples of 64 rows. At most 128 KiB per plane.
            rows = next(r for r in (1536, 768, 512, 384, 256, 192, 128)
                        if r * width <= 16384)
            self._workspace = (np.empty((rows, 3, width), dtype=np.float64),
                               np.empty((3, rows, width), dtype=np.float64),
                               np.empty((1536, width), dtype=np.float64))
        ar, scratch, grid = self._workspace
        peak, delta, term = scratch
        rows = len(ar)

        a,b=x[:,0],x[:,1]
        logw=np.column_stack((a,b,np.zeros(len(x))))-np.logaddexp(np.logaddexp(a,b),0)[:,None]
        ls=self.lc+self.lsd*x[:,5:]
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            centers = (self.mc + x[:,2:5]*self.ms)[:,:,None]
            scale = np.exp(-ls[:,:,None])
            offset = (logw-ls-.5*L2)[:,:,None]
            for start in range(0, len(x), rows):
                s = slice(start, start + rows)
                out = grid[s]
                # The successive contents of ar are a-m, ds, ds**2, .5*ds**2, ar.
                np.subtract(self.a, centers[s], out=ar)
                np.multiply(ar, scale[s], out=ar)
                ar **= 2
                np.multiply(.5, ar, out=ar)
                np.subtract(offset[s], ar, out=ar)
                np.maximum(ar[:,0], ar[:,1], out=peak)
                np.maximum(peak, ar[:,2], out=peak)

                # Separate contiguous inputs/outputs for exp and log. Add left to right.
                np.subtract(ar[:,0], peak, out=delta)
                np.exp(delta, out=out)
                for k in (1, 2):
                    np.subtract(ar[:,k], peak, out=delta)
                    np.exp(delta, out=term)
                    np.add(out, term, out=out)
                np.log(out, out=delta)
                np.add(peak, delta, out=out)

            # Same C-contiguous (1536, distinct ages) @ vector, once per original slice.
            ll = grid @ self.c
        return np.where(np.isfinite(ll),ll,-np.inf)+np.log(2)-3*L2+logw.sum(1)-.5*(x[:,2:]**2).sum(1)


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
    t=perf_counter();model=BatchModel(age,i/50,j/25)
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
