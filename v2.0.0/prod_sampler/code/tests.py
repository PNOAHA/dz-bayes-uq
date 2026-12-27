"""CPU-only tests; no valid full-run invocation, even in dry-run form."""
from env import *
from faces import verify2,selection2
import driver, kernel_v2 as kv
from kernel import Mix,simulate,diagnostics_is,summary
from model import Model,bank,L2
from scipy.special import ndtr,logit
from unittest.mock import patch
import contextlib,io
out=R/'results'
def save(name,rows):
    with (out/(name+'.csv')).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def barriers():
    tests=[]
    for argv in [[],['--full-run'],['--full-run','--confirm-fits','0'],['--study'],['--study','warm','--full-run'],['--study','warm','--confirm-fits','181500']]:
        with patch.object(driver,'inputs',side_effect=AssertionError('unlocked')),contextlib.redirect_stderr(io.StringIO()):
            try:driver.main(argv)
            except SystemExit as e:assert e.code==2
            else:raise AssertionError(argv)
        tests.append(dict(test='blocked '+repr(argv),result='ok'))
    jobs=driver.groups(driver.args_for(['--study','bench']),list(inputs()))
    keys=[(s,b,i,j) for s,b,g in jobs for i,j in g]
    assert len(keys)==len(set(keys))==11880
    assert set(k[1] for k in keys).isdisjoint({a[1] for a in selection2()})
    tests.append(dict(test='bounded benchmark distinct and disjoint',result='ok'))
    path=out/'warm_v2/merged.parquet';records=pq.ParquetFile(path).read(use_threads=False)
    assert records.select(driver.ORIG.names).schema.equals(driver.ORIG)
    first=records.to_pylist()[0]
    assert first['passed']
    def fake(*a):
        calls.append(a[-1]);return dict(first,seed_range=.99)
    calls=[]
    bad=kv.fit('fake',np.zeros(30),1,0,0,1,None,runner=fake)
    assert calls==[0,1] and not bad['passed'] and bad['retried'] and 'range' in bad['failure']
    tests.append(dict(test='failed at cap retained and flagged',result='ok'))
    paths=sorted(path.parent.glob('*.parquet'))
    before=[sha(p) for p in paths]
    with contextlib.redirect_stdout(io.StringIO()) as stream,patch.object(driver,'fit',side_effect=AssertionError('rerun')):
        driver.main(['--study','warm','--workers','1'])
    assert stream.getvalue().count('resume ')==len(paths)-1 and before==[sha(p) for p in paths]
    tests.append(dict(test=f'resumed {len(paths)-1} chunks without refitting and identical hashes',result='ok'))
    for tag,md,keys in [('meta',{},[]),('keys',records.schema.metadata,[])]:
        try:driver.read(path,md,keys)
        except ValueError:pass
        else:raise AssertionError()
        tests.append(dict(test='rejected '+tag+' mismatch',result='ok'))
    try:
        with driver.atomic(path):raise AssertionError()
    except FileExistsError:pass
    tests.append(dict(test='no clobber',result='ok'))
    archive=pq.ParquetFile(D/'grains_bayes_gpu.parquet').read(columns=driver.KEY+['n_zircons'],use_threads=False)
    ref=set(zip(*(c.to_pylist() for c in archive.columns)))
    actual=set(zip(*(records[k].to_pylist() for k in driver.KEY+['n_zircons'])))
    assert len(actual)==153 and actual<=ref and len(ref)==181500
    tests.append(dict(test='matched 153 archive keys and n; 33 fields and types',result='ok'))
    from independent_model import get_boot_ages
    for s,b,i,j,c in selection2():assert np.array_equal(resample(inputs()[s],b),get_boot_ages(s,b))
    tests.append(dict(test='153 bootstrap vectors identical',result='ok'))
    save('guard_tests',tests)
class Known:
    def __init__(self,r):self.r=r
    def fast(self,x):
        a=x[:,0]
        return np.logaddexp(np.log1p(-self.r)-(a+7)**2/2,np.log(self.r)-(a-7)**2/2)-.5*(x[:,1:]**2).sum(1)-4*L2
    batch=fast
    def decode(self,x):
        w=np.zeros((len(x),3));w[:,0]=1
        mu=w.copy();mu[:,0]=170+x[:,0]
        return w,mu,w
def known():
    rows=[]
    for mass in (.30,.01):
        truth=(1-mass)*ndtr(-7)+mass*ndtr(7)
        for base in [20260609,20261225]:
            means=np.zeros((3,8));means[:2,0]=[-7,7]
            q=Mix(means,[np.eye(8)*1.14,np.eye(8)*.93,np.eye(8)*12],[.425,.525,.05])
            seeds=[seed('test',mass,base,k) for k in range(8)]
            tr,st,mv,rw=simulate(Known(mass),q,means[[0]*4+[1]*4],seeds,4352)
            d=diagnostics_is(st,4352);x=tr[:,256:,0];p=(x>=0).mean()
            de=abs(logit(d['is_high'])-logit(truth))
            ok=abs(p-truth)<=.02 and abs(d['is_high']-truth)<=.01 and abs(x.mean()-(14*mass-7))<=.15 and abs(d['logZ'])<=.05 and (mass>=.02 or de<=.5)
            rows.append(dict(mass=mass,seed=base,truth=truth,mc=p,IS=d['is_high'],mean=x.mean(),true_mean=14*mass-7,
                             logZ=d['logZ'],delta_logit=de,move=mv,rw=rw,passed=int(ok)))
    save('synthetic',rows)
def physical():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import oracle
    assert sha(R/'code/oracle.py')==sha(R.parent/'code/bayes_gpu_lognormal.py')
    data=inputs();rows=[];detail=[]
    records=pq.ParquetFile(out/'warm_v2/merged.parquet').read(use_threads=False).to_pylist()
    for s,b,i,j in [('R31370-S12652',28,-5,-5),('05FW007',0,5,-5),('SL0929',13,3,2)]:
        e=next(a for a in records if a['bootstrap_idx']==b and a['mean_shift']==i/50 and a['sigma_shift']==j/25 and a['sample_name'].endswith('__'+s))
        age=resample(data[s],b);model=Model(age,i/50,j/25)
        d,(tr,st,starts,q)=kv.attempt(data[s][0],age,b,i,j,20260609,bank(age),False,int(e['retried']),True)
        x=tr[:,256:].reshape(-1,8);w,mu,sig=model.decode(x)
        pri=oracle.make_prior_batch([i/50],[j/25],device='cpu')
        a=torch.from_numpy(age[None,:])
        phys=[];diff=0.;jac=0.
        for y in np.array_split(x,1+len(x)//1536):
            wt,m,t=model.decode(y)
            theta=torch.from_numpy(np.column_stack([wt[:,:2],m,t])[None,:,:])
            lp=oracle.log_posterior(theta,a,torch.ones_like(a),pri)[0].numpy()
            phys.append(lp);diff=max(diff,float(abs(lp-model.physical(y)).max()))
            J=np.log(wt).sum(1)+np.log(t*model.lsd).sum(1)+np.log(2)-1.5*L2
            jac=max(jac,float(abs(lp+J-model.fast(y)).max()))
        expected=dict(sample_name=data[s][0],n_zircons=len(age),mean_shift=i/50,sigma_shift=j/25,bootstrap_idx=b,
                      n_walkers=len(tr),n_steps=tr.shape[1],acceptance_fraction=d['acceptance_fraction'],log_evidence_proxy=np.max(np.concatenate(phys)))
        for k in range(3):
            for pre,y in [('w',w),('mu',mu),('sig',sig)]:
                t=torch.from_numpy(y[:,k].copy())
                expected[f'{pre}_S{k+1}_mean']=t.mean().item()
                expected[f'{pre}_S{k+1}_std']=t.std(correction=int(pre=='w')).item()
                if pre=='w':
                    for v in [5,95]:expected[f'w_S{k+1}_q{v:02}']=torch.quantile(t,v/100).item()
        assert len(expected)==33
        for k,v in expected.items():
            err=abs(v-e[k]) if type(v)!=str else int(v!=e[k])
            detail.append(dict(sample=s,b=b,col=k,expected=v,saved=e[k],abs_diff=err,passed=int(err<=1e-8)))
        rows.append(dict(sample=s,b=b,states=len(x),max_physical_error=diff,max_normalized_error=jac,
            max_column_error=max(r['abs_diff'] for r in detail[-33:]),proxy=e['log_evidence_proxy'],oracle_proxy=expected['log_evidence_proxy'],
            torch_threads=torch.get_num_threads(),torch_interop=torch.get_num_interop_threads(),torch_version=str(torch.__version__)))
        print(utc(),rows[-1],flush=True)
    save('physical',rows);save('columns_test',detail)
if __name__=='__main__':
    verify2();barriers();known();physical()
