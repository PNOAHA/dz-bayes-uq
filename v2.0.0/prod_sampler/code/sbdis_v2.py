from sbdis import *
from faces import selection2
def run2(s,b,i,j,main):
    file=f'{s}_{b}_{i}_{j}.json'
    path=R/'results/reference_v2'/file
    t=time.monotonic()
    old=R/'results/reference'/file
    out=json.loads(old.read_text()) if old.exists() else []
    for a in out:a['test']=compare(s,main,a['summary'])
    if not out or (len(out)==1 and out[0]['test']['failed']):
        post=ExactNormalizedPosterior(get_boot_ages(s,b),i/50,j/25)
        for level in range(len(out),2):
            n=(32768,131072)[level]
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
    print(utc(),s,b,i,j,len(out),out[-1]['test'],out[-1]['summary']['issues'],time.monotonic()-t,flush=True)
def task(k):
    rows=pq.ParquetFile(R/'results/warm_v2/merged.parquet').read(use_threads=False).to_pylist()
    lookup={(a['sample_name'].split('__')[-1],a['bootstrap_idx'],round(a['mean_shift']*50),round(a['sigma_shift']*25)):a for a in rows}
    for s,b,i,j,_ in selection2()[k::12]:run2(s,b,i,j,lookup[s,b,i,j])
if __name__=='__main__':
    if len(sys.argv)==1:
        (R/'results/reference_v2').mkdir()
        ps=[subprocess.Popen([sys.executable,'-B',__file__,str(k)]) for k in range(1,12)]
        try:task(0)
        finally:codes=[p.wait() for p in ps]
        if any(codes):raise RuntimeError(codes)
    else:task(int(sys.argv[1]))
