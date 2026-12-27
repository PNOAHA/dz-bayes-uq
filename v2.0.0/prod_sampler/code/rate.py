"""Per-bootstrap block resampling by sample, fixed counts in target grid. Single CPU after load ends."""
from env import *
from driver import args_for,meta,chunks,groups,read,merge
import pandas as pd
out=R/'results'
def save(name,d):
    pd.DataFrame(d).to_csv(out/f'{name}.csv',index=False,mode='x')
def main():
    a=args_for(['--study','bench'])
    data=inputs();md=meta(a,data);dest=out/'bench_v2'
    plan={path.name:(s,b,g,keys) for s,b,g in groups(a,list(data)) for path,pairs,keys in chunks(dest,data,s,b,g)}
    lines=[u.split() for u in (R/'logs/bench.log').read_text().splitlines()]
    logs=[u for u in lines if u[0]=='block']
    jobs=[dict(worker=int(u[2]),n=int(u[3]),seconds=float(u[4]),rss_peak_bytes=int(u[5]),start=float(u[6]),end=float(u[7])) for u in lines if u[0]=='finish']
    assert set(t['worker'] for t in jobs)==set(range(12))
    save('load_workers',jobs)
    overlap=min(u['end'] for u in jobs)-max(u['start'] for u in jobs)
    wall=max(u['end'] for u in jobs)-min(u['start'] for u in jobs)
    assert overlap>=600
    assert sorted(u[3] for u in logs)==sorted(p.name for p in dest.glob('*_00.parquet'))
    rows=[];blocks=[];used=[]
    for _,stamp,w,f,n,retries,failed,write,elapsed,run,rss in logs:
        s,b,g,keys=plan[f];used.append((s,b,g));path=dest/f
        tab=read(path,md,keys)
        t=tab.to_pylist();assert len(t)==int(n)==11
        rows.extend(t)
        blocks.append(dict(sample=s,b=b,worker=w,stamp=stamp,n=int(n),retries=int(retries),failed=int(failed),
              write_s=float(write),elapsed_s=float(elapsed),worker_s=float(run),peak_rss=int(rss),
              bank_s=sum(d['bank_s'] for d in t),first_s=sum(d['first_s'] for d in t),
              extra_s=sum(d['extra_s'] for d in t),bytes=path.stat().st_size))
    df=pd.DataFrame(rows)
    assert len(df)==sum(x['n'] for x in jobs) and not df.duplicated(['sample_name','bootstrap_idx','mean_shift','sigma_shift']).any()
    assert len(set(s for seeds in df.chain_seeds for s in seeds.split(',')))==8*len(df)
    assert (df.passed==df.failure.eq('')).all()
    save('load_flags',df[~df.passed]);save('load_blocks',blocks)
    n=len(df)
    start=time.monotonic();merge(dest,data,used,md,n);merge_s=time.monotonic()-start
    merged=dest/'merged.parquet'
    table=pq.ParquetFile(merged,page_checksum_verification=True).read(use_threads=False)
    assert table.num_rows==n and table.schema.metadata==md
    block=pd.DataFrame(blocks);per=[]
    for name,g in block.groupby('sample'):
        per.append(dict(sample=name,blocks=len(g),n=g.n.sum(),retries=g.retries.sum(),failed=g.failed.sum(),
            first_s=g.first_s.sum()/g.n.sum(),extra_s=g.extra_s.sum()/g.n.sum(),bank_s=g.bank_s.mean(),
            write_s=g.write_s.mean(),bytes=g.bytes.mean()))
    save('load_samples',per)
    sections=[]
    for j,g in block.groupby((block.worker_s//120).astype(int)):
        sections.append(dict(end_bin_start=j*120,n=g.n.sum(),first_s=g.first_s.sum()/g.n.sum(),retries=g.retries.sum(),
                             failed=g.failed.sum(),total_s=g.elapsed_s.sum()/g.n.sum()))
    save('load_windows',sections)
    # Fresh full grid uses a single shared bank per 121 rows, rather than per 11.
    rng=np.random.default_rng(31061);nr=5000
    mat=np.zeros((nr+1,6))
    for s,g in block.groupby('sample'):
        v=g[['first_s','extra_s','write_s','bank_s','retries','failed']].to_numpy()
        boot=rng.integers(0,len(v),size=(nr,len(v)))
        mat+=np.vstack([v.mean(0),v[boot].mean(1)])/15
    # Per full grid: 16500 chunks, 1500 banks, serial merge as measured.
    v=mat.copy()
    v[:,:3]*=16500/12/3600
    v[:,3]*=1500/12/3600
    v[:,4:]*=16500
    efficiency=block.elapsed_s.sum()/(12*wall)
    merge_h=merge_s*181500/n/3600
    v[:,0]+=v[:,3]
    v[:,:3]/=efficiency
    v[:,2]+=merge_h
    v[:,3]=v[:,:3].sum(1)
    scenarios=[]
    for col,tag in enumerate(['first_with_bank_h','extra_h','io_with_merge_h','total_h','retry_count','failed_count']):
        lo,hi=np.quantile(v[1:,col],[.025,.975])
        scenarios.append(dict(item=tag,point=v[0,col],block_low=lo,block_high=hi,planning_low=lo,
            planning_high=hi*(1.2 if col<4 else 1)))
    save('forecast',scenarios)
    snaps=[]
    for p in sorted((R/'logs').glob('load_*.txt')):
        lines=p.read_text().splitlines()
        a=[line.split() for line in lines[2:14]]
        if len(a)==12 and all(y[0].isdigit() for y in a):
            snaps.append(dict(stamp=lines[0],cpu=sum(float(y[2]) for y in a),rss_MiB=sum(int(y[3]) for y in a)/1024))
    save('observed_rss',snaps)
    total_bytes=block.bytes.sum()+merged.stat().st_size
    info=dict(n=n,blocks=len(blocks),workers=len(jobs),wall_s=wall,overlap_s=overlap,rate=n/wall,raw_full_h=wall*181500/n/3600,
        efficiency=efficiency,retries=int(df.retried.sum()),failed=int((~df.passed).sum()),unique_seeds=n*8,
        first_worker_s=df.first_s.sum(),extra_worker_s=df.extra_s.sum(),bank_worker_s=df.bank_s.sum(),
        write_worker_s=block.write_s.sum(),merge_s=merge_s,bank_per_fit_full_s=mat[0,3]/121,
        avg_first_s=mat[0,0]/11,avg_extra_s=mat[0,1]/11,retry_s=df[df.retried].extra_s.mean(),
        chunk_bytes=int(block.bytes.sum()),merged_bytes=merged.stat().st_size,actual_bytes=total_bytes,
        forecast_GiB=total_bytes/n*181500/2**30,peak_sum_GiB=sum(a['rss_peak_bytes'] for a in jobs)/2**30,
        max_worker_MiB=max(a['rss_peak_bytes'] for a in jobs)/2**20,merge_process_peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    save('load_summary',[info])
    print(info);print(pd.DataFrame(scenarios));print(pd.DataFrame(per))
if __name__=='__main__':main()
