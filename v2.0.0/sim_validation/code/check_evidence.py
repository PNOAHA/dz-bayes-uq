"""Verify reported comparisons, independently derive a saved cell's seeds; no posterior fitting."""
from engine import *
from observed import observed
from summarize import table
from run import root,locked
from collections import Counter
import csv,math

def check_seed():
    rec=next(observed())
    m=rec['blocks'][1]
    cell0=m['rows'][0]
    check((cell0['bootstrap_idx'],cell0['i'],cell0['j'])==(0,-5,-5) and not cell0['retried'])
    prefix=('PE-SIM-v1','smoke',1,0)
    fit=('PE1',20261225,'PE-SIM-v1/smoke/s01/r000',0,-5,-5,0)
    def digest(*parts):return hashlib.sha256(json.dumps(parts,separators=(',',':')).encode()).hexdigest()[:32]
    def rng(x): return np.random.Generator(np.random.PCG64(int(x,16)))
    sd=digest(*prefix,'data')
    sb=digest(*prefix,'boot',0)
    # Independent specialization to G0, n=31 with original category probabilities.
    g=rng(sd)
    z=g.choice(3,size=31,p=[.48,.50,.02])
    a=np.empty(31)
    for k,(mu,sigma) in enumerate([(130.,15.),(280.,30.),(1900.,100.)]):
        idx=z==k
        size=int(idx.sum())
        g.choice(1,size=size,p=[1.])
        a[idx]=g.normal(mu,sigma,size)
    u=rng(sb).choice(31,size=31,replace=True)
    check(np.array_equal(z+1,rec['labels']) and np.array_equal(a,rec['ages']))
    check(sha(data_bytes(a[u]))==m['age_sha'] and sha(u.astype('<i8').tobytes())==m['index_sha'])
    fresh=[digest(*fit,'train')]+[digest(*fit,'chain',k) for k in range(8)]
    saved=[cell0['training_seed']]+cell0['chain_seeds'].split(',')
    check(saved==fresh)
    def streams(keys):
        return [sha(rng(q).bit_generator.random_raw(1024).astype('<u8').tobytes()) for q in keys]
    check(streams(fresh)==streams(saved))
    return dict(d=rec['d'],b=0,i=-5,j=-5,data_seed=sd,boot_seed=sb,training_and_chains=fresh,index_sha=m['index_sha'],
                age_sha=m['age_sha'],stream_sha_1024=streams(fresh),saved_retained_sha=cell0['trace_sha'],
                data_reproduced=True,seed_and_stream_match=True,comparison='seed, indices, ages and raw PCG64 stream prefixes; not an MCMC rerun')

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    p=root('smoke')
    a=check_seed()
    atomic(p/'seed_replay.json',encode(a),True)
    print(a)
    tab=read(p/'summary/grid_pairs.csv')
    stats=[]
    for keep in ['all','passed']:
        z=[r for r in tab if r['keep']==keep]
        check(len(z)==72 and all(int(v['valid']) for v in z))
        line=dict(keep=keep,count=len(z))
        for f in ['d_mean','d_sd','d_pool_lo','d_pool_hi','d_pool_width']:
            x=max(z,key=lambda r:abs(float(r[f])))
            line[f]=abs(float(x[f]))
            line[f+'_where']='s%02d_r%d_S%d'%(int(x['scenario']),int(x['rep']),int(x['k']))
        for f in ['flip','false_hard_change','d_pool_hit','same_central','same_boot']:
            line[f]=sum(abs(int(r[f])) for r in z)
        stats.append(line)
    table(p/'summary/grid_extremes.csv',stats)
    print(stats)
    fc=read(p/'timing/forecast.csv')
    calc=next(v for v in fc if v['case']=='center' and v['phase']=='total')
    for case in ['low','center','high']:
        v=[x for x in fc if x['case']==case]
        for key in ('hours','days','first','redo','hist','central','scan_h'):
            check(abs(float(v[0][key])+float(v[1][key])-float(v[2][key]))<1e-9)
    meas=json.loads((p/'timing/measured.json').read_bytes())
    hours=float(calc['hours'])
    t=dict(reference=254,diff_h=hours-254,relative_to_254=hours/254-1,
         implied_reference_rate=8904000/(254*3600),measured_linear_h=8904000/meas['rate_12']/3600,
         pooled_h=float(calc['hist'])+float(calc['agg']),files_h=float(calc['io'])+float(calc['pack']),
         no_redo_h=hours-float(calc['redo']),no_tail_h=hours*meas['efficiency']/meas['within_worker_eta'],
         mcse={n:math.sqrt(.9*.1/n) for n in (10,20,100,150,200)},bootstrap_noise_ratio=math.sqrt(2))
    check(abs(hours-sum(float(calc[k]) for k in ['first','bank','hist','misc','io','pack','agg','redo','central']))<1e-10)
    for r in read(p/'timing/options.csv'):
        check(abs(hours-float(r['saved_h'])-float(r['remaining_h']))<1e-10)
    m=read(p/'timing/model.csv')
    for phase,count in [('pretest',2904000),('formal',6000000)]:
        mm=[r for r in m if r['phase']==phase]
        t[phase+'_balanced_rate']=sum(float(r['rate']) for r in mm)/len(mm)
        sec=sum(sum(float(row[k]) for k in ('first','extra','bank','hist','misc','io','pack','agg'))+float(row['central_per_set'])/(int(row['K'])*100) for row in mm)
        h=sec/6*count/(12*meas['efficiency']*3600)
        check(abs(h-float(next(v for v in fc if v['case']=='center' and v['phase']==phase)['hours']))<1e-9)
    atomic(p/'timing/comparison.json',encode(t),True)
    print(t)
if __name__=='__main__':
    with locked(R/'.simulation.lock',True):main()
