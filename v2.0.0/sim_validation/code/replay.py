"""Replay one already-completed cell from its immutable dataset key."""
from engine import *
from run import locked,readfinal,readpart,part,final
import argparse

def replay(d,b,i,j):
    B,paired=design(d)
    check(-1<=b<B and (i,j) in ([(0,0)] if b<0 else FULL if paired else SMALL),'invalid grid point')
    sig=sha(encode(signature()))
    if final(d).exists():
        meta=readfinal(d,sig)['blocks'][b+1]
    else:
        check(part(d,b).exists(),'no completed checkpoint')
        meta,_=readpart(d,b,sig)
    old=next(x for x in meta['rows'] if (x['i'],x['j'])==(i,j))
    a,idx=resample(d,b)
    check(sha(data_bytes(a))==meta['age_sha'] and idx==meta['index_sha'],'age mismatch')
    row,w=cell(d,b,i,j,a,bank(a))
    skip={'attempt_s','first_s','prep_s','extra_s','extract_s'}
    unique=sorted(set(row).union(old)-skip)
    mismatch=[k for k in unique if encode(row.get(k))!=encode(old.get(k))]
    out=dict(dataset=list(d),b=b,i=i,j=j,age_sha=meta['age_sha'],retained=len(w),retried=row['retried'],passed=row['passed'],
             training_seed=row['training_seed'],chain_seeds=row['chain_seeds'],first_chain_seeds=row['first_chain_seeds'],
             original_sha=old['trace_sha'],replayed_sha=sha(data_bytes(w)),compared_fields=len(unique),mismatch=mismatch)
    check(not mismatch and out['original_sha']==out['replayed_sha'],'replay mismatch '+str(out))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('mode',choices=MODES)
    for x in ['scenario','rep','b','i','j']: p.add_argument(x,type=int)
    a=p.parse_args()
    with locked(R/'.simulation.lock',True):
        print(json.dumps(replay((a.mode,a.scenario,a.rep),a.b,a.i,a.j),indent=2))
