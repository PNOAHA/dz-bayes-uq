"""Exploratory independent checks of every flagged load fit. Does not alter any fit."""
from sbdis import *
import pandas as pd
from evaluate import load
out=R/'results'
def check(row,tag):
    s=row['sample_name'].split('__')[-1];b=int(row['bootstrap_idx']);i=round(row['mean_shift']*50);j=round(row['sigma_shift']*25)
    old=out/f'reference_v2/{s}_{b}_{i}_{j}.json'
    if old.exists():
        data=json.loads(old.read_text())[-1]
        ref=data['summary']
    else:
        post=ExactNormalizedPosterior(get_boot_ages(s,b),i/50,j/25)
        raw={}
        for r in sides(s):
            key=('load_review',s,b,i,j,r)
            rng=np.random.default_rng(seed(*key,'training'))
            comps=search(post,s,r,1,rng)
            comps=integrate(post,s,r,comps,32768,rng,True)
            raw[r]=[integrate(post,s,r,comps,131072,np.random.default_rng(seed(*key,k))) for k in range(4)]
        ref=combine(s,raw)
        with (out/f'flag_checks/{s}_{b}_{i}_{j}.json').open('x') as f:json.dump(dict(raw=raw,summary=ref),f,allow_nan=False)
    a=compare(s,row,ref)
    fields=['failure','first_failure','max_chain_share','min_chain_is_ess','is_ess','max_share','rhat','bulk','tail','seed_range','start_gap','logZ']
    q={k:row[k] for k in fields}
    q.update(study=tag,sample=s,b=b,u=i/50,v=j/25,event=event(s),prod_p=row['is_'+event(s)],ref_p=ref['prob'],
             ref_z=ref['logZ'],ref_issues=','.join(ref['issues']),dw=a['dw'],dz=a['dz'],dm=a['dm'],dmc=a['dmc'],
             remaining=','.join(u for u in a['failed'] if u!='gate'))
    for k,t in enumerate(ref['w']):
        q['prod_S'+str(k+1)]=row[f'w_S{k+1}_mean']
        q['ref_S'+str(k+1)]=t
    print(q,flush=True)
    return q
if __name__=='__main__':
    (out/'flag_checks').mkdir()
    ans=[]
    for tag in ['other','cold','warm','bench']:
        for row in load(tag,'v2').values():
            if not row['passed']:ans.append(check(row,tag))
    pd.DataFrame(ans).to_csv(out/'review_flags.csv',mode='x',index=False)
