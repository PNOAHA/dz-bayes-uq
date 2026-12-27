"""Join by physical fit keys and re-evaluate registered comparisons including failed rows."""
from env import *
import pandas as pd
import math
from faces import selection2,event
from sbdis import compare,combine
out=R/'results'
def save(name,rows):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),mode='x',index=False)
def read(k):return pd.read_csv(C/'results'/f'{k}.csv',float_precision='round_trip')
def load(k,v):
    tab=pq.ParquetFile(out/f'{k}_{v}'/'merged.parquet').read(use_threads=False)
    rows=tab.to_pylist()
    d={(a['sample_name'].split('__')[-1],a['bootstrap_idx'],round(a['mean_shift']*50),round(a['sigma_shift']*25)):a for a in rows}
    assert len(d)==len(rows)
    return d
def pilot():
    rp=read('regular_pass');rp=rp[(rp.scope=='main')&(rp.steps==15000)]
    rc=read('regular_diagnostics')
    rc=rc[(rc.prior=='new')&(rc.steps==15000)&rc.cell.between(0,21)]
    reg=rc.groupby(['sample','cell']).passed.min()
    assert reg.sum()==rp.ok.sum() and len(reg)==rp.cells.sum()
    cross=read('cross_cells');ex=read('extra_chains')
    cg=read('cross_diagnostics').groupby(['sample','cell']).agree.min()
    exg=ex.groupby(['sample','cell']).agree.min()
    good=cg.copy()
    for x in cg[cg==0].index:good[x]=exg[x]
    assert len(cg)==len(cross) and cg.sum()==cross.agree.sum()
    q=rc[(rc['sample']=='R31370-S12652')&(rc.cell==9)]
    base=q[q.component=='S1']['mean'].item()
    alt=cross[(cross['sample']=='R31370-S12652')&(cross.cell==9)].S1.item()
    save('pilot_checks',[dict(regular=len(reg),regular_ok=reg.sum(),cross=len(cg),cross_ok=cg.sum(),
        added=len(cg)-cg.sum(),final=good.sum(),focus9_regular_s1=base,focus9_isir_s1=alt,focus9_gap=alt-base,
        focus9_gate=q.passed.min(),focus9_max_rhat=q.rhat.max(),focus9_min_bulk=q.bulk.min(),
        regular_max_range=q.seed_range.max(),secondary_max=read('secondary_05FW008').p_S2_role.max(),
        focus7_bar=read('focus_refined').query('cell==7').BAR_high.item())])
    return cross.set_index(['sample','cell']),ex.set_index(['sample','cell','component'])
def wts(d):return np.array([d[f'w_S{j}_mean'] for j in [1,2,3]])
def comparison(main,other,k,kind):
    p=main['is_'+k];o=main['is_not_'+k]
    if kind=='a':
        m,n=other['p'],other['opp'];w=other['w']
        dz=float('nan');ok=True;allmass=abs(p-m)
    else:
        m,n=other['is_'+k],other['is_not_'+k];w=wts(other)
        dz=abs(main['logZ']-other['logZ']);ok=other['passed']
        allmass=max(abs(main['is_'+col]-other['is_'+col]) for col in ['down','high','role'])
    dl=abs(math.log(p)-math.log(o)-math.log(m)+math.log(n)) if min(p,o,m,n)>0 else np.nan
    gap=max(abs(wts(main)-w));small=1e-6<=min(m,n)<.02
    why=dict(main=not main['passed'],reference=not ok,weight=gap>.01,logZ=dz>.1,mass=allmass>.02,
             odds=small and not (dl<=.5))
    return dict(test=kind,dw=gap,dz=dz,dm=abs(p-m),allmass=allmass,delta_logit=dl,small=small,
                prod_p=p,ref_p=m,prod_opp=o,ref_opp=n,ref_w1=w[0],ref_w2=w[1],ref_w3=w[2],
                failed=','.join(k for k,v in why.items() if v))
def main():
    pilotcells,ex=pilot();secondary=read('secondary_05FW008').set_index('cell')
    carbon={(x['sample'],x['cell']):x for x in json.loads((C/'carbon_check/verify_multimodal_independent.json').read_text())['results']}
    records=[];match=[];refs=[];strata=[];checks=[]
    for v in ['v1','v2']:
        g,s,c=[load(a,v) for a in ['warm','other','cold']]
        cells=selection() if v=='v1' else selection2()
        assert set(g)==set(s)==set(c)=={t[:4] for t in cells}
        for name,data in [('warm',g),('other',s),('cold',c)]:
            vals=list(data.values());d=pd.DataFrame(vals)
            keys=[k for y in vals for k in y['chain_seeds'].split(',')]
            assert len(set(keys))==8*len(cells)
            checks.append(dict(version=v,study=name,n=len(d),passed=d.passed.sum(),retries=d.retried.sum(),
                first_s=d.first_s.mean(),extra_s=d.extra_s.mean(),bank_s=d.bank_s.sum(),mean_s=(d.first_s+d.extra_s).mean(),
                max_start=d.start_gap.max(),max_rhat=d.rhat.max(),min_bulk=d.bulk.min(),min_tail=d['tail'].min(),max_range=d.seed_range.max(),
                max_share=d.max_chain_share.max(),min_ess=d.min_chain_is_ess.min(),mean_rw=d.rw_accept.mean(),unique_seeds=len(set(keys))))
        for sample,b,i,j,cell in cells:
            key=(sample,b,i,j);k=event(sample);m=g[key]
            label=dict(version=v,sample=sample,b=b,i=i,j=j,u=i/50,v=j/25,pilot_cell=cell,
                       set_name='holdout' if b in (62,86) else 'pilot' if cell>=0 else 'initial',event=k)
            info=dict(label,**{f'w{a+1}':p for a,p in enumerate(wts(m))},prod_p=m['is_'+k],chain_p=m['mc_'+k],
                      prod_opp=m['is_not_'+k],prod_z=m['logZ'],start_gap=m['start_gap'],start_distance=m['start_distance'])
            for name,run in [('warm',m),('cold',c[key]),('other',s[key])]:
                records.append(dict(label,study=name,**run))
            tests=[comparison(m,s[key],k,'b'),comparison(m,c[key],k,'e')]
            if cell>=0:
                row=pilotcells.loc[sample,cell]
                w=np.array([row['S'+str(t)] if row.agree else ex.loc[(sample,cell,'S'+str(t)),'mean'] for t in [1,2,3]])
                p=secondary.loc[cell,'p_S2_role'] if k=='role' else row['IS_'+k]
                opp=row['IS_low'] if k=='high' else (row.IS_B+row.IS_C if k=='down' else 1-p)
                tests.append(comparison(m,dict(p=p,opp=opp,w=w),k,'a'))
                info.update(pilot_sec=row.seconds,pilot_p=p,pilot_w1=w[0],pilot_w2=w[1],pilot_w3=w[2],
                            warm_first=m['first_s'],warm_total=m['first_s']+m['extra_s'])
                h=carbon.get((sample,cell),{})
                info['carbon_p']=h.get('mass_'+k,np.nan) if k!='role' else np.nan
                info['carbon_w1']=h.get('S1',np.nan)
            raw=json.loads((out/('reference' if v=='v1' else 'reference_v2')/f'{sample}_{b}_{i}_{j}.json').read_text())
            z=raw[-1];r=combine(sample,z['raw']);assert r==z['summary']
            a=compare(sample,m,r);assert a==z['test']
            tests.append(dict(test='c',prod_p=m['is_'+k],ref_p=r['prob'],prod_opp=m['is_not_'+k],ref_opp=r['opposite'],
                       ref_w1=r['w'][0],ref_w2=r['w'][1],ref_w3=r['w'][2],**{x:y for x,y in a.items() if x!='failed'},failed=','.join(a['failed'])))
            for q in tests:match.append(dict(label,**q,passed=not q['failed']))
            for level,item in enumerate(raw):
                for region,d in item['summary']['strata'].items():
                    strata.append(dict(label,level=level,final=level==len(raw)-1,region=region,n=item['raw'][region][0]['n'],
                       **{x:y for x,y in d.items() if x!='weights'},**{f'w{t+1}':w for t,w in enumerate(d['weights'])}))
            refs.append(dict(info,ref_p=r['prob'],ref_opp=r['opposite'],se_p=r['se_p'],se_w=r['se_w'],ref_z=r['logZ'],
                      ref_w1=r['w'][0],ref_w2=r['w'][1],ref_w3=r['w'][2],issue=','.join(r['issues']),
                      levels=len(raw),first_issues=','.join(raw[0]['summary']['issues']),**{x:y for x,y in a.items() if x!='failed'}))
    save('fits',records);save('reference_checks',refs);save('strata',strata);save('studies',checks)
    df=pd.DataFrame(match);save('comparisons',df);save('failures',df[~df.passed])
    rows=[]
    for (v,test),g in df.groupby(['version','test']):
        for subset,q in [('all',g),('initial123',g[g.set_name!='holdout']),('holdout30',g[g.set_name=='holdout'])]:
            if len(q)==0:continue
            rows.append(dict(version=v,test=test,subset=subset,n=len(q),passed=q.passed.sum(),dw=q.dw.max(),dm=q.dm.max(),
                             dz=q.dz.max(),dmc=q.dmc.max(),small=q.small.sum(),max_small=q[q.small].delta_logit.max()))
    save('totals',rows)
    print(pd.DataFrame(rows).to_string(index=False))
    print(df[~df.passed][['version','test','sample','b','u','v','failed','dw','dm','delta_logit']].to_string(index=False))
if __name__=='__main__':main()
