from sensitivity import cases
from evaluate import *
from explore import valleys
from kernel_v2 import attempt
from model import Model,bank
def extra():
    rows=[];reviews=load('bench','v2')
    for k,(s,b,i,j) in enumerate(cases):
        z=json.loads((out/f'flag_checks/sensitivity_{k}.json').read_text())['summary']
        row=load('other' if not k else 'warm','v2')[(s,b,i,j)] if k<2 else reviews[(s,b,i,j)]
        a=compare(s,row,z)
        rows.append(dict(sample=s,b=b,u=i/50,v=j/25,ref_p=z['prob'],se_p=z['se_p'],se_w=z['se_w'],prod_p=row['is_'+event(s)],
            prod_chain=row['mc_'+event(s)],ref_s1=z['w'][0],prod_s1=row['w_S1_mean'],dw=a['dw'],dz=a['dz'],dm=a['dm'],dmc=a['dmc'],
            issues=','.join(z['issues']),failed=','.join(a['failed']),min_ess=min(t['ess'] for t in z['strata'].values() if t['mass']>=1e-6),
            max_share=max(t['max_share'] for t in z['strata'].values() if t['mass']>=1e-6)))
    save('sensitivity',rows)
    notes=[]
    for s,b,i,j in [('SL0930',28,-5,-5),('SL0929',13,-4,-4),('SL0931',13,-4,-4),('SL0929',28,-5,-5)]:
        for run in ['other','warm']:
            r=load(run,'v2')[s,b,i,j];data=inputs();age=resample(data[s],b);m=Model(age,i/50,j/25)
            _,(tr,_,_,_)=attempt(data[s][0],age,b,i,j,r['base_seed'],bank(age),run=='other',int(r['retried']),True)
            w,mu,sd=m.decode(tr[:,256:].reshape(-1,8))
            for field,x,h,lo,hi in [('S1',w[:,0],.012,-.1,1.1),('mu1',mu[:,0],2,0,450),('mu3',mu[:,2],45,-500,4000)]:
                for scale in [.75,1.,1.5]:
                    z=valleys(x,h*scale,lo,hi)
                    notes.append(dict(sample=s,b=b,i=i,j=j,run=run,field=field,scale=scale,n=len(z),**(z[0] if z else {})))
    save('split_sensitivity',notes)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(notes).groupby(['sample','b','field']).n.sum())
if __name__=='__main__':extra()
