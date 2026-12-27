"""No sampling. Exercise the original archive on both sides in memory only."""
from table1 import *
from driver import ORIG
rows=[]
try:read_paired(R/'results/warm_v2/merged.parquet')
except ValueError as e:rows.append(str(e))
else:raise AssertionError('partial accepted')
a=pd.read_parquet(D/'grains_bayes_gpu.parquet',columns=COLS)
b=a.assign(n_walkers=8,n_steps=4352,retried=False,passed=True,failure='')
b.loc[0,['n_steps','retried','passed','failure']]=[33024,True,False,'test']
a,b=validate(a,b)
t,d,r=compare(a,b,em_data())
assert len(t)==45 and len(r)==2 and (t.delta_mean==0).all() and (t.delta_scan_sd==0).all() and (r.delta_ratio==0).all()
rows.append(dict(archive_only=True,matched=len(b),included_failed=int((~b.passed).sum()),items=len(t),ratio_items=len(r),
                 max_mean_delta=t.delta_mean.abs().max(),max_sd_delta=t.delta_scan_sd.abs().max(),max_ratio_delta=r.delta_ratio.abs().max()))
with (R/'results/table_test.json').open('x') as f:json.dump(rows,f)
with (R/'results/schema.csv').open('x') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['position','archive','production','type','meaning'])
    sch=pq.read_schema(R/'results/warm_v2/merged.parquet')
    for j,field in enumerate(ORIG):
        assert sch.field(j)==field
        x=field.name
        if j<9:
            desc=['完整 CSV 文件主名，含组别与来源','重抽后的颗粒数，与原样品相同','均值相对偏移 i/50','宽度相对偏移 j/25',
              '原 SHA-1 规则重抽序号','含预热的 i-SIR 选中新粒子比例，旧表为 stretch 接受率',
              '保留状态物理对数后验最大值，宽度换为 nominal 对数正态','独立链数，原表为 walker 数','每链含预热的总步数，补算只计最终轮'][j]
        else:
            prefix,lab,stat=x.split('_')
            desc=lab+' '+dict(w='权重',mu='年龄均值（Ma）',sig='宽度（Ma）')[prefix]+'，保留态'+dict(mean='算术平均',std='标准差 ddof='+str(int(prefix=='w')),q05='线性 5% 分位',q95='线性 95% 分位')[stat]
        w.writerow([j+1,x,sch.names[j],str(field.type),desc])
