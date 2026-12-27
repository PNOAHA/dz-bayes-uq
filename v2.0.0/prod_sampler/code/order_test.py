from env import *
import launch,contextlib,io
from unittest.mock import patch
import pandas as pd
out=R/'results'
d=pd.read_csv(out/'load_samples.csv').set_index('sample').loc[list(inputs())]
s=pd.read_csv(out/'load_summary.csv').iloc[0]
v=np.stack([121*d.first_s+d.bank_s,121*d.extra_s,11*d.write_s],axis=1)
worker=[]
for label,seq in [('interleaved',np.tile(np.arange(len(v)),100)),('sample_major',np.repeat(np.arange(len(v)),100))]:
    for k in range(12):
        j=seq[k::12]
        first,extra,write=v[j].sum(0)/s.efficiency/3600
        total=first+extra+write+s.merge_s*181500/s.n/3600
        worker.append(dict(schedule=label,worker=k,groups=len(j),fewest=np.bincount(j,minlength=15).min(),
                           most=np.bincount(j).max(),first_h=first,extra_h=extra,write_h=write,total_h=total))
t=pd.DataFrame(worker)
t.to_csv(out/'schedule.csv',index=False,mode='x')
f=pd.read_csv(out/'forecast.csv')
sub=t[t.schedule=='sample_major']
mult=sub.total_h.max()/sub.total_h.mean()
f.loc[:3,['point','block_low','block_high','planning_low','planning_high']]*=mult
f['schedule_factor']=mult
f.to_csv(out/'schedule_forecast.csv',index=False,mode='x')
print(t.groupby('schedule').total_h.agg(['mean','max']),f.head(4).to_string(index=False))
trials=[]
for argv in [[],['--full-run'],['--full-run','--confirm-fits','0'],['--study'],['--study','warm','--full-run'],['--study','warm','--confirm-fits','181500']]:
    with patch.object(launch,'inputs',side_effect=AssertionError('unlocked')),contextlib.redirect_stderr(io.StringIO()):
        try:launch.main(argv)
        except SystemExit as e:assert e.code==2
        else:raise AssertionError(argv)
    trials.append(dict(args=argv,result='blocked'))
def load(a):
    return pq.ParquetFile(out/f'warm_{a}/merged.parquet').read(use_threads=False)
w=load('ordered');t=load('v2')
skip=['end_epoch','pid','peak_rss','attempt_s','prep_s','first_s','extra_s','bank_s']
cols=[k for k in w.column_names if k not in skip]
assert w.select(cols).equals(t.select(cols)) and w.num_rows==153
with contextlib.redirect_stdout(io.StringIO()) as stream,patch.object(launch,'fit',side_effect=AssertionError('rerun')):
    launch.main(['--study','warm','--workers','1'])
check=stream.getvalue().count('resume ')
assert check==108
with (out/'launch_tests.json').open('x') as f0:json.dump(dict(blocked=trials,matched_rows=w.num_rows,matched_columns=len(cols),excluded=skip,resumed=check),f0)
