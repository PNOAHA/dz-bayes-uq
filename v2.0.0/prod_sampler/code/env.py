"""Import this first in every executable. No torch required by the sampler."""
import sys, os
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
if Path(sys.prefix).resolve()!=ROOT.parent/'.venv':raise RuntimeError('use P/.venv/bin/python -B')
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','TORCH_NUM_THREADS','ARROW_NUM_THREADS']:
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TMPDIR']=str(ROOT/'logs')
import numpy as np
import scipy
import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
import pyarrow.parquet as pq
from plan import D,C,R,sha,verify,selection
from hashlib import sha256,sha1
import csv, json, time, resource, platform
def seed(*key):
    return int.from_bytes(sha256(json.dumps(['PE1',*key],ensure_ascii=False,separators=(',',':')).encode()).digest()[:16],'big')
def inputs():
    data={}
    for p in sorted((D/'realdata_k1_samples').glob('*.csv')):
        age=[]
        for line in p.read_text().splitlines():
            s=line.strip()
            if s and s[0].isdigit():
                try:age.append(float(s.split(',')[0]))
                except ValueError:continue
        if len(age)>=30:data[p.stem.split('__')[-1]]=(p.stem,np.array(age,dtype=np.float64))
    if len(data)!=15 or not all(np.isfinite(a).all() for _,a in data.values()):raise ValueError('bad input')
    return data
def resample(item,b):
    name,a=item
    k=int(sha1(f'{name}:{b}'.encode()).hexdigest()[:8],16)
    return np.random.default_rng(k).choice(a,size=len(a),replace=True)
def utc():return time.strftime('%FT%T%z')
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
