"""Pure assignment and checkpoint operations. Import after stage.load()."""
import io
import json
import zlib
import engine as e
import run

WIDTH=32
SHARDS={'pretest':96, 'formal':192}
MERGERS={'pretest':24,'formal':96}

def blocks(mode,shard,rank):
    """Interleave chunks across nodes, rotate scenarios across lanes. Independent of concurrency."""
    count=SHARDS[mode]
    e.check(0<=rank<WIDTH and 0<=shard<count,'invalid worker')
    B,paired=e.design((mode,1,0))
    e.check(B==100 and paired==(mode=='pretest'),'unexpected design')
    total=12*e.REPS[mode]*(B+1)
    for turn,chunk in enumerate(range(shard,(total+WIDTH-1)//WIDTH,count)):
        i=chunk*WIDTH+(rank+turn)%WIDTH
        if i<total:
            q,s=divmod(i,12)
            r,j=divmod(q,B+1)
            yield (mode,s+1,r),j-1

def datasets(mode,shard):
    count=MERGERS[mode]
    e.check(0<=shard<count,'invalid merger')
    for i in range(shard,12*e.REPS[mode],count):
        r,s=divmod(i,12)
        yield (mode,s+1,r)

def chain_seeds(d,b,i,j,retry):
    key=(e.BASE,e.name(d),b,i,j,int(retry))
    return ','.join('%032x'%e.env.seed(*key,'chain',k) for k in range(e.kernel.M))

def audit(meta,hist,d,b,chains=False):
    # readpart/readfinal already call the archived validate, including age, index and train seeds.
    seed=e.seed(d,'data') if b<0 else e.seed(d,'boot',b)
    e.check(meta['seed']==f'{seed:032x}','block seed')
    rows=meta['rows']
    if chains:
        for row in rows:
            key=(d,b,row['i'],row['j'])
            first=chain_seeds(*key,0)
            final=chain_seeds(*key,1) if row['retried'] else first
            e.check(row['base_seed']==e.BASE and row['first_chain_seeds']==first
                    and row['chain_seeds']==final,'chain seed')
    if hist is None:
        return
    expected={}
    if b>=0:
        for grid in e.groups(e.design(d)[1]):
            expected[grid]=(121 if grid=='full' else 10000)*e.L
            bad=sum(e.factor(grid,r['i'],r['j']) for r in rows if not r['passed'])
            if bad:
                expected[grid+'_bad']=bad*e.L
    e.check(hist.keys()==expected.keys(),'histogram names')
    for k,mass in expected.items():
        h=hist[k]
        e.check(h.dtype==e.np.int64 and h.shape==(3,e.H+2) and h.min()>=0 and h.max()<=mass
                and (h[:,:e.H].sum(1)==mass).all() and (h[:,e.H]<=h[:,e.H+1]).all(),'histogram mass '+k)
        if k.endswith('_bad'):
            e.check((h<=hist[k[:-4]]).all(),'bad mass exceeds all')

def write_new(path,data):
    # The schedule has one writer per key. Refuse any existing checkpoint, including broken links.
    e.safe(path)
    e.check(not path.exists() and not path.is_symlink(),'already present '+str(path))
    e.atomic(path,data,replace=True)  # fsync temporary file, then same-directory os.replace

def save(path,d,b,sig,meta,hist):
    run.validate(meta,d,b)
    audit(meta,hist,d,b)
    f=io.BytesIO()
    e.np.savez_compressed(f,meta=e.np.frombuffer(e.encode(dict(signature=sig,meta=meta)),e.np.uint8),**hist)
    write_new(path,e.seal(f.getvalue()))

def read_at(path,d,b,sig):
    """Smoke files are outside the inference tree. Apply the same reader checks."""
    with e.np.load(io.BytesIO(e.unseal(path)),allow_pickle=False) as z:
        doc=json.loads(z['meta'].tobytes())
        e.check(doc['signature']==sig,'smoke signature')
        meta=doc['meta']
        run.validate(meta,d,b)
        audit(meta,{k:z[k] for k in z.files if k!='meta'},d,b,chains=True)
        return meta

def verified_part(d,b,sig):
    meta,hist=run.readpart(d,b,sig)
    audit(meta,hist,d,b,chains=True)
    return meta,hist

def verified_final(d,sig):
    obj=run.readfinal(d,sig)
    ages,z=e.generate(d)
    e.check(obj['ages']==ages.tolist() and obj['labels']==(z+1).tolist(),'dataset draws')
    for b,m in enumerate(obj['blocks'],-1):
        audit(m,None,d,b,chains=True)
    expected=[(g,k,i) for g in e.groups(e.design(d)[1]) for k in ('all','passed') for i in (1,2,3)]
    e.check([(r['grid'],r['keep'],r['k']) for r in obj['results']]==expected,'result order')
    e.check(all([r['mode'],r['scenario'],r['rep']]==list(d) and r['B']==e.design(d)[0]
                for r in obj['results']),'result keys')
    return obj

def compute(d,b,sig):
    if run.final(d).exists():
        verified_final(d,sig)
        return 'skip_complete'
    p=run.part(d,b)
    if p.exists():
        verified_part(d,b,sig)
        return 'skip_verified'
    meta,hist=e.block(d,b)
    save(p,d,b,sig,meta,hist)
    verified_part(d,b,sig)
    return 'committed'

def merge(d,sig):
    """Mirror run.compact with the same order and format. Keep all original parts."""
    out=run.final(d)
    if out.exists():
        verified_final(d,sig)
        return 'skip_complete'
    B,_=e.design(d)
    expected={run.part(d,b).name for b in range(-1,B)}
    present={p.name for p in run.dataset(d).glob('b*.npz')}
    e.check(expected==present,f'{d}: missing={sorted(expected-present)} extra={sorted(present-expected)}')
    rows,metas,hist=[],[],{}
    for b in range(-1,B):
        meta,counts=verified_part(d,b,sig)
        metas.append(meta)
        rows.extend(meta['rows'])
        for k,v in counts.items():
            if k in hist:
                hist[k]+=v
            else:
                hist[k]=v
    start=e.clock()
    summary=e.results(d,rows,hist)
    agg=e.clock()-start
    ages,z=e.generate(d)
    data=dict(signature=sig,d=list(d),ages=ages.tolist(),labels=(z+1).tolist(),
              results=summary,blocks=metas,aggregate_s=agg)
    write_new(out,e.seal(zlib.compress(e.encode(data),1)))
    e.check(verified_final(d,sig)['results']==summary,'aggregate roundtrip')
    return 'merged'
