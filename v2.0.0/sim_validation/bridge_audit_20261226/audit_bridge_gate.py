#!/usr/bin/env python3
"""Paper E 2026-12-26. Independent, read-only inputs. No production imports."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import zlib

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DEPLOY = Path(os.environ.get('PAPER_E_DEPLOY_ROOT', HERE/'deployments')).resolve()
O = DEPLOY/'original'
SP = DEPLOY/'speedup'
A = DEPLOY/'audit' if 'PAPER_E_DEPLOY_ROOT' in os.environ else HERE
F = DEPLOY/'formal'
DEV = 'DEVIATION_20261226_bridge_gate.md'
ORIG_SIG = 'cb1b2215754457beba89d93709ab800e5126a019df415fc6b1be40824ba2a5fb'
SPEEDUP_SIG = '5df220fb30d8e62bede1ee38f38ed85c75b8800287a6309ca3c5045cffd451b5'
PROTOCOL = '6576b72fb95ab8d4b5ef90b25b787e3b4f607c454b9814f3c035b65e1791e4d5'
GRID = '50b23a724177594ce6e953dfeb474fbe710f7081f54ace9f7ba49dfb2b334e48'
BRIDGE = '579b34806f9967683124d359b4dee864d7d33a990d4d0f7b35f63d0b65027768'
SUMMARIZE = '5cab108ddccad538c545d47d552f69ac451ff56c84aa4abc14f5e0a0d4bec434'
SEALS = {ORIG_SIG: 'a83c463b975d903397013d54ea2332f85dde766e1b6662fb3aeafe4c17ed39e5',
         SPEEDUP_SIG: 'c98827d608ed131cbf9f05cb43716cfb06172a157fc80f8a6c76d860cf45f2ec'}
SUMMARY = set(('blocks.csv bridge.csv coverage.csv datasets.csv estimation.csv grid_pairs.csv '
               'hard_risk.csv intervals.csv paired_methods.csv sensitivity.csv status.json unmet.csv').split())
DATA = {(s,r): f'data/s{s:02d}_r{r:03d}/complete.z' for r in range(20) for s in range(1,13)}
GRIDS = ('full','weighted')
KEEPS = ('all','passed')
KEYS = list(itertools.product(GRIDS, KEEPS, (1,2,3)))
FIELDS = ('lo','hi','width','hit','truth_below','truth_above')
LIMITS = dict(d_mean=.005,d_sd=.005,d_pool_lo=.010,d_pool_hi=.010,d_pool_width=.010)
CLOCKS = 'bank_s mix_s audit_s elapsed pid end prep_s attempt_s first_s extra_s extract_s'.split()
OUTPUTS = ('bridge_audit.csv','grid_pairs_audit.csv','audit_status.json','SHA256SUMS_audit.txt','bridge_audit.seal')


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    check(path.resolve(strict=True) == path and path.is_file(), f'not a physical file: {path}')
    return path.read_bytes()


def encode(obj, *, sort=False):
    return json.dumps(obj, separators=(',',':'), ensure_ascii=False, allow_nan=False, sort_keys=sort).encode()


def exact(x,y):
    # Includes numeric types, signed zero, every result field and array order.
    return encode(x,sort=True) == encode(y,sort=True)


def decode(raw):
    def unique(pairs):
        d = dict(pairs)
        check(len(d)==len(pairs), 'duplicate JSON key')
        return d
    def reject(value):
        raise ValueError('invalid JSON number '+value)
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def unseal(raw, label):
    check(len(raw)>32 and hashlib.sha256(raw[32:]).digest()==raw[:32], f'checksum: {label}')
    return raw[32:]


def table(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()


def csv_rows(raw):
    return csv.DictReader(io.StringIO(raw.decode('utf-8')))


def fullcompare(raw):
    a = decode(raw)
    required = dict(bitwise=True, compared=24240, expected=24240, missing=[], differences=[],
                    signatures={'original':[ORIG_SIG], 'speedup':[SPEEDUP_SIG]})
    for k,v in required.items():
        check(exact(a[k],v), 'fullcompare: '+k)
    if 'excluded_timing' in a:
        check(a['excluded_timing']==CLOCKS, 'unexpected exclusions')
    return sha(raw)


def grade(sd):
    return 'hard' if sd<.03 else ('very soft' if sd>.10 else 'soft')


def check_grid(raw):
    rows = list(csv_rows(raw))
    samples = {x['sample'] for x in rows}
    check(len(rows)==45 and len(samples)==15 and
          {(x['sample'],x['weight']) for x in rows}==set(itertools.product(samples, ('S1','S2','S3'))),
          'real grid: 15 x 3 expected')
    maxima = {}
    for field in ('mean','sd'):
        delta = []
        for x in rows:
            a,b = (float(x[g+'_'+field]) for g in GRIDS)
            err = abs(b-a)
            check(math.isfinite(err) and err==float(x['abs_'+field]) and err<=.005, 'real grid '+field)
            delta.append(err)
        maxima['max_abs_d_'+field] = max(delta)
    for x in rows:
        check(x['version']=='new' and x['keep']=='all' and int(x['flip'])==0 and
              x['full_grade']==grade(float(x['full_sd']))==grade(float(x['weighted_sd']))==x['weighted_grade'],
              'real grid flip or policy')
    return dict(rows=45, flips=0, **maxima)


def real(root):
    p = root/'weighted_grid_recheck'
    doc = decode(read(p/'summary.json'))
    raw = read(p/'grid45.csv')
    check(doc['pass_real'] is True and doc['grid45_sha256']==sha(raw)==GRID and
          doc['protocol_sha256']==sha(read(root/'protocol_sim_validation.md'))==PROTOCOL,
          f'real grid provenance: {root}')
    return check_grid(raw)


def summary_index(raw, sig):
    doc = decode(unseal(raw, 'summary.seal'))
    check(sha(raw)==SEALS[sig] and doc['mode']=='pretest' and doc['signature']==sig, 'summary provenance')
    files = doc['files']
    check(set(files)==set(DATA.values()) | {'summary/'+name for name in SUMMARY}, 'summary file list')
    check(files['summary/bridge.csv']==BRIDGE, 'original bridge.csv')
    return files


def verify_summary(folder, files, *, local=False):
    expected = SUMMARY | ({'summary.seal'} if local else set())
    check({p.name for p in folder.iterdir() if not p.name.startswith('.')}==expected, folder)
    for name in SUMMARY:
        check(sha(read(folder/name))==files['summary/'+name], folder/name)
    status = decode(read(folder/'status.json'))
    check(status['mode']=='pretest' and status['observed_only'] is False and status['bridge_pass'] is False
          and status['central']==status['complete_sets']==240 and status['scan']==2904000, folder/'status.json')


def verify_root(root,sig):
    pre = root/'pretest_run'
    manifest = decode(read(pre/'manifest.json'))
    check(sha(encode(manifest))==sig and manifest['protocol']==PROTOCOL, pre/'manifest.json')
    for name,h in [('engine.py',manifest['engine']),('run.py',manifest['runner']),('summarize.py',SUMMARIZE)]:
        check(sha(read(root/'code'/name))==h, root/'code'/name)
    files = summary_index(read(pre/'summary.seal'),sig)
    verify_summary(pre/'summary',files)
    check({str(p.relative_to(pre)) for p in (pre/'data').rglob('complete.z')}==set(DATA.values()),
          f'complete.z set: {root}')
    return files, real(root)


def finite(v):
    return type(v) in (int,float) and math.isfinite(v)


def interval(v):
    if v is None:
        return
    check(type(v) is dict and set(v)==set(FIELDS) and all(finite(v[f]) for f in FIELDS[:3])
          and 0<=v['lo']<=v['hi']<=1 and v['width']==v['hi']-v['lo']
          and all(type(v[f]) is int and v[f] in (0,1) for f in FIELDS[3:])
          and sum(v[f] for f in FIELDS[3:])==1, 'invalid six-field interval')


def index_results(results,s,r):
    check(exact([[x['grid'],x['keep'],x['k']] for x in results],KEYS), f'result order {(s,r)}')
    for x in results:
        check(exact([x['mode'],x['scenario'],x['rep'],x['B']],['pretest',s,r,100]), 'result identity')
        for key in ('central','boot','pooled'):
            interval(x[key])
        check(all(finite(x[f]) for f in ('mean','error','sd','truth')) and x['sd']>=0 and
              x['grade']==grade(x['sd']) and x['error']==x['mean']-x['truth'] and x['pooled'] is not None,
              f'unusable estimate {(s,r)}')
    return dict(zip(KEYS,results,strict=True))


SCAN = list(itertools.product(range(-5,6),repeat=2))


def checkpoint(raw,sig,s,r):
    d = ['pretest',s,r]
    stream = zlib.decompressobj()
    decoded = stream.decompress(unseal(raw,d))
    check(stream.eof and not stream.unused_data and not stream.unconsumed_tail, f'zlib: {d}')
    obj = decode(decoded)
    check(obj['signature']==sig and exact(obj['d'],d) and len(obj['blocks'])==101, f'checkpoint: {d}')
    for b,m in enumerate(obj['blocks'],-1):
        check(exact(m['d'],d) and type(m['b']) is int and m['b']==b, f'block key: {d}/{b}')
        rows = m['rows']
        check(len(rows)==(1 if b==-1 else 121), f'block size: {d}/{b}')
        for x,(i,j) in zip(rows,[(0,0)] if b==-1 else SCAN,strict=True):
            if not (x['bootstrap_idx']==b and (x['i'],x['j'])==(i,j) and
                    x['passed'] is (not x['failure']) and x['retried'] is bool(x['first_failure'])
                    and x['n_steps']==(33024 if x['retried'] else 4352) and (x['passed'] or x['retried'])):
                raise ValueError(f'cell evidence: {d}/{b}/{i}/{j}')
    # Ordered -1..99 above guarantees exactly one central block and one (0,0) row.
    failed = obj['blocks'][0]['rows'][0]['passed'] is False
    index_results(obj['results'],s,r)
    return obj['results'],failed


def load_set(pre,files,sig,s,r):
    rel = DATA[s,r]
    raw = read(pre/rel)
    check(sha(raw)==files[rel],pre/rel)
    return checkpoint(raw,sig,s,r)


def difference(x,y,*,grid):
    key = 'keep' if grid else 'grid'
    def false_hard(z):
        return z['grade']=='hard' and abs(z['error'])>.05
    # No missing estimate is allowed through the production gate (index_results).
    out = dict(mode=x['mode'],scenario=x['scenario'],rep=x['rep'],k=x['k'],**{key:x[key]},valid=1,
               first_grade=x['grade'],second_grade=y['grade'],
               same_central=int(x['central'] is not None and exact(x['central'],y['central'])),
               same_boot=int(x['boot'] is not None and exact(x['boot'],y['boot'])),
               d_mean=y['mean']-x['mean'],d_sd=y['sd']-x['sd'],
               flip=int(x['grade']!=y['grade']),false_hard_change=int(false_hard(x)!=false_hard(y)))
    for field in ('lo','hi','width','hit'):
        out['d_pool_'+field] = y['pooled'][field]-x['pooled'][field]
    return out


def classify(x,y,*,grid,failed,all_equal,comparable):
    # Only this grid-specific function can recognize the protocol exception.
    a,b = x['central'],y['central']
    if a is None and b is None:
        if (grid is True and x['keep']==y['keep']=='passed' and x['grid']=='full' and y['grid']=='weighted'
                and failed is True and all_equal is True and comparable>0):
            return 'expected_both_missing'
        return 'unexpected_both_missing'
    if a is None or b is None:
        return 'one_sided_missing'
    return 'both_present_equal' if exact(a,b) else 'value_mismatch'


CATEGORIES = ('both_present_equal','expected_both_missing','one_sided_missing','value_mismatch',
              'unexpected_both_missing')


def group_stats(group):
    check(len(group)==20 and {p['rep'] for p in group}==set(range(20)), 'group replication')
    first = group[0]
    maxima = {'max_abs_'+f:max(abs(p[f]) for p in group) for f in LIMITS}
    counts = {k:sum(abs(p[f]) for p in group) for k,f in
              [('flips','flip'),('false_hard_changes','false_hard_change'),('coverage_changes','d_pool_hit')]}
    legacy = all(p['same_central'] and p['same_boot'] for p in group)
    strict = all(p['controls_identical_strict'] for p in group)
    numeric = (all(p['valid']==1 for p in group) and max(counts.values())<=1 and
               all(all(finite(p[f]) and abs(p[f])<=limit for f,limit in LIMITS.items()) for p in group))
    old = dict(mode='pretest',scenario=first['scenario'],k=first['k'],keep=first['keep'],pairs=20,
               **maxima,**counts,controls_identical=legacy,passed=legacy and numeric)
    detail = {k:sum(p[k] for p in group) for k in CATEGORIES}
    detail.update(central_denominator=detail['both_present_equal']+detail['value_mismatch'],
                  boot_equal=sum(p['same_boot'] for p in group),controls_identical_legacy=legacy,
                  controls_identical_strict=strict,passed_legacy=old['passed'],passed_strict=strict and numeric)
    return old, {k:v for k,v in old.items() if k not in ('controls_identical','passed')} | detail


def rebuild(data):
    check(data.keys()==DATA.keys(), 'exactly 240 datasets required')
    indexed = {d:index_results(rows,*d) for d,(rows,failed) in data.items()}
    pairs,old_pairs,sensitivity,legacy,audited = [],[],[],[],[]
    for s in range(1,13):
        for k,keep in itertools.product((1,2,3),KEEPS):
            def two(r,policy):
                return [indexed[s,r][g,policy,k] for g in GRIDS]
            comp = sum(all(z['central'] is not None for z in two(r,keep)) for r in range(20))
            group = []
            for r in range(20):
                x,y = two(r,keep)
                all_x,all_y = two(r,'all')
                proof = all_x['central'] is not None and exact(all_x['central'],all_y['central'])
                failed = data[s,r][1]
                label = classify(x,y,grid=True,failed=failed,all_equal=proof,comparable=comp)
                old = difference(x,y,grid=True)
                old_pairs.append(old)
                present = label=='both_present_equal' and (keep=='all' or failed is False)
                if keep=='passed' and present:
                    check(exact(x['central'],all_x['central']), 'passed central changed vs all')
                valid = bool(old['same_boot'] and (present or label=='expected_both_missing'))
                group.append(dict(**old,central_failed=failed,all_central_equal=proof,
                                  full_central_present=x['central'] is not None,
                                  weighted_central_present=y['central'] is not None,
                                  **{c:int(c==label) for c in CATEGORIES},
                                  controls_identical_legacy=bool(old['same_boot'] and old['same_central']),
                                  controls_identical_strict=valid))
            before,after = group_stats(group)
            legacy.append(before)
            audited.append(after)
            pairs.extend(group)
        for r,k,g in itertools.product(range(20),(1,2,3),GRIDS):
            # Fixed grid, passed minus all. The grid exception is never used here.
            sensitivity.append(difference(*(indexed[s,r][g,t,k] for t in KEEPS),grid=False))
    order = lambda p:(p['scenario'],p['rep'],p['k'],p['keep'])
    return audited,sorted(pairs,key=order),{'grid_pairs.csv':table(sorted(old_pairs,key=order)),
                                          'bridge.csv':table(legacy),'sensitivity.csv':table(sensitivity)}


def crosscheck_coverage(data,folder):
    rows = {}
    for (s,r),(results,_) in data.items():
        for v in results:
            for method in ('central','boot','pooled'):
                key = s,v['k'],v['grid'],v['keep'],method
                hits = rows.setdefault(key,[])
                if v[method] is not None:
                    hits.append(v[method]['hit'])
    for x in csv_rows(read(folder/'coverage.csv')):
        key = int(x['scenario']),int(x['k']),x['grid'],x['keep'],x['method']
        hits = rows.pop(key)
        check(x['mode']=='pretest' and x['planned']=='20' and int(x['valid'])==len(hits)
              and int(x['hits'])==sum(hits) and float(x['coverage'])==sum(hits)/len(hits),
              f'coverage or denominator changed: {key}')
    check(not rows, 'missing coverage groups')


def flatten(v):
    methods = ('central','boot','pooled')
    fixed = {k:w for k,w in v.items() if k not in methods}
    intervals = {m+'_'+f:v[m][f] if v[m] is not None else None for m in methods for f in FIELDS}
    return fixed | intervals


def validate(data,folders):
    groups,pairs,originals = rebuild(data)
    originals['intervals.csv'] = table([flatten(v) for d in DATA for v in data[d][0]])
    for folder in folders:
        crosscheck_coverage(data,folder)
    for name,raw in originals.items():
        for folder in folders:
            check(raw==read(folder/name),f'byte mismatch in reconstruction: {folder/name}')
    check(len(groups)==72 and len(pairs)==1440, 'wrong bridge dimensions')
    bad = [(g['scenario'],g['k'],g['keep']) for g in groups if not g['passed_strict']]
    check(not bad, f'strict gate failed: {bad}')
    stats = dict(groups=len(groups),pairs=len(pairs),legacy_passed=sum(g['passed_legacy'] for g in groups),
                 strict_passed=sum(g['passed_strict'] for g in groups),
                 central_failed_sets=sum(f for _,f in data.values()),
                 min_central_denominator=min(g['central_denominator'] for g in groups),
                 **{c:sum(g[c] for g in groups) for c in CATEGORIES},
                 **{f:max(g[f] for g in groups) for f in groups[0] if f.startswith('max_abs_')},
                 sensitivity_sha256=sha(originals['sensitivity.csv']))
    return stats, table(groups), table(pairs)


def roots(orig,speedup,outdir):
    def locate(p):
        p = p.resolve(strict=True)
        return p if (p/'pretest_run').is_dir() else p/'work/sim_validation'
    dirs = [locate(p) for p in (orig,speedup)]
    out = outdir.resolve()
    for p in [orig.resolve(),speedup.resolve(),O,SP,*dirs]:
        check(not out.is_relative_to(p), f'protected input directory: {p}')
    check(dirs[0]!=dirs[1], 'same input root')
    return dirs,out


def publish(out,products):
    # Create-only, even for dangling links. Atomic publication of the seal is last.
    out.mkdir(exist_ok=True,parents=True,mode=0o700)
    check(out.resolve()==out, 'output path changed')
    for name in OUTPUTS:
        check(not os.path.lexists(out/name),f'refusing to replace {out/name}')
    for name in OUTPUTS:
        with tempfile.NamedTemporaryFile(dir=out,prefix='.audit-',delete=False) as f:
            tmp = Path(f.name)
            f.write(products[name])
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp,out/name)
        finally:
            tmp.unlink(missing_ok=True)


def audit(args):
    dirs,out = roots(args.orig,args.speedup,args.outdir)
    fc,dev,script = (p.resolve(strict=True) for p in (args.fullcompare,args.deviation,Path(__file__)))
    fc_hash = fullcompare(read(fc))
    devraw = read(dev)
    check(sha(devraw)=='3a637af8eddd6eb5a554c4e7a088cdf6080e4771205c110cc1144ea41940ce2f',
          'deviation document changed')
    inputs = {fc:fc_hash,dev:sha(devraw),script:sha(read(script))}
    check(len(inputs)==3,'distinct audit inputs required')
    left,real_a = verify_root(dirs[0],ORIG_SIG)
    right,real_b = verify_root(dirs[1],SPEEDUP_SIG)
    check(exact(real_a,real_b), 'real checks differ')
    pre = [p/'pretest_run' for p in dirs]
    data = {}
    for i,(s,r) in enumerate(DATA,1):
        x = load_set(pre[0],left,ORIG_SIG,s,r)
        y = load_set(pre[1],right,SPEEDUP_SIG,s,r)
        check(exact(x,y),f'results or central evidence differ: {(s,r)}')
        data[s,r] = x
        if i%12==0:
            print(f'Validated paired checkpoints {i}/240',flush=True)
    stats,bridge,pairs = validate(data,[p/'summary' for p in pre])
    for path,h in inputs.items():
        check(sha(read(path))==h, f'input changed: {path}')
    products = build_products(out,inputs,fc,dev,script,stats,bridge,pairs,real_a)
    publish(out,products)
    print(products['audit_status.json'].decode())


def build_products(out,inputs,fc,dev,script,stats,bridge,pairs,real_a):
    fc_hash = inputs[fc]
    status = encode(dict(audit_pass=True,**stats,real=real_a,fullcompare_blocks=24240,
                         checkpoints_per_tree=240,summary_files_per_tree=12,
                         results_identical=True,sensitivity_byte_identical=True))
    receipt = dict(schema='paper-e-bridge-v1',orig_signature=ORIG_SIG,speedup_signature=SPEEDUP_SIG,
                   orig_summary_seal_sha256=SEALS[ORIG_SIG],speedup_summary_seal_sha256=SEALS[SPEEDUP_SIG],
                   orig_bridge_csv_sha256=BRIDGE,speedup_bridge_csv_sha256=BRIDGE,
                   fullcompare_json_sha256=fc_hash,audit_script_sha256=inputs[script],
                   deviation_md_sha256=inputs[dev],real_grid45_sha256=GRID,protocol_sha256=PROTOCOL,
                   bridge_audit_csv_sha256=sha(bridge),grid_pairs_audit_csv_sha256=sha(pairs),
                   audit_status_json_sha256=sha(status),audit_pass=True)
    raw = encode(receipt)
    products = {'bridge_audit.csv':bridge,'grid_pairs_audit.csv':pairs,'audit_status.json':status,
                'bridge_audit.seal':hashlib.sha256(raw).digest()+raw}
    sums = {**inputs,**{out/name:sha(content) for name,content in products.items()}}
    lines = []
    for p,h in sums.items():
        name = str(p.relative_to(out)) if p.is_relative_to(out) else str(p)
        check(not any(c in name for c in '\n\r\\'), 'unsafe checksum filename')
        lines.append(f'{h}  {name}\n')
    products['SHA256SUMS_audit.txt'] = ''.join(lines).encode()
    return products


def require_rejection(fn,*args,**kwargs):
    try:
        fn(*args,**kwargs)
    except (ValueError,KeyError,TypeError,zlib.error):
        return
    raise AssertionError('accepted invalid input: '+fn.__name__)


def local_dataset(folder):
    # Only used in --self-test. Never used to issue a receipt.
    failures = {}
    for row in csv_rows(read(folder/'blocks.csv')):
        if row['b']=='-1':
            key = int(row['scenario']),int(row['rep'])
            check(key not in failures and row['rows']=='1' and row['kind']=='central','central blocks')
            failures[key] = row['unmet']=='1'
    unmet = []
    for x in csv_rows(read(folder/'unmet.csv')):
        if x['b']=='-1':
            check(x['passed']=='False' and x['retried']=='True' and x['i']==x['j']=='0' and
                  x['n_steps']=='33024' and x['failure'] and x['first_failure'],'unmet central')
            unmet.append((int(x['scenario']),int(x['rep'])))
    check(sorted(unmet)==sorted(d for d in failures if failures[d]), 'unmet evidence')
    data = {d:([],f) for d,f in failures.items()}
    for flat in csv_rows(read(folder/'intervals.csv')):
        x = {}
        for k,v in flat.items():
            if k in ('mode','keep','grid','grade'):
                x[k] = v
            elif not any(k.startswith(w+'_') for w in ('central','boot','pooled')):
                x[k] = int(v) if k in ('scenario','rep','k','B','cells','n_boot') else float(v)
        for m in ('central','boot','pooled'):
            values = [flat[m+'_'+f] for f in FIELDS]
            check(all(values) or not any(values),'partially missing interval')
            x[m] = {f:(int(v) if f in FIELDS[3:] else float(v)) for f,v in zip(FIELDS,values)} if all(values) else None
        data[x['scenario'],x['rep']][0].append(x)
    return data


def negative_tests():
    v = dict(lo=.125,hi=.25,width=.125,hit=1,truth_below=0,truth_above=0)
    def rec(grid):
        return dict(mode='pretest',scenario=1,rep=0,k=1,keep='passed',grid=grid,central=None,
                    boot=v,pooled=v,grade='soft',mean=.2,sd=.04,error=.01)
    x,y = map(rec,GRIDS)
    def allowed(a=x,b=y,**kw):
        opts = dict(grid=True,failed=True,all_equal=True,comparable=1) | kw
        return classify(a,b,**opts)=='expected_both_missing'
    check(allowed(),'valid paired omission')
    for kw in [dict(grid=False),dict(failed=False),dict(failed=None),dict(all_equal=False),dict(comparable=0)]:
        check(not allowed(**kw),kw)
    check(not allowed(x|dict(keep='all'),y|dict(keep='all')),'keep=all')
    check(not allowed(x|dict(central=v)) and not allowed(b=y|dict(central=v)),'one-sided missing')
    check(not difference(x,y,grid=False)['same_central'],'sensitivity shortcut')
    check(not difference(x|dict(boot=None),y|dict(boot=None),grid=True)['same_boot'],'boot missing')
    check(not difference(x|dict(central=v),y|dict(central=v|dict(hit=0)),grid=True)['same_central'],'mismatch')
    require_rejection(interval,v|dict(width=.5))
    require_rejection(interval,v|dict(extra=1))
    p = difference(x|dict(central=v),y|dict(central=v),grid=True)
    p.update(controls_identical_strict=True,**{c:int(c=='both_present_equal') for c in CATEGORIES})
    group = [p|dict(rep=i) for i in range(20)]
    def passes(a):
        return group_stats(a)[1]['passed_strict']
    require_rejection(group_stats,group[:-1])
    check(not passes([group[0]|dict(valid=0)]+group[1:]),'19 valid')
    for key,limit in LIMITS.items():
        for sign in (-1,1):
            check(passes([group[0]|{key:sign*limit}]+group[1:]),key)
            check(not passes([group[0]|{key:sign*math.nextafter(limit,math.inf)}]+group[1:]),key)
    for key in ('flip','false_hard_change','d_pool_hit'):
        one = [group[0]|{key:1}]+group[1:]
        check(passes(one) and not passes([one[0],one[1]|{key:1}]+one[2:]),key)
    report = dict(bitwise=True,compared=24240,expected=24240,missing=[],differences=[],
                  signatures=dict(original=[ORIG_SIG],speedup=[SPEEDUP_SIG]))
    fullcompare(encode(report))
    for k,bad in [('bitwise',False),('bitwise',1),('compared',24239),('expected',0),('missing',['x']),
                  ('differences',['x']),('signatures',{}),('excluded_timing',['trace_sha'])]:
        require_rejection(fullcompare,encode(report|{k:bad}))
    require_rejection(decode,b'{"x":1,"x":2}')
    require_rejection(unseal,b'x'*40,'bad seal')
    require_rejection(checkpoint,b'x'*40,ORIG_SIG,1,0)
    # A synthetic, non-production identity exercises the actual compressed reader.
    d = ['pretest',1,0]
    def cell(b,i,j):
        return dict(bootstrap_idx=b,i=i,j=j,passed=b>=0,retried=b<0,n_steps=4352 if b>=0 else 33024,
                    failure='failed' if b<0 else '',first_failure='retry' if b<0 else '')
    blocks = [dict(d=d,b=b,rows=[cell(b,i,j) for i,j in ([(0,0)] if b<0 else SCAN)]) for b in range(-1,100)]
    results = [x|dict(grid=g,keep=t,k=k,B=100,truth=.19,error=.2-.19,central=v if t=='all' else None)
               for g,t,k in KEYS]
    def pack(**change):
        compressed = zlib.compress(encode(dict(signature='test',d=d,blocks=blocks,results=results)|change),1)
        return hashlib.sha256(compressed).digest()+compressed
    good = pack()
    check(checkpoint(good,'test',1,0)==(results,True),'complete reader')
    for raw in [good[:-1],pack(signature='other'),pack(d=['pretest',1,1]),pack(blocks=blocks[1:]),
                pack(blocks=[blocks[0]]+blocks[:-1]),pack(results=results[::-1]),pack(results=results[:-1])]:
        require_rejection(checkpoint,raw,'test',1,0)
    blocks[0]['rows'][0]['retried'] = False
    require_rejection(checkpoint,pack(),'test',1,0)
    check(not exact(0.0,-0.0) and not exact(True,1),'strict equality')


def self_test():
    negative_tests()
    print('PASS unit tests: missingness, controls, denominators, thresholds, signatures, checksums, fullcompare')
    base = Path(__file__).resolve().parent.parent
    review = base/'bridge_review_20261226'
    if not any((review/name).exists() for name in ('pretest_summary','speedup_pretest_summary')):
        print('SKIP local summary replay (external pilot summaries absent). No seal written.')
        return
    folders = [review/'pretest_summary',review/'speedup_pretest_summary']
    data = None
    for folder,sig in zip(folders,(ORIG_SIG,SPEEDUP_SIG)):
        files = summary_index(read(folder/'summary.seal'),sig)
        verify_summary(folder,files,local=True)
        current = local_dataset(folder)
        if data is not None:
            check(all(exact(data[d],current[d]) for d in DATA), 'local summary difference')
        data = current
    stats,_,_ = validate(data,folders)
    check((stats['legacy_passed'],stats['strict_passed'],stats['expected_both_missing'],
           stats['central_failed_sets'],stats['min_central_denominator'])==(60,72,33,11,16),'frozen replay')
    print('PASS local summary replay (two sealed 12-file summaries, no complete.z):',json.dumps(stats))
    print('PASS real grid:',real(base))
    from copy import deepcopy
    def rejected(changes,failed=None):
        altered = deepcopy(data[4,0][0])
        for idx,key,val in changes:
            altered[idx][key] = val
        test = data | {(4,0):(altered,True if failed is None else failed)}
        groups,_,_ = rebuild(test)
        check(not all(g['passed_strict'] for g in groups),'negative replay unexpectedly passed')
    rejected([],False)
    rejected([(3,'central',data[4,0][0][0]['central'])])
    rejected([(0,'central',None),(6,'central',None)])
    rejected([(3,'boot',None),(9,'boot',None)])
    rejected([(6,'central',data[4,0][0][1]['central'])])
    print('PASS negative replays: absent evidence, one-sided, all missing, boot missing, unequal controls. No seal written.')


def main():
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name,default in [('orig',O),('speedup',SP),('fullcompare',A/'fullcompare.json'),
                         ('deviation',A/DEV),('outdir',A)]:
        ap.add_argument('--'+name,type=Path,default=default)
    ap.add_argument('--self-test',action='store_true')
    a = ap.parse_args()
    if a.self_test:
        self_test()
    else:
        audit(a)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        sys.exit(f'FAIL: {type(exc).__name__}: {exc}')
