"""Extra Linux smoke audit. No submissions or writes to either deployment."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve()
PAYLOAD = {
    'baseline': 'f80f220a2de4d2249fee8bc8b7cbfc8e0614f1bb724ca97adb46d24b6eb85534',
    'candidate': '535339c8d8e96ed3b17a93dfa40666a79c90ba45556d5646ff98dca30ce09beb',
}
BLOCK_CLOCKS = 'bank_s mix_s audit_s elapsed pid end'.split()
ROW_CLOCKS = 'prep_s attempt_s first_s extra_s extract_s'.split()
CASES = [(12, 3, -1), (4, 0, 1)] + [(s, 3, 0) for s in (1, 2, 5, 8, 9, 12)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact(a, b, key):
    """Compare JSON trees by type and IEEE bits (including signed zero)."""
    require(type(a) is type(b), f'{key}: type mismatch')
    if isinstance(a, dict):
        require(a.keys() == b.keys(), f'{key}: fields {a.keys() ^ b.keys()}')
        for k in a:
            exact(a[k], b[k], f'{key}.{k}')
    elif isinstance(a, list):
        require(len(a) == len(b), f'{key}: count')
        for i, (x, y) in enumerate(zip(a, b)):
            exact(x, y, f'{key}[{i}]')
    elif isinstance(a, float):
        require(struct.pack('<d', a) == struct.pack('<d', b), f'{key}: {a!r} vs {b!r}')
    else:
        require(a == b, f'{key}: {a!r} vs {b!r}')


def clean(meta):
    # Require every instrumentation field to exist, remove only its value.
    for key in BLOCK_CLOCKS:
        meta.pop(key)
    for row in meta['rows']:
        for key in ROW_CLOCKS:
            row.pop(key)
    return meta


def read_block(e, core, folder, t, info, sig):
    s, r, b = CASES[t]
    d = ('smoke', s, r)
    path = folder / f'{t}.npz'
    # Original reader checks the seal, its own deployment signature, order,
    # train/chain seeds, ages and histogram type, shape, names and vote mass.
    meta = core.read_at(path, d, b, sig)
    hist = {}
    with e.np.load(e.io.BytesIO(e.unseal(path)), allow_pickle=False) as z:
        require(len(set(z.files)) == len(z.files), f'{path}: duplicate arrays')
        for key in z.files:
            if key != 'meta':
                h = z[key]
                hist[key] = [h.dtype.str, list(h.shape), e.sha(h.tobytes(order='C'))]
    original, labels = e.generate(d)
    age, _ = e.resample(d, b)
    exact(info['labels'], (labels + 1).tolist(), f'{path}: labels')
    exact(info['data_seed'], f"{e.seed(d, 'data'):032x}", f'{path}: data seed')
    require(e.data_bytes(info['original']) == e.data_bytes(original), f'{path}: original bytes')
    require(e.data_bytes(info['age']) == e.data_bytes(age), f'{path}: age bytes')
    require(e.sha(e.data_bytes(age)) == meta['age_sha'], f'{path}: age_sha')
    return dict(meta=clean(meta), hist=hist, original=info['original'], age=info['age'],
                labels=info['labels'], data_seed=info['data_seed'])


def raw_traces(e, ref):
    """Untimed independent replay via the stock runner hook. Hash even discarded attempts."""
    meta = ref['meta']
    d, b = tuple(meta['d']), meta['b']
    age, _ = e.resample(d, b)
    pool = e.bank(age)
    records = []
    for saved in meta['rows']:
        i, j = saved['i'], saved['j']
        attempts = []

        def capture(*args):
            idx = args[-1]
            require(idx == len(attempts) and idx in (0, 1), 'attempt order')
            row, (tr, st, starts, _) = e.kernel.attempt(*args, save=True)
            require(tr.shape == (8, (4352, 33024)[idx], 8) and tr.dtype == e.np.float64,
                    'state layout')
            key = (e.BASE, e.name(d), b, i, j, idx)
            exact(row['training_seed'], f"{e.env.seed(*key, 'train'):032x}", 'training seed')
            x = tr[:, e.kernel.BURN:].reshape(-1, 8)
            w = e.Model(age, i/50, j/25).decode(x)[0]
            require(w.dtype == e.np.float64 and w.shape == (8*(tr.shape[1]-256), 3),
                    'weight layout')
            attempts.append(dict(idx=idx, training=row['training_seed'], chains=row['chain_seeds'],
                                 states=e.sha(e.data_bytes(tr)), stats=e.sha(e.data_bytes(st)),
                                 starts=e.sha(e.data_bytes(starts)), weights=e.sha(e.data_bytes(w))))
            return row

        row = e.kernel.fit(e.name(d), age, b, i, j, e.BASE, pool, runner=capture)
        require(len(attempts) == 1 + int(saved['retried']), 'retry count')
        row.update(i=i, j=j, trace_sha=attempts[-1]['weights'])
        for k in ROW_CLOCKS:
            if k != 'extract_s':
                row.pop(k)
        for k, v in row.items():
            if isinstance(v, (float, e.np.floating)) and not e.np.isfinite(v):
                row[k] = str(v)
        exact(saved, json.loads(e.encode(row)), f'untimed {d} b={b} i={i} j={j}')
        records.append(attempts)
    return records


def inspect(side):
    # Only the selected root and its interpreter are in this child process.
    root = Path.cwd()
    require(root.name == side and side in PAYLOAD, 'unexpected package root')
    sys.path.insert(0, str(root/'code'))
    import stage
    require(stage.BASE == root and stage.digest(root/'payload.sha256') == PAYLOAD[side],
            'wrong package')
    stage.verify(root/'payload.sha256', root)
    e, _, _, deployment = stage.load()
    import core
    import replay
    replay.affinity()
    require(replay.IDS == CASES, 'case order')
    sig = deployment['signature_sha256']
    exact(json.loads(e.unseal(e.R/'node_check.seal')), deployment, 'node check')
    receipt = replay.approved(sig)  # Recomputes the frozen 1 + 32 comparison.
    latest = json.loads(e.safe(replay.ROOT/'latest.json').read_bytes())
    report = e.safe(replay.ROOT/('compare-' + latest['id'])/'report.json')
    require(e.sha(report) == receipt, 'changed smoke receipt')
    result = json.loads(report.read_bytes())
    require(result['passed'] is True and result['jobs'] == latest['jobs'], 'failed smoke')
    refs = []
    times = {}
    for n, job in zip((1, 32), result['jobs'], strict=True):
        starts, ends, hosts, cores = [], [], set(), set()
        for rank in range(n):
            folder = replay.folder(n, job, rank)
            timing = json.loads(e.unseal(folder/'timing.seal'))
            require((timing['n'], timing['job'], timing['rank'], timing['sig'], timing['criteria'])
                    == (n, job, rank, sig, stage.CRITERIA), 'timing identity')
            starts.append(timing['start'])
            ends.append(timing['end'])
            hosts.add(timing['host'])
            cores.add(tuple(timing['core']))
            require(len(timing['blocks']) == 8, 'missing block')
            for t, info in enumerate(timing['blocks']):
                item = read_block(e, core, folder, t, info, sig)
                if n == 1:
                    refs.append(item)
                else:
                    exact(refs[t], item, f'{side} rank={rank} s,r,b={CASES[t]}')
        require(len(hosts) == 1 and len(cores) == n and max(starts) < min(ends), 'placement')
        ns = max(ends) - min(starts)
        require(0 < ns <= 3300 * 10**9, 'time limit')
        times[str(n)] = dict(job=job, host=hosts.pop(), ns=ns, cells_per_s=n*272*10**9/ns)
    rows = [row for ref in refs for row in ref['meta']['rows']]
    require((len(rows), sum(r['retried'] for r in rows), sum(not r['passed'] for r in rows))
            == (272, 5, 2), 'coverage')
    for ref in refs:
        print(side, 'untimed trace audit', ref['meta']['d'], ref['meta']['b'],
              file=sys.stderr, flush=True)
        ref['attempts'] = raw_traces(e, ref)
    return dict(deployment=deployment, timing=times, compare=latest['id'], receipt=receipt,
                blocks=refs)


def read_side(side):
    root = Path.cwd()/side
    require(root.resolve() == root, 'use physical directories')
    require(hashlib.sha256((root/'payload.sha256').read_bytes()).hexdigest() == PAYLOAD[side],
            f'{side}: unexpected payload')
    command = ('set -euo pipefail\nsha256sum --strict --quiet -c payload.sha256\n'
               'source slurm/common.sh\nexec "$PY" -B "$1" --inspect "$2"')
    return json.loads(subprocess.check_output(
        ['bash', '-c', command, 'verify-pair', str(HERE), side], cwd=root))


def compare():
    a, b = (read_side(side) for side in ('baseline', 'candidate'))
    old, new = (doc['deployment'] for doc in (a, b))
    require(old['signature_sha256'] != new['signature_sha256'], 'expected independent signatures')
    for k in ('criteria', 'original_engine'):
        exact(old[k], new[k], k)
    lhs, rhs = old['signature'], new['signature']
    require(lhs.keys() == rhs.keys() and {k for k in lhs if lhs[k] != rhs[k]} == {'engine', 'inputs'},
            'unexpected signature differences')
    require(lhs['inputs'].keys() == rhs['inputs'].keys() and
            {k for k in lhs['inputs'] if lhs['inputs'][k] != rhs['inputs'][k]} ==
            {'../prod_sampler/code/kernel.py', '../prod_sampler/code/kernel_v2.py'},
            'unexpected input changes')
    left, right = a.pop('blocks'), b.pop('blocks')
    evidence = []
    for key, x, y in zip(CASES, left, right, strict=True):
        exact(x, y, f'baseline vs candidate s,r,b={key}')
        data = json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        evidence.append(dict(s_r_b=key, age_sha=x['meta']['age_sha'],
                             cells=len(x['meta']['rows']), attempts=sum(map(len, x['attempts'])),
                             comparison_sha256=hashlib.sha256(data).hexdigest()))
    ta, tb = a['timing']['32'], b['timing']['32']
    require(ta['host'] == tb['host'], 'different 32-rank nodes: no paired timing')
    # Same 8704 cells. Decide on integer nanoseconds, never rounded rates.
    passed = 10 * ta['ns'] >= 13 * tb['ns']
    print(json.dumps(dict(baseline=a, candidate=b, bitwise=True, evidence=evidence, cells_per_copy=272,
                          copies_per_version=33, raw_attempts_per_version=277,
                          node_ratio=ta['ns']/tb['ns'], threshold=1.3,
                          engineering_pass=passed), indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    require(sys.platform == 'linux' and sys.dont_write_bytecode and not sys.flags.optimize
            and os.environ.get('SLURM_JOB_ID', '').isdigit()
            and os.environ.get('SLURM_JOB_NUM_NODES') == '1'
            and os.environ.get('SLURM_NTASKS') == '1' and os.environ.get('SLURM_PROCID') == '0',
            'Linux only, single Slurm task, python -B')
    if len(sys.argv) == 3 and sys.argv[1] == '--inspect':
        print(json.dumps(inspect(sys.argv[2]), allow_nan=False))
    else:
        require(len(sys.argv) == 1, 'run from pair root without arguments')
        compare()
