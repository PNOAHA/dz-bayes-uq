"""Mac-only integration tests. No SSH, scheduler, production receipts, or sampling."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
C = HERE.parent/'cluster_20261225'
B = HERE.parent/'bridge_review_20261226'
K = HERE/'formal_deploy'
V = HERE.parent/'speedup_20261225/candidate'
sys.path[:0] = [str(K),str(C/'code')]
import audit_bridge_gate as a
import formal_gate as gate
import assemble as builder
import submit_chain as chain
import stage

assert not sys.flags.optimize and sys.dont_write_bytecode


def reject(fn,*args):
    try:
        fn(*args)
    except (RuntimeError,ValueError,KeyError,OSError):
        return
    raise AssertionError(f'accepted invalid input: {fn}')


def manifest(src,target):
    s = src/'source/sim_validation'
    h = lambda p:a.sha(p.read_bytes())
    inputs = {p:v for line in (s/'inputs_before.sha256').read_text().splitlines()
              for v,p in [line.split('  ')] if p.endswith('.py')}
    e = stage.relocate((s/'code/engine.py').read_bytes(),target/'work/sim_validation')
    return dict(protocol=h(s/'protocol_sim_validation.md'),inputs=inputs,python='3.12.16',numpy='2.5.5',
                scipy='1.18.1',arrow='27.0.0',machine='x86_64',engine=a.sha(e),runner=h(s/'code/run.py'))


def audit_tests(tmp):
    one,two = [B/q for q in ('pretest_summary','speedup_pretest_summary')]
    stats,bridge,pairs = a.validate(a.local_dataset(one),[one,two])
    assert a.sha(bridge)==gate.BRIDGE_CSV and a.sha(pairs)==gate.PAIRS_CSV
    assert [(a.sha(a.encode(manifest(src,root)))) for src,root in ((C,a.O),(V,a.SP),(V,a.F))]==[
        a.ORIG_SIG,a.SPEEDUP_SIG,gate.FORMAL_SIG]
    assert manifest(V,a.F)['engine']==gate.FORMAL_ENGINE
    for root in [a.O,a.SP]:
        reject(a.roots,C,V,root/'output')
    link = tmp/'link'
    link.symlink_to(C,target_is_directory=True)
    reject(a.roots,C,V,link/'unexpected')
    out = tmp/'invalid'
    bad = tmp/'bad.json'
    bad.write_text('{"bitwise":false}')
    reject(a.audit,SimpleNamespace(orig=C,speedup=V,fullcompare=bad,deviation=HERE/a.DEV,outdir=out))
    assert not out.exists()
    real = a.real(HERE.parent)
    grid = list(a.csv_rows((HERE.parent/'weighted_grid_recheck/grid45.csv').read_bytes()))
    for key,val in [('flip','1'),('abs_sd','nan'),('weighted_mean','1'),('abs_mean','-1')]:
        reject(a.check_grid,a.table([grid[0]|{key:val}]+grid[1:]))
    # Receipt codec and review contract are exercised exclusively in memory.
    # No acceptance, Carbon decision or seal is ever issued to disk here.
    report = a.encode(dict(bitwise=True,compared=24240,expected=24240,missing=[],differences=[],
                           signatures=dict(original=[a.ORIG_SIG],speedup=[a.SPEEDUP_SIG]),excluded_timing=a.CLOCKS))
    design = (HERE/gate.DESIGN).read_bytes()
    documents = {p:(HERE/p).read_bytes() for p in ('audit_bridge_gate.py',a.DEV,'DEVIATION_20261225.md')}
    documents['fullcompare.json'] = report
    fc,dev,script = [HERE/q for q in ('fullcompare.json',a.DEV,'audit_bridge_gate.py')]
    products = a.build_products(HERE,{p:a.sha(documents[p.name]) for p in (fc,dev,script)},
                                fc,dev,script,stats,bridge,pairs,real)
    candidate = documents | products | {gate.DESIGN:design}
    reject(gate.review,candidate)
    test_contract = dict(reviewer='Carbon',decision='PASS',design_sha256=a.sha(design),
                         bridge_audit_seal_sha256=a.sha(products[gate.SEAL]),fixture=True)
    example = candidate|{gate.CARBON:a.encode(test_contract)}
    assert gate.review(example)['bridge_audit_seal_sha256']==test_contract['bridge_audit_seal_sha256']
    for name in gate.EVIDENCE:
        reject(gate.review,example|{name:example[name]+b'changed'})
    for key in test_contract.keys()-{'fixture'}:
        reject(gate.review,example|{gate.CARBON:a.encode(test_contract|{key:'wrong'})})
    print('PASS signatures O/SP/F, archive replay hashes, read-only paths, real grid, fail-closed receipt and review tests')


def scheduler_tests():
    from unittest.mock import patch
    with patch.object(chain,'EXCLUDE',('example11','example21')), patch.object(chain,'PARTITION','example'):
        scheduler_fixture()

def scheduler_fixture():
    nodes = '\n'.join(f'example{i}|idle|32|65536|up' for i in range(1,81))
    nodes += '\nexample82|idle|32|65536|up\nexample82|idle|32|65536|up\nexample83|idle*|32|65536|up'
    names = chain.idle_nodes(nodes)
    assert len(names)==79 and not names.intersection(chain.EXCLUDE)
    assert chain.capacity(names,79)==79 and chain.capacity(names,3)==3 and chain.capacity({'example1'},79)==1
    reject(chain.capacity,names,80)
    for value in ['','example11|idle|32|65536|up','example21|idle|32|65536|up',
                  'example1|mix|32|65536|up','example1|idle|32|64000|up','example1|idle|32|65536|down']:
        reject(chain.idle_nodes,value)
    seen = []
    def record(name,cmd):
        seen.append(cmd)
        return str(5000+len(seen))+';local'
    with redirect_stdout(io.StringIO()) as log:
        chain.commands(79,True,record)
        assert not seen and '--array=0-191%79' in log.getvalue()
        ids = chain.commands(79,False,record)
        assert list(ids)==['check','smoke1','smoke32','compare','prepare','compute','merge','summary','export']
        assert seen[3][-2:]==['5002','5003'] and seen[4][-3:]==['prepare','formal',chain.RUN_CONFIRMATION]
        for i,cmd in enumerate(seen):
            assert '--exclude=example11,example21' in cmd and '--partition=example' in cmd
            if i:
                assert '--dependency=afterok:'+str(5000+i) in cmd
        assert set('--array=0-191%79 --ntasks=32 --ntasks-per-node=32 --cpus-per-task=1 --threads-per-core=1 --mem=64G'.split())<=set(seen[5])
        assert '--array=0-95%8' in seen[6]
        failure = []
        def stop(name,cmd):
            failure.append(name)
            return 'bad' if name=='prepare' else str(len(failure))
        reject(chain.commands,79,False,stop)
        assert failure[-1]=='prepare' and len(failure)==5
    print('PASS scheduler mock: 79 idle, 0 idle, exclusions, cap, dry run, 9 jobs, dependency IDs, submission error')


MAC = """
from argparse import Namespace
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/'code'))
import stage
import os
os.environ['PAPER_E_SIM_ROOT']=str(stage.S)
stage.sources(create=True)
stage.sources()
stage.verify(stage.SMOKE/'reference/SHA256SUMS.txt',stage.SMOKE/'reference')
sys.path[:0] = [str(stage.S/'code'),str(stage.SMOKE)]
import engine as e
import run, summarize, core, replay, cluster, formal_gate
assert e.R==stage.S and Path(sys.prefix).resolve()==stage.WORK/'.venv'
assert e.signature()['protocol']==formal_gate.a.PROTOCOL
assert summarize.real_ok()
run.guard(Namespace(mode='smoke',authorize=None,probe=False))
try:
    run.guard(Namespace(mode='formal',authorize='APPROVED-PAPER-E-FORMAL',probe=False))
except ValueError as exc:
    assert 'wrong deployment or module' in str(exc),exc
else:
    raise AssertionError('wrong deployment passed guard')
assert len(replay.cases())==8
assert e.REPS['formal']==200 and e.design(('formal',1,0))==(100,False)
assert core.WIDTH==32 and core.SHARDS['formal']==192 and core.MERGERS['formal']==96
all_blocks = bytearray(242400)
all_sets = bytearray(2400)
for i in range(192):
    for rank in range(32):
        for (mode,s,r),b in core.blocks('formal',i,rank):
            assert mode=='formal' and 1<=s<=12 and 0<=r<200 and -1<=b<100
            all_blocks[(12*r+s-1)*101+b+1]+=1
for i in range(96):
    for mode,s,r in core.datasets('formal',i):
        assert mode=='formal' and 1<=s<=12 and 0<=r<200
        all_sets[12*r+s-1]+=1
assert set(all_blocks)==set(all_sets)=={1}
assert not (stage.S/'pretest_run').exists()
print('PASS temporary Mac venv: stage.sources, real, prior, original run.guard -> patched confirm_bridge -> deployment rejection')
print('PASS unmodified core: exactly once for 242400 blocks and 2400 datasets, 8 smoke references verified')
"""


def packaging_tests(tmp):
    sp = tmp/'local-SP-input'
    sp.mkdir()
    for name in ('payload.sha256','source.sha256'):
        shutil.copyfile(V/name,sp/name)
    for name in gate.entries((K/'SP_required.sha256').read_bytes()):
        parent = V if name.startswith('source/') else C
        (sp/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(parent/name,sp/name)
    test_kit = tmp/'audit/formal_deploy'
    shutil.copytree(K,test_kit)
    required = builder.inventory(sp,test_kit)
    stub = {gate.DESIGN:(HERE/gate.DESIGN).read_bytes(),'audit_bridge_gate.py':(HERE/'audit_bridge_gate.py').read_bytes()}
    # Structural packaging fixture deliberately has no audit seal, no approval and no Slurm.
    root = tmp/'test-package'
    builder.assemble(sp,root,test_kit,stub,{'test_only':True},required)
    reject(builder.assemble,sp,root,test_kit,stub,{},required)
    reject(builder.assemble,sp,sp/'forbidden',test_kit,stub,{},required)
    stage.verify(root/'payload.sha256',root)
    stage.verify(root/'source.sha256',root/'source')
    for name,h in required.items():
        if name not in ('source/'+builder.SUM,'code/cluster.py'):
            assert builder.digest(root/name)==h
    assert not (root/'work').exists()
    assert (root/'source'/builder.SUM).read_bytes()==builder.summarize_patch((sp/'source'/builder.SUM).read_bytes())
    p = sp/'source'/builder.ENGINE
    p.write_bytes(p.read_bytes()+b'# tamper')
    reject(builder.inventory,sp,K)
    for script in K.glob('*.sh'):
        subprocess.run(['bash','-n',str(script)],check=True)
    for path in [*HERE.glob('*.py'),*K.glob('*.py'),*root.rglob('*.py')]:
        compile(path.read_bytes(),str(path),'exec')
    subprocess.run([sys.executable,'-B','offline/verify.py'],cwd=root,check=True,stdout=subprocess.PIPE)
    print('PASS package rebuild, no-clobber, payload/source hashes, changed input rejection, shell syntax, offline vendor checks')
    venv = root/'work/.venv'
    subprocess.run([sys.executable,'-B','-m','venv','--without-pip',str(venv)],check=True)
    site = 'lib/python3.12/site-packages'
    (venv/site/'mac-fixture.pth').write_text(str(Path(sys.prefix)/site)+'\n')
    subprocess.run([str(venv/'bin/python3'),'-B','-c',MAC],cwd=root,check=True)
    src = (root/'source'/builder.ENGINE).read_bytes()
    work = (root/'work'/builder.ENGINE).read_bytes()
    assert src==work


if __name__=='__main__':
    if sys.argv[1:]==['--scheduler-only']:
        scheduler_tests()
        sys.exit(0)
    assert not sys.argv[1:] and Path.cwd()==HERE and sys.version_info[:2]==(3,12)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        audit_tests(tmp)
        scheduler_tests()
        packaging_tests(tmp)
    print('PASS local tests. No production seal, deployment, remote access or job submission.')
