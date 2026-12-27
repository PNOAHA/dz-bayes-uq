"""Verify source bytes and bind the configured deployment workspace."""
import hashlib
import json
import os
from pathlib import Path
import platform
import pwd
import sys

BASE = Path(__file__).resolve().parents[1]
WORK = BASE/'work'
S = WORK/'sim_validation'
SOURCE = BASE/'source'
SMOKE = BASE/'smoke_cluster'
ENGINE = 'sim_validation/code/engine.py'
CRITERIA = '3708d0b6c34f11f62974137dafbeb2c5dc0c2418ddeeedd09fc2c28e60ca3119'

def require(ok, why):
    if not ok:
        raise RuntimeError(str(why))

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def filelist(path):
    for line in path.read_text().splitlines():
        h,rel=line.split('  ',1)
        require(not Path(rel).is_absolute() and '..' not in Path(rel).parts,rel)
        yield h,Path(rel)

def verify(path,root):
    count=0
    for h,rel in filelist(path):
        p=root/rel
        require(p.resolve()==p and digest(p)==h,p)
        count+=1
    require(count>0,path)

def relocate(content, target):
    # The sanitized engine uses an explicit workspace guard. Keep code bytes unchanged.
    require(target.is_absolute() and target.name=='sim_validation' and target.resolve()==target,
            'expected physical simulation directory')
    require(content.splitlines().count(b"if str(R)!=os.environ.get('PAPER_E_SIM_ROOT'):")==1,
            'expected exact workspace guard')
    return content

def environment():
    require(os.getenv('PAPER_E_CLUSTER_ENABLE')=='1','cluster actions disabled')
    require(sys.platform=='linux' and platform.machine()=='x86_64','Linux x86_64 required')
    require(os.getuid()==os.geteuid()!=0 and pwd.getpwuid(os.getuid()).pw_name==os.getenv('PAPER_E_CLUSTER_USER'),
            'configured non-root account required')
    require(Path.cwd()==BASE and WORK.resolve()==WORK and S.resolve()==S,'physical package directory required')
    require(Path(sys.prefix).resolve()==WORK/'.venv' and platform.python_version()=='3.12.16','venv mismatch')
    require(not sys.flags.optimize and sys.dont_write_bytecode,'use python -B without -O')

def sources(create=False):
    for h,rel in filelist(BASE/'source.sha256'):
        p=SOURCE/rel
        q=WORK/rel
        require(p==p.resolve() and q==q.resolve() and digest(p)==h,p)
        raw=p.read_bytes()
        data=relocate(raw,S) if str(rel)==ENGINE else raw
        if create:
            q.parent.mkdir(parents=True,exist_ok=True)
            with q.open('xb') as stream:
                stream.write(data)
            if str(rel)==ENGINE:
                (WORK/'engine.diff').touch(exist_ok=False)
        require(q.read_bytes()==data, q)

def load(create=False):
    environment()
    sources(create)
    require(digest(SMOKE/'criteria.md')==CRITERIA,'changed smoke criteria')
    verify(SMOKE/'criteria_sha256.txt',SMOKE)
    sys.path[:0]=[str(S/'code'),str(SMOKE)]
    require(os.environ.setdefault('PAPER_E_SIM_ROOT',str(S))==str(S),'conflicting simulation root')
    import engine as e
    import run
    import summarize
    from argparse import Namespace
    require(e.R==S and Path(e.__file__)==WORK/ENGINE,'engine path')
    require(all(Path(x.__file__)==S/'code'/(x.__name__+'.py') for x in [run,summarize]),'module path')
    sig=e.signature()
    require([sig[k] for k in ('machine','python','numpy','scipy','arrow')]==
            ['x86_64','3.12.16','2.5.5','1.18.1','27.0.0'],'platform or version')
    require(e.env.pa.cpu_count()==e.env.pa.io_thread_count()==1 and 'torch' not in sys.modules,'dependencies')
    run.guard(Namespace(mode='smoke',authorize=None,probe=False))
    require(summarize.real_ok(),'real grid check')
    provenance={'signature':sig,'signature_sha256':e.sha(e.encode(sig)),'root':str(S),
                'original_engine':digest(SOURCE/ENGINE), 'criteria':CRITERIA,
                'payload':digest(BASE/'payload.sha256')}
    p=e.safe(S/'deployment.json')
    if create:
        e.atomic(p,e.encode(provenance))
    require(json.loads(p.read_bytes())==provenance,'changed installation')
    return e,run,summarize,provenance

if __name__=='__main__':
    require(sys.argv[1:] in (['create'],['check']),'use create or check')
    e,run,summarize,info=load(sys.argv[1]=='create')
    verify(SMOKE/'reference/SHA256SUMS.txt',SMOKE/'reference')
    print(json.dumps(info,indent=2))
    print(platform.platform(),platform.libc_ver())
    e.np.show_config()
    e.scipy.show_config()
