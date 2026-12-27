"""Build one clean package from selected, hash-checked SP payload files. No writes before approval."""
import difflib
import hashlib
from pathlib import Path
import sys
import os
import shutil
import platform
import pwd

KIT = Path(__file__).resolve().parent
sys.path.insert(0,str(KIT.parent))
import audit_bridge_gate as a
import formal_gate as gate
from audit_bridge_gate import A, F, SP, read, sha, check, decode, encode

ENGINE = 'sim_validation/code/engine.py'
SUM = 'sim_validation/code/summarize.py'
NEW_CONFIRM = '''def confirm_bridge():
    """Paper E formal v1. Require the reviewed, independent paired checkpoint audit."""
    from formal_gate import verify
    return verify()

'''


def summarize_patch(raw):
    check(sha(raw)==a.SUMMARIZE,'summarize.py drift')
    start = raw.index(b'def confirm_bridge():')
    stop = raw.index(b'def flatten(',start)
    return raw[:start]+NEW_CONFIRM.encode()+raw[stop:]


def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:
        f.write(data)


def diff(before,after,name):
    return ''.join(difflib.unified_diff(before.decode().splitlines(True),after.decode().splitlines(True),
                   'SP/'+name,'formal/'+name)).encode()


def digest(p):
    check(p.resolve(strict=True)==p and p.is_file(),p)
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checksum(root):
    return ''.join(f'{digest(p)}  {p.relative_to(root)}\n'
                   for p in sorted(root.rglob('*')) if p.is_file()).encode()


def inventory(sp,kit):
    required = gate.entries(read(kit/'SP_required.sha256'))
    source = gate.entries(read(sp/'source.sha256'))
    payload = gate.entries(read(sp/'payload.sha256'))
    check({k[7:]:v for k,v in required.items() if k.startswith('source/')}==source,'SP source inventory')
    check(payload['source.sha256']==digest(sp/'source.sha256'),'SP source manifest')
    for name,h in required.items():
        check(payload[name]==h==digest(sp/name),'SP package changed: '+name)
    return required


def assemble(sp,root,kit,evidence,proof,required):
    # Never resolve a symlink inside either archive as a copy destination.
    check(root.is_absolute() and root.resolve()==root and not os.path.lexists(root),'fresh physical target required')
    check(all(not root.is_relative_to(p) for p in (sp,a.O,a.SP,kit.parent)),'protected target')
    root.mkdir(mode=0o700)
    for name,h in required.items():
        if name in ('code/cluster.py','source/'+SUM):
            continue
        q = root/name
        q.parent.mkdir(parents=True,exist_ok=True)
        with (sp/name).open('rb') as src,q.open('xb') as dest:
            shutil.copyfileobj(src,dest)
        check(digest(q)==h,q)
    for name,target in [('formal_cluster.py','code/cluster.py'),('formal_gate.py','code/formal_gate.py'),
                        ('submit_chain.py','code/submit_chain.py'),('job.sh','slurm/job.sh'),
                        ('submit_formal_chain.sh','submit_formal_chain.sh')]:
        write(root/target,read(kit/name))
    write(root/'code/audit_bridge_gate.py',evidence['audit_bridge_gate.py'])
    original = read(sp/'source'/SUM)
    new = summarize_patch(original)
    write(root/'source'/SUM,new)
    prov = root/'provenance'
    write(prov/'summarize.diff',diff(original,new,'source/'+SUM))
    write(prov/'cluster.diff',diff(read(sp/'code/cluster.py'),read(root/'code/cluster.py'),'code/cluster.py'))
    write(prov/'authorization.json',encode(proof))
    for name,content in evidence.items():
        write(prov/name,content)
    for name in ['payload.sha256','source.sha256']:
        write(prov/('SP_'+name),read(sp/name))
    for name in gate.entries(evidence[gate.DESIGN]):
        if name.startswith('formal_deploy/'):
            write(prov/name,read(kit.parent/name))
    for name in ('slurm/job.sh','submit_formal_chain.sh','offline/install.sh'):
        (root/name).chmod(0o700)
    write(root/'source.sha256',checksum(root/'source'))
    write(root/'payload.sha256',checksum(root))


def main():
    check(len(sys.argv)==1 and sys.dont_write_bytecode and not sys.flags.optimize,'use -B, no arguments')
    check(KIT==A/'formal_deploy' and Path.cwd()==A and platform.system()=='Linux'
          and platform.machine()=='x86_64' and os.getuid()==os.geteuid()!=0
          and os.getenv('PAPER_E_CLUSTER_ENABLE')=='1' and os.getenv('PAPER_E_DEPLOY_ROOT')
          and pwd.getpwuid(os.getuid()).pw_name==os.getenv('PAPER_E_CLUSTER_USER'),
          'physical audit directory and configured non-root Linux account required')
    check(Path(sys.prefix).resolve()==SP/'work/.venv' and platform.python_version()=='3.12.16','SP Python')
    proof,evidence = gate.external()
    for name,h in gate.entries(evidence[gate.DESIGN]).items():
        check(digest(A/name)==h,'unreviewed change: '+name)
    required = inventory(SP,KIT)
    dep = decode(read(SP/'work/sim_validation/deployment.json'))
    check(dep['payload']==digest(SP/'payload.sha256') and dep['signature_sha256']==a.SPEEDUP_SIG
          and sha(encode(dep['signature']))==a.SPEEDUP_SIG,'SP deployment identity')
    assemble(SP,F,KIT,evidence,proof,required)
    print('Assembled',F,'payload SHA-256',digest(F/'payload.sha256'))


if __name__=='__main__':
    main()
