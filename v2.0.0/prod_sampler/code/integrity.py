"""Read-only verification. Git internals are not part of the provided project snapshot."""
from pathlib import Path
import hashlib,csv,datetime as dt
R=Path(__file__).resolve().parents[1];P=R.parent;Q=P/'external/dz-bayes-uq'
rows=[];stat=[];details=[]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def files(root):
    return {p.relative_to(root) for p in root.rglob('*') if '.git' not in p.relative_to(root).parts and p.is_file()}
for tag,base,listing,tree in [('inputs',P/'external/review',P/'external/review/SHA256SUMS_inputs.txt',False),
        ('prior_code',P/'code',R/'prior_code_sha256_before.txt',True),
        ('pilot_dir',P/'convergence_pilot',R/'pilot_dir_sha256_before.txt',True),
        ('pilot_files',P,R/'pilot_files_sha256_before.txt',False),
        ('dzbayes',Q,R/'dzbayes_sha256_before.txt',True),('source_lists',R,R/'logs/source_lists.sha256',False),
        ('frozen',R,R/'registration/preregistered.sha256',False),('frozen_v2',R,R/'registration/preregistered_v2.sha256',False)]:
    expected=set();ok=0;L=listing.read_text().splitlines()
    for line in L:
        h,name=line.split('  ',1);p=base/name
        expected.add(Path(name))
        if 'Library/CloudStorage' in str(p):raise PermissionError()
        got=digest(p) if p.is_file() else 'missing'
        status='OK' if got==h else 'FAILED'
        rows.append([tag,name,h,got,status])
        ok+=got==h
        if tag=='inputs':details.append(f'{name}: {status}\n')
    additions=files(base)-expected if tree else set()
    for p in additions:rows.append([tag,str(p),'',digest(base/p),'ADDED'])
    stat.append([tag,len(L),ok,len(additions),dt.datetime.now().astimezone().isoformat()])
with (R/'logs/inputs_after.txt').open('x') as f:f.writelines(details)
same=(R/'logs/inputs_after.txt').read_bytes()==(R/'inputs_check_before.txt').read_bytes()
stat.append(['input_check_byte_equal',1,int(same),0,dt.datetime.now().astimezone().isoformat()])
for name,header,body in [('integrity',['scope','count','ok','added','time'],stat),('integrity_files',['scope','file','expected','actual','status'],rows)]:
    with (R/'results'/f'{name}.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(body)
print(stat)
