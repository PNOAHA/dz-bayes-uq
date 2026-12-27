from pathlib import Path
import hashlib
R=Path(__file__).resolve().parents[1]
dest=R/'SHA256SUMS_prod_sampler.txt'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
excluded={dest,R/'logs_astra_prod_run.log',R/'astra_prod_last_message.txt',R/'astra_prod_exit.txt'}
files=sorted(p for p in R.rglob('*') if p.is_file() and p not in excluded)
with dest.open('x') as f:
    for p in files:f.write(digest(p)+'  '+str(p.relative_to(R))+'\n')
print(len(files),digest(dest))
