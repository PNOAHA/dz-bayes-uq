from pathlib import Path
import csv, hashlib, json, datetime as dt, sys, os
R=Path(__file__).resolve().parents[1]
C=R.parent/'convergence_pilot'
D=Path(os.environ.get('PAPER_E_SAMPLE_DATA', R.parent/'remaining_compute_20261226/deploy/data')).resolve()
FO='R31370-S12652'
HEAVY={FO:[2,4,7,9],'R31354-S12518':[6,7],'R31370-S12654':[6,7],
       '05FW007':[1,12,21],'05FW008':[4,6]}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify():
    for line in (R/'registration/preregistered.sha256').read_text().splitlines():
        h,f=line.split('  ')
        if sha(R/f)!=h:raise RuntimeError(f)
def selection():
    verify()
    with (R/'cells.csv').open() as f:
        return [(s,int(b),int(i),int(j),int(c)) for s,b,i,j,c in list(csv.reader(f))[1:]]
if __name__=='__main__':
    with (C/'results/cross_cells.csv').open() as f:
        pilot={(a['sample'],int(a['cell'])):(int(a['b']),round(float(a['u'])*50),round(float(a['v'])*25)) for a in csv.DictReader(f)}
    cells=[]
    for s in sorted({s for s,k in pilot}):
        for k in HEAVY.get(s,[12 if s=='R31370-S12650' else 7]):
            cells.append((s,*pilot[s,k],k))
        new=[(13,-4,-4),(13,3,2),(53,-2,4),(91,4,-1)]
        if s in HEAVY:new+=[(13,-5,2),(53,0,-3),(53,-4,-5),(91,-3,-2),(91,2,3),(34,1,-4),(34,-5,-3),(77,-4,3)]
        assert all((s,b,i,j) not in [(ss,*val) for (ss,k),val in pilot.items()] for b,i,j in new)
        cells.extend((s,*x,-1) for x in new)
    with (R/'cells.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['sample','b','i','j','pilot_cell']);w.writerows(cells)
    print(len(cells),sum(x[-1]<0 for x in cells))
