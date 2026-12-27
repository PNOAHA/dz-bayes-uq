"""Portable, no-sampling entry point. Verify and rebuild this release with python -B."""
from pathlib import Path
from stat import S_IWUSR
import csv,gzip,hashlib,os,sys,shutil,subprocess
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
S2='stage2_figures_tables_20261226'
S1='stage1_freeze_20261226'
R='remaining_compute_20261226'
if not __debug__: raise RuntimeError('Assertions required')
def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def verify():
    """Accept the standalone release and the same files in the v1 repository."""
    root=ROOT.parent
    checksum=root/'SHA256SUMS_zenodo_v6.txt'
    assert not checksum.is_symlink() and checksum.is_file(),checksum
    entries={}
    for line in checksum.read_text(encoding='utf-8').splitlines():
        digest,rel=line.split('  ',1)
        path=root/rel
        assert rel not in entries and path.resolve().is_relative_to(root),rel
        assert path.is_file() and not path.is_symlink() and path!=checksum,rel
        assert h(path)==digest,rel
        entries[rel]=digest
    paths=list(ROOT.rglob('*'))
    assert all(not p.is_symlink() and (p.is_dir() or p.is_file()) for p in paths)
    files={p.relative_to(root).as_posix() for p in paths if p.is_file()}
    expected={rel for rel in entries if rel.startswith(ROOT.name+'/')}
    assert files==expected,files^expected
    assert {'README.md','LICENSE','LICENSE_DATA.md','MANIFEST.md','CITATION.cff','.zenodo.json'} <= entries.keys()
    print('Verified release files:',len(entries))

def rows(n):
    f,=(ROOT/S2).glob('tables_*/Table'+n+'_*.csv')
    with f.open(encoding='utf-8',newline='') as fp:return list(csv.DictReader(fp))
def summary():
    t1,dirichlet,sim=map(rows,['1','S2','3'])
    assert (len(t1),len(dirichlet),len(sim))==(15,45,36)
    for r in t1:
        for k in ['S1','S2','S3']:
            sd=float(r[k+'_scan_sd_new'])
            assert r[k+'_grade_new']==('hard' if sd<.03 else 'very soft' if sd>.10 else 'soft')
    assert sum(r['S3_grade_new']=='hard' for r in t1)==6
    print('Hard S3: 6/15')
    for alpha,k in [('0.5','S1'),('2.0','S2')]:
        flips=[(r['sample'],j) for r in dirichlet if r['alpha']==alpha for j in ['S1','S2','S3'] if r[j+'_flip']=='1']
        assert flips==[('SL0929',k)]
        print('alpha',alpha,'44/45 retained, change',flips)
    for g in ['G0','G1']:
        vals=[float(r['pooled_coverage']) for r in sim if r['spectrum']==g]
        assert len(vals)==18
        print(g,'pooled range',min(vals),max(vals))
    with (ROOT/'sim_validation/formal_results_20261226/summary/intervals.csv').open() as stream:
        pts=[p for p in csv.DictReader(stream) if p['keep']=='all']
    assert len(pts)==7200
    for r in sim:
        ps=[p for p in pts if (p['scenario'],p['k'])==(r['scenario'],r['k'])]
        hard=[p for p in ps if float(p['sd'])<.03]
        bad=[p for p in hard if abs(float(p['error']))>.05]
        assert len(ps)==200 and len(hard)==int(r['hard']) and len(bad)==int(r['false_hard'])
        assert sum(int(p['pooled_hit']) for p in ps)==int(r['pooled_hits'])
        if r['scenario'] in ('6','10') and r['k']=='3':
            assert all(float(p['pooled_lo'])>float(p['truth']) and float(p['error'])>.05 for p in bad)
            print('G1',r['n'],'grains, hard S3 errors',len(bad),'/',len(hard),f'({len(bad)/len(hard):.2%})')
    print('36/36 table cells verified against interval summaries')
def smoke():
    sys.path[:0]=[str(ROOT/'prod_sampler/code'),str(ROOT/R/'code'),str(ROOT/'sim_validation/bridge_audit_20261226')]
    os.environ['PAPER_E_SAMPLE_DATA']=str(ROOT/R/'deploy/data')
    import core_sampler as c
    import model,diagnostics,audit_bridge_gate
    import numpy as np
    assert len(c.list_required_data_files())==19
    samples=c.load_Cluster_Samples()
    assert len(samples)==15 and sum(len(v[1]) for v in samples.values())==1091
    for k,item in samples.items():
        ages=c.get_sample_ages(item,-1)
        assert np.array_equal(ages,item[1])
        m=model.Model(ages,0,0)
        logp=m.eval(np.zeros((1,8)))
        assert np.isfinite(logp).all()
        assert np.array_equal(c.get_sample_ages(item,0),c.get_sample_ages(item,0))
    audit_bridge_gate.negative_tests()
    print('15 model evaluations, deterministic resampling and bridge unit tests passed')
def build(out,draw,cache):
    out=out.resolve()
    if cache and not cache.is_dir():
        raise FileNotFoundError('See fig1/README.md for the six external map files')
    assert not out.is_relative_to(ROOT.parent) and not out.exists(),'choose a fresh output outside the bundle'
    out.mkdir(parents=True)
    # Regenerate in a fresh tree. No writes to the sources or the historical project.
    for sub in (S1,S2,R,'sim_validation','table1_compare_20261225'):
        shutil.copytree(ROOT/sub,out/sub,ignore=shutil.ignore_patterns('tables_main','tables_supp'))
    shutil.copyfile(ROOT/'COPY_SOURCES.tsv',out/'COPY_SOURCES.tsv')
    # copytree preserves read-only archive modes. Only the fresh build tree needs writes.
    for path in (out, *out.rglob('*')):
        mode = path.stat().st_mode
        if not mode & S_IWUSR:
            path.chmod(mode | S_IWUSR)
    st=out/S2
    for n in ['work','captions','tables_main','tables_supp','figures_main','figures_supp']:(st/n).mkdir()
    ledger=out/S1/'numbers_ledger_v1.json'
    ledger.write_bytes(gzip.decompress(ledger.with_suffix('.json.gz').read_bytes()))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(out),TMP=str(out),TEMP=str(out),XDG_CACHE_HOME=str(out/'cache'),MPLCONFIGDIR=str(out/'mpl'))
    for key in ('PYTHONPATH','CHECK_STAGE2','CHECK_EXTERNAL_PARQUET'):env.pop(key,None)
    def run(s):subprocess.run([sys.executable,'-B',str(st/'code'/s)],env=env,cwd=st,check=True)
    subprocess.run([sys.executable,'-B',str(ROOT/'sim_validation/rebuild_formal.py'),
                    '--output',str(out/'formal_summary')],env=env,cwd=out,check=True)
    run('verify_stage2_numbers.py')
    run('build_tables.py')
    refs=sorted((ROOT/S2).glob('tables_*/*.csv'))
    assert len(refs)==11 and len(list(st.glob('tables_*/*.csv')))==11
    for p in refs:assert p.read_bytes()==(st/p.relative_to(ROOT/S2)).read_bytes(),p
    print('Rebuilt and byte-matched all 11 CSVs')
    if draw:
        run('build_captions.py')
        run('plot_main_figs.py')
        run('plot_supp_figs.py')
        run('audit_outputs.py')
        def render(script,*args):
            subprocess.run([sys.executable,'-B',str(ROOT/script),*map(str,args)],env=env,cwd=out,check=True)
        render('figures_3d/render.py','--plot-data',st/'work/figure_data','--output',out/'views')
        if cache:
            render('fig1/prepare.py')
            render('fig1/render_fig1.py','--cache-dir',cache.resolve(),'--output-dir',out/'map')
        else:
            print('Figure 1 skipped. Supply --map-cache with six verified map files to rebuild it.')
        for name,folders in [('figures_rendered',[st/'figures_main',out/'views',out/'map']),
                             ('figures_supp',[st/'figures_supp'])]:
            target=out/name
            target.mkdir()
            for ref in sorted((ROOT/name).iterdir()):
                if not cache and ref.name.startswith('Fig1_'):continue
                source,=[d/ref.name for d in folders if (d/ref.name).is_file()]
                shutil.copyfile(source,target/ref.name)
                print('byte match' if h(source)==h(ref) else 'render differs',ref.name)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke',action='store_true',help='check observed data, likelihoods, resampling and pilot rules')
    p.add_argument('--tables',type=Path,metavar='OUT',help='check simulation summaries and regenerate 11 CSVs in a new external folder')
    p.add_argument('--figures',action='store_true',help='also rebuild 2D, 3D and supplementary figures, requires --tables')
    p.add_argument('--map-cache',type=Path,metavar='DIR',help='include Fig. 1 using the six cached files listed in fig1/data/sources.json')
    a=p.parse_args()
    if a.figures and not a.tables:p.error('--tables OUT is required for --figures')
    if a.map_cache and not a.figures:p.error('--map-cache requires --figures')
    verify()
    summary()
    if a.smoke:smoke()
    if a.tables:build(a.tables,a.figures,a.map_cache)
