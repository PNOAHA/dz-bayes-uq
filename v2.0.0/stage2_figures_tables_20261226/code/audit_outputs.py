"""Rebuild the source views in comparison mode. Inspect disk payloads independently."""
from core import *
import csv,subprocess
from PIL import Image,ImageStat
import build_tables,build_captions,plot_main_figs,plot_supp_figs
import check_sources
def output(*args):return subprocess.check_output(args,text=True)
def csvrows(path):
    with path.open(newline='') as fh:
        records=csv.reader(fh)
        header=next(records)
        assert len(set(header))==len(header),path
        count=0
        for r in records:
            assert len(r)==len(header),(path,len(r))
            count+=1
        assert count,path
        return count
def io_check():
    os.environ['CHECK_STAGE2']='1'
    for mod in [build_tables,build_captions,plot_main_figs,plot_supp_figs]:mod.build()
    assert set(exported)=={p.stem for p in DATA.glob('*.csv')}
    for k,n in exported.items():assert csvrows(DATA/(k+'.csv'))==n
    captions=(ROOT/'captions/analysis_notes.md').read_text()
    ncap=len(re.findall('^### ',captions,re.M))
    assert ncap==19
    for t in [riskline,range3(target.coverage),range3(main[main.spectrum=='G0'].coverage),val('PaperA.doi'),f"{val('Fig7.inside')}/{val('Fig7.n')}"]:assert t in captions,t
    forbidden=re.compile(r'GPU-accelerated|credibility|all within error bars|bound method|dtype:|\bNaN\b|[{}]',re.I)
    assert not forbidden.search(captions)
    tables={}
    for p in sorted(ROOT.glob('tables_*/*.md')):
        t=p.read_text()
        assert not forbidden.search(t),p
        width=None
        for line in t.splitlines():
            if not line.startswith('|'):width=None;continue
            if width is None:width=line.count('|')
            assert line.count('|')==width,(p,line)
        tables[p.stem]=csvrows(p.with_suffix('.csv'))
    assert len(tables)==11
    panels={}
    for pdf in sorted(ROOT.glob('figures_*/*.pdf')):
        stem=pdf.stem
        pages=int(re.search(r'Pages:\s+(\d+)',output('pdfinfo',pdf))[1])
        assert pages==(3 if stem.startswith('FigS2_') else 1)
        assert len(output('pdfimages','-list',pdf).strip().splitlines())==2,pdf
        fonts=output('pdffonts',pdf).strip().splitlines()[2:]
        assert fonts and all(re.search(r'\byes\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+$',f) for f in fonts),pdf
        text=output('pdftotext','-layout',pdf,'-')
        assert not forbidden.search(text),stem
        if stem.startswith(('Fig6_','Graphical_')):
            for r in target.itertuples():assert pct(r.conditional) in text
        png=pdf.with_suffix('.png')
        dpi=300 if stem.startswith('FigS') else 450
        items=[]
        for p in ([png] if pages==1 else [png]+[W/f'{stem}_p{i}.png' for i in range(1,pages+1)]):
            im=Image.open(p)
            info=json.loads((QC/f'{p.stem}.json').read_bytes())
            assert im.size==(info['width'],info['height']) and info['margin']>0
            assert all(round(v)==dpi for v in im.info['dpi']) and ImageStat.Stat(im.convert('L')).stddev[0]>5
            assert not info.get('overlaps')
            items.append(info)
        panels[stem]=dict(dpi=dpi,pages=pages,checks=items)
    assert len(panels)==8
    return dict(captions=ncap,tables=tables,figure_data=exported,figures=panels)
def coordinate_check():
    def load(k):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message="The 'float_precision' argument is deprecated.*")
            return pd.read_csv(DATA/f'{k}.csv',float_precision='round_trip')
    checked=0
    def check(key,x):
        nonlocal checked
        assert val(key)==x,(key,x,val(key))
        checked+=1
    for s in ['Fig5_ppc_curves','FigS2_all_samples_ppc_ecdf']:
        for t in load(s).itertuples():
            prefix=f"Curve.{t.sample}.{t.model}.{str(float(t.age_Ma)).replace('.','p')}."
            for k in ['age_Ma','ecdf_obs','cdf_pred_mean','ecdf_sim95_lo','ecdf_sim95_hi']:check(prefix+k,getattr(t,k))
    for t in load('Fig6_sim_coverage_false_hard').itertuples():
        for k in ['sd','error','grade','pooled_hit']:check(f'Point.{t.scenario}.{t.rep}.{t.k}.{t.keep}.{k}',getattr(t,k))
    for s in ['Fig6_coverage_width','FigS5_full_vs_passing_sim_coverage_risk']:
        for t in load(s).itertuples():
            for k in ['coverage','mean_width','wilson_lo','wilson_hi']:
                check(f'Cov.{t.scenario}.{t.k}.{t.keep}.{t.method}.{k}',getattr(t,k))
    for t in load('Fig7_nmf_vs_bayes_unified').itertuples():
        check(f'Fig7Source.{t.sample}.{t.em}.nmf',t.nmf_archive)
        check(f'T1.{t.sample}.{t.em}.mean_new',t.new_mean)
        check(f'T1.{t.sample}.{t.em}.scan_sd_new',t.new_scan_sd)
        check(f'Fig6.{t.sample}.{t.em}.inside_new_sd',t.inside_new_sd)
    for s in ['Fig2_weights_uncertainty','Graphical_Abstract']:
        for t in load(s).itertuples():
            for key in ['mean_new','scan_sd_new','grade_new']:check(f'T1.{t.sample}.{t.weight}.{key}',getattr(t,key))
            for key in ['mean','q05','q95']:check(f'Central.{t.sample}.{t.weight}.{key}',getattr(t,'central_'+key))
    for t in load('Fig3_variance_decomposition').itertuples():
        for k in ['within','bootstrap','prior','prior_between','prior_total']:check(f'Var.{t.sample}.{k}',getattr(t,k))
    for t in load('Fig4_ablation').itertuples():
        for k in ['between_var_reduction_frac','between_var_reduction_ci95']:check(f'Lock.{t.sample}.{t.arm}.{k}',getattr(t,k))
    for t in load('Fig4_scaling').itertuples():
        for k in ['free_bayes_8d_between_sd_d','fixed_bayes_2d_between_sd_d','em_between_sd_d','fixed_quad2d_between_sd_d']:check(f'Scale.{t.sample}.{t.m_zircons}.{k}',getattr(t,k))
    for t in load('Fig4_shape_updates').itertuples():
        for k in axes:
            for prop in ['mu','sig']:check(f'Shape.{t.sample}.new.{prop}_{k}',getattr(t,prop+'_'+k))
    for t in load('Fig1_study_area_samples').itertuples():
        for k in ['lon','lat','n']:check(f'Geo.{t.sample}.{k}',getattr(t,k))
    for t in load('FigS1_sampler_comparison_soft_axis').itertuples():
        for pair in pairs:
            for k in ['wasserstein1_d','signed_dd']:check(f'Seed.{t.cond_id}.{t.seed_idx}.{pair}_{k}',getattr(t,pair+'_'+k))
    for t in load('FigS3_independent_shift_response_surface').itertuples():
        prefix=f'Surface.{t.sample}.{str(t.u1_shift).replace(".","p")}.{str(t.u2_shift).replace(".","p")}.'
        for k in ['prior_gap_Ma','boot100_w_S1_mean','boot100_w_S2_mean']:check(prefix+k,getattr(t,k))
    for t in load('FigS4_long_chain_convergence_ladder').itertuples():
        for k in ['max_4run_w_range','max_split_rhat','runs_gate_unmet','psq_le_0p003_status']:check(f'Ladder.{t.cell_id}.{t.ladder_steps}.{k}',getattr(t,k))
    return checked
def run():
    result=io_check()
    if os.getenv('CHECK_EXTERNAL_PARQUET')=='1':result['extra_checks']=check_sources.run()
    result['direct_export_fields']=coordinate_check()
    result['mismatches']=0
    dest=W/'output_audit.json'
    dest.write_text(json.dumps(result,indent=2)+'\n')
    files=sorted([p for sub in ['figures_main','figures_supp','tables_main','tables_supp','captions','code','work/figure_data'] for p in (ROOT/sub).iterdir() if p.is_file() and p.suffix in {'.csv','.py','.pdf','.png','.md'}]+[W/'numeric_audit.json',dest])
    (W/'SHA256SUMS_stage2.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT)}\n' for p in files))
    print('Output audit',len(files),'hashed files,',result['direct_export_fields'],'direct checks, zero mismatches')
if __name__=='__main__':run()

