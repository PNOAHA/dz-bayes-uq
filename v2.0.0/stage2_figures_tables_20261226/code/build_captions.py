"""Data notes for tables, two-dimensional figures and supplements. Keep statistical quantities linked to the very same source views."""
from core import *
from html import unescape
def build():
    title='Grading the stability of detrital-zircon mixing weights in Bayesian provenance analysis: Jurassic–Cretaceous samples from Northeast Asia'
    n=len(samples)
    N=val('Prod.n_boot')
    grid=val('Prod.grids')
    s3count=f"{val('Grade.new.S3.hard')}/{val('Grade.new.S3.n')}"
    m=lambda s:show(f'T1.{s}.S3.mean_new')
    g=lambda s,c='n':val(f'Geo.{s}.{c}')
    count=lambda k:val('Grade.new.all.'+k)
    sl=summary('mr12_scaling_slopes')
    lk=summary('mr15','sample arm')
    frm=lambda col:' and '.join(f'{q:.2f}×' for q in sl[col])
    lock=lambda arm:' and '.join(pct(x) for x in lk[lk.arm==arm].set_index('sample').loc[sl['sample']].between_var_reduction_frac)
    prior=lambda s,c,dp=2:pct(val('Var.'+s+'.prior_'+c),dp)
    comp=' and '.join(map(str,target.n))
    truth=target.truth.min()
    g0=main[main.spectrum=='G0']
    g1=main[main.spectrum=='G1']
    grades=f'We grade unrounded s as hard for s < {hard}, soft for {hard} ≤ s ≤ {very:.2f} and very soft for s > {very:.2f}.'
    rates=f'At true S3 = {truth:g} under G1, {riskline} of hard grades had |e| > {delta} at n = {comp}, respectively.'
    misses=f'In {pct(target.false_high_miss.sum()/target.false_hard.sum(),0)} of these misgrades the estimate was too high and the entire {nom:.0%} pooled interval missed the truth on the high side.'
    top=ladder[ladder.ladder_steps==ladder.ladder_steps.max()]
    problem=top[top.cell_id.str.contains('unmet02')].iloc[0]
    psq=top.psq_le_0p003_status.value_counts()
    changes=checks[(checks.alpha=='indep')&(checks.flip==1)].iloc[0]
    passrisk=primary[(primary.keep=='passed')&(primary.k==len(axes))&primary.scenario.isin(target.scenario)].sort_values('n')
    contrast=lambda k:val('Legacy.R31370-S12652.central_Bayes_over_EM.'+k)
    mae=lambda k:val('MAE.unified.'+k+'.mae')
    pilot=read(H/'bridge_audit.csv')
    failed_names=ppc[ppc.orig_unmet>0]['sample'].tolist()
    failed=', '.join(failed_names[:-1])+' and '+failed_names[-1]
    cut=weights[weights.truncated].iloc[0]
    ci=main.verdict.value_counts()
    band=f'[{low}, {high}]'
    m3=lambda k:val('Suite.modules.mr21.by_model_gate.M3.'+k)
    deg=val('AltRule.m2_df')
    j=val('AltRule.m3_centres.1')
    ga=val('Rule.REF_MU.S3')/1000
    article=lambda k:unescape(str(val('PaperA.'+k)))
    citation=f"{article('author_last')}, {article('author_first')} ({article('year')}). {article('title')}. *{article('journal')}* **{article('volume')}**, {article('article')}. [doi:{article('doi')}](https://doi.org/{article('doi')})"
    text=f"""# {title}

Stability describes the dispersion of fit-specific posterior means under the specified endmember model and sensitivity scan. Its measure is the scan standard deviation (s). In the formal simulations, empirical coverage of the nominal {nom:.0%} pooled interval was {range3(g0.coverage)} across all {len(g0)} matched-model (G0) cells and {range3(target.coverage)} in the two jointly misspecified (G1) cells with true S3 = {truth} and n = {comp}. The full G1 range was {range3(g1.coverage)}. Each range spans cell-specific proportions.

## Figures 4, 5 and 7

### Fig. 4. Source-shape updates, grain-count scaling and parameter locking

(a) Points show central-setting posterior centres and widths averaged over {N} resamples, relative to their references. The median S2 width changed from {show('Shape.median.old.sig_S2')} to {show('Shape.median.new.sig_S2')} Myr across versions. Revised values for R31370-S12652 and 05FW007 are {show('Shape.R31370-S12652.new.sig_S2')} and {show('Shape.05FW007.new.sig_S2')} Myr, respectively. (b) Fixed-shape expectation maximization (EM), fixed-shape Bayes and free-shape Bayes use the same {int(summary('mr12_scaling_curves','sample m_zircons').n_boots_paired.iloc[0])} resamples at each grain count m. The ordinate is the between-resample SD of d = (w₁ − w₂)/√2. Crosses give a two-dimensional quadrature check. Dotted lines scale as m⁻¹ᐟ² from the full-count EM value. Slopes and {confidence} intervals refer to log SD versus log m. In the same sample order, full-count free/fixed Bayes ratios are {frm('full_n_free_over_fixed_bayes')}, and free Bayes/EM ratios are {frm('full_n_free_over_fixed_em')}. The separate principal-axis/EM ratio for R31370-S12652 changed from {contrast('old'):.2f}× to {contrast('new'):.2f}×. The near-zero historical EM denominator precludes an informative ratio for 05FW008. (c) Points and {confidence} intervals show variance reductions relative to the free fit. The horizontal scales differ. Locking μ₁ reduced variance by {lock('clamp_mu_S1')}, locking σ₂ by {lock('clamp_sig_S2')}, and locking both by {lock('clamp_mu_S1_sig_S2')}. Negative values indicate increases. The change of sign in the original-sample d under the joint lock for R31370-S12652 is consistent with competing modes (Table S3). Responses are nonadditive. Scaling applies only over the observed m ranges.

### Fig. 5. Posterior predictive checks and sensitivity to alternative source spectra

(a) Steps show observed cumulative age fractions at the plotted nodes. Dashed curves and shading show the mean predictive CDF and simultaneous {confidence} band. M0 uses Gaussian sources. M1 gives the old component two modes. M2 uses Student t sources with {deg:g} degrees of freedom. M3 adds a component J centred near {j:g} Ma to M1. The exclamation mark identifies the Kolmogorov–Smirnov (KS) exceedance for SL0932, evaluated independently of the display grid. The other rows illustrate sensitivity along the S1–S2 contrast. (b) Original-sample S3 weights, mean paired shifts from M0 and M3 weights for J are shown for all samples. Counts refer to resamples failing diagnostics. R denotes reuse of the baseline, and × flags an original fit that failed. The KS criterion placed {val('PPC.M0.ppc_in_sim95_band')}/{n} samples inside the M0 band and {val('PPC.M3.ppc_in_sim95_band')}/{n} inside the M3 band. Only {val('PPC.M3.orig_passed')}/{n} M3 original fits passed diagnostics. Predictive agreement alone cannot identify a unique source assemblage.

### Fig. 7. Supervised NMF and Bayesian estimates for the northern NCC margin

(a) The {val('Fig7.n')} comparisons use the same {val('Summary.ncc_grains')} input grains from four samples. The horizontal axis uses this study’s archived fixed-endmember Kullback–Leibler implementation of supervised nonnegative matrix factorization (NMF), related to the benchmark of Pan ({article('year')}). The vertical axis uses revised Table 1 scan means ± one scan SD. The dashed line denotes equality. (b) Enlarged view near zero. Mean absolute differences were {mae('all'):.2f} overall, {mae('S3'):.2f} for S3 and {mae('S12'):.2f} for S1 and S2 combined. Only {val('Fig7.inside')}/{val('Fig7.n')} NMF estimates fell within ±1 scan SD. All grains entered both analyses. The NMF density was normalized on a finite age grid, whereas the Bayesian likelihood used individual ages. Both methods can share bias from the reference sources. The comparison cannot establish calibration or a direct basement provenance.

## Main tables

### Table 1. Sample information, scan means and stability grades

(A) Coordinates and grain counts retain the compiled records. Numerical age tags are distinct from formation-level depositional ages. For 100821-1 and 100821-3, the compilation contains {g('100821-1')} and {g('100821-3')} rows with {g('100821-1','uid_unique')} and {g('100821-3','uid_unique')} distinct identifiers, respectively. Repeated identifiers can carry different ages. Sample keys and rows were retained pending grain-level reconciliation. (B) The upper line summarizes {grid} shape settings × {N} resamples per sample. The lower line gives the original central interval. The {count('n')} grades comprise {count('hard')} hard, {count('soft')} soft and {count('very_soft')} very soft weights. The revised S3 mean for SL0931 is {m('SL0931')}. Its earlier printed value, {val('T1.SL0931.S3.printed_mean'):.3f}, coincides with the revised mean for 100821-1 ({m('100821-1')}). R31370-S12653 retains {m('R31370-S12653')} to three decimal places across versions. Zircons near {ga:g} Ga could reflect direct basement erosion or recycling of older sedimentary rocks. Other old sources may contribute to S3. Zircon-poor carbonates and mafic rocks, sorting and differential preservation limit inference from zircon weights to sediment mass.

### Table 2. Production implementation, random streams and diagnostic accounting

(A) Resampling depends on sample identity and bootstrap index. Training and independent chain streams also depend on grid position, attempt and role. (B) Wall time, summed CPU time and worker memory maxima measure different resources. The single-core comparison reports elapsed time at the stated budgets. (C) The gate triggered {val('Prod.retried'):,} independent redos and recovered {val('Prod.recovered'):,} positions. The primary scan retained the {val('Prod.unmet')} unmet positions among {val('Prod.total'):,} final fits. Table S6 reports the passed-only sensitivity analysis.

### Table 3. Coverage and conditional misgrading in formal simulations

Each row represents one scenario and weight, with {main.planned.iloc[0]} planned replicates. Coverage and mean width are reported together for each marginal {nom:.0%} interval. Pooled {confidence} Wilson intervals lay wholly inside {band} in {ci.get('within_band',0)} cells, above it in {ci['above_band']}, below it in {ci['below_band']} and intersected a boundary in {ci['inconclusive']}. Of h hard estimates (s < {hard}), f have absolute error above {delta}. Support requires h ≥ {minh} and a one-sided {confidence} Clopper–Pearson upper limit ≤ {val('Rule.cp_le'):.2f}. For e = scan mean − truth, the conditional rate f/h is undefined at h = 0. {rates} {misses}


## Supplementary figures

### Fig. S1. Sampler differences along the S1–S2 contrast

(a) First Wasserstein distances between marginal posteriors of d = (w₁ − w₂)/√2 are shown on a logarithmic scale. Lines give the median and upper quantiles within each posterior shape. (b) Signed differences in posterior means follow the order of subtraction shown, with a symmetric logarithmic scale around zero. Conditions and seed indices recur across comparisons. Each pair contributes {len(seeds)} observations. At least one distance exceeded the descriptive guide of {delta} in {val('Summary.paired_high_seed_groups')} condition–seed pairs from {val('Summary.paired_high_conditions')} conditions. The maximum across the remaining {val('Summary.paired_other_conditions')} conditions was {val('Summary.paired_other_max'):.6f}. This guide has no role in sampler acceptance or grading.

### Fig. S2. Cumulative age distributions for every sample and source model

Rows follow Table 1 across three pages. Columns use M0–M3 as defined in Fig. 5. Each panel compares the observed empirical CDF with the predictive mean and simultaneous {confidence} band at {val('Summary.curve_grid')} age nodes. Shaded grey panels marked × indicate unmet original-fit diagnostics. The exclamation mark denotes an independent KS exceedance. These flags address different questions and may coexist. All {len(curves):,} displayed nodes retain their sample and model keys.

### Fig. S3. Independent displacement of the first two reference peaks

Each cell reports the change in the resample-mean contrast d relative to the centre of the same sample’s grid. Axes are fractional shifts in the reference centres. The dashed diagonal marks equal shifts. The outlined inward corner reduces the reference gap to {summary('mr22_response','sample u1_shift u2_shift').prior_gap_Ma.min():g} Ma. The shared symmetric logarithmic colour scale is centred on zero. Minus marks identify decreases. Original-sample estimates are excluded. Table S5 grades dispersion across each full design.

### Fig. S4. Independent chain-length checks on fixed data

Four independent runs per position were performed at each chain length of {', '.join(f'{q:,}' for q in sorted(ladder.ladder_steps.unique())[:-1])} and {ladder.ladder_steps.max():,} steps per chain. Automatic reruns were disabled. (a) Maximum across-run range of weight means. (b) Maximum split R̂ minus one. Both axes are logarithmic. Dashed lines correspond to range ≤ {val('LongRule.ladder_range_le')} and R̂ < {val('LongRule.ladder_rhat_lt')}. (c) Counts of runs failing the full diagnostic check and outcomes of independent quadrature checks. The latter require a maximum absolute difference of at most {val('LongRule.psq_le')}. At {top.ladder_steps.max():,} steps the original R31370-S12652 range was {val('Ladder.S12652_orig_c00.131072.max_4run_w_range'):.6f}. Position U02 had range {problem.max_4run_w_range:.6f} and R̂ = {problem.max_split_rhat:.6f}. Overall, {top.range_le_0p005_pass.sum()}/{len(top)} positions met the range criterion, while {top.runs_gate_unmet.sum()}/{top.n_independent_runs.sum()} runs failed the full gate. Each budget represents a separate experiment.

### Fig. S5. Sensitivity of coverage and risk to diagnostic selection

Rows pair all-fit results with results restricted to passing fits. (a) Pooled coverage with two-sided {confidence} Wilson limits. Arrows indicate limits wholly above or below {band}. Question marks indicate inconclusive results. (b) Conditional misgrading rates at δ = {delta}, with bars extending only to the one-sided {confidence} Clopper–Pearson upper limit. The risk axis is linear near zero and logarithmic at larger values. The dotted line marks {val('Rule.cp_le'):.2f}. Adjacent columns give h. Open symbols mark 0 < h < {minh}. NA denotes h = 0. In the two low-S3 G1 cells with n = {comp}, passed-only rates were {' and '.join(pct(v) for v in passrisk.conditional)}. Selection leaves the primary all-fit denominators unchanged.

## Supplementary tables

### Table S1. Resample-count sensitivity and version history

(A) For each ordered prefix, the sample SD of central-setting posterior means is divided by its counterpart over all {N} resamples. Quartiles summarize sample–weight pairs, first across all pairs and then for the specified SD subset. (B) Historical and revised scans use population SDs. Only S1 and S2 of 05FW008 change grade. The prefix comparison addresses resampling precision. Chain diagnostics are evaluated separately.

### Table S2. Sensitivity to the symmetric Dirichlet weight prior

At the central shape setting, original-sample weights and interval widths for d accompany paired shifts from the unit-concentration prior and resampling SDs. The largest absolute mean change was {val('Summary.central_dir_max'):.6f} for 05FW007. In 05FW008 the small weights track the pseudocount floor. In SL0929, S1 changes grade at α = {checks[checks.flip.eq(1)&checks.weight.eq('S1')].alpha.item()} and S2 at α = {float(checks[checks.flip.eq(1)&checks.weight.eq('S2')].alpha.item()):g}. These comparisons hold shape settings fixed. The main scan holds the weight prior fixed.

### Table S3. Cross-sampler validation, local modes and the historical GPU calculation

(A) CPU i-SIR+RW, PyTorch stretch and emcee estimates are paired by condition and seed index. Distributional distances and signed mean differences summarize the soft contrast. (B) Candidate modes are shown for every condition with a distance above {delta}. The rank-zero minus rank-two Laplace log-integral gaps were {val('Mode.C08_orig_R31370-S12652.gap'):.3f} and {val('Mode.C16_b28_R31370-S12652.gap'):.3f} nats for C08 and C16. Curvature enters once. Local approximations do not determine exact mode probabilities. (C) Historical tensor sizes bound the memory required for coexistence from below. CUDA peak memory and an independent log for the reported {val('Spec.gpu_validation_reported'):.3f} comparison remain unavailable.

### Table S4. Predictive discrepancies, attribution of J and diagnostic outcomes

Original-sample KS, Kuiper and Wasserstein discrepancies accompany source weights. Paired changes use the same resampling indices. Alternative assignments leave J separate, divide it equally or allocate it entirely to S1 or S2. M3 failed diagnostics in {m3('gate_unmet')}/{m3('total_fits')} fits, including the original fits for {failed}. M0 reuses central resamples. A satisfactory age spectrum cannot distinguish direct supply of old zircons from sedimentary recycling.

### Table S5. Coupled shape perturbations and independent centre shifts

The shape share uses between-fit variance as its denominator. Inward shifts, their interaction on d and the Monte Carlo standard error of the paired contrast are shown alongside whole-design grades. The inward corner changed S1 by {val('Shift.05FW007.inward_109Ma_dW1_mean'):+.6f} in 05FW007. Only {changes['sample']} {changes.weight} changed grade, from soft to hard (s = {changes.sd:.6f}). The two scans cover different parameter ranges and dimensions.

### Table S6. Nonpassing fits, longer runs and independent quadrature

(A) Per-sample shifts compare passing fits with the full production scan. No weight changed grade. (B) Each of the {val('Prod.unmet')} positions appears once per diagnostic block. Initial and final failure reasons can overlap. (C) At the longest budget, one-dimensional quadrature (PSQ) yielded {psq['PASS']} passes, {psq['FAIL']} failure and {psq['UNCHECKED']} unchecked positions. The maximum discrepancy for {problem.cell_id} was {problem.max_diff_vs_psq:.6f}. A run for SL0929 resample {int(top[top.cell_id.str.startswith('SL0929_unmet')].bootstrap_idx.item())} failed the chainshare criterion despite passing the quadrature comparison.

### Table S7. Complete coverage, width and paired method comparisons

(A) All {len(cov)} scenario–weight–selection–method combinations report valid denominators, hits, Monte Carlo standard errors, Wilson limits, miss directions and mean widths. (B) Differences subtract the second method from the first within the same replicate. Only common valid replicates contribute. A missing original central interval after diagnostic selection reduces the corresponding denominator.

### Table S8. Multiple error tolerances, selection and pilot checks

(A) Conditional and joint risks are tabulated at δ = {', '.join(f'{z:.2f}' for z in sorted(risk.delta.unique()))}. The primary decision uses only δ = {delta}. Bias, mean absolute error and root mean squared error are stratified by grade. (B) Among {val('Sense.n'):,} paired results, selection changed {val('Sense.flips')} grades, {val('Sense.false_changes')} false-hard events and {val('Sense.pool_changes')} pooled hits. All {val('Sense.same_claims')} cell decisions agreed. Final unmet counts were {val('Formal.unmet'):,}/{val('Formal.fits'):,} formal fits, including the original central fits. (C) The implementation change recorded on 25 December 2026 preserved numerical fields and histograms bit for bit across {val('Parity.compared'):,} pilot block pairs, excluding clocks and process identifiers. After the pilot and before formal sampling, the 26 December clarification changed the bridge result from {val('Bridge.legacy_passed')}/{len(pilot)} to {val('Bridge.strict_passed')}/{len(pilot)}. The {val('Bridge.expected_both_missing')} verified paired absences required failure of a shared central redo, agreement of all-fit controls and a nonempty comparison in the same group. Missing intervals remained missing. The {pilot.pairs.iloc[0]} pairs per group assess this design’s approximation without establishing grid equivalence. No pilot replicate entered the formal results.

## Reference for the supervised method

{citation}
"""
    dest=ROOT/'captions/analysis_notes.md'
    if os.getenv('CHECK_STAGE2'):assert dest.read_text()==text
    else:dest.write_text(text)
if __name__=='__main__':build()

