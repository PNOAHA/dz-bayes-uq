# Grading the stability of detrital-zircon mixing weights in Bayesian provenance analysis: Jurassic–Cretaceous samples from Northeast Asia

**Version 2.0.0 · 27 December 2026**  
Lujia Pan · School of Mathematical Sciences, Hebei Normal University  
[Source repository](https://github.com/PNOAHA/dz-bayes-uq) · [Zenodo concept DOI 10.5281/zenodo.21242245](https://doi.org/10.5281/zenodo.21242245) · [Citation](CITATION.cff) · [File inventory](MANIFEST.md)

The analysis grades each mixing weight by the standard deviation of its fitted means across resamples and source-shape settings. The data cover 1,091 zircon ages from 15 samples at 11 sites. A low scan standard deviation indicates stability over this design. Known-mixture simulations test how often stable estimates still miss the true weight.

[Main figures and graphical abstract](v2.0.0/figures_rendered/) · [Supplementary figures](v2.0.0/figures_supp/) · [Main tables](v2.0.0/stage2_figures_tables_20261226/tables_main/) · [Supplementary tables](v2.0.0/stage2_figures_tables_20261226/tables_supp/)

## Choosing a version

| Version | Analysis | Location |
| --- | --- | --- |
| 2.0.0 | Lognormal width priors, float64 CPU i-SIR with random-walk updates, known-mixture simulations | Everything for the revision is under `v2.0.0/`. |
| 1.0.x | Original GPU ensemble sampler and its archived 181,500 fits | In the full repository, use the original root directories or the corresponding historical release. |

The compact v2 distribution can be used on its own for the checks, tables and figures below. Its checksum list covers the v2 files and root metadata. The larger v1 data and original programs remain available separately. Always specify the version when citing the collection DOI.

## Verify the archive and rebuild the results

Run from the directory containing this README. Use Python 3.12 with assertions enabled. The first two commands require only `shasum` and the Python standard library. They check file integrity, all 45 grades, the two prior perturbations and 36 simulation cells.

```sh
shasum -a 256 -c SHA256SUMS_zenodo_v6.txt
python -B v2.0.0/reproduce.py
```

For the numerical checks and plots, create an environment outside the release. The tested Python package versions are in [requirements.txt](v2.0.0/requirements.txt). For rendering and PDF checks, install Poppler with `pdftoppm`, `pdfinfo`, `pdfimages`, `pdffonts` and `pdftotext` on PATH. The reference environment used Python 3.12.16, Poppler 26.12.0 and Matplotlib's DejaVu Sans fonts.

```sh
uv venv --python 3.12 ../dz-uq-env
. ../dz-uq-env/bin/activate
uv pip install -r v2.0.0/requirements.txt
python -B v2.0.0/reproduce.py --smoke --tables ../tables-only
```

Choose a fresh directory outside the repository for each run. The smoke check loads all sample files, evaluates the log density for each sample, verifies deterministic resampling and tests the pilot comparison rules. The table build expands the numerical ledger in the output directory, checks the interval records and compares three main and eight supplementary CSVs byte for byte. No fit or cluster job is started.

Expected checks include 6 of 15 hard S3 weights and 44 of 45 unchanged grades for each perturbation of the Dirichlet prior. In the two larger G1 scenarios with true S3 of 0.02, absolute error exceeds 0.05 in 80 of 168 and 111 of 195 hard S3 estimates.

## Reproduce the figures

For Figure 1, follow the [map instructions](v2.0.0/fig1/README.md). Save four NOAA NCEI [ETOPO 2022](https://doi.org/10.25921/fd45-gt74) surface GeoTIFFs and two Natural Earth ZIP files in `../fig1-cache/`. The [inventory](v2.0.0/fig1/data/sources.json) gives filenames, download URLs, sizes and SHA-256 hashes. The renderer reads the verified cache offline.

```sh
python -B v2.0.0/fig1/describe_inputs.py
python -B v2.0.0/fig1/describe_inputs.py --cache-dir ../fig1-cache --check
python -B v2.0.0/reproduce.py --smoke --tables ../rebuilt --figures --map-cache ../fig1-cache
```

Find the eight main PNG/PDF pairs in `../rebuilt/figures_rendered/` and the five supplementary pairs in `../rebuilt/figures_supp/`. Figure S2 has three PDF pages. Omit `--map-cache ../fig1-cache` to skip only Figure 1. Each output is compared with its archived counterpart. Font libraries, rasterizers and platform differences may change file bytes.

| Output | Source and inputs |
| --- | --- |
| 1 | [Map renderer](v2.0.0/fig1/render_fig1.py), coordinates, tectonic traces and external map layers |
| 2 and graphical abstract | [Weight plots](v2.0.0/figures_3d/weights.py), means and stability grades |
| 3 | [Variance plots](v2.0.0/figures_3d/variance.py), variance decomposition and two 25-point response surfaces |
| 4 and 5 | [Two-dimensional plots](v2.0.0/stage2_figures_tables_20261226/code/plot_main_figs.py), scaling, ablation and predictive checks |
| 6 | [Coverage plots](v2.0.0/figures_3d/coverage_plot.py), interval summaries and 2,400 S3 estimates |
| 7 | [Comparison plot](v2.0.0/stage2_figures_tables_20261226/code/plot_main_figs.py), archived supervised NMF weights and recomputed comparisons with Bayesian weights |
| S1–S5 | [Supplementary plots](v2.0.0/stage2_figures_tables_20261226/code/plot_supp_figs.py), sampler comparisons and sensitivity analyses |

The integrated run rebuilds and verifies all eleven plot-data CSVs for the 3D views. An [independent rendering command](v2.0.0/figures_3d/README.md) uses bundled copies. Figure 7 uses the archived NMF fits. The original NMF optimization is outside the figure workflow.

## Reproduce the formal simulation analysis

There are 12 scenarios, 200 simulated datasets per scenario and three weights. Each replicate has an all-fit estimate and a sensitivity estimate restricted to passing fits. To recompute the aggregate statistics directly from all 14,400 [interval records](v2.0.0/sim_validation/formal_results_20261226/summary/intervals.csv), run

```sh
python -B v2.0.0/sim_validation/rebuild_formal.py --output ../formal-summary
```

This rebuilds estimation errors, coverage, hard-grade risks, paired method differences, sensitivity and decision tables. Counts and decisions must match exactly. The comparison allows up to four units in the last place for the `upper95` beta quantile alone. The full table workflow performs this computation as well.

A new sampling run involves 6,000,000 grid fits and 2,400 additional central fits. The [computation guide](v2.0.0/COMPUTATION.md) describes the design, pilot checks, accelerated kernels, missing checkpoint inputs and execution safeguards.

## Reproduce the observed-data CPU scan

The table workflow above starts from the archived scan summaries. To fit all 15 samples over the 11 × 11 grid and 100 resamples, use the [full scan instructions](v2.0.0/COMPUTATION.md#observed-data-scan). This optional calculation requires the original repository's `data/` directory for the comparison schema, grain files and historical reference estimates.

## Repository compatibility

When applied to the v1.0.2 tree, this distribution replaces `README.md`, `CITATION.cff`, `LICENSE_DATA.md` and `MANIFEST.md`. The MIT `LICENSE` is byte-identical. It adds `.zenodo.json`, `SHA256SUMS_zenodo_v6.txt` and `v2.0.0/`. All original files under `code/`, `analysis/`, `data/`, `figures/`, `figures_rendered/` and `deps/` remain in place, along with `.gitignore` and the original root `requirements.txt`. The [manifest](MANIFEST.md) lists every retained path. Existing tags keep their original documentation and citation files.

For the original analysis, use the root `requirements.txt` in a separate environment. The three `analysis/m3_*.py` scripts read `data/grains_bayes_gpu.parquet`. The historical GPU validation and scan entry points are `code/validate_gpu.py` and `code/run_scan_gpu.py`. The original `figures/FigY_nmf_comparison.py` also requires the supervised-NMF implementation from [dz-unmix-cg](https://github.com/PNOAHA/dz-unmix-cg).

## Attribution

The [MIT licence](LICENSE) covers the author's code in both versions. [CC BY 4.0 and data credits](LICENSE_DATA.md) apply to the author's data and rendered figures. Preserve the original OneDZ and Puetz study DOI headers. ETOPO 2022 is CC0 and Natural Earth is public domain.
