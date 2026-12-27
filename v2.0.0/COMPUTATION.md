# Computation guide

The [short workflow](../README.md) runs on a CPU using the supplied summaries. The procedures below distinguish this analysis from sampling the original observations or generating new mixtures. Use a separate writable copy for any fitting. Individual research scripts may start work when imported.

## Observed-data scan

The full scan uses the original repository's `data/grains_bayes_gpu.parquet` for its 33-column comparison schema. The expected SHA-256 is `70ea7506f87d3dd27cd8e3192ade1f29e79bbe533c6463c22516a51d19c9ef6e`. The same data directory must contain `realdata_k1_samples/` and `results/m3_nscaling_results.csv`. Its 15 sample CSVs match the copies included here. Use the v1.0.2 tree for these inputs. All paths below start at the repository root, with v2.0.0 alongside the original `data/` directory.

On a POSIX system, create a fresh work directory and place the environment directly below it. The commands in this block only prepare and check the inputs.

```sh
export PAPER_E_SAMPLE_DATA="$(cd data && pwd -P)"
shasum -a 256 "$PAPER_E_SAMPLE_DATA/grains_bayes_gpu.parquet"
mkdir ../scan-work
cp -R v2.0.0/prod_sampler v2.0.0/code ../scan-work/
uv venv --python 3.12 ../scan-work/.venv
uv pip install --python ../scan-work/.venv/bin/python -r v2.0.0/requirements.txt
cd ../scan-work
mkdir -p prod_sampler/results prod_sampler/logs
(cd prod_sampler && shasum -a 256 -c registration/preregistered.sha256 &&
 shasum -a 256 -c registration/preregistered_v2.sha256)
.venv/bin/python -B prod_sampler/code/launch.py --help
```

The following commands start the expensive scan and then compare it to the original GPU run. Use the same working directory and environment variable. Each worker uses one numerical thread. The archived study used 12 workers. Select fewer workers if needed. A new run ID isolates the checkpoint set.

```sh
.venv/bin/python -B prod_sampler/code/launch.py --full-run --confirm-fits 181500 \
  --run-id paperE1 --base-seed 20260609 --workers 12
.venv/bin/python -B prod_sampler/code/table1.py prod_sampler/results/full_paperE1/merged.parquet
```

The sample-major driver in `launch.py` uses `kernel_v2.py`. Each of 15 samples contributes 100 resamples at 121 settings. Each fit uses eight chains, 256 warm-up steps and 4,352 total steps per chain on the first attempt. A retry uses 33,024 steps. The driver verifies the block keys before merging. Repeating the same command with unchanged inputs resumes verified blocks. The comparison writes `table1/table1_compare.csv` beside the merged file. Compare the 45 unrounded means, scan standard deviations and grades against [the archived comparison](table1_compare_20261225/table1_reproduction_45.csv). Timing, scheduling and process identifiers vary across runs.

The scan includes all fits. The separate sensitivity calculation excludes fits that failed diagnostics. Thresholds use unrounded standard deviations below 0.03 for hard, above 0.10 for very soft and the closed interval between them for soft.

## Formal simulation

### Reanalyse the archived runs

From the release root, run `python -B v2.0.0/sim_validation/rebuild_formal.py --output ../formal-check` in the numerical environment. The command pairs the two fit-inclusion policies by scenario, replicate and weight. It applies the estimators and decision rules from [summarize.py](sim_validation/code/summarize.py). The six CSVs can be compared with [the reference summaries](sim_validation/formal_results_20261226/summary/). The input `intervals.csv` contains 7,200 all-fit rows and 7,200 diagnostic-subset rows. The sampling times and retry counts in `datasets.csv` and `status.json` are observations from the original runs.

### Sampling design and historical execution

1. [The protocol](sim_validation/protocol_sim_validation.md) defines 12 scenarios by crossing three grain counts (31, 91 and 111), two weight vectors and two source models (G0 and G1). Use [engine.py](sim_validation/code/engine.py) for the data generators, PCG64 keys, resampling, histograms and interval construction. The simulation base seed is 20261225.
2. The [observed-data check](sim_validation/weighted_grid_recheck/) compares the full 11 × 11 grid with the reduced grid for 45 weights. The pilot uses 20 independent datasets per scenario. The reduced grid uses indices −5, −3, 0, 3 and 5 with respective axis weights 11, 25, 28, 25 and 11 percent. The two-dimensional weights are products.
3. The [accelerated kernels](sim_validation/speedup_20261225/candidate/source/prod_sampler/code/) reduced array copying. The [engineering record](sim_validation/bridge_audit_20261226/DEVIATION_20261225.md) describes the comparison. The [pilot decision](sim_validation/bridge_audit_20261226/DEVIATION_20261226_bridge_gate.md) documents a post-hoc clarification. The original test rejected paired missing central intervals. The revised check accepted a shared absence only when both grids excluded the same failed fit after retry and the all-fit controls agreed. The original 60/72 and reviewed 72/72 outcomes are retained in [Table S8](stage2_figures_tables_20261226/tables_supp/TableS8_multitolerance_selection_pilot_bridge.csv).
4. The formal computation used the accelerated source tree and the reviewed check in [formal_deploy](sim_validation/bridge_audit_20261226/formal_deploy/). Each scenario has 200 new replicates. For each dataset, fit the central prior on the original sample and fit 100 resamples at all 25 weighted-grid settings. Summarize both inclusion policies and retain missing central intervals as missing. Pilot and engineering runs contribute no formal replicates.

The original execution requires two complete pilot workspaces, paired checkpoint evidence, a reviewed deployment and matching signatures. A stand-alone workspace uses `.venv/` beside `sim_validation/`, with `PAPER_E_SIM_ROOT` set to the absolute physical path of that simulation directory. The runner and summary interfaces are `sim_validation/code/run.py --help` and `sim_validation/code/summarize.py --help`. The base runner retains the original pilot rule. The historical assembly step replaced it with the separately reviewed check for the formal run.

The compact distribution omits the 9,047,009,280-byte checkpoint archive, pilot trees, full merged fit files and site installation kit. These inputs are needed to replay individual chains and reconstruct summaries from their original checkpoints. The execution checks remain active. The included scripts and data support interval-level recomputation without scheduler access.

## Tracing a number

The [ledger](stage1_freeze_20261226/numbers_ledger_v1.json.gz) records 107,198 entries and 124 source references. Each entry identifies its source, locator, raw value and display rule. Paths are relative to this version directory. Some refer to external inputs. [COPY_SOURCES.tsv](COPY_SOURCES.tsv) links the original and distributed hashes for files carried over from the computational archive. The numerical reader checks the expanded ledger and resolves changed paths and hashes before reading the supplied summaries. The [ledger source list](stage1_freeze_20261226/SHA256SUMS_stage1.txt) records historical digests for its inputs. For the distributed files use [the release checksums](../SHA256SUMS_zenodo_v6.txt).

The [additional analyses](remaining_compute_20261226/) include code for prior sensitivity, scaling, predictive checks, alternate sources and long-chain diagnostics. Repeating each original fit-level study requires its corresponding full results, and the historical sampler comparison additionally uses emcee and PyTorch. The portable workflow uses the archived summaries.
