#!/usr/bin/env python3
"""Zero-compute read-only extraction for Paper E remaining reviewer items.

Strictly reads existing frozen artifacts from:
  - prod_sampler/
  - table1_compare_20261225/
  - external/dz-bayes-uq/

Writes outputs ONLY inside:
  - remaining_compute_20261226/extract/
  - remaining_compute_20261226/deploy/data/
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

for _k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "ARROW_NUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

SUITE_ROOT = Path(__file__).resolve().parents[1]
PRIOR_ROOT = SUITE_ROOT.parent
EXTRACT_DIR = SUITE_ROOT / "extract"
DEPLOY_DATA_DIR = SUITE_ROOT / "deploy" / "data"

PROD_DIR = PRIOR_ROOT / "prod_sampler"
MERGED_PQ = PROD_DIR / "results" / "full_paperE1" / "merged.parquet"
PROD_LOG = PROD_DIR / "logs" / "production.log"
PROD_COMPARISONS_CSV = PROD_DIR / "results" / "comparisons.csv"

TABLE1_DIR = PRIOR_ROOT / "table1_compare_20261225"
UNRESOLVED_142_CSV = TABLE1_DIR / "unresolved_142.csv"
PSQ_15_CSV = TABLE1_DIR / "carbon_check" / "carbon_unresolved_quadrature_15.csv"
REVIEW_METRICS_CSV = TABLE1_DIR / "review_metrics.csv"

DZ_UQ_DIR = PRIOR_ROOT / "external" / "dz-bayes-uq"
OLD_GPU_PQ = DZ_UQ_DIR / "data" / "grains_bayes_gpu.parquet"
SAMPLES_SRC_DIR = DZ_UQ_DIR / "data" / "realdata_k1_samples"
NSCALING_RES_CSV = DZ_UQ_DIR / "data" / "results" / "m3_nscaling_results.csv"

REF_MU = np.array([130.0, 280.0, 1900.0], dtype=np.float64)
REF_MU_SD = np.array([13.0, 28.0, 190.0], dtype=np.float64)
REF_SIG = np.array([15.0, 30.0, 100.0], dtype=np.float64)
REF_SIG_SD = np.array([3.0, 6.0, 20.0], dtype=np.float64)
E_S1S2 = np.array([1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: object) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def grade_for_sd(sd_val: float) -> str:
    if sd_val < 0.03:
        return "hard"
    if sd_val > 0.10:
        return "very soft"
    return "soft"


def parse_prod_log_wallclock(log_path: Path) -> dict[str, float]:
    starts: list[float] = []
    finishes: list[float] = []
    merge_elapsed = 0.0
    block_commit_s = 0.0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "start" and len(parts) >= 5:
            starts.append(float(parts[4]))
        elif parts[0] == "finish" and len(parts) >= 8:
            finishes.append(float(parts[7]))
        elif parts[0] == "block" and len(parts) >= 9:
            block_commit_s += float(parts[7])
        elif parts[0] == "merged" and len(parts) >= 6:
            merge_elapsed = float(parts[4])
    worker_span = (max(finishes) - min(starts)) if (starts and finishes) else 0.0
    return {
        "worker_wall_s": round(worker_span, 4),
        "merge_wall_s": round(merge_elapsed, 4),
        "total_wall_s": round(worker_span + merge_elapsed, 4),
        "sum_block_commit_verify_s": round(block_commit_s, 4),
    }


def ols_r2(y: np.ndarray, X_cols: list[np.ndarray]) -> float:
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 0.0:
        return 0.0
    X = np.column_stack([np.ones(len(y), dtype=np.float64), *X_cols])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(np.sum((y - pred) ** 2))
    return max(0.0, 1.0 - ss_res / ss_tot)


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.std() <= 0.0 or y.std() <= 0.0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def load_raw_samples(src_dir: Path) -> dict[str, tuple[str, Path, np.ndarray]]:
    out: dict[str, tuple[str, Path, np.ndarray]] = {}
    for p in sorted(src_dir.glob("*.csv")):
        ages: list[float] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and s[0].isdigit():
                try:
                    ages.append(float(s.split(",")[0]))
                except ValueError:
                    continue
        if len(ages) >= 30:
            short = p.stem.split("__")[-1]
            out[short] = (p.stem, p, np.asarray(ages, dtype=np.float64))
    if len(out) != 15:
        raise RuntimeError(f"Expected 15 raw sample CSVs, found {len(out)}")
    return out


def main() -> None:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify 15 raw sample CSVs against merged.parquet metadata fingerprints
    pf_new = pq.ParquetFile(MERGED_PQ)
    md_raw = pf_new.schema_arrow.metadata or {}
    isir_md = json.loads(md_raw[b"paper_e_isir"].decode("utf-8"))
    raw_samples = load_raw_samples(SAMPLES_SRC_DIR)

    samples_dest_dir = DEPLOY_DATA_DIR / "realdata_k1_samples"
    samples_dest_dir.mkdir(parents=True, exist_ok=True)
    total_grains = 0
    for short, (full_name, src_path, ages) in sorted(raw_samples.items()):
        age_hash = hashlib.sha256(ages.astype("<f8").tobytes()).hexdigest()
        expected_hash = isir_md["ages"][full_name]
        if age_hash != expected_hash:
            raise ValueError(f"Grain age hash mismatch for {full_name}: {age_hash} != {expected_hash}")
        total_grains += len(ages)
        dst_path = samples_dest_dir / src_path.name
        shutil.copyfile(src_path, dst_path)

    # 2. Read required columns from merged.parquet and old grains_bayes_gpu.parquet
    cols_new = [
        "sample_name", "n_zircons", "mean_shift", "sigma_shift", "bootstrap_idx",
        "acceptance_fraction", "rw_accept", "log_evidence_proxy", "logZ",
        "n_walkers", "n_steps", "retried", "passed", "failure", "first_failure",
        "w_S1_mean", "w_S1_std", "w_S1_q05", "w_S1_q95",
        "w_S2_mean", "w_S2_std", "w_S2_q05", "w_S2_q95",
        "w_S3_mean", "w_S3_std", "w_S3_q05", "w_S3_q95",
        "mu_S1_mean", "mu_S1_std", "sig_S1_mean", "sig_S1_std",
        "mu_S2_mean", "mu_S2_std", "sig_S2_mean", "sig_S2_std",
        "mu_S3_mean", "mu_S3_std", "sig_S3_mean", "sig_S3_std",
        "rhat", "rhat_S1", "rhat_S2", "rhat_S3",
        "bulk", "tail", "seed_range", "sd", "start_gap",
        "is_ess", "max_share", "min_chain_is_ess", "max_chain_share",
        "weight_gap", "mass_gap",
        "is_high", "mc_high", "is_down", "mc_down", "is_role", "mc_role",
        "first_s", "extra_s", "bank_s", "prep_s", "attempt_s", "peak_rss", "worker",
        "training_seed", "chain_seeds",
    ]
    tbl_new = pq.read_table(MERGED_PQ, columns=cols_new, use_threads=False)
    n_rows = tbl_new.num_rows
    if n_rows != 181500:
        raise RuntimeError(f"Expected 181500 rows in merged.parquet, got {n_rows}")

    col = {name: tbl_new[name].to_numpy() if name not in (
        "sample_name", "failure", "first_failure", "training_seed", "chain_seeds"
    ) else tbl_new[name].to_pylist() for name in cols_new}

    sample_names = col["sample_name"]
    short_names = np.array([s.split("__")[-1] for s in sample_names])
    unique_shorts = sorted(set(short_names.tolist()))

    cols_old = [
        "sample_name", "mean_shift", "sigma_shift", "bootstrap_idx",
        "w_S1_mean", "w_S2_mean", "w_S3_mean",
        "w_S1_std", "w_S2_std", "w_S3_std",
        "mu_S1_mean", "mu_S2_mean", "mu_S3_mean",
        "sig_S1_mean", "sig_S2_mean", "sig_S3_mean",
        "mu_S1_std", "mu_S2_std", "mu_S3_std",
        "sig_S1_std", "sig_S2_std", "sig_S3_std",
    ]
    tbl_old = pq.read_table(OLD_GPU_PQ, columns=cols_old, use_threads=False)
    old_col = {name: tbl_old[name].to_numpy() if name != "sample_name" else tbl_old[name].to_pylist() for name in cols_old}
    old_shorts = np.array([s.split("__")[-1] for s in old_col["sample_name"]])

    # Load EM n-scaling baseline
    em_by_sample = {r["sample"]: r for r in read_csv_dicts(NSCALING_RES_CSV)}
    psq_by_key = {
        (r["sample"], int(r["bootstrap_idx"]), round(float(r["mean_shift"]), 2), round(float(r["sigma_shift"]), 2)): r
        for r in read_csv_dicts(PSQ_15_CSV)
    }

    # -------------------------------------------------------------------------
    # A. R1.4 & R1.6 Implementation, Performance & Deterministic Seeding Table
    # -------------------------------------------------------------------------
    log_times = parse_prod_log_wallclock(PROD_LOG)
    worker_ids = np.unique(col["worker"])
    worker_peaks = [float(col["peak_rss"][col["worker"] == w].max()) for w in worker_ids]
    max_worker_rss_mib = max(worker_peaks) / (1024.0 ** 2)
    sum_worker_rss_gib = sum(worker_peaks) / (1024.0 ** 3)

    first_cpu_s = float(col["first_s"].sum())
    extra_cpu_s = float(col["extra_s"].sum())
    bank_cpu_s = float(col["bank_s"].sum())
    total_cpu_s = first_cpu_s + extra_cpu_s + bank_cpu_s
    retried_mask = col["retried"].astype(bool)
    passed_mask = col["passed"].astype(bool)

    r14_rows = [
        {
            "aspect": "target_posterior",
            "submitted_gpu_sampler": "Truncated-normal peak widths (sigma > 0; non-normalizable under duplicate grain ages r >= 2) + Gaussian centres + Dirichlet(1,1,1)",
            "revised_cpu_isir_sampler": "Moment-matched positive LogNormal peak widths (match='nominal', finite negative moments) + Gaussian centres + Dirichlet(1,1,1) in R^8 (ALR + standardized coords)",
            "evidence_source": "dz-bayes-uq/code/bayes_gpu.py L64; prod_sampler/code/model.py L11-27",
        },
        {
            "aspect": "mcmc_transition_kernel",
            "submitted_gpu_sampler": "Batched Goodman-Weare affine-invariant stretch move (a=2, two-half red/black update, 64 interacting walkers x 5,000 steps, burn_in=1,000, thin=4 -> 64,000 retained states/fit)",
            "revised_cpu_isir_sampler": "Multi-start BFGS + slice-augmented frozen 7-df multivariate Student-t mixture i-SIR (12 fresh proposals/step + 5% broad defensive component) + symmetric RW-MH every 8th step (8 independent chains x 4,352 steps, burn_in=256, thin=1 -> 32,768 states; gated independent redo 33,024 steps -> 262,144 states)",
            "evidence_source": "dz-bayes-uq/code/bayes_gpu.py L81-148; prod_sampler/code/kernel.py & kernel_v2.py",
        },
        {
            "aspect": "hardware_and_parallelism",
            "submitted_gpu_sampler": "Single NVIDIA L20 GPU (48 GB hardware VRAM capacity; device 0 sequential over 15 samples; PyTorch 2.4.1+cu124)",
            "revised_cpu_isir_sampler": "Apple M5 Max CPU (18 physical cores, 64 GiB RAM; 12 single-threaded Python 3.12.16 processes, BLAS/OMP/Arrow threads=1) & CPU cluster parity",
            "evidence_source": "PaperE_revision_plan_20261224.md §4; prod_sampler/logs/machine.txt & env.py",
        },
        {
            "aspect": "batch_and_chunk_layout",
            "submitted_gpu_sampler": "Production: B=3,000 fits/batch (4x3,000 + 1x100 = 12,100 fits/sample, 75 batches total, no padding within sample). Historical validation: default B=4 padded with mask",
            "revised_cpu_isir_sampler": "11 grid cells per atomic Zstd Parquet checkpoint block (16,500 blocks total); warm mode bank shared per (sample, bootstrap_idx); density evaluation vectorized in tiles of <=1,536 points",
            "evidence_source": "dz-bayes-uq/code/run_scan_gpu.py L75-128; prod_sampler/code/launch.py L83-105 & model.py L58",
        },
        {
            "aspect": "floating_point_precision",
            "submitted_gpu_sampler": "Mixed storage: float64 main likelihood/prior/stretch/streaming mu&sigma, BUT retained weight tensor Wsamp stored as float32 (bayes_gpu.py L103) then cast back to float64 Wf (L135). Historical 0.020 validation used same code defaults (independent validation stdout log unarchived)",
            "revised_cpu_isir_sampler": "Pure IEEE-754 float64 end-to-end (states, log-densities, proposal evaluation, sufficient statistics, quantiles, and Parquet output)",
            "evidence_source": "dz-bayes-uq/code/bayes_gpu.py L103,135; validate_gpu.py L102; prod_sampler/code/kernel.py",
        },
        {
            "aspect": "memory_footprint",
            "submitted_gpu_sampler": f"Actual peak allocated/reserved CUDA VRAM not logged (unverified). Exact full-batch (B=3000) tensor lower bound: Wsamp (float32) = 2,304,000,000 B (2.304 GB / 2.146 GiB) + transient Wf (float64) = 4,608,000,000 B (4.608 GB / 4.292 GiB) + likelihood work tensors (~0.26-0.8 GB) => >= 6.91-7.7 GB",
            "revised_cpu_isir_sampler": f"100% measured: max single-worker peak RSS = {max_worker_rss_mib:.2f} MiB; sum of 12 worker peak RSS high-water marks = {sum_worker_rss_gib:.3f} GiB (concurrent load snapshot peak = 4.574 GiB)",
            "evidence_source": "dz-bayes-uq/code/bayes_gpu.py L103,135; merged.parquet peak_rss; prod_sampler/results/observed_rss.csv",
        },
        {
            "aspect": "wall_clock_and_cpu_breakdown",
            "submitted_gpu_sampler": "Total wall-clock = 4,475 s (74.58 min, 40.56 fits/s); sum of 15 per-sample integer subtotals = 4,472 s (range 129-459 s, ~4.1 s/grain) + ~3 s merge/rounding. Historical ~20.9 s/fit emcee CPU model unrecorded",
            "revised_cpu_isir_sampler": (
                f"Total wall-clock = {log_times['total_wall_s']:.2f} s ({log_times['total_wall_s']/3600:.4f} h = 5 h 10.6 min, "
                f"{181500.0/log_times['total_wall_s']:.3f} fits/s): 12-worker sampling+commit = {log_times['worker_wall_s']:.2f} s, "
                f"final merge+verify = {log_times['merge_wall_s']:.2f} s. Total CPU time = {total_cpu_s/3600:.4f} CPU-h: "
                f"first-pass (181,500 fits, mean {first_cpu_s/181500:.4f} s) = {first_cpu_s/3600:.3f} CPU-h ({100*first_cpu_s/total_cpu_s:.2f}%), "
                f"gated redo ({int(retried_mask.sum())} fits, mean {extra_cpu_s/max(1,int(retried_mask.sum())):.4f} s) = {extra_cpu_s/3600:.3f} CPU-h ({100*extra_cpu_s/total_cpu_s:.2f}%), "
                f"warm mode bank (1,500 pools) = {bank_cpu_s/3600:.3f} CPU-h ({100*bank_cpu_s/total_cpu_s:.2f}%)"
            ),
            "evidence_source": "PaperE_revision_plan_20261224.md §4; prod_sampler/logs/production.log; merged.parquet first_s/extra_s/bank_s",
        },
        {
            "aspect": "rng_stream_and_per_fit_seeding_R1_6",
            "submitted_gpu_sampler": "Does NOT reproduce emcee RNG stream (CUDA Philox vs NumPy PCG64; stationary distribution only). Bootstrap resamples seeded deterministically per (sample, b) via SHA-1('name:b')[:8], BUT MCMC seeded PER BATCH with fixed seed=20260609 (individual fit stream depends on batch size & slot index j)",
            "revised_cpu_isir_sampler": "Seeded DETERMINISTICALLY PER FIT & PER CHAIN via 128-bit SHA-256: int.from_bytes(sha256(json.dumps(['PE1', base, full_name, b, i, j, attempt_idx, role, chain_id])).digest()[:16], 'big') driving independent NumPy PCG64 streams. All hex seeds archived per row; invariant to chunk size/worker count/order (153-cell replay max diff = 0.0)",
            "evidence_source": "dz-bayes-uq/code/run_scan_gpu.py L57-84; prod_sampler/code/env.py L21-22 & logs/replay_v2.md",
        },
    ]
    atomic_write_csv(
        EXTRACT_DIR / "r14_r16_implementation_seeding.csv",
        ["aspect", "submitted_gpu_sampler", "revised_cpu_isir_sampler", "evidence_source"],
        r14_rows,
    )

    seeding_spec = {
        "production_table1_seeding": {
            "domain_tag": "PE1",
            "base_seed_main": 20260609,
            "base_seed_alt_validation": 20261225,
            "bootstrap_formula": "int(sha1(f'{full_name}:{b}'.encode('utf-8')).hexdigest()[:8], 16) -> np.random.default_rng(k).choice(ages, size=len(ages), replace=True)",
            "proposal_training_formula": "int.from_bytes(sha256(json.dumps(['PE1', base, full_name, b, i, j, attempt_idx, 'train'], separators=(',',':')).encode('utf-8')).digest()[:16], 'big')",
            "chain_stream_formula": "int.from_bytes(sha256(json.dumps(['PE1', base, full_name, b, i, j, attempt_idx, 'chain', r], separators=(',',':')).encode('utf-8')).digest()[:16], 'big') for r in 0..7",
            "archived_columns": ["base_seed", "training_seed", "chain_seeds", "first_chain_seeds"],
            "verified_order_invariance_replay_cells": 153,
            "verified_replay_max_abs_diff": 0.0,
        },
        "option4_remaining_suite_seeding": {
            "domain_tag": "PE_REM4",
            "collision_isolation": "Disjoint top-level namespace tag 'PE_REM4' + explicit module_id ('M_R11', 'M_R12_15', 'M_R13', 'M_R21', 'M_R22', 'M_R23') + explicit hyperparameter tuple guarantees zero collisions with 'PE1' or across any two Option 4 modules.",
            "unresampled_original_convention": "data_kind='original' (b=-1 returns exact raw grain-age array in file order without calling resample(); b>=0 uses identical SHA-1('full_name:b')[:8] bootstrap indices for exact pairing with merged.parquet).",
            "subsample_m_scaling_convention": "For b in 0..199, draw length-n bootstrap permutation/resample deterministically via SHA-1('full_name:b')[:8] and take prefix [:m] so m-ladders are nested and 100% paired across Fixed-EM, Fixed-Bayes, and Free-Bayes.",
        },
        "r14_runtime_numbers": {
            "gpu_wall_s": 4475,
            "gpu_sample_subtotal_s": 4472,
            "gpu_fits_per_s": round(181500.0 / 4475.0, 4),
            "gpu_wsamp_f32_bytes": 3000 * 1000 * 64 * 3 * 4,
            "gpu_wf_f64_bytes": 3000 * 1000 * 64 * 3 * 8,
            "cpu_wall_s": log_times["total_wall_s"],
            "cpu_worker_wall_s": log_times["worker_wall_s"],
            "cpu_merge_wall_s": log_times["merge_wall_s"],
            "cpu_fits_per_s": round(181500.0 / log_times["total_wall_s"], 4),
            "cpu_total_core_h": round(total_cpu_s / 3600.0, 4),
            "cpu_first_core_h": round(first_cpu_s / 3600.0, 4),
            "cpu_redo_core_h": round(extra_cpu_s / 3600.0, 4),
            "cpu_bank_core_h": round(bank_cpu_s / 3600.0, 4),
            "cpu_mean_first_s": round(first_cpu_s / 181500.0, 4),
            "cpu_mean_redo_s": round(extra_cpu_s / max(1, int(retried_mask.sum())), 4),
            "cpu_max_worker_rss_MiB": round(max_worker_rss_mib, 2),
            "cpu_sum_12_workers_rss_GiB": round(sum_worker_rss_gib, 3),
        },
    }
    atomic_write_json(EXTRACT_DIR / "r14_r16_implementation_seeding.json", seeding_spec)

    # -------------------------------------------------------------------------
    # B. R1.5 Descriptive Shape Breakdown + R1.2 Baseline / ANOVA / Table 1
    # -------------------------------------------------------------------------
    r15_rows: list[dict] = []
    anova_rows: list[dict] = []
    ref_table1_rows: list[dict] = []
    r15_focus_json: dict[str, dict] = {}

    cen_new_mask_all = (np.isclose(col["mean_shift"], 0.0)) & (np.isclose(col["sigma_shift"], 0.0))
    cen_old_mask_all = (np.isclose(old_col["mean_shift"], 0.0)) & (np.isclose(old_col["sigma_shift"], 0.0))

    shape_names = ["mu_S1", "mu_S2", "mu_S3", "sig_S1", "sig_S2", "sig_S3"]
    ref_centers = {"mu_S1": 130.0, "mu_S2": 280.0, "mu_S3": 1900.0, "sig_S1": 15.0, "sig_S2": 30.0, "sig_S3": 100.0}
    ref_prior_sds = {"mu_S1": 13.0, "mu_S2": 28.0, "mu_S3": 190.0, "sig_S1": 3.0, "sig_S2": 6.0, "sig_S3": 20.0}

    sample_central_means_new: dict[str, list[float]] = {sn: [] for sn in shape_names}
    sample_central_means_old: dict[str, list[float]] = {sn: [] for sn in shape_names}
    prior_shares_15: list[float] = []

    for s in unique_shorts:
        m_full = short_names == s
        m_cen = m_full & cen_new_mask_all
        m_old_full = old_shorts == s
        m_old_cen = m_old_full & cen_old_mask_all

        n_z = int(col["n_zircons"][m_cen][0])
        full_name = str(raw_samples[s][0])

        # Record central sample means for Fig. 5 15-sample median verification
        for sn in shape_names:
            sample_central_means_new[sn].append(float(col[f"{sn}_mean"][m_cen].mean()))
            sample_central_means_old[sn].append(float(old_col[f"{sn}_mean"][m_old_cen].mean()))

        # R1.5 shape breakdown for BOTH central_100 and full_12100
        for scope, mask_n, mask_o in (("central_100", m_cen, m_old_cen), ("full_12100", m_full, m_old_full)):
            w1 = col["w_S1_mean"][mask_n]
            w2 = col["w_S2_mean"][mask_n]
            w3 = col["w_S3_mean"][mask_n]
            d_vec = (w1 - w2) / math.sqrt(2.0)
            is_hi = col["is_high"][mask_n]
            hi_sel = is_hi >= 0.5
            lo_sel = ~hi_sel

            mu1 = col["mu_S1_mean"][mask_n]
            mu2 = col["mu_S2_mean"][mask_n]
            mu3 = col["mu_S3_mean"][mask_n]
            sg1 = col["sig_S1_mean"][mask_n]
            sg2 = col["sig_S2_mean"][mask_n]
            sg3 = col["sig_S3_mean"][mask_n]

            r2_mu1 = ols_r2(d_vec, [mu1])
            r2_sg2 = ols_r2(d_vec, [sg2])
            r2_mu1_sg2 = ols_r2(d_vec, [mu1, sg2])
            r2_all6 = ols_r2(d_vec, [mu1, mu2, mu3, sg1, sg2, sg3])

            row_15 = {
                "sample": s,
                "sample_name": full_name,
                "n_zircons": n_z,
                "scope": scope,
                "n_fits": int(mask_n.sum()),
                "w_S1_mean": round(float(w1.mean()), 6),
                "w_S2_mean": round(float(w2.mean()), 6),
                "w_S3_mean": round(float(w3.mean()), 6),
                "d_between_sd": round(float(d_vec.std(ddof=1)), 6),
                "old_mu_S1_mean": round(float(old_col["mu_S1_mean"][mask_o].mean()), 4),
                "new_mu_S1_mean": round(float(mu1.mean()), 4),
                "mu_S1_shift_Ma": round(float(mu1.mean() - ref_centers["mu_S1"]), 4),
                "mu_S1_shift_prior_sd": round(float((mu1.mean() - ref_centers["mu_S1"]) / ref_prior_sds["mu_S1"]), 4),
                "old_sig_S2_mean": round(float(old_col["sig_S2_mean"][mask_o].mean()), 4),
                "new_sig_S2_mean": round(float(sg2.mean()), 4),
                "sig_S2_shift_Myr": round(float(sg2.mean() - ref_centers["sig_S2"]), 4),
                "sig_S2_shift_prior_sd": round(float((sg2.mean() - ref_centers["sig_S2"]) / ref_prior_sds["sig_S2"]), 4),
                "new_mu_S2_mean": round(float(mu2.mean()), 4),
                "new_sig_S1_mean": round(float(sg1.mean()), 4),
                "new_mu_S3_mean": round(float(mu3.mean()), 4),
                "new_sig_S3_mean": round(float(sg3.mean()), 4),
                "r_d_mu_S1": round(pearson_r(d_vec, mu1), 6),
                "r_d_sig_S2": round(pearson_r(d_vec, sg2), 6),
                "r_mu_S1_sig_S2": round(pearson_r(mu1, sg2), 6),
                "R2_d_on_mu_S1": round(r2_mu1, 6),
                "R2_d_on_sig_S2": round(r2_sg2, 6),
                "R2_d_on_mu_S1_plus_sig_S2": round(r2_mu1_sg2, 6),
                "delta_R2_sig_S2_given_mu_S1": round(r2_mu1_sg2 - r2_mu1, 6),
                "R2_d_on_all6_shapes": round(r2_all6, 6),
                "high_mode_fits_ge_0p5": int(hi_sel.sum()),
                "is_high_mean": round(float(is_hi.mean()), 6),
                "is_down_mean": round(float(col["is_down"][mask_n].mean()), 6),
            }
            r15_rows.append(row_15)

            if s in ("R31370-S12652", "05FW007", "SL0929", "SL0931", "05FW008"):
                r15_focus_json[f"{s}__{scope}"] = {
                    **row_15,
                    "high_mode_subset": {
                        "count": int(hi_sel.sum()),
                        "w_S1": round(float(w1[hi_sel].mean()), 4) if hi_sel.any() else None,
                        "w_S2": round(float(w2[hi_sel].mean()), 4) if hi_sel.any() else None,
                        "mu_S1": round(float(mu1[hi_sel].mean()), 3) if hi_sel.any() else None,
                        "sig_S1": round(float(sg1[hi_sel].mean()), 3) if hi_sel.any() else None,
                        "mu_S2": round(float(mu2[hi_sel].mean()), 3) if hi_sel.any() else None,
                        "sig_S2": round(float(sg2[hi_sel].mean()), 3) if hi_sel.any() else None,
                    },
                    "low_mode_subset": {
                        "count": int(lo_sel.sum()),
                        "w_S1": round(float(w1[lo_sel].mean()), 4) if lo_sel.any() else None,
                        "w_S2": round(float(w2[lo_sel].mean()), 4) if lo_sel.any() else None,
                        "mu_S1": round(float(mu1[lo_sel].mean()), 3) if lo_sel.any() else None,
                        "sig_S1": round(float(sg1[lo_sel].mean()), 3) if lo_sel.any() else None,
                        "mu_S2": round(float(mu2[lo_sel].mean()), 3) if lo_sel.any() else None,
                        "sig_S2": round(float(sg2[lo_sel].mean()), 3) if lo_sel.any() else None,
                    },
                }

        # Balanced 11x11x100 ANOVA & Table 1 & exact simplex soft-axis within-variance
        ms_s = np.round(col["mean_shift"][m_full], 2)
        ss_s = np.round(col["sigma_shift"][m_full], 2)
        # Group into 121 prior cells
        cfg_keys = sorted({(float(u), float(v)) for u, v in zip(ms_s, ss_s)})
        if len(cfg_keys) != 121:
            raise RuntimeError(f"Sample {s} has {len(cfg_keys)} prior configs != 121")
        cfg_idx = np.array([cfg_keys.index((float(u), float(v))) for u, v in zip(ms_s, ss_s)])

        sum_within = sum_between = sum_prior = sum_boot = 0.0
        t1_entry: dict[str, object] = {
            "sample": s,
            "sample_name": full_name,
            "n_zircons": n_z,
        }
        for k_lab in ("S1", "S2", "S3"):
            wm = col[f"w_{k_lab}_mean"][m_full]
            ws = col[f"w_{k_lab}_std"][m_full]
            w_var = float(np.mean(ws ** 2))
            b_var = float(wm.var(ddof=0))
            cell_means = np.array([wm[cfg_idx == ci].mean() for ci in range(121)])
            cell_vars = np.array([wm[cfg_idx == ci].var(ddof=0) for ci in range(121)])
            p_var = float(cell_means.var(ddof=0))
            bt_var = float(cell_vars.mean())
            sum_within += w_var
            sum_between += b_var
            sum_prior += p_var
            sum_boot += bt_var
            sd_scan = math.sqrt(b_var)
            t1_entry[f"w_{k_lab}_scan_mean"] = round(float(wm.mean()), 8)
            t1_entry[f"w_{k_lab}_scan_sd"] = round(sd_scan, 8)
            t1_entry[f"w_{k_lab}_grade"] = grade_for_sd(sd_scan)

        prior_share_bt = sum_prior / sum_between if sum_between > 0 else 0.0
        prior_shares_15.append(prior_share_bt)

        # Central eigenstructure & exact within-fit Var(d) = s1^2 + s2^2 - 0.5*s3^2
        cen_W = np.column_stack([
            col["w_S1_mean"][m_cen],
            col["w_S2_mean"][m_cen],
            col["w_S3_mean"][m_cen],
        ])
        lam_c, V_c = np.linalg.eigh(np.cov(cen_W.T, ddof=1))
        eig1_sd = math.sqrt(max(0.0, float(lam_c[-1])))
        v1_c = V_c[:, -1]
        ang_c = math.degrees(math.acos(min(1.0, abs(float(v1_c @ E_S1S2)))))
        d_cen = (cen_W[:, 0] - cen_W[:, 1]) / math.sqrt(2.0)
        var_d_in_cen = np.maximum(
            0.0,
            col["w_S1_std"][m_cen] ** 2 + col["w_S2_std"][m_cen] ** 2 - 0.5 * (col["w_S3_std"][m_cen] ** 2),
        )
        var_d_in_full = np.maximum(
            0.0,
            col["w_S1_std"][m_full] ** 2 + col["w_S2_std"][m_full] ** 2 - 0.5 * (col["w_S3_std"][m_full] ** 2),
        )

        em_row = em_by_sample[s]
        em_sd_fulln = float(em_row["sigma_soft_fulln"])
        ratio_new_em = eig1_sd / em_sd_fulln

        t1_entry["coupled_prior_share_between"] = round(prior_share_bt, 8)
        t1_entry["central_eig1_sd"] = round(eig1_sd, 8)
        t1_entry["em_sigma_soft_fulln"] = round(em_sd_fulln, 8)
        t1_entry["central_bayes_over_em"] = round(ratio_new_em, 8)
        ref_table1_rows.append(t1_entry)

        anova_rows.append({
            "sample": s,
            "sample_name": full_name,
            "n_zircons": n_z,
            "prior_share_between_pct": round(100.0 * prior_share_bt, 4),
            "prior_share_total_pct": round(100.0 * sum_prior / (sum_within + sum_between), 4),
            "within_share_total_pct": round(100.0 * sum_within / (sum_within + sum_between), 4),
            "central_eig1_sd_new": round(eig1_sd, 6),
            "central_d_between_sd_new": round(float(d_cen.std(ddof=1)), 6),
            "central_d_within_rms_sd_exact": round(math.sqrt(float(var_d_in_cen.mean())), 6),
            "full_d_within_rms_sd_exact": round(math.sqrt(float(var_d_in_full.mean())), 6),
            "central_axis_angle_S1S2_deg": round(ang_c, 3),
            "fixed_em_slope": round(float(em_row["slope"]), 5),
            "fixed_em_r": round(float(em_row["r"]), 5),
            "fixed_em_sigma_soft_fulln": round(em_sd_fulln, 6),
            "fixed_em_angle_S1S2_deg": round(float(em_row["angle_S1S2"]), 3),
            "old_bayes_over_em_ratio": round(float(em_row["ratio_bayes_em"]), 6),
            "new_bayes_over_em_ratio": round(ratio_new_em, 6),
        })

    atomic_write_csv(EXTRACT_DIR / "r15_shape_mechanism_15samples.csv", list(r15_rows[0].keys()), r15_rows)
    atomic_write_csv(EXTRACT_DIR / "r12_existing_baseline_and_anova_15samples.csv", list(anova_rows[0].keys()), anova_rows)
    atomic_write_csv(DEPLOY_DATA_DIR / "ref_table1_15.csv", list(ref_table1_rows[0].keys()), ref_table1_rows)

    fig5_medians = {
        "old_15sample_central_medians": {sn: round(float(np.median(sample_central_means_old[sn])), 4) for sn in shape_names},
        "new_15sample_central_medians": {sn: round(float(np.median(sample_central_means_new[sn])), 4) for sn in shape_names},
        "clarification": (
            "Manuscript Fig. 5's sigma_S2 ~ 38.35 Myr (new lognormal table: 41.30 Myr) is the cross-sample median "
            "of the 15 sample-level central posterior means, NOT a single-parameter causal driver of the two inflated samples."
        ),
        "focus_samples_modal_and_R2": r15_focus_json,
    }
    atomic_write_json(EXTRACT_DIR / "r15_focus_modal_breakdown.json", fig5_medians)

    # Export 1,500 central rows (u=0, v=0, alpha=1) to deploy/data/ref_central_1500.csv for paired cluster comparisons
    cen_indices = np.flatnonzero(cen_new_mask_all)
    cen_indices = cen_indices[np.lexsort((col["bootstrap_idx"][cen_indices], short_names[cen_indices]))]
    ref_cen_rows: list[dict] = []
    for idx in cen_indices:
        ref_cen_rows.append({
            "sample": str(short_names[idx]),
            "sample_name": str(sample_names[idx]),
            "n_zircons": int(col["n_zircons"][idx]),
            "bootstrap_idx": int(col["bootstrap_idx"][idx]),
            "w_S1_mean": repr(float(col["w_S1_mean"][idx])),
            "w_S2_mean": repr(float(col["w_S2_mean"][idx])),
            "w_S3_mean": repr(float(col["w_S3_mean"][idx])),
            "w_S1_std": repr(float(col["w_S1_std"][idx])),
            "w_S2_std": repr(float(col["w_S2_std"][idx])),
            "w_S3_std": repr(float(col["w_S3_std"][idx])),
            "w_S1_q05": repr(float(col["w_S1_q05"][idx])),
            "w_S1_q95": repr(float(col["w_S1_q95"][idx])),
            "w_S2_q05": repr(float(col["w_S2_q05"][idx])),
            "w_S2_q95": repr(float(col["w_S2_q95"][idx])),
            "w_S3_q05": repr(float(col["w_S3_q05"][idx])),
            "w_S3_q95": repr(float(col["w_S3_q95"][idx])),
            "mu_S1_mean": repr(float(col["mu_S1_mean"][idx])),
            "mu_S2_mean": repr(float(col["mu_S2_mean"][idx])),
            "mu_S3_mean": repr(float(col["mu_S3_mean"][idx])),
            "sig_S1_mean": repr(float(col["sig_S1_mean"][idx])),
            "sig_S2_mean": repr(float(col["sig_S2_mean"][idx])),
            "sig_S3_mean": repr(float(col["sig_S3_mean"][idx])),
            "logZ": repr(float(col["logZ"][idx])),
            "rhat": repr(float(col["rhat"][idx])),
            "bulk": repr(float(col["bulk"][idx])),
            "tail": repr(float(col["tail"][idx])),
            "seed_range": repr(float(col["seed_range"][idx])),
            "is_high": repr(float(col["is_high"][idx])),
            "is_down": repr(float(col["is_down"][idx])),
            "retried": int(bool(col["retried"][idx])),
            "passed": int(bool(col["passed"][idx])),
            "failure": str(col["failure"][idx]),
        })
    atomic_write_csv(DEPLOY_DATA_DIR / "ref_central_1500.csv", list(ref_cen_rows[0].keys()), ref_cen_rows)

    # -------------------------------------------------------------------------
    # C. R2.3 Full 15 x 121 Grid Convergence + Unmet 142 + Astra's 9 S12652 Cells
    # -------------------------------------------------------------------------
    grid_15x121_rows: list[dict] = []
    sample_conv_rows: list[dict] = []

    # Cross-seed comparisons from prod_sampler/results/comparisons.csv (v2 test='b' is other_v2 seed 20261225 vs warm_v2 20260609; test='a' is stratified IS)
    comp_rows = [r for r in read_csv_dicts(PROD_COMPARISONS_CSV) if r.get("version") == "v2"]
    other_dw_by_sample: dict[str, list[float]] = {s: [] for s in unique_shorts}
    ref_is_dw_by_sample: dict[str, list[float]] = {s: [] for s in unique_shorts}
    for r in comp_rows:
        s_c = r["sample"]
        if r["test"] == "b" and r["dw"]:
            other_dw_by_sample[s_c].append(float(r["dw"]))
        elif r["test"] == "a" and r["dw"]:
            ref_is_dw_by_sample[s_c].append(float(r["dw"]))

    for s in unique_shorts:
        m_s = short_names == s
        ms_r = np.round(col["mean_shift"][m_s], 2)
        ss_r = np.round(col["sigma_shift"][m_s], 2)

        # Sample-level convergence summary
        m_sc = m_s & cen_new_mask_all
        sample_conv_rows.append({
            "sample": s,
            "n_zircons": int(col["n_zircons"][m_s][0]),
            "total_fits": int(m_s.sum()),
            "passed_fits": int(passed_mask[m_s].sum()),
            "unmet_fits": int((~passed_mask[m_s]).sum()),
            "retried_fits": int(retried_mask[m_s].sum()),
            "central_100_passed": int(passed_mask[m_sc].sum()),
            "central_100_retried": int(retried_mask[m_sc].sum()),
            "max_rhat_all": round(float(col["rhat"][m_s].max()), 6),
            "median_rhat_all": round(float(np.median(col["rhat"][m_s])), 6),
            "min_bulk_ess_all": round(float(col["bulk"][m_s].min()), 1),
            "min_tail_ess_all": round(float(col["tail"][m_s].min()), 1),
            "median_seed_range_all": round(float(np.median(col["seed_range"][m_s])), 6),
            "max_seed_range_all": round(float(col["seed_range"][m_s].max()), 6),
            "max_seed_range_central": round(float(col["seed_range"][m_sc].max()), 6),
            "max_start_gap_all": round(float(col["start_gap"][m_s].max()), 6),
            "cross_seed_v2_cells": len(other_dw_by_sample[s]),
            "cross_seed_v2_max_dw": round(max(other_dw_by_sample[s]), 6) if other_dw_by_sample[s] else 0.0,
            "stratified_is_v2_max_dw": round(max(ref_is_dw_by_sample[s]), 6) if ref_is_dw_by_sample[s] else 0.0,
        })

        # 121 grid cells per sample
        idx_s = np.flatnonzero(m_s)
        for i_grid in range(-5, 6):
            u_val = round(i_grid / 50.0, 2)
            for j_grid in range(-5, 6):
                v_val = round(j_grid / 25.0, 2)
                sel = idx_s[(ms_r == u_val) & (ss_r == v_val)]
                if len(sel) != 100:
                    raise RuntimeError(f"Expected 100 boots for {s} ({u_val},{v_val}), got {len(sel)}")
                unmet_sel = sel[~passed_mask[sel]]
                grid_15x121_rows.append({
                    "sample": s,
                    "i_grid": i_grid,
                    "j_grid": j_grid,
                    "mean_shift": u_val,
                    "sigma_shift": v_val,
                    "n_boots": 100,
                    "passed_count": int(passed_mask[sel].sum()),
                    "unmet_count": int(len(unmet_sel)),
                    "retried_count": int(retried_mask[sel].sum()),
                    "unmet_boot_ids": ";".join(str(int(col["bootstrap_idx"][k])) for k in sorted(unmet_sel, key=lambda x: int(col["bootstrap_idx"][x]))),
                    "rhat_median": round(float(np.median(col["rhat"][sel])), 6),
                    "rhat_max": round(float(col["rhat"][sel].max()), 6),
                    "bulk_min": round(float(col["bulk"][sel].min()), 1),
                    "tail_min": round(float(col["tail"][sel].min()), 1),
                    "seed_range_median": round(float(np.median(col["seed_range"][sel])), 6),
                    "seed_range_max": round(float(col["seed_range"][sel].max()), 6),
                    "start_gap_max": round(float(col["start_gap"][sel].max()), 6),
                    "max_chain_share_max": round(float(col["max_chain_share"][sel].max()), 6),
                    "weight_gap_max": round(float(col["weight_gap"][sel].max()), 6),
                    "w_S1_cell_mean": round(float(col["w_S1_mean"][sel].mean()), 6),
                    "w_S2_cell_mean": round(float(col["w_S2_mean"][sel].mean()), 6),
                    "w_S3_cell_mean": round(float(col["w_S3_mean"][sel].mean()), 6),
                })

    atomic_write_csv(EXTRACT_DIR / "r23_sample_convergence_15.csv", list(sample_conv_rows[0].keys()), sample_conv_rows)
    atomic_write_csv(EXTRACT_DIR / "r23_grid_convergence_15x121.csv", list(grid_15x121_rows[0].keys()), grid_15x121_rows)

    # Extract all 142 unmet rows and cross-check against table1_compare_20261225/unresolved_142.csv
    unmet_indices = np.flatnonzero(~passed_mask)
    if len(unmet_indices) != 142:
        raise RuntimeError(f"Expected 142 unmet fits, got {len(unmet_indices)}")
    unmet_indices = unmet_indices[np.lexsort((
        col["bootstrap_idx"][unmet_indices],
        col["sigma_shift"][unmet_indices],
        col["mean_shift"][unmet_indices],
        short_names[unmet_indices],
    ))]

    ref_unres_keys = {
        (r["sample"], int(r["bootstrap_idx"]), round(float(r["mean_shift"]), 2), round(float(r["sigma_shift"]), 2))
        for r in read_csv_dicts(UNRESOLVED_142_CSV)
    }
    extracted_unres_keys = set()
    unmet_rows_out: list[dict] = []
    s12652_unmet_9: list[dict] = []

    for idx in unmet_indices:
        s_u = str(short_names[idx])
        b_u = int(col["bootstrap_idx"][idx])
        u_u = round(float(col["mean_shift"][idx]), 2)
        v_u = round(float(col["sigma_shift"][idx]), 2)
        i_u = int(round(u_u * 50))
        j_u = int(round(v_u * 25))
        key_4 = (s_u, b_u, u_u, v_u)
        extracted_unres_keys.add(key_4)
        psq_ref = psq_by_key.get(key_4)

        rec = {
            "sample": s_u,
            "sample_name": str(sample_names[idx]),
            "n_zircons": int(col["n_zircons"][idx]),
            "bootstrap_idx": b_u,
            "i_grid": i_u,
            "j_grid": j_u,
            "mean_shift": u_u,
            "sigma_shift": v_u,
            "failure": str(col["failure"][idx]),
            "first_failure": str(col["first_failure"][idx]),
            "rhat": round(float(col["rhat"][idx]), 6),
            "bulk": round(float(col["bulk"][idx]), 1),
            "tail": round(float(col["tail"][idx]), 1),
            "seed_range": round(float(col["seed_range"][idx]), 6),
            "sd": round(float(col["sd"][idx]), 6),
            "start_gap": round(float(col["start_gap"][idx]), 6),
            "is_ess": round(float(col["is_ess"][idx]), 1),
            "min_chain_is_ess": round(float(col["min_chain_is_ess"][idx]), 2),
            "max_chain_share": round(float(col["max_chain_share"][idx]), 6),
            "weight_gap": round(float(col["weight_gap"][idx]), 6),
            "mass_gap": round(float(col["mass_gap"][idx]), 6),
            "w_S1_mean": round(float(col["w_S1_mean"][idx]), 6),
            "w_S2_mean": round(float(col["w_S2_mean"][idx]), 6),
            "w_S3_mean": round(float(col["w_S3_mean"][idx]), 6),
            "is_high": round(float(col["is_high"][idx]), 6),
            "is_down": round(float(col["is_down"][idx]), 6),
            "logZ": round(float(col["logZ"][idx]), 4),
            "psq_w_S1": round(float(psq_ref["carbon_psq_w_S1"]), 6) if psq_ref else "",
            "psq_w_S2": round(float(psq_ref["carbon_psq_w_S2"]), 6) if psq_ref else "",
            "psq_w_S3": round(float(psq_ref["carbon_psq_w_S3"]), 6) if psq_ref else "",
            "psq_max_abs_err": round(float(psq_ref["max_abs_err_prod_mc_vs_psq"]), 6) if psq_ref else "",
        }
        unmet_rows_out.append(rec)
        if s_u == "R31370-S12652":
            s12652_unmet_9.append(rec)

    if extracted_unres_keys != ref_unres_keys:
        raise RuntimeError("Mismatch between merged.parquet unmet keys and unresolved_142.csv!")
    if len(s12652_unmet_9) != 9:
        raise RuntimeError(f"Expected 9 unmet cells for R31370-S12652, got {len(s12652_unmet_9)}")

    # Sort s12652_unmet_9 by descending seed_range so the 0.102328 (rhat=1.008063) cell is #1
    s12652_unmet_9.sort(key=lambda r: (-float(r["seed_range"]), -float(r["rhat"]), int(r["bootstrap_idx"])))
    if not (s12652_unmet_9[0]["bootstrap_idx"] == 93 and math.isclose(s12652_unmet_9[0]["rhat"], 1.008063, abs_tol=1e-5)):
        raise RuntimeError(f"Unexpected top unmet cell for R31370-S12652: {s12652_unmet_9[0]}")

    atomic_write_csv(EXTRACT_DIR / "r23_unmet_142_and_s12652_9cells.csv", list(unmet_rows_out[0].keys()), unmet_rows_out)

    # Helper to look up existing prod metrics for any (sample, b, i, j) with b >= 0
    def lookup_prod_cell(short_s: str, b_idx: int, i_g: int, j_g: int) -> dict | None:
        if b_idx < 0:
            return None
        u_g = round(i_g / 50.0, 2)
        v_g = round(j_g / 25.0, 2)
        hit = np.flatnonzero(
            (short_names == short_s)
            & (col["bootstrap_idx"] == b_idx)
            & (np.round(col["mean_shift"], 2) == u_g)
            & (np.round(col["sigma_shift"], 2) == v_g)
        )
        if len(hit) != 1:
            raise RuntimeError(f"Expected 1 row for {(short_s, b_idx, i_g, j_g)}, found {len(hit)}")
        k = int(hit[0])
        psq_ref = psq_by_key.get((short_s, b_idx, u_g, v_g))
        return {
            "prod_passed": bool(col["passed"][k]),
            "prod_retried": bool(col["retried"][k]),
            "prod_failure": str(col["failure"][k]),
            "prod_n_steps": int(col["n_steps"][k]),
            "prod_w_S1_mean": float(col["w_S1_mean"][k]),
            "prod_w_S2_mean": float(col["w_S2_mean"][k]),
            "prod_w_S3_mean": float(col["w_S3_mean"][k]),
            "prod_rhat": float(col["rhat"][k]),
            "prod_bulk": float(col["bulk"][k]),
            "prod_tail": float(col["tail"][k]),
            "prod_seed_range": float(col["seed_range"][k]),
            "prod_start_gap": float(col["start_gap"][k]),
            "prod_max_chain_share": float(col["max_chain_share"][k]),
            "prod_is_high": float(col["is_high"][k]),
            "prod_is_down": float(col["is_down"][k]),
            "prod_logZ": float(col["logZ"][k]),
            "psq_w_S1": float(psq_ref["carbon_psq_w_S1"]) if psq_ref else None,
            "psq_w_S2": float(psq_ref["carbon_psq_w_S2"]) if psq_ref else None,
            "psq_w_S3": float(psq_ref["carbon_psq_w_S3"]) if psq_ref else None,
        }

    # Build deploy/data/r23_target_cells.json covering BOTH Carbon's 15 cells AND Astra's 3 extra diagnostic cells = 18 cells total!
    r23_targets: list[dict] = []

    def add_r23_target(cell_id: str, category: str, short_s: str, b_idx: int, i_g: int, j_g: int, rationale: str) -> None:
        full_n = raw_samples[short_s][0]
        r23_targets.append({
            "cell_id": cell_id,
            "category": category,
            "sample": short_s,
            "sample_name": full_n,
            "n_zircons": int(len(raw_samples[short_s][2])),
            "data_kind": "original" if b_idx < 0 else "bootstrap",
            "bootstrap_idx": b_idx,
            "i_grid": i_g,
            "j_grid": j_g,
            "mean_shift": round(i_g / 50.0, 2),
            "sigma_shift": round(j_g / 25.0, 2),
            "rationale": rationale,
            "prod_reference": lookup_prod_cell(short_s, b_idx, i_g, j_g),
        })

    # 1-4: Carbon + Astra original/central R31370-S12652 cells
    add_r23_target("S12652_orig_c00", "s12652_original", "R31370-S12652", -1, 0, 0,
                   "Carbon + Astra focal unresampled original sample R31370-S12652 at central prior (u=0, v=0)")
    add_r23_target("S12652_b00_c00", "s12652_central", "R31370-S12652", 0, 0, 0,
                   "Carbon canonical central bootstrap b=0 of R31370-S12652 (u=0, v=0)")
    add_r23_target("S12652_b13_c00", "s12652_central", "R31370-S12652", 13, 0, 0,
                   "Carbon historical lowest-acceptance central bootstrap b=13 of R31370-S12652 (u=0, v=0)")
    add_r23_target("S12652_b83_c00", "s12652_central_bimodal_astra", "R31370-S12652", 83, 0, 0,
                   "Astra focal retried-and-passed central cell (is_high=0.590, is_down=0.411) testing two-sided mode balance")

    # 5-13: All 9 unmet grid cells of R31370-S12652 (Astra diagnostic catch + Carbon unmet set)
    for rank_idx, ur in enumerate(s12652_unmet_9, start=1):
        b_u = int(ur["bootstrap_idx"])
        i_u = int(ur["i_grid"])
        j_u = int(ur["j_grid"])
        add_r23_target(
            f"S12652_unmet{rank_idx:02d}_b{b_u:02d}_i{i_u:+d}_j{j_u:+d}",
            "s12652_unmet_9",
            "R31370-S12652",
            b_u,
            i_u,
            j_u,
            f"R31370-S12652 unmet cell #{rank_idx}/9 in merged.parquet: failure='{ur['failure']}', rhat={ur['rhat']}, seed_range={ur['seed_range']}",
        )

    # 14: Astra's sole central (0,0) unmet cell across all 1,500 central fits: SL0929 b=17
    add_r23_target("SL0929_unmet_b17_c00", "sl0929_central_unmet_astra", "SL0929", 17, 0, 0,
                   "Astra catch: sole unmet cell among all 1,500 central (0,0) fits across 15 samples (failure='chainess,chainshare')")

    # 15-18: Carbon + Astra unresampled original sample controls (multimodal/ridge + unimodal control)
    add_r23_target("05FW007_orig_c00", "focus_original", "05FW007", -1, 0, 0,
                   "Carbon + Astra second shape-inflated focal sample 05FW007 unresampled original (u=0, v=0)")
    add_r23_target("SL0929_orig_c00", "focus_original", "SL0929", -1, 0, 0,
                   "Carbon #2 new-table inflation sample SL0929 unresampled original (u=0, v=0)")
    add_r23_target("S12518_orig_c00", "focus_original", "R31354-S12518", -1, 0, 0,
                   "Carbon S3-descent multimodal sample R31354-S12518 unresampled original (u=0, v=0)")
    add_r23_target("100821_3_orig_c00", "unimodal_control_original", "100821-3", -1, 0, 0,
                   "Astra unimodal low-SD control sample 100821-3 (n=111) unresampled original (u=0, v=0)")

    r23_payload = {
        "description": "M-R23 targeted extra-long independent run ladder combining Carbon's 15 cells and Astra's R2.3 diagnostic cells (including all 9 unmet cells of R31370-S12652).",
        "step_ladder": [4352, 33024, 131072],
        "burn_in": 256,
        "n_chains_per_run": 8,
        "fresh_proposals_per_step": 12,
        "independent_base_seeds": [20261226, 20261227, 20261228, 20261229],
        "total_target_cells": len(r23_targets),
        "s12652_unmet_cell_count": len(s12652_unmet_9),
        "total_independent_runs": len(r23_targets) * 3 * 4,
        "targets": r23_targets,
    }
    atomic_write_json(DEPLOY_DATA_DIR / "r23_target_cells.json", r23_payload)
    atomic_write_json(EXTRACT_DIR / "r23_target_cells_copy.json", r23_payload)

    # Also build deploy/data/m13_conditions_30.json (exact 30 paired conditions for M-R13: 15 original b=-1 central + 15 representative bootstrap/shift cells)
    rep_boot_specs = [
        ("R31370-S12652", 83, 0, 0, "multimodal", "Astra/Carbon central bimodal cell (is_high=0.59, is_down=0.41)"),
        ("R31370-S12652", 28, 1, -5, "multimodal", "Pilot multiseed benchmark cell (u=+0.02, v=-0.20)"),
        ("05FW007", 0, 0, 0, "multimodal", "Focal inflated sample central bootstrap b=0"),
        ("05FW007", 28, 1, -5, "multimodal", "Focal inflated sample shifted cell (u=+0.02, v=-0.20)"),
        ("05FW008", 0, 0, 0, "local_trap", "All-Jurassic grain sample (old stretch zero-mass trap control)"),
        ("R31354-S12518", 0, 0, 0, "multimodal", "S3-descent multimodal sample central bootstrap b=0"),
        ("R31370-S12654", 0, 0, 0, "multimodal", "S3-descent sample central bootstrap b=0"),
        ("SL0929", 0, 0, 0, "curved_ridge", "High soft-inflation Songliao sample central bootstrap b=0"),
        ("SL0930", 0, 0, 0, "curved_ridge", "Curved S1-S2 ridge Songliao sample central bootstrap b=0"),
        ("SL0931", 0, 0, 0, "curved_ridge", "Bimodal cratonic Songliao sample central bootstrap b=0"),
        ("R31370-S12650", 0, 0, 0, "curved_ridge", "Interior S1-S2 soft-ridge sample central bootstrap b=0"),
        ("100821-1", 0, 0, 0, "unimodal", "Well-behaved unimodal NCC sample central bootstrap b=0"),
        ("100821-3", 0, 0, 0, "unimodal", "Well-behaved unimodal n=111 NCC sample central bootstrap b=0"),
        ("SL0932", 0, 0, 0, "unimodal", "Craton-dominated unimodal sample central bootstrap b=0"),
        ("R31354-S12519", 0, 0, 0, "unimodal", "Arc-dominated unimodal sample central bootstrap b=0"),
    ]
    sample_regime_map = {
        "100821-1": "unimodal",
        "100821-3": "unimodal",
        "SL0932": "unimodal",
        "R31354-S12519": "unimodal",
        "R31370-S12651": "unimodal",
        "R31370-S12653": "unimodal",
        "SL0929": "curved_ridge",
        "SL0930": "curved_ridge",
        "SL0931": "curved_ridge",
        "R31370-S12650": "curved_ridge",
        "05FW008": "local_trap",
        "05FW007": "multimodal",
        "R31370-S12652": "multimodal",
        "R31354-S12518": "multimodal",
        "R31370-S12654": "multimodal",
    }
    m13_conditions: list[dict] = []
    for idx_c, s in enumerate(unique_shorts):
        m13_conditions.append({
            "cond_id": f"C{idx_c:02d}_orig_{s}",
            "sample": s,
            "sample_name": raw_samples[s][0],
            "n_zircons": int(len(raw_samples[s][2])),
            "bootstrap_idx": -1,
            "i_grid": 0,
            "j_grid": 0,
            "mean_shift": 0.0,
            "sigma_shift": 0.0,
            "regime": sample_regime_map[s],
            "note": f"Unresampled original sample {s} at central prior (0,0)",
            "prod_reference": None,
        })
    for off_c, (s, b_c, i_c, j_c, reg_c, note_c) in enumerate(rep_boot_specs, start=15):
        m13_conditions.append({
            "cond_id": f"C{off_c:02d}_b{b_c:02d}_{s}",
            "sample": s,
            "sample_name": raw_samples[s][0],
            "n_zircons": int(len(raw_samples[s][2])),
            "bootstrap_idx": b_c,
            "i_grid": i_c,
            "j_grid": j_c,
            "mean_shift": round(i_c / 50.0, 2),
            "sigma_shift": round(j_c / 25.0, 2),
            "regime": reg_c,
            "note": note_c,
            "prod_reference": lookup_prod_cell(s, b_c, i_c, j_c),
        })
    atomic_write_json(DEPLOY_DATA_DIR / "m13_conditions_30.json", {
        "total_conditions": len(m13_conditions),
        "seeds_index": [0, 1, 2, 3],
        "isir_base_seeds": [20260609, 20261225, 20261226, 20261227],
        "stretch_walkers": 64,
        "stretch_steps_full": 15000,
        "stretch_burnin_full": 3000,
        "stretch_steps_short": 5000,
        "stretch_burnin_short": 1000,
        "conditions": m13_conditions,
    })

    # -------------------------------------------------------------------------
    # D. Write Markdown Summary & SHA-256 Manifests
    # -------------------------------------------------------------------------
    s12652_c = r15_focus_json["R31370-S12652__central_100"]
    fw007_c = r15_focus_json["05FW007__central_100"]
    med_prior_pct = 100.0 * float(np.median(prior_shares_15))

    unmet_md_lines = [
        "| # | b | (u, v) | failure | R-hat | bulk ESS | tail ESS | seed_range | max_chain_share | w_S1 | w_S2 | w_S3 | 1D-PSQ max err |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx_u, ur in enumerate(s12652_unmet_9, start=1):
        psq_str = f"{ur['psq_max_abs_err']:.6f}" if ur["psq_max_abs_err"] != "" else "—"
        unmet_md_lines.append(
            f"| {idx_u} | {ur['bootstrap_idx']} | ({ur['mean_shift']:+.2f}, {ur['sigma_shift']:+.2f}) | `{ur['failure']}` | "
            f"{ur['rhat']:.6f} | {ur['bulk']:.1f} | {ur['tail']:.1f} | {ur['seed_range']:.6f} | "
            f"{ur['max_chain_share']:.6f} | {ur['w_S1_mean']:.4f} | {ur['w_S2_mean']:.4f} | {ur['w_S3_mean']:.4f} | {psq_str} |"
        )

    summary_md = f"""# Zero-Compute Extraction Summary (`extract_existing.py`)

- **Source production table**: `prod_sampler/results/full_paperE1/merged.parquet` (`181,500` rows × `130` columns, `{MERGED_PQ.stat().st_size:,}` bytes)
- **Historical GPU archive**: `dz-bayes-uq/data/grains_bayes_gpu.parquet` (`181,500` rows × `33` columns, `{OLD_GPU_PQ.stat().st_size:,}` bytes)
- **Verified raw grain ages**: `15` samples, `{total_grains}` total zircon grains (100% `<f8` SHA-256 match to `merged.parquet` metadata)

## 1. R1.4 & R1.6 — Implementation, Precision, Memory, Wall-Clock & Per-Fit Seeding
- **Original GPU Stretch Sampler**: Single NVIDIA L20 (`48 GB` card capacity), `B = 3,000` fits/batch (`75` batches), `64 walkers × 5,000 steps` (`burn_in = 1,000, thin = 4` -> `64,000` states/fit), **`float64` compute + `float32` `Wsamp` cache (`2.304 GB`) cast back to `float64` `Wf` (`4.608 GB`)** (deterministic tensor lower bound `6.91–7.7 GB`; actual peak CUDA VRAM not logged), total wall-clock `4,475 s` (`4,472 s` across 15 samples + `~3 s` merge/rounding, `40.56 fits/s`). Bootstrap seeded per `(sample, b)` via `SHA-1`, **MCMC seeded per batch (`seed = 20260609`)**, stationary distribution equivalence only.
- **Revised CPU `i-SIR+RW` Production Sampler**: Pure `float64` end-to-end, `8 chains × 4,352 steps` (`burn_in = 256, thin = 1`, `12` fresh proposals/step + RW every 8th step) + gated independent redo `33,024 steps` (`{int(retried_mask.sum())}` retries = `{100*retried_mask.mean():.4f}%`, `{int(passed_mask.sum())}` passed = `{100*passed_mask.mean():.5f}%`, `{int((~passed_mask).sum())}` retained `unmet` = `{100*(~passed_mask).mean():.5f}%`). Measured M5 Max (12 workers) wall-clock = **`{log_times['total_wall_s']:.2f} s` (`{log_times['total_wall_s']/3600:.4f} h`)**, cumulative **`{total_cpu_s/3600:.4f} CPU-h`** (`{first_cpu_s/3600:.3f} CPU-h` first pass + `{extra_cpu_s/3600:.3f} CPU-h` redo + `{bank_cpu_s/3600:.3f} CPU-h` warm bank), max single-worker RSS = **`{max_worker_rss_mib:.2f} MiB`** (12-worker high-water sum = **`{sum_worker_rss_gib:.3f} GiB`**). Seeded **per fit & per chain** via 128-bit `SHA-256` (`replay_n = 153`, `replay_max_diff = 0.0`).

## 2. R1.5 Descriptive & R1.2 Baseline — Shape Mechanism & Variance Decomposition
- **Coupled 11×11 Shape-Prior Variance Share**: 15-sample median share of between-fit variance = **`{med_prior_pct:.4f}%`** (`{sum(x < 0.03 for x in prior_shares_15)}/15` samples `< 3%`).
- **Fig. 5 Clarification**: The `sigma_S2` value (`38.35 Myr` old -> `{fig5_medians['new_15sample_central_medians']['sig_S2']:.2f} Myr` new) is the **15-sample cross-sample median** at `(0,0)`, not a sample-specific causal metric.
- **`R31370-S12652` ($n=91$, central inflation `7.3138×` vs fixed EM `0.029841`)**: Driven primarily by bimodal `mu_S1` jump (`130 -> {s12652_c['high_mode_subset']['mu_S1']:.2f} Ma` in `{s12652_c['high_mode_fits_ge_0p5']}/100` central fits; overall central mean `{s12652_c['new_mu_S1_mean']:.2f} Ma`, `sig_S2` mean `{s12652_c['new_sig_S2_mean']:.2f} Myr`). Across central fits, `mu_S1_mean` alone explains **`R^2 = {100*s12652_c['R2_d_on_mu_S1']:.2f}%`** of `d = (w_S1 - w_S2)/sqrt(2)` (full grid **`{100*r15_focus_json['R31370-S12652__full_12100']['R2_d_on_mu_S1']:.2f}%`**), whereas adding `sig_S2_mean` adds only **`ΔR^2 = +{100*s12652_c['delta_R2_sig_S2_given_mu_S1']:.2f}%`**.
- **`05FW007` ($n=57$, central inflation `1.7885×`; note `SL0929` is `1.9368×`)**: Tightly anti-coupled ridge (`r(mu_S1, sig_S2) = {fw007_c['r_mu_S1_sig_S2']:+.4f}`). In low-`mu_S1` fits (`{fw007_c['low_mode_subset']['count']}/100`, `mu_S1 = {fw007_c['low_mode_subset']['mu_S1']:.2f} Ma`), `S2` broadens to `sig_S2 = {fw007_c['low_mode_subset']['sig_S2']:.2f} Myr`; in high-`mu_S1` fits (`{fw007_c['high_mode_subset']['count']}/100`, `mu_S1 = {fw007_c['high_mode_subset']['mu_S1']:.2f} Ma`), `sig_S2` relaxes back to `{fw007_c['high_mode_subset']['sig_S2']:.2f} Myr` (`R^2(d | mu_S1) = {100*fw007_c['R2_d_on_mu_S1']:.2f}%`, `ΔR^2(sig_S2 | mu_S1) = +{100*fw007_c['delta_R2_sig_S2_given_mu_S1']:.2f}%`).

## 3. R2.3 Existing Convergence & Astra's 9 Unmet Cells of `R31370-S12652`
- **Global (`181,500` fits)**: **`181,500 / 181,500` (`100%`) have `R-hat < 1.01`** (median `{float(np.median(col['rhat'])):.6f}`, max `{float(col['rhat'].max()):.6f}`) and **`100%` have `bulk ESS >= 400`** (min `{float(col['bulk'].min()):.1f}`, median `{float(np.median(col['bulk'])):.1f}`); median 8-chain `seed_range = {float(np.median(col['seed_range'])):.6f}`.
- **`R31370-S12652` (`12,100` fits)**: Central `(0,0)` passed **`100/100`** (`max R-hat = 1.001920`, `max seed_range = 0.018610`); cross-base-seed validation (`20260609` vs `20261225`, 18 cells) `max |Δw| = 0.003472`. Full grid passed `12,091 / 12,100` (`99.9256%`), with **9 unmet cells** exported to `deploy/data/r23_target_cells.json`:

{chr(10).join(unmet_md_lines)}
"""
    atomic_write_text(EXTRACT_DIR / "EXTRACT_SUMMARY.md", summary_md)

    # Write SHA-256 manifests for extract/ and deploy/data/
    extract_files = sorted(p for p in EXTRACT_DIR.iterdir() if p.is_file() and p.name != "EXTRACT_SHA256SUMS.txt")
    atomic_write_text(
        EXTRACT_DIR / "EXTRACT_SHA256SUMS.txt",
        "".join(f"{sha256_file(p)}  {p.name}\n" for p in extract_files),
    )

    data_files = sorted(
        p for p in DEPLOY_DATA_DIR.rglob("*")
        if p.is_file() and p.name != "DATA_SHA256SUMS.txt"
    )
    atomic_write_text(
        DEPLOY_DATA_DIR / "DATA_SHA256SUMS.txt",
        "".join(f"{sha256_file(p)}  {p.relative_to(DEPLOY_DATA_DIR).as_posix()}\n" for p in data_files),
    )
    print(f"[extract_existing] OK: wrote {len(extract_files)} files in extract/ and {len(data_files)} files in deploy/data/")


if __name__ == "__main__":
    main()
