#!/usr/bin/env python3
"""Merge, Verify & Atomic Publish script (`code/merge_results.py`) for Paper E Option 4 Suite.

Runs under Cluster Python #1 (NO pandas/torch/emcee).
Two-phase atomic verification & publication across all 6 modules:
  - Phase 1 (In-memory verification & summary construction — ZERO final files written):
    * Verifies rank manifests (payload_sha256, code_sha256, smoke mode, world_size, rank 0..W-1).
    * Enforces positive written_rows => existing shard Parquet with matching SHA-256 & row count.
    * Enforces strict uniform Parquet schema across all shards of each module.
    * Verifies exact expected task-key set equality (0 missing, 0 extra, 0 duplicates).
    * Verifies all auxiliary artifacts (45 M-R11 traces & 60 M-R21 PPC curves in formal mode;
      3 traces & 4 PPC curves in smoke mode) including SHA-256 and numeric finiteness.
    * Validates every row's required numeric columns (excluding only explicit model-specific
      placeholder NaNs), simplex closure (3-way or 4-way S1/J/S2/S3 for M3), quantile ordering,
      status/failure consistency, and exact gate_v2 recomputation.
    * Retains all scientific `unmet` fits (e.g., R23 short-rung diagnostic runs) and reports
      scientific gating separately from compute integrity.
  - Phase 2 (Atomic publication):
    * Atomically writes `{mod}_merged.parquet`, `summary/*.csv`, and `summary/SUITE_SUMMARY.json`
      via same-directory unique temp files + fsync + os.replace.
    * Atomically publishes `RESULTS_SHA256SUMS.txt` LAST over ONLY this run's verified files
      (explicitly excluding `results/smoke/` and any stale/untracked files).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from core_sampler import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    EVENTS,
    SQRT2,
    _fsync_dir,
    _tmp_sibling,
    ages_fingerprint,
    atomic_write_text,
    current_code_sha256,
    current_data_sha256,
    current_payload_sha256,
    gate_v2,
    get_sample_ages,
    hash_task_keys,
    is_valid_sha256_hex,
    isir_core_columns,
    list_required_data_files,
    load_Cluster_Samples,
    sha256_file,
    suite_metadata,
    utc_now,
)
from run_mr11 import build_groups as mr11_build_groups
from run_mr12_15 import build_tasks as mr12_build_tasks
from run_mr21 import AGE_WINDOWS, MR21_COLUMN_SET, build_tasks as mr21_build_tasks
from run_mr22 import build_groups as mr22_build_groups
from run_mr23 import build_tasks as mr23_build_tasks, load_r23_spec

MODULE_IDS = {
    "mr11": "M_R11",
    "mr12_15": "M_R12_15",
    "mr13": "M_R13",
    "mr21": "M_R21",
    "mr22": "M_R22",
    "mr23": "M_R23",
}

EXPECTED_FULL_COUNTS = {
    "mr11": 3045,
    "mr12_15": 6120,
    "mr13": 360,
    "mr21": 4560,
    "mr22": 36375,
    "mr23": 216,
}

EXPECTED_SMOKE_COUNTS = {
    "mr11": 3,
    "mr12_15": 4,
    "mr13": 6,
    "mr21": 4,
    "mr22": 3,
    "mr23": 2,
}

RANK_MANIFEST_RE = re.compile(r"^rank_(\d+)_of_(\d+)\.json$")
SHARD_PARQUET_RE = re.compile(r"^shard_(\d+)_of_(\d+)\.parquet$")

MR12_NONFIXED_NAN_COLS = frozenset({
    "em_w_S1",
    "em_w_S2",
    "em_w_S3",
    "em_d",
    "quad_logZ",
    "quad_w_S1_mean",
    "quad_w_S2_mean",
    "quad_w_S3_mean",
    "quad_w_S1_std",
    "quad_w_S2_std",
    "quad_w_S3_std",
    "quad_d_mean",
    "quad_d_std",
    "quad_eig1_sd",
    "quad_angle_deg",
    "quad64_vs_96_max_diff",
    "isir_vs_quad64_max_w_diff",
})

MR13_NONISIR_NAN_COLS = frozenset({
    "isir_is_primary",
    "isir_is_not_primary",
    "isir_ess_primary",
    "isir_ess_not_primary",
    "isir_rhat",
    "isir_bulk",
    "isir_tail",
    "isir_seed_range",
    "isir_sd",
    "isir_start_gap",
    "isir_is_ess",
    "isir_max_share",
    "isir_min_chain_is_ess",
    "isir_max_chain_share",
    "isir_weight_gap",
    "isir_mass_gap",
    "isir_d_rhat",
    "isir_d_bulk",
    "isir_d_tail",
    "isir_d_seed_range",
})

MR13_PAIR_NUM_SUFFIXES = (
    "wasserstein1_d",
    "signed_dd",
    "abs_dd",
    "sd_diff",
    "abs_sd_diff",
    "q05_diff",
    "q95_diff",
    "max_endpoint_abs_diff",
    "ci90_width_diff",
    "abs_ci90_width_diff",
    "eig1_ratio",
    "axis_angle_deg",
)

MR21_NON_BIMODAL_NAN_COLS = frozenset({"eta_3a_mean", "mu_3a_mean", "mu_3b_mean"})
MR21_NON_M3_NAN_COLS = frozenset({
    "mu_J_mean",
    "mu_J_std",
    "sig_J_mean",
    "sig_J_std",
    "seed_range_J",
    "sd_J",
    "rhat_J",
    "bulk_J",
    "tail_J",
    "start_gap_J",
})
MR21_BOOT_PPC_NAN_COLS = frozenset(
    {
        "ppc_ks_obs",
        "ppc_ks_rep_mean",
        "ppc_sim95_band_halfwidth",
        "ppc_ks_pvalue",
        "ppc_kuiper_obs",
        "ppc_kuiper_pvalue",
        "ppc_wasserstein1_Ma",
        "ppc_wasserstein1_rep_mean_Ma",
        "ppc_likeness_full_bw20",
        "ppc_likeness_young_bw10",
    }
    | {
        f"win_{w_name}_{suf}"
        for w_name, _, _ in AGE_WINDOWS
        for suf in ("pred_mean", "pred_q05", "pred_q95")
    }
)

PPC_CURVE_REQUIRED_COLS = (
    "sample",
    "model",
    "age_Ma",
    "ecdf_obs",
    "cdf_pred_mean",
    "ecdf_pw_q025",
    "ecdf_pw_q975",
    "ecdf_sim95_lo",
    "ecdf_sim95_hi",
    "pdf_analytic_mean",
    "kde_obs_bw20",
    "kde_pred_bw20",
)

CRITICAL_ISIR_DIAG_COLS = frozenset({
    "rhat",
    "bulk",
    "tail",
    "sd",
    "seed_range",
    "start_gap",
    "weight_gap",
    "mass_gap",
    "is_ess",
    "max_share",
    "min_chain_is_ess",
    "max_chain_share",
    "d_mean",
    "d_std",
    "d_q05",
    "d_q50",
    "d_q95",
    "d_rhat",
    "d_bulk",
    "d_tail",
    "d_seed_range",
})

CORE_3W_GATED_COLS = frozenset(isir_core_columns(("S1", "S2", "S3"), gated=True))
CORE_3W_UNGATED_COLS = frozenset(isir_core_columns(("S1", "S2", "S3"), gated=False))

MR13_REQUIRED_COLS = (
    frozenset({
        "n_retained_states",
        "acceptance_fraction",
        "wall_full_s",
        "wall_5k_s",
        "w_S1_mean",
        "w_S2_mean",
        "w_S3_mean",
        "w_S1_std",
        "w_S2_std",
        "w_S3_std",
        "w_S1_q05",
        "w_S1_q95",
        "w_S2_q05",
        "w_S2_q95",
        "w_S3_q05",
        "w_S3_q95",
        "mu_S1_mean",
        "mu_S2_mean",
        "mu_S3_mean",
        "sig_S1_mean",
        "sig_S2_mean",
        "sig_S3_mean",
        "mc_high",
        "mc_down",
        "d_mean",
        "d_std",
        "d_q05",
        "d_q50",
        "d_q95",
        "d_ci90_width",
        "D_diff_mean",
        "D_diff_std",
        "D_diff_q05",
        "D_diff_q50",
        "D_diff_q95",
        "D_diff_ci90_width",
        "d_short5k_mean",
        "d_short5k_std",
        "cov_lam1",
        "cov_lam2",
        "cov_lam3",
        "cov_eig1_sd",
        "cov_anisotropy",
        "cov_angle_S1S2_deg",
        "cov_v1_w1",
        "cov_v1_w2",
        "cov_v1_w3",
        "d_quant201_json",
        "module",
        "cond_id",
        "regime",
        "sample",
        "sample_name",
        "data_kind",
        "bootstrap_idx",
        "n_zircons",
        "ages_sha256_16",
        "i_grid",
        "j_grid",
        "mean_shift",
        "sigma_shift",
        "seed_idx",
        "log_post_parity_max_diff",
        "rank",
        "world_size",
        "sampler",
        "seed_hex",
        "isir_passed",
        "isir_retried",
        "isir_failure",
        "isir_first_failure",
        "isir_primary",
    })
    | MR13_NONISIR_NAN_COLS
    | frozenset(
        f"pair_{tag}_{s}"
        for tag in ("pt_vs_emcee", "isir_vs_emcee", "isir_vs_pt")
        for s in (*MR13_PAIR_NUM_SUFFIXES, "aniso_qualified")
    )
)

REQUIRED_MODULE_COLUMNS: dict[str, frozenset[str]] = {
    "mr11": CORE_3W_GATED_COLS
    | frozenset({
        "module",
        "data_kind",
        "bootstrap_idx",
        "n_zircons",
        "ages_sha256_16",
        "alpha",
        "mean_shift",
        "sigma_shift",
        "base_seed",
        "bank_s",
        "rank",
        "world_size",
    }),
    "mr12_15": CORE_3W_GATED_COLS
    | MR12_NONFIXED_NAN_COLS
    | frozenset({
        "module",
        "experiment",
        "arm",
        "active_dim",
        "data_kind",
        "bootstrap_idx",
        "n_full",
        "m_zircons",
        "n_zircons",
        "ages_sha256_16",
        "base_seed",
        "rank",
        "world_size",
    }),
    "mr13": MR13_REQUIRED_COLS,
    "mr21": MR21_COLUMN_SET,
    "mr22": CORE_3W_GATED_COLS
    | frozenset({
        "module",
        "data_kind",
        "bootstrap_idx",
        "n_zircons",
        "ages_sha256_16",
        "u1_shift",
        "u2_shift",
        "u3_shift",
        "sigma_shift",
        "prior_mu1_center_Ma",
        "prior_mu2_center_Ma",
        "prior_gap_S2_minus_S1_Ma",
        "posterior_gap_S2_minus_S1_Ma",
        "base_seed",
        "bank_s",
        "rank",
        "world_size",
    }),
    "mr23": CORE_3W_UNGATED_COLS
    | frozenset({
        "module",
        "cell_id",
        "category",
        "sample",
        "sample_name",
        "data_kind",
        "bootstrap_idx",
        "n_zircons",
        "ages_sha256_16",
        "i_grid",
        "j_grid",
        "mean_shift",
        "sigma_shift",
        "ladder_steps",
        "rep_idx",
        "base_seed",
        "passed",
        "failure",
        "bank_s",
        "prod_prev_passed",
        "prod_prev_failure",
        "prod_prev_rhat",
        "prod_prev_seed_range",
        "max_abs_diff_vs_prod",
        "max_abs_diff_vs_psq",
        "peak_rss_bytes",
        "rank",
        "world_size",
    }),
}

KNOWN_SUMMARY_CSVS = (
    "mr11_dirichlet_summary_15.csv",
    "mr12_scaling_curves.csv",
    "mr12_scaling_slopes.csv",
    "mr15_ablation_summary.csv",
    "mr14_cpu_timing_benchmark.csv",
    "mr13_pairwise_by_seed.csv",
    "mr13_soft_validation_summary.csv",
    "mr21_ppc_and_alt_models_15.csv",
    "mr21_ppc_curves_all.csv",
    "mr22_response_surface_15x25.csv",
    "mr22_indep_shift_summary_15.csv",
    "mr23_longrun_ladder_summary.csv",
)

CsvSpec = tuple[str, list[str], list[dict]]


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def grade_sd(sd_val: float) -> str:
    if sd_val < 0.03:
        return "hard"
    if sd_val > 0.10:
        return "very soft"
    return "soft"


def summarize_gate_outcomes(rows: list[dict]) -> dict[str, object]:
    total = len(rows)
    passed = sum(1 for r in rows if bool(r["passed"]))
    unmet = total - passed
    reason_counts: Counter[str] = Counter()
    for r in rows:
        if not bool(r["passed"]):
            for tag in str(r["failure"]).split(","):
                if tag:
                    reason_counts[tag] += 1
    return {
        "total_fits": total,
        "gate_passed": passed,
        "gate_unmet": unmet,
        "gate_pass_rate": round(passed / max(total, 1), 6),
        "unmet_reason_counts": dict(sorted(reason_counts.items())),
    }


# -----------------------------------------------------------------------------
# Phase 1A: Strict Shard, Manifest, Provenance, Key-Set & Row Verification
# -----------------------------------------------------------------------------

AuxBlobMap = dict[str, tuple[Path, str, bytes]]


def _module_row_key_extractor(mod_name: str):
    if mod_name == "mr11":
        return lambda r: (str(r["sample"]), int(r["bootstrap_idx"]), round(float(r["alpha"]), 1))
    if mod_name == "mr12_15":
        return lambda r: (str(r["arm"]), str(r["sample"]), int(r["m_zircons"]), int(r["bootstrap_idx"]))
    if mod_name == "mr13":
        return lambda r: (str(r["cond_id"]), str(r["sampler"]), int(r["seed_idx"]))
    if mod_name == "mr21":
        return lambda r: (str(r["sample"]), str(r["alt_model"]), int(r["bootstrap_idx"]))
    if mod_name == "mr22":
        return lambda r: (
            str(r["sample"]),
            int(r["bootstrap_idx"]),
            round(float(r["u1_shift"]), 2),
            round(float(r["u2_shift"]), 2),
        )
    if mod_name == "mr23":
        return lambda r: (str(r["cell_id"]), int(r["ladder_steps"]), int(r["base_seed"]))
    raise ValueError(f"Unknown module {mod_name}")


def _expected_rank_keys_and_aux(
    mod_name: str,
    rank: int,
    world: int,
    sample_keys: list[str],
    data_dir: Path,
    smoke: bool,
    mr13_has_emcee: bool,
) -> tuple[list[list[object]], list[str]]:
    """Reproduce exact per-rank task-key list (for task_keys_sha256) and per-rank aux file list."""
    if mod_name == "mr11":
        my_groups = mr11_build_groups(sample_keys, smoke=smoke)[rank::world]
        keys = [[s, int(b), round(float(a), 1)] for s, b, alphas in my_groups for a in alphas]
        aux = [
            f"traces/{s}_bminus1_a{float(a):.1f}.npz"
            for s, b, alphas in my_groups
            if int(b) == -1
            for a in alphas
        ]
        return keys, aux

    if mod_name == "mr12_15":
        my_tasks = mr12_build_tasks(smoke=smoke)[rank::world]
        keys = [[arm, s, int(m_sz), int(b)] for arm, s, m_sz, b in my_tasks]
        return keys, []

    if mod_name == "mr13":
        spec = json.loads((data_dir / "m13_conditions_30.json").read_text(encoding="utf-8"))
        if smoke:
            cond_map = {c["sample"]: c for c in spec["conditions"] if int(c["bootstrap_idx"]) == -1}
            all_pairs = [(cond_map["R31370-S12652"], 0), (cond_map["05FW007"], 0)]
        else:
            all_pairs = [(c, int(si)) for c in spec["conditions"] for si in spec["seeds_index"]]
        my_pairs = all_pairs[rank::world]
        samplers = ("isir_rw", "pytorch_stretch_cpu", "emcee") if mr13_has_emcee else ("isir_rw", "pytorch_stretch_cpu")
        keys = [[str(c["cond_id"]), smp, int(si)] for c, si in my_pairs for smp in samplers]
        return keys, []

    if mod_name == "mr21":
        my_tasks = mr21_build_tasks(sample_keys, smoke=smoke)[rank::world]
        keys = [[s, m_name, int(b)] for s, m_name, b in my_tasks]
        aux = [f"curves/ppc_curve_{s}_{m_name}.csv" for s, m_name, b in my_tasks if int(b) == -1]
        return keys, aux

    if mod_name == "mr22":
        my_groups = mr22_build_groups(sample_keys, smoke=smoke)[rank::world]
        keys = [[s, int(b), round(float(u1), 2), round(float(u2), 2)] for s, b, cells in my_groups for u1, u2 in cells]
        return keys, []

    if mod_name == "mr23":
        spec = load_r23_spec(data_dir)
        my_tasks = mr23_build_tasks(spec, smoke=smoke)[rank::world]
        keys = [[str(tgt["cell_id"]), int(n_steps), int(base_seed)] for tgt, n_steps, base_seed, _ in my_tasks]
        return keys, []

    raise ValueError(f"Unknown module {mod_name}")


def _verify_required_columns(mod_name: str, col_set: set[str], context: str) -> None:
    req_cols = REQUIRED_MODULE_COLUMNS[mod_name]
    if mod_name != "mr13" and not (CRITICAL_ISIR_DIAG_COLS <= col_set):
        miss_diag = sorted(CRITICAL_ISIR_DIAG_COLS - col_set)
        raise RuntimeError(f"[{mod_name}] Missing critical diagnostic columns in {context}: {miss_diag}")
    if col_set != req_cols:
        missing = sorted(req_cols - col_set)
        extra = sorted(col_set - req_cols)
        raise RuntimeError(
            f"[{mod_name}] Column schema mismatch in {context}: missing={missing[:15]}, unexpected={extra[:15]}"
        )


def load_and_verify_module_shards(
    mod_dir: Path,
    mod_name: str,
    expected_total: int,
    smoke: bool,
    data_dir: Path | None = None,
    allow_mac_mr13_2way: bool = False,
    verified_input_digests: dict[Path, str] | None = None,
) -> tuple[pa.Table, list[dict], list[Path], AuxBlobMap]:
    if not mod_dir.exists():
        raise RuntimeError(f"[{mod_name}] Missing module directory {mod_dir}")

    eff_data_dir = (data_dir or DEFAULT_DATA_DIR).resolve()
    exp_mod_id = MODULE_IDS[mod_name]
    exp_payload_sha = current_payload_sha256()
    if exp_payload_sha != "UNBUILT_LOCAL" and not is_valid_sha256_hex(exp_payload_sha):
        raise RuntimeError(f"[{mod_name}] Invalid current payload_sha256={exp_payload_sha!r}")
    exp_code_sha = current_code_sha256()
    if not is_valid_sha256_hex(exp_code_sha):
        raise RuntimeError(f"[{mod_name}] Invalid current code_sha256={exp_code_sha!r}")
    exp_data_sha = current_data_sha256(eff_data_dir)
    if not is_valid_sha256_hex(exp_data_sha):
        raise RuntimeError(f"[{mod_name}] Invalid current data_sha256={exp_data_sha!r}")

    sample_keys = sorted(load_Cluster_Samples(eff_data_dir).keys())
    key_fn = _module_row_key_extractor(mod_name)

    cand_jsons = sorted(mod_dir.glob("rank_*.json"))
    if not cand_jsons:
        raise RuntimeError(f"[{mod_name}] No rank completion manifests found in {mod_dir}")

    parsed_manifests: list[tuple[int, int, Path, str, dict]] = []
    for p in cand_jsons:
        m_re = RANK_MANIFEST_RE.match(p.name)
        if not m_re:
            raise RuntimeError(f"[{mod_name}] Malformed rank manifest filename: {p.name}")
        f_rank, f_world = int(m_re.group(1)), int(m_re.group(2))
        raw_json = p.read_bytes()
        json_sha = hashlib.sha256(raw_json).hexdigest()
        m_obj = json.loads(raw_json.decode("utf-8"))
        if not isinstance(m_obj, dict):
            raise RuntimeError(f"[{mod_name}] Manifest {p} is not a JSON object")
        parsed_manifests.append((f_rank, f_world, p, json_sha, m_obj))

    worlds = {fw for _, fw, _, _, _ in parsed_manifests} | {int(m["world_size"]) for _, _, _, _, m in parsed_manifests}
    if len(worlds) != 1:
        raise RuntimeError(f"[{mod_name}] Mixed world_size across manifests in {mod_dir}: {sorted(worlds)}")
    world = next(iter(worlds))

    seen_ranks = [fr for fr, _, _, _, _ in parsed_manifests]
    if sorted(seen_ranks) != list(range(world)):
        missing = sorted(set(range(world)) - set(seen_ranks))
        dups = sorted({r for r in seen_ranks if seen_ranks.count(r) > 1})
        raise RuntimeError(
            f"[{mod_name}] Invalid rank coverage for world_size={world}: missing={missing[:10]}, duplicates={dups[:10]}"
        )

    # Reject any stray shard_*.parquet from a different world_size in mod_dir
    for sp in sorted(mod_dir.glob("shard_*.parquet")):
        s_re = SHARD_PARQUET_RE.match(sp.name)
        if not s_re or int(s_re.group(2)) != world:
            raise RuntimeError(f"[{mod_name}] Stale or mismatched shard file present: {sp.name} (expected world={world})")

    total_declared_rows = sum(int(m.get("written_rows", -1)) for _, _, _, _, m in parsed_manifests)
    mr13_has_emcee = True
    if mod_name == "mr13" and allow_mac_mr13_2way and total_declared_rows == (expected_total * 2) // 3:
        mr13_has_emcee = False

    tables: list[pa.Table] = []
    verified_files: list[Path] = []
    aux_blobs: AuxBlobMap = {}
    manifest_rows = 0

    for f_rank, _, p_json, json_sha, m in sorted(parsed_manifests, key=lambda x: x[0]):
        if m.get("module") != exp_mod_id:
            raise RuntimeError(f"[{mod_name}] rank {f_rank} module={m.get('module')!r} != {exp_mod_id!r}")
        if int(m.get("rank", -1)) != f_rank or int(m.get("world_size", -1)) != world:
            raise RuntimeError(f"[{mod_name}] rank {f_rank} header mismatch in {p_json.name}")
        if m.get("smoke") is not bool(smoke):
            raise RuntimeError(f"[{mod_name}] rank {f_rank} smoke={m.get('smoke')!r} != expected {bool(smoke)}")
        if m.get("payload_sha256") != exp_payload_sha or m.get("payload_sha256") == ("0" * 64):
            raise RuntimeError(
                f"[{mod_name}] rank {f_rank} stale/invalid payload_sha256={m.get('payload_sha256')!r} != current {exp_payload_sha!r}"
            )
        if not is_valid_sha256_hex(m.get("code_sha256")) or m.get("code_sha256") != exp_code_sha:
            raise RuntimeError(
                f"[{mod_name}] rank {f_rank} stale/invalid code_sha256={m.get('code_sha256')!r} != current {exp_code_sha!r}"
            )
        if not is_valid_sha256_hex(m.get("data_sha256")) or m.get("data_sha256") != exp_data_sha:
            raise RuntimeError(
                f"[{mod_name}] rank {f_rank} stale/invalid data_sha256={m.get('data_sha256')!r} != current {exp_data_sha!r}"
            )

        exp_rank_keys, exp_rank_aux = _expected_rank_keys_and_aux(
            mod_name=mod_name,
            rank=f_rank,
            world=world,
            sample_keys=sample_keys,
            data_dir=eff_data_dir,
            smoke=smoke,
            mr13_has_emcee=mr13_has_emcee,
        )
        exp_tk_sha = hash_task_keys(exp_rank_keys)
        tk_sha = m.get("task_keys_sha256")
        if not is_valid_sha256_hex(tk_sha) or tk_sha != exp_tk_sha:
            raise RuntimeError(
                f"[{mod_name}] rank {f_rank} invalid or mismatched task_keys_sha256={tk_sha!r} != expected {exp_tk_sha!r}"
            )

        exp_r = int(m["expected_rows"])
        wrt_r = int(m["written_rows"])
        if exp_r < 0 or exp_r != wrt_r or wrt_r != len(exp_rank_keys):
            raise RuntimeError(
                f"[{mod_name}] rank {f_rank} row count mismatch: expected_rows={exp_r}, "
                f"written_rows={wrt_r}, rank_schedule={len(exp_rank_keys)}"
            )

        manifest_rows += wrt_r
        pq_name = m.get("parquet_file")
        exp_pq_name = f"shard_{f_rank:04d}_of_{world:04d}.parquet"
        pq_path = mod_dir / exp_pq_name

        if wrt_r > 0:
            if not isinstance(pq_name, str) or pq_name != exp_pq_name:
                raise RuntimeError(
                    f"[{mod_name}] rank {f_rank} reported written_rows={wrt_r} > 0 but invalid parquet_file={pq_name!r}"
                )
            if not pq_path.exists():
                raise RuntimeError(f"[{mod_name}] Missing shard file {pq_path}")
            exp_pq_sha = m.get("parquet_sha256")
            pq_bytes = pq_path.read_bytes()
            actual_pq_sha = hashlib.sha256(pq_bytes).hexdigest()
            if not is_valid_sha256_hex(exp_pq_sha) or actual_pq_sha != exp_pq_sha:
                raise RuntimeError(f"[{mod_name}] Shard SHA-256 mismatch on {pq_path}")
            tab = pq.read_table(pa.BufferReader(pq_bytes), use_threads=False)
            if tab.num_rows != wrt_r:
                raise RuntimeError(f"[{mod_name}] Shard {pq_name} has {tab.num_rows} rows != {wrt_r}")
            _verify_required_columns(mod_name, set(tab.column_names), pq_name)
            shard_rows = tab.to_pylist()
            if [key_fn(sr) for sr in shard_rows] != [tuple(k) for k in exp_rank_keys]:
                raise RuntimeError(f"[{mod_name}] Shard {pq_name} task keys mismatch expected rank-{f_rank} schedule")
            if any(int(sr["rank"]) != f_rank or int(sr["world_size"]) != world for sr in shard_rows):
                raise RuntimeError(f"[{mod_name}] Shard {pq_name} rank/world_size row metadata mismatch")
            tables.append(tab)
            pq_resolved = pq_path.resolve()
            verified_files.append(pq_resolved)
            if verified_input_digests is not None:
                verified_input_digests[pq_resolved] = actual_pq_sha
        else:
            if pq_name is not None or m.get("parquet_sha256") is not None or pq_path.exists():
                raise RuntimeError(f"[{mod_name}] rank {f_rank} has 0 rows but unexpected shard reference/file")

        aux_map = m.get("aux_files")
        if not isinstance(aux_map, dict) or set(aux_map.keys()) != set(exp_rank_aux):
            raise RuntimeError(
                f"[{mod_name}] rank {f_rank} aux_files mismatch: declared={sorted(aux_map.keys()) if isinstance(aux_map, dict) else None}, "
                f"expected={sorted(exp_rank_aux)}"
            )
        for rel, exp_aux_sha in sorted(aux_map.items()):
            ap = mod_dir / rel
            if not ap.exists():
                raise RuntimeError(f"[{mod_name}] Missing auxiliary file {ap} declared by rank {f_rank}")
            aux_bytes = ap.read_bytes()
            actual_aux_sha = hashlib.sha256(aux_bytes).hexdigest()
            if not is_valid_sha256_hex(exp_aux_sha) or actual_aux_sha != exp_aux_sha:
                raise RuntimeError(f"[{mod_name}] Auxiliary file SHA-256 mismatch on {ap}")
            if rel in aux_blobs:
                raise RuntimeError(f"[{mod_name}] Duplicate auxiliary file ownership for {rel}")
            ap_resolved = ap.resolve()
            aux_blobs[rel] = (ap_resolved, actual_aux_sha, aux_bytes)
            if verified_input_digests is not None:
                verified_input_digests[ap_resolved] = actual_aux_sha

        p_json_resolved = p_json.resolve()
        verified_files.append(p_json_resolved)
        if verified_input_digests is not None:
            verified_input_digests[p_json_resolved] = json_sha

    valid_expected = {expected_total}
    if mod_name == "mr13" and allow_mac_mr13_2way:
        valid_expected.add((expected_total * 2) // 3)
    if manifest_rows not in valid_expected or not tables:
        raise RuntimeError(f"[{mod_name}] Total rows {manifest_rows} not in expected {sorted(valid_expected)}")

    try:
        merged_tab = pa.concat_tables(tables, promote_options="none").combine_chunks()
    except Exception as exc:
        raise RuntimeError(f"[{mod_name}] Non-uniform Parquet schema across rank shards: {exc}") from exc

    if merged_tab.num_rows != manifest_rows:
        raise RuntimeError(f"[{mod_name}] Concatenated table rows {merged_tab.num_rows} != {manifest_rows}")

    merged_tab = merged_tab.replace_schema_metadata(
        suite_metadata(
            exp_mod_id,
            {"smoke": bool(smoke), "merged": True, "rows": int(merged_tab.num_rows), "data_sha256": exp_data_sha},
        )
    )
    rows = merged_tab.to_pylist()
    if len(rows) != manifest_rows:
        raise RuntimeError(f"[{mod_name}] Decoded row list length {len(rows)} != {manifest_rows}")

    return merged_tab, rows, verified_files, aux_blobs


def _expected_keys_and_extractor(
    mod_name: str,
    rows: list[dict],
    data_dir: Path,
    smoke: bool,
    allow_mac_mr13_2way: bool,
):
    sample_keys = sorted(load_Cluster_Samples(data_dir).keys())
    if mod_name == "mr11":
        exp = {
            (s, int(b), round(float(a), 1))
            for s, b, alphas in mr11_build_groups(sample_keys, smoke=smoke)
            for a in alphas
        }
        return exp, lambda r: (str(r["sample"]), int(r["bootstrap_idx"]), round(float(r["alpha"]), 1))

    if mod_name == "mr12_15":
        exp = {(arm, s, int(m_sz), int(b)) for arm, s, m_sz, b in mr12_build_tasks(smoke=smoke)}
        return exp, lambda r: (str(r["arm"]), str(r["sample"]), int(r["m_zircons"]), int(r["bootstrap_idx"]))

    if mod_name == "mr13":
        spec = json.loads((data_dir / "m13_conditions_30.json").read_text(encoding="utf-8"))
        if smoke:
            cond_map = {c["sample"]: c for c in spec["conditions"] if int(c["bootstrap_idx"]) == -1}
            pairs = [(str(cond_map["R31370-S12652"]["cond_id"]), 0), (str(cond_map["05FW007"]["cond_id"]), 0)]
        else:
            pairs = [(str(c["cond_id"]), int(si)) for c in spec["conditions"] for si in spec["seeds_index"]]
        seen_samplers = {str(r["sampler"]) for r in rows}
        if allow_mac_mr13_2way and seen_samplers == {"isir_rw", "pytorch_stretch_cpu"}:
            samplers: tuple[str, ...] = ("isir_rw", "pytorch_stretch_cpu")
        else:
            samplers = ("isir_rw", "pytorch_stretch_cpu", "emcee")
        exp = {(cid, smp, si) for cid, si in pairs for smp in samplers}
        return exp, lambda r: (str(r["cond_id"]), str(r["sampler"]), int(r["seed_idx"]))

    if mod_name == "mr21":
        exp = {(s, m_name, int(b)) for s, m_name, b in mr21_build_tasks(sample_keys, smoke=smoke)}
        return exp, lambda r: (str(r["sample"]), str(r["alt_model"]), int(r["bootstrap_idx"]))

    if mod_name == "mr22":
        exp = {
            (s, int(b), round(float(u1), 2), round(float(u2), 2))
            for s, b, cells in mr22_build_groups(sample_keys, smoke=smoke)
            for u1, u2 in cells
        }
        return exp, lambda r: (
            str(r["sample"]),
            int(r["bootstrap_idx"]),
            round(float(r["u1_shift"]), 2),
            round(float(r["u2_shift"]), 2),
        )

    if mod_name == "mr23":
        spec = load_r23_spec(data_dir)
        exp = {
            (str(tgt["cell_id"]), int(n_steps), int(base_seed))
            for tgt, n_steps, base_seed, _ in mr23_build_tasks(spec, smoke=smoke)
        }
        return exp, lambda r: (str(r["cell_id"]), int(r["ladder_steps"]), int(r["base_seed"]))

    raise ValueError(f"Unknown module {mod_name}")


def _allowed_nan_cols(
    mod_name: str,
    r: dict,
    r23_ref_map: dict[str, dict],
    has_emcee: bool,
) -> set[str]:
    if mod_name in ("mr11", "mr22"):
        return set()

    if mod_name == "mr12_15":
        if r["arm"] == "fixed_2d":
            return {"quad64_vs_96_max_diff"} if int(r["bootstrap_idx"]) > 0 else set()
        return set(MR12_NONFIXED_NAN_COLS)

    if mod_name == "mr13":
        allowed: set[str] = set()
        if r["sampler"] != "isir_rw":
            allowed |= MR13_NONISIR_NAN_COLS
        for tag in ("pt_vs_emcee", "isir_vs_emcee", "isir_vs_pt"):
            if (not has_emcee) and ("emcee" in tag):
                allowed |= {f"pair_{tag}_{s}" for s in MR13_PAIR_NUM_SUFFIXES}
            elif not bool(r[f"pair_{tag}_aniso_qualified"]):
                allowed.add(f"pair_{tag}_axis_angle_deg")
        return allowed

    if mod_name == "mr21":
        allowed = set()
        m_name = str(r["alt_model"])
        if m_name in ("M0", "M2"):
            allowed |= MR21_NON_BIMODAL_NAN_COLS
        if m_name != "M3":
            allowed |= MR21_NON_M3_NAN_COLS
        if int(r["bootstrap_idx"]) >= 0:
            allowed |= MR21_BOOT_PPC_NAN_COLS
        return allowed

    if mod_name == "mr23":
        allowed = set()
        prod_ref = r23_ref_map[str(r["cell_id"])].get("prod_reference") or {}
        if "prod_w_S1_mean" not in prod_ref:
            allowed |= {"prod_prev_rhat", "prod_prev_seed_range", "max_abs_diff_vs_prod"}
        if prod_ref.get("psq_w_S1") is None:
            allowed.add("max_abs_diff_vs_psq")
        return allowed

    raise ValueError(f"Unknown module {mod_name}")


def validate_module_rows_and_artifacts(
    mod_name: str,
    mod_dir: Path,
    rows: list[dict],
    aux_blobs: AuxBlobMap,
    data_dir: Path,
    smoke: bool,
    allow_mac_mr13_2way: bool,
) -> list[Path]:
    """Validate exact required columns, key-set coverage, input grain hashes, finiteness, gate parity, and aux blobs."""
    samples = load_Cluster_Samples(data_dir)
    age_fp_cache: dict[tuple[str, int, int | None], tuple[int, str]] = {}

    def expected_n_and_fp(short_s: str, b_idx: int, m_opt: int | None = None) -> tuple[int, str]:
        ck = (short_s, b_idx, m_opt)
        if ck not in age_fp_cache:
            if short_s not in samples:
                raise RuntimeError(f"[{mod_name}] Unknown sample {short_s!r}")
            arr = get_sample_ages(samples[short_s], b_idx, m=m_opt)
            age_fp_cache[ck] = (int(len(arr)), ages_fingerprint(arr))
        return age_fp_cache[ck]

    expected_keys, key_fn = _expected_keys_and_extractor(mod_name, rows, data_dir, smoke, allow_mac_mr13_2way)
    actual_key_list = [key_fn(r) for r in rows]
    if len(set(actual_key_list)) != len(actual_key_list):
        raise RuntimeError(f"[{mod_name}] Duplicate task keys detected ({len(actual_key_list) - len(set(actual_key_list))} dups)")
    actual_keys = set(actual_key_list)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)[:5]
        extra = sorted(actual_keys - expected_keys)[:5]
        raise RuntimeError(
            f"[{mod_name}] Task key set mismatch: missing={len(expected_keys - actual_keys)} {missing}, "
            f"unexpected={len(actual_keys - expected_keys)} {extra}"
        )

    r23_ref_map: dict[str, dict] = {}
    if mod_name == "mr23":
        r23_ref_map = {str(t["cell_id"]): t for t in load_r23_spec(data_dir)["targets"]}
    has_emcee = any(r.get("sampler") == "emcee" for r in rows) if mod_name == "mr13" else False

    req_cols = REQUIRED_MODULE_COLUMNS[mod_name]
    _verify_required_columns(mod_name, set(rows[0].keys()), "row[0]")
    for r in rows:
        r_key = key_fn(r)
        if set(r.keys()) != req_cols:
            _verify_required_columns(mod_name, set(r.keys()), f"row {r_key}")
        allowed_nan = _allowed_nan_cols(mod_name, r, r23_ref_map, has_emcee)

        for col, val in r.items():
            if val is None:
                raise RuntimeError(f"[{mod_name}] Null value in column '{col}' on row {r_key}")
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                fval = float(val)
                if col in allowed_nan:
                    if not math.isnan(fval):
                        raise RuntimeError(
                            f"[{mod_name}] Expected NaN placeholder in '{col}' on row {r_key}, got {val!r}"
                        )
                else:
                    if not math.isfinite(fval):
                        raise RuntimeError(
                            f"[{mod_name}] Non-finite required value {col}={val!r} on row {r_key}"
                        )

        # Verify row grain-age fingerprint & zircon count directly against --data-dir
        m_sub = int(r["m_zircons"]) if mod_name == "mr12_15" else None
        exp_n_z, exp_age_fp = expected_n_and_fp(str(r["sample"]), int(r["bootstrap_idx"]), m_sub)
        if int(r["n_zircons"]) != exp_n_z or str(r["ages_sha256_16"]) != exp_age_fp:
            raise RuntimeError(
                f"[{mod_name}] Stale or mismatched input grain-age data on {r_key}: "
                f"stored=({r['n_zircons']}, {r['ages_sha256_16']!r}) vs data_dir=({exp_n_z}, {exp_age_fp!r})"
            )

        # Simplex closure, quantile ordering, and 3-way vs 4-way M3 diagnostic consistency
        is_m3 = mod_name == "mr21" and str(r.get("alt_model")) == "M3"
        w_labels = ("S1", "J", "S2", "S3") if is_m3 else ("S1", "S2", "S3")
        w_means = [float(r[f"w_{lab}_mean"]) for lab in w_labels]
        if not all(-1e-6 <= v <= 1.0 + 1e-6 for v in w_means) or abs(sum(w_means) - 1.0) > 1e-5:
            raise RuntimeError(f"[{mod_name}] Weight simplex violation on {r_key}: {w_means} (sum={sum(w_means)})")

        for lab in w_labels:
            q05 = float(r[f"w_{lab}_q05"])
            q95 = float(r[f"w_{lab}_q95"])
            w_sd = float(r[f"w_{lab}_std"])
            if not (-1e-6 <= q05 <= q95 <= 1.0 + 1e-6) or w_sd < 0.0:
                raise RuntimeError(
                    f"[{mod_name}] Invalid quantile/SD for {lab} on {r_key}: q05={q05}, q95={q95}, std={w_sd}"
                )

        if mod_name == "mr21":
            if is_m3:
                for lab in ("S1", "J", "S2", "S3"):
                    if abs(float(r[f"w4_{lab}_mean"]) - float(r[f"w_{lab}_mean"])) > 1e-12:
                        raise RuntimeError(f"[mr21] M3 w4_{lab}_mean mismatch vs w_{lab}_mean on {r_key}")
                s1_half_exp = float(r["w_S1_mean"]) + 0.5 * float(r["w_J_mean"])
                s1_arc_exp = float(r["w_S1_mean"]) + float(r["w_J_mean"])
                s2_base_exp = float(r["w_S2_mean"]) + float(r["w_J_mean"])
                if (
                    abs(float(r["w_S1_J_half_split_mean"]) - s1_half_exp) > 1e-9
                    or abs(float(r["w_S1_J_to_arc_mean"]) - s1_arc_exp) > 1e-9
                    or abs(float(r["w_S2_J_to_base_mean"]) - s2_base_exp) > 1e-9
                ):
                    raise RuntimeError(f"[mr21] M3 apportioned column inconsistency on {r_key}")
            else:
                if float(r["w_J_mean"]) != 0.0 or float(r["is_J"]) != 0.0:
                    raise RuntimeError(f"[mr21] Non-zero J weight on 3-source model row {r_key}")

        # Gate status & active diagnostic parity (full recomputation against core_sampler.gate_v2!)
        if mod_name == "mr13":
            if r["sampler"] == "isir_rw":
                if not isinstance(r["isir_passed"], bool) or not isinstance(r["isir_failure"], str):
                    raise RuntimeError(f"[mr13] Invalid isir status types on {r_key}")
                pk = str(r["isir_primary"])
                if pk not in ("high", "down", "role"):
                    raise RuntimeError(f"[mr13] Invalid isir_primary={pk!r} on {r_key}")
                isir_gate_input: dict[str, object] = {
                    "primary": pk,
                    f"is_{pk}": float(r["isir_is_primary"]),
                    f"is_not_{pk}": float(r["isir_is_not_primary"]),
                    f"ess_{pk}": float(r["isir_ess_primary"]),
                    f"ess_not_{pk}": float(r["isir_ess_not_primary"]),
                    "seed_range": float(r["isir_seed_range"]),
                    "sd": float(r["isir_sd"]),
                    "start_gap": float(r["isir_start_gap"]),
                    "rhat": float(r["isir_rhat"]),
                    "bulk": float(r["isir_bulk"]),
                    "tail": float(r["isir_tail"]),
                    "is_ess": float(r["isir_is_ess"]),
                    "max_share": float(r["isir_max_share"]),
                    "min_chain_is_ess": float(r["isir_min_chain_is_ess"]),
                    "max_chain_share": float(r["isir_max_chain_share"]),
                    "weight_gap": float(r["isir_weight_gap"]),
                    "mass_gap": float(r["isir_mass_gap"]),
                    "d_rhat": float(r["isir_d_rhat"]),
                    "d_bulk": float(r["isir_d_bulk"]),
                    "d_tail": float(r["isir_d_tail"]),
                    "d_seed_range": float(r["isir_d_seed_range"]),
                }
                recomputed_isir_fail = gate_v2(isir_gate_input)
                if r["isir_failure"] != recomputed_isir_fail or bool(r["isir_passed"]) != (recomputed_isir_fail == ""):
                    raise RuntimeError(
                        f"[mr13] i-SIR gate mismatch on {r_key}: stored isir_passed={r['isir_passed']}, "
                        f"isir_failure={r['isir_failure']!r}, recomputed={recomputed_isir_fail!r}"
                    )
            else:
                if (
                    r["isir_passed"] is not False
                    or r["isir_retried"] is not False
                    or r["isir_failure"] != ""
                    or r["isir_first_failure"] != ""
                    or r["isir_primary"] != ""
                ):
                    raise RuntimeError(f"[mr13] Non-i-SIR row carries non-empty i-SIR status on {r_key}")
        else:
            is_vals = [float(r[f"is_{lab}"]) for lab in w_labels]
            if not all(-1e-6 <= v <= 1.0 + 1e-6 for v in is_vals) or abs(sum(is_vals) - 1.0) > 1e-4:
                raise RuntimeError(f"[{mod_name}] IS weight closure violation on {r_key}: {is_vals}")
            exp_wgap = max(abs(float(r[f"w_{lab}_mean"]) - float(r[f"is_{lab}"])) for lab in w_labels)
            exp_mgap = max(abs(float(r[f"is_{ev}"]) - float(r[f"mc_{ev}"])) for ev in EVENTS[:3])
            exp_rhat = max(float(r[f"rhat_{lab}"]) for lab in w_labels)
            exp_range = max(float(r[f"seed_range_{lab}"]) for lab in w_labels)
            exp_sd = max(float(r[f"sd_{lab}"]) for lab in w_labels)
            exp_start_gap = max(float(r[f"start_gap_{lab}"]) for lab in w_labels)
            exp_bulk = min(float(r[f"bulk_{lab}"]) for lab in w_labels)
            exp_tail = min(float(r[f"tail_{lab}"]) for lab in w_labels)
            if (
                abs(float(r["weight_gap"]) - exp_wgap) > 1e-9
                or abs(float(r["mass_gap"]) - exp_mgap) > 1e-9
                or abs(float(r["rhat"]) - exp_rhat) > 1e-9
                or abs(float(r["seed_range"]) - exp_range) > 1e-9
                or abs(float(r["sd"]) - exp_sd) > 1e-9
                or abs(float(r["start_gap"]) - exp_start_gap) > 1e-9
                or abs(float(r["bulk"]) - exp_bulk) > 1e-9
                or abs(float(r["tail"]) - exp_tail) > 1e-9
            ):
                raise RuntimeError(f"[{mod_name}] Worst-case diagnostic aggregation mismatch on {r_key}")

            if not isinstance(r.get("passed"), bool) or not isinstance(r.get("failure"), str):
                raise RuntimeError(f"[{mod_name}] Invalid passed/failure fields on {r_key}")
            active_row = {k: v for k, v in r.items() if k not in allowed_nan}
            active_row.update({
                "weight_gap": exp_wgap,
                "mass_gap": exp_mgap,
                "rhat": exp_rhat,
                "seed_range": exp_range,
                "sd": exp_sd,
                "start_gap": exp_start_gap,
                "bulk": exp_bulk,
                "tail": exp_tail,
            })
            recomputed_fail = gate_v2(active_row)
            if r["failure"] != recomputed_fail or bool(r["passed"]) != (recomputed_fail == ""):
                raise RuntimeError(
                    f"[{mod_name}] Gate mismatch on {r_key}: stored passed={r['passed']}, "
                    f"failure={r['failure']!r}, recomputed={recomputed_fail!r}"
                )

    # Verify module-specific auxiliary artifact sets directly from Stage-1 verified memory blobs
    verified_aux_paths: list[Path] = []
    if mod_name == "mr11":
        exp_trace_samples = {
            f"traces/{r['sample']}_bminus1_a{float(r['alpha']):.1f}.npz": str(r["sample"])
            for r in rows
            if int(r["bootstrap_idx"]) == -1
        }
        exp_traces = set(exp_trace_samples.keys())
        exp_trace_cnt = 3 if smoke else 45
        if len(exp_traces) != exp_trace_cnt or set(aux_blobs.keys()) != exp_traces:
            raise RuntimeError(
                f"[mr11] Expected {exp_trace_cnt} trace manifests, got {len(aux_blobs)} (expected set={len(exp_traces)})"
            )
        disk_traces = {f"traces/{p.name}" for p in (mod_dir / "traces").glob("*.npz")} if (mod_dir / "traces").exists() else set()
        if disk_traces != exp_traces:
            raise RuntimeError(f"[mr11] Disk trace set mismatch: expected {len(exp_traces)}, found {len(disk_traces)}")
        for rel in sorted(exp_traces):
            tp, _, blob = aux_blobs[rel]
            with np.load(io.BytesIO(blob)) as zf:
                if not {"w", "mu", "sig", "ages"} <= set(zf.files):
                    raise RuntimeError(f"[mr11] Trace {tp} missing required arrays")
                w_arr = zf["w"]
                if w_arr.ndim != 2 or w_arr.shape[1] != 3 or len(w_arr) == 0:
                    raise RuntimeError(f"[mr11] Invalid trace w shape {w_arr.shape} in {tp}")
                for k_arr in ("w", "mu", "sig", "ages"):
                    if not np.isfinite(zf[k_arr]).all():
                        raise RuntimeError(f"[mr11] Non-finite values in trace {tp}:{k_arr}")
                if not np.allclose(w_arr.sum(axis=1), 1.0, atol=1e-6):
                    raise RuntimeError(f"[mr11] Simplex violation in trace {tp}")
                exp_n_z, exp_age_fp = expected_n_and_fp(exp_trace_samples[rel], -1, None)
                if len(zf["ages"]) != exp_n_z or ages_fingerprint(zf["ages"]) != exp_age_fp:
                    raise RuntimeError(f"[mr11] Trace {tp} grain ages mismatch current --data-dir")
            verified_aux_paths.append(tp)

    elif mod_name == "mr21":
        exp_curves = {
            f"curves/ppc_curve_{r['sample']}_{r['alt_model']}.csv"
            for r in rows
            if int(r["bootstrap_idx"]) == -1
        }
        exp_curve_cnt = 4 if smoke else 60
        if len(exp_curves) != exp_curve_cnt or set(aux_blobs.keys()) != exp_curves:
            raise RuntimeError(
                f"[mr21] Expected {exp_curve_cnt} PPC curve manifests, got {len(aux_blobs)} (expected set={len(exp_curves)})"
            )
        disk_curves = (
            {f"curves/{p.name}" for p in (mod_dir / "curves").glob("ppc_curve_*.csv")}
            if (mod_dir / "curves").exists()
            else set()
        )
        if disk_curves != exp_curves:
            raise RuntimeError(f"[mr21] Disk PPC curve set mismatch: expected {len(exp_curves)}, found {len(disk_curves)}")
        for rel in sorted(exp_curves):
            cp, _, blob = aux_blobs[rel]
            c_rows = list(csv.DictReader(io.StringIO(blob.decode("utf-8"))))
            if not c_rows or any(col not in c_rows[0] for col in PPC_CURVE_REQUIRED_COLS):
                raise RuntimeError(f"[mr21] Invalid or empty PPC curve CSV {cp}")
            for cr in c_rows:
                for num_col in PPC_CURVE_REQUIRED_COLS[2:]:
                    if not math.isfinite(float(cr[num_col])):
                        raise RuntimeError(f"[mr21] Non-finite value in {cp} column {num_col}")
            verified_aux_paths.append(cp)
    else:
        if aux_blobs:
            raise RuntimeError(f"[{mod_name}] Unexpected auxiliary files declared: {sorted(aux_blobs.keys())}")

    return verified_aux_paths


def load_ref_central(data_dir: Path) -> dict[tuple[str, int], dict[str, float]]:
    out: dict[tuple[str, int], dict[str, float]] = {}
    for r in read_csv_dicts(data_dir / "ref_central_1500.csv"):
        s = r["sample"]
        b = int(r["bootstrap_idx"])
        w1 = float(r["w_S1_mean"])
        w2 = float(r["w_S2_mean"])
        w3 = float(r["w_S3_mean"])
        s1 = float(r["w_S1_std"])
        s2 = float(r["w_S2_std"])
        s3 = float(r["w_S3_std"])
        var_d_in = max(0.0, s1 * s1 + s2 * s2 - 0.5 * s3 * s3)
        out[(s, b)] = {
            "w_S1_mean": w1,
            "w_S2_mean": w2,
            "w_S3_mean": w3,
            "w_S1_std": s1,
            "w_S2_std": s2,
            "w_S3_std": s3,
            "d_mean": (w1 - w2) / SQRT2,
            "d_std": math.sqrt(var_d_in),
            "logZ": float(r["logZ"]),
            "passed": bool(int(r["passed"])),
        }
    return out


# -----------------------------------------------------------------------------
# Phase 1B: In-Memory Per-Module Summary Builders (NO premature disk writes)
# -----------------------------------------------------------------------------

def summarize_mr11(
    rows: list[dict],
    ref_cen: dict[tuple[str, int], dict[str, float]],
    smoke: bool,
) -> tuple[list[CsvSpec], dict]:
    by_sample: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_sample[str(r["sample"])].append(r)

    out_rows: list[dict] = []
    for s in sorted(by_sample.keys()):
        s_rows = by_sample[s]
        n_z = int(s_rows[0]["n_zircons"])
        orig_map = {round(float(r["alpha"]), 1): r for r in s_rows if int(r["bootstrap_idx"]) == -1}
        boot_05 = sorted(
            [r for r in s_rows if int(r["bootstrap_idx"]) >= 0 and round(float(r["alpha"]), 1) == 0.5],
            key=lambda x: int(x["bootstrap_idx"]),
        )
        boot_20 = sorted(
            [r for r in s_rows if int(r["bootstrap_idx"]) >= 0 and round(float(r["alpha"]), 1) == 2.0],
            key=lambda x: int(x["bootstrap_idx"]),
        )

        rec: dict[str, object] = {
            "sample": s,
            "n_zircons": n_z,
            "pseudocount_floor_a0p5": round(0.5 / (n_z + 1.5), 6),
            "pseudocount_floor_a1p0": round(1.0 / (n_z + 3.0), 6),
            "pseudocount_floor_a2p0": round(2.0 / (n_z + 6.0), 6),
        }
        orig_ci_widths: dict[float, float] = {}
        for a_val, tag in ((0.5, "a0p5"), (1.0, "a1p0"), (2.0, "a2p0")):
            if a_val in orig_map:
                ro = orig_map[a_val]
                ci_w = float(ro["d_q95"]) - float(ro["d_q05"])
                orig_ci_widths[a_val] = ci_w
                rec[f"orig_{tag}_w_S1"] = round(float(ro["w_S1_mean"]), 6)
                rec[f"orig_{tag}_w_S2"] = round(float(ro["w_S2_mean"]), 6)
                rec[f"orig_{tag}_w_S3"] = round(float(ro["w_S3_mean"]), 6)
                rec[f"orig_{tag}_d"] = round(float(ro["d_mean"]), 6)
                rec[f"orig_{tag}_d_ci90_width"] = round(ci_w, 6)
            else:
                rec[f"orig_{tag}_w_S1"] = ""
                rec[f"orig_{tag}_w_S2"] = ""
                rec[f"orig_{tag}_w_S3"] = ""
                rec[f"orig_{tag}_d"] = ""
                rec[f"orig_{tag}_d_ci90_width"] = ""

        if 1.0 in orig_ci_widths and orig_ci_widths[1.0] > 1e-12:
            rec["orig_a0p5_over_a1_d_ci90_ratio"] = (
                round(orig_ci_widths[0.5] / orig_ci_widths[1.0], 5) if 0.5 in orig_ci_widths else ""
            )
            rec["orig_a2p0_over_a1_d_ci90_ratio"] = (
                round(orig_ci_widths[2.0] / orig_ci_widths[1.0], 5) if 2.0 in orig_ci_widths else ""
            )
        else:
            rec["orig_a0p5_over_a1_d_ci90_ratio"] = ""
            rec["orig_a2p0_over_a1_d_ci90_ratio"] = ""

        if not smoke and len(boot_05) == 100 and len(boot_20) == 100:
            w1_1 = np.array([ref_cen[(s, b)]["w_S1_mean"] for b in range(100)])
            w2_1 = np.array([ref_cen[(s, b)]["w_S2_mean"] for b in range(100)])
            w3_1 = np.array([ref_cen[(s, b)]["w_S3_mean"] for b in range(100)])
            d_1 = np.array([ref_cen[(s, b)]["d_mean"] for b in range(100)])
            grades_1 = {
                "S1": grade_sd(float(w1_1.std(ddof=1))),
                "S2": grade_sd(float(w2_1.std(ddof=1))),
                "S3": grade_sd(float(w3_1.std(ddof=1))),
            }

            for boot_list, tag in ((boot_05, "a0p5"), (boot_20, "a2p0")):
                w1_a = np.array([float(r["w_S1_mean"]) for r in boot_list])
                w2_a = np.array([float(r["w_S2_mean"]) for r in boot_list])
                w3_a = np.array([float(r["w_S3_mean"]) for r in boot_list])
                d_a = np.array([float(r["d_mean"]) for r in boot_list])
                ci_a = np.array([float(r["d_q95"]) - float(r["d_q05"]) for r in boot_list])
                max_dw = max(
                    abs(float((w1_a - w1_1).mean())),
                    abs(float((w2_a - w2_1).mean())),
                    abs(float((w3_a - w3_1).mean())),
                )
                grades_a = {
                    "S1": grade_sd(float(w1_a.std(ddof=1))),
                    "S2": grade_sd(float(w2_a.std(ddof=1))),
                    "S3": grade_sd(float(w3_a.std(ddof=1))),
                }
                flips = [k for k in ("S1", "S2", "S3") if grades_a[k] != grades_1[k]]
                rec[f"boot100_{tag}_minus_a1_dW1"] = round(float((w1_a - w1_1).mean()), 6)
                rec[f"boot100_{tag}_minus_a1_dW2"] = round(float((w2_a - w2_1).mean()), 6)
                rec[f"boot100_{tag}_minus_a1_dW3"] = round(float((w3_a - w3_1).mean()), 6)
                rec[f"boot100_{tag}_minus_a1_dd"] = round(float((d_a - d_1).mean()), 6)
                rec[f"boot100_{tag}_max_abs_dW"] = round(max_dw, 6)
                rec[f"boot100_{tag}_sd_d"] = round(float(d_a.std(ddof=1)), 6)
                rec[f"boot100_{tag}_mean_within_d_ci90"] = round(float(ci_a.mean()), 6)
                rec[f"boot100_{tag}_flag_ge_0p03"] = int(max_dw >= 0.03)
                rec[f"boot100_{tag}_grade_flips_vs_a1"] = ";".join(flips) if flips else "none"
            rec["boot100_a1p0_sd_d"] = round(float(d_1.std(ddof=1)), 6)
        out_rows.append(rec)

    csvs: list[CsvSpec] = [("mr11_dirichlet_summary_15.csv", list(out_rows[0].keys()), out_rows)]
    rep = summarize_gate_outcomes(rows)
    rep["verified_traces"] = 3 if smoke else 45
    return csvs, rep


def _paired_slope_ci(m_vals: np.ndarray, d_mat: np.ndarray, seed: int = 20261226) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI on log-log scaling slope of SD_b(d) vs m. d_mat shape: (n_m, B)."""
    sds = d_mat.std(axis=1, ddof=1)
    lx = np.log(m_vals.astype(np.float64))
    slope = float(np.polyfit(lx, np.log(np.maximum(sds, 1e-15)), 1)[0])
    B = d_mat.shape[1]
    if B < 10:
        return slope, math.nan, math.nan
    rng = np.random.default_rng(seed)
    boot_slopes = np.empty(1000, dtype=np.float64)
    for k in range(1000):
        idx = rng.integers(0, B, size=B)
        sd_b = d_mat[:, idx].std(axis=1, ddof=1)
        boot_slopes[k] = np.polyfit(lx, np.log(np.maximum(sd_b, 1e-15)), 1)[0]
    lo, hi = np.quantile(boot_slopes, [0.025, 0.975])
    return slope, float(lo), float(hi)


def summarize_mr12_15(
    rows: list[dict],
    ref_cen: dict[tuple[str, int], dict[str, float]],
    smoke: bool,
) -> tuple[list[CsvSpec], dict]:
    fixed_rows = [r for r in rows if r["arm"] == "fixed_2d"]
    max_quad_diff = max((float(r["isir_vs_quad64_max_w_diff"]) for r in fixed_rows), default=0.0)
    csvs: list[CsvSpec] = []

    curve_rows: list[dict] = []
    slope_rows: list[dict] = []
    if not smoke:
        for s, ladder in (("R31370-S12652", [10, 16, 24, 38, 59, 91]), ("05FW007", [10, 14, 20, 28, 40, 57])):
            n_full = ladder[-1]
            fx_map = {(int(r["m_zircons"]), int(r["bootstrap_idx"])): r for r in fixed_rows if r["sample"] == s}
            fr_map = {(int(r["m_zircons"]), int(r["bootstrap_idx"])): r for r in rows if r["arm"] == "free_8d" and r["sample"] == s}

            em_mat = np.zeros((len(ladder), 200), dtype=np.float64)
            fx_mat = np.zeros((len(ladder), 200), dtype=np.float64)
            qd_mat = np.zeros((len(ladder), 200), dtype=np.float64)
            fr_mat = np.zeros((len(ladder), 200), dtype=np.float64)

            for mi, m_sz in enumerate(ladder):
                for b in range(200):
                    rfx = fx_map[(m_sz, b)]
                    em_mat[mi, b] = float(rfx["em_d"])
                    fx_mat[mi, b] = float(rfx["d_mean"])
                    qd_mat[mi, b] = float(rfx["quad_d_mean"])
                    if m_sz == n_full and b < 100:
                        fr_mat[mi, b] = ref_cen[(s, b)]["d_mean"]
                    else:
                        if rfx["ages_sha256_16"] != fr_map[(m_sz, b)]["ages_sha256_16"]:
                            raise RuntimeError(f"Grain hash mismatch between fixed & free on {s} m={m_sz} b={b}")
                        fr_mat[mi, b] = float(fr_map[(m_sz, b)]["d_mean"])

                sd_em = float(em_mat[mi].std(ddof=1))
                sd_fx = float(fx_mat[mi].std(ddof=1))
                sd_qd = float(qd_mat[mi].std(ddof=1))
                sd_fr = float(fr_mat[mi].std(ddof=1))
                curve_rows.append({
                    "sample": s,
                    "m_zircons": m_sz,
                    "n_boots_paired": 200,
                    "em_between_sd_d": round(sd_em, 6),
                    "fixed_bayes_2d_between_sd_d": round(sd_fx, 6),
                    "fixed_quad2d_between_sd_d": round(sd_qd, 6),
                    "free_bayes_8d_between_sd_d": round(sd_fr, 6),
                    "ratio_free_over_fixed_bayes": round(sd_fr / max(sd_fx, 1e-15), 4),
                    "ratio_free_over_em": round(sd_fr / max(sd_em, 1e-15), 4),
                    "fixed_reduction_pct": round(100.0 * (1.0 - sd_fx / max(sd_fr, 1e-15)), 2),
                })

            m_arr = np.asarray(ladder, dtype=np.float64)
            sl_em, lo_em, hi_em = _paired_slope_ci(m_arr, em_mat, seed=101)
            sl_fx, lo_fx, hi_fx = _paired_slope_ci(m_arr, fx_mat, seed=102)
            sl_fr, lo_fr, hi_fr = _paired_slope_ci(m_arr, fr_mat, seed=103)
            slope_rows.append({
                "sample": s,
                "n_full": n_full,
                "slope_fixed_em": round(sl_em, 5),
                "slope_fixed_em_ci95": f"[{lo_em:.4f}, {hi_em:.4f}]",
                "slope_fixed_bayes": round(sl_fx, 5),
                "slope_fixed_bayes_ci95": f"[{lo_fx:.4f}, {hi_fx:.4f}]",
                "slope_free_bayes": round(sl_fr, 5),
                "slope_free_bayes_ci95": f"[{lo_fr:.4f}, {hi_fr:.4f}]",
                "full_n_free_over_fixed_bayes": curve_rows[-1]["ratio_free_over_fixed_bayes"],
                "full_n_free_over_fixed_em": curve_rows[-1]["ratio_free_over_em"],
            })
    else:
        curve_rows.append({"sample": "SMOKE", "n_rows": len(rows), "max_isir_vs_quad2d_diff": round(max_quad_diff, 6)})

    csvs.append(("mr12_scaling_curves.csv", list(curve_rows[0].keys()), curve_rows))
    if slope_rows:
        csvs.append(("mr12_scaling_slopes.csv", list(slope_rows[0].keys()), slope_rows))

    if not smoke:
        ab_rows: list[dict] = []
        arm_order = [
            "free_8d",
            "clamp_mu_S1",
            "clamp_mu_S2",
            "clamp_mu_S3",
            "clamp_sig_S1",
            "clamp_sig_S2",
            "clamp_sig_S3",
            "clamp_mu_S1_sig_S2",
            "fixed_2d",
        ]
        rng_ab = np.random.default_rng(20261226)
        for s, n_full in (("R31370-S12652", 91), ("05FW007", 57)):
            d_free_100 = np.array([ref_cen[(s, b)]["d_mean"] for b in range(100)], dtype=np.float64)
            var_free = float(d_free_100.var(ddof=1))
            orig_free_row = next(r for r in rows if r["arm"] == "free_8d" and r["sample"] == s and int(r["bootstrap_idx"]) == -1)

            for arm_name in arm_order:
                if arm_name == "free_8d":
                    d_arm = d_free_100
                    d_in_rms = math.sqrt(float(np.mean([ref_cen[(s, b)]["d_std"] ** 2 for b in range(100)])))
                    orig_r = orig_free_row
                else:
                    sub_b = sorted(
                        [
                            r
                            for r in rows
                            if r["arm"] == arm_name
                            and r["sample"] == s
                            and int(r["m_zircons"]) == n_full
                            and 0 <= int(r["bootstrap_idx"]) < 100
                        ],
                        key=lambda x: int(x["bootstrap_idx"]),
                    )
                    if len(sub_b) != 100:
                        raise RuntimeError(f"[mr15] Expected 100 boots for {s} {arm_name}, got {len(sub_b)}")
                    d_arm = np.array([float(r["d_mean"]) for r in sub_b], dtype=np.float64)
                    d_in_rms = math.sqrt(float(np.mean([float(r["d_std"]) ** 2 for r in sub_b])))
                    orig_r = next(
                        r
                        for r in rows
                        if r["arm"] == arm_name and r["sample"] == s and int(r["m_zircons"]) == n_full and int(r["bootstrap_idx"]) == -1
                    )

                var_arm = float(d_arm.var(ddof=1))
                red = 1.0 - var_arm / var_free
                b_reds = np.empty(1000, dtype=np.float64)
                for k in range(1000):
                    idx = rng_ab.integers(0, 100, size=100)
                    vf = float(d_free_100[idx].var(ddof=1))
                    va = float(d_arm[idx].var(ddof=1))
                    b_reds[k] = 1.0 - va / max(vf, 1e-15)
                ci_lo, ci_hi = np.quantile(b_reds, [0.025, 0.975])
                ab_rows.append({
                    "sample": s,
                    "arm": arm_name,
                    "between_sd_d_100b": round(math.sqrt(var_arm), 6),
                    "within_rms_sd_d_100b": round(d_in_rms, 6),
                    "orig_bminus1_d_mean": round(float(orig_r["d_mean"]), 6),
                    "orig_bminus1_d_within_sd": round(float(orig_r["d_std"]), 6),
                    "between_var_reduction_frac": round(red, 5),
                    "between_var_reduction_ci95": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
                    "between_sd_reduction_frac": round(1.0 - math.sqrt(var_arm / var_free), 5),
                })
        csvs.append(("mr15_ablation_summary.csv", list(ab_rows[0].keys()), ab_rows))

    rep = summarize_gate_outcomes(rows)
    rep["max_fixed2d_isir_vs_quad64_w_diff"] = round(max_quad_diff, 6)
    return csvs, rep


def summarize_mr13(rows: list[dict], smoke: bool) -> tuple[list[CsvSpec], dict]:
    by_cond_sampler: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_pair: dict[tuple[str, int], dict[str, dict]] = defaultdict(dict)
    cond_info: dict[str, dict] = {}
    has_emcee = any(r["sampler"] == "emcee" for r in rows)
    exp_samplers = {"isir_rw", "pytorch_stretch_cpu", "emcee"} if has_emcee else {"isir_rw", "pytorch_stretch_cpu"}

    for r in rows:
        cid = str(r["cond_id"])
        smp = str(r["sampler"])
        si = int(r["seed_idx"])
        by_cond_sampler[(cid, smp)].append(r)
        by_pair[(cid, si)][smp] = r
        cond_info[cid] = r

    for (cid, si), smap in by_pair.items():
        if set(smap.keys()) != exp_samplers:
            raise RuntimeError(f"[mr13] Incomplete sampler pair at ({cid}, seed={si}): {sorted(smap.keys())}")

    # 1. R1.4 Same-Node Single-Thread CPU Timing Benchmark Table
    timing_by_sampler: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        timing_by_sampler[str(r["sampler"])].append(r)
    timing_rows: list[dict] = []
    for smp in sorted(timing_by_sampler.keys()):
        sub = timing_by_sampler[smp]
        t_full = np.array([float(x["wall_full_s"]) for x in sub])
        t_5k = np.array([float(x["wall_5k_s"]) for x in sub])
        timing_rows.append({
            "sampler": smp,
            "n_runs": len(sub),
            "mean_wall_full_s": round(float(t_full.mean()), 4),
            "median_wall_full_s": round(float(np.median(t_full)), 4),
            "min_wall_full_s": round(float(t_full.min()), 4),
            "max_wall_full_s": round(float(t_full.max()), 4),
            "mean_wall_5k_or_first_s": round(float(t_5k.mean()), 4),
            "median_wall_5k_or_first_s": round(float(np.median(t_5k)), 4),
        })

    # 2. Per-(cond_id, seed_idx) unaveraged pairwise table (B4 fix: never average before comparing!)
    pair_seed_rows: list[dict] = []
    pair_tags = [("isir_vs_pt", True), ("pt_vs_emcee", has_emcee), ("isir_vs_emcee", has_emcee)]
    for (cid, si) in sorted(by_pair.keys()):
        smap = by_pair[(cid, si)]
        ris = smap["isir_rw"]
        p_rec: dict[str, object] = {
            "cond_id": cid,
            "seed_idx": si,
            "sample": ris["sample"],
            "regime": ris["regime"],
            "bootstrap_idx": int(ris["bootstrap_idx"]),
            "mean_shift": float(ris["mean_shift"]),
            "sigma_shift": float(ris["sigma_shift"]),
            "isir_passed": int(bool(ris["isir_passed"])),
            "isir_retried": int(bool(ris["isir_retried"])),
            "isir_failure": str(ris["isir_failure"]),
            "isir_rhat": round(float(ris["isir_rhat"]), 6),
            "isir_d_rhat": round(float(ris["isir_d_rhat"]), 6),
        }
        for smp in ("isir_rw", "pytorch_stretch_cpu", "emcee"):
            if smp in smap:
                rs = smap[smp]
                p_rec[f"{smp}_d_mean"] = round(float(rs["d_mean"]), 6)
                p_rec[f"{smp}_d_std"] = round(float(rs["d_std"]), 6)
                p_rec[f"{smp}_d_q05"] = round(float(rs["d_q05"]), 6)
                p_rec[f"{smp}_d_q95"] = round(float(rs["d_q95"]), 6)
                p_rec[f"{smp}_d_ci90_width"] = round(float(rs["d_ci90_width"]), 6)
                p_rec[f"{smp}_anisotropy"] = round(float(rs["cov_anisotropy"]), 4)
        for tag, active in pair_tags:
            if not active:
                continue
            p_rec[f"{tag}_wasserstein1_d"] = round(float(ris[f"pair_{tag}_wasserstein1_d"]), 6)
            p_rec[f"{tag}_signed_dd"] = round(float(ris[f"pair_{tag}_signed_dd"]), 6)
            p_rec[f"{tag}_abs_dd"] = round(float(ris[f"pair_{tag}_abs_dd"]), 6)
            p_rec[f"{tag}_sd_diff"] = round(float(ris[f"pair_{tag}_sd_diff"]), 6)
            p_rec[f"{tag}_q05_diff"] = round(float(ris[f"pair_{tag}_q05_diff"]), 6)
            p_rec[f"{tag}_q95_diff"] = round(float(ris[f"pair_{tag}_q95_diff"]), 6)
            p_rec[f"{tag}_max_endpoint_abs_diff"] = round(float(ris[f"pair_{tag}_max_endpoint_abs_diff"]), 6)
            p_rec[f"{tag}_ci90_width_diff"] = round(float(ris[f"pair_{tag}_ci90_width_diff"]), 6)
            p_rec[f"{tag}_eig1_ratio"] = round(float(ris[f"pair_{tag}_eig1_ratio"]), 5)
            qual = bool(ris[f"pair_{tag}_aniso_qualified"])
            p_rec[f"{tag}_aniso_qualified"] = int(qual)
            p_rec[f"{tag}_axis_angle_deg"] = round(float(ris[f"pair_{tag}_axis_angle_deg"]), 3) if qual else ""
        pair_seed_rows.append(p_rec)

    # 3. Condition-level summary aggregated strictly FROM per-seed pairwise metrics
    comp_rows: list[dict] = []
    max_w1_by_tag: dict[str, float] = {}
    for cid in sorted(cond_info.keys()):
        meta = cond_info[cid]
        isir_list = sorted(by_cond_sampler[(cid, "isir_rw")], key=lambda x: int(x["seed_idx"]))
        exp_n_seeds = 1 if smoke else 4
        if len(isir_list) != exp_n_seeds:
            raise RuntimeError(f"[mr13] Expected {exp_n_seeds} seeds for {cid}, got {len(isir_list)}")

        rec: dict[str, object] = {
            "cond_id": cid,
            "sample": meta["sample"],
            "regime": meta["regime"],
            "bootstrap_idx": int(meta["bootstrap_idx"]),
            "mean_shift": float(meta["mean_shift"]),
            "sigma_shift": float(meta["sigma_shift"]),
            "n_zircons": int(meta["n_zircons"]),
            "n_seeds": len(isir_list),
            "isir_passed_count": sum(1 for x in isir_list if bool(x["isir_passed"])),
            "isir_all_passed": int(all(bool(x["isir_passed"]) for x in isir_list)),
        }
        for smp in ("isir_rw", "pytorch_stretch_cpu", "emcee"):
            s_list = sorted(by_cond_sampler.get((cid, smp), []), key=lambda x: int(x["seed_idx"]))
            if not s_list:
                continue
            d_means = np.array([float(x["d_mean"]) for x in s_list])
            d_stds = np.array([float(x["d_std"]) for x in s_list])
            eig1_sds = np.array([float(x["cov_eig1_sd"]) for x in s_list])
            rec[f"{smp}_d_mean"] = round(float(d_means.mean()), 6)
            rec[f"{smp}_d_seed_range"] = round(float(np.ptp(d_means)), 6) if len(s_list) >= 2 else ""
            rec[f"{smp}_d_within_sd"] = round(float(d_stds.mean()), 6)
            rec[f"{smp}_eig1_sd"] = round(float(eig1_sds.mean()), 6)

        for tag in ("pt_vs_emcee", "isir_vs_emcee", "isir_vs_pt"):
            if (not has_emcee) and ("emcee" in tag):
                continue
            w1_arr = np.array([float(x[f"pair_{tag}_wasserstein1_d"]) for x in isir_list])
            sdd_arr = np.array([float(x[f"pair_{tag}_signed_dd"]) for x in isir_list])
            add_arr = np.array([float(x[f"pair_{tag}_abs_dd"]) for x in isir_list])
            sddf_arr = np.array([float(x[f"pair_{tag}_sd_diff"]) for x in isir_list])
            asddf_arr = np.array([float(x[f"pair_{tag}_abs_sd_diff"]) for x in isir_list])
            ep_arr = np.array([float(x[f"pair_{tag}_max_endpoint_abs_diff"]) for x in isir_list])
            ciw_arr = np.array([float(x[f"pair_{tag}_abs_ci90_width_diff"]) for x in isir_list])
            rat_arr = np.array([float(x[f"pair_{tag}_eig1_ratio"]) for x in isir_list])
            qual_angles = [
                float(x[f"pair_{tag}_axis_angle_deg"])
                for x in isir_list
                if bool(x[f"pair_{tag}_aniso_qualified"])
            ]

            max_w1_by_tag[tag] = max(max_w1_by_tag.get(tag, 0.0), float(w1_arr.max()))
            rec[f"{tag}_signed_dd"] = round(float(sdd_arr.mean()), 6)
            rec[f"{tag}_mean_abs_dd"] = round(float(add_arr.mean()), 6)
            rec[f"{tag}_sd_diff"] = round(float(sddf_arr.mean()), 6)
            rec[f"{tag}_mean_abs_sd_diff"] = round(float(asddf_arr.mean()), 6)
            rec[f"{tag}_max_endpoint_abs_diff"] = round(float(ep_arr.max()), 6)
            rec[f"{tag}_mean_abs_ci90_width_diff"] = round(float(ciw_arr.mean()), 6)
            rec[f"{tag}_eig1_ratio"] = round(float(rat_arr.mean()), 5)
            rec[f"{tag}_n_angle_qualified"] = len(qual_angles)
            rec[f"{tag}_axis_angle_deg"] = round(float(np.mean(qual_angles)), 3) if qual_angles else ""
            rec[f"{tag}_max_axis_angle_deg"] = round(float(np.max(qual_angles)), 3) if qual_angles else ""
            rec[f"{tag}_wasserstein1_d"] = round(float(w1_arr.mean()), 6)
            rec[f"{tag}_max_wasserstein1_d"] = round(float(w1_arr.max()), 6)
        comp_rows.append(rec)

    isir_rows = [r for r in rows if r["sampler"] == "isir_rw"]
    isir_passed = sum(1 for r in isir_rows if bool(r["isir_passed"]))
    isir_reasons: Counter[str] = Counter()
    for r in isir_rows:
        if not bool(r["isir_passed"]):
            for f_tag in str(r["isir_failure"]).split(","):
                if f_tag:
                    isir_reasons[f_tag] += 1

    csvs: list[CsvSpec] = [
        ("mr14_cpu_timing_benchmark.csv", list(timing_rows[0].keys()), timing_rows),
        ("mr13_pairwise_by_seed.csv", list(pair_seed_rows[0].keys()), pair_seed_rows),
        ("mr13_soft_validation_summary.csv", list(comp_rows[0].keys()), comp_rows),
    ]
    rep = {
        "total_sampler_runs": len(rows),
        "conditions_summarized": len(comp_rows),
        "isir_runs_total": len(isir_rows),
        "isir_gate_passed": isir_passed,
        "isir_gate_unmet": len(isir_rows) - isir_passed,
        "isir_gate_pass_rate": round(isir_passed / max(len(isir_rows), 1), 6),
        "isir_unmet_reason_counts": dict(sorted(isir_reasons.items())),
        "max_pairwise_wasserstein1_d": {k: round(v, 6) for k, v in sorted(max_w1_by_tag.items())},
    }
    return csvs, rep


def summarize_mr21(
    rows: list[dict],
    ref_cen: dict[tuple[str, int], dict[str, float]],
    verified_curve_blobs: dict[str, tuple[Path, str, bytes]],
    smoke: bool,
) -> tuple[list[CsvSpec], dict]:
    csvs: list[CsvSpec] = []

    all_curves: list[dict] = []
    for rel in sorted(verified_curve_blobs.keys()):
        _, _, blob = verified_curve_blobs[rel]
        all_curves.extend(list(csv.DictReader(io.StringIO(blob.decode("utf-8")))))
    if all_curves:
        csvs.append(("mr21_ppc_curves_all.csv", list(all_curves[0].keys()), all_curves))

    orig_rows = [r for r in rows if int(r["bootstrap_idx"]) == -1]
    m0_orig = {r["sample"]: r for r in orig_rows if r["alt_model"] == "M0"}

    ppc_summary: list[dict] = []
    for r in sorted(orig_rows, key=lambda x: (x["sample"], x["alt_model"])):
        s = str(r["sample"])
        m_name = str(r["alt_model"])
        r0 = m0_orig.get(s)
        dw1_raw_orig = float(r["w_S1_mean"]) - float(r0["w_S1_mean"]) if r0 else math.nan
        dw2_raw_orig = float(r["w_S2_mean"]) - float(r0["w_S2_mean"]) if r0 else math.nan
        dw3_orig = float(r["w_S3_mean"]) - float(r0["w_S3_mean"]) if r0 else math.nan
        dw1_half_orig = float(r["w_S1_J_half_split_mean"]) - float(r0["w_S1_mean"]) if r0 else math.nan
        dw2_half_orig = float(r["w_S2_J_half_split_mean"]) - float(r0["w_S2_mean"]) if r0 else math.nan
        dlogz = float(r["logZ"]) - float(r0["logZ"]) if r0 else 0.0

        boot_sub = sorted(
            [x for x in rows if x["sample"] == s and x["alt_model"] == m_name and int(x["bootstrap_idx"]) >= 0],
            key=lambda x: int(x["bootstrap_idx"]),
        )
        boot_max_dw_raw = math.nan
        boot_max_dw_half = math.nan
        boot_max_dw_arc = math.nan
        boot_max_dw_base = math.nan
        boot_dw3_craton = math.nan
        boot_w_j_mean = math.nan
        if not smoke and m_name != "M0" and len(boot_sub) == 100:
            dw3_b = float(np.mean([float(boot_sub[b]["w_S3_mean"]) - ref_cen[(s, b)]["w_S3_mean"] for b in range(100)]))
            dw1_raw_b = float(np.mean([float(boot_sub[b]["w_S1_mean"]) - ref_cen[(s, b)]["w_S1_mean"] for b in range(100)]))
            dw2_raw_b = float(np.mean([float(boot_sub[b]["w_S2_mean"]) - ref_cen[(s, b)]["w_S2_mean"] for b in range(100)]))
            dw1_h_b = float(np.mean([float(boot_sub[b]["w_S1_J_half_split_mean"]) - ref_cen[(s, b)]["w_S1_mean"] for b in range(100)]))
            dw2_h_b = float(np.mean([float(boot_sub[b]["w_S2_J_half_split_mean"]) - ref_cen[(s, b)]["w_S2_mean"] for b in range(100)]))
            dw1_arc_b = float(np.mean([float(boot_sub[b]["w_S1_J_to_arc_mean"]) - ref_cen[(s, b)]["w_S1_mean"] for b in range(100)]))
            dw2_base_b = float(np.mean([float(boot_sub[b]["w_S2_J_to_base_mean"]) - ref_cen[(s, b)]["w_S2_mean"] for b in range(100)]))

            boot_dw3_craton = dw3_b
            boot_max_dw_raw = max(abs(dw1_raw_b), abs(dw2_raw_b), abs(dw3_b))
            boot_max_dw_half = max(abs(dw1_h_b), abs(dw2_h_b), abs(dw3_b))
            boot_max_dw_arc = max(abs(dw1_arc_b), abs(dw2_raw_b), abs(dw3_b))
            boot_max_dw_base = max(abs(dw1_raw_b), abs(dw2_base_b), abs(dw3_b))
            boot_w_j_mean = float(np.mean([float(boot_sub[b]["w_J_mean"]) for b in range(100)]))

        ppc_summary.append({
            "sample": s,
            "model": m_name,
            "n_zircons": int(r["n_zircons"]),
            "orig_passed": int(bool(r["passed"])),
            "orig_w_S1": round(float(r["w_S1_mean"]), 6),
            "orig_w_J": round(float(r["w_J_mean"]), 6),
            "orig_w_S2": round(float(r["w_S2_mean"]), 6),
            "orig_w_S3": round(float(r["w_S3_mean"]), 6),
            "orig_w4_J": round(float(r["w4_J_mean"]), 6),
            "orig_w_S1_J_half_split": round(float(r["w_S1_J_half_split_mean"]), 6),
            "orig_w_S2_J_half_split": round(float(r["w_S2_J_half_split_mean"]), 6),
            "orig_w_S1_J_to_arc": round(float(r["w_S1_J_to_arc_mean"]), 6),
            "orig_w_S2_J_to_base": round(float(r["w_S2_J_to_base_mean"]), 6),
            "orig_dW1_vs_M0": round(dw1_raw_orig, 6) if math.isfinite(dw1_raw_orig) else "",
            "orig_dW2_vs_M0": round(dw2_raw_orig, 6) if math.isfinite(dw2_raw_orig) else "",
            "orig_dW3_vs_M0": round(dw3_orig, 6) if math.isfinite(dw3_orig) else "",
            "orig_dW1_J_half_vs_M0": round(dw1_half_orig, 6) if math.isfinite(dw1_half_orig) else "",
            "orig_dW2_J_half_vs_M0": round(dw2_half_orig, 6) if math.isfinite(dw2_half_orig) else "",
            "boot100_w_J_mean": round(boot_w_j_mean, 6) if math.isfinite(boot_w_j_mean) else "",
            "boot100_dW3_craton_vs_M0": round(boot_dw3_craton, 6) if math.isfinite(boot_dw3_craton) else "",
            "boot100_max_abs_dW_vs_M0": round(boot_max_dw_raw, 6) if math.isfinite(boot_max_dw_raw) else "",
            "boot100_max_abs_dW_J_half_vs_M0": round(boot_max_dw_half, 6) if math.isfinite(boot_max_dw_half) else "",
            "boot100_max_abs_dW_J_to_arc_vs_M0": round(boot_max_dw_arc, 6) if math.isfinite(boot_max_dw_arc) else "",
            "boot100_max_abs_dW_J_to_base_vs_M0": round(boot_max_dw_base, 6) if math.isfinite(boot_max_dw_base) else "",
            "logZ": round(float(r["logZ"]), 4),
            "delta_logZ_vs_M0": round(dlogz, 4),
            "ppc_n_kde_spectra": int(r["ppc_n_kde_spectra"]),
            "ppc_ks_obs": round(float(r["ppc_ks_obs"]), 5),
            "ppc_sim95_halfwidth": round(float(r["ppc_sim95_band_halfwidth"]), 5),
            "ppc_in_sim95_band": int(bool(r["ppc_in_sim95_band"])),
            "ppc_ks_pvalue": round(float(r["ppc_ks_pvalue"]), 4),
            "ppc_kuiper_obs": round(float(r["ppc_kuiper_obs"]), 5),
            "ppc_kuiper_pvalue": round(float(r["ppc_kuiper_pvalue"]), 4),
            "ppc_wasserstein1_Ma": round(float(r["ppc_wasserstein1_Ma"]), 3),
            "ppc_likeness_full_bw20": round(float(r["ppc_likeness_full_bw20"]), 5),
            "ppc_likeness_young_bw10": round(float(r["ppc_likeness_young_bw10"]), 5),
            "ppc_outside_90_windows": str(r["ppc_outside_90_windows"]),
        })

    csvs.append(("mr21_ppc_and_alt_models_15.csv", list(ppc_summary[0].keys()), ppc_summary))
    rep = summarize_gate_outcomes(rows)
    rep["verified_ppc_curves"] = len(verified_curve_blobs)
    rep["by_model_gate"] = {
        m_tag: summarize_gate_outcomes([r for r in rows if r["alt_model"] == m_tag])
        for m_tag in sorted({str(r["alt_model"]) for r in rows})
    }
    return csvs, rep


def summarize_mr22(
    rows: list[dict],
    ref_cen: dict[tuple[str, int], dict[str, float]],
    data_dir: Path,
    smoke: bool,
) -> tuple[list[CsvSpec], dict]:
    t1_ref = {r["sample"]: r for r in read_csv_dicts(data_dir / "ref_table1_15.csv")}

    if smoke:
        smoke_cols = ["sample", "bootstrap_idx", "u1_shift", "u2_shift", "w_S1_mean", "w_S2_mean", "w_S3_mean"]
        csvs: list[CsvSpec] = [
            (
                "mr22_indep_shift_summary_15.csv",
                smoke_cols,
                [{k: r[k] for k in smoke_cols} for r in rows],
            )
        ]
        return csvs, summarize_gate_outcomes(rows)

    grid_5 = [-0.10, -0.05, 0.00, 0.05, 0.10]
    by_sample_cell: dict[tuple[str, float, float], list[dict]] = defaultdict(list)
    orig_by_sample_cell: dict[tuple[str, float, float], dict] = {}
    samples_set = sorted({str(r["sample"]) for r in rows})

    for r in rows:
        s = str(r["sample"])
        b = int(r["bootstrap_idx"])
        u1 = round(float(r["u1_shift"]), 2)
        u2 = round(float(r["u2_shift"]), 2)
        if b < 0:
            orig_by_sample_cell[(s, u1, u2)] = r
        else:
            by_sample_cell[(s, u1, u2)].append(r)

    surf_rows: list[dict] = []
    sum_rows: list[dict] = []
    indep_shares: list[float] = []

    for s in samples_set:
        W_grid = np.empty((25, 100, 3), dtype=np.float64)
        ci = 0
        cell_idx_map: dict[tuple[float, float], int] = {}
        for u1 in grid_5:
            for u2 in grid_5:
                cell_idx_map[(u1, u2)] = ci
                if u1 == 0.0 and u2 == 0.0:
                    for b in range(100):
                        rc = ref_cen[(s, b)]
                        W_grid[ci, b] = [rc["w_S1_mean"], rc["w_S2_mean"], rc["w_S3_mean"]]
                else:
                    sub = sorted(by_sample_cell[(s, u1, u2)], key=lambda x: int(x["bootstrap_idx"]))
                    if len(sub) != 100:
                        raise RuntimeError(f"[mr22] Expected 100 boots for {s} ({u1},{u2}), got {len(sub)}")
                    for b, rb in enumerate(sub):
                        W_grid[ci, b] = [float(rb["w_S1_mean"]), float(rb["w_S2_mean"]), float(rb["w_S3_mean"])]

                ro = orig_by_sample_cell[(s, u1, u2)]
                surf_rows.append({
                    "sample": s,
                    "u1_shift": u1,
                    "u2_shift": u2,
                    "prior_gap_Ma": round(280.0 * (1.0 + u2) - 130.0 * (1.0 + u1), 2),
                    "boot100_w_S1_mean": round(float(W_grid[ci, :, 0].mean()), 6),
                    "boot100_w_S2_mean": round(float(W_grid[ci, :, 1].mean()), 6),
                    "boot100_w_S3_mean": round(float(W_grid[ci, :, 2].mean()), 6),
                    "orig_w_S1_mean": round(float(ro["w_S1_mean"]), 6),
                    "orig_w_S2_mean": round(float(ro["w_S2_mean"]), 6),
                    "orig_w_S3_mean": round(float(ro["w_S3_mean"]), 6),
                })
                ci += 1

        sum_between = 0.0
        sum_prior = 0.0
        grades_25: dict[str, str] = {}
        sds_25: dict[str, float] = {}
        for k_i, k_lab in enumerate(("S1", "S2", "S3")):
            flat_k = W_grid[:, :, k_i].ravel()
            b_var = float(flat_k.var(ddof=0))
            p_var = float(W_grid[:, :, k_i].mean(axis=1).var(ddof=0))
            sum_between += b_var
            sum_prior += p_var
            sds_25[k_lab] = math.sqrt(b_var)
            grades_25[k_lab] = grade_sd(sds_25[k_lab])

        p_share = sum_prior / sum_between if sum_between > 0 else 0.0
        indep_shares.append(p_share)

        c_00 = W_grid[cell_idx_map[(0.0, 0.0)]]
        c_in = W_grid[cell_idx_map[(0.10, -0.10)]]
        c_10 = W_grid[cell_idx_map[(0.10, 0.0)]]
        c_01 = W_grid[cell_idx_map[(0.0, -0.10)]]
        dw_in = c_in - c_00
        dd_in = ((c_in[:, 0] - c_in[:, 1]) - (c_00[:, 0] - c_00[:, 1])) / SQRT2
        inter_d = (((c_in[:, 0] - c_in[:, 1]) - (c_10[:, 0] - c_10[:, 1]) - (c_01[:, 0] - c_01[:, 1]) + (c_00[:, 0] - c_00[:, 1])) / SQRT2)

        ref_t = t1_ref[s]
        flips = [k_lab for k_lab in ("S1", "S2", "S3") if grades_25[k_lab] != ref_t[f"w_{k_lab}_grade"]]

        sum_rows.append({
            "sample": s,
            "coupled_11x11_prior_share_pct": round(100.0 * float(ref_t["coupled_prior_share_between"]), 4),
            "indep_5x5_prior_share_pct": round(100.0 * p_share, 4),
            "inward_109Ma_dW1_mean": round(float(dw_in[:, 0].mean()), 6),
            "inward_109Ma_dW2_mean": round(float(dw_in[:, 1].mean()), 6),
            "inward_109Ma_dW3_mean": round(float(dw_in[:, 2].mean()), 6),
            "inward_109Ma_dd_mean": round(float(dd_in.mean()), 6),
            "inward_109Ma_dd_mcse": round(float(dd_in.std(ddof=1) / 10.0), 6),
            "inward_interaction_dd_mean": round(float(inter_d.mean()), 6),
            "inward_max_abs_dW_ge_0p03": int(max(abs(float(dw_in[:, k].mean())) for k in range(3)) >= 0.03),
            "indep_S1_sd": round(sds_25["S1"], 6),
            "indep_S2_sd": round(sds_25["S2"], 6),
            "indep_S3_sd": round(sds_25["S3"], 6),
            "indep_S1_grade": grades_25["S1"],
            "indep_S2_grade": grades_25["S2"],
            "indep_S3_grade": grades_25["S3"],
            "grade_flips_vs_coupled_table1": ";".join(flips) if flips else "none",
        })

    csvs = [
        ("mr22_response_surface_15x25.csv", list(surf_rows[0].keys()), surf_rows),
        ("mr22_indep_shift_summary_15.csv", list(sum_rows[0].keys()), sum_rows),
    ]
    rep = summarize_gate_outcomes(rows)
    rep["median_indep_5x5_prior_share_pct"] = round(100.0 * float(np.median(indep_shares)), 4)
    return csvs, rep


def summarize_mr23(rows: list[dict], smoke: bool) -> tuple[list[CsvSpec], dict]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(str(r["cell_id"]), int(r["ladder_steps"]))].append(r)

    if not smoke and len(grouped) != 54:
        raise RuntimeError(f"[mr23] Expected 54 (cell_id, ladder_steps) groups, got {len(grouped)}")

    max_step_budget = max(int(r["ladder_steps"]) for r in rows)
    ladder_rows: list[dict] = []
    for (cid, steps), sub in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        sub = sorted(sub, key=lambda x: int(x["rep_idx"]))
        if not smoke and len(sub) != 4:
            raise RuntimeError(f"[mr23] Expected 4 independent runs for ({cid}, steps={steps}), got {len(sub)}")

        w1 = np.array([float(x["w_S1_mean"]) for x in sub])
        w2 = np.array([float(x["w_S2_mean"]) for x in sub])
        w3 = np.array([float(x["w_S3_mean"]) for x in sub])
        d_m = np.array([float(x["d_mean"]) for x in sub])
        has_4runs = len(sub) == 4
        max_4run_ptp = max(float(np.ptp(w1)), float(np.ptp(w2)), float(np.ptp(w3))) if has_4runs else math.nan
        d_4run_ptp = float(np.ptp(d_m)) if has_4runs else math.nan
        max_rhat = max(float(x["rhat"]) for x in sub)

        r0 = sub[0]
        psq_diffs = [float(x["max_abs_diff_vs_psq"]) for x in sub if math.isfinite(float(x["max_abs_diff_vs_psq"]))]
        prod_diffs = [float(x["max_abs_diff_vs_prod"]) for x in sub if math.isfinite(float(x["max_abs_diff_vs_prod"]))]
        unmet_tags = sorted({t for x in sub if not bool(x["passed"]) for t in str(x["failure"]).split(",") if t})

        if psq_diffs:
            psq_status = "PASS" if max(psq_diffs) <= 0.003 else "FAIL"
        else:
            psq_status = "UNCHECKED"

        ladder_rows.append({
            "cell_id": cid,
            "category": r0["category"],
            "sample": r0["sample"],
            "bootstrap_idx": int(r0["bootstrap_idx"]),
            "mean_shift": float(r0["mean_shift"]),
            "sigma_shift": float(r0["sigma_shift"]),
            "ladder_steps": steps,
            "n_independent_runs": len(sub),
            "runs_gate_passed": sum(1 for x in sub if bool(x["passed"])),
            "runs_gate_unmet": sum(1 for x in sub if not bool(x["passed"])),
            "unmet_reasons": ";".join(unmet_tags) if unmet_tags else "none",
            "w_S1_4run_mean": round(float(w1.mean()), 6),
            "w_S2_4run_mean": round(float(w2.mean()), 6),
            "w_S3_4run_mean": round(float(w3.mean()), 6),
            "max_4run_w_range": round(max_4run_ptp, 6) if math.isfinite(max_4run_ptp) else "",
            "d_4run_range": round(d_4run_ptp, 6) if math.isfinite(d_4run_ptp) else "",
            "max_split_rhat": round(max_rhat, 6),
            "min_bulk_ess": round(min(float(x["bulk"]) for x in sub), 1),
            "min_tail_ess": round(min(float(x["tail"]) for x in sub), 1),
            "max_8chain_seed_range": round(max(float(x["seed_range"]) for x in sub), 6),
            "max_chain_share": round(max(float(x["max_chain_share"]) for x in sub), 6),
            "mean_isir_accept": round(float(np.mean([float(x["acceptance_fraction"]) for x in sub])), 5),
            "mean_rw_accept": round(float(np.mean([float(x["rw_accept"]) for x in sub])), 5),
            "prod_prev_failure": str(r0["prod_prev_failure"]),
            "prod_prev_seed_range": round(float(r0["prod_prev_seed_range"]), 6) if math.isfinite(float(r0["prod_prev_seed_range"])) else "",
            "mean_max_diff_vs_prod": round(float(np.mean(prod_diffs)), 6) if prod_diffs else "",
            "max_diff_vs_prod": round(float(max(prod_diffs)), 6) if prod_diffs else "",
            "mean_max_diff_vs_psq": round(float(np.mean(psq_diffs)), 6) if psq_diffs else "",
            "max_diff_vs_psq": round(float(max(psq_diffs)), 6) if psq_diffs else "",
            "psq_le_0p003_status": psq_status,
            "range_le_0p005_pass": int(max_4run_ptp <= 0.005) if math.isfinite(max_4run_ptp) else "",
            "rhat_lt_1p002_pass": int(max_rhat < 1.002),
        })

    by_rung_gate: dict[str, dict] = {}
    for st_val in sorted({int(r["ladder_steps"]) for r in rows}):
        by_rung_gate[str(st_val)] = summarize_gate_outcomes([r for r in rows if int(r["ladder_steps"]) == st_val])

    top_rung = [r for r in ladder_rows if int(r["ladder_steps"]) == max_step_budget]
    top_ranges = [float(r["max_4run_w_range"]) for r in top_rung if r["max_4run_w_range"] != ""]
    top_range_flags = [int(r["range_le_0p005_pass"]) for r in top_rung if r["range_le_0p005_pass"] != ""]
    csvs: list[CsvSpec] = [("mr23_longrun_ladder_summary.csv", list(ladder_rows[0].keys()), ladder_rows)]
    rep = {
        **summarize_gate_outcomes(rows),
        "by_step_rung": by_rung_gate,
        "top_step_budget": max_step_budget,
        "top_rung_cells": len(top_rung),
        "top_rung_max_4run_w_range": max(top_ranges) if top_ranges else None,
        "top_rung_cells_range_le_0p005": sum(top_range_flags) if top_range_flags else None,
        "top_rung_max_rhat": max(float(r["max_split_rhat"]) for r in top_rung),
        "top_rung_cells_rhat_lt_1p002": sum(int(r["rhat_lt_1p002_pass"]) for r in top_rung),
        "top_rung_psq_pass": sum(1 for r in top_rung if r["psq_le_0p003_status"] == "PASS"),
        "top_rung_psq_fail": sum(1 for r in top_rung if r["psq_le_0p003_status"] == "FAIL"),
        "top_rung_psq_unchecked": sum(1 for r in top_rung if r["psq_le_0p003_status"] == "UNCHECKED"),
    }
    return csvs, rep


# -----------------------------------------------------------------------------
# Main: Validate Everything In-Memory First -> Re-verify Input Digests -> Atomic Publish
# -----------------------------------------------------------------------------

def _clear_published_merge_outputs(res_root: Path) -> None:
    """Invalidate any stale published merge artifacts so a failed merge never leaves old PASS sentinels."""
    if not res_root.is_dir():
        return
    (res_root / "RESULTS_SHA256SUMS.txt").unlink(missing_ok=True)
    sum_dir = res_root / "summary"
    (sum_dir / "SUITE_SUMMARY.json").unlink(missing_ok=True)
    for csv_name in KNOWN_SUMMARY_CSVS:
        (sum_dir / csv_name).unlink(missing_ok=True)
    for mod in MODULE_IDS:
        (res_root / mod / f"{mod}_merged.parquet").unlink(missing_ok=True)


def _reverify_stage1_snapshot(
    *,
    verified_input_digests: dict[Path, str],
    verified_data_digests: dict[Path, str],
    data_dir: Path,
    stage1_data_sha: str,
    stage1_payload_sha: str,
    stage1_code_sha: str,
) -> None:
    if current_payload_sha256() != stage1_payload_sha:
        raise RuntimeError("Concurrent payload.sha256 modification detected during merge; aborting publish")
    if current_code_sha256() != stage1_code_sha:
        raise RuntimeError("Concurrent code/*.py modification detected during merge; aborting publish")
    for dp, exp_dsha in sorted(verified_data_digests.items(), key=lambda x: str(x[0])):
        if not dp.is_file() or sha256_file(dp) != exp_dsha:
            raise RuntimeError(f"Input data file modified mid-merge: {dp}; aborting publish")
    if current_data_sha256(data_dir) != stage1_data_sha:
        raise RuntimeError("Input --data-dir digest changed mid-merge; aborting publish")
    for ip, exp_isha in sorted(verified_input_digests.items(), key=lambda x: str(x[0])):
        if not ip.is_file() or sha256_file(ip) != exp_isha:
            raise RuntimeError(f"Verified module input modified mid-merge: {ip}; aborting publish")


def _stage_parquet_tmp(tab: pa.Table, dest: Path) -> tuple[Path, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_sibling(dest)
    pq.write_table(tab, tmp, compression="zstd")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    return tmp, sha256_file(tmp)


def _stage_csv_tmp(dest: Path, fieldnames: list[str], rows: list[dict]) -> tuple[Path, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_sibling(dest)
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    return tmp, sha256_file(tmp)


def _stage_text_tmp(dest: Path, text: str) -> tuple[Path, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_sibling(dest)
    raw = text.encode("utf-8")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return tmp, hashlib.sha256(raw).hexdigest()


def main(
    argv: list[str] | None = None,
    _pre_publish_hook: Callable[[], None] | None = None,
) -> None:
    ap = argparse.ArgumentParser(description="Verify, merge & atomically publish all 6 Option 4 modules")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-mac-mr13-2way", action="store_true")
    args = ap.parse_args(argv)

    data_dir = args.data_dir.resolve()
    res_root = (args.results_dir or (DEFAULT_RESULTS_DIR / "smoke" if args.smoke else DEFAULT_RESULTS_DIR)).resolve()
    sum_dir = res_root / "summary"
    exp_map = EXPECTED_SMOKE_COUNTS if args.smoke else EXPECTED_FULL_COUNTS

    # Invalidate any pre-existing published merge sentinels/tables before Stage 1 so a Stage-1
    # failure exits cleanly without leaving stale RESULTS_SHA256SUMS.txt or SUITE_SUMMARY.json.
    _clear_published_merge_outputs(res_root)

    # Snapshot Stage-1 provenance & input --data-dir digests
    stage1_payload_sha = current_payload_sha256()
    stage1_code_sha = current_code_sha256()
    verified_data_digests: dict[Path, str] = {
        p.resolve(): sha256_file(p) for _, p in list_required_data_files(data_dir)
    }
    stage1_data_sha = current_data_sha256(data_dir)

    # Phase 1: Full verification & summary construction strictly in memory (zero final files written)
    ref_cen = load_ref_central(data_dir)
    merged_tables: dict[str, pa.Table] = {}
    loaded_rows: dict[str, list[dict]] = {}
    verified_input_digests: dict[Path, str] = {}
    verified_aux_by_mod: dict[str, list[Path]] = {}
    verified_aux_blobs_by_mod: dict[str, dict[str, tuple[Path, str, bytes]]] = {}

    for mod in ("mr11", "mr12_15", "mr13", "mr21", "mr22", "mr23"):
        mod_dir = res_root / mod
        m_tab, m_rows, _, m_aux_blobs = load_and_verify_module_shards(
            mod_dir=mod_dir,
            mod_name=mod,
            expected_total=exp_map[mod],
            smoke=args.smoke,
            data_dir=data_dir,
            allow_mac_mr13_2way=args.allow_mac_mr13_2way,
            verified_input_digests=verified_input_digests,
        )
        aux_paths = validate_module_rows_and_artifacts(
            mod_name=mod,
            mod_dir=mod_dir,
            rows=m_rows,
            aux_blobs=m_aux_blobs,
            data_dir=data_dir,
            smoke=args.smoke,
            allow_mac_mr13_2way=args.allow_mac_mr13_2way,
        )
        merged_tables[mod] = m_tab
        loaded_rows[mod] = m_rows
        verified_aux_by_mod[mod] = aux_paths
        verified_aux_blobs_by_mod[mod] = m_aux_blobs

    csv_jobs: list[CsvSpec] = []
    mod_reports: dict[str, dict] = {}

    for mod, builder in (
        ("mr11", lambda: summarize_mr11(loaded_rows["mr11"], ref_cen, smoke=args.smoke)),
        ("mr12_15", lambda: summarize_mr12_15(loaded_rows["mr12_15"], ref_cen, smoke=args.smoke)),
        ("mr13", lambda: summarize_mr13(loaded_rows["mr13"], smoke=args.smoke)),
        ("mr21", lambda: summarize_mr21(loaded_rows["mr21"], ref_cen, verified_aux_blobs_by_mod["mr21"], smoke=args.smoke)),
        ("mr22", lambda: summarize_mr22(loaded_rows["mr22"], ref_cen, data_dir, smoke=args.smoke)),
        ("mr23", lambda: summarize_mr23(loaded_rows["mr23"], smoke=args.smoke)),
    ):
        m_csvs, m_rep = builder()
        csv_jobs.extend(m_csvs)
        mod_reports[mod] = m_rep

    total_verified_rows = sum(len(v) for v in loaded_rows.values())
    total_isir_fits = (
        len(loaded_rows["mr11"])
        + len(loaded_rows["mr12_15"])
        + int(mod_reports["mr13"]["isir_runs_total"])
        + len(loaded_rows["mr21"])
        + len(loaded_rows["mr22"])
        + len(loaded_rows["mr23"])
    )
    total_isir_passed = (
        int(mod_reports["mr11"]["gate_passed"])
        + int(mod_reports["mr12_15"]["gate_passed"])
        + int(mod_reports["mr13"]["isir_gate_passed"])
        + int(mod_reports["mr21"]["gate_passed"])
        + int(mod_reports["mr22"]["gate_passed"])
        + int(mod_reports["mr23"]["gate_passed"])
    )
    total_isir_unmet = total_isir_fits - total_isir_passed

    suite_report = {
        "completed_utc": utc_now(),
        "smoke": bool(args.smoke),
        "payload_sha256": stage1_payload_sha,
        "code_sha256": stage1_code_sha,
        "data_sha256": stage1_data_sha,
        "missing_tasks": 0,
        "corrupt_or_nan_fits": 0,
        "compute_verification": {
            "status": "PASS",
            "verified_total_rows": total_verified_rows,
            "verified_mr11_traces": len(verified_aux_by_mod["mr11"]),
            "verified_mr21_ppc_curves": len(verified_aux_by_mod["mr21"]),
        },
        "scientific_gate_summary": {
            "note": "All unmet fits are retained in full for audit; R23 short-rung unmet runs are expected diagnostic controls.",
            "isir_fits_total": total_isir_fits,
            "isir_gate_passed": total_isir_passed,
            "isir_gate_unmet": total_isir_unmet,
            "isir_gate_pass_rate": round(total_isir_passed / max(total_isir_fits, 1), 6),
        },
        "modules": mod_reports,
    }

    # Phase 2: Stage all outputs to fsynced temp files, re-verify Stage-1 input digests, then commit atomically
    sum_dir.mkdir(parents=True, exist_ok=True)
    sha_path = res_root / "RESULTS_SHA256SUMS.txt"
    staged_items: list[tuple[Path, Path, str]] = []  # (tmp_path, dest_path, digest)
    published_files: list[Path] = []
    committed = False

    try:
        for mod, m_tab in merged_tables.items():
            merged_pq_path = (res_root / mod / f"{mod}_merged.parquet").resolve()
            tmp_p, d_sha = _stage_parquet_tmp(m_tab, merged_pq_path)
            staged_items.append((tmp_p, merged_pq_path, d_sha))

        for csv_name, fieldnames, c_rows in csv_jobs:
            c_path = (sum_dir / csv_name).resolve()
            tmp_p, d_sha = _stage_csv_tmp(c_path, fieldnames, c_rows)
            staged_items.append((tmp_p, c_path, d_sha))

        summary_json_path = (sum_dir / "SUITE_SUMMARY.json").resolve()
        summary_text = json.dumps(suite_report, indent=2, ensure_ascii=False) + "\n"
        tmp_sum, sum_sha = _stage_text_tmp(summary_json_path, summary_text)
        staged_items.append((tmp_sum, summary_json_path, sum_sha))

        if _pre_publish_hook is not None:
            _pre_publish_hook()

        # Re-verify every Stage-1 input digest BEFORE publishing ANY merged table, CSV, or summary JSON
        _reverify_stage1_snapshot(
            verified_input_digests=verified_input_digests,
            verified_data_digests=verified_data_digests,
            data_dir=data_dir,
            stage1_data_sha=stage1_data_sha,
            stage1_payload_sha=stage1_payload_sha,
            stage1_code_sha=stage1_code_sha,
        )

        # Build RESULTS_SHA256SUMS.txt strictly from Stage-1 verified input digests + staged output digests
        manifest_digests: dict[Path, str] = dict(verified_input_digests)
        for _, dest_p, out_sha in staged_items:
            if dest_p in manifest_digests:
                raise RuntimeError(f"Output path collides with verified input path: {dest_p}")
            manifest_digests[dest_p] = out_sha

        all_this_run = sorted(manifest_digests.keys(), key=lambda p: p.relative_to(res_root).as_posix())
        if not args.smoke:
            for p in all_this_run:
                rel_parts = p.relative_to(res_root).parts
                if rel_parts and rel_parts[0].startswith("smoke"):
                    raise RuntimeError(f"Formal manifest contaminated by smoke path: {p}")

        sha_lines = "".join(
            f"{manifest_digests[p]}  {p.relative_to(res_root).as_posix()}\n" for p in all_this_run
        )

        touched_dirs: set[Path] = set()
        for tmp_p, dest_p, _ in staged_items:
            os.replace(tmp_p, dest_p)
            published_files.append(dest_p)
            touched_dirs.add(dest_p.parent)
        for d_parent in touched_dirs:
            _fsync_dir(d_parent)

        # Final post-replace guard before writing RESULTS_SHA256SUMS.txt completion sentinel
        _reverify_stage1_snapshot(
            verified_input_digests=verified_input_digests,
            verified_data_digests=verified_data_digests,
            data_dir=data_dir,
            stage1_data_sha=stage1_data_sha,
            stage1_payload_sha=stage1_payload_sha,
            stage1_code_sha=stage1_code_sha,
        )
        for _, dest_p, out_sha in staged_items:
            if not dest_p.is_file() or sha256_file(dest_p) != out_sha:
                raise RuntimeError(f"Published output modified before manifest seal: {dest_p}")

        atomic_write_text(sha_path, sha_lines)
        committed = True
    finally:
        for tmp_p, _, _ in staged_items:
            if tmp_p.exists():
                tmp_p.unlink(missing_ok=True)
        if not committed:
            sha_path.unlink(missing_ok=True)
            for dest_p in published_files:
                dest_p.unlink(missing_ok=True)

    print(
        f"[merge_results] SUCCESS (smoke={args.smoke}): verified {total_verified_rows} rows "
        f"(i-SIR passed={total_isir_passed}/{total_isir_fits}, retained unmet={total_isir_unmet}), "
        f"atomically published {len(published_files)} outputs and {sha_path} ({len(all_this_run)} entries)",
        flush=True,
    )


if __name__ == "__main__":
    main()
