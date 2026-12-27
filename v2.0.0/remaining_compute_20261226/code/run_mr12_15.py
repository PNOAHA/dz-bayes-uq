#!/usr/bin/env python3
"""Module M-R12/15: Paired n^(-1/2) scaling, Fixed-Shape Bayes/EM/Quadrature, & 7-arm causal ablation.

Runs under Cluster Python #1 (NO pandas/torch/emcee).
Full Option 4 workload:
  1. Paired m-scaling + Fixed-Shape comparison (R1.2a, R1.2b):
     - R31370-S12652: m in {10, 16, 24, 38, 59, 91}, B=200 paired resamples + b=-1 at m=91
     - 05FW007:       m in {10, 14, 20, 28, 40, 57}, B=200 paired resamples + b=-1 at m=57
     - SL0929:        full m=76 control, B=100 paired resamples (b=0..99) + b=-1
     - Fixed-Shape Bayes (2D i-SIR+RW) + paired Fixed-Shape EM + exact 2D Gauss-Legendre
       quadrature verification: 1,201 + 1,201 + 101 = 2,503 fits
     - Free-Shape Bayes (8D, u=0, v=0):
       m < n (2 x 5 x 200 = 2,000) + m == n new boots b=100..199 (2 x 100 = 200)
       + b = -1 original anchors for S12652, 05FW007, SL0929 (3) = 2,203 fits
       (m == n for b=0..99 reused directly from deploy/data/ref_central_1500.csv)
  2. Parameter-locking causal ablation (R1.2c + R1.5):
     - 7 clamped configs (clamp_mu_S1, clamp_mu_S2, clamp_mu_S3, clamp_sig_S1,
       clamp_sig_S2, clamp_sig_S3, clamp_mu_S1_sig_S2) on R31370-S12652 & 05FW007
       across 101 datasets (b=-1 + b=0..99) = 1,414 fits.
  - Total new Bayes MCMC fits = 6,120 (+ 2,503 algebraic EM + 2,503 exact 2D quadrature).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from core_sampler import (
    BURN,
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    E_S1S2,
    L2,
    SQRT2,
    STEPS,
    ClampedModel,
    Standard8DModel,
    ages_fingerprint,
    atomic_write_parquet,
    can_skip_rank,
    get_sample_ages,
    hash_task_keys,
    load_Cluster_Samples,
    resolve_rank_and_world,
    run_gated_fit,
    suite_metadata,
    write_rank_manifest,
)

MODULE_ID = "M_R12_15"
BASE_SEED = 20260609

REF_ENDMEMBERS = np.array([[130.0, 15.0], [280.0, 30.0], [1900.0, 100.0]], dtype=np.float64)

M_LADDERS = {
    "R31370-S12652": [10, 16, 24, 38, 59, 91],
    "05FW007": [10, 14, 20, 28, 40, 57],
}

ABLATION_CONFIGS: dict[str, list[int]] = {
    "clamp_mu_S1": [0, 1, 3, 4, 5, 6, 7],
    "clamp_mu_S2": [0, 1, 2, 4, 5, 6, 7],
    "clamp_mu_S3": [0, 1, 2, 3, 5, 6, 7],
    "clamp_sig_S1": [0, 1, 2, 3, 4, 6, 7],
    "clamp_sig_S2": [0, 1, 2, 3, 4, 5, 7],
    "clamp_sig_S3": [0, 1, 2, 3, 4, 5, 6],
    "clamp_mu_S1_sig_S2": [0, 1, 3, 4, 5, 7],
}

_GL_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def fixed_em_single(ages: np.ndarray, max_iter: int = 3000) -> np.ndarray:
    """Exact concave simplex EM from m3_nscaling_probe.py."""
    mu, sig = REF_ENDMEMBERS[:, 0], REF_ENDMEMBERS[:, 1]
    z = (ages[:, None] - mu[None, :]) / sig[None, :]
    lp = -0.5 * (z * z) - np.log(sig[None, :]) - 0.5 * L2
    lp -= lp.max(axis=1, keepdims=True)
    L = np.exp(lp)
    w = np.full(3, 1.0 / 3.0, dtype=np.float64)
    for _ in range(max_iter):
        R = w[None, :] * L
        R /= R.sum(axis=1, keepdims=True)
        w_new = R.mean(axis=0)
        if float(np.max(np.abs(w_new - w))) < 1e-11:
            return w_new
        w = w_new
    return w


def _simplex_gl_nodes(n_gl: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """2D Gauss-Legendre rule on simplex w = (x, (1-x)y, (1-x)(1-y)) under Dirichlet(1,1,1)."""
    if n_gl in _GL_CACHE:
        return _GL_CACHE[n_gl]
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    u = 0.5 * (nodes + 1.0)
    wu = 0.5 * weights
    xx, yy = np.meshgrid(u, u, indexing="ij")
    wx, wy = np.meshgrid(wu, wu, indexing="ij")
    x_flat = xx.ravel()
    y_flat = yy.ravel()
    w1 = x_flat
    w2 = (1.0 - x_flat) * y_flat
    w3 = (1.0 - x_flat) * (1.0 - y_flat)
    W_pts = np.column_stack([w1, w2, w3])
    # Dirichlet(1,1,1) density is 2 on projected (w1, w2) triangle; Jacobian of Duffy map is (1 - x)
    log_qweight = np.log(np.maximum(2.0 * (1.0 - x_flat) * wx.ravel() * wy.ravel(), 1e-300))
    _GL_CACHE[n_gl] = (W_pts, log_qweight, w1 - w2, (w1 - w2) / SQRT2)
    return _GL_CACHE[n_gl]


def fixed_bayes_quad2d(ages: np.ndarray, n_gl: int = 64) -> dict[str, float]:
    """Exact deterministic 2D Gauss-Legendre posterior moments for Fixed-Shape Bayes."""
    W_pts, log_qw, D_pts, d_pts = _simplex_gl_nodes(n_gl)
    mu, sig = REF_ENDMEMBERS[:, 0], REF_ENDMEMBERS[:, 1]
    a_uniq, counts = np.unique(ages, return_counts=True)
    z = (a_uniq[:, None] - mu[None, :]) / sig[None, :]
    log_phi = -0.5 * (z * z) - np.log(sig[None, :]) - 0.5 * L2
    shift = log_phi.max(axis=1, keepdims=True)
    phi_scaled = np.exp(log_phi - shift)  # (U, 3)
    mix_scaled = np.maximum(W_pts @ phi_scaled.T, 1e-300)  # (Q, U)
    ll = np.log(mix_scaled) @ counts + float((shift[:, 0] @ counts))
    lw = ll + log_qw
    logZ = float(logsumexp(lw))
    prob = np.exp(lw - logZ)

    w_mean = prob @ W_pts
    diff_W = W_pts - w_mean[None, :]
    cov_W = (diff_W.T * prob) @ diff_W
    w_std = np.sqrt(np.maximum(np.diag(cov_W), 0.0))
    d_mean = float(prob @ d_pts)
    d_var = max(0.0, float(prob @ ((d_pts - d_mean) ** 2)))
    lam, V = np.linalg.eigh(cov_W)
    v1 = V[:, -1]
    ang = math.degrees(math.acos(min(1.0, abs(float(v1 @ E_S1S2)))))
    return {
        "quad_logZ": logZ,
        "quad_w_S1_mean": float(w_mean[0]),
        "quad_w_S2_mean": float(w_mean[1]),
        "quad_w_S3_mean": float(w_mean[2]),
        "quad_w_S1_std": float(w_std[0]),
        "quad_w_S2_std": float(w_std[1]),
        "quad_w_S3_std": float(w_std[2]),
        "quad_d_mean": d_mean,
        "quad_d_std": math.sqrt(d_var),
        "quad_eig1_sd": math.sqrt(max(0.0, float(lam[-1]))),
        "quad_angle_deg": ang,
    }


def build_tasks(smoke: bool) -> list[tuple[str, str, int, int]]:
    """Return list of (arm_id, short_sample, m_size, b_idx) tasks."""
    if smoke:
        return [
            ("fixed_2d", "R31370-S12652", 91, -1),
            ("free_8d", "R31370-S12652", 24, 0),
            ("clamp_mu_S1", "R31370-S12652", 91, 0),
            ("clamp_mu_S1_sig_S2", "05FW007", 57, 0),
        ]

    tasks: list[tuple[str, str, int, int]] = []
    # 1. Fixed-Shape 2D (+ EM + 2D quadrature)
    for s, ladder in M_LADDERS.items():
        n_full = ladder[-1]
        tasks.append(("fixed_2d", s, n_full, -1))
        for m_sz in ladder:
            for b in range(200):
                tasks.append(("fixed_2d", s, m_sz, b))
    tasks.append(("fixed_2d", "SL0929", 76, -1))
    for b in range(100):
        tasks.append(("fixed_2d", "SL0929", 76, b))

    # 2. Free-Shape 8D (m < n for b=0..199; m == n for b=-1 and b=100..199)
    for s, ladder in M_LADDERS.items():
        n_full = ladder[-1]
        tasks.append(("free_8d", s, n_full, -1))
        for m_sz in ladder[:-1]:
            for b in range(200):
                tasks.append(("free_8d", s, m_sz, b))
        for b in range(100, 200):
            tasks.append(("free_8d", s, n_full, b))
    tasks.append(("free_8d", "SL0929", 76, -1))

    # 3. 7-arm Parameter-Locking Causal Ablation on S12652 and 05FW007 (b=-1 and b=0..99)
    for cfg_name in ABLATION_CONFIGS:
        for s, n_full in (("R31370-S12652", 91), ("05FW007", 57)):
            tasks.append((cfg_name, s, n_full, -1))
            for b in range(100):
                tasks.append((cfg_name, s, n_full, b))

    return tasks


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="M-R12/15 paired m-scaling & causal parameter-locking ablation")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--world-size", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    rank, world = resolve_rank_and_world(args.rank, args.world_size)
    out_dir = args.out_dir or (DEFAULT_RESULTS_DIR / ("smoke/mr12_15" if args.smoke else "mr12_15"))
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_Cluster_Samples(args.data_dir)
    all_tasks = build_tasks(smoke=args.smoke)
    my_tasks = all_tasks[rank::world]
    my_keys = [[arm, s, int(m_sz), int(b)] for arm, s, m_sz, b in my_tasks]
    task_keys_sha = hash_task_keys(my_keys)

    shard_pq = out_dir / f"shard_{rank:04d}_of_{world:04d}.parquet"
    done_json = out_dir / f"rank_{rank:04d}_of_{world:04d}.json"
    if can_skip_rank(
        done_json=done_json,
        shard_pq=shard_pq,
        out_dir=out_dir,
        module_id=MODULE_ID,
        rank=rank,
        world=world,
        smoke=args.smoke,
        expected_rows=len(my_tasks),
        task_keys_sha256=task_keys_sha,
        data_dir=args.data_dir,
        force=args.force,
    ):
        print(f"[{MODULE_ID}] rank {rank}/{world} verified complete ({len(my_tasks)} rows)", flush=True)
        return

    steps_pair = (1024, 2048) if args.smoke else STEPS
    burn = 128 if args.smoke else BURN

    t_start = perf_counter()
    rows: list[dict] = []

    for arm_id, short_s, m_sz, b_idx in my_tasks:
        full_name, raw_ages = samples[short_s]
        n_full = int(len(raw_ages))
        age = get_sample_ages((full_name, raw_ages), b_idx, m=m_sz)
        age_fp = ages_fingerprint(age)

        if arm_id == "fixed_2d":
            model = ClampedModel(age, active_dims=[0, 1], alpha=1.0)
            experiment = "scaling_and_fixed"
            allow_rel = True
        elif arm_id == "free_8d":
            model = Standard8DModel(age, u=0.0, v=0.0, alpha=1.0)
            experiment = "scaling_and_fixed"
            allow_rel = m_sz < 25
        else:
            model = ClampedModel(age, active_dims=ABLATION_CONFIGS[arm_id], alpha=1.0)
            experiment = "parameter_ablation"
            allow_rel = True

        row = run_gated_fit(
            module_id=MODULE_ID,
            model=model,
            full_name=full_name,
            seed_key_tuple=(BASE_SEED, arm_id, full_name, m_sz, b_idx),
            pos_coord=(0.0, 0.0),
            pool=None,
            alt_start=False,
            steps_pair=steps_pair,
            burn=burn,
            allow_relaxed_modes=allow_rel,
            save_trace=False,
        )

        # Populate EM + exact 2D Gauss-Legendre quadrature columns on fixed_2d rows
        if arm_id == "fixed_2d":
            w_em = fixed_em_single(age)
            q64 = fixed_bayes_quad2d(age, n_gl=64)
            q96_diff = math.nan
            if b_idx <= 0:
                q96 = fixed_bayes_quad2d(age, n_gl=96)
                q96_diff = max(
                    abs(q64[f"quad_w_S{k}_mean"] - q96[f"quad_w_S{k}_mean"]) for k in (1, 2, 3)
                )
                if q96_diff > 1e-8:
                    raise RuntimeError(f"2D quadrature convergence failure on {short_s} m={m_sz} b={b_idx}: {q96_diff}")
            isir_vs_quad = max(
                abs(float(row[f"w_S{k}_mean"]) - q64[f"quad_w_S{k}_mean"]) for k in (1, 2, 3)
            )
            row.update({
                "em_w_S1": float(w_em[0]),
                "em_w_S2": float(w_em[1]),
                "em_w_S3": float(w_em[2]),
                "em_d": float((w_em[0] - w_em[1]) / SQRT2),
                **q64,
                "quad64_vs_96_max_diff": float(q96_diff),
                "isir_vs_quad64_max_w_diff": float(isir_vs_quad),
            })
        else:
            row.update({
                "em_w_S1": math.nan,
                "em_w_S2": math.nan,
                "em_w_S3": math.nan,
                "em_d": math.nan,
                "quad_logZ": math.nan,
                "quad_w_S1_mean": math.nan,
                "quad_w_S2_mean": math.nan,
                "quad_w_S3_mean": math.nan,
                "quad_w_S1_std": math.nan,
                "quad_w_S2_std": math.nan,
                "quad_w_S3_std": math.nan,
                "quad_d_mean": math.nan,
                "quad_d_std": math.nan,
                "quad_eig1_sd": math.nan,
                "quad_angle_deg": math.nan,
                "quad64_vs_96_max_diff": math.nan,
                "isir_vs_quad64_max_w_diff": math.nan,
            })

        row.update({
            "module": MODULE_ID,
            "experiment": experiment,
            "arm": arm_id,
            "active_dim": int(model.dim),
            "data_kind": "original" if b_idx < 0 else "bootstrap",
            "bootstrap_idx": int(b_idx),
            "n_full": n_full,
            "m_zircons": int(m_sz),
            "n_zircons": int(len(age)),
            "ages_sha256_16": age_fp,
            "base_seed": BASE_SEED,
            "rank": rank,
            "world_size": world,
        })
        rows.append(row)

    if rows:
        atomic_write_parquet(rows, shard_pq, suite_metadata(MODULE_ID, {"smoke": args.smoke}))

    elapsed = perf_counter() - t_start
    write_rank_manifest(
        done_json=done_json,
        shard_pq=shard_pq,
        out_dir=out_dir,
        module_id=MODULE_ID,
        rank=rank,
        world=world,
        smoke=args.smoke,
        expected_rows=len(my_tasks),
        written_rows=len(rows),
        task_keys_sha256=task_keys_sha,
        elapsed_s=elapsed,
        data_dir=args.data_dir,
    )
    print(f"[{MODULE_ID}] rank {rank}/{world} done: {len(rows)} fits in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
