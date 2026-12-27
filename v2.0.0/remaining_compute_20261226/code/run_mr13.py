#!/usr/bin/env python3
"""Module M-R13: Soft-direction paired validation (emcee vs PyTorch batched stretch vs CPU i-SIR+RW).

Uses the configured comparison interpreter (`PAPER_E_PY_MR13` with emcee 3.1.6
& torch 2.1.2+cu121), strictly single-threaded CPU float64 (`CUDA_VISIBLE_DEVICES=""`, `TORCH_NUM_THREADS=1`).

Evaluates 30 paired test conditions (all 15 unresampled original samples at central prior + 15
representative bootstrap/shifted conditions including R31370-S12652 & 05FW007) x 4 independent
seeds across all 3 samplers on the exact same moment-matched LogNormal target posterior:
  1. emcee 3.x EnsembleSampler (64 walkers x 15,000 steps, burn_in=3,000, thin=1; plus 5,000-step snapshot)
  2. PyTorch CPU batched Goodman-Weare stretch (64 walkers x 15,000 steps, burn_in=3,000, thin=1; plus 5,000-step snapshot)
  3. CPU i-SIR+RW float64 (8 chains x 4,352 / redo 33,024 steps, burn_in=256, thin=1)

Also records single-thread same-node CPU wall-clock timings for R1.4 implementation benchmark table.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "ARROW_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp
from scipy.stats import wasserstein_distance

from core_sampler import (
    BURN,
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    E_S1S2,
    L2,
    SQRT2,
    STEPS,
    Standard8DModel,
    ages_fingerprint,
    atomic_write_parquet,
    build_warm_bank,
    can_skip_rank,
    get_sample_ages,
    hash_task_keys,
    load_Cluster_Samples,
    resolve_rank_and_world,
    run_gated_fit,
    seed_rem4,
    suite_metadata,
    write_rank_manifest,
)

MODULE_ID = "M_R13"
SRC_MEANS = np.array([130.0, 280.0, 1900.0], dtype=np.float64)
SRC_SIGMAS = np.array([15.0, 30.0, 100.0], dtype=np.float64)
QUANT_GRID_201 = np.linspace(0.0, 1.0, 201, dtype=np.float64)


def _init_single_thread_torch():
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return torch


# -----------------------------------------------------------------------------
# Exact Physical-Space Lognormal Target (Shared by emcee & PyTorch Stretch)
# -----------------------------------------------------------------------------

def make_phys_prior(u: float, v: float) -> dict[str, np.ndarray]:
    mc = SRC_MEANS * (1.0 + u)
    ms = SRC_MEANS * 0.10
    sc = SRC_SIGMAS * (1.0 + v)
    ss = SRC_SIGMAS * 0.20
    log_var = np.log1p((ss / sc) ** 2)
    log_scale = np.sqrt(log_var)
    log_loc = np.log(sc) - 0.5 * log_var
    log_norm = -np.log(log_scale) - 0.5 * L2
    return {
        "mc": mc,
        "ms": ms,
        "sc": sc,
        "ss": ss,
        "log_loc": log_loc,
        "log_scale": log_scale,
        "log_norm": log_norm,
    }


def log_posterior_numpy_single(theta: np.ndarray, uniq_ages: np.ndarray, counts: np.ndarray, pr: dict[str, np.ndarray]) -> float:
    w1, w2 = float(theta[0]), float(theta[1])
    w3 = 1.0 - w1 - w2
    if w1 < 0.0 or w2 < 0.0 or w3 < 0.0 or w1 > 1.0 or w2 > 1.0 or w3 > 1.0:
        return -math.inf
    mus = theta[2:5]
    sigs = theta[5:8]
    if np.any(sigs <= 0.0) or not np.all(np.isfinite(theta)):
        return -math.inf

    log_sig = np.log(sigs)
    z_sig = (log_sig - pr["log_loc"]) / pr["log_scale"]
    lp = -0.5 * float(np.sum(((mus - pr["mc"]) / pr["ms"]) ** 2)) + float(np.sum(pr["log_norm"] - log_sig - 0.5 * (z_sig ** 2)))

    w_arr = np.array([max(w1, 1e-300), max(w2, 1e-300), max(w3, 1e-300)], dtype=np.float64)
    diff = (uniq_ages[:, None] - mus[None, :]) / sigs[None, :]
    log_comp = np.log(w_arr[None, :]) - 0.5 * (diff * diff) - log_sig[None, :] - 0.5 * L2
    ll = float(logsumexp(log_comp, axis=1) @ counts)
    out = lp + ll
    return out if math.isfinite(out) else -math.inf


def run_pytorch_stretch_cpu(
    ages: np.ndarray,
    pr: dict[str, np.ndarray],
    n_walkers: int,
    n_steps: int,
    burn_in: int,
    short_steps: int,
    short_burn: int,
    seed_int: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Exact CPU float64 mirror of bayes_gpu_lognormal.run_mcmc_gpu returning full weight cloud."""
    torch = _init_single_thread_torch()
    t0 = perf_counter()
    device = "cpu"
    dtype = torch.float64
    g = torch.Generator(device=device)
    g.manual_seed(int(seed_int % (2 ** 62)))

    ages_t = torch.as_tensor(ages[None, :], device=device, dtype=dtype)  # (1, n)
    mc_t = torch.as_tensor(pr["mc"][None, :], device=device, dtype=dtype)
    ms_t = torch.as_tensor(pr["ms"][None, :], device=device, dtype=dtype)
    sc_t = torch.as_tensor(pr["sc"][None, :], device=device, dtype=dtype)
    ss_t = torch.as_tensor(pr["ss"][None, :], device=device, dtype=dtype)
    lloc_t = torch.as_tensor(pr["log_loc"][None, :], device=device, dtype=dtype)
    lsc_t = torch.as_tensor(pr["log_scale"][None, :], device=device, dtype=dtype)
    lnorm_t = torch.as_tensor(pr["log_norm"][None, :], device=device, dtype=dtype)

    W = n_walkers
    D = 8
    a_stretch = 2.0

    def randn(*s):
        return torch.randn(*s, device=device, generator=g, dtype=dtype)

    def rand(*s):
        return torch.rand(*s, device=device, generator=g, dtype=dtype)

    def eval_lp_torch(th: torch.Tensor) -> torch.Tensor:
        wf = th[..., :2]
        wl = 1.0 - wf.sum(-1, keepdim=True)
        wts = torch.cat([wf, wl], dim=-1)
        mus = th[..., 2:5]
        sgs = th[..., 5:8]
        bad = ((wts < 0).any(-1) | (wts > 1).any(-1) | (sgs <= 0).any(-1) | ~torch.isfinite(th).all(-1))
        sgs_safe = torch.where(bad[..., None], torch.ones_like(sgs), sgs)
        lsig = torch.log(sgs_safe)
        z = (lsig - lloc_t[:, None, :]) / lsc_t[:, None, :]
        w_lp = lnorm_t[:, None, :] - lsig - 0.5 * z.square()
        lp_val = -0.5 * (((mus - mc_t[:, None, :]) / ms_t[:, None, :]) ** 2).sum(-1) + w_lp.sum(-1)
        diff = (ages_t[:, None, :, None] - mus[:, :, None, :]) / sgs_safe[:, :, None, :]
        lcomp = torch.log(wts[:, :, None, :].clamp_min(1e-300)) - 0.5 * diff.square() - lsig[:, :, None, :] - 0.5 * L2
        ll_val = torch.logsumexp(lcomp, dim=-1).sum(-1)
        tot = lp_val + ll_val
        return torch.where(bad, torch.full_like(tot, float("-inf")), tot)

    theta = torch.empty(1, W, D, device=device, dtype=dtype)
    e = -torch.log(rand(1, W, 3).clamp_min(1e-300))
    theta[..., :2] = (e / e.sum(-1, keepdim=True))[..., :2]
    theta[..., 2:5] = mc_t[:, None, :] + 0.1 * ms_t[:, None, :] * randn(1, W, 3)
    theta[..., 5:8] = (sc_t[:, None, :] + 0.1 * ss_t[:, None, :] * randn(1, W, 3)).clamp_min(1e-3)

    lp = eval_lp_torch(theta)
    half = W // 2
    halves = (
        (torch.arange(0, half, device=device), torch.arange(half, W, device=device)),
        (torch.arange(half, W, device=device), torch.arange(0, half, device=device)),
    )

    all_W = np.empty((n_steps, W, 3), dtype=np.float64)
    all_mu_sig = np.empty((n_steps, W, 6), dtype=np.float64)
    acc_sum = 0.0
    acc_cnt = 0
    t_5k = 0.0

    for step in range(n_steps):
        for S, C in halves:
            ns = S.numel()
            jj = C[torch.randint(C.numel(), (1, ns), device=device, generator=g)]
            Xc = torch.gather(theta, 1, jj[..., None].expand(1, ns, D))
            Xs = theta.index_select(1, S)
            z = ((a_stretch - 1.0) * rand(1, ns) + 1.0) ** 2 / a_stretch
            Y = Xc + z[..., None] * (Xs - Xc)
            lpY = eval_lp_torch(Y)
            logacc = (D - 1) * torch.log(z) + lpY - lp.index_select(1, S)
            accept = torch.log(rand(1, ns).clamp_min(1e-300)) < logacc
            theta[:, S, :] = torch.where(accept[..., None], Y, Xs)
            lp[:, S] = torch.where(accept, lpY, lp.index_select(1, S))
            acc_sum += float(accept.to(dtype).sum().item())
            acc_cnt += ns

        th_np = theta[0].numpy()
        w12 = th_np[:, :2]
        all_W[step, :, :2] = w12
        all_W[step, :, 2] = 1.0 - w12.sum(axis=1)
        all_mu_sig[step] = th_np[:, 2:8]
        if step + 1 == short_steps:
            t_5k = perf_counter() - t0

    t_full = perf_counter() - t0
    if t_5k == 0.0:
        t_5k = t_full

    w_full = all_W[burn_in:].reshape(-1, 3)
    ms_full = all_mu_sig[burn_in:].reshape(-1, 6)
    w_short = all_W[short_burn:short_steps:4].reshape(-1, 3)
    return w_full, ms_full, w_short, acc_sum / max(1, acc_cnt), t_full, t_5k


def run_numpy_stretch_cpu(
    ages: np.ndarray,
    pr: dict[str, np.ndarray],
    n_walkers: int,
    n_steps: int,
    burn_in: int,
    short_steps: int,
    short_burn: int,
    seed_int: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Pure-NumPy float64 Goodman-Weare stretch fallback strictly for Xbyak-restricted local Mac smoke."""
    t0 = perf_counter()
    rng = np.random.default_rng(int(seed_int))
    uniq_a, counts = np.unique(ages, return_counts=True)
    uniq_a = uniq_a.astype(np.float64)
    counts = counts.astype(np.float64)
    W = n_walkers
    D = 8
    a_stretch = 2.0

    def eval_lp_batch(th: np.ndarray) -> np.ndarray:
        wf = th[:, :2]
        wl = 1.0 - wf.sum(axis=1, keepdims=True)
        wts = np.hstack([wf, wl])
        mus = th[:, 2:5]
        sgs = th[:, 5:8]
        bad = (
            np.any(wts < 0.0, axis=1)
            | np.any(wts > 1.0, axis=1)
            | np.any(sgs <= 0.0, axis=1)
            | ~np.all(np.isfinite(th), axis=1)
        )
        out = np.full(len(th), -np.inf, dtype=np.float64)
        ok = ~bad
        if not np.any(ok):
            return out
        w_ok = np.maximum(wts[ok], 1e-300)
        m_ok = mus[ok]
        s_ok = sgs[ok]
        lsig = np.log(s_ok)
        z = (lsig - pr["log_loc"][None, :]) / pr["log_scale"][None, :]
        lp_val = -0.5 * np.sum(((m_ok - pr["mc"][None, :]) / pr["ms"][None, :]) ** 2, axis=1) + np.sum(
            pr["log_norm"][None, :] - lsig - 0.5 * (z * z), axis=1
        )
        diff = (uniq_a[None, :, None] - m_ok[:, None, :]) / s_ok[:, None, :]
        lcomp = np.log(w_ok[:, None, :]) - 0.5 * (diff * diff) - lsig[:, None, :] - 0.5 * L2
        ll_val = logsumexp(lcomp, axis=2) @ counts
        tot = lp_val + ll_val
        tot[~np.isfinite(tot)] = -np.inf
        out[ok] = tot
        return out

    theta = np.empty((W, D), dtype=np.float64)
    e = -np.log(np.maximum(rng.random((W, 3)), 1e-300))
    theta[:, :2] = (e / e.sum(axis=1, keepdims=True))[:, :2]
    theta[:, 2:5] = pr["mc"][None, :] + 0.1 * pr["ms"][None, :] * rng.standard_normal((W, 3))
    theta[:, 5:8] = np.maximum(pr["sc"][None, :] + 0.1 * pr["ss"][None, :] * rng.standard_normal((W, 3)), 1e-3)

    lp = eval_lp_batch(theta)
    half = W // 2
    halves = ((np.arange(0, half), np.arange(half, W)), (np.arange(half, W), np.arange(0, half)))

    all_W = np.empty((n_steps, W, 3), dtype=np.float64)
    all_mu_sig = np.empty((n_steps, W, 6), dtype=np.float64)
    acc_sum = 0.0
    acc_cnt = 0
    t_5k = 0.0

    for step in range(n_steps):
        for S, C in halves:
            ns = len(S)
            jj = C[rng.integers(0, len(C), size=ns)]
            Xc = theta[jj]
            Xs = theta[S]
            z = ((a_stretch - 1.0) * rng.random(ns) + 1.0) ** 2 / a_stretch
            Y = Xc + z[:, None] * (Xs - Xc)
            lpY = eval_lp_batch(Y)
            logacc = (D - 1) * np.log(z) + lpY - lp[S]
            accept = np.log(np.maximum(rng.random(ns), 1e-300)) < logacc
            theta[S] = np.where(accept[:, None], Y, Xs)
            lp[S] = np.where(accept, lpY, lp[S])
            acc_sum += float(np.sum(accept))
            acc_cnt += ns

        w12 = theta[:, :2]
        all_W[step, :, :2] = w12
        all_W[step, :, 2] = 1.0 - w12.sum(axis=1)
        all_mu_sig[step] = theta[:, 2:8]
        if step + 1 == short_steps:
            t_5k = perf_counter() - t0

    t_full = perf_counter() - t0
    if t_5k == 0.0:
        t_5k = t_full

    w_full = all_W[burn_in:].reshape(-1, 3)
    ms_full = all_mu_sig[burn_in:].reshape(-1, 6)
    w_short = all_W[short_burn:short_steps:4].reshape(-1, 3)
    return w_full, ms_full, w_short, acc_sum / max(1, acc_cnt), t_full, t_5k


def run_emcee_cpu(
    ages: np.ndarray,
    pr: dict[str, np.ndarray],
    n_walkers: int,
    n_steps: int,
    burn_in: int,
    short_steps: int,
    short_burn: int,
    init_seed: int,
    move_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    import emcee

    t0 = perf_counter()
    uniq_a, counts = np.unique(ages, return_counts=True)
    uniq_a = uniq_a.astype(np.float64)
    counts = counts.astype(np.float64)

    rng_init = np.random.default_rng(init_seed)
    p0 = np.zeros((n_walkers, 8), dtype=np.float64)
    w0 = rng_init.dirichlet(np.ones(3, dtype=np.float64), size=n_walkers)
    p0[:, :2] = w0[:, :2]
    for k in range(3):
        p0[:, 2 + k] = pr["mc"][k] + 0.1 * pr["ms"][k] * rng_init.standard_normal(n_walkers)
        p0[:, 5 + k] = np.maximum(pr["sc"][k] + 0.1 * pr["ss"][k] * rng_init.standard_normal(n_walkers), 1e-3)

    seed32 = int(move_seed % (2 ** 31 - 1))
    np.random.seed(seed32)
    sampler = emcee.EnsembleSampler(n_walkers, 8, log_posterior_numpy_single, args=(uniq_a, counts, pr))
    sampler._random = np.random.RandomState(seed32)

    if short_steps < n_steps:
        state = sampler.run_mcmc(p0, short_steps, progress=False)
        t_5k = perf_counter() - t0
        sampler.run_mcmc(state, n_steps - short_steps, progress=False)
        t_full = perf_counter() - t0
    else:
        sampler.run_mcmc(p0, n_steps, progress=False)
        t_full = perf_counter() - t0
        t_5k = t_full

    chain = sampler.get_chain()  # (n_steps, n_walkers, 8)
    w12 = chain[:, :, :2]
    w3 = 1.0 - w12.sum(axis=2, keepdims=True)
    all_W = np.concatenate([w12, w3], axis=2)

    w_full = all_W[burn_in:].reshape(-1, 3)
    ms_full = chain[burn_in:, :, 2:8].reshape(-1, 6)
    w_short = all_W[short_burn:short_steps:4].reshape(-1, 3)
    acc = float(np.mean(sampler.acceptance_fraction))
    return w_full, ms_full, w_short, acc, t_full, t_5k


def summarize_weight_cloud(
    W: np.ndarray,
    mu_sig: np.ndarray,
    W_short: np.ndarray | None,
    acc_frac: float,
    wall_full_s: float,
    wall_5k_s: float,
) -> dict[str, object]:
    d_diff = W[:, 0] - W[:, 1]
    d_proj = d_diff / SQRT2
    dq05, dq50, dq95 = np.quantile(d_proj, [0.05, 0.50, 0.95])
    Dq05, Dq50, Dq95 = np.quantile(d_diff, [0.05, 0.50, 0.95])
    d_quant201 = np.quantile(d_proj, QUANT_GRID_201)

    cov3 = np.cov(W.T, ddof=1)
    lam, V = np.linalg.eigh(cov3)
    lam = np.maximum(lam, 0.0)
    v1 = V[:, -1].copy()
    if float(v1 @ E_S1S2) < 0.0:
        v1 = -v1
    ang_s1s2 = math.degrees(math.acos(min(1.0, abs(float(v1 @ E_S1S2)))))
    aniso = float(lam[-1] / max(float(lam[-2]), 1e-30))

    d_short_mean = float(((W_short[:, 0] - W_short[:, 1]) / SQRT2).mean()) if W_short is not None and len(W_short) else float(d_proj.mean())
    d_short_std = float(((W_short[:, 0] - W_short[:, 1]) / SQRT2).std(ddof=1)) if W_short is not None and len(W_short) else float(d_proj.std(ddof=1))

    out: dict[str, object] = {
        "n_retained_states": int(len(W)),
        "acceptance_fraction": float(acc_frac),
        "wall_full_s": float(wall_full_s),
        "wall_5k_s": float(wall_5k_s),
        "w_S1_mean": float(W[:, 0].mean()),
        "w_S2_mean": float(W[:, 1].mean()),
        "w_S3_mean": float(W[:, 2].mean()),
        "w_S1_std": float(W[:, 0].std(ddof=1)),
        "w_S2_std": float(W[:, 1].std(ddof=1)),
        "w_S3_std": float(W[:, 2].std(ddof=1)),
        "w_S1_q05": float(np.quantile(W[:, 0], 0.05)),
        "w_S1_q95": float(np.quantile(W[:, 0], 0.95)),
        "w_S2_q05": float(np.quantile(W[:, 1], 0.05)),
        "w_S2_q95": float(np.quantile(W[:, 1], 0.95)),
        "w_S3_q05": float(np.quantile(W[:, 2], 0.05)),
        "w_S3_q95": float(np.quantile(W[:, 2], 0.95)),
        "mu_S1_mean": float(mu_sig[:, 0].mean()),
        "mu_S2_mean": float(mu_sig[:, 1].mean()),
        "mu_S3_mean": float(mu_sig[:, 2].mean()),
        "sig_S1_mean": float(mu_sig[:, 3].mean()),
        "sig_S2_mean": float(mu_sig[:, 4].mean()),
        "sig_S3_mean": float(mu_sig[:, 5].mean()),
        "mc_high": float(np.mean(mu_sig[:, 0] >= 170.0)),
        "mc_down": float(np.mean(mu_sig[:, 2] < 900.0)),
        "d_mean": float(d_proj.mean()),
        "d_std": float(d_proj.std(ddof=1)),
        "d_q05": float(dq05),
        "d_q50": float(dq50),
        "d_q95": float(dq95),
        "d_ci90_width": float(dq95 - dq05),
        "D_diff_mean": float(d_diff.mean()),
        "D_diff_std": float(d_diff.std(ddof=1)),
        "D_diff_q05": float(Dq05),
        "D_diff_q50": float(Dq50),
        "D_diff_q95": float(Dq95),
        "D_diff_ci90_width": float(Dq95 - Dq05),
        "d_short5k_mean": d_short_mean,
        "d_short5k_std": d_short_std,
        "cov_lam1": float(lam[2]),
        "cov_lam2": float(lam[1]),
        "cov_lam3": float(lam[0]),
        "cov_eig1_sd": math.sqrt(float(lam[2])),
        "cov_anisotropy": aniso,
        "cov_angle_S1S2_deg": ang_s1s2,
        "cov_v1_w1": float(v1[0]),
        "cov_v1_w2": float(v1[1]),
        "cov_v1_w3": float(v1[2]),
        "d_quant201_json": json.dumps([round(float(q), 7) for q in d_quant201]),
    }
    return out


def compute_pairwise_cloud_metrics(
    d_a: np.ndarray,
    row_a: dict[str, object],
    d_b: np.ndarray,
    row_b: dict[str, object],
    prefix: str,
) -> dict[str, object]:
    """Exact per-(cond_id, seed_idx) pairwise comparison directly on unaveraged sample clouds."""
    w1 = float(wasserstein_distance(d_a, d_b))
    signed_dd = float(row_a["d_mean"]) - float(row_b["d_mean"])
    sd_diff = float(row_a["d_std"]) - float(row_b["d_std"])
    q05_diff = float(row_a["d_q05"]) - float(row_b["d_q05"])
    q95_diff = float(row_a["d_q95"]) - float(row_b["d_q95"])
    max_ep_diff = max(abs(q05_diff), abs(q95_diff))
    ci90_w_diff = float(row_a["d_ci90_width"]) - float(row_b["d_ci90_width"])
    eig1_ratio = float(row_a["cov_eig1_sd"]) / max(float(row_b["cov_eig1_sd"]), 1e-15)
    aniso_ok = (float(row_a["cov_anisotropy"]) >= 3.0) and (float(row_b["cov_anisotropy"]) >= 3.0)
    if aniso_ok:
        va = np.array(
            [float(row_a["cov_v1_w1"]), float(row_a["cov_v1_w2"]), float(row_a["cov_v1_w3"])],
            dtype=np.float64,
        )
        vb = np.array(
            [float(row_b["cov_v1_w1"]), float(row_b["cov_v1_w2"]), float(row_b["cov_v1_w3"])],
            dtype=np.float64,
        )
        ang = math.degrees(math.acos(min(1.0, abs(float(va @ vb)))))
    else:
        ang = math.nan
    return {
        f"{prefix}_wasserstein1_d": w1,
        f"{prefix}_signed_dd": signed_dd,
        f"{prefix}_abs_dd": abs(signed_dd),
        f"{prefix}_sd_diff": sd_diff,
        f"{prefix}_abs_sd_diff": abs(sd_diff),
        f"{prefix}_q05_diff": q05_diff,
        f"{prefix}_q95_diff": q95_diff,
        f"{prefix}_max_endpoint_abs_diff": max_ep_diff,
        f"{prefix}_ci90_width_diff": ci90_w_diff,
        f"{prefix}_abs_ci90_width_diff": abs(ci90_w_diff),
        f"{prefix}_eig1_ratio": eig1_ratio,
        f"{prefix}_aniso_qualified": bool(aniso_ok),
        f"{prefix}_axis_angle_deg": float(ang),
    }


def empty_pairwise_cloud_metrics(prefix: str) -> dict[str, object]:
    return {
        f"{prefix}_wasserstein1_d": math.nan,
        f"{prefix}_signed_dd": math.nan,
        f"{prefix}_abs_dd": math.nan,
        f"{prefix}_sd_diff": math.nan,
        f"{prefix}_abs_sd_diff": math.nan,
        f"{prefix}_q05_diff": math.nan,
        f"{prefix}_q95_diff": math.nan,
        f"{prefix}_max_endpoint_abs_diff": math.nan,
        f"{prefix}_ci90_width_diff": math.nan,
        f"{prefix}_abs_ci90_width_diff": math.nan,
        f"{prefix}_eig1_ratio": math.nan,
        f"{prefix}_aniso_qualified": False,
        f"{prefix}_axis_angle_deg": math.nan,
    }


def verify_three_way_density_parity(age: np.ndarray, u: float, v: float) -> float:
    """Verify Standard8DModel.physical(z) == log_posterior_numpy_single(theta) to < 1e-10."""
    mdl = Standard8DModel(age, u=u, v=v, alpha=1.0)
    pr = make_phys_prior(u, v)
    uniq_a, counts = np.unique(age, return_counts=True)
    rng = np.random.default_rng(20261226)
    z = rng.normal(scale=0.5, size=(6, 8))
    w, m, s = mdl.decode(z)
    lp_isir = mdl.physical(z)
    max_diff = 0.0
    for i in range(len(z)):
        th = np.r_[w[i, :2], m[i], s[i]]
        lp_np = log_posterior_numpy_single(th, uniq_a.astype(np.float64), counts.astype(np.float64), pr)
        max_diff = max(max_diff, abs(float(lp_isir[i]) - lp_np))
    if max_diff > 1e-10:
        raise RuntimeError(f"Log-posterior parity check failed: max_diff={max_diff}")
    return max_diff


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="M-R13 soft-direction paired validation (Python #2)")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--world-size", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--local-mac-no-emcee", action="store_true", help="Only for local Mac unit test where emcee is absent")
    ap.add_argument(
        "--local-mac-numpy-stretch",
        action="store_true",
        help="Only for Xbyak-restricted local Mac smoke test alongside --smoke --local-mac-no-emcee",
    )
    args = ap.parse_args(argv)

    if args.local_mac_numpy_stretch and not (args.smoke and args.local_mac_no_emcee):
        raise RuntimeError("--local-mac-numpy-stretch is restricted strictly to --smoke --local-mac-no-emcee")
    if not args.local_mac_numpy_stretch:
        _init_single_thread_torch()
    if not args.local_mac_no_emcee:
        import emcee as _emcee_chk  # noqa: F401 — fail fast on cluster if wrong Python is used

    rank, world = resolve_rank_and_world(args.rank, args.world_size)
    out_dir = args.out_dir or (DEFAULT_RESULTS_DIR / ("smoke/mr13" if args.smoke else "mr13"))
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = json.loads((args.data_dir / "m13_conditions_30.json").read_text(encoding="utf-8"))
    samples = load_Cluster_Samples(args.data_dir)

    if args.smoke:
        # Smoke: focal R31370-S12652 and 05FW007 original central conditions, seed_idx=0
        cond_map = {c["sample"]: c for c in spec["conditions"] if c["bootstrap_idx"] == -1}
        all_pairs = [(cond_map["R31370-S12652"], 0), (cond_map["05FW007"], 0)]
        n_steps_full, burn_full = 400, 100
        n_steps_short, burn_short = 200, 50
        isir_steps, isir_burn = (1024, 2048), 128
    else:
        all_pairs = [(c, int(si)) for c in spec["conditions"] for si in spec["seeds_index"]]
        n_steps_full = int(spec["stretch_steps_full"])
        burn_full = int(spec["stretch_burnin_full"])
        n_steps_short = int(spec["stretch_steps_short"])
        burn_short = int(spec["stretch_burnin_short"])
        isir_steps, isir_burn = STEPS, BURN

    my_pairs = all_pairs[rank::world]
    sampler_names = ("isir_rw", "pytorch_stretch_cpu") if args.local_mac_no_emcee else ("isir_rw", "pytorch_stretch_cpu", "emcee")
    my_keys = [[str(c["cond_id"]), smp, int(si)] for c, si in my_pairs for smp in sampler_names]
    task_keys_sha = hash_task_keys(my_keys)
    expected_rows = len(my_keys)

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
        expected_rows=expected_rows,
        task_keys_sha256=task_keys_sha,
        data_dir=args.data_dir,
        force=args.force,
    ):
        print(f"[{MODULE_ID}] rank {rank}/{world} verified complete ({expected_rows} rows)", flush=True)
        return

    isir_bases = [int(x) for x in spec["isir_base_seeds"]]
    t_start = perf_counter()
    rows: list[dict] = []

    for cond, seed_idx in my_pairs:
        short_s = str(cond["sample"])
        b_idx = int(cond["bootstrap_idx"])
        i_g = int(cond["i_grid"])
        j_g = int(cond["j_grid"])
        u_val = float(cond["mean_shift"])
        v_val = float(cond["sigma_shift"])
        cond_id = str(cond["cond_id"])

        full_name, raw_ages = samples[short_s]
        age = get_sample_ages((full_name, raw_ages), b_idx)
        age_fp = ages_fingerprint(age)
        pr = make_phys_prior(u_val, v_val)
        density_diff = verify_three_way_density_parity(age, u_val, v_val)

        common_meta = {
            "module": MODULE_ID,
            "cond_id": cond_id,
            "regime": str(cond["regime"]),
            "sample": short_s,
            "sample_name": full_name,
            "data_kind": "original" if b_idx < 0 else "bootstrap",
            "bootstrap_idx": b_idx,
            "n_zircons": int(len(age)),
            "ages_sha256_16": age_fp,
            "i_grid": i_g,
            "j_grid": j_g,
            "mean_shift": u_val,
            "sigma_shift": v_val,
            "seed_idx": int(seed_idx),
            "log_post_parity_max_diff": float(density_diff),
            "rank": rank,
            "world_size": world,
        }

        # 1. CPU i-SIR+RW (float64)
        t_isir0 = perf_counter()
        pool = None if args.smoke else build_warm_bank(age, alpha=1.0, indep_u12=False)
        mdl_isir = Standard8DModel(age, u=u_val, v=v_val, alpha=1.0)
        isir_base = isir_bases[seed_idx]
        d_isir, tr_isir = run_gated_fit(
            module_id=MODULE_ID,
            model=mdl_isir,
            full_name=full_name,
            seed_key_tuple=(isir_base, cond_id, full_name, b_idx, i_g, j_g),
            pos_coord=(float(i_g), float(j_g)),
            pool=pool,
            alt_start=(seed_idx > 0),
            steps_pair=isir_steps,
            burn=isir_burn,
            save_trace=True,
        )
        t_isir_wall = perf_counter() - t_isir0
        x_isir = tr_isir[:, isir_burn:, :].reshape(-1, 8)
        w_isir, m_isir, s_isir = mdl_isir.decode(x_isir)
        d_isir_1d = (w_isir[:, 0] - w_isir[:, 1]) / SQRT2
        ms_isir = np.column_stack([m_isir, s_isir])
        s_row_isir = summarize_weight_cloud(
            w_isir, ms_isir, None, float(d_isir["acceptance_fraction"]), t_isir_wall, float(d_isir["first_s"])
        )
        pk_isir = str(d_isir["primary"])
        s_row_isir.update({
            **common_meta,
            "sampler": "isir_rw",
            "isir_passed": bool(d_isir["passed"]),
            "isir_retried": bool(d_isir["retried"]),
            "isir_failure": str(d_isir["failure"]),
            "isir_first_failure": str(d_isir["first_failure"]),
            "isir_primary": pk_isir,
            "isir_is_primary": float(d_isir[f"is_{pk_isir}"]),
            "isir_is_not_primary": float(d_isir[f"is_not_{pk_isir}"]),
            "isir_ess_primary": float(d_isir[f"ess_{pk_isir}"]),
            "isir_ess_not_primary": float(d_isir[f"ess_not_{pk_isir}"]),
            "isir_rhat": float(d_isir["rhat"]),
            "isir_bulk": float(d_isir["bulk"]),
            "isir_tail": float(d_isir["tail"]),
            "isir_seed_range": float(d_isir["seed_range"]),
            "isir_sd": float(d_isir["sd"]),
            "isir_start_gap": float(d_isir["start_gap"]),
            "isir_is_ess": float(d_isir["is_ess"]),
            "isir_max_share": float(d_isir["max_share"]),
            "isir_min_chain_is_ess": float(d_isir["min_chain_is_ess"]),
            "isir_max_chain_share": float(d_isir["max_chain_share"]),
            "isir_weight_gap": float(d_isir["weight_gap"]),
            "isir_mass_gap": float(d_isir["mass_gap"]),
            "isir_d_rhat": float(d_isir["d_rhat"]),
            "isir_d_bulk": float(d_isir["d_bulk"]),
            "isir_d_tail": float(d_isir["d_tail"]),
            "isir_d_seed_range": float(d_isir["d_seed_range"]),
            "seed_hex": str(d_isir["training_seed"]),
        })
        del tr_isir

        # 2. PyTorch CPU batched Goodman-Weare stretch (float64)
        pt_seed = seed_rem4(MODULE_ID, "pytorch_stretch", cond_id, full_name, b_idx, i_g, j_g, seed_idx)
        stretch_fn = run_numpy_stretch_cpu if args.local_mac_numpy_stretch else run_pytorch_stretch_cpu
        w_pt, ms_pt, w_pt_5k, acc_pt, t_pt_full, t_pt_5k = stretch_fn(
            age, pr, 64, n_steps_full, burn_full, n_steps_short, burn_short, pt_seed
        )
        d_pt_1d = (w_pt[:, 0] - w_pt[:, 1]) / SQRT2
        s_row_pt = summarize_weight_cloud(w_pt, ms_pt, w_pt_5k, acc_pt, t_pt_full, t_pt_5k)
        non_isir_diag = {
            "isir_passed": False,
            "isir_retried": False,
            "isir_failure": "",
            "isir_first_failure": "",
            "isir_primary": "",
            "isir_is_primary": math.nan,
            "isir_is_not_primary": math.nan,
            "isir_ess_primary": math.nan,
            "isir_ess_not_primary": math.nan,
            "isir_rhat": math.nan,
            "isir_bulk": math.nan,
            "isir_tail": math.nan,
            "isir_seed_range": math.nan,
            "isir_sd": math.nan,
            "isir_start_gap": math.nan,
            "isir_is_ess": math.nan,
            "isir_max_share": math.nan,
            "isir_min_chain_is_ess": math.nan,
            "isir_max_chain_share": math.nan,
            "isir_weight_gap": math.nan,
            "isir_mass_gap": math.nan,
            "isir_d_rhat": math.nan,
            "isir_d_bulk": math.nan,
            "isir_d_tail": math.nan,
            "isir_d_seed_range": math.nan,
        }
        s_row_pt.update({
            **common_meta,
            "sampler": "pytorch_stretch_cpu",
            **non_isir_diag,
            "seed_hex": f"{pt_seed:032x}",
        })

        pair_isir_vs_pt = compute_pairwise_cloud_metrics(
            d_isir_1d, s_row_isir, d_pt_1d, s_row_pt, "pair_isir_vs_pt"
        )

        # 3. emcee EnsembleSampler (float64)
        if not args.local_mac_no_emcee:
            em_init_seed = seed_rem4(MODULE_ID, "emcee_init", cond_id, full_name, b_idx, i_g, j_g, seed_idx)
            em_move_seed = seed_rem4(MODULE_ID, "emcee_move", cond_id, full_name, b_idx, i_g, j_g, seed_idx)
            w_em, ms_em, w_em_5k, acc_em, t_em_full, t_em_5k = run_emcee_cpu(
                age, pr, 64, n_steps_full, burn_full, n_steps_short, burn_short, em_init_seed, em_move_seed
            )
            d_em_1d = (w_em[:, 0] - w_em[:, 1]) / SQRT2
            s_row_em = summarize_weight_cloud(w_em, ms_em, w_em_5k, acc_em, t_em_full, t_em_5k)
            s_row_em.update({
                **common_meta,
                "sampler": "emcee",
                **non_isir_diag,
                "seed_hex": f"{em_move_seed:032x}",
            })
            pair_pt_vs_emcee = compute_pairwise_cloud_metrics(
                d_pt_1d, s_row_pt, d_em_1d, s_row_em, "pair_pt_vs_emcee"
            )
            pair_isir_vs_emcee = compute_pairwise_cloud_metrics(
                d_isir_1d, s_row_isir, d_em_1d, s_row_em, "pair_isir_vs_emcee"
            )
            all_pair_cols = {**pair_pt_vs_emcee, **pair_isir_vs_emcee, **pair_isir_vs_pt}
            s_row_isir.update(all_pair_cols)
            s_row_pt.update(all_pair_cols)
            s_row_em.update(all_pair_cols)
            rows.extend([s_row_isir, s_row_pt, s_row_em])
            del w_em, ms_em, w_em_5k, d_em_1d
        else:
            all_pair_cols = {
                **empty_pairwise_cloud_metrics("pair_pt_vs_emcee"),
                **empty_pairwise_cloud_metrics("pair_isir_vs_emcee"),
                **pair_isir_vs_pt,
            }
            s_row_isir.update(all_pair_cols)
            s_row_pt.update(all_pair_cols)
            rows.extend([s_row_isir, s_row_pt])

        del w_isir, m_isir, s_isir, ms_isir, d_isir_1d, w_pt, ms_pt, w_pt_5k, d_pt_1d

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
        expected_rows=expected_rows,
        written_rows=len(rows),
        task_keys_sha256=task_keys_sha,
        elapsed_s=elapsed,
        data_dir=args.data_dir,
    )
    print(f"[{MODULE_ID}] rank {rank}/{world} done: {len(rows)} sampler runs in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
