#!/usr/bin/env python3
"""Module M-R21: 15-sample Posterior Predictive Check (PPC) & 3 alternative source models.

Runs under Cluster Python #1 (NO pandas/torch/emcee).
Models evaluated across all 15 samples:
  - M0 (8D):  Baseline 3-Gaussian end-members (130/15, 280/30, 1900/100)
  - M1 (11D): Bimodal NCC craton (~1.85 Ga + ~2.50 Ga: eta*N(mu_3a,sig_3a^2)+(1-eta)*N(mu_3b,sig_3b^2),
              mu_3a~N(1850,100^2), mu_3b~N(2500,125^2), sig_3a,b~LN(80,20^2), eta~Beta(2,2))
  - M2 (8D):  Heavy-tailed non-Gaussian Student-t_5 end-members (nu=5, same centers & scale priors as M0)
  - M3 (14D): 4-component model adding Early Mesozoic intermediate peak ~205 Ma (mu_J~N(205,15^2),
              sig_J~LN(15,4^2), Dirichlet(1,1,1,1)) + M1 bimodal craton

Full Option 4 workload:
  - b = -1 (unresampled original, 15 samples x 4 models = 60 fits):
    Generates N_ppc = 1,000 joint posterior predictive age spectra per fit -> computes KS, Kuiper,
    Wasserstein-1, DZ Likeness, simultaneous 95% ECDF envelope & p-value, geological window residuals,
    and exports KDE/ECDF/histogram plotting curves.
  - b = 0..99 (100 paired bootstraps, 15 samples x 3 alt models [M1, M2, M3] = 4,500 fits;
    M0 paired against deploy/data/ref_central_1500.csv).
  - Total new fits = 4,560 (4,545 new alt-model fits + 15 standalone M0 raw PPC fits).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, ndtr, softmax, stdtr

from core_sampler import (
    BURN,
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    L2,
    SQRT2,
    STEPS,
    Standard8DModel,
    ages_fingerprint,
    atomic_write_csv,
    atomic_write_parquet,
    can_skip_rank,
    get_sample_ages,
    hash_task_keys,
    isir_core_columns,
    load_Cluster_Samples,
    resolve_rank_and_world,
    run_gated_fit,
    seed_rem4,
    suite_metadata,
    write_rank_manifest,
)

MODULE_ID = "M_R21"
BASE_SEED = 20260609
C_T5 = float(gammaln(3.0) - gammaln(2.5) - 0.5 * math.log(5.0 * math.pi))


def _nom_ln(s0: np.ndarray, ss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lv = np.log1p((ss / s0) ** 2)
    return np.log(s0) - 0.5 * lv, np.sqrt(lv)


# -----------------------------------------------------------------------------
# Alternative Source Distribution Models (M1: 11D, M2: 8D Student-t5, M3: 14D)
# -----------------------------------------------------------------------------

class ModelM1BimodalCraton:
    """11D model: S1 Gaussian, S2 Gaussian, S3 = eta*N(mu_3a,sig_3a^2) + (1-eta)*N(mu_3b,sig_3b^2)."""
    dim = 11
    broad_diag = np.array([9.0, 9.0, 6.0, 6.0, 6.0, 6.0, 4.0, 4.0, 4.0, 4.0, 4.0], dtype=np.float64)

    def __init__(self, age: np.ndarray):
        self.a, counts = np.unique(age, return_counts=True)
        self.a = self.a.astype(np.float64)
        self.c = counts.astype(np.float64)
        self.n = int(len(age))
        self.mc = np.array([130.0, 280.0, 1850.0, 2500.0], dtype=np.float64)
        self.ms = np.array([13.0, 28.0, 100.0, 125.0], dtype=np.float64)
        s0 = np.array([15.0, 30.0, 80.0, 80.0], dtype=np.float64)
        ss = np.array([3.0, 6.0, 20.0, 20.0], dtype=np.float64)
        self.lc, self.lsd = _nom_ln(s0, ss)

    def decode_full(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.atleast_2d(x)
        w = softmax(np.column_stack((x[:, :2], np.zeros(len(x), dtype=np.float64))), axis=1)
        m4 = self.mc + x[:, 2:6] * self.ms
        s4 = np.exp(self.lc + self.lsd * x[:, 6:10])
        eta = 1.0 / (1.0 + np.exp(-np.clip(x[:, 10], -60.0, 60.0)))
        return w, m4, s4, eta

    def decode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w, m4, s4, eta = self.decode_full(x)
        mu3_eff = eta * m4[:, 2] + (1.0 - eta) * m4[:, 3]
        var3_eff = np.maximum(
            eta * (s4[:, 2] ** 2 + m4[:, 2] ** 2) + (1.0 - eta) * (s4[:, 3] ** 2 + m4[:, 3] ** 2) - mu3_eff ** 2,
            1e-6,
        )
        m3 = np.column_stack((m4[:, 0], m4[:, 1], mu3_eff))
        s3 = np.column_stack((s4[:, 0], s4[:, 1], np.sqrt(var3_eff)))
        return w, m3, s3

    def eval(self, x: np.ndarray, grad: bool = False):
        x = np.atleast_2d(x)
        logw = np.column_stack((x[:, :2], np.zeros(len(x), dtype=np.float64)))
        logw -= logsumexp(logw, axis=1, keepdims=True)
        z_eta = x[:, 10]
        log_eta = -np.logaddexp(0.0, -z_eta)
        log_1m_eta = -np.logaddexp(0.0, z_eta)
        eta = np.exp(log_eta)
        logw4 = np.column_stack((logw[:, 0], logw[:, 1], logw[:, 2] + log_eta, logw[:, 2] + log_1m_eta))

        m4 = self.mc + x[:, 2:6] * self.ms
        ls4 = self.lc + self.lsd * x[:, 6:10]
        prior = (
            math.log(2.0)
            - 4.0 * L2
            + logw.sum(1)
            - 0.5 * (x[:, 2:10] ** 2).sum(1)
            + math.log(6.0)
            + 2.0 * (log_eta + log_1m_eta)
        )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ds = (self.a - m4[:, :, None]) * np.exp(-ls4[:, :, None])
            ar = (logw4 - ls4 - 0.5 * L2)[:, :, None] - 0.5 * (ds ** 2)
            ll_u = logsumexp(ar, axis=1)
            ll = ll_u @ self.c
            if grad:
                r = np.exp(ar - ll_u[:, None, :]) * self.c
                g = np.empty_like(x)
                g[:, :2] = r[:, :2, :].sum(2) + 1.0 - (self.n + 3.0) * np.exp(logw[:, :2])
                g[:, 2:6] = -x[:, 2:6] + self.ms * np.exp(-ls4) * (ds * r).sum(2)
                g[:, 6:10] = -x[:, 6:10] + self.lsd * ((ds ** 2 - 1.0) * r).sum(2)
                r3a = r[:, 2, :].sum(1)
                r3b = r[:, 3, :].sum(1)
                g[:, 10] = 2.0 * (1.0 - 2.0 * eta) + r3a - (r3a + r3b) * eta
                return -float((prior + ll)[0]), -g[0]
        return np.where(np.isfinite(ll), ll, -np.inf), prior

    def fast(self, x: np.ndarray) -> np.ndarray:
        ll, pr = self.eval(x, grad=False)
        return ll + pr

    def batch(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([self.fast(x[t : t + 1024]) for t in range(0, len(x), 1024)])

    def physical(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        _, _, s4, eta = self.decode_full(x)
        ll, _ = self.eval(x, grad=False)
        eta_c = np.clip(eta, 1e-15, 1.0 - 1e-15)
        lp = (
            -0.5 * (x[:, 2:10] ** 2).sum(1)
            - np.log(s4).sum(1)
            - np.log(self.lsd).sum()
            - 2.0 * L2
            + math.log(6.0)
            + np.log(eta_c)
            + np.log(1.0 - eta_c)
        )
        return ll + lp

    def anchors(self) -> np.ndarray:
        ages = np.repeat(self.a, self.c.astype(int))
        base8 = Standard8DModel(ages, u=0.0, v=0.0, alpha=1.0).anchors()
        out = [np.zeros(11, dtype=np.float64)]
        old = ages[ages >= 1000.0]
        eta_emp = float(np.clip(np.mean(old < 2200.0), 0.15, 0.85)) if len(old) >= 3 else 0.5
        z_eta_emp = math.log(eta_emp / (1.0 - eta_emp))
        for row in base8[1:]:
            y = np.zeros(11, dtype=np.float64)
            y[:2] = row[:2]
            y[2:4] = row[2:4]
            y[6:8] = row[5:7]
            y[10] = z_eta_emp
            out.append(y)
        return np.asarray(out, dtype=np.float64)

    def search(self, starts: np.ndarray, allow_relaxed: bool = True) -> list[tuple[np.ndarray, np.ndarray, float]]:
        return _generic_bfgs_search(self, starts, allow_relaxed=allow_relaxed)

    def slice_specs(self) -> list[tuple[int, float]]:
        return [(2, (170.0 - float(self.mc[0])) / 13.0)]


class ModelM2StudentT5:
    """8D heavy-tailed model replacing Gaussian components with Student-t (df = 5)."""
    dim = 8
    broad_diag = Standard8DModel.broad_diag.copy()

    def __init__(self, age: np.ndarray):
        self.base = Standard8DModel(age, u=0.0, v=0.0, alpha=1.0)
        self.a = self.base.a
        self.c = self.base.c
        self.n = self.base.n
        self.mc = self.base.mc
        self.ms = self.base.ms
        self.lc = self.base.lc
        self.lsd = self.base.lsd

    def decode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.base.decode(x)

    def eval(self, x: np.ndarray, grad: bool = False):
        x = np.atleast_2d(x)
        logw = np.column_stack((x[:, :2], np.zeros(len(x), dtype=np.float64)))
        logw -= logsumexp(logw, axis=1, keepdims=True)
        m = self.mc + x[:, 2:5] * self.ms
        ls = self.lc + self.lsd * x[:, 5:8]
        prior = math.log(2.0) - 3.0 * L2 + logw.sum(1) - 0.5 * (x[:, 2:] ** 2).sum(1)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ds = (self.a - m[:, :, None]) * np.exp(-ls[:, :, None])
            ds2 = ds * ds
            ar = (logw - ls + C_T5)[:, :, None] - 3.0 * np.log1p(ds2 / 5.0)
            ll_u = logsumexp(ar, axis=1)
            ll = ll_u @ self.c
            if grad:
                r = np.exp(ar - ll_u[:, None, :]) * self.c
                q = 6.0 / (5.0 + ds2)
                g = -x.copy()
                g[:, :2] = r[:, :2, :].sum(2) + 1.0 - (self.n + 3.0) * np.exp(logw[:, :2])
                g[:, 2:5] += self.ms * np.exp(-ls) * (q * ds * r).sum(2)
                g[:, 5:8] += self.lsd * ((q * ds2 - 1.0) * r).sum(2)
                return -float((prior + ll)[0]), -g[0]
        return np.where(np.isfinite(ll), ll, -np.inf), prior

    def fast(self, x: np.ndarray) -> np.ndarray:
        ll, pr = self.eval(x, grad=False)
        return ll + pr

    def batch(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([self.fast(x[t : t + 1536]) for t in range(0, len(x), 1536)])

    def physical(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        _, _, s = self.decode(x)
        ll, _ = self.eval(x, grad=False)
        return ll - 0.5 * (x[:, 2:] ** 2).sum(1) - np.log(s).sum(1) - 3.0 * (math.log(self.lsd) + 0.5 * L2)

    def anchors(self) -> np.ndarray:
        return self.base.anchors()

    def search(self, starts: np.ndarray, allow_relaxed: bool = True) -> list[tuple[np.ndarray, np.ndarray, float]]:
        return _generic_bfgs_search(self, starts, allow_relaxed=allow_relaxed)

    def slice_specs(self) -> list[tuple[int, float]]:
        return self.base.slice_specs()


class ModelM3FourPeakBimodalCraton:
    """14D model: 4 sources (S1 ~130 Ma, J ~205 Ma, S2 ~280 Ma, S3 bimodal 1850+2500 Ma)."""
    dim = 14
    weight_labels = ("S1", "J", "S2", "S3")
    broad_diag = np.array([9.0, 9.0, 9.0, 6.0, 6.0, 6.0, 6.0, 6.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0], dtype=np.float64)

    def __init__(self, age: np.ndarray):
        self.a, counts = np.unique(age, return_counts=True)
        self.a = self.a.astype(np.float64)
        self.c = counts.astype(np.float64)
        self.n = int(len(age))
        self.mc = np.array([130.0, 205.0, 280.0, 1850.0, 2500.0], dtype=np.float64)
        self.ms = np.array([13.0, 15.0, 28.0, 100.0, 125.0], dtype=np.float64)
        s0 = np.array([15.0, 15.0, 30.0, 80.0, 80.0], dtype=np.float64)
        ss = np.array([3.0, 4.0, 6.0, 20.0, 20.0], dtype=np.float64)
        self.lc, self.lsd = _nom_ln(s0, ss)

    def decode_full(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (w4 [S1, J, S2, S3], m5, s5, eta)."""
        x = np.atleast_2d(x)
        w4 = softmax(np.column_stack((x[:, :3], np.zeros(len(x), dtype=np.float64))), axis=1)
        m5 = self.mc + x[:, 3:8] * self.ms
        s5 = np.exp(self.lc + self.lsd * x[:, 8:13])
        eta = 1.0 / (1.0 + np.exp(-np.clip(x[:, 13], -60.0, 60.0)))
        return w4, m5, s5, eta

    def decode_diag_weights(self, x: np.ndarray) -> np.ndarray:
        """Full 4-simplex raw weights [w_S1, w_J, w_S2, w_S3] for 4-way MC/IS/chain gating."""
        return self.decode_full(x)[0]

    def decode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Raw unapportioned (w_S1, w_S2, w_S3) + canonical (mu_S1, mu_S2, mu_S3_eff) & sigmas.
        Full 4-component gating uses decode_diag_weights() across (S1, J, S2, S3);
        apportioned 3-source conventions (J half-split, J->arc, J->base) use dedicated columns.
        """
        w4, m5, s5, eta = self.decode_full(x)
        w3_raw = np.column_stack((w4[:, 0], w4[:, 2], w4[:, 3]))
        mu3_eff = eta * m5[:, 3] + (1.0 - eta) * m5[:, 4]
        var3_eff = np.maximum(
            eta * (s5[:, 3] ** 2 + m5[:, 3] ** 2) + (1.0 - eta) * (s5[:, 4] ** 2 + m5[:, 4] ** 2) - mu3_eff ** 2,
            1e-6,
        )
        m3 = np.column_stack((m5[:, 0], m5[:, 2], mu3_eff))
        s3 = np.column_stack((s5[:, 0], s5[:, 2], np.sqrt(var3_eff)))
        return w3_raw, m3, s3

    def eval(self, x: np.ndarray, grad: bool = False):
        x = np.atleast_2d(x)
        logw4 = np.column_stack((x[:, :3], np.zeros(len(x), dtype=np.float64)))
        logw4 -= logsumexp(logw4, axis=1, keepdims=True)
        z_eta = x[:, 13]
        log_eta = -np.logaddexp(0.0, -z_eta)
        log_1m_eta = -np.logaddexp(0.0, z_eta)
        eta = np.exp(log_eta)

        logw5 = np.column_stack((
            logw4[:, 0],
            logw4[:, 1],
            logw4[:, 2],
            logw4[:, 3] + log_eta,
            logw4[:, 3] + log_1m_eta,
        ))
        m5 = self.mc + x[:, 3:8] * self.ms
        ls5 = self.lc + self.lsd * x[:, 8:13]
        prior = (
            math.log(6.0)
            - 5.0 * L2
            + logw4.sum(1)
            - 0.5 * (x[:, 3:13] ** 2).sum(1)
            + math.log(6.0)
            + 2.0 * (log_eta + log_1m_eta)
        )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ds = (self.a - m5[:, :, None]) * np.exp(-ls5[:, :, None])
            ar = (logw5 - ls5 - 0.5 * L2)[:, :, None] - 0.5 * (ds ** 2)
            ll_u = logsumexp(ar, axis=1)
            ll = ll_u @ self.c
            if grad:
                r = np.exp(ar - ll_u[:, None, :]) * self.c
                g = np.empty_like(x)
                g[:, :3] = r[:, :3, :].sum(2) + 1.0 - (self.n + 4.0) * np.exp(logw4[:, :3])
                g[:, 3:8] = -x[:, 3:8] + self.ms * np.exp(-ls5) * (ds * r).sum(2)
                g[:, 8:13] = -x[:, 8:13] + self.lsd * ((ds ** 2 - 1.0) * r).sum(2)
                r3a = r[:, 3, :].sum(1)
                r3b = r[:, 4, :].sum(1)
                g[:, 13] = 2.0 * (1.0 - 2.0 * eta) + r3a - (r3a + r3b) * eta
                return -float((prior + ll)[0]), -g[0]
        return np.where(np.isfinite(ll), ll, -np.inf), prior

    def fast(self, x: np.ndarray) -> np.ndarray:
        ll, pr = self.eval(x, grad=False)
        return ll + pr

    def batch(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([self.fast(x[t : t + 768]) for t in range(0, len(x), 768)])

    def physical(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        _, _, s5, eta = self.decode_full(x)
        ll, _ = self.eval(x, grad=False)
        eta_c = np.clip(eta, 1e-15, 1.0 - 1e-15)
        lp = (
            -0.5 * (x[:, 3:13] ** 2).sum(1)
            - np.log(s5).sum(1)
            - np.log(self.lsd).sum()
            - 2.5 * L2
            + math.log(6.0)
            + np.log(eta_c)
            + np.log(1.0 - eta_c)
        )
        return ll + lp

    def anchors(self) -> np.ndarray:
        ages = np.repeat(self.a, self.c.astype(int))
        f1 = max(0.02, float(np.mean(ages < 175.0)))
        fJ = max(0.02, float(np.mean((ages >= 175.0) & (ages < 240.0))))
        f2 = max(0.02, float(np.mean((ages >= 240.0) & (ages < 900.0))))
        f3 = max(0.02, float(np.mean(ages >= 900.0)))
        tot = f1 + fJ + f2 + f3
        w_emp = np.array([f1, fJ, f2, f3]) / tot
        old = ages[ages >= 1000.0]
        eta_emp = float(np.clip(np.mean(old < 2200.0), 0.15, 0.85)) if len(old) >= 3 else 0.5
        z_eta = math.log(eta_emp / (1.0 - eta_emp))

        out = [np.zeros(14, dtype=np.float64)]
        emp_x = np.zeros(14, dtype=np.float64)
        emp_x[:3] = np.log(w_emp[:3] / w_emp[3])
        emp_x[13] = z_eta
        out.append(emp_x)

        for r1, rJ, r2 in [
            (0.05, 0.80, 0.15),
            (0.75, 0.10, 0.15),
            (0.10, 0.15, 0.75),
            (0.33, 0.34, 0.33),
            (0.45, 0.45, 0.10),
            (0.10, 0.45, 0.45),
            (0.90, 0.05, 0.05),
            (0.05, 0.05, 0.90),
            (0.20, 0.60, 0.20),
            (0.50, 0.25, 0.25),
            (0.25, 0.25, 0.50),
        ]:
            w4 = np.array([(1.0 - w_emp[3]) * r1, (1.0 - w_emp[3]) * rJ, (1.0 - w_emp[3]) * r2, w_emp[3]])
            y = np.zeros(14, dtype=np.float64)
            y[:3] = np.log(np.maximum(w4[:3], 1e-4) / max(w4[3], 1e-4))
            y[13] = z_eta
            out.append(y)
        return np.asarray(out, dtype=np.float64)

    def search(self, starts: np.ndarray, allow_relaxed: bool = True) -> list[tuple[np.ndarray, np.ndarray, float]]:
        return _generic_bfgs_search(self, starts, allow_relaxed=allow_relaxed)

    def slice_specs(self) -> list[tuple[int, float]]:
        return [(3, (170.0 - float(self.mc[0])) / 13.0)]


def _generic_bfgs_search(model, starts: np.ndarray, allow_relaxed: bool = True) -> list[tuple[np.ndarray, np.ndarray, float]]:
    d = model.dim
    eye_h = np.eye(d, dtype=np.float64) * 1.0e-4
    candidates: list[tuple[np.ndarray, np.ndarray, float]] = []
    for tol_jac, maxit, use_floor in ((0.015, 240, False), (0.10, 380, True)):
        if candidates:
            break
        if use_floor and not allow_relaxed:
            break
        for start in starts:
            op = minimize(model.eval, start, args=(True,), jac=True, method="BFGS", options={"gtol": 3e-5, "maxiter": maxit})
            if not np.isfinite(op.fun) or not (np.linalg.norm(op.jac) < tol_jac):
                continue
            x = op.x
            if any(np.linalg.norm(x - a[0]) < 0.03 for a in candidates):
                continue
            H = np.array([(model.eval(x + dh, True)[1] - model.eval(x - dh, True)[1]) / 2.0e-4 for dh in eye_h])
            e, Q = np.linalg.eigh((H + H.T) / 2.0)
            if not use_floor and float(e.min()) <= 0.0:
                continue
            cov = (Q / np.maximum(e, 0.025)) @ Q.T
            candidates.append((x, cov, float(-op.fun + 0.5 * np.linalg.slogdet(cov)[1] + 0.5 * d * L2)))
    return sorted(candidates, key=lambda a: -a[2])


# -----------------------------------------------------------------------------
# Posterior Predictive Check (PPC: KS, Kuiper, Wasserstein-1, Likeness, Curves)
# -----------------------------------------------------------------------------

AGE_WINDOWS = [
    ("lt_160", 0.0, 160.0),
    ("160_190", 160.0, 190.0),
    ("190_230", 190.0, 230.0),
    ("230_360", 230.0, 360.0),
    ("360_1000", 360.0, 1000.0),
    ("1000_2200", 1000.0, 2200.0),
    ("ge_2200", 2200.0, 4000.0),
]


def _draw_predictive_and_analytic_cdf(
    model_name: str,
    model,
    x_draws: np.ndarray,
    n_grains: int,
    t_grid: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate (B_ppc, n_grains) replicate ages and evaluate mean analytic CDF & PDF on t_grid."""
    B_ppc = len(x_draws)
    rep_ages = np.empty((B_ppc, n_grains), dtype=np.float64)
    cdf_sum = np.zeros(len(t_grid), dtype=np.float64)
    pdf_sum = np.zeros(len(t_grid), dtype=np.float64)

    if model_name in ("M0", "M2"):
        w, mu, sig = model.decode(x_draws)
        for s in range(B_ppc):
            comp = rng.choice(3, size=n_grains, p=w[s])
            if model_name == "M0":
                rep_ages[s] = mu[s, comp] + sig[s, comp] * rng.standard_normal(n_grains)
                z = (t_grid[:, None] - mu[s][None, :]) / sig[s][None, :]
                cdf_sum += ndtr(z) @ w[s]
                pdf_sum += (np.exp(-0.5 * z * z) / (sig[s][None, :] * math.sqrt(2.0 * math.pi))) @ w[s]
            else:
                t_noise = rng.standard_normal(n_grains) / np.sqrt(rng.chisquare(5.0, size=n_grains) / 5.0)
                rep_ages[s] = mu[s, comp] + sig[s, comp] * t_noise
                z = (t_grid[:, None] - mu[s][None, :]) / sig[s][None, :]
                cdf_sum += stdtr(5.0, z) @ w[s]
                pdf_sum += (np.exp(C_T5 - 3.0 * np.log1p((z * z) / 5.0)) / sig[s][None, :]) @ w[s]
    elif model_name == "M1":
        w, m4, s4, eta = model.decode_full(x_draws)
        w4 = np.column_stack((w[:, 0], w[:, 1], w[:, 2] * eta, w[:, 2] * (1.0 - eta)))
        for s in range(B_ppc):
            comp = rng.choice(4, size=n_grains, p=w4[s])
            rep_ages[s] = m4[s, comp] + s4[s, comp] * rng.standard_normal(n_grains)
            z = (t_grid[:, None] - m4[s][None, :]) / s4[s][None, :]
            cdf_sum += ndtr(z) @ w4[s]
            pdf_sum += (np.exp(-0.5 * z * z) / (s4[s][None, :] * math.sqrt(2.0 * math.pi))) @ w4[s]
    elif model_name == "M3":
        w4, m5, s5, eta = model.decode_full(x_draws)
        w5 = np.column_stack((w4[:, 0], w4[:, 1], w4[:, 2], w4[:, 3] * eta, w4[:, 3] * (1.0 - eta)))
        for s in range(B_ppc):
            comp = rng.choice(5, size=n_grains, p=w5[s])
            rep_ages[s] = m5[s, comp] + s5[s, comp] * rng.standard_normal(n_grains)
            z = (t_grid[:, None] - m5[s][None, :]) / s5[s][None, :]
            cdf_sum += ndtr(z) @ w5[s]
            pdf_sum += (np.exp(-0.5 * z * z) / (s5[s][None, :] * math.sqrt(2.0 * math.pi))) @ w5[s]
    else:
        raise ValueError(f"Unknown model {model_name}")

    return rep_ages, cdf_sum / B_ppc, pdf_sum / B_ppc


def _kde_gaussian_chunked(
    ages_any: np.ndarray,
    grid: np.ndarray,
    bw: float,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Chunked Gaussian kernel density accumulation across full multi-chain replicate cloud.

    Bounds peak temporary working memory to len(grid) * chunk_size * 8 bytes (~26 MiB)
    while including every grain across all 8 chains and all replicate spectra.
    """
    flat = np.asarray(ages_any, dtype=np.float64).ravel()
    n_tot = int(flat.size)
    if n_tot == 0:
        return np.zeros(len(grid), dtype=np.float64)
    acc = np.zeros(len(grid), dtype=np.float64)
    inv_bw = 1.0 / bw
    for start in range(0, n_tot, chunk_size):
        blk = flat[start : start + chunk_size]
        z = (grid[:, None] - blk[None, :]) * inv_bw
        acc += np.exp(-0.5 * (z * z)).sum(axis=1)
    return acc / (float(n_tot) * bw * math.sqrt(2.0 * math.pi))


def _ks_kuiper_exact_jumps(
    sorted_2d: np.ndarray,
    t_fine: np.ndarray,
    cdf_fine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate continuous 1-sample KS & Kuiper discrepancies at exact left/right jump limits."""
    b_cnt, n = sorted_2d.shape
    u = np.interp(sorted_2d, t_fine, cdf_fine)
    ks_out = np.empty(b_cnt, dtype=np.float64)
    kp_out = np.empty(b_cnt, dtype=np.float64)
    inv_n = 1.0 / float(n)
    base_idx = np.arange(n, dtype=np.float64)
    for i in range(b_cnt):
        row = sorted_2d[i]
        if n > 1 and np.any(row[1:] == row[:-1]):
            l_frac = np.searchsorted(row, row, side="left") * inv_n
            r_frac = np.searchsorted(row, row, side="right") * inv_n
        else:
            l_frac = base_idx * inv_n
            r_frac = (base_idx + 1.0) * inv_n
        d_plus = max(0.0, float(np.max(r_frac - u[i])))
        d_minus = max(0.0, float(np.max(u[i] - l_frac)))
        ks_out[i] = max(d_plus, d_minus)
        kp_out[i] = d_plus + d_minus
    return ks_out, kp_out


def compute_ppc(
    short_s: str,
    model_name: str,
    model,
    tr: np.ndarray,
    burn: int,
    obs_ages: np.ndarray,
    n_ppc: int,
    curve_dir: Path,
) -> dict[str, object]:
    kept = tr[:, burn:, :]
    n_ch, n_st, d_dim = kept.shape
    per_ch = max(1, n_ppc // n_ch)
    idx_t = np.linspace(0, n_st - 1, per_ch, dtype=int)
    x_draws = kept[:, idx_t, :].reshape(-1, d_dim)
    rng = np.random.default_rng(seed_rem4(MODULE_ID, "PPC", BASE_SEED, short_s, model_name))

    # Fine 0.5 Ma grid over [-200, 3800] Ma for exact jump-point CDF interpolation & tail-free W1;
    # exact 2.0 Ma display grid [0, 3200] Ma is slice [400 : 400 + 1601 * 4 : 4].
    dt_fine = 0.5
    t_fine = np.arange(-200.0, 3800.5, dt_fine, dtype=np.float64)
    dt = 2.0
    i0_disp = 400
    n_disp = 1601
    t_grid = t_fine[i0_disp : i0_disp + n_disp * 4 : 4]

    rep_ages, f_cdf_fine, f_pdf_fine = _draw_predictive_and_analytic_cdf(
        model_name, model, x_draws, len(obs_ages), t_fine, rng
    )
    f_cdf_mean = f_cdf_fine[i0_disp : i0_disp + n_disp * 4 : 4]
    f_pdf_mean = f_pdf_fine[i0_disp : i0_disp + n_disp * 4 : 4]

    obs_sorted = np.sort(obs_ages)
    ecdf_obs = np.searchsorted(obs_sorted, t_grid, side="right") / float(len(obs_ages))

    rep_sorted = np.sort(rep_ages, axis=1)
    ecdf_rep = np.array([
        np.searchsorted(rep_sorted[k], t_grid, side="right") / float(len(obs_ages))
        for k in range(len(rep_sorted))
    ])

    # Continuous KS and Kuiper discrepancies evaluated at exact left/right jump limits
    ks_obs_arr, kuiper_obs_arr = _ks_kuiper_exact_jumps(obs_sorted[None, :], t_fine, f_cdf_fine)
    ks_obs = float(ks_obs_arr[0])
    kuiper_obs = float(kuiper_obs_arr[0])
    ks_rep, kuiper_rep = _ks_kuiper_exact_jumps(rep_sorted, t_fine, f_cdf_fine)

    # 1D Wasserstein distance against posterior predictive mean CDF on full [-200, 3800] Ma support
    ecdf_obs_fine = np.searchsorted(obs_sorted, t_fine, side="right") / float(len(obs_ages))
    w1_obs_Ma = float(np.sum(np.abs(ecdf_obs_fine - f_cdf_fine)) * dt_fine)
    w1_rep = np.empty(len(rep_sorted), dtype=np.float64)
    for st in range(0, len(rep_sorted), 100):
        blk = rep_sorted[st : st + 100]
        ecdf_blk = np.array([
            np.searchsorted(blk[k], t_fine, side="right") / float(len(obs_ages))
            for k in range(len(blk))
        ])
        w1_rep[st : st + len(blk)] = np.sum(np.abs(ecdf_blk - f_cdf_fine[None, :]), axis=1) * dt_fine

    sim95_crit = float(np.quantile(ks_rep, 0.95))
    ppc_ks_pval = float(np.mean(ks_rep >= ks_obs))
    ppc_kuiper_pval = float(np.mean(kuiper_rep >= kuiper_obs))
    in_sim95_band = bool(ks_obs <= sim95_crit)

    # Vermeesch / Satkoski DZ Likeness = 1 - 0.5 * integral |KDE_obs - KDE_pred| dt
    # Chunked across ALL len(rep_ages) spectra (all 8 chains equally represented, <30 MiB peak RAM)
    t_full_ext = np.arange(-120.0, 3522.0, dt, dtype=np.float64)
    kde_obs_ext = _kde_gaussian_chunked(obs_ages, t_full_ext, bw=20.0)
    kde_rep_ext = _kde_gaussian_chunked(rep_ages, t_full_ext, bw=20.0)
    area_obs_full = max(float(np.sum(kde_obs_ext) * dt), 1e-15)
    area_rep_full = max(float(np.sum(kde_rep_ext) * dt), 1e-15)
    likeness_full = float(
        np.clip(
            1.0 - 0.5 * np.sum(np.abs(kde_obs_ext / area_obs_full - kde_rep_ext / area_rep_full)) * dt,
            0.0,
            1.0,
        )
    )
    kde_obs_full = kde_obs_ext[60 : 60 + n_disp]
    kde_rep_full = kde_rep_ext[60 : 60 + n_disp]

    # Conditional young-window (<600 Ma, bw=10 Myr) Likeness: normalize obs and pred window densities separately
    dt_young = 2.0
    t_young = np.arange(0.0, 602.0, dt_young, dtype=np.float64)
    kde_obs_young_raw = _kde_gaussian_chunked(obs_ages, t_young, bw=10.0)
    kde_rep_young_raw = _kde_gaussian_chunked(rep_ages, t_young, bw=10.0)
    area_obs_young = float(np.sum(kde_obs_young_raw) * dt_young)
    area_rep_young = float(np.sum(kde_rep_young_raw) * dt_young)
    if area_obs_young > 1e-12 and area_rep_young > 1e-12:
        kde_obs_young_cond = kde_obs_young_raw / area_obs_young
        kde_rep_young_cond = kde_rep_young_raw / area_rep_young
        likeness_young = float(
            np.clip(1.0 - 0.5 * np.sum(np.abs(kde_obs_young_cond - kde_rep_young_cond)) * dt_young, 0.0, 1.0)
        )
    else:
        likeness_young = 0.0

    # Window count diagnostics
    win_stats: dict[str, object] = {}
    outside_windows: list[str] = []
    for w_name, lo, hi in AGE_WINDOWS:
        c_obs = int(np.sum((obs_ages >= lo) & (obs_ages < hi)))
        c_rep = np.sum((rep_ages >= lo) & (rep_ages < hi), axis=1)
        q05_w, q95_w = np.quantile(c_rep, [0.05, 0.95])
        win_stats[f"win_{w_name}_obs"] = c_obs
        win_stats[f"win_{w_name}_pred_mean"] = float(c_rep.mean())
        win_stats[f"win_{w_name}_pred_q05"] = float(q05_w)
        win_stats[f"win_{w_name}_pred_q95"] = float(q95_w)
        if c_obs < q05_w or c_obs > q95_w:
            outside_windows.append(w_name)

    # Export downsampled plotting curve CSV (every 10 Ma on [0, 3000], plus every 4 Ma on [80, 400])
    plot_ages = np.unique(np.concatenate([
        np.arange(80.0, 404.0, 4.0),
        np.arange(0.0, 3010.0, 20.0),
    ]))
    idx_plot = np.searchsorted(t_grid, plot_ages)
    idx_plot = np.minimum(idx_plot, len(t_grid) - 1)
    ecdf_q025, ecdf_q975 = np.quantile(ecdf_rep[:, idx_plot], [0.025, 0.975], axis=0)
    curve_rows = []
    for j_p, gi in enumerate(idx_plot):
        t_val = float(t_grid[gi])
        f_m = float(f_cdf_mean[gi])
        curve_rows.append({
            "sample": short_s,
            "model": model_name,
            "age_Ma": t_val,
            "ecdf_obs": round(float(ecdf_obs[gi]), 6),
            "cdf_pred_mean": round(f_m, 6),
            "ecdf_pw_q025": round(float(ecdf_q025[j_p]), 6),
            "ecdf_pw_q975": round(float(ecdf_q975[j_p]), 6),
            "ecdf_sim95_lo": round(max(0.0, f_m - sim95_crit), 6),
            "ecdf_sim95_hi": round(min(1.0, f_m + sim95_crit), 6),
            "pdf_analytic_mean": round(float(f_pdf_mean[gi]), 8),
            "kde_obs_bw20": round(float(kde_obs_full[gi]), 8),
            "kde_pred_bw20": round(float(kde_rep_full[gi]), 8),
        })
    atomic_write_csv(
        curve_dir / f"ppc_curve_{short_s}_{model_name}.csv",
        list(curve_rows[0].keys()),
        curve_rows,
    )

    return {
        "ppc_n_draws": int(len(x_draws)),
        "ppc_n_kde_spectra": int(len(rep_ages)),
        "ppc_n_kde_chains": int(n_ch),
        "ppc_ks_obs": ks_obs,
        "ppc_ks_rep_mean": float(ks_rep.mean()),
        "ppc_sim95_band_halfwidth": sim95_crit,
        "ppc_in_sim95_band": in_sim95_band,
        "ppc_ks_pvalue": ppc_ks_pval,
        "ppc_kuiper_obs": kuiper_obs,
        "ppc_kuiper_pvalue": ppc_kuiper_pval,
        "ppc_wasserstein1_Ma": w1_obs_Ma,
        "ppc_wasserstein1_rep_mean_Ma": float(w1_rep.mean()),
        "ppc_likeness_full_bw20": likeness_full,
        "ppc_likeness_young_bw10": likeness_young,
        "ppc_outside_90_windows": ";".join(outside_windows),
        **win_stats,
    }


def make_model(model_name: str, age: np.ndarray):
    if model_name == "M0":
        return Standard8DModel(age, u=0.0, v=0.0, alpha=1.0)
    if model_name == "M1":
        return ModelM1BimodalCraton(age)
    if model_name == "M2":
        return ModelM2StudentT5(age)
    if model_name == "M3":
        return ModelM3FourPeakBimodalCraton(age)
    raise ValueError(f"Unknown model {model_name}")


def build_tasks(sample_keys: list[str], smoke: bool) -> list[tuple[str, str, int]]:
    if smoke:
        return [
            ("R31370-S12652", "M0", -1),
            ("R31370-S12652", "M1", -1),
            ("R31370-S12652", "M2", -1),
            ("R31370-S12652", "M3", -1),
        ]
    tasks: list[tuple[str, str, int]] = []
    # 60 original-data fits with full PPC
    for m_name in ("M0", "M1", "M2", "M3"):
        for s in sample_keys:
            tasks.append((s, m_name, -1))
    # 4,500 paired bootstrap fits for M1, M2, M3 (M0 paired from ref_central_1500.csv)
    for b in range(100):
        for m_name in ("M1", "M2", "M3"):
            for s in sample_keys:
                tasks.append((s, m_name, b))
    return tasks


def _build_mr21_schema() -> tuple[tuple[str, ...], frozenset[str], pa.Schema]:
    """Build explicit fixed 235-column order and PyArrow schema shared by M0, M1, M2, and M3."""
    core_cols = list(isir_core_columns(("S1", "J", "S2", "S3"), gated=True))
    extra_cols = [
        "module",
        "alt_model",
        "model_dim",
        "data_kind",
        "bootstrap_idx",
        "n_zircons",
        "ages_sha256_16",
        "base_seed",
        "eta_3a_mean",
        "mu_3a_mean",
        "mu_3b_mean",
        "w4_S1_mean",
        "w4_J_mean",
        "w4_S2_mean",
        "w4_S3_mean",
        "w_S1_J_half_split_mean",
        "w_S1_J_half_split_std",
        "w_S1_J_half_split_q05",
        "w_S1_J_half_split_q95",
        "w_S2_J_half_split_mean",
        "w_S2_J_half_split_std",
        "w_S2_J_half_split_q05",
        "w_S2_J_half_split_q95",
        "w_S1_J_to_arc_mean",
        "w_S1_J_to_arc_std",
        "w_S1_J_to_arc_q05",
        "w_S1_J_to_arc_q95",
        "w_S2_J_to_arc_mean",
        "w_S1_J_to_base_mean",
        "w_S2_J_to_base_mean",
        "w_S2_J_to_base_std",
        "w_S2_J_to_base_q05",
        "w_S2_J_to_base_q95",
        "d_J_to_arc_mean",
        "d_J_to_base_mean",
        "mu_J_mean",
        "mu_J_std",
        "sig_J_mean",
        "sig_J_std",
        "ppc_n_draws",
        "ppc_n_kde_spectra",
        "ppc_n_kde_chains",
        "ppc_ks_obs",
        "ppc_ks_rep_mean",
        "ppc_sim95_band_halfwidth",
        "ppc_in_sim95_band",
        "ppc_ks_pvalue",
        "ppc_kuiper_obs",
        "ppc_kuiper_pvalue",
        "ppc_wasserstein1_Ma",
        "ppc_wasserstein1_rep_mean_Ma",
        "ppc_likeness_full_bw20",
        "ppc_likeness_young_bw10",
        "ppc_outside_90_windows",
    ]
    for w_name, _, _ in AGE_WINDOWS:
        extra_cols.extend((
            f"win_{w_name}_obs",
            f"win_{w_name}_pred_mean",
            f"win_{w_name}_pred_q05",
            f"win_{w_name}_pred_q95",
        ))
    extra_cols.extend(("rank", "world_size"))

    cols = tuple(core_cols + extra_cols)
    int_cols = {
        "n_steps",
        "n_walkers",
        "n_modes",
        "n_components",
        "peak_rss_bytes",
        "model_dim",
        "bootstrap_idx",
        "n_zircons",
        "base_seed",
        "ppc_n_draws",
        "ppc_n_kde_spectra",
        "ppc_n_kde_chains",
        *(f"win_{w_name}_obs" for w_name, _, _ in AGE_WINDOWS),
        "rank",
        "world_size",
    }
    bool_cols = {
        "mode_origin_fallback",
        "warm",
        "alt_start",
        "retried",
        "passed",
        "ppc_in_sim95_band",
    }
    str_cols = {
        "primary",
        "chain_seeds",
        "training_seed",
        "sample_name",
        "sample",
        "first_failure",
        "failure",
        "first_chain_seeds",
        "module",
        "alt_model",
        "data_kind",
        "ages_sha256_16",
        "ppc_outside_90_windows",
    }
    fields: list[pa.Field] = []
    for c in cols:
        if c in int_cols:
            dt = pa.int64()
        elif c in bool_cols:
            dt = pa.bool_()
        elif c in str_cols:
            dt = pa.string()
        else:
            dt = pa.float64()
        fields.append(pa.field(c, dt))
    return cols, frozenset(cols), pa.schema(fields)


MR21_COLUMNS, MR21_COLUMN_SET, MR21_SCHEMA = _build_mr21_schema()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="M-R21 15-sample PPC & 3 alternative source models")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--world-size", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    rank, world = resolve_rank_and_world(args.rank, args.world_size)
    out_dir = args.out_dir or (DEFAULT_RESULTS_DIR / ("smoke/mr21" if args.smoke else "mr21"))
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_dir = out_dir / "curves"
    curve_dir.mkdir(parents=True, exist_ok=True)

    samples = load_Cluster_Samples(args.data_dir)
    all_tasks = build_tasks(sorted(samples.keys()), smoke=args.smoke)
    my_tasks = all_tasks[rank::world]
    my_keys = [[s, m_name, int(b)] for s, m_name, b in my_tasks]
    task_keys_sha = hash_task_keys(my_keys)
    expected_aux = [
        f"curves/ppc_curve_{short_s}_{m_name}.csv"
        for short_s, m_name, b_idx in my_tasks
        if b_idx == -1
    ]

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
        expected_aux_relpaths=expected_aux,
        force=args.force,
    ):
        print(f"[{MODULE_ID}] rank {rank}/{world} verified complete ({len(my_tasks)} rows)", flush=True)
        return

    steps_pair = (1024, 2048) if args.smoke else STEPS
    burn = 128 if args.smoke else BURN
    n_ppc = 120 if args.smoke else 1000

    t_start = perf_counter()
    rows: list[dict] = []

    for short_s, m_name, b_idx in my_tasks:
        full_name, raw_ages = samples[short_s]
        age = get_sample_ages((full_name, raw_ages), b_idx)
        age_fp = ages_fingerprint(age)
        model = make_model(m_name, age)
        need_trace = (b_idx == -1) or (m_name in ("M1", "M3"))

        res = run_gated_fit(
            module_id=MODULE_ID,
            model=model,
            full_name=full_name,
            seed_key_tuple=(BASE_SEED, m_name, full_name, b_idx),
            pos_coord=(0.0, 0.0),
            pool=None,
            alt_start=False,
            steps_pair=steps_pair,
            burn=burn,
            allow_relaxed_modes=(m_name != "M0"),
            save_trace=need_trace,
        )
        row, tr = res if need_trace else (res, None)

        # Ensure uniform 4-weight J diagnostic columns on 3-source models (M0, M1, M2);
        # on M3, summarize_chains() already populated all *_J diagnostics before gate_v2().
        if m_name != "M3":
            row.update({
                "is_J": 0.0,
                "w_J_mean": 0.0,
                "w_J_std": 0.0,
                "w_J_q05": 0.0,
                "w_J_q95": 0.0,
                "seed_range_J": math.nan,
                "sd_J": math.nan,
                "rhat_J": math.nan,
                "bulk_J": math.nan,
                "tail_J": math.nan,
                "start_gap_J": math.nan,
            })

        # Populate model-specific extra shape & explicit apportioned 3-source grouping columns
        extra_m: dict[str, object] = {
            "eta_3a_mean": math.nan,
            "mu_3a_mean": math.nan,
            "mu_3b_mean": math.nan,
            "w4_S1_mean": float(row["w_S1_mean"]),
            "w4_J_mean": float(row["w_J_mean"]),
            "w4_S2_mean": float(row["w_S2_mean"]),
            "w4_S3_mean": float(row["w_S3_mean"]),
            "w_S1_J_half_split_mean": float(row["w_S1_mean"]),
            "w_S1_J_half_split_std": float(row["w_S1_std"]),
            "w_S1_J_half_split_q05": float(row["w_S1_q05"]),
            "w_S1_J_half_split_q95": float(row["w_S1_q95"]),
            "w_S2_J_half_split_mean": float(row["w_S2_mean"]),
            "w_S2_J_half_split_std": float(row["w_S2_std"]),
            "w_S2_J_half_split_q05": float(row["w_S2_q05"]),
            "w_S2_J_half_split_q95": float(row["w_S2_q95"]),
            "w_S1_J_to_arc_mean": float(row["w_S1_mean"]),
            "w_S1_J_to_arc_std": float(row["w_S1_std"]),
            "w_S1_J_to_arc_q05": float(row["w_S1_q05"]),
            "w_S1_J_to_arc_q95": float(row["w_S1_q95"]),
            "w_S2_J_to_arc_mean": float(row["w_S2_mean"]),
            "w_S1_J_to_base_mean": float(row["w_S1_mean"]),
            "w_S2_J_to_base_mean": float(row["w_S2_mean"]),
            "w_S2_J_to_base_std": float(row["w_S2_std"]),
            "w_S2_J_to_base_q05": float(row["w_S2_q05"]),
            "w_S2_J_to_base_q95": float(row["w_S2_q95"]),
            "d_J_to_arc_mean": float(row["d_mean"]),
            "d_J_to_base_mean": float(row["d_mean"]),
            "mu_J_mean": math.nan,
            "mu_J_std": math.nan,
            "sig_J_mean": math.nan,
            "sig_J_std": math.nan,
        }
        if m_name == "M1" and tr is not None:
            x_k = tr[:, burn:, :].reshape(-1, model.dim)
            _, m4, _, eta = model.decode_full(x_k)
            extra_m["eta_3a_mean"] = float(eta.mean())
            extra_m["mu_3a_mean"] = float(m4[:, 2].mean())
            extra_m["mu_3b_mean"] = float(m4[:, 3].mean())
        elif m_name == "M3" and tr is not None:
            x_k = tr[:, burn:, :].reshape(-1, model.dim)
            w4, m5, s5, eta = model.decode_full(x_k)
            s1_half = w4[:, 0] + 0.5 * w4[:, 1]
            s2_half = w4[:, 2] + 0.5 * w4[:, 1]
            s1_arc = w4[:, 0] + w4[:, 1]
            s2_base = w4[:, 2] + w4[:, 1]
            s1_h_q05, s1_h_q95 = np.quantile(s1_half, [0.05, 0.95])
            s2_h_q05, s2_h_q95 = np.quantile(s2_half, [0.05, 0.95])
            s1_a_q05, s1_a_q95 = np.quantile(s1_arc, [0.05, 0.95])
            s2_b_q05, s2_b_q95 = np.quantile(s2_base, [0.05, 0.95])
            extra_m.update({
                "eta_3a_mean": float(eta.mean()),
                "mu_3a_mean": float(m5[:, 3].mean()),
                "mu_3b_mean": float(m5[:, 4].mean()),
                "w4_S1_mean": float(row["w_S1_mean"]),
                "w4_J_mean": float(row["w_J_mean"]),
                "w4_S2_mean": float(row["w_S2_mean"]),
                "w4_S3_mean": float(row["w_S3_mean"]),
                "w_S1_J_half_split_mean": float(s1_half.mean()),
                "w_S1_J_half_split_std": float(s1_half.std(ddof=1)),
                "w_S1_J_half_split_q05": float(s1_h_q05),
                "w_S1_J_half_split_q95": float(s1_h_q95),
                "w_S2_J_half_split_mean": float(s2_half.mean()),
                "w_S2_J_half_split_std": float(s2_half.std(ddof=1)),
                "w_S2_J_half_split_q05": float(s2_h_q05),
                "w_S2_J_half_split_q95": float(s2_h_q95),
                "w_S1_J_to_arc_mean": float(s1_arc.mean()),
                "w_S1_J_to_arc_std": float(s1_arc.std(ddof=1)),
                "w_S1_J_to_arc_q05": float(s1_a_q05),
                "w_S1_J_to_arc_q95": float(s1_a_q95),
                "w_S2_J_to_arc_mean": float(w4[:, 2].mean()),
                "w_S1_J_to_base_mean": float(w4[:, 0].mean()),
                "w_S2_J_to_base_mean": float(s2_base.mean()),
                "w_S2_J_to_base_std": float(s2_base.std(ddof=1)),
                "w_S2_J_to_base_q05": float(s2_b_q05),
                "w_S2_J_to_base_q95": float(s2_b_q95),
                "d_J_to_arc_mean": float(((s1_arc - w4[:, 2]) / SQRT2).mean()),
                "d_J_to_base_mean": float(((w4[:, 0] - s2_base) / SQRT2).mean()),
                "mu_J_mean": float(m5[:, 1].mean()),
                "mu_J_std": float(m5[:, 1].std(ddof=0)),
                "sig_J_mean": float(s5[:, 1].mean()),
                "sig_J_std": float(s5[:, 1].std(ddof=0)),
            })

        if b_idx == -1 and tr is not None:
            ppc_dict = compute_ppc(short_s, m_name, model, tr, burn, age, n_ppc=n_ppc, curve_dir=curve_dir)
        else:
            ppc_dict = {
                "ppc_n_draws": 0,
                "ppc_n_kde_spectra": 0,
                "ppc_n_kde_chains": 0,
                "ppc_ks_obs": math.nan,
                "ppc_ks_rep_mean": math.nan,
                "ppc_sim95_band_halfwidth": math.nan,
                "ppc_in_sim95_band": True,
                "ppc_ks_pvalue": math.nan,
                "ppc_kuiper_obs": math.nan,
                "ppc_kuiper_pvalue": math.nan,
                "ppc_wasserstein1_Ma": math.nan,
                "ppc_wasserstein1_rep_mean_Ma": math.nan,
                "ppc_likeness_full_bw20": math.nan,
                "ppc_likeness_young_bw10": math.nan,
                "ppc_outside_90_windows": "",
            }
            for w_name, _, _ in AGE_WINDOWS:
                ppc_dict[f"win_{w_name}_obs"] = -1
                ppc_dict[f"win_{w_name}_pred_mean"] = math.nan
                ppc_dict[f"win_{w_name}_pred_q05"] = math.nan
                ppc_dict[f"win_{w_name}_pred_q95"] = math.nan

        row.update({
            "module": MODULE_ID,
            "alt_model": m_name,
            "model_dim": int(model.dim),
            "data_kind": "original" if b_idx < 0 else "bootstrap",
            "bootstrap_idx": int(b_idx),
            "n_zircons": int(len(age)),
            "ages_sha256_16": age_fp,
            "base_seed": BASE_SEED,
            **extra_m,
            **ppc_dict,
            "rank": rank,
            "world_size": world,
        })
        if set(row.keys()) != MR21_COLUMN_SET:
            missing_c = sorted(MR21_COLUMN_SET - set(row.keys()))
            extra_c = sorted(set(row.keys()) - MR21_COLUMN_SET)
            raise RuntimeError(f"[{MODULE_ID}] Row column mismatch on {m_name}: missing={missing_c}, extra={extra_c}")
        rows.append({col: row[col] for col in MR21_COLUMNS})
        del tr

    if rows:
        atomic_write_parquet(
            rows,
            shard_pq,
            suite_metadata(MODULE_ID, {"smoke": args.smoke}),
            schema=MR21_SCHEMA,
        )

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
        aux_relpaths=expected_aux,
    )
    print(f"[{MODULE_ID}] rank {rank}/{world} done: {len(rows)} fits in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
