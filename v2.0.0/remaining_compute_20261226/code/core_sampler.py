#!/usr/bin/env python3
"""Self-contained float64 i-SIR+RW sampler core for Paper E Option 4 cluster suite.

Exact mathematical and algorithmic parity with `prod_sampler/code/` (including the
bitwise-verified memory-tiling speedup from `DEVIATION_20261225.md`), extended cleanly
for:
  - M-R11: Generalized symmetric Dirichlet(alpha, alpha, alpha) weight prior
  - M-R12/15: Arbitrary clamped-parameter subsets (D in {2, 6, 7, 8}) + nested m-subsampling
  - M-R21: Alternative source models M1 (11D bimodal craton), M2 (8D Student-t5), M3 (14D 4-peak)
  - M-R22: Independent peak-shift vector u = (u1, u2, 0.0)
  - M-R23: Arbitrary step ladders (4,352 / 33,024 / 131,072) & dispersed starts

Strictly NO pandas, NO torch, NO emcee, and ZERO hardcoded Mac paths.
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

import csv
import hashlib
import json
import math
import platform
import re
import resource
import time
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, ndtri, softmax
from scipy.stats import rankdata

try:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
except Exception:
    pass

L2 = math.log(2.0 * math.pi)
SQRT2 = math.sqrt(2.0)
E_S1S2 = np.array([1.0, -1.0, 0.0], dtype=np.float64) / SQRT2

BURN = 256
STEPS = (4352, 33024)
FRESH = 12
M = 8
EVENTS = ["high", "down", "role", "A", "B", "C", "D"]

SUITE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = SUITE_ROOT / "deploy" / "data"
DEFAULT_RESULTS_DIR = SUITE_ROOT / "results"


# -----------------------------------------------------------------------------
# 1. Deterministic Seeding, Data Loading, and Atomic File Utilities
# -----------------------------------------------------------------------------

def seed_rem4(module_id: str, *key: object) -> int:
    """Domain-separated 128-bit SHA-256 deterministic per-fit/per-chain seed."""
    payload = json.dumps(
        ["PE_REM4", module_id, *key],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def max_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports in KiB.
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _tmp_sibling(path: Path, suffix: str = "") -> Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}{suffix}")


def atomic_write_parquet_table(
    tab: pa.Table,
    path: Path,
    metadata: dict[bytes, bytes] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if metadata:
        tab = tab.replace_schema_metadata(metadata)
    tmp = _tmp_sibling(path)
    try:
        pq.write_table(tab, tmp, compression="zstd")
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_write_parquet(
    rows: list[dict],
    path: Path,
    metadata: dict[bytes, bytes] | None = None,
    schema: pa.Schema | None = None,
) -> None:
    tab = pa.Table.from_pylist(rows, schema=schema)
    atomic_write_parquet_table(tab, path, metadata=metadata)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_sibling(path)
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_write_json(path: Path, obj: object) -> None:
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(path, text)


def atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_sibling(path)
    try:
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_sibling(path, ".npz")
    try:
        np.savez_compressed(tmp, **arrays)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_DATA_TOP_FILES = (
    "m13_conditions_30.json",
    "r23_target_cells.json",
    "ref_central_1500.csv",
    "ref_table1_15.csv",
)


def is_valid_sha256_hex(val: object) -> bool:
    """True iff val is a 64-char lowercase hex SHA-256 digest and NOT all zeros."""
    return isinstance(val, str) and bool(SHA256_HEX_RE.match(val)) and val != ("0" * 64)


def list_required_data_files(data_dir: Path | None = None) -> list[tuple[str, Path]]:
    """Return sorted (relpath, Path) pairs of all 19 input data files in data_dir."""
    base = (data_dir or DEFAULT_DATA_DIR).resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"Missing data directory: {base}")
    items: list[tuple[str, Path]] = []
    for rel in REQUIRED_DATA_TOP_FILES:
        p = base / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input data file: {p}")
        items.append((rel, p))
    s_dir = base / "realdata_k1_samples"
    if not s_dir.is_dir():
        raise FileNotFoundError(f"Missing sample grain-age directory: {s_dir}")
    sample_csvs = sorted(s_dir.glob("*.csv"))
    if len(sample_csvs) != 15:
        raise RuntimeError(f"Expected 15 sample CSVs in {s_dir}, found {len(sample_csvs)}")
    for sp in sample_csvs:
        items.append((f"realdata_k1_samples/{sp.name}", sp))
    items.sort(key=lambda x: x[0])

    if base == DEFAULT_DATA_DIR.resolve():
        sums_path = base / "DATA_SHA256SUMS.txt"
        if not sums_path.is_file():
            raise FileNotFoundError(f"Missing canonical data manifest: {sums_path}")
        declared: dict[str, str] = {}
        for ln in sums_path.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            parts = s.split("  ", 1)
            if len(parts) != 2 or not is_valid_sha256_hex(parts[0]):
                raise RuntimeError(f"Malformed entry in {sums_path}: {ln!r}")
            declared[parts[1]] = parts[0]
        if set(declared.keys()) != {rel for rel, _ in items}:
            raise RuntimeError(f"DATA_SHA256SUMS.txt file set mismatch in {sums_path}")
        for rel, p in items:
            if sha256_file(p) != declared[rel]:
                raise RuntimeError(f"Canonical input data SHA-256 mismatch on {p}")
    return items


def current_data_sha256(data_dir: Path | None = None) -> str:
    """Compute aggregate SHA-256 digest over the actual bytes of all 19 input files in data_dir."""
    h = hashlib.sha256()
    for rel, p in list_required_data_files(data_dir):
        h.update(f"{rel}:{sha256_file(p)}\n".encode("utf-8"))
    return h.hexdigest()


def isir_core_columns(
    weight_labels: tuple[str, ...] = ("S1", "S2", "S3"),
    gated: bool = True,
) -> tuple[str, ...]:
    """Canonical ordered column names produced by summarize_chains + run_attempt_general (+ run_gated_fit)."""
    cols: list[str] = [
        "n_steps",
        "n_walkers",
        "acceptance_fraction",
        "rw_accept",
        "log_evidence_proxy",
        "logZ",
        "is_ess",
        "max_share",
        "min_chain_is_ess",
        "max_chain_share",
    ]
    cols.extend(f"is_{lab}" for lab in weight_labels)
    for ev in EVENTS:
        cols.extend((f"is_{ev}", f"is_not_{ev}", f"ess_{ev}", f"ess_not_{ev}"))
    for k in range(3):
        lab = f"S{k + 1}"
        for prefix in ("mu", "sig"):
            cols.extend((f"{prefix}_{lab}_mean", f"{prefix}_{lab}_std"))
    for lab in weight_labels:
        cols.extend((
            f"w_{lab}_mean",
            f"w_{lab}_std",
            f"w_{lab}_q05",
            f"w_{lab}_q95",
            f"seed_range_{lab}",
            f"sd_{lab}",
            f"rhat_{lab}",
            f"bulk_{lab}",
            f"tail_{lab}",
            f"start_gap_{lab}",
        ))
    cols.extend((
        "d_mean",
        "d_std",
        "d_q05",
        "d_q50",
        "d_q95",
        "d_rhat",
        "d_bulk",
        "d_tail",
        "d_seed_range",
        "D_diff_mean",
        "D_diff_std",
        "D_diff_q05",
        "D_diff_q50",
        "D_diff_q95",
        "w_cov_eig1_sd",
        "w_cov_angle_deg",
        "w_cov_anisotropy",
    ))
    cols.extend(f"mc_{ev}" for ev in EVENTS)
    cols.extend((
        "seed_range",
        "sd",
        "rhat",
        "bulk",
        "tail",
        "start_gap",
        "weight_gap",
        "mass_gap",
        "primary",
        "n_modes",
        "mode_origin_fallback",
        "n_components",
        "prep_s",
        "chain_seeds",
        "training_seed",
        "start_distance",
        "attempt_s",
    ))
    if gated:
        cols.extend((
            "sample_name",
            "sample",
            "warm",
            "alt_start",
            "first_s",
            "extra_s",
            "first_failure",
            "retried",
            "passed",
            "failure",
            "first_range",
            "first_share",
            "first_ess",
            "first_rhat",
            "first_chain_seeds",
            "peak_rss_bytes",
        ))
    return tuple(cols)


CLUSTER_CODE_RELPATHS = (
    "code/core_sampler.py",
    "code/run_mr11.py",
    "code/run_mr12_15.py",
    "code/run_mr13.py",
    "code/run_mr21.py",
    "code/run_mr22.py",
    "code/run_mr23.py",
    "code/merge_results.py",
)


def current_code_sha256() -> str:
    h = hashlib.sha256()
    for rel in CLUSTER_CODE_RELPATHS:
        p = SUITE_ROOT / rel
        if p.exists():
            h.update(f"{rel}:{sha256_file(p)}\n".encode("utf-8"))
    return h.hexdigest()


def current_payload_sha256() -> str:
    p = SUITE_ROOT / "payload.sha256"
    return sha256_file(p) if p.exists() else "UNBUILT_LOCAL"


def hash_task_keys(keys: list[object]) -> str:
    raw = json.dumps(keys, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def can_skip_rank(
    *,
    done_json: Path,
    shard_pq: Path,
    out_dir: Path,
    module_id: str,
    rank: int,
    world: int,
    smoke: bool,
    expected_rows: int,
    task_keys_sha256: str,
    data_dir: Path | None = None,
    expected_aux_relpaths: list[str] | None = None,
    force: bool = False,
) -> bool:
    """Strict provenance, input-data & digest check before reusing an existing rank shard."""
    if force or not done_json.exists() or not is_valid_sha256_hex(task_keys_sha256):
        return False
    try:
        m = json.loads(done_json.read_text(encoding="utf-8"))
        exp_data_sha = current_data_sha256(data_dir)
    except Exception:
        return False
    if not isinstance(m, dict) or not is_valid_sha256_hex(exp_data_sha):
        return False
    exp_payload_sha = current_payload_sha256()
    if exp_payload_sha != "UNBUILT_LOCAL" and not is_valid_sha256_hex(exp_payload_sha):
        return False
    exp_code_sha = current_code_sha256()
    if not is_valid_sha256_hex(exp_code_sha):
        return False
    if (
        m.get("module") != module_id
        or m.get("rank") != rank
        or m.get("world_size") != world
        or m.get("smoke") is not bool(smoke)
        or m.get("payload_sha256") != exp_payload_sha
        or m.get("code_sha256") != exp_code_sha
        or m.get("data_sha256") != exp_data_sha
        or m.get("expected_rows") != expected_rows
        or m.get("written_rows") != expected_rows
        or not is_valid_sha256_hex(m.get("task_keys_sha256"))
        or m.get("task_keys_sha256") != task_keys_sha256
    ):
        return False
    if expected_rows > 0:
        if m.get("parquet_file") != shard_pq.name or not shard_pq.exists():
            return False
        pq_sha = m.get("parquet_sha256")
        if not is_valid_sha256_hex(pq_sha) or sha256_file(shard_pq) != pq_sha:
            return False
    else:
        if m.get("parquet_file") is not None or m.get("parquet_sha256") is not None or shard_pq.exists():
            return False

    exp_aux = list(expected_aux_relpaths or [])
    aux_map = m.get("aux_files")
    if not isinstance(aux_map, dict) or set(aux_map.keys()) != set(exp_aux):
        return False
    for rel, exp_sha in aux_map.items():
        ap = out_dir / rel
        if not is_valid_sha256_hex(exp_sha) or not ap.exists() or sha256_file(ap) != exp_sha:
            return False
    return True


def write_rank_manifest(
    *,
    done_json: Path,
    shard_pq: Path,
    out_dir: Path,
    module_id: str,
    rank: int,
    world: int,
    smoke: bool,
    expected_rows: int,
    written_rows: int,
    task_keys_sha256: str,
    elapsed_s: float,
    data_dir: Path | None = None,
    aux_relpaths: list[str] | None = None,
) -> dict[str, object]:
    if not is_valid_sha256_hex(task_keys_sha256):
        raise RuntimeError(f"[{module_id}] rank {rank}/{world} invalid task_keys_sha256={task_keys_sha256!r}")
    if expected_rows != written_rows:
        raise RuntimeError(f"[{module_id}] rank {rank}/{world} expected {expected_rows} rows, got {written_rows}")
    data_sha = current_data_sha256(data_dir)
    if not is_valid_sha256_hex(data_sha):
        raise RuntimeError(f"[{module_id}] rank {rank}/{world} invalid data_sha256={data_sha!r}")
    if written_rows > 0:
        if not shard_pq.exists():
            raise RuntimeError(f"[{module_id}] rank {rank}/{world} missing written shard {shard_pq}")
        pq_name: str | None = shard_pq.name
        pq_sha: str | None = sha256_file(shard_pq)
    else:
        shard_pq.unlink(missing_ok=True)
        pq_name = None
        pq_sha = None

    aux_files: dict[str, str] = {}
    for rel in sorted(aux_relpaths or []):
        ap = out_dir / rel
        if not ap.exists():
            raise RuntimeError(f"[{module_id}] rank {rank}/{world} missing auxiliary output {ap}")
        aux_files[rel] = sha256_file(ap)

    manifest: dict[str, object] = {
        "module": module_id,
        "rank": int(rank),
        "world_size": int(world),
        "smoke": bool(smoke),
        "payload_sha256": current_payload_sha256(),
        "code_sha256": current_code_sha256(),
        "data_sha256": data_sha,
        "expected_rows": int(expected_rows),
        "written_rows": int(written_rows),
        "task_keys_sha256": task_keys_sha256,
        "parquet_file": pq_name,
        "parquet_sha256": pq_sha,
        "aux_files": aux_files,
        "elapsed_s": round(float(elapsed_s), 4),
        "peak_rss_bytes": max_rss_bytes(),
        "completed_utc": utc_now(),
    }
    atomic_write_json(done_json, manifest)
    return manifest


def load_Cluster_Samples(data_dir: Path | None = None) -> dict[str, tuple[str, np.ndarray]]:
    """Load the 15 real-data sample grain-age arrays strictly from deploy/data/."""
    d_dir = (data_dir or DEFAULT_DATA_DIR) / "realdata_k1_samples"
    out: dict[str, tuple[str, np.ndarray]] = {}
    for p in sorted(d_dir.glob("*.csv")):
        ages: list[float] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and s[0].isdigit():
                try:
                    ages.append(float(s.split(",")[0]))
                except ValueError:
                    continue
        if len(ages) >= 30:
            out[p.stem.split("__")[-1]] = (p.stem, np.asarray(ages, dtype=np.float64))
    if len(out) != 15 or not all(np.isfinite(a).all() for _, a in out.values()):
        raise RuntimeError(f"Invalid grain-age bundle in {d_dir} (count={len(out)})")
    return out


def get_sample_ages(item: tuple[str, np.ndarray], b: int, m: int | None = None) -> np.ndarray:
    """Return unresampled raw ages for b == -1, or SHA-1 deterministic bootstrap for b >= 0.

    When m is provided (m <= n), takes the nested prefix [:m] of the length-n bootstrap draw,
    guaranteeing exact pairing across Fixed-EM, Fixed-Shape Bayes, and Free-Shape Bayes,
    and 100% identity with merged.parquet at m == n for b in 0..99.
    """
    full_name, raw = item
    if b < 0:
        if m is not None and m != len(raw):
            raise ValueError(f"Unresampled b={b} requires m == len(raw) ({len(raw)}), got {m}")
        return raw.copy()
    k = int(hashlib.sha1(f"{full_name}:{b}".encode("utf-8")).hexdigest()[:8], 16)
    boot = np.random.default_rng(k).choice(raw, size=len(raw), replace=True)
    if m is not None:
        if not (1 <= m <= len(raw)):
            raise ValueError(f"Invalid subsample size m={m} for n={len(raw)}")
        return boot[:m].copy()
    return boot


def ages_fingerprint(ages: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(ages, dtype="<f8").tobytes()).hexdigest()[:16]


def resolve_rank_and_world(args_rank: int | None, args_world: int | None) -> tuple[int, int]:
    if args_rank is not None and args_world is not None:
        if not (0 <= args_rank < args_world):
            raise ValueError(f"Invalid rank/world: {args_rank}/{args_world}")
        return args_rank, args_world
    arr_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    arr_cnt = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1"))
    proc_id = int(os.environ.get("SLURM_PROCID", "0"))
    ntasks = int(os.environ.get("SLURM_NTASKS", "1"))
    return arr_id * ntasks + proc_id, arr_cnt * ntasks


# -----------------------------------------------------------------------------
# 2. Diagnostics (Rank-Normalized + Folded Split R-hat, FFT ESS, Soft Axis)
# -----------------------------------------------------------------------------

def _normal_scores(x: np.ndarray) -> np.ndarray:
    return ndtri((rankdata(x, method="average") - 0.375) / (x.size + 0.25)).reshape(x.shape)


def _varparts(x: np.ndarray) -> tuple[float, float]:
    w = float(x.var(1, ddof=1).mean())
    vp = w * (1.0 - 1.0 / x.shape[1]) + float(x.mean(1).var(ddof=1))
    return w, vp


def split_rhat_raw(x: np.ndarray) -> float:
    w, vp = _varparts(x)
    return math.sqrt(vp / w) if w > 0.0 else math.inf


def fft_ess(x: np.ndarray) -> float:
    m_ch, n_st = x.shape
    w, vp = _varparts(x)
    if not (w > 0.0 and vp > 0.0):
        return 0.0
    nf = 1 << (2 * n_st - 1).bit_length()
    y = np.fft.rfft(x - x.mean(1, keepdims=True), nf, axis=1)
    ac = np.fft.irfft((y * y.conjugate()).real.mean(0), n=nf)[:n_st] / n_st
    rho = 1.0 - (w - ac) / vp
    rho[0] = 1.0
    pairs = rho[: n_st // 2 * 2].reshape(-1, 2).sum(1)
    pairs = np.minimum.accumulate(pairs)
    tau = max(1.0, 2.0 * float(pairs[pairs > 0.0].sum()) - 1.0)
    return (m_ch * n_st) / tau


def chain_diag(x: np.ndarray) -> dict[str, float]:
    """Exact parity with prod_sampler/code/diagnostics.py:diag (axes: chain, retained_time)."""
    m_ch, n_st = x.shape
    half = n_st // 2
    split = np.concatenate((x[:, :half], x[:, -half:]), axis=0)
    norm = _normal_scores(split)
    rh = max(split_rhat_raw(norm), split_rhat_raw(_normal_scores(np.abs(split - np.median(split)))))
    bulk = fft_ess(norm)
    q05, q95 = np.quantile(split, [0.05, 0.95])
    tail = min(fft_ess((split <= q05).astype(np.float64)), fft_ess((split <= q95).astype(np.float64)))
    means = x.mean(1)
    diff = float(np.ptp(means))
    sd = float(means.std(ddof=1))
    return {
        "mean": float(means.mean()),
        "seed_range": diff,
        "sd": sd,
        "mcse_seed": sd / math.sqrt(m_ch),
        "rhat": float(rh),
        "bulk": float(bulk),
        "tail": float(tail),
    }


def event_flags(w: np.ndarray, mu: np.ndarray) -> list[np.ndarray]:
    h = mu[:, 0] >= 170.0
    d = mu[:, 2] < 900.0
    return [h, d, (w[:, 1] > 0.5) & (mu[:, 1] < 190.0), ~h & d, h & ~d, ~h & ~d, h & d]


def primary_event_for_sample(short_name: str) -> str:
    if short_name == "05FW008":
        return "role"
    if short_name in ("R31354-S12518", "R31370-S12654"):
        return "down"
    return "high"


def soft_cov_eigen(w: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Compute within-cloud 3x3 weight covariance eigenvalues and angle to S1-S2 axis."""
    if len(w) < 3:
        return 0.0, 0.0, 0.0, E_S1S2.copy()
    cov = np.cov(w.T, ddof=1)
    lam, V = np.linalg.eigh(cov)
    lam = np.maximum(lam, 0.0)
    v1 = V[:, -1].copy()
    if float(v1 @ E_S1S2) < 0.0:
        v1 = -v1
    ang = math.degrees(math.acos(min(1.0, abs(float(v1 @ E_S1S2)))))
    aniso = float(lam[-1] / max(float(lam[-2]), 1e-30))
    return math.sqrt(float(lam[-1])), ang, aniso, v1


# -----------------------------------------------------------------------------
# 3. Standard 8D Model (Dirichlet(alpha), vector u=(u1,u2,u3), scalar v)
# -----------------------------------------------------------------------------

class Standard8DModel:
    """Exact parity with prod_sampler/code/model.py + BatchModel memory tiling,
    generalized for symmetric Dirichlet(alpha) and vector mean_shift u.
    """
    dim = 8
    broad_diag = np.array([9.0, 9.0, 6.0, 6.0, 9.0, 4.0, 4.0, 4.0], dtype=np.float64)

    def __init__(self, age: np.ndarray, u: float | np.ndarray = 0.0, v: float = 0.0, alpha: float = 1.0):
        self.a, counts = np.unique(age, return_counts=True)
        self.a = self.a.astype(np.float64)
        self.c = counts.astype(np.float64)
        self.n = int(len(age))
        u_vec = np.broadcast_to(np.asarray(u, dtype=np.float64), (3,)).copy()
        self.u_vec = u_vec
        self.v = float(v)
        self.alpha = float(alpha)
        if self.alpha <= 0.0:
            raise ValueError(f"Dirichlet alpha must be > 0, got {alpha}")
        self.log_dir_const = math.log(2.0) if self.alpha == 1.0 else float(gammaln(3.0 * self.alpha) - 3.0 * gammaln(self.alpha))
        self.mc = np.array([130.0, 280.0, 1900.0], dtype=np.float64) * (1.0 + u_vec)
        self.ms = np.array([13.0, 28.0, 190.0], dtype=np.float64)
        self.lsd = math.sqrt(math.log1p((0.2 / (1.0 + self.v)) ** 2))
        self.lc = np.log(np.array([15.0, 30.0, 100.0], dtype=np.float64) * (1.0 + self.v)) - 0.5 * (self.lsd ** 2)

    def encode(self, w: np.ndarray | list[float], m: np.ndarray | list[float], s: np.ndarray | list[float]) -> np.ndarray:
        w_a = np.asarray(w, dtype=np.float64)
        m_a = np.asarray(m, dtype=np.float64)
        s_a = np.asarray(s, dtype=np.float64)
        return np.r_[np.log(w_a[:2] / w_a[2]), (m_a - self.mc) / self.ms, (np.log(s_a) - self.lc) / self.lsd]

    def decode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.atleast_2d(x)
        w = softmax(np.column_stack((x[:, :2], np.zeros(len(x), dtype=np.float64))), axis=1)
        m = self.mc + x[:, 2:5] * self.ms
        s = np.exp(self.lc + self.lsd * x[:, 5:8])
        return w, m, s

    def eval(self, x: np.ndarray, grad: bool = False):
        x = np.atleast_2d(x)
        logw = np.column_stack((x[:, :2], np.zeros(len(x), dtype=np.float64)))
        logw -= logsumexp(logw, axis=1, keepdims=True)
        m = self.mc + x[:, 2:5] * self.ms
        ls = self.lc + self.lsd * x[:, 5:8]
        w_term = logw.sum(1) if self.alpha == 1.0 else self.alpha * logw.sum(1)
        prior = self.log_dir_const - 3.0 * L2 + w_term - 0.5 * (x[:, 2:] ** 2).sum(1)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ds = (self.a - m[:, :, None]) * np.exp(-ls[:, :, None])
            ar = (logw - ls - 0.5 * L2)[:, :, None] - 0.5 * (ds ** 2)
            if grad:
                ll = logsumexp(ar, axis=1)
                r = np.exp(ar - ll[:, None, :]) * self.c
                g = -x.copy()
                g[:, :2] = r[:, :2, :].sum(2) + self.alpha - (self.n + 3.0 * self.alpha) * np.exp(logw[:, :2])
                g[:, 2:5] += self.ms * np.exp(-ls) * (ds * r).sum(2)
                g[:, 5:8] += self.lsd * ((ds ** 2 - 1.0) * r).sum(2)
                return -float((prior + ll @ self.c)[0]), -g[0]
            t = np.maximum(np.maximum(ar[:, 0], ar[:, 1]), ar[:, 2])
            ll = (t + np.log(np.exp(ar[:, 0] - t) + np.exp(ar[:, 1] - t) + np.exp(ar[:, 2] - t))) @ self.c
        return np.where(np.isfinite(ll), ll, -np.inf), prior

    def physical(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        _, _, s = self.decode(x)
        like, _ = self.eval(x, grad=False)
        extra_dir = 0.0
        if self.alpha != 1.0:
            logw = np.column_stack((x[:, :2], np.zeros(len(x), dtype=np.float64)))
            logw -= logsumexp(logw, axis=1, keepdims=True)
            extra_dir = (self.log_dir_const - math.log(2.0)) + (self.alpha - 1.0) * logw.sum(1)
        return like + extra_dir - 0.5 * (x[:, 2:] ** 2).sum(1) - np.log(s).sum(1) - 3.0 * (math.log(self.lsd) + 0.5 * L2)

    def _fast_untiled(self, x: np.ndarray) -> np.ndarray:
        a, b = x[:, 0], x[:, 1]
        logw = np.column_stack((a, b, np.zeros(len(x), dtype=np.float64))) - np.logaddexp(np.logaddexp(a, b), 0.0)[:, None]
        ls = self.lc + self.lsd * x[:, 5:8]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ds = (self.a - (self.mc + x[:, 2:5] * self.ms)[:, :, None]) * np.exp(-ls[:, :, None])
            ar = (logw - ls - 0.5 * L2)[:, :, None] - 0.5 * (ds ** 2)
            t = np.maximum(np.maximum(ar[:, 0], ar[:, 1]), ar[:, 2])
            ll = (t + np.log(np.exp(ar[:, 0] - t) + np.exp(ar[:, 1] - t) + np.exp(ar[:, 2] - t))) @ self.c
        w_term = logw.sum(1) if self.alpha == 1.0 else self.alpha * logw.sum(1)
        return np.where(np.isfinite(ll), ll, -np.inf) + self.log_dir_const - 3.0 * L2 + w_term - 0.5 * (x[:, 2:] ** 2).sum(1)

    def fast(self, x: np.ndarray) -> np.ndarray:
        if (
            x.shape != (1536, 8)
            or x.dtype != np.float64
            or not x.flags.c_contiguous
            or not (1 <= len(self.a) <= 128)
        ):
            return self._fast_untiled(x)

        if not hasattr(self, "_workspace"):
            width = len(self.a)
            rows = next(r for r in (1536, 768, 512, 384, 256, 192, 128, 64) if r * width <= 16384)
            self._workspace = (
                np.empty((rows, 3, width), dtype=np.float64),
                np.empty((3, rows, width), dtype=np.float64),
                np.empty((1536, width), dtype=np.float64),
            )
        ar, scratch, grid = self._workspace
        peak, delta, term = scratch
        rows = len(ar)

        a, b = x[:, 0], x[:, 1]
        logw = np.column_stack((a, b, np.zeros(len(x), dtype=np.float64))) - np.logaddexp(np.logaddexp(a, b), 0.0)[:, None]
        ls = self.lc + self.lsd * x[:, 5:8]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            centers = (self.mc + x[:, 2:5] * self.ms)[:, :, None]
            scale = np.exp(-ls[:, :, None])
            offset = (logw - ls - 0.5 * L2)[:, :, None]
            for start in range(0, len(x), rows):
                sl = slice(start, start + rows)
                out = grid[sl]
                np.subtract(self.a, centers[sl], out=ar)
                np.multiply(ar, scale[sl], out=ar)
                ar **= 2
                np.multiply(0.5, ar, out=ar)
                np.subtract(offset[sl], ar, out=ar)
                np.maximum(ar[:, 0], ar[:, 1], out=peak)
                np.maximum(peak, ar[:, 2], out=peak)
                np.subtract(ar[:, 0], peak, out=delta)
                np.exp(delta, out=out)
                for k in (1, 2):
                    np.subtract(ar[:, k], peak, out=delta)
                    np.exp(delta, out=term)
                    np.add(out, term, out=out)
                np.log(out, out=delta)
                np.add(peak, delta, out=out)
            ll = grid @ self.c
        w_term = logw.sum(1) if self.alpha == 1.0 else self.alpha * logw.sum(1)
        return np.where(np.isfinite(ll), ll, -np.inf) + self.log_dir_const - 3.0 * L2 + w_term - 0.5 * (x[:, 2:] ** 2).sum(1)

    def batch(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([self.fast(x[t : t + 1536]) for t in range(0, len(x), 1536)])

    def anchors(self) -> np.ndarray:
        ages = np.repeat(self.a, self.c.astype(int))
        y = ages[ages < 600.0]
        old = ages[ages >= 600.0]
        if len(y) == 0:
            y = ages
        l, p, m, h, t = np.quantile(y, [0.10, 0.32, 0.5, 0.82, 0.975])
        far = float(np.median(old)) if len(old) else float(self.mc[2])
        tail = max(float(t), float(h) + 40.0)
        sy = float(np.clip(np.std(y), 20.0, 90.0))
        so = float(np.clip(np.std(old), 80.0, 260.0)) if len(old) else float(np.exp(self.lc[2]))
        young = len(y) / (len(ages) + 2.0)
        z = max(0.01, 1.0 - young)
        out = [np.zeros(8, dtype=np.float64)]
        for r, ca, cb, cc, sa, sb, sc in [
            (0.50, p, h, far, 18.0, 32.0, so),
            (0.08, self.mc[0], m, far, 14.0, sy, so),
            (0.82, m, self.mc[1], self.mc[2], 16.0, sy, so),
            (0.12, self.mc[0], m, tail, 14.0, 14.0, 95.0),
            (0.72, p, h, tail, 25.0, 30.0, 95.0),
            (0.85, m, l, tail, 12.0, 24.0, 90.0),
            (0.96, m, self.mc[1], far, 9.0, 28.0, so),
            (0.04, self.mc[0], m, far, 15.0, 10.0, so),
            (0.70, p, h, far, 12.0, 55.0, so),
            (0.35, l, p, t, 12.0, 18.0, 90.0),
            (0.75, m, h, (t + 900.0) / 2.0, 9.0, 45.0, 100.0),
            (0.60, m, p, far, 45.0, 15.0, so),
            (0.33, l, m, self.mc[2], 12.0, 70.0, 110.0),
            (0.60, p, t, far, 30.0, 25.0, so),
            (0.50, p, m, tail, 12.0, 15.0, 100.0),
            (0.80, p, h, self.mc[2], 11.0, 75.0, 100.0),
        ]:
            c3 = 0.13 if cc < 900.0 else z
            out.append(self.encode([(1.0 - c3) * r, (1.0 - c3) * (1.0 - r), c3], [ca, cb, cc], [sa, sb, sc]))
        return np.asarray(out, dtype=np.float64)

    def search(self, starts: np.ndarray, allow_relaxed: bool = False) -> list[tuple[np.ndarray, np.ndarray, float]]:
        d = self.dim
        eye_h = np.eye(d, dtype=np.float64) * 1.0e-4
        candidates: list[tuple[np.ndarray, np.ndarray, float]] = []
        for start in starts:
            op = minimize(self.eval, start, args=(True,), jac=True, method="BFGS", options={"gtol": 3e-5, "maxiter": 160})
            if not np.isfinite(op.fun) or not (np.linalg.norm(op.jac) < 0.01):
                continue
            x = op.x
            if any(np.linalg.norm(x - a[0]) < 0.02 for a in candidates):
                continue
            H = np.array([(self.eval(x + dh, True)[1] - self.eval(x - dh, True)[1]) / 2.0e-4 for dh in eye_h])
            e, Q = np.linalg.eigh((H + H.T) / 2.0)
            if e.min() <= 0.0:
                continue
            cov = (Q / np.maximum(e, 0.025)) @ Q.T
            candidates.append((x, cov, float(-op.fun + 0.5 * np.linalg.slogdet(cov)[1] + 0.5 * d * L2)))
        if not candidates and allow_relaxed:
            for start in starts:
                op = minimize(self.eval, start, args=(True,), jac=True, method="BFGS", options={"gtol": 1e-4, "maxiter": 320})
                if not np.isfinite(op.fun) or not (np.linalg.norm(op.jac) < 0.08):
                    continue
                x = op.x
                if any(np.linalg.norm(x - a[0]) < 0.02 for a in candidates):
                    continue
                H = np.array([(self.eval(x + dh, True)[1] - self.eval(x - dh, True)[1]) / 2.0e-4 for dh in eye_h])
                e, Q = np.linalg.eigh((H + H.T) / 2.0)
                cov = (Q / np.maximum(e, 0.025)) @ Q.T
                candidates.append((x, cov, float(-op.fun + 0.5 * np.linalg.slogdet(cov)[1] + 0.5 * d * L2)))
        return sorted(candidates, key=lambda a: -a[2])

    def slice_specs(self) -> list[tuple[int, float]]:
        return [(2, (170.0 - float(self.mc[0])) / 13.0), (4, (900.0 - float(self.mc[2])) / 190.0)]


# -----------------------------------------------------------------------------
# 4. Clamped Lower-Dimensional Model (D in {2, 6, 7}) for M-R12/15
# -----------------------------------------------------------------------------

class ClampedModel:
    """Sub-dimensional model fixing specified shape parameters to exact physical
    reference values (mu = 130, 280, 1900 Ma; sigma = 15, 30, 100 Myr).

    Crucial detail: under nominal moment-matched LogNormal(15/30/100, 0.2*s0),
    lc_k = log(s0_k) - 0.5*lsd^2, so exact physical s0_k corresponds to
    standardized coordinate z_sig_k = +0.5 * lsd (NOT 0.0!).
    """
    def __init__(self, age: np.ndarray, active_dims: list[int], alpha: float = 1.0):
        self.base = Standard8DModel(age, u=0.0, v=0.0, alpha=alpha)
        self.active = np.asarray(sorted(active_dims), dtype=int)
        if not (0 in self.active and 1 in self.active):
            raise ValueError("ALR weight dims [0, 1] must remain active")
        self.dim = int(len(self.active))
        self.clamped_mask = np.ones(8, dtype=bool)
        self.clamped_mask[self.active] = False
        self.fixed_full = np.zeros(8, dtype=np.float64)
        # Exact standardized value giving physical sigma = (15, 30, 100) Myr:
        self.fixed_full[5:8] = 0.5 * self.base.lsd
        # Subtract clamped shape prior contribution so free coordinates carry normalized Gaussian prior:
        self.clamped_prior_offset = 0.5 * float(np.sum(self.fixed_full[self.clamped_mask] ** 2)) + 0.5 * (8 - self.dim) * L2
        self.broad_diag = Standard8DModel.broad_diag[self.active].copy()
        self.n = self.base.n
        self.mc = self.base.mc

    def _embed(self, y: np.ndarray) -> np.ndarray:
        y = np.atleast_2d(y)
        full = np.broadcast_to(self.fixed_full, (len(y), 8)).copy()
        full[:, self.active] = y
        return full

    def decode(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.base.decode(self._embed(y))

    def eval(self, y: np.ndarray, grad: bool = False):
        full = self._embed(y)
        if grad:
            nll, ng_full = self.base.eval(full, grad=True)
            return float(nll - self.clamped_prior_offset), ng_full[self.active]
        ll, prior = self.base.eval(full, grad=False)
        return ll, prior + self.clamped_prior_offset

    def physical(self, y: np.ndarray) -> np.ndarray:
        full = self._embed(y)
        w, _, s = self.base.decode(full)
        like, _ = self.base.eval(full, grad=False)
        active_shapes = [k for k in self.active if k >= 2]
        active_sigs = [k - 5 for k in self.active if k >= 5]
        lp = np.zeros(len(full), dtype=np.float64)
        if active_shapes:
            lp -= 0.5 * (full[:, active_shapes] ** 2).sum(1)
        if active_sigs:
            lp -= np.log(s[:, active_sigs]).sum(1) + len(active_sigs) * (math.log(self.base.lsd) + 0.5 * L2)
        return like + lp

    def fast(self, y: np.ndarray) -> np.ndarray:
        return self.base._fast_untiled(self._embed(y)) + self.clamped_prior_offset

    def batch(self, y: np.ndarray) -> np.ndarray:
        return np.concatenate([self.fast(y[t : t + 1536]) for t in range(0, len(y), 1536)])

    def anchors(self) -> np.ndarray:
        base_anc = self.base.anchors()[:, self.active]
        out = [np.zeros(self.dim, dtype=np.float64)]
        for row in base_anc:
            if not any(np.linalg.norm(row - o) < 1e-6 for o in out):
                out.append(row)
        return np.asarray(out, dtype=np.float64)

    def search(self, starts: np.ndarray, allow_relaxed: bool = True) -> list[tuple[np.ndarray, np.ndarray, float]]:
        d = self.dim
        eye_h = np.eye(d, dtype=np.float64) * 1.0e-4
        candidates: list[tuple[np.ndarray, np.ndarray, float]] = []
        for tol_jac, maxit, allow_floor in ((0.01, 180, False), (0.08, 320, True)):
            if candidates:
                break
            if allow_floor and not allow_relaxed:
                break
            for start in starts:
                op = minimize(self.eval, start, args=(True,), jac=True, method="BFGS", options={"gtol": 3e-5, "maxiter": maxit})
                if not np.isfinite(op.fun) or not (np.linalg.norm(op.jac) < tol_jac):
                    continue
                x = op.x
                if any(np.linalg.norm(x - a[0]) < 0.02 for a in candidates):
                    continue
                H = np.array([(self.eval(x + dh, True)[1] - self.eval(x - dh, True)[1]) / 2.0e-4 for dh in eye_h])
                e, Q = np.linalg.eigh((H + H.T) / 2.0)
                if not allow_floor and e.min() <= 0.0:
                    continue
                cov = (Q / np.maximum(e, 0.025)) @ Q.T
                candidates.append((x, cov, float(-op.fun + 0.5 * np.linalg.slogdet(cov)[1] + 0.5 * d * L2)))
        return sorted(candidates, key=lambda a: -a[2])

    def slice_specs(self) -> list[tuple[int, float]]:
        if self.dim <= 2:
            return []
        specs: list[tuple[int, float]] = []
        for full_k, cut in self.base.slice_specs():
            pos = np.flatnonzero(self.active == full_k)
            if len(pos) == 1:
                specs.append((int(pos[0]), cut))
        return specs


# -----------------------------------------------------------------------------
# 5. Generalized D-Dimensional i-SIR + Symmetric RW Sampler
# -----------------------------------------------------------------------------

class MixGeneral:
    def __init__(self, means: list[np.ndarray], covs: list[np.ndarray], p: list[float], dim: int):
        self.dim = int(dim)
        self.loc = np.stack(means).astype(np.float64)
        self.L = np.linalg.cholesky(np.asarray(covs, dtype=np.float64))
        self.inv = np.linalg.inv(self.L)
        p_arr = np.asarray(p, dtype=np.float64)
        self.p = p_arr / p_arr.sum()
        self.df = 7.0
        d = self.dim
        f = self.df
        self.const = (
            np.log(self.p)
            + gammaln((d + f) / 2.0)
            - gammaln(f / 2.0)
            - (d / 2.0) * math.log(f * math.pi)
            - np.linalg.slogdet(self.L)[1]
        )

    def draw(self, rng: np.random.Generator, n: int, *, out: np.ndarray | None = None) -> np.ndarray:
        j = rng.choice(len(self.p), n, p=self.p)
        noise = rng.standard_normal((n, self.dim)) / np.sqrt(rng.chisquare(self.df, (n, 1)) / self.df)
        x = np.empty_like(noise) if out is None else out
        for k, loc in enumerate(self.loc):
            mask = j == k
            if mask.any():
                x[mask] = loc + noise[mask] @ self.L[k].T
        return x

    def pieces(self, x: np.ndarray) -> np.ndarray:
        parts = np.empty((len(self.loc), len(x)), dtype=np.float64)
        d = self.dim
        for row, loc, A, c in zip(parts, self.loc, self.inv, self.const, strict=True):
            u = (x - loc) @ A.T
            r2 = np.einsum("ij,ij->i", u, u)
            np.subtract(c, (self.df + d) * 0.5 * np.log1p(r2 / self.df), out=row)
        return parts

    def lq(self, x: np.ndarray) -> np.ndarray:
        y = self.pieces(x)
        a = y.max(0)
        y -= a
        return a + np.log(np.exp(y).sum(0))


def build_proposal(model, modes: list[tuple[np.ndarray, np.ndarray, float]], rng: np.random.Generator, retry: int | bool) -> MixGeneral:
    d = model.dim
    loc = [e[0] for e in modes]
    cov = [e[1] * 1.08 for e in modes]
    raw = softmax([e[2] for e in modes])
    probs = list(0.70 * raw + 0.25 / len(raw))
    broad = np.diag(model.broad_diag)
    zero_d = np.zeros(d, dtype=np.float64)
    base = MixGeneral(loc + [zero_d], cov + [broad], probs + [0.05], dim=d)

    x = base.draw(rng, 49152 if retry else 12288)
    pieces = base.pieces(x)
    lw = model.batch(x) - logsumexp(pieces, axis=0)
    groups = pieces[:-1].argmax(0)
    extra: list[tuple[np.ndarray, np.ndarray, float]] = []

    for k in range(len(loc)):
        mask = groups == k
        if mask.sum() < 100:
            continue
        a = softmax(lw[mask])
        z = x[mask]
        if 1.0 / float(a @ a) < 30.0:
            continue
        mean = a @ z
        V = ((z - mean).T * a) @ (z - mean)
        extra.append((mean, 0.91 * V + 0.10 * cov[k], float(logsumexp(lw[mask]))))
        if retry and len(a) > 1000:
            v_eig = np.linalg.eigh(V)[1][:, -1]
            for cut in ((z - mean) @ v_eig > 0.0, (z - mean) @ v_eig <= 0.0):
                b_w = a[cut] / max(float(a[cut].sum()), 1e-300)
                y_sub = z[cut]
                if b_w.sum() < 0.99 or float(b_w @ b_w) > 0.02:
                    continue
                u_m = b_w @ y_sub
                extra.append((u_m, ((y_sub - u_m).T * b_w) @ (y_sub - u_m) + 0.12 * cov[k], float(logsumexp(lw[mask][cut]))))

    if not extra:
        return base
    return MixGeneral(
        loc + [r[0] for r in extra] + [zero_d],
        cov + [r[1] for r in extra] + [broad],
        list(np.asarray(probs) * (0.50 / 0.95)) + list(0.45 * softmax([r[2] for r in extra])) + [0.05],
        dim=d,
    )


def slice_mode_general(model, x: np.ndarray, k: int, cut: float) -> tuple[np.ndarray, np.ndarray, float] | None:
    d = model.dim
    if d <= 1:
        return None
    free = np.arange(d) != k
    y = x.copy()
    y[k] = cut

    def fn(t: np.ndarray):
        y[free] = t
        val, g = model.eval(y, True)
        return val, g[free]

    op = minimize(fn, x[free], jac=True, method="BFGS", options={"gtol": 5e-5, "maxiter": 120})
    if not np.isfinite(op.fun) or not (np.linalg.norm(op.jac) < 0.01):
        return None
    y[free] = op.x
    v_val, g = model.eval(y, True)
    eye_h = np.eye(d, dtype=np.float64) * 1.0e-4
    H = np.stack([(model.eval(y + dh, True)[1] - model.eval(y - dh, True)[1]) / 0.0002 for dh in eye_h])
    H = (H + H.T) / 2.0
    eig, Q = np.linalg.eigh(H[free][:, free])
    if float(np.min(eig)) <= 0.0:
        return None
    V = (Q / np.maximum(eig, 0.03)) @ Q.T
    r = np.zeros(d, dtype=np.float64)
    r[k] = 1.0
    r[free] = -V @ H[free, k]
    sd = 1.25 / math.sqrt(max(0.6, float(H[k] @ r)) + (0.85 * float(g[k])) ** 2)
    cov = np.outer(r, r) * (sd ** 2)
    cov[np.ix_(free, free)] += V * 1.12
    return y, cov, float(-v_val + 0.5 * np.linalg.slogdet(cov)[1])


def build_fixed_proposal(model, modes: list[tuple[np.ndarray, np.ndarray, float]], rng: np.random.Generator, retry: int | bool) -> MixGeneral:
    base = build_proposal(model, modes, rng, retry)
    d = model.dim
    if d <= 2:
        return base
    slices: list[tuple[np.ndarray, np.ndarray, float]] = []
    for k_idx, cut_val in model.slice_specs():
        group: list[tuple[np.ndarray, np.ndarray, float]] = []
        for x_m, _, z_m in modes[: (6 if retry else 3)]:
            if z_m < modes[0][2] - 30.0:
                continue
            item = slice_mode_general(model, x_m, k_idx, cut_val)
            if item is not None and not any(np.linalg.norm(item[0] - v[0]) < 0.04 for v in group):
                group.append(item)
        if group:
            weights = 0.8 * softmax([v[2] for v in group]) + 0.2 / len(group)
            for item, p_w in zip(group, weights):
                slices.append((item[0], item[1], float(0.04 * p_w)))
    if retry:
        ridge: list[tuple[np.ndarray, np.ndarray, float]] = []
        for x_m, _, z_m in modes[:3]:
            if z_m < modes[0][2] - 12.0:
                continue
            for v_off in (-1.8, -0.8, 0.8, 1.8):
                item = slice_mode_general(model, x_m, 0, float(x_m[0] + v_off))
                if item is not None:
                    ridge.append(item)
        if ridge:
            weights = 0.6 * softmax([v[2] for v in ridge]) + 0.4 / len(ridge)
            for item, p_w in zip(ridge, weights):
                slices.append((item[0], item[1], float(0.16 * p_w)))
    if not slices:
        return base
    p = base.p.copy()
    p[:-1] *= (1.0 - p[-1] - sum(v[2] for v in slices)) / (1.0 - p[-1])
    cov_list = list(base.L @ base.L.transpose(0, 2, 1)) + [v[1] for v in slices]
    return MixGeneral(list(base.loc) + [v[0] for v in slices], cov_list, list(p) + [v[2] for v in slices], dim=d)


def find_modes(
    model,
    pos_coord: tuple[float, float],
    pool: list | None,
    retry: int | bool,
    rng: np.random.Generator,
    allow_relaxed: bool = False,
    return_fallback_flag: bool = False,
):
    anchors = model.anchors()
    starts = list(anchors) if (pool is None or retry) else list(anchors[:8])
    if pool is not None and hasattr(model, "encode"):
        hot: list[np.ndarray] = []
        p0, p1 = pos_coord
        for c0, c1, w, m, s in sorted(pool, key=lambda e: (p0 - e[0]) ** 2 + (p1 - e[1]) ** 2):
            x = model.encode(w, m, s)
            if not any(np.linalg.norm(x - o) < 1.35 for o in hot):
                hot.append(x)
            if len(hot) >= (28 if retry else 12):
                break
        starts += hot
    if retry:
        starts += list(anchors + rng.normal(size=anchors.shape) * 0.65)
    modes = model.search(np.asarray(starts, dtype=np.float64), allow_relaxed=False)
    if not modes:
        modes = model.search(anchors, allow_relaxed=allow_relaxed)
    if not modes and allow_relaxed:
        modes = model.search(np.asarray(starts, dtype=np.float64), allow_relaxed=True)
    used_fallback = False
    if not modes:
        # Defensive prior-origin fallback only if all BFGS restarts are degenerate
        used_fallback = True
        d = model.dim
        z0 = np.zeros(d, dtype=np.float64)
        nll0, _ = model.eval(z0, True)
        cov0 = np.diag(np.minimum(model.broad_diag, 1.0))
        modes = [(z0, cov0, float(-nll0))]
    if return_fallback_flag:
        return modes, used_fallback
    return modes


def build_warm_bank(age: np.ndarray, alpha: float = 1.0, indep_u12: bool = False) -> list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray]]:
    """Build 5-point canonical warm mode pool for (sample, b)."""
    pool: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = []
    if indep_u12:
        pts = [(0.0, 0.0), (-0.10, -0.10), (-0.10, 0.10), (0.10, -0.10), (0.10, 0.10)]
        for u1, u2 in pts:
            mdl = Standard8DModel(age, u=np.array([u1, u2, 0.0]), v=0.0, alpha=alpha)
            for x, _, _ in mdl.search(mdl.anchors())[:9]:
                w, m, s = mdl.decode(x[None, :])
                pool.append((u1 * 50.0, u2 * 50.0, w[0], m[0], s[0]))
    else:
        for i_g, j_g in [(0, 0), (-5, -5), (-5, 5), (5, -5), (5, 5)]:
            mdl = Standard8DModel(age, u=i_g / 50.0, v=j_g / 25.0, alpha=alpha)
            for x, _, _ in mdl.search(mdl.anchors())[:9]:
                w, m, s = mdl.decode(x[None, :])
                pool.append((float(i_g), float(j_g), w[0], m[0], s[0]))
    return pool


def _model_weight_labels(model) -> tuple[str, ...]:
    return tuple(getattr(model, "weight_labels", ("S1", "S2", "S3")))


def _decode_for_diag(model, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dec = model.decode(x)
    w3, mu3, sig3 = dec[0][:, :3], dec[1][:, :3], dec[2][:, :3]
    if hasattr(model, "decode_diag_weights"):
        w_diag = model.decode_diag_weights(x)
    else:
        w_diag = w3
    return w_diag, w3, mu3, sig3


def simulate_general(
    model,
    q: MixGeneral,
    starts: np.ndarray,
    seeds: list[int],
    steps: int,
    local: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Generalized D-dimensional i-SIR + symmetric RW every 8th transition."""
    d = model.dim
    w_labels = _model_weight_labels(model)
    n_w = len(w_labels)
    streams = [np.random.default_rng(v) for v in seeds]
    now = starts.copy()
    lp = model.fast(now)
    old = lp - q.lq(now)
    trace = np.empty((steps, M, d), dtype=np.float64)
    replace = 0
    accept = 0
    rw = q.L[0] * 0.68
    stats: list[np.ndarray] = []

    for off in range(0, steps, 1024):
        n = min(steps - off, 1024)
        x = np.empty((M * n * FRESH, d), dtype=np.float64)
        unif = []
        odds = []
        walk = []
        mh = []
        for k, rng in enumerate(streams):
            q.draw(rng, n * FRESH, out=x[k * n * FRESH : (k + 1) * n * FRESH])
            unif.append(rng.random(n))
            odds.append(rng.logistic(size=n))
            walk.append(rng.normal(size=(n // 8, d)) @ rw.T)
            mh.append(-rng.exponential(size=n // 8))

        p = model.batch(x)
        lw = p - q.lq(x)
        W = lw.reshape(M, n, FRESH)
        ls = logsumexp(W, axis=2)
        if not np.isfinite(ls).all():
            raise FloatingPointError("non-finite i-SIR log-weights")
        cdf = np.cumsum(np.exp(W - ls[:, :, None]), axis=2)
        jj = np.minimum((cdf < np.asarray(unif)[:, :, None]).sum(2), FRESH - 1) + FRESH * np.arange(M * n).reshape(M, n)
        odds_arr = (ls - np.asarray(odds)).T
        jj = jj.T
        walk_arr = np.swapaxes(walk, 0, 1)
        mh_arr = np.asarray(mh).T

        for t in range(n):
            move = odds_arr[t] > old
            idx = jj[t]
            now = np.where(move[:, None], x[idx], now)
            lp = np.where(move, p[idx], lp)
            old = np.where(move, lw[idx], old)
            replace += int(move.sum())
            if local and t % 8 == 7:
                y = now + walk_arr[t // 8]
                py = model.fast(y)
                ok = mh_arr[t // 8] < (py - lp)
                now = np.where(ok[:, None], y, now)
                lp = np.where(ok, py, lp)
                old = np.where(ok, py - q.lq(y), old)
                accept += int(ok.sum())
            trace[off + t] = now

        a = lw.reshape(M, -1)
        z = a.max(1)
        t_w = np.exp(a - z[:, None])
        t2_w = t_w * t_w
        w_diag, w3, mu3, _ = _decode_for_diag(model, x)
        sums = [z, t_w.sum(1), t2_w.sum(1), *np.einsum("ij,ijk->ki", t_w, w_diag.reshape(M, -1, n_w))]
        for mask in event_flags(w3, mu3):
            mask_m = mask.reshape(M, -1)
            for f_m in (mask_m, ~mask_m):
                sums.extend([np.einsum("ij,ij->i", t_w, f_m), np.einsum("ij,ij->i", t2_w, f_m)])
        stats.append(np.stack(sums, axis=1))

    a_all = np.stack(stats)
    top_z = a_all[:, :, 0].max(0)
    factor = np.exp(a_all[:, :, 0] - top_z)
    totals = (a_all * factor[:, :, None]).sum(0)
    totals[:, 0] = top_z
    for k in [2] + list(range(3 + n_w + 1, a_all.shape[2], 2)):
        totals[:, k] = (a_all[:, :, k] * (factor ** 2)).sum(0)
    return trace.transpose(1, 0, 2), totals, float(replace / (M * steps)), float(accept * 8.0 / (M * steps))


def diagnostics_is(
    t: np.ndarray,
    steps: int,
    weight_labels: tuple[str, ...] = ("S1", "S2", "S3"),
) -> dict[str, float]:
    n_w = len(weight_labels)
    z = float(t[:, 0].max())
    a = np.exp(t[:, 0] - z)
    s = float(a @ t[:, 1])
    out: dict[str, float] = {
        "logZ": z + math.log(s / (M * steps * FRESH)),
        "is_ess": (s * s) / float(a ** 2 @ t[:, 2]),
        "max_share": 1.0 / s,
        "min_chain_is_ess": float(np.min((t[:, 1] ** 2) / t[:, 2])),
        "max_chain_share": float(np.max(1.0 / t[:, 1])),
    }
    for lab, v in zip(weight_labels, (a @ t[:, 3 : 3 + n_w]) / s):
        out[f"is_{lab}"] = float(v)
    ev_base = 3 + n_w
    for k, key in enumerate(EVENTS):
        u, v, r, f = t[:, ev_base + 4 * k : ev_base + 4 * (k + 1)].T
        out[f"is_{key}"] = float((a @ u) / s)
        out[f"is_not_{key}"] = float((a @ r) / s)
        for pre, b_vec, d_vec in (("ess_", u, v), ("ess_not_", r, f)):
            den = float(a ** 2 @ d_vec)
            out[pre + key] = float((a @ b_vec) ** 2 / den) if den > 0.0 else 0.0
    return out


def summarize_chains(model, tr: np.ndarray, stats: np.ndarray, move: float, rw: float, burn: int = BURN) -> dict[str, float]:
    steps = int(tr.shape[1])
    d_dim = int(tr.shape[2])
    x = tr[:, burn:].reshape(-1, d_dim)
    w_labels = _model_weight_labels(model)
    w_diag, w, mu, sig = _decode_for_diag(model, x)

    out: dict[str, float] = {
        "n_steps": steps,
        "n_walkers": M,
        "acceptance_fraction": move,
        "rw_accept": rw,
        "log_evidence_proxy": float(max(model.physical(block).max() for block in np.array_split(x, 1 + len(x) // 2048))),
    }
    out.update(diagnostics_is(stats, steps, weight_labels=w_labels))

    for k in range(3):
        lab = f"S{k + 1}"
        for prefix, Y in (("mu", mu), ("sig", sig)):
            out[f"{prefix}_{lab}_mean"] = float(Y[:, k].mean())
            out[f"{prefix}_{lab}_std"] = float(Y[:, k].std(ddof=0))

    for j, lab in enumerate(w_labels):
        wj = w_diag[:, j]
        out[f"w_{lab}_mean"] = float(wj.mean())
        out[f"w_{lab}_std"] = float(wj.std(ddof=1))
        q05, q95 = np.quantile(wj, [0.05, 0.95])
        out[f"w_{lab}_q05"] = float(q05)
        out[f"w_{lab}_q95"] = float(q95)
        y_ch = wj.reshape(M, -1)
        dg = chain_diag(y_ch)
        for name in ("seed_range", "sd", "rhat", "bulk", "tail"):
            out[f"{name}_{lab}"] = float(dg[name])
        out[f"start_gap_{lab}"] = float(abs(y_ch[:4].mean() - y_ch[4:].mean()))

    # Exact soft-direction summary & chain diagnostics on d = (w_S1 - w_S2)/sqrt(2) and D_diff = w_S1 - w_S2
    d_diff = w[:, 0] - w[:, 1]
    d_proj = d_diff / SQRT2
    dq05, dq50, dq95 = np.quantile(d_proj, [0.05, 0.50, 0.95])
    Dq05, Dq50, Dq95 = np.quantile(d_diff, [0.05, 0.50, 0.95])
    d_dg = chain_diag(d_proj.reshape(M, -1))
    eig1_sd, eig_ang, eig_aniso, _ = soft_cov_eigen(w)
    out.update({
        "d_mean": float(d_proj.mean()),
        "d_std": float(d_proj.std(ddof=1)),
        "d_q05": float(dq05),
        "d_q50": float(dq50),
        "d_q95": float(dq95),
        "d_rhat": float(d_dg["rhat"]),
        "d_bulk": float(d_dg["bulk"]),
        "d_tail": float(d_dg["tail"]),
        "d_seed_range": float(d_dg["seed_range"]),
        "D_diff_mean": float(d_diff.mean()),
        "D_diff_std": float(d_diff.std(ddof=1)),
        "D_diff_q05": float(Dq05),
        "D_diff_q50": float(Dq50),
        "D_diff_q95": float(Dq95),
        "w_cov_eig1_sd": float(eig1_sd),
        "w_cov_angle_deg": float(eig_ang),
        "w_cov_anisotropy": float(eig_aniso),
    })

    for key, f_mask in zip(EVENTS, event_flags(w, mu)):
        out[f"mc_{key}"] = float(f_mask.mean())
    for key in ("seed_range", "sd", "rhat", "bulk", "tail", "start_gap"):
        fn = min if key in ("bulk", "tail") else max
        out[key] = float(fn(out[f"{key}_{lab}"] for lab in w_labels))
    out["weight_gap"] = float(max(abs(out[f"w_{lab}_mean"] - out[f"is_{lab}"]) for lab in w_labels))
    out["mass_gap"] = float(max(abs(out[f"is_{k}"] - out[f"mc_{k}"]) for k in EVENTS[:3]))
    return out


def gate_v2(d: dict[str, object]) -> str:
    k = str(d["primary"])
    left = float(d[f"is_{k}"]) < 0.5
    side = float(d[("is_" if left else "is_not_") + k])
    eff = float(d[("ess_" if left else "ess_not_") + k])
    checks = {
        "conditional": not (5e-7 <= side < 0.02 and eff < 100.0),
        "range": float(d["seed_range"]) <= 0.02,
        "sd": float(d["sd"]) <= 0.01,
        "start": float(d["start_gap"]) <= 0.01,
        "rhat": float(d["rhat"]) < 1.01,
        "bulk": float(d["bulk"]) >= 400.0,
        "tail": float(d["tail"]) >= 400.0,
        "ess": float(d["is_ess"]) >= 3200.0,
        "share": float(d["max_share"]) <= 0.01,
        "chainess": float(d["min_chain_is_ess"]) >= 400.0,
        "chainshare": float(d["max_chain_share"]) <= 0.02,
        "weights": float(d["weight_gap"]) <= 0.01,
        "mass": float(d["mass_gap"]) <= 0.02,
        "finite": all(
            np.isfinite(v)
            for v in d.values()
            if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
        ),
    }
    return ",".join(name for name, ok in checks.items() if not ok)


def run_attempt_general(
    module_id: str,
    model,
    full_name: str,
    seed_key_tuple: tuple[object, ...],
    pos_coord: tuple[float, float],
    pool: list | None,
    alt_start: bool,
    attempt_idx: int,
    steps_override: int | None = None,
    burn: int = BURN,
    allow_relaxed_modes: bool = False,
    force_retry_proposal: bool = False,
    save_trace: bool = False,
):
    t0 = perf_counter()
    prop_retry = bool(attempt_idx) or force_retry_proposal
    t_seed = seed_rem4(module_id, *seed_key_tuple, attempt_idx, "train")
    train_rng = np.random.default_rng(t_seed)
    modes, used_fallback = find_modes(
        model,
        pos_coord,
        pool,
        prop_retry,
        train_rng,
        allow_relaxed=allow_relaxed_modes,
        return_fallback_flag=True,
    )
    q = build_fixed_proposal(model, modes, train_rng, prop_retry)

    anc = model.anchors()
    a0 = modes[0][0]
    z0 = modes[1][0] if len(modes) > 1 else anc[min(3, len(anc) - 1)]
    starts = np.stack([a0] * 4 + [z0] * 4)
    if alt_start and len(anc) >= 11:
        starts = np.vstack([anc[[2, 3, 4, 5]], anc[[6, 7, 8, 10]]])
    elif alt_start:
        # Dispersed anchors when len(anc) < 11
        idx_a = [k % len(anc) for k in range(2, 10)]
        starts = anc[idx_a]

    chain_seeds = [seed_rem4(module_id, *seed_key_tuple, attempt_idx, "chain", r) for r in range(M)]
    prep_s = perf_counter() - t0
    steps = steps_override if steps_override is not None else STEPS[min(attempt_idx, 1)]
    tr, st, mv, rw = simulate_general(model, q, starts, chain_seeds, steps)
    d = summarize_chains(model, tr, st, mv, rw, burn=burn)
    d.update({
        "primary": primary_event_for_sample(full_name.split("__")[-1]),
        "n_modes": len(modes),
        "mode_origin_fallback": bool(used_fallback),
        "n_components": len(q.p),
        "prep_s": float(prep_s),
        "chain_seeds": ",".join(f"{k:032x}" for k in chain_seeds),
        "training_seed": f"{t_seed:032x}",
        "start_distance": float(np.linalg.norm(starts[0] - starts[4])),
        "attempt_s": float(perf_counter() - t0),
    })
    if save_trace:
        return d, tr
    return d


def run_gated_fit(
    module_id: str,
    model,
    full_name: str,
    seed_key_tuple: tuple[object, ...],
    pos_coord: tuple[float, float],
    pool: list | None = None,
    alt_start: bool = False,
    steps_pair: tuple[int, int] = STEPS,
    burn: int = BURN,
    allow_relaxed_modes: bool = False,
    save_trace: bool = False,
):
    """Standard 2-stage gated production fit (4,352 -> independent 33,024 redo if needed)."""
    res0 = run_attempt_general(
        module_id=module_id,
        model=model,
        full_name=full_name,
        seed_key_tuple=seed_key_tuple,
        pos_coord=pos_coord,
        pool=pool,
        alt_start=alt_start,
        attempt_idx=0,
        steps_override=steps_pair[0],
        burn=burn,
        allow_relaxed_modes=allow_relaxed_modes,
        save_trace=save_trace,
    )
    first_d, tr = res0 if save_trace else (res0, None)
    initial_fail = gate_v2(first_d)

    if initial_fail:
        res1 = run_attempt_general(
            module_id=module_id,
            model=model,
            full_name=full_name,
            seed_key_tuple=seed_key_tuple,
            pos_coord=pos_coord,
            pool=pool,
            alt_start=alt_start,
            attempt_idx=1,
            steps_override=steps_pair[1],
            burn=burn,
            allow_relaxed_modes=allow_relaxed_modes,
            save_trace=save_trace,
        )
        d, tr = res1 if save_trace else (res1, None)
    else:
        d = first_d.copy()

    final_fail = gate_v2(d)
    d.update({
        "sample_name": full_name,
        "sample": full_name.split("__")[-1],
        "warm": pool is not None,
        "alt_start": bool(alt_start),
        "first_s": float(first_d["attempt_s"]),
        "extra_s": float(d["attempt_s"]) if initial_fail else 0.0,
        "first_failure": initial_fail,
        "retried": bool(initial_fail),
        "passed": not bool(final_fail),
        "failure": final_fail,
        "first_range": float(first_d["seed_range"]),
        "first_share": float(first_d["max_chain_share"]),
        "first_ess": float(first_d["min_chain_is_ess"]),
        "first_rhat": float(first_d["rhat"]),
        "first_chain_seeds": str(first_d["chain_seeds"]),
        "peak_rss_bytes": max_rss_bytes(),
    })
    if save_trace:
        return d, tr
    return d


def suite_metadata(module_id: str, extra: dict[str, object] | None = None) -> dict[bytes, bytes]:
    info: dict[str, object] = {
        "suite": "PaperE_Option4_Remaining_20261226",
        "module": module_id,
        "payload_sha256": current_payload_sha256(),
        "code_sha256": current_code_sha256(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "arrow": pa.__version__,
        "host": platform.node(),
        "machine": platform.machine(),
    }
    if extra:
        info.update(extra)
    return {b"paper_e_rem4": json.dumps(info, sort_keys=True).encode("utf-8")}
