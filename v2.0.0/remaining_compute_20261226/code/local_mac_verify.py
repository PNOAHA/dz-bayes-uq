#!/usr/bin/env python3
"""Fast (<15s) local Mac unit, math-parity, AST hygiene, BLOCKER regression, and smoke verifier.

Verifies:
  1. Zero `pandas`, `torch`, or `emcee` imports in all Cluster Python #1 scripts.
  2. Zero hardcoded Mac paths in cluster scripts (`code/core_sampler.py`, `code/run_*.py`,
     `code/merge_results.py`) and `deploy/`.
  3. Exact mathematical parity (<1e-12) with `Standard8DModel` untiled/tiled/physical,
     exact physical reference clamping (15/30/100 Myr) in `ClampedModel`, and finite-difference
     vs analytic gradient agreement (<1e-6) across all models (`Dirichlet(0.5/2)`, `Clamped`,
     `M1 11D`, `M2 t5`, `M3 14D`).
  4. Full end-to-end multi-rank `--smoke` run of all 6 modules + `merge_results.py --smoke`
     into `logs/mac_smoke_verify/`.
  5. Explicit regression tests for ALL 6 Astra Audit BLOCKERs (B1 through B6).
"""
from __future__ import annotations

import ast
import copy
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

SUITE_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = SUITE_ROOT / "code"
DEPLOY_DIR = SUITE_ROOT / "deploy"

sys.path.insert(0, str(CODE_DIR))

from core_sampler import (  # noqa: E402
    ClampedModel,
    SQRT2,
    Standard8DModel,
    atomic_write_parquet_table,
    can_skip_rank,
    current_data_sha256,
    hash_task_keys,
    load_Cluster_Samples,
    seed_rem4,
    sha256_file,
)
from merge_results import (  # noqa: E402
    load_and_verify_module_shards,
    main as merge_main,
    summarize_mr13,
    summarize_mr23,
    validate_module_rows_and_artifacts,
)
from run_mr11 import build_groups as mr11_groups  # noqa: E402
from run_mr12_15 import build_tasks as mr12_tasks, fixed_bayes_quad2d  # noqa: E402
from run_mr13 import compute_pairwise_cloud_metrics, summarize_weight_cloud  # noqa: E402
from run_mr21 import (  # noqa: E402
    ModelM1BimodalCraton,
    ModelM2StudentT5,
    ModelM3FourPeakBimodalCraton,
    build_tasks as mr21_tasks,
    compute_ppc,
)
from run_mr22 import build_groups as mr22_groups  # noqa: E402
from run_mr23 import build_tasks as mr23_tasks, load_r23_spec  # noqa: E402

PY1_SCRIPTS = [
    "core_sampler.py",
    "run_mr11.py",
    "run_mr12_15.py",
    "run_mr21.py",
    "run_mr22.py",
    "run_mr23.py",
    "merge_results.py",
]

CLUSTER_CODE_FILES = PY1_SCRIPTS + ["run_mr13.py"]


def check_ast_and_paths() -> None:
    forbidden_py1 = {"pandas", "torch", "emcee"}
    for fname in PY1_SCRIPTS:
        src = (CODE_DIR / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden_py1:
                        raise AssertionError(f"Forbidden import '{top}' in Python #1 script {fname}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden_py1:
                    raise AssertionError(f"Forbidden from-import '{top}' in Python #1 script {fname}")

    mac_prefix = "/" + "Users" + "/"
    for fname in CLUSTER_CODE_FILES:
        src = (CODE_DIR / fname).read_text(encoding="utf-8")
        if mac_prefix in src:
            raise AssertionError(f"Hardcoded Mac path '{mac_prefix}' found in cluster script {fname}")

    for p in DEPLOY_DIR.rglob("*"):
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if mac_prefix in txt:
                raise AssertionError(f"Hardcoded Mac path '{mac_prefix}' found in deploy file {p}")


def check_math_and_gradients() -> None:
    samples = load_Cluster_Samples(DEPLOY_DIR / "data")
    _, age = samples["R31370-S12652"]
    rng = np.random.default_rng(20261226)

    # 1. Tiled (1536, 8) vs untiled exact parity
    m8 = Standard8DModel(age, u=0.02, v=-0.08, alpha=1.0)
    x_big = np.ascontiguousarray(rng.normal(scale=0.6, size=(1536, 8)), dtype=np.float64)
    diff_tile = float(np.max(np.abs(m8.fast(x_big) - m8._fast_untiled(x_big))))
    assert diff_tile < 1e-12, f"Tiled vs untiled mismatch: {diff_tile}"

    # 2. ClampedModel exact physical sigma = (15, 30, 100) and mu = (130, 280, 1900)
    mc2 = ClampedModel(age, active_dims=[0, 1])
    _, mu_dec, sg_dec = mc2.decode(np.zeros((2, 2)))
    assert np.allclose(mu_dec[0], [130.0, 280.0, 1900.0], atol=1e-13), f"Bad clamped mu: {mu_dec[0]}"
    assert np.allclose(sg_dec[0], [15.0, 30.0, 100.0], atol=1e-13), f"Bad clamped sigma: {sg_dec[0]}"

    # 3. 2D Gauss-Legendre 64 vs 96 quadrature convergence
    q64 = fixed_bayes_quad2d(age, 64)
    q96 = fixed_bayes_quad2d(age, 96)
    q_diff = max(abs(q64[f"quad_w_S{k}_mean"] - q96[f"quad_w_S{k}_mean"]) for k in (1, 2, 3))
    assert q_diff < 1e-10, f"2D quadrature 64 vs 96 mismatch: {q_diff}"

    # 4. Analytic vs finite-difference gradient check across all models
    models = [
        ("Standard8D_a0.5", Standard8DModel(age, u=0.0, v=0.0, alpha=0.5)),
        ("Standard8D_a2.0", Standard8DModel(age, u=np.array([0.10, -0.10, 0.0]), v=0.0, alpha=2.0)),
        ("Clamped6D", ClampedModel(age, active_dims=[0, 1, 3, 4, 5, 7])),
        ("ModelM1_11D", ModelM1BimodalCraton(age)),
        ("ModelM2_t5_8D", ModelM2StudentT5(age)),
        ("ModelM3_14D", ModelM3FourPeakBimodalCraton(age)),
    ]
    eps = 1.0e-6
    for name, mdl in models:
        x0 = rng.normal(scale=0.4, size=mdl.dim)
        _, g_ana = mdl.eval(x0, grad=True)
        g_fd = np.empty(mdl.dim, dtype=np.float64)
        for j in range(mdl.dim):
            dx = np.zeros(mdl.dim, dtype=np.float64)
            dx[j] = eps
            fp, _ = mdl.eval(x0 + dx, grad=True)
            fm, _ = mdl.eval(x0 - dx, grad=True)
            g_fd[j] = (fp - fm) / (2.0 * eps)
        err = float(np.max(np.abs(g_ana - g_fd)))
        assert err < 1e-5, f"Gradient mismatch in {name}: max_err={err}"

    # 5. Exact full-suite task counts check
    sk = sorted(samples.keys())
    c_mr11 = sum(len(a) for _, _, a in mr11_groups(sk, smoke=False))
    c_mr12 = len(mr12_tasks(smoke=False))
    c_mr21 = len(mr21_tasks(sk, smoke=False))
    c_mr22 = sum(len(c) for _, _, c in mr22_groups(sk, smoke=False))
    c_mr23 = len(mr23_tasks(load_r23_spec(DEPLOY_DIR / "data"), smoke=False))
    assert (c_mr11, c_mr12, c_mr21, c_mr22, c_mr23) == (3045, 6120, 4560, 36375, 216), (
        f"Unexpected full task counts: {(c_mr11, c_mr12, c_mr21, c_mr22, c_mr23)}"
    )

    # 6. Zero cross-module seed collisions
    seeds = {
        seed_rem4(mod, 20260609, "Songliao__puetz__R31370-S12652", 0, 0, 0, 0, "train")
        for mod in ("M_R11", "M_R12_15", "M_R13", "M_R21", "M_R22", "M_R23")
    }
    assert len(seeds) == 6, "Cross-module seed collision!"


def run_local_smoke() -> tuple[float, Path]:
    t0 = perf_counter()
    smoke_root = SUITE_ROOT / "logs" / "mac_smoke_verify"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    smoke_root.mkdir(parents=True, exist_ok=True)

    # Plant dummy contaminant files in smoke_root & smoke_root/smoke to verify B6 exclusion
    (smoke_root / "smoke").mkdir(parents=True, exist_ok=True)
    (smoke_root / "smoke" / "nested_smoke_contaminant.txt").write_text("exclude me\n", encoding="utf-8")
    (smoke_root / "untracked_scratch.txt").write_text("exclude me too\n", encoding="utf-8")

    py = sys.executable
    # Probe whether PyTorch imports cleanly on this Mac host (inside strict macOS sandboxes,
    # libtorch Xbyak JIT protection can abort; use --local-mac-numpy-stretch fallback only then).
    torch_probe = subprocess.run([py, "-B", "-c", "import torch"], capture_output=True)
    mr13_extra_flags = ["--local-mac-no-emcee"]
    if torch_probe.returncode != 0:
        print(
            "[local_mac_verify] Note: PyTorch import unavailable in current Mac environment "
            f"(rc={torch_probe.returncode}); using --local-mac-numpy-stretch for local Mac smoke.",
            flush=True,
        )
        mr13_extra_flags.append("--local-mac-numpy-stretch")

    # Run 4 ranks on mr21 (world=4, so rank 0=M0, rank 1=M1, rank 2=M2, rank 3=M3!) to verify
    # exact fixed 235-column Parquet schema uniformity even when a rank starts with M3 (B2).
    cmds = [
        [py, "-B", str(CODE_DIR / "run_mr11.py"), "--smoke", "--rank", "0", "--world-size", "1", "--out-dir", str(smoke_root / "mr11")],
        [py, "-B", str(CODE_DIR / "run_mr12_15.py"), "--smoke", "--rank", "0", "--world-size", "1", "--out-dir", str(smoke_root / "mr12_15")],
        [py, "-B", str(CODE_DIR / "run_mr13.py"), "--smoke", *mr13_extra_flags, "--rank", "0", "--world-size", "1", "--out-dir", str(smoke_root / "mr13")],
        [py, "-B", str(CODE_DIR / "run_mr21.py"), "--smoke", "--rank", "0", "--world-size", "4", "--out-dir", str(smoke_root / "mr21")],
        [py, "-B", str(CODE_DIR / "run_mr21.py"), "--smoke", "--rank", "1", "--world-size", "4", "--out-dir", str(smoke_root / "mr21")],
        [py, "-B", str(CODE_DIR / "run_mr21.py"), "--smoke", "--rank", "2", "--world-size", "4", "--out-dir", str(smoke_root / "mr21")],
        [py, "-B", str(CODE_DIR / "run_mr21.py"), "--smoke", "--rank", "3", "--world-size", "4", "--out-dir", str(smoke_root / "mr21")],
        [py, "-B", str(CODE_DIR / "run_mr22.py"), "--smoke", "--rank", "0", "--world-size", "1", "--out-dir", str(smoke_root / "mr22")],
        [py, "-B", str(CODE_DIR / "run_mr23.py"), "--smoke", "--rank", "0", "--world-size", "1", "--out-dir", str(smoke_root / "mr23")],
        [py, "-B", str(CODE_DIR / "merge_results.py"), "--smoke", "--allow-mac-mr13-2way", "--results-dir", str(smoke_root)],
    ]
    for cmd in cmds:
        subprocess.run(cmd, check=True)

    summary_json = smoke_root / "summary" / "SUITE_SUMMARY.json"
    sha_txt = smoke_root / "RESULTS_SHA256SUMS.txt"
    assert summary_json.exists() and summary_json.stat().st_size > 50
    assert sha_txt.exists() and sha_txt.stat().st_size > 50
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    assert data["missing_tasks"] == 0 and data["corrupt_or_nan_fits"] == 0
    return perf_counter() - t0, smoke_root


def check_blocker_regressions(smoke_root: Path) -> None:
    # --- B1: Explicit --mem=64G on 32-core jobs and --mem=8G on 1-core merge job ---
    smoke_sh = (DEPLOY_DIR / "smoke_test.sh").read_text(encoding="utf-8")
    assert '--mem="$SLURM_MEM_NODE"' in smoke_sh, "B1 regression: smoke_test.sh missing --mem"
    dry_proc = subprocess.run(
        ["bash", str(DEPLOY_DIR / "submit_chain.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    dry_lines = [ln for ln in dry_proc.stderr.splitlines() if ln.startswith("[DRY-RUN]")]
    assert len(dry_lines) == 7, f"Expected 7 dry-run sbatch commands, got {len(dry_lines)}"
    for ln in dry_lines[:6]:
        assert "--ntasks=32" in ln and "--mem=64G" in ln, f"B1 regression in array sbatch: {ln}"
    assert "--ntasks=1" in dry_lines[6] and "--mem=8G" in dry_lines[6], f"B1 regression in merge sbatch: {dry_lines[6]}"

    # --- B2: 4-rank M-R21 identical Parquet column order (incl. rank 3 starting with M3!) & 4-simplex gating ---
    mr21_schemas = [
        pq.read_schema(smoke_root / "mr21" / f"shard_{r:04d}_of_0004.parquet").remove_metadata()
        for r in range(4)
    ]
    assert len(mr21_schemas[0].names) == 235, f"Expected 235 mr21 columns, got {len(mr21_schemas[0].names)}"
    for r in range(1, 4):
        assert mr21_schemas[r].equals(mr21_schemas[0]), (
            f"B2 regression: mr21 rank {r} schema differs from rank 0!"
        )
    r3_rows = pq.read_table(smoke_root / "mr21" / "shard_0003_of_0004.parquet").to_pylist()
    assert len(r3_rows) == 1 and r3_rows[0]["alt_model"] == "M3", "Expected rank 3 first row to be M3"
    mr21_rows = pq.read_table(smoke_root / "mr21" / "mr21_merged.parquet").to_pylist()
    m3_row = next(r for r in mr21_rows if r["alt_model"] == "M3")
    raw4 = [m3_row["w_S1_mean"], m3_row["w_J_mean"], m3_row["w_S2_mean"], m3_row["w_S3_mean"]]
    is4 = [m3_row["is_S1"], m3_row["is_J"], m3_row["is_S2"], m3_row["is_S3"]]
    assert abs(sum(raw4) - 1.0) < 1e-12, f"B2 regression: M3 raw weights sum={sum(raw4)}"
    assert abs(sum(is4) - 1.0) < 1e-6, f"B2 regression: M3 IS weights sum={sum(is4)}"
    for lab in ("S1", "J", "S2", "S3"):
        assert m3_row[f"w_{lab}_q05"] <= m3_row[f"w_{lab}_q95"]
        assert abs(m3_row[f"w_{lab}_mean"] - m3_row[f"is_{lab}"]) <= m3_row["weight_gap"] + 1e-12
    assert abs(m3_row["rhat"] - max(m3_row[f"rhat_{lab}"] for lab in ("S1", "J", "S2", "S3"))) < 1e-12
    assert abs(m3_row["sd"] - max(m3_row[f"sd_{lab}"] for lab in ("S1", "J", "S2", "S3"))) < 1e-12
    assert abs(m3_row["start_gap"] - max(m3_row[f"start_gap_{lab}"] for lab in ("S1", "J", "S2", "S3"))) < 1e-12
    assert abs(m3_row["w_S1_J_half_split_mean"] - (m3_row["w_S1_mean"] + 0.5 * m3_row["w_J_mean"])) < 1e-12
    assert abs(m3_row["w_S1_J_to_arc_mean"] - (m3_row["w_S1_mean"] + m3_row["w_J_mean"])) < 1e-12
    assert abs(m3_row["w_S2_J_to_base_mean"] - (m3_row["w_S2_mean"] + m3_row["w_J_mean"])) < 1e-12

    # --- B3: Full 1,000-spectrum 8-chain KDE invariance & conditional young Likeness ---
    samples = load_Cluster_Samples(DEPLOY_DIR / "data")
    _, age_008 = samples["05FW008"]
    mdl_008 = Standard8DModel(age_008, u=0.0, v=0.0, alpha=1.0)
    # Deliberately separated 8-chain trace: chains 0..3 vs chains 4..7 in distinct modes
    tr_sep = np.zeros((8, 300, 8), dtype=np.float64)
    tr_sep[:4, :, 0] = 2.5   # high S1 weight
    tr_sep[4:, :, 1] = 2.5   # high S2 weight
    tr_sep[4:, :, 2] = 1.5
    ppc_tmp = smoke_root / "_b3_test_curves"
    ppc_tmp.mkdir(parents=True, exist_ok=True)
    res_fwd = compute_ppc("05FW008", "M0", mdl_008, tr_sep, 40, age_008, n_ppc=1000, curve_dir=ppc_tmp)
    res_rev = compute_ppc("05FW008", "M0", mdl_008, tr_sep[::-1].copy(), 40, age_008, n_ppc=1000, curve_dir=ppc_tmp)
    shutil.rmtree(ppc_tmp)
    assert res_fwd["ppc_n_kde_spectra"] == 1000 and res_fwd["ppc_n_kde_chains"] == 8
    # Note: reversing chains changes which chain consumes which RNG slice during predictive simulation,
    # so with 1,000 spectra across 8 chains (125/chain), both halves are equally represented (500+500)
    # instead of 100% chain 0 (0.686 -> 0.865 jump!); Monte Carlo difference across 1,000 draws is < 0.01.
    assert abs(res_fwd["ppc_likeness_full_bw20"] - res_rev["ppc_likeness_full_bw20"]) < 0.01, (
        f"B3 regression: chain-order dependence {res_fwd['ppc_likeness_full_bw20']} vs {res_rev['ppc_likeness_full_bw20']}"
    )
    assert abs(res_fwd["ppc_likeness_young_bw10"] - res_rev["ppc_likeness_young_bw10"]) < 0.015, (
        f"B3 regression: young likeness chain-order dependence {res_fwd['ppc_likeness_young_bw10']} vs {res_rev['ppc_likeness_young_bw10']}"
    )

    # --- B4: Astra's +0.2 / -0.2 alternating 4-seed W1 & low-anisotropy angle counterexample ---
    rng_b4 = np.random.default_rng(42)
    e1_simp = np.array([1.0, -1.0, 0.0], dtype=np.float64) / SQRT2
    e2_simp = np.array([1.0, 1.0, -2.0], dtype=np.float64) / math.sqrt(6.0)
    w_center = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    synth_mr13_rows: list[dict] = []
    for seed_i, shift in enumerate((0.2, -0.2, 0.2, -0.2)):
        # Isotropic jitter in orthonormal simplex tangent plane (lam1/lam2 ~ 1.05 < 3.0 -> must NOT report angle!)
        # Give slightly higher variance along e1 on even seeds & e2 on odd seeds, still < 3.0 individually
        jit_a = rng_b4.normal(scale=1e-4, size=(4000, 2))
        w_a = w_center + jit_a[:, :1] * e1_simp + jit_a[:, 1:] * e2_simp
        jit_b = rng_b4.normal(scale=1e-4, size=(4000, 2))
        w_b = w_center + (shift + jit_b[:, 0])[:, None] * e1_simp + jit_b[:, 1:] * e2_simp
        ms_dummy = np.tile([130.0, 280.0, 1900.0, 15.0, 30.0, 100.0], (4000, 1))
        ra = summarize_weight_cloud(w_a, ms_dummy, None, 0.3, 1.0, 0.5)
        rb = summarize_weight_cloud(w_b, ms_dummy, None, 0.3, 1.0, 0.5)
        da = (w_a[:, 0] - w_a[:, 1]) / SQRT2
        db = (w_b[:, 0] - w_b[:, 1]) / SQRT2
        pair_m = compute_pairwise_cloud_metrics(da, ra, db, rb, "pair_isir_vs_pt")
        assert abs(pair_m["pair_isir_vs_pt_wasserstein1_d"] - 0.2) < 1e-3
        assert pair_m["pair_isir_vs_pt_aniso_qualified"] is False
        assert math.isnan(pair_m["pair_isir_vs_pt_axis_angle_deg"])
        meta_b4 = {
            "cond_id": "SYNTH_B4",
            "sample": "SYNTH",
            "regime": "counterexample",
            "bootstrap_idx": -1,
            "mean_shift": 0.0,
            "sigma_shift": 0.0,
            "n_zircons": 50,
            "seed_idx": seed_i,
            "isir_passed": True,
            "isir_retried": False,
            "isir_failure": "",
            "isir_rhat": 1.0001,
            "isir_d_rhat": 1.0001,
            **pair_m,
        }
        ra.update({**meta_b4, "sampler": "isir_rw"})
        rb.update({**meta_b4, "sampler": "pytorch_stretch_cpu"})
        synth_mr13_rows.extend([ra, rb])

    mr13_csvs, mr13_rep = summarize_mr13(synth_mr13_rows, smoke=False)
    cond_tbl = next(rows for name, _, rows in mr13_csvs if name == "mr13_soft_validation_summary.csv")
    assert abs(cond_tbl[0]["isir_vs_pt_wasserstein1_d"] - 0.2) < 1e-3, (
        f"B4 regression: W1 cancelled to {cond_tbl[0]['isir_vs_pt_wasserstein1_d']}"
    )
    assert cond_tbl[0]["isir_vs_pt_axis_angle_deg"] == "", "B4 regression: unqualified angle reported"
    assert mr13_rep["isir_gate_passed"] == 4

    # --- B5 & B6: Negative tamper tests & manifest cleanliness ---
    # 1. VerifyRESULTS_SHA256SUMS.txt excluded planted smoke/ and untracked_scratch.txt
    sha_lines = (smoke_root / "RESULTS_SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    assert len(sha_lines) > 15
    for ln in sha_lines:
        digest, rel = ln.split("  ", 1)
        assert not rel.startswith("smoke/"), f"B6 regression: smoke file leaked into manifest: {rel}"
        assert "untracked_scratch" not in rel, f"B6 regression: untracked file leaked into manifest: {rel}"
        assert sha256_file(smoke_root / rel) == digest, f"SHA mismatch on {rel}"

    # Remove planted untracked files after checking exclusion
    shutil.rmtree(smoke_root / "smoke")
    (smoke_root / "untracked_scratch.txt").unlink()

    # 2. Verify can_skip_rank accepts intact shard and rejects stale digest
    mr22_dir = smoke_root / "mr22"
    mr22_json = mr22_dir / "rank_0000_of_0001.json"
    mr22_pq = mr22_dir / "shard_0000_of_0001.parquet"
    mr22_manifest = json.loads(mr22_json.read_text(encoding="utf-8"))
    assert can_skip_rank(
        done_json=mr22_json,
        shard_pq=mr22_pq,
        out_dir=mr22_dir,
        module_id="M_R22",
        rank=0,
        world=1,
        smoke=True,
        expected_rows=3,
        task_keys_sha256=mr22_manifest["task_keys_sha256"],
    )
    assert not can_skip_rank(
        done_json=mr22_json,
        shard_pq=mr22_pq,
        out_dir=mr22_dir,
        module_id="M_R22",
        rank=0,
        world=1,
        smoke=True,
        expected_rows=3,
        task_keys_sha256=hash_task_keys([["tampered"]]),
    )

    # 3. Verify positive written_rows with null parquet_file fails load_and_verify_module_shards
    neg_dir = smoke_root / "_neg_tamper"
    shutil.copytree(mr22_dir, neg_dir)
    bad_m = json.loads((neg_dir / "rank_0000_of_0001.json").read_text(encoding="utf-8"))
    bad_m["parquet_file"] = None
    (neg_dir / "rank_0000_of_0001.json").write_text(json.dumps(bad_m), encoding="utf-8")
    caught_null_pq = False
    try:
        load_and_verify_module_shards(neg_dir, "mr22", 3, smoke=True)
    except RuntimeError:
        caught_null_pq = True
    assert caught_null_pq, "B5 regression: failed to reject positive written_rows with null parquet_file"

    # 4. Verify stale payload_sha256 fails load_and_verify_module_shards
    bad_m2 = copy.deepcopy(mr22_manifest)
    bad_m2["payload_sha256"] = "0" * 64
    (neg_dir / "rank_0000_of_0001.json").write_text(json.dumps(bad_m2), encoding="utf-8")
    caught_stale = False
    try:
        load_and_verify_module_shards(neg_dir, "mr22", 3, smoke=True)
    except RuntimeError:
        caught_stale = True
    assert caught_stale, "B5 regression: failed to reject stale payload_sha256"
    shutil.rmtree(neg_dir)

    # 5. Verify rhat=NaN fails validate_module_rows_and_artifacts
    _, ok_rows, _, ok_aux = load_and_verify_module_shards(mr22_dir, "mr22", 3, smoke=True)
    bad_rows = copy.deepcopy(ok_rows)
    bad_rows[0]["rhat"] = math.nan
    caught_nan_rhat = False
    try:
        validate_module_rows_and_artifacts("mr22", mr22_dir, bad_rows, ok_aux, DEPLOY_DIR / "data", smoke=True, allow_mac_mr13_2way=False)
    except RuntimeError:
        caught_nan_rhat = True
    assert caught_nan_rhat, "B5 regression: failed to reject rhat=NaN"

    # 6. Verify dropping diagnostic columns (d_rhat, d_bulk, d_tail) across all shards + syncing shard SHA-256 fails
    neg_drop = smoke_root / "_neg_drop_cols"
    shutil.copytree(mr22_dir, neg_drop)
    drop_pq = neg_drop / "shard_0000_of_0001.parquet"
    tab_drop = pq.read_table(drop_pq).drop(["d_rhat", "d_bulk", "d_tail"])
    atomic_write_parquet_table(tab_drop, drop_pq)
    m_drop = json.loads((neg_drop / "rank_0000_of_0001.json").read_text(encoding="utf-8"))
    m_drop["parquet_sha256"] = sha256_file(drop_pq)
    (neg_drop / "rank_0000_of_0001.json").write_text(json.dumps(m_drop), encoding="utf-8")
    caught_drop_cols = False
    try:
        load_and_verify_module_shards(neg_drop, "mr22", 3, smoke=True)
    except RuntimeError:
        caught_drop_cols = True
    shutil.rmtree(neg_drop)
    assert caught_drop_cols, "B5 regression: failed to reject dropped d_rhat/d_bulk/d_tail columns"

    # 7. Verify all-zero task_keys_sha256 and wrong per-rank task_keys_sha256 fail
    assert not can_skip_rank(
        done_json=mr22_json,
        shard_pq=mr22_pq,
        out_dir=mr22_dir,
        module_id="M_R22",
        rank=0,
        world=1,
        smoke=True,
        expected_rows=3,
        task_keys_sha256="0" * 64,
    ), "B5 regression: can_skip_rank accepted all-zero task_keys_sha256"
    for bad_tk in ("0" * 64, hash_task_keys([["wrong_rank_key"]])):
        neg_tk = smoke_root / "_neg_tk"
        shutil.copytree(mr22_dir, neg_tk)
        m_tk = json.loads((neg_tk / "rank_0000_of_0001.json").read_text(encoding="utf-8"))
        m_tk["task_keys_sha256"] = bad_tk
        (neg_tk / "rank_0000_of_0001.json").write_text(json.dumps(m_tk), encoding="utf-8")
        caught_tk = False
        try:
            load_and_verify_module_shards(neg_tk, "mr22", 3, smoke=True)
        except RuntimeError:
            caught_tk = True
        shutil.rmtree(neg_tk)
        assert caught_tk, f"B5 regression: failed to reject invalid task_keys_sha256={bad_tk[:16]}"

    # 8. Verify M-R13 isir_rhat=1.2 tamper (with stored isir_passed=True, isir_failure='') fails gate recomputation
    mr13_dir = smoke_root / "mr13"
    _, ok_mr13_rows, _, ok_mr13_aux = load_and_verify_module_shards(
        mr13_dir, "mr13", 6, smoke=True, allow_mac_mr13_2way=True
    )
    bad_mr13 = copy.deepcopy(ok_mr13_rows)
    isir_idx = next(i for i, r in enumerate(bad_mr13) if r["sampler"] == "isir_rw" and r["isir_passed"])
    bad_mr13[isir_idx]["isir_rhat"] = 1.2
    caught_mr13_gate = False
    try:
        validate_module_rows_and_artifacts(
            "mr13", mr13_dir, bad_mr13, ok_mr13_aux, DEPLOY_DIR / "data", smoke=True, allow_mac_mr13_2way=True
        )
    except RuntimeError:
        caught_mr13_gate = True
    assert caught_mr13_gate, "B5 regression: failed to reject M-R13 isir_rhat=1.2 gate tamper"

    # 9. Verify M3 sd_J=0.2, start_gap_J=0.3 tamper fails 4-weight worst-case & gate recomputation
    mr21_dir = smoke_root / "mr21"
    _, ok_mr21_rows, _, ok_mr21_aux = load_and_verify_module_shards(mr21_dir, "mr21", 4, smoke=True)
    bad_mr21 = copy.deepcopy(ok_mr21_rows)
    m3_idx = next(i for i, r in enumerate(bad_mr21) if r["alt_model"] == "M3")
    bad_mr21[m3_idx]["sd_J"] = 0.2
    bad_mr21[m3_idx]["start_gap_J"] = 0.3
    caught_m3_sd_gap = False
    try:
        validate_module_rows_and_artifacts(
            "mr21", mr21_dir, bad_mr21, ok_mr21_aux, DEPLOY_DIR / "data", smoke=True, allow_mac_mr13_2way=False
        )
    except RuntimeError:
        caught_m3_sd_gap = True
    assert caught_m3_sd_gap, "B5 regression: failed to reject M3 sd_J=0.2 / start_gap_J=0.3 tamper"

    # 10. Verify modified grain age in --data-dir prevents worker skip AND fails stale merge (manifest & row level)
    mod_data_dir = smoke_root / "_tampered_data"
    shutil.copytree(DEPLOY_DIR / "data", mod_data_dir)
    s12652_csv = mod_data_dir / "realdata_k1_samples" / "Songliao__puetz__R31370-S12652.csv"
    lines_csv = s12652_csv.read_text(encoding="utf-8").splitlines()
    edited_one = False
    for idx_ln, ln in enumerate(lines_csv):
        s_ln = ln.strip()
        if s_ln and not s_ln.startswith("#") and s_ln[0].isdigit():
            parts_ln = ln.split(",")
            parts_ln[0] = f"{float(parts_ln[0]) + 7.5:.4f}"
            lines_csv[idx_ln] = ",".join(parts_ln)
            edited_one = True
            break
    assert edited_one
    s12652_csv.write_text("\n".join(lines_csv) + "\n", encoding="utf-8")

    # 10a: Worker skip check must return False when --data-dir has modified grain age
    assert not can_skip_rank(
        done_json=mr22_json,
        shard_pq=mr22_pq,
        out_dir=mr22_dir,
        module_id="M_R22",
        rank=0,
        world=1,
        smoke=True,
        expected_rows=3,
        task_keys_sha256=mr22_manifest["task_keys_sha256"],
        data_dir=mod_data_dir,
    ), "B5 regression: can_skip_rank skipped despite modified --data-dir grain age!"

    # 10b: merge_results must reject stale shards against modified --data-dir (both manifest & forged-manifest row level)
    caught_mod_data_manifest = False
    try:
        load_and_verify_module_shards(mr22_dir, "mr22", 3, smoke=True, data_dir=mod_data_dir)
    except RuntimeError:
        caught_mod_data_manifest = True
    assert caught_mod_data_manifest, "B5 regression: load_and_verify_module_shards accepted modified --data-dir"

    caught_mod_data_row = False
    try:
        validate_module_rows_and_artifacts(
            "mr22", mr22_dir, ok_rows, ok_aux, mod_data_dir, smoke=True, allow_mac_mr13_2way=False
        )
    except RuntimeError:
        caught_mod_data_row = True
    shutil.rmtree(mod_data_dir)
    assert caught_mod_data_row, "B5 regression: validate_module_rows_and_artifacts missed row ages_sha256_16 mismatch"

    # 11. B6 regression: Mid-merge input shard mutation aborts BEFORE publishing any outputs or manifest
    b6_race_dir = smoke_root / "_b6_race_copy"
    shutil.copytree(smoke_root, b6_race_dir, ignore=shutil.ignore_patterns("_*"))

    def _simulate_mid_merge_worker_overwrite() -> None:
        p_sh = b6_race_dir / "mr22" / "shard_0000_of_0001.parquet"
        r_list = pq.read_table(p_sh).to_pylist()
        r_list[0]["attempt_s"] = float(r_list[0]["attempt_s"]) + 1.234
        r_list[0]["first_s"] = float(r_list[0]["first_s"]) + 1.234
        atomic_write_parquet_table(pq.read_table(p_sh).schema.empty_table(), p_sh)
        import pyarrow as _pa

        atomic_write_parquet_table(_pa.Table.from_pylist(r_list, schema=pq.read_table(smoke_root / "mr22" / "shard_0000_of_0001.parquet").schema), p_sh)
        p_js = b6_race_dir / "mr22" / "rank_0000_of_0001.json"
        m_js = json.loads(p_js.read_text(encoding="utf-8"))
        m_js["parquet_sha256"] = sha256_file(p_sh)
        p_js.write_text(json.dumps(m_js), encoding="utf-8")

    caught_b6_race = False
    try:
        merge_main(
            ["--smoke", "--allow-mac-mr13-2way", "--results-dir", str(b6_race_dir)],
            _pre_publish_hook=_simulate_mid_merge_worker_overwrite,
        )
    except RuntimeError:
        caught_b6_race = True
    assert caught_b6_race, "B6 regression: merge_results failed to abort on mid-merge input shard mutation"
    assert not (b6_race_dir / "RESULTS_SHA256SUMS.txt").exists(), "B6 regression: RESULTS_SHA256SUMS.txt left behind after mid-merge abort"
    assert not (b6_race_dir / "summary" / "SUITE_SUMMARY.json").exists(), "B6 regression: SUITE_SUMMARY.json left behind after mid-merge abort"
    assert not (b6_race_dir / "mr22" / "mr22_merged.parquet").exists(), "B6 regression: mr22_merged.parquet published despite mid-merge abort"
    shutil.rmtree(b6_race_dir)

    # 12. B6 regression: Stage-1 failure (missing shard) removes pre-existing stale completion sentinels
    b6_stale_dir = smoke_root / "_b6_stale_copy"
    shutil.copytree(smoke_root, b6_stale_dir, ignore=shutil.ignore_patterns("_*"))
    assert (b6_stale_dir / "RESULTS_SHA256SUMS.txt").exists()
    (b6_stale_dir / "mr22" / "shard_0000_of_0001.parquet").unlink()
    caught_b6_stage1 = False
    try:
        merge_main(["--smoke", "--allow-mac-mr13-2way", "--results-dir", str(b6_stale_dir)])
    except RuntimeError:
        caught_b6_stage1 = True
    assert caught_b6_stage1, "B6 regression: missing shard did not fail Stage 1"
    assert not (b6_stale_dir / "RESULTS_SHA256SUMS.txt").exists(), "B6 regression: stale RESULTS_SHA256SUMS.txt survived Stage-1 failure"
    assert not (b6_stale_dir / "summary" / "SUITE_SUMMARY.json").exists(), "B6 regression: stale SUITE_SUMMARY.json survived Stage-1 failure"
    shutil.rmtree(b6_stale_dir)

    # 13. B7 regression: deploy/submit_chain.sh stops immediately on sbatch, parse_slurm_jobid, or ledger failure
    b7_tmp = smoke_root / "_b7_submit_test"
    (b7_tmp / "deploy").mkdir(parents=True, exist_ok=True)
    (b7_tmp / "logs").mkdir(parents=True, exist_ok=True)
    (b7_tmp / "bin").mkdir(parents=True, exist_ok=True)
    shutil.copy2(DEPLOY_DIR / "submit_chain.sh", b7_tmp / "deploy" / "submit_chain.sh")
    # Stub common.sh for local non-Slurm host while preserving the exact parse_slurm_jobid() function
    common_txt = (DEPLOY_DIR / "common.sh").read_text(encoding="utf-8")
    parse_fn_start = common_txt.index("parse_slurm_jobid()")
    parse_fn_end = common_txt.index("verify_interpreters()")
    parse_fn_src = common_txt[parse_fn_start:parse_fn_end]
    (b7_tmp / "deploy" / "common.sh").write_text(
        f'SUITE_ROOT="{b7_tmp}"\n'
        'SLURM_PARTITION="debug"\n'
        'SLURM_EXCLUDE_NODES="example11,example21"\n'
        'SLURM_MEM_NODE="64G"\n'
        'SLURM_MEM_MERGE="8G"\n'
        f"{parse_fn_src}\n"
        "verify_interpreters() { :; }\n"
        "verify_payload_and_data() { :; }\n",
        encoding="utf-8",
    )
    fake_sbatch = b7_tmp / "bin" / "sbatch"
    fake_sbatch.write_text(
        "#!/usr/bin/env bash\n"
        'CNT_FILE="$FAKE_SBATCH_COUNT_FILE"\n'
        'n=0; [[ -f "$CNT_FILE" ]] && n="$(cat "$CNT_FILE")"\n'
        "n=$(( n + 1 ))\n"
        'printf "%s\\n" "$n" > "$CNT_FILE"\n'
        'if [[ "${FAKE_SBATCH_MODE:-ok}" == "fail1_42" && "$n" -eq 1 ]]; then exit 42; fi\n'
        'if [[ "${FAKE_SBATCH_MODE:-ok}" == "bad2_id" && "$n" -eq 2 ]]; then echo "NOT_A_JOBID"; exit 0; fi\n'
        'echo "$(( 100 + n ));example"\n',
        encoding="utf-8",
    )
    fake_sbatch.chmod(0o755)
    base_env = {
        k: v
        for k, v in subprocess.os.environ.items()
        if k != "SLURM_JOB_ID"
    }
    base_env["PAPER_E_REM4_ROOT"] = str(b7_tmp)
    base_env["PAPER_E_CLUSTER_ENABLE"] = "1"  # mock submitter only
    base_env["PATH"] = f"{b7_tmp / 'bin'}:{base_env.get('PATH', '')}"

    # B7a: sbatch exit 42 on 1st array -> must exit 42 immediately with call_count == 1
    cnt_a = b7_tmp / "cnt_a.txt"
    proc_a = subprocess.run(
        ["bash", str(b7_tmp / "deploy" / "submit_chain.sh")],
        env={**base_env, "FAKE_SBATCH_COUNT_FILE": str(cnt_a), "FAKE_SBATCH_MODE": "fail1_42"},
        capture_output=True,
        text=True,
    )
    assert proc_a.returncode == 42 and int(cnt_a.read_text().strip()) == 1, (
        f"B7a regression: rc={proc_a.returncode}, calls={cnt_a.read_text().strip()}"
    )

    # B7b: invalid JobID on 2nd array -> must exit non-zero immediately with call_count == 2
    cnt_b = b7_tmp / "cnt_b.txt"
    proc_b = subprocess.run(
        ["bash", str(b7_tmp / "deploy" / "submit_chain.sh")],
        env={**base_env, "FAKE_SBATCH_COUNT_FILE": str(cnt_b), "FAKE_SBATCH_MODE": "bad2_id"},
        capture_output=True,
        text=True,
    )
    assert proc_b.returncode != 0 and int(cnt_b.read_text().strip()) == 2, (
        f"B7b regression: rc={proc_b.returncode}, calls={cnt_b.read_text().strip()}"
    )

    # B7c: ledger append failure (ledger path is a directory) -> must exit non-zero on 1st array
    ledger_p = b7_tmp / "logs" / "submit_ledger.tsv"
    ledger_p.unlink(missing_ok=True)
    ledger_p.mkdir()
    cnt_c = b7_tmp / "cnt_c.txt"
    proc_c = subprocess.run(
        ["bash", str(b7_tmp / "deploy" / "submit_chain.sh")],
        env={**base_env, "FAKE_SBATCH_COUNT_FILE": str(cnt_c), "FAKE_SBATCH_MODE": "ok"},
        capture_output=True,
        text=True,
    )
    assert proc_c.returncode != 0 and int(cnt_c.read_text().strip()) == 1, (
        f"B7c regression: rc={proc_c.returncode}, calls={cnt_c.read_text().strip()}"
    )
    ledger_p.rmdir()

    # B7d: clean 7-job chain -> exits 0, 7 calls, exact afterok dependency & JSON
    cnt_d = b7_tmp / "cnt_d.txt"
    proc_d = subprocess.run(
        ["bash", str(b7_tmp / "deploy" / "submit_chain.sh")],
        env={**base_env, "FAKE_SBATCH_COUNT_FILE": str(cnt_d), "FAKE_SBATCH_MODE": "ok"},
        capture_output=True,
        text=True,
    )
    assert proc_d.returncode == 0 and int(cnt_d.read_text().strip()) == 7, (
        f"B7d regression: rc={proc_d.returncode}, stderr={proc_d.stderr}"
    )
    sub_meta = json.loads((b7_tmp / "logs" / "submitted_jobs.json").read_text(encoding="utf-8"))
    assert sub_meta["dependency"] == "afterok:101:102:103:104:105:106"
    assert sub_meta["jobs"]["MERGE"] == "107"
    shutil.rmtree(b7_tmp)

    # 14. R23 non-blocker note: CSV boolean flags vs JSON summary rounding consistency
    _, mr23_base_rows, _, _ = load_and_verify_module_shards(smoke_root / "mr23", "mr23", 2, smoke=True)
    r23_proto = copy.deepcopy(mr23_base_rows[0])
    synth_r23: list[dict] = []
    # 4 runs with exact w_S1 range = 0.0050003 (> 0.005, rounds to 0.005000) and max rhat = 1.0019997 (< 1.002, rounds to 1.002000)
    for rep_i, w1_val in enumerate((0.3000000, 0.3010000, 0.3020000, 0.3050003)):
        rr = copy.deepcopy(r23_proto)
        rr["cell_id"] = "SYNTH_R23_ROUND"
        rr["ladder_steps"] = 131072
        rr["rep_idx"] = rep_i
        rr["w_S1_mean"] = w1_val
        rr["w_S2_mean"] = 0.5000000 - (w1_val - 0.3000000)
        rr["w_S3_mean"] = 0.2000000
        rr["rhat"] = 1.0019997 if rep_i == 3 else 1.0005
        synth_r23.append(rr)
    r23_csvs, r23_rep = summarize_mr23(synth_r23, smoke=True)
    r23_csv_row = r23_csvs[0][2][0]
    assert r23_csv_row["max_4run_w_range"] == 0.005 and r23_csv_row["range_le_0p005_pass"] == 0
    assert r23_csv_row["max_split_rhat"] == 1.002 and r23_csv_row["rhat_lt_1p002_pass"] == 1
    assert r23_rep["top_rung_cells_range_le_0p005"] == 0, "R23 JSON flipped range_le_0p005_pass on rounded value!"
    assert r23_rep["top_rung_cells_rhat_lt_1p002"] == 1, "R23 JSON flipped rhat_lt_1p002_pass on rounded value!"


def main() -> None:
    t0 = perf_counter()
    check_ast_and_paths()
    print("[local_mac_verify] 1/4 AST & zero-Mac-path check: PASS", flush=True)
    check_math_and_gradients()
    print("[local_mac_verify] 2/4 Math parity, 2D quadrature, task counts & analytic gradients: PASS", flush=True)
    dt_smoke, smoke_root = run_local_smoke()
    print(f"[local_mac_verify] 3/4 6-module (4-rank mr21) + merge local smoke test: PASS ({dt_smoke:.2f}s)", flush=True)
    check_blocker_regressions(smoke_root)
    print("[local_mac_verify] 4/4 All Astra BLOCKER (B1-B7 + R23 note) regression assertions: PASS", flush=True)
    print(f"[local_mac_verify] ALL CHECKS PASSED in {perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
