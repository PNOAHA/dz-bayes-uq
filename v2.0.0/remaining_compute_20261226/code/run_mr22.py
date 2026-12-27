#!/usr/bin/env python3
"""Module M-R22: Full 5x5 independent arc (S1) & basement (S2) peak-shift grid (Option 4).

Runs under Cluster Python #1 (NO pandas/torch/emcee).
Full Option 4 workload:
  - 5x5 independent grid: u1 in {-0.10, -0.05, 0.00, +0.05, +0.10}
                        x u2 in {-0.10, -0.05, 0.00, +0.05, +0.10}
    with u3 = 0.0 (mu_c,3 = 1900 Ma fixed), v = 0.0, Dirichlet(1,1,1).
  - Covers narrowest inward shift (+0.10, -0.10) -> (143, 252) Ma [109 Ma spacing]
    through widest outward shift (-0.10, +0.10) -> (117, 308) Ma [191 Ma spacing].
  - Across all 15 samples:
    * b = -1 (unresampled original): all 25 grid cells -> 15 x 25 = 375 fits
    * b = 0..99 (100 paired bootstraps): 24 non-central grid cells -> 15 x 100 x 24 = 36,000 fits
      (central cell (0.0, 0.0) for b = 0..99 paired directly from deploy/data/ref_central_1500.csv)
  - Total new fits = 36,375 (36,360 non-central + 15 central b=-1).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from core_sampler import (
    BURN,
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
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
    suite_metadata,
    write_rank_manifest,
)

MODULE_ID = "M_R22"
BASE_SEED = 20260609
GRID_5 = (-0.10, -0.05, 0.00, 0.05, 0.10)


def build_groups(sample_keys: list[str], smoke: bool) -> list[tuple[str, int, list[tuple[float, float]]]]:
    if smoke:
        return [
            ("R31370-S12652", -1, [(0.10, -0.10), (-0.10, 0.10)]),
            ("05FW007", 0, [(0.10, -0.10)]),
        ]
    all_25 = [(u1, u2) for u1 in GRID_5 for u2 in GRID_5]
    non_cen_24 = [(u1, u2) for u1, u2 in all_25 if not (u1 == 0.0 and u2 == 0.0)]
    groups: list[tuple[str, int, list[tuple[float, float]]]] = []
    for s in sample_keys:
        groups.append((s, -1, all_25))
    for b in range(100):
        for s in sample_keys:
            groups.append((s, b, non_cen_24))
    return groups


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="M-R22 5x5 independent S1/S2 peak-shift grid")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--world-size", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    rank, world = resolve_rank_and_world(args.rank, args.world_size)
    out_dir = args.out_dir or (DEFAULT_RESULTS_DIR / ("smoke/mr22" if args.smoke else "mr22"))
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_Cluster_Samples(args.data_dir)
    all_groups = build_groups(sorted(samples.keys()), smoke=args.smoke)
    my_groups = all_groups[rank::world]
    my_keys = [[s, int(b), round(float(u1), 2), round(float(u2), 2)] for s, b, cells in my_groups for u1, u2 in cells]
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

    steps_pair = (1024, 2048) if args.smoke else STEPS
    burn = 128 if args.smoke else BURN

    t_start = perf_counter()
    rows: list[dict] = []
    for short_s, b_idx, cells in my_groups:
        full_name, raw_ages = samples[short_s]
        age = get_sample_ages((full_name, raw_ages), b_idx)
        age_fp = ages_fingerprint(age)

        t_bank = perf_counter()
        pool = None if args.smoke else build_warm_bank(age, alpha=1.0, indep_u12=True)
        bank_s = perf_counter() - t_bank

        for idx_c, (u1, u2) in enumerate(cells):
            i1 = int(round(u1 * 100))
            i2 = int(round(u2 * 100))
            u_vec = np.array([u1, u2, 0.0], dtype=np.float64)
            model = Standard8DModel(age, u=u_vec, v=0.0, alpha=1.0)
            row = run_gated_fit(
                module_id=MODULE_ID,
                model=model,
                full_name=full_name,
                seed_key_tuple=(BASE_SEED, full_name, b_idx, i1, i2),
                pos_coord=(u1 * 50.0, u2 * 50.0),
                pool=pool,
                alt_start=False,
                steps_pair=steps_pair,
                burn=burn,
                save_trace=False,
            )
            mu1_c = 130.0 * (1.0 + u1)
            mu2_c = 280.0 * (1.0 + u2)
            row.update({
                "module": MODULE_ID,
                "data_kind": "original" if b_idx < 0 else "bootstrap",
                "bootstrap_idx": int(b_idx),
                "n_zircons": int(len(age)),
                "ages_sha256_16": age_fp,
                "u1_shift": float(u1),
                "u2_shift": float(u2),
                "u3_shift": 0.0,
                "sigma_shift": 0.0,
                "prior_mu1_center_Ma": float(mu1_c),
                "prior_mu2_center_Ma": float(mu2_c),
                "prior_gap_S2_minus_S1_Ma": float(mu2_c - mu1_c),
                "posterior_gap_S2_minus_S1_Ma": float(row["mu_S2_mean"] - row["mu_S1_mean"]),
                "base_seed": BASE_SEED,
                "bank_s": float(bank_s if idx_c == 0 else 0.0),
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
        expected_rows=expected_rows,
        written_rows=len(rows),
        task_keys_sha256=task_keys_sha,
        elapsed_s=elapsed,
        data_dir=args.data_dir,
    )
    print(f"[{MODULE_ID}] rank {rank}/{world} done: {len(rows)} fits in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
