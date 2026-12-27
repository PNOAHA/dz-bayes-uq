#!/usr/bin/env python3
"""Module M-R11: Dirichlet(0.5) & Dirichlet(2) weight-prior sensitivity at central shape config.

Runs under Cluster Python #1 (NO pandas/torch/emcee).
Full Option 4 workload:
  - b = -1 (unresampled original, all 15 samples): alpha in {0.5, 1.0, 2.0} -> 45 fits
    (also archives thinned posterior particle traces in results/mr11/traces/)
  - b = 0..99 (100 paired bootstraps, all 15 samples): alpha in {0.5, 2.0} -> 3,000 fits
    (alpha = 1.0 paired against deploy/data/ref_central_1500.csv)
  - Total new fits = 3,045.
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
    atomic_write_npz,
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

MODULE_ID = "M_R11"
BASE_SEED = 20260609


def build_groups(sample_keys: list[str], smoke: bool) -> list[tuple[str, int, tuple[float, ...]]]:
    if smoke:
        return [
            ("R31370-S12652", -1, (0.5, 2.0)),
            ("05FW007", -1, (1.0,)),
        ]
    groups: list[tuple[str, int, tuple[float, ...]]] = []
    for s in sample_keys:
        groups.append((s, -1, (0.5, 1.0, 2.0)))
    for b in range(100):
        for s in sample_keys:
            groups.append((s, b, (0.5, 2.0)))
    return groups


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="M-R11 Dirichlet(alpha) central sensitivity")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--world-size", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    rank, world = resolve_rank_and_world(args.rank, args.world_size)
    out_dir = args.out_dir or (DEFAULT_RESULTS_DIR / ("smoke/mr11" if args.smoke else "mr11"))
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / "traces"

    samples = load_Cluster_Samples(args.data_dir)
    all_groups = build_groups(sorted(samples.keys()), smoke=args.smoke)
    my_groups = all_groups[rank::world]
    my_keys = [[s, int(b), round(float(a), 1)] for s, b, alphas in my_groups for a in alphas]
    task_keys_sha = hash_task_keys(my_keys)
    expected_rows = len(my_keys)
    expected_aux = [
        f"traces/{short_s}_bminus1_a{alpha:.1f}.npz"
        for short_s, b_idx, alphas in my_groups
        if b_idx == -1
        for alpha in alphas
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
        expected_rows=expected_rows,
        task_keys_sha256=task_keys_sha,
        data_dir=args.data_dir,
        expected_aux_relpaths=expected_aux,
        force=args.force,
    ):
        print(f"[{MODULE_ID}] rank {rank}/{world} verified complete ({expected_rows} rows)", flush=True)
        return

    steps_pair = (1024, 2048) if args.smoke else STEPS
    burn = 128 if args.smoke else BURN

    t_start = perf_counter()
    rows: list[dict] = []
    for short_s, b_idx, alphas in my_groups:
        full_name, raw_ages = samples[short_s]
        age = get_sample_ages((full_name, raw_ages), b_idx)
        age_fp = ages_fingerprint(age)

        t_bank = perf_counter()
        pool = None if args.smoke else build_warm_bank(age, alpha=1.0, indep_u12=False)
        bank_s = perf_counter() - t_bank

        for idx_a, alpha in enumerate(alphas):
            model = Standard8DModel(age, u=0.0, v=0.0, alpha=alpha)
            alpha_tag = f"a{alpha:.1f}"
            save_tr = b_idx == -1
            res = run_gated_fit(
                module_id=MODULE_ID,
                model=model,
                full_name=full_name,
                seed_key_tuple=(BASE_SEED, full_name, b_idx, alpha_tag, 0, 0),
                pos_coord=(0.0, 0.0),
                pool=pool,
                alt_start=False,
                steps_pair=steps_pair,
                burn=burn,
                save_trace=save_tr,
            )
            row, tr = res if save_tr else (res, None)
            row.update({
                "module": MODULE_ID,
                "data_kind": "original" if b_idx < 0 else "bootstrap",
                "bootstrap_idx": int(b_idx),
                "n_zircons": int(len(age)),
                "ages_sha256_16": age_fp,
                "alpha": float(alpha),
                "mean_shift": 0.0,
                "sigma_shift": 0.0,
                "base_seed": BASE_SEED,
                "bank_s": float(bank_s if idx_a == 0 else 0.0),
                "rank": rank,
                "world_size": world,
            })
            rows.append(row)

            if save_tr and tr is not None:
                # Thin retained trace to <= 4,096 posterior draws across 8 chains for compact storage
                kept = tr[:, burn:, :]
                thin_step = max(1, kept.shape[1] // 512)
                sub_x = kept[:, ::thin_step, :].reshape(-1, 8)
                w_p, mu_p, sig_p = model.decode(sub_x)
                trace_path = trace_dir / f"{short_s}_bminus1_{alpha_tag}.npz"
                atomic_write_npz(
                    trace_path,
                    w=w_p.astype(np.float64),
                    mu=mu_p.astype(np.float64),
                    sig=sig_p.astype(np.float64),
                    ages=age.astype(np.float64),
                )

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
        aux_relpaths=expected_aux,
    )
    print(f"[{MODULE_ID}] rank {rank}/{world} done: {len(rows)} fits in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
