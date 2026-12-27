#!/usr/bin/env python3
"""Module M-R23: Targeted extra-long independent run ladder on R31370-S12652 & high-risk cells.

Runs under Cluster Python #1 (NO pandas/torch/emcee).
Reads exact target list directly from `deploy/data/r23_target_cells.json`:
  - 18 target cells covering BOTH Carbon's ladder (R31370-S12652 original b=-1, central b=0, b=13,
    plus original controls 05FW007, SL0929, R31354-S12518) AND Astra's R2.3 diagnostic cells
    (all 9 unmet cells of R31370-S12652 including b=93 (-0.04,-0.08) with R-hat=1.0081 & range=0.1023,
    central bimodal b=83, sole central unmet SL0929 b=17, and unimodal control 100821-3).
  - 3 independent step budgets: 4,352 -> 33,024 -> 131,072 steps (8 chains x 12 fresh proposals/step,
    run completely independently from scratch — NOT prefix-sliced — with dispersed alt=True starts
    and ridge-augmented proposals).
  - 4 independent base seeds: 20261226, 20261227, 20261228, 20261229.
  - Total independent runs = 18 x 3 x 4 = 216.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from core_sampler import (
    BURN,
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    Standard8DModel,
    ages_fingerprint,
    atomic_write_parquet,
    build_warm_bank,
    can_skip_rank,
    gate_v2,
    get_sample_ages,
    hash_task_keys,
    load_Cluster_Samples,
    max_rss_bytes,
    resolve_rank_and_world,
    run_attempt_general,
    suite_metadata,
    write_rank_manifest,
)

MODULE_ID = "M_R23"


def load_r23_spec(data_dir: Path) -> dict:
    p = data_dir / "r23_target_cells.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def build_tasks(spec: dict, smoke: bool) -> list[tuple[dict, int, int, int]]:
    targets = spec["targets"]
    if smoke:
        # Smoke: #1 unmet cell of R31370-S12652 (b=93, R-hat=1.0081, range=0.1023) + original S12652
        unmet_top = next(t for t in targets if t["category"] == "s12652_unmet_9")
        orig_s = next(t for t in targets if t["cell_id"] == "S12652_orig_c00")
        return [
            (unmet_top, 1024, 20261226, 0),
            (orig_s, 2048, 20261227, 1),
        ]

    # Order tasks with largest step budget (131,072) first so round-robin across 96 ranks
    # assigns at most ONE 131,072-step run per CPU core!
    ladder_desc = sorted((int(s) for s in spec["step_ladder"]), reverse=True)
    seeds = [int(sd) for sd in spec["independent_base_seeds"]]
    tasks: list[tuple[dict, int, int, int]] = []
    for n_steps in ladder_desc:
        for rep_idx, base_seed in enumerate(seeds):
            for tgt in targets:
                tasks.append((tgt, n_steps, base_seed, rep_idx))
    return tasks


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="M-R23 targeted extra-long independent run ladder")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--world-size", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    rank, world = resolve_rank_and_world(args.rank, args.world_size)
    out_dir = args.out_dir or (DEFAULT_RESULTS_DIR / ("smoke/mr23" if args.smoke else "mr23"))
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = load_r23_spec(args.data_dir)
    samples = load_Cluster_Samples(args.data_dir)
    all_tasks = build_tasks(spec, smoke=args.smoke)
    my_tasks = all_tasks[rank::world]
    my_keys = [[str(tgt["cell_id"]), int(n_steps), int(base_seed)] for tgt, n_steps, base_seed, _ in my_tasks]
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

    burn = 128 if args.smoke else BURN
    pool_cache: dict[tuple[str, int], list] = {}

    t_start = perf_counter()
    rows: list[dict] = []

    for tgt, n_steps, base_seed, rep_idx in my_tasks:
        short_s = str(tgt["sample"])
        b_idx = int(tgt["bootstrap_idx"])
        i_g = int(tgt["i_grid"])
        j_g = int(tgt["j_grid"])
        u_val = float(tgt["mean_shift"])
        v_val = float(tgt["sigma_shift"])

        full_name, raw_ages = samples[short_s]
        age = get_sample_ages((full_name, raw_ages), b_idx)
        age_fp = ages_fingerprint(age)

        bank_s = 0.0
        pool = None
        if not args.smoke:
            pkey = (short_s, b_idx)
            if pkey not in pool_cache:
                tb = perf_counter()
                pool_cache[pkey] = build_warm_bank(age, alpha=1.0, indep_u12=False)
                bank_s = perf_counter() - tb
            pool = pool_cache[pkey]

        model = Standard8DModel(age, u=u_val, v=v_val, alpha=1.0)
        d = run_attempt_general(
            module_id=MODULE_ID,
            model=model,
            full_name=full_name,
            seed_key_tuple=(base_seed, tgt["cell_id"], full_name, b_idx, i_g, j_g, n_steps),
            pos_coord=(float(i_g), float(j_g)),
            pool=pool,
            alt_start=True,
            attempt_idx=0,
            steps_override=n_steps,
            burn=burn,
            force_retry_proposal=not args.smoke,
            save_trace=False,
        )
        fail_reason = gate_v2(d)
        prod_ref = tgt.get("prod_reference") or {}

        psq_w1 = prod_ref.get("psq_w_S1")
        psq_w2 = prod_ref.get("psq_w_S2")
        psq_w3 = prod_ref.get("psq_w_S3")
        psq_err = math.nan
        if psq_w1 is not None and psq_w2 is not None and psq_w3 is not None:
            psq_err = max(
                abs(float(d["w_S1_mean"]) - float(psq_w1)),
                abs(float(d["w_S2_mean"]) - float(psq_w2)),
                abs(float(d["w_S3_mean"]) - float(psq_w3)),
            )

        prod_err = math.nan
        if "prod_w_S1_mean" in prod_ref:
            prod_err = max(
                abs(float(d["w_S1_mean"]) - float(prod_ref["prod_w_S1_mean"])),
                abs(float(d["w_S2_mean"]) - float(prod_ref["prod_w_S2_mean"])),
                abs(float(d["w_S3_mean"]) - float(prod_ref["prod_w_S3_mean"])),
            )

        d.update({
            "module": MODULE_ID,
            "cell_id": str(tgt["cell_id"]),
            "category": str(tgt["category"]),
            "sample": short_s,
            "sample_name": full_name,
            "data_kind": str(tgt["data_kind"]),
            "bootstrap_idx": b_idx,
            "n_zircons": int(len(age)),
            "ages_sha256_16": age_fp,
            "i_grid": i_g,
            "j_grid": j_g,
            "mean_shift": u_val,
            "sigma_shift": v_val,
            "ladder_steps": int(n_steps),
            "rep_idx": int(rep_idx),
            "base_seed": int(base_seed),
            "passed": not bool(fail_reason),
            "failure": fail_reason,
            "bank_s": float(bank_s),
            "prod_prev_passed": bool(prod_ref["prod_passed"]) if "prod_passed" in prod_ref else True,
            "prod_prev_failure": str(prod_ref.get("prod_failure", "")),
            "prod_prev_rhat": float(prod_ref.get("prod_rhat", math.nan)),
            "prod_prev_seed_range": float(prod_ref.get("prod_seed_range", math.nan)),
            "max_abs_diff_vs_prod": float(prod_err),
            "max_abs_diff_vs_psq": float(psq_err),
            "peak_rss_bytes": max_rss_bytes(),
            "rank": rank,
            "world_size": world,
        })
        rows.append(d)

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
    print(f"[{MODULE_ID}] rank {rank}/{world} done: {len(rows)} runs in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
