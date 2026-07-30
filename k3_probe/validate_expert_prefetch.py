#!/usr/bin/env python3
"""Validate cross-layer expert prefetching (expert_prefetch.py).

Four things this measures, in one process/session so all comparisons are
apples-to-apples (per task instructions: measure a fresh baseline in this
same session rather than comparing against numbers from a different day):

  1. OUTPUT EQUIVALENCE: full-depth (93-layer) forward pass on the SAME
     token, prefetch off vs on, must produce the identical final hidden
     state and top-5 tokens. This uses the PLAIN bf16 path (no resident-
     weight quantization) so any numerical difference is attributable only
     to prefetch, not confounded by resident_weights.py's 8-bit noise.
     Any mismatch here is treated as a bug, not a tradeoff.

  2. PREDICTION ACCURACY: for --prefetch-topk in (16, 24, 32), the fraction
     of each layer's real top-16 router selection that was already in the
     prefetched set (mean/min/max across all 92 MoE layers).

  3. ACHIEVED HIDING: with resident_weights.ResidentWeightCache installed
     (so non-expert weight reads do not dominate the timing, matching the
     regime token_breakdown_7s_2026-07-28.json measured), expert-read time
     and total wall time for a steady-state token, prefetch off vs on.

  4. WASTED WORK: bytes prefetched but never consumed by the real router,
     as a fraction of bytes prefetched, for each --prefetch-topk.

Writes benchmark_results/expert_prefetch_2026-07-28.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_multilayer import CACHE
from benchmark_token_window import BOS_TOKEN_ID, run_window
from expert_prefetch import ExpertPrefetcher
from generate_token import TOTAL_LAYERS, apply_exit_path, max_available_layer, top_candidates
from k3_tokenizer import load_tokenizer
from resident_weights import (
    DEFAULT_BITS,
    DEFAULT_GROUP_SIZE,
    ResidentWeightCache,
    install_residency_patches,
)


GIB = 2**30
TOP_N = 10


def run_full_pass(
    token_id: int,
    cache_dir: Path,
    top_k: int = 16,
    prefetcher: ExpertPrefetcher | None = None,
) -> dict:
    started = time.perf_counter()
    window = run_window(
        token_id, cache_dir, TOTAL_LAYERS - 1, top_k=top_k, prefetcher=prefetcher
    )
    logits, exit_info = apply_exit_path(
        window["hidden"], window["block_residual"], cache_dir
    )
    wall_ms = (time.perf_counter() - started) * 1000
    expert_load_ms_total = sum(
        record.get("expert_load_ms", 0.0) for record in window["records"]
    )
    return {
        "wall_time_ms": wall_ms,
        "expert_load_ms_total": expert_load_ms_total,
        "records": window["records"],
        "hidden": window["hidden"],
        "logits": logits,
        "exit_info": exit_info,
        "active_memory_gib": mx.get_active_memory() / GIB,
        "peak_memory_gib": mx.get_peak_memory() / GIB,
    }


def hidden_l2(hidden: mx.array) -> float:
    return float(np.linalg.norm(np.asarray(hidden).astype(np.float64)))


def relative_diff(reference: mx.array, compare: mx.array) -> float:
    reference_np = np.asarray(reference).astype(np.float64)
    compare_np = np.asarray(compare).astype(np.float64)
    denom = np.linalg.norm(reference_np)
    if denom == 0.0:
        return float("nan")
    return float(np.linalg.norm(compare_np - reference_np) / denom)


def top5_ids(logits: mx.array, tokenizer) -> list[int]:
    return [c["token_id"] for c in top_candidates(logits, tokenizer, 5)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--token-id", type=int, default=BOS_TOKEN_ID)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument(
        "--prefetch-topks", type=int, nargs="+", default=[16, 24, 32]
    )
    parser.add_argument("--max-resident-gib", type=float, default=70.0)
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("benchmark_results/expert_prefetch_2026-07-28.json"),
    )
    args = parser.parse_args()

    available = max_available_layer(args.cache)
    if available < TOTAL_LAYERS - 1:
        raise SystemExit(
            f"only layers 0-{available} are locally complete; full-depth "
            f"expert-prefetch validation needs all {TOTAL_LAYERS} layers"
        )

    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()
    tokenizer = load_tokenizer(args.cache)

    result: dict = {
        "note": __doc__,
        "token_id_seed": args.token_id,
        "prefetch_topks": args.prefetch_topks,
        "max_resident_gib_ceiling": args.max_resident_gib,
    }

    # -----------------------------------------------------------------
    # Part 1: OUTPUT EQUIVALENCE -- plain bf16, no resident-weight
    # quantization noise, so any drift is attributable to prefetch alone.
    # -----------------------------------------------------------------
    print("=== Part 1: output equivalence (plain bf16, prefetch off vs on) ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    equiv_started = time.perf_counter()
    baseline_plain = run_full_pass(args.token_id, args.cache, args.top_k, prefetcher=None)
    baseline_plain_top5 = top5_ids(baseline_plain["logits"], tokenizer)
    print(
        f"plain baseline: wall_ms={baseline_plain['wall_time_ms']:.1f} "
        f"hidden_l2={hidden_l2(baseline_plain['hidden']):.14f}"
    )
    mx.clear_cache()

    plain_prefetcher = ExpertPrefetcher(args.cache, topk=16)
    plain_prefetch = run_full_pass(
        args.token_id, args.cache, args.top_k, prefetcher=plain_prefetcher
    )
    plain_prefetch_top5 = top5_ids(plain_prefetch["logits"], tokenizer)
    plain_prefetch_summary = plain_prefetcher.summary()
    plain_prefetcher.shutdown()
    print(
        f"plain +prefetch(topk16): wall_ms={plain_prefetch['wall_time_ms']:.1f} "
        f"hidden_l2={hidden_l2(plain_prefetch['hidden']):.14f}"
    )
    mx.clear_cache()

    baseline_l2 = hidden_l2(baseline_plain["hidden"])
    prefetch_l2 = hidden_l2(plain_prefetch["hidden"])
    result["output_equivalence"] = {
        "scope": "plain bf16 path, no resident-weight quantization, full 93-layer depth",
        "token_id": args.token_id,
        "baseline_prefetch_off": {
            "final_hidden_l2": baseline_l2,
            "top5_token_ids": baseline_plain_top5,
            "wall_time_ms": baseline_plain["wall_time_ms"],
        },
        "prefetch_on_topk16": {
            "final_hidden_l2": prefetch_l2,
            "top5_token_ids": plain_prefetch_top5,
            "wall_time_ms": plain_prefetch["wall_time_ms"],
        },
        "final_hidden_l2_exact_match": baseline_l2 == prefetch_l2,
        "final_hidden_l2_relative_diff": relative_diff(
            baseline_plain["hidden"], plain_prefetch["hidden"]
        ),
        "top5_token_ids_match": baseline_plain_top5 == plain_prefetch_top5,
        "prefetch_summary": plain_prefetch_summary,
        "wall_time_ms_for_this_part": (time.perf_counter() - equiv_started) * 1000,
    }
    if baseline_l2 != prefetch_l2 or baseline_plain_top5 != plain_prefetch_top5:
        print(
            "!!! BLOCKING BUG: prefetch changed the computed output. "
            f"baseline_l2={baseline_l2!r} prefetch_l2={prefetch_l2!r} "
            f"baseline_top5={baseline_plain_top5} prefetch_top5={plain_prefetch_top5}"
        )
    else:
        print("output equivalence: PASS (bit-identical hidden state and top-5).")

    # -----------------------------------------------------------------
    # Parts 2-4: steady-state timing + prediction accuracy + waste, under
    # resident_weights.ResidentWeightCache (matching the regime
    # token_breakdown_7s_2026-07-28.json measured: non-expert weights
    # resident/quantized so expert reads dominate the remaining time).
    # -----------------------------------------------------------------
    print("\n=== Parts 2-4 setup: install resident-weight cache, warm it ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    resident_cache = ResidentWeightCache(
        group_size=DEFAULT_GROUP_SIZE,
        bits=DEFAULT_BITS,
        max_resident_bytes=int(args.max_resident_gib * GIB),
    )
    install_residency_patches(resident_cache)

    print("--- pass 0: cold warmup token (NOT a timed metric) ---")
    pass0 = run_full_pass(args.token_id, args.cache, args.top_k, prefetcher=None)
    pass0_top5 = top_candidates(pass0["logits"], tokenizer, TOP_N)
    steady_token_id = pass0_top5[0]["token_id"]
    print(
        f"pass0 wall_ms={pass0['wall_time_ms']:.1f} "
        f"resident_gib={resident_cache.stats['bytes_resident'] / GIB:.2f} "
        f"steady_state_token={steady_token_id} ({pass0_top5[0]['text']!r})"
    )
    result["pass0_warmup"] = {
        "token_id": args.token_id,
        "wall_time_ms": pass0["wall_time_ms"],
        "resident_bytes_gib": resident_cache.stats["bytes_resident"] / GIB,
        "steady_state_token_id": steady_token_id,
        "steady_state_token_text": pass0_top5[0]["text"],
    }
    mx.clear_cache()

    print(f"--- steady-state token {steady_token_id}: BASELINE (prefetch off) ---")
    steady_baseline = run_full_pass(
        steady_token_id, args.cache, args.top_k, prefetcher=None
    )
    steady_baseline_top5 = top5_ids(steady_baseline["logits"], tokenizer)
    print(
        f"baseline: wall_ms={steady_baseline['wall_time_ms']:.1f} "
        f"expert_load_ms_total={steady_baseline['expert_load_ms_total']:.1f}"
    )
    mx.clear_cache()

    runs_by_topk: dict[int, dict] = {}
    for topk in args.prefetch_topks:
        print(f"--- steady-state token {steady_token_id}: PREFETCH ON topk={topk} ---")
        prefetcher = ExpertPrefetcher(args.cache, topk=topk)
        run = run_full_pass(
            steady_token_id, args.cache, args.top_k, prefetcher=prefetcher
        )
        run_top5 = top5_ids(run["logits"], tokenizer)
        summary = prefetcher.summary()
        prefetcher.shutdown()
        print(
            f"topk={topk}: wall_ms={run['wall_time_ms']:.1f} "
            f"expert_load_ms_total={run['expert_load_ms_total']:.1f} "
            f"hit_rate_mean={summary['hit_rate_mean']} "
            f"wasted_fraction={summary['wasted_fraction']}"
        )
        runs_by_topk[topk] = {
            "wall_time_ms": run["wall_time_ms"],
            "expert_load_ms_total": run["expert_load_ms_total"],
            "final_hidden_l2": hidden_l2(run["hidden"]),
            "top5_token_ids": run_top5,
            "top5_matches_baseline": run_top5 == steady_baseline_top5,
            "final_hidden_l2_relative_diff_vs_baseline": relative_diff(
                steady_baseline["hidden"], run["hidden"]
            ),
            "prefetch_summary": summary,
        }
        mx.clear_cache()

    result["steady_state"] = {
        "steady_state_token_id": steady_token_id,
        "baseline_prefetch_off": {
            "wall_time_ms": steady_baseline["wall_time_ms"],
            "expert_load_ms_total": steady_baseline["expert_load_ms_total"],
            "final_hidden_l2": hidden_l2(steady_baseline["hidden"]),
            "top5_token_ids": steady_baseline_top5,
        },
        "prefetch_on_by_topk": runs_by_topk,
        "resident_cache_stats": {
            **resident_cache.stats,
            "bytes_resident_gib": resident_cache.stats["bytes_resident"] / GIB,
        },
    }

    accuracy_by_topk = {
        topk: {
            "hit_rate_mean": run["prefetch_summary"]["hit_rate_mean"],
            "hit_rate_min": run["prefetch_summary"]["hit_rate_min"],
            "hit_rate_max": run["prefetch_summary"]["hit_rate_max"],
            "layers_recorded": run["prefetch_summary"]["layers_recorded"],
        }
        for topk, run in runs_by_topk.items()
    }
    result["prediction_accuracy_by_topk"] = accuracy_by_topk

    waste_by_topk = {
        topk: {
            "bytes_prefetched_total": run["prefetch_summary"]["bytes_prefetched_total"],
            "bytes_used_total": run["prefetch_summary"]["bytes_used_total"],
            "bytes_wasted_total": run["prefetch_summary"]["bytes_wasted_total"],
            "wasted_fraction": run["prefetch_summary"]["wasted_fraction"],
        }
        for topk, run in runs_by_topk.items()
    }
    result["wasted_work_by_topk"] = waste_by_topk

    hiding_by_topk = {
        topk: {
            "expert_load_ms_total_baseline": steady_baseline["expert_load_ms_total"],
            "expert_load_ms_total_prefetch": run["expert_load_ms_total"],
            "wait_ms_total": run["prefetch_summary"]["wait_ms_total"],
            "wall_time_ms_baseline": steady_baseline["wall_time_ms"],
            "wall_time_ms_prefetch": run["wall_time_ms"],
            "wall_time_speedup": (
                steady_baseline["wall_time_ms"] / run["wall_time_ms"]
                if run["wall_time_ms"]
                else None
            ),
        }
        for topk, run in runs_by_topk.items()
    }
    result["achieved_hiding_by_topk"] = hiding_by_topk

    result["status"] = "complete"
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
