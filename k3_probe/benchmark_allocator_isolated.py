#!/usr/bin/env python3
"""Benchmark one MLX allocator-clear policy in an isolated process.

Run this program once per policy.  The JSON includes deterministic token,
route, and exact-logit digests so separate-process results can be checked for
losslessness without letting one policy mutate the other's allocator state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_expert_cache import run_full_token
from benchmark_multilayer import CACHE
from expert_cache import create_expert_cache
from generate_token import TOTAL_LAYERS, top_candidates
from k3_tokenizer import load_tokenizer
from resident_weights import ResidentWeightCache, install_residency_patches


BOS = 163584
GIB = 2**30


def array_digest(value: mx.array) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--num-tokens", type=int, default=8)
    parser.add_argument("--clear-cache-interval", type=int, choices=(0, 1), required=True)
    parser.add_argument("--max-resident-gib", type=float, default=62.0)
    parser.add_argument("--expert-cache", action="store_true")
    parser.add_argument("--expert-cache-gib", type=float, default=8.0)
    parser.add_argument("--materialize-attention-state", action="store_true")
    parser.add_argument("--parallel-expert-read-workers", type=int, default=0)
    parser.add_argument("--cache-layer-bundles", action="store_true")
    parser.add_argument("--diagnostics-lite", action="store_true")
    parser.add_argument("--coalesce-parallel-expert-reads", action="store_true")
    parser.add_argument("--cache-expert-read-plans", action="store_true")
    parser.add_argument("--overlap-static-moe", action="store_true")
    parser.add_argument(
        "--expert-cache-policy",
        choices=("lru", "heuristic", "layer_heuristic"),
        default="layer_heuristic",
    )
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    resident = ResidentWeightCache(
        max_resident_bytes=int(args.max_resident_gib * GIB),
        log=lambda *a: None,
    )
    install_residency_patches(resident)
    tokenizer = load_tokenizer(args.cache)
    # Materialize all resident weights and compile kernels before timed tokens.
    run_full_token(
        BOS, args.cache, TOTAL_LAYERS - 1, 16, None,
        clear_cache_interval=args.clear_cache_interval,
        materialize_attention_state=args.materialize_attention_state,
        parallel_expert_read_workers=args.parallel_expert_read_workers,
        cache_layer_bundles=args.cache_layer_bundles,
        intermediate_diagnostics=not args.diagnostics_lite,
        coalesce_parallel_expert_reads=args.coalesce_parallel_expert_reads,
        cache_expert_read_plans=args.cache_expert_read_plans,
        overlap_static_moe=args.overlap_static_moe,
    )
    # Resident model weights have priority.  Start the optional expert cache
    # only after warmup so it cannot consume the resident cache's safety
    # ceiling while the final layers are still loading.
    expert_cache = create_expert_cache(
        args.expert_cache,
        capacity_gib=args.expert_cache_gib,
        policy=args.expert_cache_policy,
        total_layers=TOTAL_LAYERS,
    )

    state: dict = {}
    token_id = BOS
    rows = []
    for step in range(args.num_tokens):
        result = run_full_token(
            token_id,
            args.cache,
            TOTAL_LAYERS - 1,
            16,
            expert_cache,
            state,
            clear_cache_interval=args.clear_cache_interval,
            materialize_attention_state=args.materialize_attention_state,
            parallel_expert_read_workers=args.parallel_expert_read_workers,
            cache_layer_bundles=args.cache_layer_bundles,
            intermediate_diagnostics=not args.diagnostics_lite,
            coalesce_parallel_expert_reads=args.coalesce_parallel_expert_reads,
            cache_expert_read_plans=args.cache_expert_read_plans,
            overlap_static_moe=args.overlap_static_moe,
        )
        next_token = top_candidates(result["logits"], tokenizer, 1)[0]["token_id"]
        row = {
            "step": step,
            "token_id": token_id,
            "next_token_id": next_token,
            "wall_time_ms": result["wall_time_ms"],
            "logits_sha256": array_digest(result["logits"]),
            "final_hidden_l2": result["final_hidden_l2"],
            "chosen_experts_by_layer": result["chosen_experts_by_layer"],
            "active_gib": mx.get_active_memory() / GIB,
            "cache_gib": mx.get_cache_memory() / GIB,
        }
        rows.append(row)
        print(
            f"step={step} token={token_id} next={next_token} "
            f"wall={result['wall_time_ms']:.0f}ms"
        )
        token_id = next_token

    times = [row["wall_time_ms"] for row in rows]
    result = {
        "status": "complete",
        "clear_cache_interval": args.clear_cache_interval,
        "num_tokens": args.num_tokens,
        "median_ms": statistics.median(times),
        "median_ms_excluding_first": statistics.median(times[1:]),
        "resident_gib": resident.stats["bytes_resident"] / GIB,
        "peak_gib": mx.get_peak_memory() / GIB,
        "expert_cache": expert_cache.summary() if expert_cache is not None else None,
        "materialize_attention_state": args.materialize_attention_state,
        "parallel_expert_read_workers": args.parallel_expert_read_workers,
        "cache_layer_bundles": args.cache_layer_bundles,
        "diagnostics_lite": args.diagnostics_lite,
        "coalesce_parallel_expert_reads": args.coalesce_parallel_expert_reads,
        "cache_expert_read_plans": args.cache_expert_read_plans,
        "overlap_static_moe": args.overlap_static_moe,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "clear_cache_interval": args.clear_cache_interval,
        "median_ms": result["median_ms"],
        "median_ms_excluding_first": result["median_ms_excluding_first"],
        "peak_gib": result["peak_gib"],
    }, indent=2))


if __name__ == "__main__":
    main()
