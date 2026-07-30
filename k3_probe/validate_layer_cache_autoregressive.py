#!/usr/bin/env python3
"""Interleaved lossless validation of the layer-partitioned expert cache.

Runs cache-off and cache-on autoregressive streams with independent attention
state. Both streams consume the same token at each step; their logits, routes,
and hidden states must match exactly before the shared next token advances.
Execution order alternates each step to balance page-cache warmth.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_expert_cache import run_full_token
from benchmark_multilayer import CACHE
from expert_cache import create_expert_cache
from generate_token import TOTAL_LAYERS, top_candidates
from k3_tokenizer import load_tokenizer
from resident_weights import ResidentWeightCache, install_residency_patches


BOS_TOKEN_ID = 163584
GIB = 2**30


def comparable(result: dict, tokenizer) -> dict:
    return {
        "final_hidden_l2": result["final_hidden_l2"],
        "top5": [row["token_id"] for row in top_candidates(result["logits"], tokenizer, 5)],
        "experts": result["chosen_experts_by_layer"],
        "logits": np.asarray(result["logits"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--num-tokens", type=int, default=8)
    parser.add_argument("--cache-gib", type=float, default=7.52)
    parser.add_argument("--max-resident-gib", type=float, default=62.0)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    mx.set_default_device(mx.gpu)
    resident = ResidentWeightCache(
        max_resident_bytes=int(args.max_resident_gib * GIB), log=lambda *a: None
    )
    install_residency_patches(resident)
    tokenizer = load_tokenizer(args.cache)

    # One cold pass builds only the resident non-expert set. It is excluded
    # from both compared streams and timings.
    run_full_token(BOS_TOKEN_ID, args.cache, TOTAL_LAYERS - 1, 16, None)

    cache = create_expert_cache(
        True,
        capacity_gib=args.cache_gib,
        policy="layer_heuristic",
        log=lambda *a: None,
    )
    state_off: dict = {}
    state_on: dict = {}
    token_id = BOS_TOKEN_ID
    steps = []

    for step in range(args.num_tokens):
        order = ("off", "on") if step % 2 == 0 else ("on", "off")
        results = {}
        for variant in order:
            results[variant] = run_full_token(
                token_id,
                args.cache,
                TOTAL_LAYERS - 1,
                16,
                cache if variant == "on" else None,
                state_on if variant == "on" else state_off,
            )

        off_cmp = comparable(results["off"], tokenizer)
        on_cmp = comparable(results["on"], tokenizer)
        identical = (
            off_cmp["final_hidden_l2"] == on_cmp["final_hidden_l2"]
            and off_cmp["top5"] == on_cmp["top5"]
            and off_cmp["experts"] == on_cmp["experts"]
            and np.array_equal(off_cmp["logits"], on_cmp["logits"])
        )
        if not identical:
            raise RuntimeError(f"cache changed model output at step {step}")

        next_token_id = off_cmp["top5"][0]
        row = {
            "step": step,
            "token_id": token_id,
            "next_token_id": next_token_id,
            "order": list(order),
            "off_wall_ms": results["off"]["wall_time_ms"],
            "on_wall_ms": results["on"]["wall_time_ms"],
            "off_expert_read_ms": results["off"]["expert_read_ms_total"],
            "on_expert_read_ms": results["on"]["expert_read_ms_total"],
            "bit_identical": True,
        }
        steps.append(row)
        print(
            f"step={step} order={'/'.join(order)} off={row['off_wall_ms']:.0f}ms "
            f"on={row['on_wall_ms']:.0f}ms next={next_token_id} identical=True"
        )
        token_id = next_token_id

    # Step 0 fills an empty expert cache; steady-state comparison excludes it.
    steady = steps[1:] if len(steps) > 1 else steps
    off_median = statistics.median(row["off_wall_ms"] for row in steady)
    on_median = statistics.median(row["on_wall_ms"] for row in steady)
    result = {
        "status": "complete",
        "num_tokens": args.num_tokens,
        "cache_gib": args.cache_gib,
        "resident_gib": resident.stats["bytes_resident"] / GIB,
        "active_memory_gib": mx.get_active_memory() / GIB,
        "all_steps_bit_identical": all(row["bit_identical"] for row in steps),
        "steady_state_excludes_step0": True,
        "off_median_ms": off_median,
        "on_median_ms": on_median,
        "speedup": off_median / on_median,
        "saved_ms": off_median - on_median,
        "cache_summary": cache.summary(),
        "steps": steps,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in (
        "off_median_ms", "on_median_ms", "speedup", "saved_ms",
        "active_memory_gib", "all_steps_bit_identical"
    )}, indent=2))


if __name__ == "__main__":
    main()
