#!/usr/bin/env python3
"""Lossless recurrent A/B: per-layer versus end-of-token MLX cache clearing."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_expert_cache import run_full_token
from benchmark_multilayer import CACHE
from generate_token import TOTAL_LAYERS, top_candidates
from k3_tokenizer import load_tokenizer
from resident_weights import ResidentWeightCache, install_residency_patches


BOS = 163584
GIB = 2**30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--num-tokens", type=int, default=8)
    parser.add_argument("--max-resident-gib", type=float, default=62.0)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    resident = ResidentWeightCache(
        max_resident_bytes=int(args.max_resident_gib * GIB), log=lambda *a: None
    )
    install_residency_patches(resident)
    tokenizer = load_tokenizer(args.cache)
    run_full_token(BOS, args.cache, TOTAL_LAYERS - 1, 16, None)

    states = {1: {}, 0: {}}
    token_id = BOS
    rows = []
    for step in range(args.num_tokens):
        order = (1, 0) if step % 2 == 0 else (0, 1)
        results = {}
        for interval in order:
            results[interval] = run_full_token(
                token_id,
                args.cache,
                TOTAL_LAYERS - 1,
                16,
                None,
                states[interval],
                clear_cache_interval=interval,
            )

        base, retained = results[1], results[0]
        base_logits = np.asarray(base["logits"])
        retained_logits = np.asarray(retained["logits"])
        identical = (
            base["final_hidden_l2"] == retained["final_hidden_l2"]
            and base["chosen_experts_by_layer"] == retained["chosen_experts_by_layer"]
            and np.array_equal(base_logits, retained_logits)
        )
        if not identical:
            raise RuntimeError(f"allocator clear policy changed output at step {step}")
        next_token = top_candidates(base["logits"], tokenizer, 1)[0]["token_id"]
        rows.append(
            {
                "step": step,
                "order": list(order),
                "token_id": token_id,
                "next_token_id": next_token,
                "per_layer_clear_ms": base["wall_time_ms"],
                "end_only_clear_ms": retained["wall_time_ms"],
                "identical": True,
                "active_gib": mx.get_active_memory() / GIB,
                "cache_gib": mx.get_cache_memory() / GIB,
            }
        )
        print(
            f"step={step} order={order} per_layer={base['wall_time_ms']:.0f}ms "
            f"end_only={retained['wall_time_ms']:.0f}ms identical=True"
        )
        token_id = next_token

    base_median = statistics.median(r["per_layer_clear_ms"] for r in rows)
    retained_median = statistics.median(r["end_only_clear_ms"] for r in rows)
    result = {
        "status": "complete",
        "num_tokens": args.num_tokens,
        "all_identical": all(r["identical"] for r in rows),
        "per_layer_clear_median_ms": base_median,
        "end_only_clear_median_ms": retained_median,
        "speedup": base_median / retained_median,
        "saved_ms": base_median - retained_median,
        "resident_gib": resident.stats["bytes_resident"] / GIB,
        "peak_gib": mx.get_peak_memory() / GIB,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in (
        "per_layer_clear_median_ms", "end_only_clear_median_ms",
        "speedup", "saved_ms", "all_identical", "peak_gib"
    )}, indent=2))


if __name__ == "__main__":
    main()
