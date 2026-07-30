#!/usr/bin/env python3
"""Full-depth lossless A/B for per-layer versus end-of-token MLX cache clears."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx

import benchmark_token_window
from benchmark_multilayer import CACHE
from generate_token import TOTAL_LAYERS, apply_exit_path, top_candidates
from k3_tokenizer import load_tokenizer
from resident_weights import ResidentWeightCache, install_residency_patches


BOS = 163584
GIB = 2**30


def one_token(cache_dir: Path, tokenizer, clear_interval: int) -> dict:
    started = time.perf_counter()
    window = benchmark_token_window.run_window(
        BOS,
        cache_dir,
        TOTAL_LAYERS - 1,
        top_k=16,
        clear_cache_interval=clear_interval,
    )
    logits, _ = apply_exit_path(window["hidden"], window["block_residual"], cache_dir)
    mx.eval(logits)
    result = {
        "wall_ms": (time.perf_counter() - started) * 1000,
        "final_hidden_l2": window["records"][-1]["output_l2"],
        "top5": [c["token_id"] for c in top_candidates(logits, tokenizer, 5)],
        "experts": {
            r["layer"]: r["chosen_experts"]
            for r in window["records"]
            if r.get("chosen_experts")
        },
        "active_gib": mx.get_active_memory() / GIB,
        "cache_gib": mx.get_cache_memory() / GIB,
        "peak_gib": mx.get_peak_memory() / GIB,
    }
    # Both variants end from the same allocator state; only in-token clear
    # frequency differs.
    mx.clear_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--max-resident-gib", type=float, default=62.0)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    resident = ResidentWeightCache(
        max_resident_bytes=int(args.max_resident_gib * GIB), log=lambda *a: None
    )
    install_residency_patches(resident)
    tokenizer = load_tokenizer(args.cache)
    one_token(args.cache, tokenizer, 1)  # cold resident-weight load

    rows = []
    for pair in range(args.pairs):
        order = (1, 0) if pair % 2 == 0 else (0, 1)
        by_interval = {}
        for interval in order:
            by_interval[interval] = one_token(args.cache, tokenizer, interval)
        baseline = by_interval[1]
        retained = by_interval[0]
        identical = (
            baseline["final_hidden_l2"] == retained["final_hidden_l2"]
            and baseline["top5"] == retained["top5"]
            and baseline["experts"] == retained["experts"]
        )
        if not identical:
            raise RuntimeError(f"allocator-cache policy changed output in pair {pair}")
        rows.append(
            {
                "pair": pair,
                "order": list(order),
                "per_layer_clear": baseline,
                "end_only_clear": retained,
                "identical": True,
            }
        )
        print(
            f"pair={pair} per_layer={baseline['wall_ms']:.0f}ms "
            f"end_only={retained['wall_ms']:.0f}ms "
            f"cache_peak={retained['cache_gib']:.2f}GiB identical=True"
        )

    base_median = statistics.median(r["per_layer_clear"]["wall_ms"] for r in rows)
    retained_median = statistics.median(r["end_only_clear"]["wall_ms"] for r in rows)
    result = {
        "status": "complete",
        "per_layer_clear_median_ms": base_median,
        "end_only_clear_median_ms": retained_median,
        "speedup": base_median / retained_median,
        "saved_ms": base_median - retained_median,
        "all_identical": all(r["identical"] for r in rows),
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in (
        "per_layer_clear_median_ms", "end_only_clear_median_ms",
        "speedup", "saved_ms", "all_identical"
    )}, indent=2))


if __name__ == "__main__":
    main()
