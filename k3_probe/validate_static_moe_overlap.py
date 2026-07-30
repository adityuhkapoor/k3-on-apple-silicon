#!/usr/bin/env python3
"""Full-depth exact A/B for overlapping static MoE compute with expert reads."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_expert_cache import run_full_token
from benchmark_multilayer import CACHE
from generate_token import TOTAL_LAYERS
from resident_weights import ResidentWeightCache, install_residency_patches

BOS = 163584
GIB = 2**30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--max-resident-gib", type=float, default=62.0)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    resident = ResidentWeightCache(
        max_resident_bytes=int(args.max_resident_gib * GIB), log=lambda *a: None
    )
    install_residency_patches(resident)
    run_full_token(BOS, args.cache, TOTAL_LAYERS - 1, 16, None)
    rows = []
    for pair in range(args.pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        runs = {
            overlap: run_full_token(
                BOS, args.cache, TOTAL_LAYERS - 1, 16, None,
                overlap_static_moe=overlap,
            )
            for overlap in order
        }
        sequential, overlap = runs[False], runs[True]
        identical = (
            np.array_equal(np.asarray(sequential["logits"]), np.asarray(overlap["logits"]))
            and sequential["final_hidden_l2"] == overlap["final_hidden_l2"]
            and sequential["chosen_experts_by_layer"] == overlap["chosen_experts_by_layer"]
        )
        if not identical:
            raise RuntimeError(f"static MoE overlap changed output in pair {pair}")
        rows.append({
            "pair": pair,
            "sequential_ms": sequential["wall_time_ms"],
            "overlap_ms": overlap["wall_time_ms"],
            "active_gib": mx.get_active_memory() / GIB,
            "peak_gib": mx.get_peak_memory() / GIB,
            "identical": True,
        })
        print(
            f"pair={pair} sequential={sequential['wall_time_ms']:.0f}ms "
            f"overlap={overlap['wall_time_ms']:.0f}ms identical=True"
        )
    sequential_median = statistics.median(row["sequential_ms"] for row in rows)
    overlap_median = statistics.median(row["overlap_ms"] for row in rows)
    result = {
        "status": "complete",
        "all_identical": True,
        "sequential_median_ms": sequential_median,
        "overlap_median_ms": overlap_median,
        "speedup": sequential_median / overlap_median,
        "saved_ms": sequential_median - overlap_median,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
