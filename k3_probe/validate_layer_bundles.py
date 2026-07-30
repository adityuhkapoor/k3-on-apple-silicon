#!/usr/bin/env python3
"""Full-depth exact A/B for prepared immutable per-layer weight bundles."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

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
            cached: run_full_token(
                BOS, args.cache, TOTAL_LAYERS - 1, 16, None,
                cache_layer_bundles=cached,
            )
            for cached in order
        }
        baseline, cached = runs[False], runs[True]
        identical = (
            np.array_equal(np.asarray(baseline["logits"]), np.asarray(cached["logits"]))
            and baseline["final_hidden_l2"] == cached["final_hidden_l2"]
            and baseline["chosen_experts_by_layer"] == cached["chosen_experts_by_layer"]
        )
        if not identical:
            raise RuntimeError(f"cached layer bundles changed output in pair {pair}")
        rows.append({
            "pair": pair,
            "order": ["cached" if value else "baseline" for value in order],
            "baseline_ms": baseline["wall_time_ms"],
            "cached_ms": cached["wall_time_ms"],
            "identical": True,
        })
        print(
            f"pair={pair} order={order} baseline={baseline['wall_time_ms']:.0f}ms "
            f"cached={cached['wall_time_ms']:.0f}ms identical=True"
        )
    baseline_median = statistics.median(row["baseline_ms"] for row in rows)
    cached_median = statistics.median(row["cached_ms"] for row in rows)
    result = {
        "status": "complete",
        "all_identical": True,
        "baseline_median_ms": baseline_median,
        "cached_median_ms": cached_median,
        "speedup": baseline_median / cached_median,
        "saved_ms": baseline_median - cached_median,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
