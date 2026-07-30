#!/usr/bin/env python3
"""Full-depth exact A/B for skipping intermediate output diagnostics."""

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
        order = (True, False) if pair % 2 == 0 else (False, True)
        runs = {
            diagnostics: run_full_token(
                BOS, args.cache, TOTAL_LAYERS - 1, 16, None,
                intermediate_diagnostics=diagnostics,
            )
            for diagnostics in order
        }
        full, lite = runs[True], runs[False]
        identical = (
            np.array_equal(np.asarray(full["logits"]), np.asarray(lite["logits"]))
            and full["final_hidden_l2"] == lite["final_hidden_l2"]
            and full["chosen_experts_by_layer"] == lite["chosen_experts_by_layer"]
        )
        if not identical:
            raise RuntimeError(f"diagnostics-lite changed output in pair {pair}")
        rows.append({
            "pair": pair,
            "full_ms": full["wall_time_ms"],
            "lite_ms": lite["wall_time_ms"],
            "active_gib": mx.get_active_memory() / GIB,
            "peak_gib": mx.get_peak_memory() / GIB,
            "identical": True,
        })
        print(
            f"pair={pair} full={full['wall_time_ms']:.0f}ms "
            f"lite={lite['wall_time_ms']:.0f}ms identical=True"
        )
    full_median = statistics.median(row["full_ms"] for row in rows)
    lite_median = statistics.median(row["lite_ms"] for row in rows)
    result = {
        "status": "complete",
        "all_identical": True,
        "full_median_ms": full_median,
        "lite_median_ms": lite_median,
        "speedup": full_median / lite_median,
        "saved_ms": full_median - lite_median,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
