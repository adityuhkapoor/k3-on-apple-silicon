#!/usr/bin/env python3
"""Full-depth exact A/B for removing Attention-Residual's unit multiply."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

import kda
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
        runs = {}
        for fast in order:
            kda.USE_FAST_UNIT_RMS = fast
            runs[fast] = run_full_token(BOS, args.cache, TOTAL_LAYERS - 1, 16, None)
        reference, fast = runs[False], runs[True]
        identical = (
            np.array_equal(np.asarray(reference["logits"]), np.asarray(fast["logits"]))
            and reference["final_hidden_l2"] == fast["final_hidden_l2"]
            and reference["chosen_experts_by_layer"] == fast["chosen_experts_by_layer"]
        )
        if not identical:
            raise RuntimeError(f"unit RMS simplification changed output in pair {pair}")
        rows.append({
            "pair": pair,
            "order": ["fast" if value else "reference" for value in order],
            "reference_ms": reference["wall_time_ms"],
            "fast_ms": fast["wall_time_ms"],
            "identical": True,
        })
        print(
            f"pair={pair} order={order} reference={reference['wall_time_ms']:.0f}ms "
            f"fast={fast['wall_time_ms']:.0f}ms identical=True"
        )
    reference_median = statistics.median(row["reference_ms"] for row in rows)
    fast_median = statistics.median(row["fast_ms"] for row in rows)
    result = {
        "status": "complete",
        "all_identical": True,
        "reference_median_ms": reference_median,
        "fast_median_ms": fast_median,
        "speedup": reference_median / fast_median,
        "saved_ms": reference_median - fast_median,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
