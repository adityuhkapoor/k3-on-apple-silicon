#!/usr/bin/env python3
"""Full-depth exact A/B for Layer-0 and exit-path barrier fusion."""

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
            fused: run_full_token(
                BOS, args.cache, TOTAL_LAYERS - 1, 16, None,
                fuse_entry_exit_barriers=fused,
            )
            for fused in order
        }
        synced, fused = runs[False], runs[True]
        identical = (
            np.array_equal(np.asarray(synced["logits"]), np.asarray(fused["logits"]))
            and synced["final_hidden_l2"] == fused["final_hidden_l2"]
            and synced["chosen_experts_by_layer"] == fused["chosen_experts_by_layer"]
        )
        if not identical:
            raise RuntimeError(f"entry/exit barrier fusion changed output in pair {pair}")
        rows.append({
            "pair": pair,
            "order": ["fused" if value else "synced" for value in order],
            "synced_ms": synced["wall_time_ms"],
            "fused_ms": fused["wall_time_ms"],
            "identical": True,
        })
        print(
            f"pair={pair} order={order} synced={synced['wall_time_ms']:.0f}ms "
            f"fused={fused['wall_time_ms']:.0f}ms identical=True"
        )
    synced_median = statistics.median(row["synced_ms"] for row in rows)
    fused_median = statistics.median(row["fused_ms"] for row in rows)
    result = {
        "status": "complete",
        "all_identical": True,
        "synced_median_ms": synced_median,
        "fused_median_ms": fused_median,
        "speedup": synced_median / fused_median,
        "saved_ms": synced_median - fused_median,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
