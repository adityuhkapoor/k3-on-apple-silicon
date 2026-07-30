#!/usr/bin/env python3
"""Full-depth exact A/B for six preads versus one coalesced read per expert."""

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
            coalesced: run_full_token(
                BOS, args.cache, TOTAL_LAYERS - 1, 16, None,
                coalesce_parallel_expert_reads=coalesced,
            )
            for coalesced in order
        }
        split, coalesced = runs[False], runs[True]
        identical = (
            np.array_equal(np.asarray(split["logits"]), np.asarray(coalesced["logits"]))
            and split["final_hidden_l2"] == coalesced["final_hidden_l2"]
            and split["chosen_experts_by_layer"] == coalesced["chosen_experts_by_layer"]
        )
        if not identical:
            raise RuntimeError(f"parallel coalescing changed output in pair {pair}")
        rows.append({
            "pair": pair,
            "split_ms": split["wall_time_ms"],
            "coalesced_ms": coalesced["wall_time_ms"],
            "identical": True,
        })
        print(
            f"pair={pair} split={split['wall_time_ms']:.0f}ms "
            f"coalesced={coalesced['wall_time_ms']:.0f}ms identical=True"
        )
    split_median = statistics.median(row["split_ms"] for row in rows)
    coalesced_median = statistics.median(row["coalesced_ms"] for row in rows)
    result = {
        "status": "complete",
        "all_identical": True,
        "split_median_ms": split_median,
        "coalesced_median_ms": coalesced_median,
        "speedup": split_median / coalesced_median,
        "saved_ms": split_median - coalesced_median,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
