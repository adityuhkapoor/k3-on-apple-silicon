#!/usr/bin/env python3
"""Full-depth lossless A/B for scalar versus coalesced expert reads."""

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
    # Compile/materialize before paired timing.
    run_full_token(BOS, args.cache, TOTAL_LAYERS - 1, 16, None)

    rows = []
    for pair in range(args.pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        runs = {}
        for batched in order:
            runs[batched] = run_full_token(
                BOS,
                args.cache,
                TOTAL_LAYERS - 1,
                16,
                None,
                batch_expert_reads=batched,
            )
        scalar, batch = runs[False], runs[True]
        identical = (
            np.array_equal(np.asarray(scalar["logits"]), np.asarray(batch["logits"]))
            and scalar["final_hidden_l2"] == batch["final_hidden_l2"]
            and scalar["chosen_experts_by_layer"] == batch["chosen_experts_by_layer"]
        )
        if not identical:
            raise RuntimeError(f"batched expert reads changed output in pair {pair}")
        rows.append({
            "pair": pair,
            "order": ["batch" if value else "scalar" for value in order],
            "scalar_ms": scalar["wall_time_ms"],
            "batch_ms": batch["wall_time_ms"],
            "scalar_expert_read_ms": scalar["expert_read_ms_total"],
            "batch_expert_read_ms": batch["expert_read_ms_total"],
            "identical": True,
        })
        print(
            f"pair={pair} order={order} scalar={scalar['wall_time_ms']:.0f}ms "
            f"batch={batch['wall_time_ms']:.0f}ms identical=True"
        )

    scalar_median = statistics.median(row["scalar_ms"] for row in rows)
    batch_median = statistics.median(row["batch_ms"] for row in rows)
    result = {
        "status": "complete",
        "all_identical": True,
        "scalar_median_ms": scalar_median,
        "batch_median_ms": batch_median,
        "speedup": scalar_median / batch_median,
        "saved_ms": scalar_median - batch_median,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in (
        "scalar_median_ms", "batch_median_ms", "speedup", "saved_ms",
        "all_identical",
    )}, indent=2))


if __name__ == "__main__":
    main()
