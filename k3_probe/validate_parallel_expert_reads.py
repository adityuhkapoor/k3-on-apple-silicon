#!/usr/bin/env python3
"""Full-depth exact A/B for serial versus parallel selected-expert reads."""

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
    parser.add_argument("--baseline-workers", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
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
        order = (
            (args.baseline_workers, args.workers)
            if pair % 2 == 0
            else (args.workers, args.baseline_workers)
        )
        runs = {
            workers: run_full_token(
                BOS, args.cache, TOTAL_LAYERS - 1, 16, None,
                parallel_expert_read_workers=workers,
            )
            for workers in order
        }
        serial, parallel = runs[args.baseline_workers], runs[args.workers]
        identical = (
            np.array_equal(np.asarray(serial["logits"]), np.asarray(parallel["logits"]))
            and serial["final_hidden_l2"] == parallel["final_hidden_l2"]
            and serial["chosen_experts_by_layer"] == parallel["chosen_experts_by_layer"]
        )
        if not identical:
            raise RuntimeError(f"parallel expert reads changed output in pair {pair}")
        rows.append({
            "pair": pair,
            "order": list(order),
            "serial_ms": serial["wall_time_ms"],
            "parallel_ms": parallel["wall_time_ms"],
            "serial_expert_read_ms": serial["expert_read_ms_total"],
            "parallel_expert_read_ms": parallel["expert_read_ms_total"],
            "identical": True,
        })
        print(
            f"pair={pair} order={order} serial={serial['wall_time_ms']:.0f}ms "
            f"parallel={parallel['wall_time_ms']:.0f}ms identical=True"
        )
    serial_median = statistics.median(row["serial_ms"] for row in rows)
    parallel_median = statistics.median(row["parallel_ms"] for row in rows)
    result = {
        "status": "complete",
        "workers": args.workers,
        "baseline_workers": args.baseline_workers,
        "all_identical": True,
        "serial_median_ms": serial_median,
        "parallel_median_ms": parallel_median,
        "speedup": serial_median / parallel_median,
        "saved_ms": serial_median - parallel_median,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
