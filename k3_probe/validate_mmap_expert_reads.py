#!/usr/bin/env python3
"""Full-depth exact A/B for pread versus file-backed expert tensors."""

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
            mmap: run_full_token(
                BOS, args.cache, TOTAL_LAYERS - 1, 16, None,
                mmap_expert_reads=mmap,
            )
            for mmap in order
        }
        pread, mmap = runs[False], runs[True]
        identical = (
            np.array_equal(np.asarray(pread["logits"]), np.asarray(mmap["logits"]))
            and pread["final_hidden_l2"] == mmap["final_hidden_l2"]
            and pread["chosen_experts_by_layer"] == mmap["chosen_experts_by_layer"]
        )
        if not identical:
            raise RuntimeError(f"mmap expert reads changed output in pair {pair}")
        rows.append({
            "pair": pair,
            "order": ["mmap" if value else "pread" for value in order],
            "pread_ms": pread["wall_time_ms"],
            "mmap_ms": mmap["wall_time_ms"],
            "identical": True,
        })
        print(
            f"pair={pair} order={order} pread={pread['wall_time_ms']:.0f}ms "
            f"mmap={mmap['wall_time_ms']:.0f}ms identical=True"
        )
    pread_median = statistics.median(row["pread_ms"] for row in rows)
    mmap_median = statistics.median(row["mmap_ms"] for row in rows)
    result = {
        "status": "complete",
        "all_identical": True,
        "pread_median_ms": pread_median,
        "mmap_median_ms": mmap_median,
        "speedup": pread_median / mmap_median,
        "saved_ms": pread_median - mmap_median,
        "rows": rows,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
