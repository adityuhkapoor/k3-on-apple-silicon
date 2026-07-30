#!/usr/bin/env python3
"""Interleaved A/B for production versus zero-copy expert ingestion."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_expert_storage import DEFAULT_EXPERTS
from benchmark_moe_packed import (
    EXPERTS,
    SHARD,
    packed_expert,
    packed_expert_arrays,
    read_packed_expert,
)
from external_expert_ingestion import (
    available,
    external_expert_arrays,
    read_external_expert,
    stats as external_stats,
)
from safetensor_reader import SafeTensorShard


def _load(
    mode: str,
    shard: SafeTensorShard,
    experts: list[int],
    pool: ThreadPoolExecutor,
) -> tuple[dict[int, dict[str, mx.array]], float]:
    started = time.perf_counter_ns()
    if mode == "external":
        futures = {
            pool.submit(
                read_external_expert, shard, expert, EXPERTS
            ): expert
            for expert in experts
        }
        arrays = {
            futures[f]: external_expert_arrays(f.result())
            for f in as_completed(futures)
        }
    else:
        futures = {
            pool.submit(
                read_packed_expert,
                shard,
                expert,
                EXPERTS,
                coalesce=True,
                cache_plan=True,
            ): expert
            for expert in experts
        }
        arrays = {
            futures[f]: packed_expert_arrays(f.result(), evaluate=False)
            for f in as_completed(futures)
        }
    return arrays, (time.perf_counter_ns() - started) / 1e6


def _run(
    mode: str,
    shard: SafeTensorShard,
    experts: list[int],
    pool: ThreadPoolExecutor,
    latent: mx.array,
) -> tuple[dict, list[np.ndarray]]:
    marker = mx.array(0, dtype=mx.uint8)
    mx.eval(marker)
    arrays, load_ms = _load(mode, shard, experts, pool)
    ordered = [arrays[expert] for expert in experts]
    started = time.perf_counter_ns()
    outputs = [packed_expert(latent, **item) for item in ordered]
    mx.eval(*outputs)
    compute_ms = (time.perf_counter_ns() - started) / 1e6
    values = [np.asarray(output) for output in outputs]
    result = {
        "mode": mode,
        "load_ms": load_ms,
        "first_compute_ms": compute_ms,
        "total_ms": load_ms + compute_ms,
        "active_gib": mx.get_active_memory() / 2**30,
        "external_stats": external_stats() if mode == "external" else None,
    }
    del outputs, ordered, arrays
    gc.collect()
    mx.clear_cache()
    return result, values


def _aggregate(rows: list[dict], key: str) -> dict:
    values = [float(row[key]) for row in rows]
    return {
        "median_ms": statistics.median(values),
        "mean_ms": statistics.fmean(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples_ms": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup-pairs", type=int, default=2)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not available():
        raise SystemExit(
            "native external reader unavailable; add native/external_expert_reader "
            "to PYTHONPATH and build its extension"
        )
    experts = list(DEFAULT_EXPERTS)
    shard = SafeTensorShard(SHARD)
    latent = mx.array(np.linspace(-1.0, 1.0, 3584, dtype=np.float32))
    mx.eval(latent)
    pool = ThreadPoolExecutor(max_workers=args.workers)
    list(pool.map(lambda value: value, range(args.workers)))
    rows = []
    all_identical = True
    total_pairs = args.warmup_pairs + args.iterations
    try:
        for pair in range(total_pairs):
            order = (
                ("production", "external")
                if pair % 2 == 0
                else ("external", "production")
            )
            outputs = {}
            pair_rows = {}
            for mode in order:
                row, values = _run(
                    mode, shard, experts, pool, latent
                )
                pair_rows[mode] = row
                outputs[mode] = values
            identical = all(
                np.array_equal(left, right)
                for left, right in zip(
                    outputs["production"], outputs["external"]
                )
            )
            all_identical = all_identical and identical
            pair_row = {
                "pair": pair,
                "order": list(order),
                "production": pair_rows["production"],
                "external": pair_rows["external"],
                "identical": identical,
            }
            if pair >= args.warmup_pairs:
                rows.append(pair_row)
            print(
                f"pair={pair} order={order} "
                f"production={pair_rows['production']['total_ms']:.3f} "
                f"external={pair_rows['external']['total_ms']:.3f} "
                f"identical={identical}",
                flush=True,
            )
    finally:
        pool.shutdown()
        shard.close()
    production = [row["production"] for row in rows]
    external = [row["external"] for row in rows]
    document = {
        "status": "complete",
        "configuration": {
            "experts": experts,
            "workers": args.workers,
            "warmup_pairs": args.warmup_pairs,
            "iterations": args.iterations,
        },
        "all_identical": all_identical,
        "rows": rows,
        "production": {
            key: _aggregate(production, key)
            for key in ("load_ms", "first_compute_ms", "total_ms")
        },
        "external": {
            key: _aggregate(external, key)
            for key in ("load_ms", "first_compute_ms", "total_ms")
        },
        "final_external_stats": external_stats(),
    }
    document["speedup"] = (
        document["production"]["total_ms"]["median_ms"]
        / document["external"]["total_ms"]["median_ms"]
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
