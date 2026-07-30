#!/usr/bin/env python3
"""Benchmark exact packed-expert tensor reads from the official Layer 1 shard."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmark_moe_packed import EXPERTS, SHARD
from safetensor_reader import SafeTensorShard


DEFAULT_EXPERTS = [645, 109, 672, 682, 894, 743, 565, 427, 691, 553, 607, 366, 617, 647, 501, 806]


def tensor_ranges(shard: SafeTensorShard, experts: list[int]) -> list[tuple[int, int]]:
    ranges = []
    for expert in experts:
        for projection in ("w1", "w2", "w3"):
            for suffix in ("weight_packed", "weight_scale"):
                info = shard.info(f"{EXPERTS}.{expert}.{projection}.{suffix}")
                ranges.append((shard.data_start + info.start, info.end - info.start))
    return ranges


def read_ranges(
    path: Path,
    ranges: list[tuple[int, int]],
    *,
    workers: int,
    no_cache: bool,
) -> int:
    def read_one(item: tuple[int, int]) -> int:
        offset, length = item
        fd = os.open(path, os.O_RDONLY)
        try:
            if no_cache:
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            data = os.pread(fd, length, offset)
            if len(data) != length:
                raise EOFError(f"wanted {length} bytes, received {len(data)}")
            return len(data)
        finally:
            os.close(fd)

    if workers == 1:
        return sum(read_one(item) for item in ranges)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(read_one, ranges))


def measure(
    path: Path,
    ranges: list[tuple[int, int]],
    workers: int,
    no_cache: bool,
    iterations: int,
) -> dict:
    samples = []
    total_bytes = sum(length for _, length in ranges)
    for _ in range(iterations):
        started = time.perf_counter()
        read_bytes = read_ranges(path, ranges, workers=workers, no_cache=no_cache)
        elapsed = time.perf_counter() - started
        assert read_bytes == total_bytes
        samples.append(elapsed * 1000)
    median_ms = float(np.median(samples))
    return {
        "workers": workers,
        "no_cache": no_cache,
        "bytes": total_bytes,
        "iterations": iterations,
        "median_ms": median_ms,
        "p10_ms": float(np.percentile(samples, 10)),
        "p90_ms": float(np.percentile(samples, 90)),
        "effective_gib_per_s": total_bytes / 2**30 / (median_ms / 1000),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, default=SHARD)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--experts",
        default=",".join(map(str, DEFAULT_EXPERTS)),
        help="comma-separated expert IDs",
    )
    args = parser.parse_args()
    experts = [int(value) for value in args.experts.split(",")]
    shard = SafeTensorShard(args.shard)
    ranges = tensor_ranges(shard, experts)

    # Establish a known warm-cache condition before measuring cached reads.
    read_ranges(args.shard, ranges, workers=1, no_cache=False)
    results = []
    for no_cache in (False, True):
        for workers in (1, 2, 4, 8, 16):
            result = measure(
                args.shard, ranges, workers, no_cache, args.iterations
            )
            results.append(result)
            label = "cache_bypassed" if no_cache else "warm_cache"
            print(
                f"{label} workers={workers:2d} median_ms={result['median_ms']:.3f} "
                f"p10={result['p10_ms']:.3f} p90={result['p90_ms']:.3f} "
                f"effective_GiB_s={result['effective_gib_per_s']:.3f}"
            )
    document = {
        "shard": str(args.shard),
        "experts": experts,
        "tensor_reads": len(ranges),
        "bytes_per_route": sum(length for _, length in ranges),
        "note": (
            "F_NOCACHE is macOS cache-bypass behavior, not a guarantee that the "
            "physical SSD was cold. True cold-cache eviction requires privileged "
            "system-wide cache control."
        ),
        "results": results,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
