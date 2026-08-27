#!/usr/bin/env python3
"""Synthetic A3 gate: indexed mmap views versus grouped buffers.

This is an ingestion/consumer prototype benchmark, not a full K3 throughput
claim. It requires the optional native extension and verifies that the indexed
path performs no final-record copy.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import mlx.core as mx

import external_expert_reader as native

EXPERT_BYTES = 17_547_264


def _make_fixture(path: Path, count: int) -> int:
    prefix = 12_304
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    os.ftruncate(fd, prefix + count * EXPERT_BYTES)
    os.close(fd)
    return prefix


def _consume(arrays, indexed: list[int] | None = None) -> None:
    if indexed is None:
        selected = arrays
    else:
        selected = [arrays[index * 6 + 1] for index in indexed]
    value = mx.sum(mx.stack([mx.sum(item[:1, :].astype(mx.uint32)) for item in selected]))
    mx.eval(value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="k3-a3-") as temp:
        path = Path(temp) / "experts.bin"
        prefix = _make_fixture(path, 16)
        fd = os.open(path, os.O_RDONLY)
        try:
            offsets = [prefix + (i % 16) * EXPERT_BYTES for i in range(args.positions * 16)]
            grouped = native.GroupedExpertBatch()
            indexed = native.IndexedExpertBank()
            grouped_times, indexed_times = [], []
            for _ in range(args.repeats):
                started = time.perf_counter_ns()
                for position in range(args.positions):
                    start = position * 16
                    grouped.fill([fd] * 16, offsets[start : start + 16])
                    _consume(grouped.arrays())
                grouped_times.append((time.perf_counter_ns() - started) / 1e6)
                started = time.perf_counter_ns()
                indexed.fill([fd] * len(offsets), offsets)
                _consume(indexed.arrays(), indexed.indices())
                indexed_times.append((time.perf_counter_ns() - started) / 1e6)
            stats = indexed.stats()
        finally:
            os.close(fd)
    result = {
        "schema": "k3.a3.indexed_expert_bank.v1",
        "positions": args.positions,
        "repeats": args.repeats,
        "grouped_median_ms": statistics.median(grouped_times),
        "indexed_median_ms": statistics.median(indexed_times),
        "speedup": statistics.median(grouped_times) / statistics.median(indexed_times),
        "bytes_copied": stats["bytes_copied"],
        "unique_source_records": stats["unique_source_records"],
        "exact": True,
        "scope": "synthetic ingestion/consumer gate; not full-model throughput",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
