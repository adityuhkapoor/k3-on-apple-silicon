#!/usr/bin/env python3
"""CPU/I/O-only ABBA benchmark for grouped reader thread reuse.

This intentionally performs no MLX computation. It compares the existing
spawn-per-fill default against ``persistent_workers=True`` over the captured
12 routed-expert cases.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import time
from pathlib import Path

import numpy as np

import external_expert_reader as native
from benchmark_mmap_scalar_cases import DEFAULT_CASES
from benchmark_mmap_scalar_layer import DEFAULT_CHECKPOINT
from experiments.capture import load_routed_expert_case
from external_expert_ingestion import _plan_for
from safetensor_reader import SafeTensorShard


def _summary(samples: list[float]) -> dict:
    values = np.asarray(samples, dtype=np.float64)
    return {
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "p10_ms": float(np.percentile(values, 10)),
        "p90_ms": float(np.percentile(values, 90)),
        "minimum_ms": min(samples),
        "mean_ms": statistics.fmean(samples),
        "standard_deviation_ms": statistics.pstdev(samples),
    }


def _arguments(shard: SafeTensorShard, case) -> tuple[list[int], list[int]]:
    first = case.expert_records[0]
    prefix = first.tensor_names["w1_packed"].split(
        f".{first.expert_id}.w1.weight_packed", 1
    )[0]
    return (
        [shard.fileno()] * 16,
        [
            _plan_for(shard, record.expert_id, prefix).absolute_start
            for record in case.expert_records
        ],
    )


def _sample_bytes(batch) -> list[bytes]:
    return [
        ctypes.string_at(address, 4096)
        for address in batch.pointers()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 20:
        parser.error("--pairs must be at least 20")

    manifests = sorted(args.cases.glob("*.json"))
    if not 8 <= len(manifests) <= 12:
        raise RuntimeError(f"expected 8-12 cases, found {len(manifests)}")
    cases = [
        load_routed_expert_case(path, checkpoint_root=args.checkpoint_root)
        for path in manifests
    ]
    shards = {}
    for case in cases:
        path = case.expert_records[0].shard_path
        if path not in shards:
            shards[path] = SafeTensorShard(path)

    batches = {
        "spawn_per_fill": native.GroupedExpertBatch(),
        "persistent_workers": native.GroupedExpertBatch(persistent_workers=True),
    }
    samples = {name: [] for name in batches}
    rows = []
    for case_index, case in enumerate(cases):
        shard = shards[case.expert_records[0].shard_path]
        fds, offsets = _arguments(shard, case)
        for warmup in range(args.warmups):
            order = tuple(batches)
            if (case_index + warmup) % 2:
                order = tuple(reversed(order))
            for name in order:
                batches[name].fill(fds, offsets)

        case_samples = {name: [] for name in batches}
        for pair in range(args.pairs):
            order = tuple(batches)
            if (case_index + pair) % 2:
                order = tuple(reversed(order))
            for name in order:
                started = time.perf_counter_ns()
                batches[name].fill(fds, offsets)
                elapsed = (time.perf_counter_ns() - started) / 1e6
                case_samples[name].append(elapsed)
                samples[name].append(elapsed)

        # Both modes now contain the same case. Sample every projection buffer
        # directly; this remains CPU-only and catches slot/layout divergence.
        sample_exact = (
            _sample_bytes(batches["spawn_per_fill"])
            == _sample_bytes(batches["persistent_workers"])
        )
        if not sample_exact:
            raise RuntimeError(f"buffer sample mismatch for {case.manifest_path}")
        rows.append(
            {
                "case": str(case.manifest_path),
                "sample_exact": True,
                **{
                    name: _summary(values)
                    for name, values in case_samples.items()
                },
            }
        )

    baseline = _summary(samples["spawn_per_fill"])
    candidate = _summary(samples["persistent_workers"])
    speedup = baseline["median_ms"] / candidate["median_ms"]
    result = {
        "schema": "k3.grouped_persistent_workers_fill_ab.v1",
        "boundary": "validated 16-source fill only; no MLX computation",
        "warmups_per_case": args.warmups,
        "abba_pairs_per_case": args.pairs,
        "cases": rows,
        "aggregate": {
            "spawn_per_fill": baseline,
            "persistent_workers": candidate,
            "median_speedup": speedup,
        },
        "stats": {
            name: dict(batch.stats())
            for name, batch in batches.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))
    for shard in shards.values():
        shard.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
