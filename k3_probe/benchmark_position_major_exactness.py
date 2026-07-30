#!/usr/bin/env python3
"""Exactness and timing prerequisite for multi-position grouped MXFP4.

For each captured routed-expert case, duplicate its real hidden state and
route across k positions. Compare k synchronized sequential grouped calls
against one position-major grouped call. Weights/fill stay outside the timer.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import external_expert_reader as native
from benchmark_direct_grouped_ingestion import (
    _fill_arguments,
    _grouped_compute,
)
from benchmark_mmap_scalar_cases import DEFAULT_CASES
from benchmark_mmap_scalar_layer import DEFAULT_CHECKPOINT, _summary
from benchmark_moe_packed import situ
from experiments.capture import load_routed_expert_case
from safetensor_reader import SafeTensorShard


def _position_major(latent, grouped_u8, scores, positions):
    packed = [
        value.view(mx.uint32) if index in (0, 2, 4) else value
        for index, value in enumerate(grouped_u8)
    ]
    latent32 = latent if latent.dtype == mx.float32 else latent.astype(mx.float32)
    inputs = mx.broadcast_to(
        latent32,
        (positions, 16, 1, latent32.shape[-1]),
    )

    def projection(value, packed_index, scale_index):
        return mx.quantized_matmul(
            value,
            packed[packed_index],
            packed[scale_index],
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )

    gate = projection(inputs, 0, 1)
    up = projection(inputs, 4, 5)
    down = projection(situ(gate, up), 2, 3)[:, :, 0, :]
    return mx.sum(
        down * mx.array(scores, dtype=mx.float32)[None, :, None],
        axis=1,
    )


def _measure_sequential(latent, arrays, scores, positions):
    started = time.perf_counter_ns()
    outputs = []
    for _ in range(positions):
        output = _grouped_compute(latent, arrays, scores)
        mx.eval(output)
        outputs.append(np.asarray(output).copy())
    return (time.perf_counter_ns() - started) / 1e6, np.stack(outputs)


def _measure_position_major(latent, arrays, scores, positions):
    started = time.perf_counter_ns()
    output = _position_major(latent, arrays, scores, positions)
    mx.eval(output)
    return (time.perf_counter_ns() - started) / 1e6, np.asarray(output).copy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--positions", default="2,3,4")
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "benchmark_results/experiments/"
            "position_major_exactness_12cases_2026-07-29.json"
        ),
    )
    args = parser.parse_args()
    positions_values = tuple(int(value) for value in args.positions.split(","))
    manifests = sorted(args.cases.glob("*.json"))
    if not 8 <= len(manifests) <= 12:
        raise RuntimeError(f"expected 8-12 cases, found {len(manifests)}")
    cases = [
        load_routed_expert_case(path, checkpoint_root=args.checkpoint_root)
        for path in manifests
    ]
    shards = {}
    rows = []
    for case_index, case in enumerate(cases):
        path = case.expert_records[0].shard_path
        shard = shards.setdefault(path, SafeTensorShard(path))
        fds, offsets = _fill_arguments(shard, case.expert_records)
        batch = native.GroupedExpertBatch()
        batch.fill(fds, offsets)
        arrays = batch.arrays()
        latent = mx.array(case.hidden_state)
        mx.eval(latent)
        expected = np.asarray(case.reference_output)
        case_results = {}
        for positions in positions_values:
            sequential_ms = []
            position_major_ms = []
            for warmup in range(args.warmups):
                order = ("sequential", "position_major")
                if (case_index + warmup) % 2:
                    order = order[::-1]
                for method in order:
                    if method == "sequential":
                        _, output = _measure_sequential(
                            latent, arrays, case.routing_scores, positions
                        )
                    else:
                        _, output = _measure_position_major(
                            latent, arrays, case.routing_scores, positions
                        )
                    if not all(
                        np.array_equal(row, expected) for row in output
                    ):
                        raise RuntimeError(
                            f"{case.manifest_path}: {method} k={positions} mismatch"
                        )
            for repeat in range(args.repeats):
                order = ("sequential", "position_major")
                if (case_index + repeat) % 2:
                    order = order[::-1]
                for method in order:
                    if method == "sequential":
                        elapsed, output = _measure_sequential(
                            latent, arrays, case.routing_scores, positions
                        )
                        sequential_ms.append(elapsed)
                    else:
                        elapsed, output = _measure_position_major(
                            latent, arrays, case.routing_scores, positions
                        )
                        position_major_ms.append(elapsed)
                    if not all(
                        np.array_equal(row, expected) for row in output
                    ):
                        raise RuntimeError(
                            f"{case.manifest_path}: {method} k={positions} mismatch"
                        )
            sequential = _summary(sequential_ms)
            candidate = _summary(position_major_ms)
            case_results[str(positions)] = {
                "exact": True,
                "sequential": sequential,
                "position_major": candidate,
                "speedup": sequential["median_ms"] / candidate["median_ms"],
                "candidate_ms_per_position": (
                    candidate["median_ms"] / positions
                ),
            }
        rows.append(
            {
                "case": str(case.manifest_path),
                "layer": case.layer,
                "sequence_index": case.sequence_index,
                "positions": case_results,
            }
        )
        print(
            f"case={case_index} layer={case.layer} "
            + " ".join(
                f"k={key}:{value['speedup']:.3f}x"
                for key, value in case_results.items()
            )
        )
    for shard in shards.values():
        shard.close()

    aggregate = {}
    for positions in positions_values:
        key = str(positions)
        speedups = [row["positions"][key]["speedup"] for row in rows]
        aggregate[key] = {
            "all_cases_exact": True,
            "median_speedup": statistics.median(speedups),
            "minimum_speedup": min(speedups),
            "all_cases_faster": all(value > 1.0 for value in speedups),
        }
    result = {
        "schema": "k3.position_major_exactness.v1",
        "scope": (
            "duplicated real hidden/route grouped MXFP4 operator; "
            "not full-model speculative verification"
        ),
        "warmups": args.warmups,
        "repeats": args.repeats,
        "cases": rows,
        "aggregate": aggregate,
        "decision": (
            "prerequisite_pass"
            if all(value["all_cases_exact"] for value in aggregate.values())
            else "reject"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(aggregate, indent=2))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
