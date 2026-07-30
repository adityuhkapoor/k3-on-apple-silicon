#!/usr/bin/env python3
"""Three-position exactness/timing with real consecutive routes.

Groups the 12 captured cases into four layers × three consecutive tokens.
Each position keeps its own hidden state, 16 experts, expert order, and route
weights. Candidate weights are pre-stacked outside the timer; the gate tests
whether one position-major MXFP4 expression matches three sequential routed
expert calls bit-for-bit.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_mmap_scalar_cases import DEFAULT_CASES
from benchmark_mmap_scalar_layer import (
    DEFAULT_CHECKPOINT,
    _pread_experts,
    _summary,
)
from benchmark_moe_packed import routed_experts, situ
from experiments.capture import load_routed_expert_case
from safetensor_reader import SafeTensorShard


def _stack_real_routes(experts_by_position):
    def stacked(name):
        return mx.stack(
            [
                mx.stack([expert[name] for expert in experts])
                for experts in experts_by_position
            ]
        )

    return {
        name: stacked(name)
        for name in (
            "w1_packed",
            "w1_scale",
            "w2_packed",
            "w2_scale",
            "w3_packed",
            "w3_scale",
        )
    }


def _position_major(latents, stacked, scores):
    latent32 = (
        latents if latents.dtype == mx.float32 else latents.astype(mx.float32)
    )
    inputs = mx.broadcast_to(
        latent32[:, None, None, :],
        (latents.shape[0], 16, 1, latents.shape[-1]),
    )

    def projection(value, name):
        return mx.quantized_matmul(
            value,
            stacked[f"{name}_packed"],
            stacked[f"{name}_scale"],
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )

    gate = projection(inputs, "w1")
    up = projection(inputs, "w3")
    down = projection(situ(gate, up), "w2")[:, :, 0, :]
    return mx.sum(
        down * mx.array(scores, dtype=mx.float32)[:, :, None],
        axis=1,
    )


def _measure_sequential(latents, experts_by_position, scores):
    started = time.perf_counter_ns()
    rows = []
    for position in range(latents.shape[0]):
        output = routed_experts(
            latents[position],
            experts_by_position[position],
            scores[position],
        )
        mx.eval(output)
        rows.append(np.asarray(output).copy())
    return (time.perf_counter_ns() - started) / 1e6, np.stack(rows)


def _measure_position_major(latents, stacked, scores):
    started = time.perf_counter_ns()
    output = _position_major(latents, stacked, scores)
    mx.eval(output)
    return (time.perf_counter_ns() - started) / 1e6, np.asarray(output).copy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "benchmark_results/experiments/"
            "position_major_real_routes_2026-07-29.json"
        ),
    )
    args = parser.parse_args()
    cases = [
        load_routed_expert_case(path, checkpoint_root=args.checkpoint_root)
        for path in sorted(args.cases.glob("*.json"))
    ]
    by_layer = {}
    for case in cases:
        by_layer.setdefault(case.layer, []).append(case)
    if len(by_layer) != 4 or any(len(values) != 3 for values in by_layer.values()):
        raise RuntimeError("expected four layers with three consecutive cases each")

    rows = []
    shards = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for group_index, (layer, group) in enumerate(sorted(by_layer.items())):
            group.sort(key=lambda case: case.sequence_index)
            experts_by_position = []
            for case in group:
                path = case.expert_records[0].shard_path
                shard = shards.setdefault(path, SafeTensorShard(path))
                experts_by_position.append(
                    _pread_experts(pool, shard, case.expert_records)
                )
            latents = mx.stack([mx.array(case.hidden_state) for case in group])
            scores = np.stack([case.routing_scores for case in group])
            expected = np.stack([case.reference_output for case in group])
            stacked = _stack_real_routes(experts_by_position)
            mx.eval(latents, *stacked.values())

            sequential_samples = []
            candidate_samples = []
            for warmup in range(args.warmups):
                order = ("sequential", "position_major")
                if (group_index + warmup) % 2:
                    order = order[::-1]
                for method in order:
                    if method == "sequential":
                        _, output = _measure_sequential(
                            latents, experts_by_position, scores
                        )
                    else:
                        _, output = _measure_position_major(
                            latents, stacked, scores
                        )
                    if not np.array_equal(output, expected):
                        maximum = float(np.max(np.abs(output - expected)))
                        raise RuntimeError(
                            f"layer={layer} {method} mismatch max={maximum}"
                        )
            for repeat in range(args.repeats):
                order = ("sequential", "position_major")
                if (group_index + repeat) % 2:
                    order = order[::-1]
                for method in order:
                    if method == "sequential":
                        elapsed, output = _measure_sequential(
                            latents, experts_by_position, scores
                        )
                        sequential_samples.append(elapsed)
                    else:
                        elapsed, output = _measure_position_major(
                            latents, stacked, scores
                        )
                        candidate_samples.append(elapsed)
                    if not np.array_equal(output, expected):
                        raise RuntimeError(
                            f"layer={layer} {method} repeat mismatch"
                        )
            sequential = _summary(sequential_samples)
            candidate = _summary(candidate_samples)
            selected = [
                {record.expert_id for record in case.expert_records}
                for case in group
            ]
            union = set().union(*selected)
            rows.append(
                {
                    "layer": layer,
                    "sequence_indices": [case.sequence_index for case in group],
                    "exact": True,
                    "sequential": sequential,
                    "position_major": candidate,
                    "compute_speedup": (
                        sequential["median_ms"] / candidate["median_ms"]
                    ),
                    "unique_experts": len(union),
                    "expert_records_sequential": 48,
                    "expert_record_io_reduction_fraction": 1.0 - len(union) / 48,
                }
            )
            print(
                f"layer={layer} exact "
                f"speedup={rows[-1]['compute_speedup']:.4f}x "
                f"union={len(union)}/48"
            )
    for shard in shards.values():
        shard.close()

    speedups = [row["compute_speedup"] for row in rows]
    io_reductions = [row["expert_record_io_reduction_fraction"] for row in rows]
    result = {
        "schema": "k3.position_major_real_routes.v1",
        "scope": "three real consecutive routed-expert captures per layer",
        "warmups": args.warmups,
        "repeats": args.repeats,
        "rows": rows,
        "aggregate": {
            "all_exact": all(row["exact"] for row in rows),
            "median_compute_speedup": statistics.median(speedups),
            "minimum_compute_speedup": min(speedups),
            "mean_union_io_reduction_fraction": statistics.fmean(io_reductions),
        },
        "decision": (
            "advance"
            if all(row["exact"] for row in rows) and min(speedups) > 1.0
            else "reject"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
