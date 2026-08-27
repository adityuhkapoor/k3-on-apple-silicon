#!/usr/bin/env python3
"""Oracle test for exact position-major compute from an indexed expert bank."""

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
from benchmark_mmap_scalar_layer import DEFAULT_CHECKPOINT, _pread_experts, _summary
from benchmark_position_major_real_routes import (
    _measure_position_major,
    _measure_sequential,
    _position_major,
)
from experiments.capture import load_routed_expert_case
from safetensor_reader import SafeTensorShard


NAMES = (
    "w1_packed",
    "w1_scale",
    "w2_packed",
    "w2_scale",
    "w3_packed",
    "w3_scale",
)


def _indexed_position_major(latents, bank, indices, scores):
    selected = {
        name: mx.take(bank[name], indices, axis=0)
        for name in NAMES
    }
    return _position_major(latents, selected, scores)


def _measure_indexed(latents, bank, indices, scores):
    started = time.perf_counter_ns()
    output = _indexed_position_major(latents, bank, indices, scores)
    mx.eval(output)
    return (time.perf_counter_ns() - started) / 1e6, np.asarray(output).copy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cases = [
        load_routed_expert_case(path, checkpoint_root=args.checkpoint_root)
        for path in sorted(args.cases.glob("*.json"))
    ]
    by_layer = {}
    for case in cases:
        by_layer.setdefault(case.layer, []).append(case)
    if len(by_layer) != 4 or any(len(group) != 3 for group in by_layer.values()):
        raise RuntimeError("expected four layers with three consecutive cases")

    rows = []
    shards = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for group_index, (layer, group) in enumerate(sorted(by_layer.items())):
            group.sort(key=lambda case: case.sequence_index)
            records_by_id = {}
            for case in group:
                for record in case.expert_records:
                    records_by_id.setdefault(record.expert_id, record)
            union_ids = list(records_by_id)
            path = group[0].expert_records[0].shard_path
            shard = shards.setdefault(path, SafeTensorShard(path))
            bank_experts = _pread_experts(
                pool, shard, [records_by_id[expert] for expert in union_ids]
            )
            bank = {
                name: mx.stack([expert[name] for expert in bank_experts])
                for name in NAMES
            }
            id_to_slot = {expert: slot for slot, expert in enumerate(union_ids)}
            indices_np = np.asarray(
                [
                    [id_to_slot[record.expert_id] for record in case.expert_records]
                    for case in group
                ],
                dtype=np.int32,
            )
            indices = mx.array(indices_np)
            experts_by_position = [
                [bank_experts[id_to_slot[record.expert_id]] for record in case.expert_records]
                for case in group
            ]
            prestacked = {
                name: mx.stack(
                    [mx.stack([expert[name] for expert in experts]) for experts in experts_by_position]
                )
                for name in NAMES
            }
            latents = mx.stack([mx.array(case.hidden_state) for case in group])
            scores = np.stack([case.routing_scores for case in group])
            expected = np.stack([case.reference_output for case in group])
            mx.eval(latents, indices, *bank.values(), *prestacked.values())

            samples = {"sequential": [], "prestacked": [], "indexed": []}
            for iteration in range(args.warmups + args.repeats):
                methods = ("sequential", "prestacked", "indexed")
                shift = (group_index + iteration) % len(methods)
                methods = methods[shift:] + methods[:shift]
                for method in methods:
                    if method == "sequential":
                        elapsed, output = _measure_sequential(
                            latents, experts_by_position, scores
                        )
                    elif method == "prestacked":
                        elapsed, output = _measure_position_major(
                            latents, prestacked, scores
                        )
                    else:
                        elapsed, output = _measure_indexed(
                            latents, bank, indices, scores
                        )
                    if not np.array_equal(output, expected):
                        maximum = float(np.max(np.abs(output - expected)))
                        raise RuntimeError(
                            f"layer={layer} {method} mismatch max={maximum}"
                        )
                    if iteration >= args.warmups:
                        samples[method].append(elapsed)

            summaries = {name: _summary(values) for name, values in samples.items()}
            rows.append(
                {
                    "layer": layer,
                    "positions": len(group),
                    "unique_experts": len(union_ids),
                    "expert_requests": len(group) * 16,
                    "exact": True,
                    **summaries,
                    "indexed_vs_sequential_speedup": (
                        summaries["sequential"]["median_ms"]
                        / summaries["indexed"]["median_ms"]
                    ),
                    "indexed_vs_prestacked_ratio": (
                        summaries["prestacked"]["median_ms"]
                        / summaries["indexed"]["median_ms"]
                    ),
                }
            )
            print(
                f"layer={layer} union={len(union_ids)}/48 "
                f"indexed={rows[-1]['indexed_vs_sequential_speedup']:.3f}x"
            )
    for shard in shards.values():
        shard.close()

    speedups = [row["indexed_vs_sequential_speedup"] for row in rows]
    result = {
        "schema": "k3.position_major_slot_bank_oracle.v1",
        "scope": "three real positions; expert bank preloaded outside timer; indexed consume included",
        "warmups": args.warmups,
        "repeats": args.repeats,
        "rows": rows,
        "aggregate": {
            "all_exact": all(row["exact"] for row in rows),
            "median_indexed_vs_sequential_speedup": statistics.median(speedups),
            "minimum_indexed_vs_sequential_speedup": min(speedups),
        },
        "decision": (
            "advance"
            if all(row["exact"] for row in rows) and min(speedups) >= 1.1
            else "reject"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
