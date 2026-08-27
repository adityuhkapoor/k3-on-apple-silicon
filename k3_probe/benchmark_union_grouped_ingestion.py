#!/usr/bin/env python3
"""Exact full-path gate for native union ingestion over real route windows.

The baseline refills the established ``GroupedExpertBatch`` once per captured
position and evaluates the established per-position grouped expression.  The
candidate reads equal expert records once into native scratch, copies them into
the final position-major six-buffer layout, then runs the already-validated
position-major grouped expression.  No gather or ``mx.stack`` occurs inside
the candidate timing boundary.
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
from benchmark_direct_grouped_ingestion import _fill_arguments, _grouped_compute
from benchmark_mmap_scalar_cases import DEFAULT_CASES
from benchmark_mmap_scalar_layer import DEFAULT_CHECKPOINT, _summary, _sync_output
from benchmark_position_major_real_routes import _position_major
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


def _assert_exact(actual: np.ndarray, expected: np.ndarray, *, label: str) -> None:
    if not np.array_equal(actual, expected):
        maximum = float(np.max(np.abs(actual - expected)))
        raise RuntimeError(f"{label} output mismatch; max_abs_diff={maximum}")


def _measure_baseline(batch, shard, group, latents, scores):
    # Each final buffer is reused by the next position, so all preceding GPU
    # consumers must complete before its refill. This mirrors production.
    started = time.perf_counter_ns()
    outputs = []
    for position, case in enumerate(group):
        mx.synchronize()
        fds, offsets = _fill_arguments(shard, case.expert_records)
        batch.fill(fds, offsets)
        outputs.append(
            _sync_output(_grouped_compute(latents[position], batch.arrays(), scores[position]))
        )
    return (time.perf_counter_ns() - started) / 1e6, np.stack(outputs)


def _measure_union(batch, shard, group, latents, scores):
    # The native final buffers are overwritten as one window, therefore this
    # barrier belongs outside the measured fill+compute boundary.
    mx.synchronize()
    fds: list[int] = []
    offsets: list[int] = []
    for case in group:
        position_fds, position_offsets = _fill_arguments(shard, case.expert_records)
        fds.extend(position_fds)
        offsets.extend(position_offsets)
    started = time.perf_counter_ns()
    batch.fill(fds, offsets)
    # Native final buffers are U8 byte views, exactly like GroupedExpertBatch.
    # MLX's MXFP4 matmul consumes the three packed projections as U32 words;
    # ``view`` is metadata-only and creates neither a gather nor a copy.
    arrays = batch.arrays()
    stacked = dict(
        zip(
            NAMES,
            (value.view(mx.uint32) if index in (0, 2, 4) else value
             for index, value in enumerate(arrays)),
            strict=True,
        )
    )
    output = _sync_output(_position_major(latents, stacked, scores))
    return (time.perf_counter_ns() - started) / 1e6, output


def _group_cases(cases):
    by_layer = {}
    for case in cases:
        by_layer.setdefault(case.layer, []).append(case)
    groups = []
    for layer, values in sorted(by_layer.items()):
        values.sort(key=lambda case: case.sequence_index)
        groups.append((layer, values))
    if not groups or any(len(values) < 2 for _, values in groups):
        raise RuntimeError("expected captures containing at least two consecutive positions")
    widths = {len(values) for _, values in groups}
    if len(widths) != 1:
        raise RuntimeError(f"all route windows must share a width, saw {sorted(widths)}")
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_results/experiments/union_grouped_ingestion_ab.json"),
    )
    args = parser.parse_args()
    if args.pairs < 20:
        parser.error("--pairs must be at least 20 for a promotion decision")
    if getattr(native, "UnionGroupedExpertBatch", None) is None:
        print("SKIP: UnionGroupedExpertBatch native API is not implemented")
        return 0

    cases = [
        load_routed_expert_case(path, checkpoint_root=args.checkpoint_root)
        for path in sorted(args.cases.glob("*.json"))
    ]
    groups = _group_cases(cases)
    width = len(groups[0][1])
    if width > 8:
        raise RuntimeError(f"native prototype supports width <= 8, got {width}")

    baseline_batch = native.GroupedExpertBatch()
    union_batch = native.UnionGroupedExpertBatch(width)
    shards: dict[Path, SafeTensorShard] = {}
    rows = []
    for group_index, (layer, group) in enumerate(groups):
        paths = {case.expert_records[0].shard_path for case in group}
        if len(paths) != 1:
            raise RuntimeError(f"layer {layer}: routes span shards; not a valid fixed-shard gate")
        path = next(iter(paths))
        shard = shards.setdefault(path, SafeTensorShard(path))
        latents = mx.stack([mx.array(case.hidden_state) for case in group])
        scores = np.stack([case.routing_scores for case in group])
        expected = np.stack([case.reference_output for case in group])
        mx.eval(latents)

        # Gate exactness before collecting samples, including a fresh native
        # fill for both paths.
        _, baseline_first = _measure_baseline(baseline_batch, shard, group, latents, scores)
        _assert_exact(baseline_first, expected, label=f"layer={layer} baseline")
        _, union_first = _measure_union(union_batch, shard, group, latents, scores)
        _assert_exact(union_first, expected, label=f"layer={layer} union")

        samples = {"repeated_grouped": [], "union_position_major": []}
        for iteration in range(args.warmups + args.pairs):
            order = ("repeated_grouped", "union_position_major")
            if (group_index + iteration) % 2:
                order = order[::-1]
            for method in order:
                if method == "repeated_grouped":
                    elapsed, output = _measure_baseline(
                        baseline_batch, shard, group, latents, scores
                    )
                else:
                    elapsed, output = _measure_union(
                        union_batch, shard, group, latents, scores
                    )
                _assert_exact(output, expected, label=f"layer={layer} {method}")
                if iteration >= args.warmups:
                    samples[method].append(elapsed)

        baseline = _summary(samples["repeated_grouped"])
        candidate = _summary(samples["union_position_major"])
        source_records = width * 16
        unique = len(
            {
                (record.shard_path, record.expert_id)
                for case in group
                for record in case.expert_records
            }
        )
        row = {
            "layer": layer,
            "sequence_indices": [case.sequence_index for case in group],
            "positions": width,
            "exact": True,
            "repeated_grouped": baseline,
            "union_position_major": candidate,
            "full_path_speedup": baseline["median_ms"] / candidate["median_ms"],
            "source_records": source_records,
            "unique_source_records": unique,
            "source_record_reduction_fraction": 1.0 - unique / source_records,
        }
        rows.append(row)
        print(
            f"layer={layer} exact union={unique}/{source_records} "
            f"speedup={row['full_path_speedup']:.3f}x"
        )

    for shard in shards.values():
        shard.close()
    speedups = [row["full_path_speedup"] for row in rows]
    result = {
        "schema": "k3.union_grouped_ingestion_ab.v1",
        "scope": "complete native unique-source fill plus position-major compute; "
        "compared with repeated existing grouped fill plus sequential compute",
        "default_off": True,
        "positions": width,
        "warmups": args.warmups,
        "pairs": args.pairs,
        "rows": rows,
        "aggregate": {
            "all_exact": all(row["exact"] for row in rows),
            "median_full_path_speedup": statistics.median(speedups),
            "minimum_full_path_speedup": min(speedups),
        },
        "union_native_stats": dict(union_batch.stats()),
        "baseline_native_stats": dict(baseline_batch.stats()),
        "decision": (
            "advance"
            if all(row["exact"] for row in rows) and min(speedups) >= 1.10
            else "reject"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))
    print(f"decision={result['decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
