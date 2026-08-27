#!/usr/bin/env python3
"""Exact real-route gate for the virtual zero-copy expert bank.

The candidate maps every requested expert slot directly into one contiguous
virtual arena. Duplicate source records are mapped again, not copied. The
timed candidate includes mapping and position-major calculation; no generic
gather, ``mx.stack`` or scratch-to-final copy is permitted.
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
from virtual_expert_bank import projection_views


def _measure_virtual(bank, positions, fds, offsets, latents, scores):
    started = time.perf_counter_ns()
    bank.fill(positions, fds, offsets)
    views = projection_views(bank.base(), positions)
    packed = {
        name: value.view(mx.uint32) if name.endswith("_packed") else value
        for name, value in views.items()
    }
    output = _sync_output(_position_major(latents, packed, scores))
    return (time.perf_counter_ns() - started) / 1e6, output


def _measure_sequential(batch, shard, group, latents, scores):
    started = time.perf_counter_ns()
    rows = []
    for position, case in enumerate(group):
        fds, offsets = _fill_arguments(shard, case.expert_records)
        batch.fill(fds, offsets)
        rows.append(_sync_output(_grouped_compute(latents[position], batch.arrays(), scores[position])))
    return (time.perf_counter_ns() - started) / 1e6, np.stack(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 20:
        parser.error("--pairs must be at least 20")
    if getattr(native, "VirtualExpertBank", None) is None:
        print("SKIP: VirtualExpertBank native API is not available")
        return 0
    cases = [load_routed_expert_case(path, checkpoint_root=args.checkpoint_root)
             for path in sorted(args.cases.glob("*.json"))]
    # MAP_FIXED can only map page-aligned file offsets. Safetensors records in
    # the real checkpoint currently begin at a 4,400-byte prefix, so this
    # prototype must reject before allocating a virtual arena rather than
    # attempting an unsafe prefix mapping.
    all_offsets = []
    for case in cases:
        shard = SafeTensorShard(case.expert_records[0].shard_path)
        try:
            all_offsets.extend(_fill_arguments(shard, case.expert_records)[1])
        finally:
            shard.close()
    def reject(reason, **extra):
        result = {
            "schema": "k3.virtual_expert_bank_real_routes.v1",
            "exact": False,
            "decision": "reject",
            "reason": reason,
            "offset_remainders": sorted({offset % (16 * 1024) for offset in all_offsets}),
        }
        result.update(extra)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0
    if any(offset % (16 * 1024) for offset in all_offsets):
        return reject("real expert record offsets are not page aligned; unsafe zero-copy virtual mapping unavailable")
    by_layer: dict[int, list] = {}
    for case in cases:
        by_layer.setdefault(case.layer, []).append(case)
    if len(by_layer) != 4 or any(len(group) != 3 for group in by_layer.values()):
        raise RuntimeError("expected four layers with three consecutive cases")
    rows = []
    for layer, group in sorted(by_layer.items()):
        group.sort(key=lambda case: case.sequence_index)
        shard = SafeTensorShard(group[0].expert_records[0].shard_path)
        try:
            args_by_position = [_fill_arguments(shard, case.expert_records) for case in group]
            fds = [fd for pair in args_by_position for fd in pair[0]]
            offsets = [offset for pair in args_by_position for offset in pair[1]]
            latents = mx.stack([mx.array(case.hidden_state) for case in group])
            scores = np.stack([case.routing_scores for case in group])
            expected = np.stack([case.reference_output for case in group])
            baseline = native.GroupedExpertBatch()
            candidate = native.VirtualExpertBank()
            _, baseline_first = _measure_sequential(baseline, shard, group, latents, scores)
            try:
                _, candidate_first = _measure_virtual(candidate, 3, fds, offsets, latents, scores)
            except RuntimeError as exc:
                return reject("native virtual bank capability rejected", error=str(exc))
            if not np.array_equal(baseline_first, expected) or not np.array_equal(candidate_first, expected):
                raise RuntimeError(f"layer={layer} exactness mismatch")
            samples = {"baseline": [], "candidate": []}
            for iteration in range(args.warmups + args.pairs):
                order = ("baseline", "candidate") if iteration % 2 == 0 else ("candidate", "baseline")
                for method in order:
                    if method == "baseline":
                        elapsed, output = _measure_sequential(baseline, shard, group, latents, scores)
                    else:
                        elapsed, output = _measure_virtual(candidate, 3, fds, offsets, latents, scores)
                    if not np.array_equal(output, expected):
                        raise RuntimeError(f"layer={layer} {method} output mismatch")
                    if iteration >= args.warmups:
                        samples[method].append(elapsed)
            b, c = _summary(samples["baseline"]), _summary(samples["candidate"])
            stats = candidate.stats()
            rows.append({"layer": layer, "exact": True, "baseline": b, "candidate": c,
                         "speedup": b["median_ms"] / c["median_ms"],
                         "candidate_stats": dict(stats)})
            print(f"layer={layer} exact speedup={rows[-1]['speedup']:.3f}x")
        finally:
            shard.close()
    speedups = [row["speedup"] for row in rows]
    result = {"schema": "k3.virtual_expert_bank_real_routes.v1", "positions": 3,
              "pairs": args.pairs, "rows": rows,
              "aggregate": {"all_exact": True, "median_speedup": statistics.median(speedups),
                            "minimum_speedup": min(speedups)},
              "decision": "advance" if min(speedups) >= 1.10 else "reject"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))
    print(f"decision={result['decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
