#!/usr/bin/env python3
"""Real-route gate for indexed unique-bank + position-major MXFP4 compute.

The native bank reads each unique source record once.  MLX ``take`` creates
the position/slot view on device; this is intentionally measured as a
candidate, not described as zero-copy.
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
from benchmark_moe_packed import routed_experts_position_major
from experiments.capture import load_routed_expert_case
from safetensor_reader import SafeTensorShard


NAMES = ("w1_packed", "w1_scale", "w2_packed", "w2_scale", "w3_packed", "w3_scale")


def _baseline(batch, shard, group, latents, scores):
    started = time.perf_counter_ns()
    outputs = []
    for position, case in enumerate(group):
        fds, offsets = _fill_arguments(shard, case.expert_records)
        batch.fill(fds, offsets)
        outputs.append(_sync_output(_grouped_compute(latents[position], batch.arrays(), scores[position])))
    return (time.perf_counter_ns() - started) / 1e6, np.stack(outputs)


def _candidate(bank, shard, group, latents, scores):
    fds, offsets = [], []
    for case in group:
        case_fds, case_offsets = _fill_arguments(shard, case.expert_records)
        fds.extend(case_fds); offsets.extend(case_offsets)
    started = time.perf_counter_ns()
    bank.fill(fds, offsets)
    flat = bank.arrays()
    indices = mx.array(bank.indices(), dtype=mx.int32)
    stacked = {}
    for index, name in enumerate(NAMES):
        values = mx.stack(flat[index::6])
        selected = mx.take(values, indices, axis=0)
        shape = (len(group), 16) + tuple(values.shape[1:])
        selected = mx.reshape(selected, shape)
        stacked[name] = selected.view(mx.uint32) if name.endswith("_packed") else selected
    output = _sync_output(routed_experts_position_major(latents, stacked, scores))
    return (time.perf_counter_ns() - started) / 1e6, output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 3: parser.error("--pairs must be at least 3")
    if getattr(native, "IndexedExpertBank", None) is None:
        print("SKIP: IndexedExpertBank native API is unavailable"); return 0
    cases = [load_routed_expert_case(path, checkpoint_root=args.checkpoint_root)
             for path in sorted(args.cases.glob("*.json"))]
    by_layer = {}
    for case in cases: by_layer.setdefault(case.layer, []).append(case)
    rows = []
    shards = {}
    for layer, group in sorted(by_layer.items()):
        group.sort(key=lambda case: case.sequence_index)
        if len(group) != 3: raise RuntimeError("expected three positions per layer")
        shard = shards.setdefault(group[0].expert_records[0].shard_path,
                                  SafeTensorShard(group[0].expert_records[0].shard_path))
        latents = mx.stack([mx.array(case.hidden_state) for case in group])
        scores = np.stack([case.routing_scores for case in group])
        expected = np.stack([case.reference_output for case in group])
        grouped, indexed = native.GroupedExpertBatch(), native.IndexedExpertBank()
        _, base_first = _baseline(grouped, shard, group, latents, scores)
        _, cand_first = _candidate(indexed, shard, group, latents, scores)
        if not np.array_equal(base_first, expected) or not np.array_equal(cand_first, expected):
            raise RuntimeError(f"layer={layer} exactness failure")
        samples = {"baseline": [], "candidate": []}
        for iteration in range(args.warmups + args.pairs):
            order = ("baseline", "candidate") if iteration % 2 == 0 else ("candidate", "baseline")
            for method in order:
                elapsed, output = (_baseline(grouped, shard, group, latents, scores)
                                   if method == "baseline" else _candidate(indexed, shard, group, latents, scores))
                if not np.array_equal(output, expected): raise RuntimeError(f"layer={layer} mismatch")
                if iteration >= args.warmups: samples[method].append(elapsed)
        base, cand = _summary(samples["baseline"]), _summary(samples["candidate"])
        row = {"layer": layer, "exact": True, "baseline": base, "candidate": cand,
               "speedup": base["median_ms"] / cand["median_ms"],
               "native_stats": dict(indexed.stats())}
        rows.append(row); print(f"layer={layer} exact speedup={row['speedup']:.3f}x")
    for shard in shards.values(): shard.close()
    speeds = [row["speedup"] for row in rows]
    result = {"schema": "k3.indexed_position_major_real.v1", "rows": rows,
              "aggregate": {"all_exact": True, "median_speedup": statistics.median(speeds),
                            "minimum_speedup": min(speeds)},
              "decision": "advance" if min(speeds) >= 1.10 else "reject"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2)); print(f"decision={result['decision']}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
