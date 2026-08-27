#!/usr/bin/env python3
"""Measure unique-expert reuse without gather or scratch materialization.

Each unique captured expert is read once into its final MLX tensor views. The
candidate then passes references to those same per-expert arrays to each
position's unchanged routed-expert calculation. This is a complete retrieval
plus calculation gate, not an isolated preloaded-weight microbenchmark.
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
from benchmark_mmap_scalar_layer import DEFAULT_CHECKPOINT, _pread_experts, _summary, _sync_output
from benchmark_moe_packed import routed_experts
from experiments.capture import load_routed_expert_case
from safetensor_reader import SafeTensorShard


def _run_baseline(pool, groups, shards):
    started = time.perf_counter_ns()
    outputs = []
    for group in groups:
        for case in group:
            shard = shards[case.expert_records[0].shard_path]
            experts = _pread_experts(pool, shard, case.expert_records)
            outputs.append(_sync_output(routed_experts(mx.array(case.hidden_state), experts, case.routing_scores)))
    return (time.perf_counter_ns() - started) / 1e6, outputs


def _run_union(pool, groups, shards):
    started = time.perf_counter_ns()
    outputs = []
    for group in groups:
        first = group[0]
        records = {}
        for case in group:
            for record in case.expert_records:
                records.setdefault(record.expert_id, record)
        unique = _pread_experts(pool, shards[first.expert_records[0].shard_path], list(records.values()))
        by_id = {record.expert_id: expert for record, expert in zip(records.values(), unique, strict=True)}
        for case in group:
            experts = [by_id[record.expert_id] for record in case.expert_records]
            outputs.append(_sync_output(routed_experts(mx.array(case.hidden_state), experts, case.routing_scores)))
    return (time.perf_counter_ns() - started) / 1e6, outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 20:
        parser.error("--pairs must be at least 20")
    cases = [load_routed_expert_case(path, checkpoint_root=args.checkpoint_root)
             for path in sorted(args.cases.glob("*.json"))]
    by_layer = {}
    for case in cases:
        by_layer.setdefault(case.layer, []).append(case)
    groups = [sorted(group, key=lambda case: case.sequence_index) for _, group in sorted(by_layer.items())]
    if not groups or any(len(group) != 3 for group in groups):
        raise RuntimeError("expected consecutive groups of three cases")
    shards = {}
    for group in groups:
        for case in group:
            shards.setdefault(case.expert_records[0].shard_path, SafeTensorShard(case.expert_records[0].shard_path))
    rows = []
    try:
        with ThreadPoolExecutor(max_workers=16) as pool:
            for iteration in range(args.warmups + args.pairs):
                order = ("baseline", "union") if iteration % 2 == 0 else ("union", "baseline")
                samples = {}
                for method in order:
                    elapsed, outputs = (_run_baseline(pool, groups, shards) if method == "baseline" else _run_union(pool, groups, shards))
                    reference = np.stack([case.reference_output for group in groups for case in group])
                    if not np.array_equal(np.stack(outputs), reference):
                        raise RuntimeError(f"{method} output differs from captured reference")
                    if iteration >= args.warmups:
                        samples[method] = (elapsed, outputs)
                if iteration >= args.warmups:
                    if not np.array_equal(np.stack(samples["baseline"][1]), np.stack(samples["union"][1])):
                        raise RuntimeError("union direct-array output mismatch")
                    rows.append({"baseline_ms": samples["baseline"][0], "union_ms": samples["union"][0]})
    finally:
        for shard in shards.values(): shard.close()
    baseline = _summary([row["baseline_ms"] for row in rows])
    union = _summary([row["union_ms"] for row in rows])
    result = {"schema": "k3.union_direct_arrays.v1", "groups": len(groups), "pairs": args.pairs,
              "exact": True, "baseline": baseline, "candidate": union,
              "speedup": baseline["median_ms"] / union["median_ms"],
              "decision": "reject",
              "rejection_reason": "diagnostic only: routed_experts uses mx.stack and captured width-3 replay is not a causal/full-depth gate",
              "scope": "diagnostic complete unique expert retrieval plus unchanged per-position routed calculation"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
