#!/usr/bin/env python3
"""12-case ABBA gate for direct grouped ingestion.

Skips without writing an artifact until ``GroupedExpertBatch`` exists.
Production is not modified.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

import external_expert_reader as native
from benchmark_mmap_scalar_cases import DEFAULT_CASES, _memory_snapshot
from benchmark_mmap_scalar_layer import (
    DEFAULT_CHECKPOINT,
    _pread_experts,
    _summary,
    _sync_output,
)
from benchmark_moe_packed import routed_experts, situ
from experiments.capture import load_routed_expert_case
from external_expert_ingestion import _plan_for
from safetensor_reader import SafeTensorShard


def _grouped_compute(latent, grouped_u8, scores):
    packed = [
        value.view(mx.uint32) if index in (0, 2, 4) else value
        for index, value in enumerate(grouped_u8)
    ]
    latent32 = latent if latent.dtype == mx.float32 else latent.astype(mx.float32)
    inputs = mx.broadcast_to(latent32, (16, 1, latent32.shape[-1]))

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
    down = projection(situ(gate, up), 2, 3)[:, 0, :]
    return mx.sum(
        down * mx.array(scores, dtype=mx.float32)[:, None],
        axis=0,
    )


def _fill_arguments(shard, records):
    prefix = records[0].tensor_names["w1_packed"].split(
        f".{records[0].expert_id}.w1.weight_packed", 1
    )[0]
    return (
        [shard.fileno()] * 16,
        [_plan_for(shard, record.expert_id, prefix).absolute_start for record in records],
    )


def _measure_grouped(batch, fds, offsets, latent, scores):
    total_started = time.perf_counter_ns()
    began = time.perf_counter_ns()
    generation = batch.fill(fds, offsets)
    fill_ms = (time.perf_counter_ns() - began) / 1e6
    began = time.perf_counter_ns()
    output = _grouped_compute(latent, batch.arrays(), scores)
    output_np = _sync_output(output)
    compute_ms = (time.perf_counter_ns() - began) / 1e6
    return (time.perf_counter_ns() - total_started) / 1e6, output_np, {
        "fill_ms": fill_ms,
        "compute_sync_ms": compute_ms,
        "generation": generation,
    }


def _measure_pread(pool, shard, records, latent, scores):
    total_started = time.perf_counter_ns()
    began = time.perf_counter_ns()
    experts = _pread_experts(pool, shard, records)
    read_ms = (time.perf_counter_ns() - began) / 1e6
    began = time.perf_counter_ns()
    output = routed_experts(latent, experts, scores)
    output_np = _sync_output(output)
    compute_ms = (time.perf_counter_ns() - began) / 1e6
    return (time.perf_counter_ns() - total_started) / 1e6, output_np, {
        "read_views_ms": read_ms,
        "compute_sync_ms": compute_ms,
    }


def _stage_summary(samples):
    return {
        key: _summary([sample[key] for sample in samples])
        for key in samples[0]
        if key != "generation"
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grouped_type = getattr(native, "GroupedExpertBatch", None)
    if grouped_type is None:
        print("SKIP: GroupedExpertBatch native API is not implemented")
        return 0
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
    memory_before_allocation = _memory_snapshot()
    batch = grouped_type()
    allocation_memory = _memory_snapshot()

    rows = []
    pooled = {"pread": [], "grouped": []}
    with ThreadPoolExecutor(
        max_workers=args.workers, thread_name_prefix="k3-grouped-ab"
    ) as pool:
        for case_index, case in enumerate(cases):
            shard = shards[case.expert_records[0].shard_path]
            fds, offsets = _fill_arguments(shard, case.expert_records)
            latent = mx.array(case.hidden_state)
            mx.eval(latent)
            first_started = time.perf_counter_ns()
            batch.fill(fds, offsets)
            first_output = _grouped_compute(latent, batch.arrays(), case.routing_scores)
            first_np = _sync_output(first_output)
            first_use_ms = (time.perf_counter_ns() - first_started) / 1e6
            if not np.array_equal(first_np, case.reference_output):
                raise RuntimeError(f"{case.manifest_path}: grouped output mismatch")

            for warmup in range(args.warmups):
                order = ("pread", "grouped") if (case_index + warmup) % 2 == 0 else ("grouped", "pread")
                for method in order:
                    if method == "grouped":
                        _, output, _ = _measure_grouped(batch, fds, offsets, latent, case.routing_scores)
                    else:
                        _, output, _ = _measure_pread(pool, shard, case.expert_records, latent, case.routing_scores)
                    if not np.array_equal(output, case.reference_output):
                        raise RuntimeError(f"{method} warmup mismatch")

            totals = {"pread": [], "grouped": []}
            stages = {"pread": [], "grouped": []}
            for pair in range(args.pairs):
                order = ("pread", "grouped") if (case_index + pair) % 2 == 0 else ("grouped", "pread")
                for method in order:
                    if method == "grouped":
                        elapsed, output, stage = _measure_grouped(batch, fds, offsets, latent, case.routing_scores)
                    else:
                        elapsed, output, stage = _measure_pread(pool, shard, case.expert_records, latent, case.routing_scores)
                    if not np.array_equal(output, case.reference_output):
                        raise RuntimeError(f"{method} pair {pair} mismatch")
                    totals[method].append(elapsed)
                    stages[method].append(stage)
            pread = _summary(totals["pread"])
            grouped = _summary(totals["grouped"])
            speedup = pread["median_ms"] / grouped["median_ms"]
            pooled["pread"].extend(totals["pread"])
            pooled["grouped"].extend(totals["grouped"])
            rows.append({
                "case": str(case.manifest_path),
                "layer": case.layer,
                "sequence_index": case.sequence_index,
                "first_use_ms": first_use_ms,
                "exact_output": True,
                "pread": pread,
                "direct_grouped": grouped,
                "pread_stages": _stage_summary(stages["pread"]),
                "direct_grouped_stages": _stage_summary(stages["grouped"]),
                "median_speedup": speedup,
                "decision": "PASS" if speedup >= 1.10 else "STOP",
            })

    speedups = [row["median_speedup"] for row in rows]
    all_fast = all(value >= 1.10 for value in speedups)
    memory_after_benchmark = _memory_snapshot()
    result = {
        "schema": "k3.direct_grouped_ingestion_ab.v1",
        "timing_boundary": "selected IDs through fill, grouped compute, synchronized output",
        "warmups_per_case": args.warmups,
        "abba_pairs_per_case": args.pairs,
        "cases": rows,
        "aggregate": {
            "geometric_mean_speedup": math.exp(statistics.fmean(math.log(value) for value in speedups)),
            "median_case_speedup": statistics.median(speedups),
            "pooled_pread": _summary(pooled["pread"]),
            "pooled_direct_grouped": _summary(pooled["grouped"]),
            "all_cases_at_least_10_percent_faster": all_fast,
        },
        "memory": {
            "before_grouped_allocation": memory_before_allocation,
            "after_grouped_allocation": allocation_memory,
            "after_benchmark": memory_after_benchmark,
        },
        "grouped_native_stats": dict(batch.stats()),
        "external_pread_stats": dict(native.stats()),
        "decision": "PROMOTE_TO_FULL_DEPTH" if all_fast else "STOP",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **result["aggregate"], "decision": result["decision"]}, indent=2))
    for shard in shards.values():
        shard.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
