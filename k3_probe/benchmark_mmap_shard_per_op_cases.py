#!/usr/bin/env python3
"""Last mmap geometry gate: one whole-shard registration per operation."""

from __future__ import annotations

import argparse
import gc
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
    _mmap_experts,
    _pread_experts,
    _summary,
    _sync_output,
)
from benchmark_moe_packed import routed_experts
from experiments.capture import load_routed_expert_case
from safetensor_reader import SafeTensorShard


def _measure_mmap(shard, records, latent, scores):
    total_started = time.perf_counter_ns()
    began = time.perf_counter_ns()
    mapped, mmap_base, mlx_base, file_size = native.mmap_shard_u8(str(shard.path))
    mapping_ms = (time.perf_counter_ns() - began) / 1e6
    if mmap_base != mlx_base:
        raise RuntimeError("whole-shard mapping was copied")

    began = time.perf_counter_ns()
    experts, _ = _mmap_experts(mapped, shard, records)
    view_ms = (time.perf_counter_ns() - began) / 1e6
    began = time.perf_counter_ns()
    output = routed_experts(latent, experts, scores)
    output_np = _sync_output(output)
    compute_ms = (time.perf_counter_ns() - began) / 1e6
    del experts, output, mapped
    release_ms = (time.perf_counter_ns() - began) / 1e6 - compute_ms
    total_ms = (time.perf_counter_ns() - total_started) / 1e6
    return total_ms, output_np, {
        "mapping_registration_ms": mapping_ms,
        "view_resolution_ms": view_ms,
        "compute_sync_ms": compute_ms,
        "release_ms": max(0.0, release_ms),
        "file_size": file_size,
    }


def _measure_pread(pool, shard, records, latent, scores):
    total_started = time.perf_counter_ns()
    began = time.perf_counter_ns()
    experts = _pread_experts(pool, shard, records)
    retrieval_ms = (time.perf_counter_ns() - began) / 1e6
    began = time.perf_counter_ns()
    output = routed_experts(latent, experts, scores)
    output_np = _sync_output(output)
    compute_ms = (time.perf_counter_ns() - began) / 1e6
    del experts, output
    total_ms = (time.perf_counter_ns() - total_started) / 1e6
    return total_ms, output_np, {
        "retrieval_views_ms": retrieval_ms,
        "compute_sync_ms": compute_ms,
    }


def _stage_summary(samples):
    keys = samples[0]
    return {
        key: _summary([sample[key] for sample in samples])
        for key in keys
        if key != "file_size"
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

    process_before = _memory_snapshot()
    rows = []
    pooled = {"pread": [], "mmap": []}
    max_active_delta = 0
    max_rss_delta = 0
    with ThreadPoolExecutor(
        max_workers=args.workers, thread_name_prefix="k3-shard-mmap-ab"
    ) as pool:
        for case_index, case in enumerate(cases):
            shard = shards[case.expert_records[0].shard_path]
            latent = mx.array(case.hidden_state)
            mx.eval(latent)

            before = _memory_snapshot()
            mapped, mmap_base, mlx_base, _ = native.mmap_shard_u8(str(shard.path))
            proof_experts, evidence = _mmap_experts(
                mapped, shard, case.expert_records, verify_pointers=True
            )
            during_mapping = _memory_snapshot()
            proof_output = _sync_output(
                routed_experts(latent, proof_experts, case.routing_scores)
            )
            during_compute = _memory_snapshot()
            if mmap_base != mlx_base or not np.array_equal(
                proof_output, case.reference_output
            ):
                raise RuntimeError(f"{case.manifest_path}: proof mismatch")
            if len(evidence) != 96:
                raise RuntimeError("incomplete no-copy evidence")
            del proof_experts, proof_output, mapped
            gc.collect()
            after_release = _memory_snapshot()
            max_active_delta = max(
                max_active_delta,
                during_mapping["mlx_active_bytes"] - before["mlx_active_bytes"],
            )
            max_rss_delta = max(
                max_rss_delta,
                during_compute["rss_bytes"] - before["rss_bytes"],
            )
            if after_release["mlx_active_bytes"] - before["mlx_active_bytes"] > 1 << 20:
                raise RuntimeError("whole-shard MLX active memory did not release")

            for warmup in range(args.warmups):
                order = (
                    ("pread", "mmap")
                    if (case_index + warmup) % 2 == 0
                    else ("mmap", "pread")
                )
                for method in order:
                    if method == "mmap":
                        _, output, _ = _measure_mmap(
                            shard, case.expert_records, latent, case.routing_scores
                        )
                    else:
                        _, output, _ = _measure_pread(
                            pool, shard, case.expert_records, latent, case.routing_scores
                        )
                    if not np.array_equal(output, case.reference_output):
                        raise RuntimeError(f"{method} warmup mismatch")

            totals = {"pread": [], "mmap": []}
            stages = {"pread": [], "mmap": []}
            for pair in range(args.pairs):
                order = (
                    ("pread", "mmap")
                    if (case_index + pair) % 2 == 0
                    else ("mmap", "pread")
                )
                for method in order:
                    if method == "mmap":
                        elapsed, output, stage = _measure_mmap(
                            shard, case.expert_records, latent, case.routing_scores
                        )
                    else:
                        elapsed, output, stage = _measure_pread(
                            pool, shard, case.expert_records, latent, case.routing_scores
                        )
                    if not np.array_equal(output, case.reference_output):
                        raise RuntimeError(f"{method} pair {pair} mismatch")
                    totals[method].append(elapsed)
                    stages[method].append(stage)
                gc.collect()
            pread = _summary(totals["pread"])
            mmap = _summary(totals["mmap"])
            speedup = pread["median_ms"] / mmap["median_ms"]
            pooled["pread"].extend(totals["pread"])
            pooled["mmap"].extend(totals["mmap"])
            rows.append(
                {
                    "case": str(case.manifest_path),
                    "layer": case.layer,
                    "sequence_index": case.sequence_index,
                    "exact_output": True,
                    "no_copy_views": 96,
                    "memory": {
                        "before": before,
                        "during_mapping": during_mapping,
                        "during_compute": during_compute,
                        "after_release": after_release,
                    },
                    "pread": pread,
                    "mmap_whole_shard_per_op": mmap,
                    "pread_stages": _stage_summary(stages["pread"]),
                    "mmap_stages": _stage_summary(stages["mmap"]),
                    "median_speedup": speedup,
                    "decision": "PASS" if speedup >= 1.10 else "STOP",
                }
            )

    speedups = [row["median_speedup"] for row in rows]
    all_fast = all(value >= 1.10 for value in speedups)
    process_after = _memory_snapshot()
    result = {
        "schema": "k3.mmap_shard_per_op_cases_ab.v1",
        "timing_boundary": (
            "selected IDs through shard mapping, view resolution, scalar "
            "compute, sync, and owner release"
        ),
        "warmups_per_case": args.warmups,
        "abba_pairs_per_case": args.pairs,
        "cases": rows,
        "aggregate": {
            "geometric_mean_speedup": math.exp(
                statistics.fmean(math.log(value) for value in speedups)
            ),
            "median_case_speedup": statistics.median(speedups),
            "pooled_pread": _summary(pooled["pread"]),
            "pooled_mmap": _summary(pooled["mmap"]),
            "all_cases_at_least_10_percent_faster": all_fast,
            "maximum_mlx_active_delta_bytes": max_active_delta,
            "maximum_rss_delta_bytes": max_rss_delta,
        },
        "process_memory": {
            "before": process_before,
            "after": process_after,
        },
        "decision": "PASS" if all_fast else "REJECT_MMAP_FAMILY",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **result["aggregate"], "decision": result["decision"]}, indent=2))
    for shard in shards.values():
        shard.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
