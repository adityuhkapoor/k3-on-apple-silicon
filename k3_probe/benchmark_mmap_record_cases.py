#!/usr/bin/env python3
"""ABBA gate for 16 selected record mmaps versus external pread."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import mlx.core as mx
import numpy as np

import external_expert_reader as native
from benchmark_mmap_scalar_cases import DEFAULT_CASES, _memory_snapshot
from benchmark_mmap_scalar_layer import (
    DEFAULT_CHECKPOINT,
    _measure,
    _summary,
    _sync_output,
)
from benchmark_moe_packed import routed_experts
from experiments.capture import load_routed_expert_case
from external_expert_ingestion import _plan_for, external_expert_arrays
from safetensor_reader import SafeTensorShard


REGION_OFFSETS = (0, 5_505_024, 5_849_088, 11_354_112, 11_698_176, 17_203_200)
EXPERT_BYTES = 17_547_264


def _record_mmap_experts(
    shard: SafeTensorShard, records, *, pool=None, prove=False
):
    experts = []
    evidence = []
    prefix = records[0].tensor_names["w1_packed"].split(
        f".{records[0].expert_id}.w1.weight_packed", 1
    )[0]
    plans = [
        _plan_for(shard, record.expert_id, prefix)
        for record in records
    ]
    if pool is None:
        results = [
            native.mmap_expert_record(str(shard.path), plan.absolute_start)
            for plan in plans
        ]
    else:
        futures = {
            pool.submit(
                native.mmap_expert_record,
                str(shard.path),
                plan.absolute_start,
            ): position
            for position, plan in enumerate(plans)
        }
        ordered = [None] * len(plans)
        for future in as_completed(futures):
            ordered[futures[future]] = future.result()
        results = ordered
    for record, plan, result in zip(records, plans, results, strict=True):
        raw = result[:6]
        if prove:
            mapping_base, record_base, mapped_length = result[6:]
            pointers = [native.u8_data_address(value) for value in raw]
            expected = [record_base + offset for offset in REGION_OFFSETS]
            if pointers != expected:
                raise RuntimeError(f"expert {record.expert_id}: hidden mmap copy")
            evidence.append(
                {
                    "expert_id": record.expert_id,
                    "absolute_offset": plan.absolute_start,
                    "mapping_base": mapping_base,
                    "record_base": record_base,
                    "mapping_prefix_bytes": record_base - mapping_base,
                    "mapped_length": mapped_length,
                    "expected_record_bytes": EXPERT_BYTES,
                    "region_pointers": pointers,
                    "no_copy": True,
                }
            )
        experts.append(external_expert_arrays(raw))
    return experts, evidence


def _measure_record(shard, records, pool, latent, scores):
    began = time.perf_counter_ns()
    experts, _ = _record_mmap_experts(shard, records, pool=pool)
    output = routed_experts(latent, experts, scores)
    output_np = _sync_output(output)
    elapsed_ms = (time.perf_counter_ns() - began) / 1e6
    del experts, output
    return elapsed_ms, output_np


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

    memory_before = _memory_snapshot()
    rows = []
    all_pread = []
    all_mmap = []
    maximum_active_delta = 0
    maximum_rss_delta = 0
    with ThreadPoolExecutor(
        max_workers=args.workers, thread_name_prefix="k3-record-mmap-ab"
    ) as pool:
        for case_index, case in enumerate(cases):
            shard = shards[case.expert_records[0].shard_path]
            latent = mx.array(case.hidden_state)
            dummy_mapped = mx.array([0], dtype=mx.uint8)
            mx.eval(latent, dummy_mapped)
            before_proof = _memory_snapshot()
            proof_experts, evidence = _record_mmap_experts(
                shard, case.expert_records, prove=True
            )
            during_proof = _memory_snapshot()
            maximum_active_delta = max(
                maximum_active_delta,
                during_proof["mlx_active_bytes"] - before_proof["mlx_active_bytes"],
            )
            maximum_rss_delta = max(
                maximum_rss_delta,
                during_proof["rss_bytes"] - before_proof["rss_bytes"],
            )
            proof_output = _sync_output(
                routed_experts(latent, proof_experts, case.routing_scores)
            )
            if not np.array_equal(proof_output, case.reference_output):
                raise RuntimeError(f"{case.manifest_path}: proof output mismatch")
            if len(evidence) != 16 or not all(row["no_copy"] for row in evidence):
                raise RuntimeError(f"{case.manifest_path}: no-copy proof failed")
            del proof_experts, proof_output
            gc.collect()
            after_proof = _memory_snapshot()

            for warmup in range(args.warmups):
                order = (
                    ("pread", "mmap")
                    if (case_index + warmup) % 2 == 0
                    else ("mmap", "pread")
                )
                for method in order:
                    if method == "mmap":
                        _, output = _measure_record(
                            shard,
                            case.expert_records,
                            pool,
                            latent,
                            case.routing_scores,
                        )
                    else:
                        _, output = _measure(
                            "pread",
                            mapped=dummy_mapped,
                            shard=shard,
                            records=case.expert_records,
                            pool=pool,
                            latent=latent,
                            scores=case.routing_scores,
                        )
                    if not np.array_equal(output, case.reference_output):
                        raise RuntimeError(f"{method} warmup mismatch")

            samples = {"pread": [], "mmap": []}
            for pair in range(args.pairs):
                order = (
                    ("pread", "mmap")
                    if (case_index + pair) % 2 == 0
                    else ("mmap", "pread")
                )
                for method in order:
                    if method == "mmap":
                        elapsed, output = _measure_record(
                            shard,
                            case.expert_records,
                            pool,
                            latent,
                            case.routing_scores,
                        )
                    else:
                        elapsed, output = _measure(
                            "pread",
                            mapped=dummy_mapped,
                            shard=shard,
                            records=case.expert_records,
                            pool=pool,
                            latent=latent,
                            scores=case.routing_scores,
                        )
                    if not np.array_equal(output, case.reference_output):
                        raise RuntimeError(f"{method} pair {pair} mismatch")
                    samples[method].append(elapsed)
                gc.collect()

            pread = _summary(samples["pread"])
            mmap = _summary(samples["mmap"])
            speedup = pread["median_ms"] / mmap["median_ms"]
            all_pread.extend(samples["pread"])
            all_mmap.extend(samples["mmap"])
            rows.append(
                {
                    "case": str(case.manifest_path),
                    "layer": case.layer,
                    "sequence_index": case.sequence_index,
                    "expert_ids": list(case.expert_ids),
                    "exact_output": True,
                    "no_copy_records": 16,
                    "pointer_evidence": evidence,
                    "memory": {
                        "before_proof": before_proof,
                        "during_16_live_mappings": during_proof,
                        "after_release": after_proof,
                    },
                    "pread_external_scalar": pread,
                    "mmap_record_scalar": mmap,
                    "median_speedup": speedup,
                    "median_improvement_percent": (1 - 1 / speedup) * 100,
                    "decision": "PASS" if speedup >= 1.10 else "STOP",
                }
            )

    memory_after = _memory_snapshot()
    speedups = [row["median_speedup"] for row in rows]
    bounded = maximum_active_delta <= 300 * 1024**2
    all_fast = all(value >= 1.10 for value in speedups)
    result = {
        "schema": "k3.mmap_record_cases_ab.v1",
        "timing_boundary": "selected IDs to synchronized routed output",
        "warmups_per_case": args.warmups,
        "abba_pairs_per_case": args.pairs,
        "strict_exact": True,
        "cases": rows,
        "aggregate": {
            "case_count": len(rows),
            "geometric_mean_speedup": math.exp(
                statistics.fmean(math.log(value) for value in speedups)
            ),
            "median_case_speedup": statistics.median(speedups),
            "pooled_pread": _summary(all_pread),
            "pooled_mmap_record": _summary(all_mmap),
            "all_cases_at_least_10_percent_faster": all_fast,
            "maximum_16_mapping_mlx_active_delta_bytes": maximum_active_delta,
            "maximum_16_mapping_rss_delta_bytes": maximum_rss_delta,
            "bounded_below_300_mib": bounded,
        },
        "process_memory": {
            "before_benchmark": memory_before,
            "after_benchmark": memory_after,
        },
        "decision": (
            "PASS_FOR_DEFAULT_OFF_FULL_DEPTH_GATE"
            if all_fast and bounded
            else "STOP"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **result["aggregate"], "decision": result["decision"]}, indent=2))
    for shard in shards.values():
        shard.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
