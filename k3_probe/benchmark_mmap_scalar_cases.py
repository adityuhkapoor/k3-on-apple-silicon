#!/usr/bin/env python3
"""Multi-case validation gate for no-copy mmap-backed routed experts."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

import external_expert_reader as native
from benchmark_mmap_scalar_layer import (
    DEFAULT_CHECKPOINT,
    _measure,
    _mmap_experts,
    _summary,
    _sync_output,
)
from benchmark_moe_packed import routed_experts
from experiments.capture import load_routed_expert_case
from safetensor_reader import SafeTensorShard


DEFAULT_CASES = Path("benchmark_cases/routed_experts/real_2026-07-28")


def _memory_snapshot() -> dict[str, int]:
    fields = subprocess.check_output(
        ("ps", "-o", "rss=,vsz=", "-p", str(os.getpid())),
        text=True,
    ).split()
    rss_kib, vms_kib = (int(value) for value in fields)
    return {
        "rss_bytes": rss_kib * 1024,
        "vms_bytes": vms_kib * 1024,
        "mlx_active_bytes": int(mx.get_active_memory()),
        "mlx_peak_bytes": int(mx.get_peak_memory()),
        "mlx_cache_bytes": int(mx.get_cache_memory()),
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
        raise RuntimeError(f"expected 8-12 captured cases, found {len(manifests)}")
    cases = [
        load_routed_expert_case(path, checkpoint_root=args.checkpoint_root)
        for path in manifests
    ]

    memory_before_mapping = _memory_snapshot()
    shards: dict[Path, SafeTensorShard] = {}
    mappings: dict[Path, mx.array] = {}
    mapping_metadata: dict[Path, dict[str, int]] = {}
    # Every whole-shard mapping is established before any timed case.
    for case in cases:
        paths = {record.shard_path for record in case.expert_records}
        if len(paths) != 1:
            raise RuntimeError(f"{case.manifest_path}: experts span shards")
        path = paths.pop()
        if path in mappings:
            continue
        shard = SafeTensorShard(path)
        mapped, mmap_base, mlx_base, file_size = native.mmap_shard_u8(str(path))
        if mmap_base != mlx_base:
            raise RuntimeError(f"{path}: whole-shard mapping was copied")
        shards[path] = shard
        mappings[path] = mapped
        mapping_metadata[path] = {
            "mmap_base": mmap_base,
            "mlx_base": mlx_base,
            "file_size": file_size,
        }
    memory_after_mapping = _memory_snapshot()

    rows = []
    all_pread_samples: list[float] = []
    all_mmap_samples: list[float] = []
    with ThreadPoolExecutor(
        max_workers=args.workers, thread_name_prefix="k3-mmap-cases"
    ) as pool:
        for case_index, case in enumerate(cases):
            path = case.expert_records[0].shard_path
            shard = shards[path]
            mapped = mappings[path]
            latent = mx.array(case.hidden_state)
            mx.eval(latent)

            proof_experts, evidence = _mmap_experts(
                mapped,
                shard,
                case.expert_records,
                verify_pointers=True,
            )
            proof_output = _sync_output(
                routed_experts(latent, proof_experts, case.routing_scores)
            )
            if not np.array_equal(proof_output, case.reference_output):
                raise RuntimeError(
                    f"{case.manifest_path}: mmap proof output mismatch"
                )
            if len(evidence) != 96 or not all(row["no_copy"] for row in evidence):
                raise RuntimeError(
                    f"{case.manifest_path}: incomplete no-copy evidence"
                )
            del proof_experts, proof_output

            for warmup in range(args.warmups):
                order = (
                    ("pread", "mmap")
                    if (case_index + warmup) % 2 == 0
                    else ("mmap", "pread")
                )
                for method in order:
                    _, output = _measure(
                        method,
                        mapped=mapped,
                        shard=shard,
                        records=case.expert_records,
                        pool=pool,
                        latent=latent,
                        scores=case.routing_scores,
                    )
                    if not np.array_equal(output, case.reference_output):
                        raise RuntimeError(
                            f"{case.manifest_path}: {method} warmup mismatch"
                        )

            samples = {"pread": [], "mmap": []}
            for pair in range(args.pairs):
                order = (
                    ("pread", "mmap")
                    if (case_index + pair) % 2 == 0
                    else ("mmap", "pread")
                )
                for method in order:
                    elapsed_ms, output = _measure(
                        method,
                        mapped=mapped,
                        shard=shard,
                        records=case.expert_records,
                        pool=pool,
                        latent=latent,
                        scores=case.routing_scores,
                    )
                    if not np.array_equal(output, case.reference_output):
                        raise RuntimeError(
                            f"{case.manifest_path}: {method} pair {pair} mismatch"
                        )
                    samples[method].append(elapsed_ms)
                gc.collect()

            pread = _summary(samples["pread"])
            mmap = _summary(samples["mmap"])
            speedup = pread["median_ms"] / mmap["median_ms"]
            all_pread_samples.extend(samples["pread"])
            all_mmap_samples.extend(samples["mmap"])
            rows.append(
                {
                    "case": str(case.manifest_path),
                    "capture_hash": case.capture_hash,
                    "layer": case.layer,
                    "token_index": case.token_index,
                    "sequence_index": case.sequence_index,
                    "expert_ids": list(case.expert_ids),
                    "exact_output": True,
                    "no_copy_tensor_views": len(evidence),
                    "pointer_evidence": {
                        "first": evidence[0],
                        "last": evidence[-1],
                    },
                    "pread_external_scalar": pread,
                    "mmap_scalar": mmap,
                    "median_speedup": speedup,
                    "median_improvement_percent": (1.0 - 1.0 / speedup) * 100.0,
                    "decision": "PASS" if speedup >= 1.10 else "STOP",
                }
            )

    memory_after_benchmark = _memory_snapshot()
    speedups = [row["median_speedup"] for row in rows]
    aggregate = {
        "case_count": len(rows),
        "measurement_count_per_method": len(all_pread_samples),
        "all_cases_exact": all(row["exact_output"] for row in rows),
        "all_views_no_copy": all(row["no_copy_tensor_views"] == 96 for row in rows),
        "all_cases_at_least_10_percent_faster": all(
            row["median_speedup"] >= 1.10 for row in rows
        ),
        "geometric_mean_speedup": math.exp(
            statistics.fmean(math.log(value) for value in speedups)
        ),
        "median_case_speedup": statistics.median(speedups),
        "pooled_pread": _summary(all_pread_samples),
        "pooled_mmap": _summary(all_mmap_samples),
        "sum_of_case_medians": {
            "pread_ms": sum(row["pread_external_scalar"]["median_ms"] for row in rows),
            "mmap_ms": sum(row["mmap_scalar"]["median_ms"] for row in rows),
        },
    }
    aggregate["sum_of_case_medians"]["speedup"] = (
        aggregate["sum_of_case_medians"]["pread_ms"]
        / aggregate["sum_of_case_medians"]["mmap_ms"]
    )
    mapping_active_delta = (
        memory_after_mapping["mlx_active_bytes"]
        - memory_before_mapping["mlx_active_bytes"]
    )
    if not aggregate["all_cases_at_least_10_percent_faster"]:
        decision = "STOP_PERFORMANCE"
    elif mapping_active_delta > 8 * 1024**3:
        decision = "PERFORMANCE_PASS_RESIDENCY_BLOCKS_FULL_DEPTH"
    else:
        decision = "PROMOTE_TO_DEFAULT_OFF_FULL_DEPTH"
    result = {
        "schema": "k3.mmap_scalar_cases_ab.v1",
        "advice": "NONE",
        "mapping_outside_timer": True,
        "timing_boundary": "selected IDs to synchronized routed output",
        "warmups_per_case": args.warmups,
        "abba_pairs_per_case": args.pairs,
        "mapping_count": len(mappings),
        "mapped_shards": {
            str(path): metadata for path, metadata in mapping_metadata.items()
        },
        "memory": {
            "before_mapping": memory_before_mapping,
            "after_mapping": memory_after_mapping,
            "after_benchmark": memory_after_benchmark,
            "mapping_rss_delta_bytes": (
                memory_after_mapping["rss_bytes"] - memory_before_mapping["rss_bytes"]
            ),
            "mapping_mlx_active_delta_bytes": mapping_active_delta,
            "benchmark_rss_delta_bytes": (
                memory_after_benchmark["rss_bytes"]
                - memory_after_mapping["rss_bytes"]
            ),
            "note": (
                "Whole-file mappings reserve virtual address space; RSS grows "
                "only as selected file-backed pages are faulted. Native pread "
                "also retains its bounded 16-record buffer pool."
            ),
        },
        "cases": rows,
        "aggregate": aggregate,
        "decision": decision,
        "next_gate": (
            "Map only selected expert record ranges so MLX accounts roughly "
            "16 records rather than whole 16-17 GB shards."
            if decision == "PERFORMANCE_PASS_RESIDENCY_BLOCKS_FULL_DEPTH"
            else None
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "decision": decision,
                "aggregate": aggregate,
                "memory": result["memory"],
            },
            indent=2,
        )
    )
    for shard in shards.values():
        shard.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
