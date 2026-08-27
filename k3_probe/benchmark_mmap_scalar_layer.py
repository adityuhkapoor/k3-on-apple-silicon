#!/usr/bin/env python3
"""Isolated gate: mmap-backed scalar routed experts versus external pread.

The shard mapping, safetensors header, thread pool, latent, and routing
weights are prepared outside timing. Each timed operation begins with the
captured selected IDs and ends after the routed output is synchronized.
Production is not modified.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from benchmark_moe_packed import routed_experts
from experiments.capture import load_routed_expert_case
from external_expert_ingestion import external_expert_arrays, read_external_expert
from safetensor_reader import SafeTensorShard

import external_expert_reader as native


DEFAULT_CASE = Path(
    "benchmark_cases/routed_experts/real_2026-07-28/"
    "token_00_id_163584_layer_33.json"
)
DEFAULT_CHECKPOINT = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
PACKED_KEYS = frozenset(("w1_packed", "w2_packed", "w3_packed"))


def _percentile(values: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _summary(values: list[float]) -> dict[str, Any]:
    return {
        "samples_ms": values,
        "median_ms": statistics.median(values),
        "p90_ms": _percentile(values, 90),
        "minimum_ms": min(values),
        "mean_ms": statistics.fmean(values),
        "standard_deviation_ms": statistics.pstdev(values),
    }


def _sync_output(output: mx.array) -> np.ndarray:
    mx.eval(output)
    return np.asarray(output).copy()


def _mmap_experts(
    mapped: mx.array,
    shard: SafeTensorShard,
    records,
    *,
    verify_pointers: bool = False,
) -> tuple[list[dict[str, mx.array]], list[dict[str, Any]]]:
    experts: list[dict[str, mx.array]] = []
    evidence: list[dict[str, Any]] = []
    for record in records:
        arrays: dict[str, mx.array] = {}
        for key, name in record.tensor_names.items():
            info = shard.info(name)
            absolute_start = shard.data_start + info.start
            absolute_end = shard.data_start + info.end
            if absolute_start % 8 or absolute_end % 8:
                raise RuntimeError(f"{name} is not aligned to mmap row boundaries")
            raw = mapped[absolute_start // 8 : absolute_end // 8].reshape(info.shape)
            if verify_pointers:
                mx.eval(raw)
                address = native.u8_data_address(raw)
                expected_address = native.u8_data_address(mapped) + absolute_start
                if address != expected_address:
                    raise RuntimeError(
                        f"hidden copy for {name}: "
                        f"{address:#x} != {expected_address:#x}"
                    )
                evidence.append(
                    {
                        "expert_id": record.expert_id,
                        "tensor": key,
                        "absolute_offset": absolute_start,
                        "actual_pointer": address,
                        "expected_pointer": expected_address,
                        "no_copy": True,
                    }
                )
            arrays[key] = raw.view(mx.uint32) if key in PACKED_KEYS else raw
        experts.append(arrays)
    return experts, evidence


def _pread_experts(
    pool: ThreadPoolExecutor,
    shard: SafeTensorShard,
    records,
) -> list[dict[str, mx.array]]:
    futures = {
        pool.submit(
            read_external_expert,
            shard,
            record.expert_id,
            record.tensor_names["w1_packed"].split(
                f".{record.expert_id}.w1.weight_packed", 1
            )[0],
        ): position
        for position, record in enumerate(records)
    }
    ordered: list[dict[str, mx.array] | None] = [None] * len(records)
    for future in as_completed(futures):
        ordered[futures[future]] = external_expert_arrays(future.result())
    return [value for value in ordered if value is not None]


def _measure(
    method: str,
    *,
    mapped: mx.array,
    shard: SafeTensorShard,
    records,
    pool: ThreadPoolExecutor,
    latent: mx.array,
    scores: np.ndarray,
) -> tuple[float, np.ndarray]:
    began = time.perf_counter_ns()
    if method == "mmap":
        experts, _ = _mmap_experts(mapped, shard, records)
    else:
        experts = _pread_experts(pool, shard, records)
    output = routed_experts(latent, experts, scores)
    output_np = _sync_output(output)
    elapsed_ms = (time.perf_counter_ns() - began) / 1e6
    del experts, output
    return elapsed_ms, output_np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pairs < 50:
        parser.error("--pairs must be at least 50")

    case = load_routed_expert_case(
        args.case, checkpoint_root=args.checkpoint_root
    )
    paths = {record.shard_path for record in case.expert_records}
    if len(paths) != 1:
        raise RuntimeError("this isolated mmap gate requires one shard per case")
    shard_path = paths.pop()
    shard = SafeTensorShard(shard_path)
    mapped, mmap_base, mlx_base, file_size = native.mmap_shard_u8(str(shard_path))
    if mmap_base != mlx_base:
        raise RuntimeError("whole-shard mmap was copied before slicing")

    latent = mx.array(case.hidden_state)
    mx.eval(latent)
    # Resolve once solely for mandatory no-copy evidence. Timed mmap iterations
    # repeat selected-ID-to-view resolution.
    proof_experts, pointer_evidence = _mmap_experts(
        mapped, shard, case.expert_records, verify_pointers=True
    )
    proof_output = _sync_output(
        routed_experts(latent, proof_experts, case.routing_scores)
    )
    if not np.array_equal(proof_output, case.reference_output):
        raise RuntimeError("mmap output differs from captured production output")
    del proof_experts, proof_output

    samples = {"pread": [], "mmap": []}
    with ThreadPoolExecutor(
        max_workers=args.workers, thread_name_prefix="k3-mmap-ab"
    ) as pool:
        for index in range(args.warmups):
            order = ("pread", "mmap") if index % 2 == 0 else ("mmap", "pread")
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
                    raise RuntimeError(f"{method} warmup output mismatch")
        for pair in range(args.pairs):
            # ABBA across adjacent pairs.
            order = ("pread", "mmap") if pair % 2 == 0 else ("mmap", "pread")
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
                        f"{method} output mismatch at measured pair {pair}"
                    )
                samples[method].append(elapsed_ms)
            gc.collect()

    pread = _summary(samples["pread"])
    mmap = _summary(samples["mmap"])
    speedup = pread["median_ms"] / mmap["median_ms"]
    result = {
        "schema": "k3.mmap_scalar_layer_ab.v1",
        "case": str(args.case),
        "layer": case.layer,
        "expert_ids": list(case.expert_ids),
        "advice": "NONE",
        "warmups": args.warmups,
        "abba_pairs": args.pairs,
        "timing_boundary": "selected IDs to synchronized routed output",
        "mapping_outside_timer": True,
        "exact_output": True,
        "pointer_evidence": {
            "mmap_base": mmap_base,
            "mlx_base": mlx_base,
            "file_size": file_size,
            "tensor_views_checked": len(pointer_evidence),
            "all_no_copy": all(row["no_copy"] for row in pointer_evidence),
            "views": pointer_evidence,
        },
        "pread_external_scalar": pread,
        "mmap_scalar": mmap,
        "median_speedup": speedup,
        "median_improvement_percent": (1.0 - 1.0 / speedup) * 100.0,
        "decision": "PROMOTE" if speedup >= 1.10 else "STOP",
    }
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    shard.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
