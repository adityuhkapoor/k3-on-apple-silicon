#!/usr/bin/env python3
"""Atomic K3 router profile, isolated from lazy upstream graph execution."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_moe import load_bf16
from benchmark_multilayer import sort_and_truncate_route
from safetensor_reader import SafeTensorShard


CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
DEFAULT_OUTPUT = Path("benchmark_results/router_atomic_2026-07-28.json")


def _summary(values: list[float]) -> dict:
    return {
        "median_ms": statistics.median(values),
        "mean_ms": statistics.fmean(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples_ms": values,
    }


def _cpu_route(
    hidden: mx.array,
    gate: mx.array,
    correction_np: np.ndarray,
    *,
    cached_gate32: mx.array | None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    times: dict[str, float] = {}
    started = time.perf_counter_ns()
    gate32 = cached_gate32 if cached_gate32 is not None else gate.astype(mx.float32)
    scores = mx.sigmoid(hidden.astype(mx.float32) @ mx.transpose(gate32))
    times["graph_construction_ms"] = (time.perf_counter_ns() - started) / 1e6

    started = time.perf_counter_ns()
    mx.eval(scores)
    times["gate_matmul_sigmoid_eval_ms"] = (time.perf_counter_ns() - started) / 1e6

    started = time.perf_counter_ns()
    scores_np = np.asarray(scores)
    times["scores_readback_ms"] = (time.perf_counter_ns() - started) / 1e6

    started = time.perf_counter_ns()
    corrected_np = scores_np + correction_np
    times["correction_add_ms"] = (time.perf_counter_ns() - started) / 1e6

    started = time.perf_counter_ns()
    chosen = np.argpartition(corrected_np, -16)[-16:]
    times["numpy_argpartition_ms"] = (time.perf_counter_ns() - started) / 1e6

    started = time.perf_counter_ns()
    weights = scores_np[chosen]
    weights /= weights.sum() + 1e-20
    times["gather_normalize_ms"] = (time.perf_counter_ns() - started) / 1e6

    started = time.perf_counter_ns()
    sorted_ids, sorted_weights, _top_k, _compute_ids, _compute_weights = (
        sort_and_truncate_route(chosen, weights, 16)
    )
    times["report_sort_ms"] = (time.perf_counter_ns() - started) / 1e6
    times["total_ms"] = sum(times.values())
    return times, chosen, weights, sorted_ids


def _gpu_partition(
    hidden: mx.array,
    gate32: mx.array,
    correction: mx.array,
) -> tuple[float, np.ndarray]:
    started = time.perf_counter_ns()
    scores = mx.sigmoid(hidden.astype(mx.float32) @ mx.transpose(gate32))
    chosen = mx.argpartition(scores + correction, -16)[-16:]
    mx.eval(chosen)
    chosen_np = np.asarray(chosen)
    return (time.perf_counter_ns() - started) / 1e6, chosen_np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", default="1,10,30,60,92")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    mx.set_default_device(mx.gpu)
    layers = [int(value) for value in args.layers.split(",")]
    rng = np.random.default_rng(20260728)
    hidden = mx.array(rng.standard_normal(7168, dtype=np.float32), dtype=mx.float16)
    mx.eval(hidden)
    document = {"configuration": vars(args) | {"layers": layers}, "layers": []}

    for layer in layers:
        path = CACHE / f"model-{layer + 1:05d}-of-000096.safetensors"
        shard = SafeTensorShard(path)
        prefix = f"language_model.model.layers.{layer}.block_sparse_moe.gate"
        gate = load_bf16(shard, f"{prefix}.weight")
        correction = mx.array(
            shard.numpy(f"{prefix}.e_score_correction_bias"), dtype=mx.float32
        )
        gate32 = gate.astype(mx.float32)
        mx.eval(gate32, correction)
        correction_np = np.asarray(correction)

        rows = {"cast_each_time": [], "cached_gate32": []}
        exact = True
        gpu_same_set = True
        gpu_same_order = True
        gpu_ms = []
        total = args.warmup + args.iterations
        for iteration in range(total):
            uncached, chosen, weights, sorted_ids = _cpu_route(
                hidden, gate, correction_np, cached_gate32=None
            )
            cached, cached_chosen, cached_weights, cached_sorted = _cpu_route(
                hidden, gate, correction_np, cached_gate32=gate32
            )
            partition_ms, gpu_chosen = _gpu_partition(hidden, gate32, correction)
            exact &= (
                np.array_equal(chosen, cached_chosen)
                and np.array_equal(weights, cached_weights)
                and np.array_equal(sorted_ids, cached_sorted)
            )
            gpu_same_set &= set(gpu_chosen.tolist()) == set(chosen.tolist())
            gpu_same_order &= np.array_equal(gpu_chosen, chosen)
            if iteration >= args.warmup:
                rows["cast_each_time"].append(uncached)
                rows["cached_gate32"].append(cached)
                gpu_ms.append(partition_ms)

        keys = tuple(rows["cast_each_time"][0])
        layer_result = {
            "layer": layer,
            "gate_shape": list(gate.shape),
            "gate_fp16_bytes": gate.size * gate.itemsize,
            "gate_fp32_bytes": gate32.size * gate32.itemsize,
            "cached_gate32_exact": exact,
            "gpu_argpartition_same_selected_set": gpu_same_set,
            "gpu_argpartition_same_order": gpu_same_order,
            "cast_each_time": {
                key: _summary([row[key] for row in rows["cast_each_time"]])
                for key in keys
            },
            "cached_gate32": {
                key: _summary([row[key] for row in rows["cached_gate32"]])
                for key in keys
            },
            "gpu_argpartition_total": _summary(gpu_ms),
        }
        document["layers"].append(layer_result)
        print(
            f"layer={layer} cast={layer_result['cast_each_time']['total_ms']['median_ms']:.3f}ms "
            f"cached32={layer_result['cached_gate32']['total_ms']['median_ms']:.3f}ms "
            f"gpu_partition={layer_result['gpu_argpartition_total']['median_ms']:.3f}ms "
            f"exact={exact} gpu_order={gpu_same_order}"
        )
        del gate32, gate, correction
        shard.close()
        gc.collect()
        mx.clear_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
