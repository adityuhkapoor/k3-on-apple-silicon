#!/usr/bin/env python3
"""Validate and benchmark one real K3 KDA or MLA attention sublayer."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_multilayer import CACHE, load_attention
from kda import KDAState, kda_step, rms_norm
from mla import MLAState, mla_step
from safetensor_reader import SafeTensorShard


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()
    shard_path = args.cache / f"model-{args.layer + 1:05d}-of-000096.safetensors"
    shard = SafeTensorShard(shard_path)
    prefix = f"language_model.model.layers.{args.layer}"
    load_started = time.perf_counter()
    kind, weights = load_attention(shard, prefix)
    load_ms = (time.perf_counter() - load_started) * 1000
    rng = np.random.default_rng(20260727 + args.layer)
    hidden = mx.array(rng.standard_normal(7168), dtype=mx.float16)
    state = KDAState.zeros() if kind == "kda" else MLAState.empty()
    step = kda_step if kind == "kda" else mla_step

    first_started = time.perf_counter()
    first, next_state = step(hidden, weights, state)
    state_arrays = (
        [next_state.recurrent]
        if kind == "kda"
        else [next_state.keys, next_state.values]
    )
    mx.eval(first, *state_arrays)
    first_ms = (time.perf_counter() - first_started) * 1000
    for _ in range(args.warmup):
        output, warm_state = step(hidden, weights, state)
        warm_arrays = (
            [warm_state.recurrent]
            if kind == "kda"
            else [warm_state.keys, warm_state.values]
        )
        mx.eval(output, *warm_arrays)
    samples = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        output, warm_state = step(hidden, weights, state)
        warm_arrays = (
            [warm_state.recurrent]
            if kind == "kda"
            else [warm_state.keys, warm_state.values]
        )
        mx.eval(output, *warm_arrays)
        samples.append((time.perf_counter() - started) * 1000)
    second_hidden = mx.array(rng.standard_normal(7168), dtype=mx.float16)
    second, second_state = step(second_hidden, weights, next_state)
    second_without_history, _ = step(second_hidden, weights, state)
    second_arrays = (
        [second_state.recurrent]
        if kind == "kda"
        else [second_state.keys, second_state.values]
    )
    mx.eval(second, second_without_history, *second_arrays)
    first_np = np.asarray(first)
    second_np = np.asarray(second)
    second_without_history_np = np.asarray(second_without_history)
    first_token_oracle_error = None
    if kind == "mla":
        compressed = hidden @ mx.transpose(weights["kv_a_proj_with_mqa"])
        kv_low = rms_norm(compressed[:512], weights["kv_a_layernorm"])
        expanded = (kv_low @ mx.transpose(weights["kv_b_proj"])).reshape(96, 256)
        value = expanded[:, 128:].reshape(-1)
        gate = mx.sigmoid(hidden @ mx.transpose(weights["g_proj"]))
        oracle = (value * gate) @ mx.transpose(weights["o_proj"])
        mx.eval(oracle)
        first_token_oracle_error = float(
            np.max(np.abs(np.asarray(oracle) - first_np))
        )
    result = {
        "layer": args.layer,
        "attention": kind,
        "shard": shard_path.name,
        "weight_load_ms": load_ms,
        "first_ms": first_ms,
        "steady_ms": {
            "median": float(np.median(samples)),
            "p10": float(np.percentile(samples, 10)),
            "p90": float(np.percentile(samples, 90)),
            "iterations": args.iterations,
        },
        "output_shape": list(first_np.shape),
        "output_finite": bool(np.isfinite(first_np).all()),
        "second_token_finite": bool(np.isfinite(second_np).all()),
        "second_token_change_l2": float(np.linalg.norm(second_np - first_np)),
        "history_effect_l2": float(
            np.linalg.norm(second_np - second_without_history_np)
        ),
        "first_token_oracle_max_abs_error": first_token_oracle_error,
        "state_shapes": [list(value.shape) for value in second_arrays],
        "metal_memory_mib": {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        },
    }
    print(
        f"layer={args.layer} attention={kind} load_ms={load_ms:.2f} "
        f"first_ms={first_ms:.3f} steady_median_ms={np.median(samples):.3f} "
        f"p10={np.percentile(samples, 10):.3f} "
        f"p90={np.percentile(samples, 90):.3f}"
    )
    print(
        f"output_shape={first_np.shape} finite={result['output_finite']} "
        f"second_token_finite={result['second_token_finite']} "
        f"second_token_change_l2={result['second_token_change_l2']:.6g} "
        f"history_effect_l2={result['history_effect_l2']:.6g} "
        f"oracle_max_abs_error={first_token_oracle_error} "
        f"state_shapes={result['state_shapes']}"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
