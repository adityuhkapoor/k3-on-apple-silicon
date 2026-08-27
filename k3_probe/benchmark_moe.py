#!/usr/bin/env python3
"""Run K3 Layer 1's real router and its selected 16-expert MoE path."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_expert import load_projection, run_expert, situ
from safetensor_reader import SafeTensorShard


BLOCK = "language_model.model.layers.1.block_sparse_moe"


def load_bf16(shard: SafeTensorShard, name: str) -> mx.array:
    # Keep the on-disk BF16 bits packed through the CPU read. MLX can reinterpret
    # those uint16 bits directly, avoiding NumPy's temporary float32 expansion.
    packed = mx.array(shard.numpy_mmap(name), dtype=mx.uint16)
    value = packed.view(mx.bfloat16).astype(mx.float16)
    mx.eval(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shard",
        type=Path,
        default=Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe" / "model-00002-of-000096.safetensors",
    )
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()
    shard = SafeTensorShard(args.shard)

    rng = np.random.default_rng(20260727)
    hidden = mx.array(
        rng.standard_normal((1, 7168), dtype=np.float32), dtype=mx.float16
    )

    static_started = time.perf_counter()
    gate = load_bf16(shard, f"{BLOCK}.gate.weight")
    correction = mx.array(
        shard.numpy(f"{BLOCK}.gate.e_score_correction_bias"), dtype=mx.float32
    )
    routed_down = load_bf16(shard, f"{BLOCK}.routed_expert_down_proj.weight")
    routed_up = load_bf16(shard, f"{BLOCK}.routed_expert_up_proj.weight")
    routed_norm = load_bf16(shard, f"{BLOCK}.routed_expert_norm.weight")
    mx.eval(correction)
    static_load_ms = (time.perf_counter() - static_started) * 1000

    router_started = time.perf_counter()
    logits = hidden.astype(mx.float32) @ mx.transpose(gate.astype(mx.float32))
    scores = mx.sigmoid(logits)
    mx.eval(scores)
    scores_np = np.asarray(scores[0])
    correction_np = np.asarray(correction)
    chosen = np.argpartition(scores_np + correction_np, -16)[-16:]
    weights = scores_np[chosen]
    weights /= weights.sum() + 1e-20
    router_ms = (time.perf_counter() - router_started) * 1000

    project_started = time.perf_counter()
    latent = hidden @ mx.transpose(routed_down)
    mx.eval(latent)
    down_project_ms = (time.perf_counter() - project_started) * 1000

    routed_sum = mx.zeros((1, 3584), dtype=mx.float16)
    expert_load_ms = 0.0
    expert_compute_ms = 0.0
    per_expert = []
    for expert, route_weight in zip(chosen.tolist(), weights.tolist()):
        load_started = time.perf_counter()
        w1, _ = load_projection(shard, expert, "w1")
        w2, _ = load_projection(shard, expert, "w2")
        w3, _ = load_projection(shard, expert, "w3")
        load_ms = (time.perf_counter() - load_started) * 1000

        compute_started = time.perf_counter()
        contribution = run_expert(latent, w1, w2, w3) * route_weight
        routed_sum = routed_sum + contribution
        mx.eval(routed_sum)
        compute_ms = (time.perf_counter() - compute_started) * 1000
        expert_load_ms += load_ms
        expert_compute_ms += compute_ms
        per_expert.append((expert, route_weight, load_ms, compute_ms))
        del w1, w2, w3, contribution
        gc.collect()
        mx.clear_cache()

    finish_started = time.perf_counter()
    variance = mx.mean(routed_sum.astype(mx.float32) ** 2, axis=-1, keepdims=True)
    routed_sum = routed_sum * mx.rsqrt(variance + 1e-5) * routed_norm
    routed_output = routed_sum @ mx.transpose(routed_up)
    mx.eval(routed_output)
    finish_ms = (time.perf_counter() - finish_started) * 1000

    # The always-on shared expert path is part of the complete MoE block.
    shared_load_started = time.perf_counter()
    shared_gate = load_bf16(shard, f"{BLOCK}.shared_experts.gate_proj.weight")
    shared_up = load_bf16(shard, f"{BLOCK}.shared_experts.up_proj.weight")
    shared_down = load_bf16(shard, f"{BLOCK}.shared_experts.down_proj.weight")
    shared_load_ms = (time.perf_counter() - shared_load_started) * 1000
    shared_compute_started = time.perf_counter()
    shared_output = situ(
        hidden @ mx.transpose(shared_gate), hidden @ mx.transpose(shared_up)
    ) @ mx.transpose(shared_down)
    output = routed_output + shared_output
    mx.eval(output)
    shared_compute_ms = (time.perf_counter() - shared_compute_started) * 1000

    out = np.asarray(output, dtype=np.float32)
    print("chosen_experts=" + ",".join(map(str, chosen.tolist())))
    print("route_weights=" + ",".join(f"{value:.5f}" for value in weights))
    print(
        f"static_load_ms={static_load_ms:.2f} router_ms={router_ms:.3f} "
        f"down_project_ms={down_project_ms:.3f}"
    )
    print(
        f"selected_experts_load_ms={expert_load_ms:.2f} "
        f"selected_experts_compute_ms={expert_compute_ms:.3f}"
    )
    print(
        f"norm_and_up_ms={finish_ms:.3f} shared_load_ms={shared_load_ms:.2f} "
        f"shared_compute_ms={shared_compute_ms:.3f}"
    )
    print(
        f"output shape={out.shape} min={out.min():.5g} max={out.max():.5g} "
        f"finite={np.isfinite(out).all()}"
    )
    print(
        f"metal_memory active={mx.get_active_memory() / 2**20:.1f}MiB "
        f"peak={mx.get_peak_memory() / 2**20:.1f}MiB"
    )
    print("per_expert:")
    for expert, route_weight, load_ms, compute_ms in per_expert:
        print(
            f"  id={expert:3d} weight={route_weight:.5f} "
            f"load_ms={load_ms:.2f} compute_ms={compute_ms:.3f}"
        )


if __name__ == "__main__":
    main()
