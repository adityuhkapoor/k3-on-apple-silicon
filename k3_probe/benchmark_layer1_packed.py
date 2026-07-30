#!/usr/bin/env python3
"""Validate and benchmark complete single-token packed K3 Layer 1 inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_moe import BLOCK, load_bf16
from benchmark_moe_packed import (
    SHARD,
    load_packed_expert,
    selected_layer1_moe,
)
from kda import KDAState, apply_attention_residual, kda_step, rms_norm
from safetensor_reader import SafeTensorShard


LAYER = "language_model.model.layers.1"
ATTENTION = f"{LAYER}.self_attn"


def load_attention(shard: SafeTensorShard) -> dict[str, mx.array]:
    names = {
        "q_proj": "q_proj.weight",
        "k_proj": "k_proj.weight",
        "v_proj": "v_proj.weight",
        "g_proj": "g_proj.weight",
        "f_a_proj": "f_a_proj.weight",
        "f_b_proj": "f_b_proj.weight",
        "b_proj": "b_proj.weight",
        "o_proj": "o_proj.weight",
        "q_conv1d": "q_conv1d.weight",
        "k_conv1d": "k_conv1d.weight",
        "v_conv1d": "v_conv1d.weight",
        "A_log": "A_log",
        "dt_bias": "dt_bias",
        "o_norm": "o_norm.weight",
    }
    arrays = {}
    for key, suffix in names.items():
        value = shard.numpy(f"{ATTENTION}.{suffix}")
        dtype = mx.float32 if shard.info(f"{ATTENTION}.{suffix}").dtype == "F32" else mx.float16
        arrays[key] = mx.array(value, dtype=dtype)
    mx.eval(*arrays.values())
    return arrays


def choose_experts(
    hidden: mx.array, gate: mx.array, correction: mx.array
) -> tuple[np.ndarray, np.ndarray]:
    scores = mx.sigmoid(
        hidden.astype(mx.float32) @ mx.transpose(gate.astype(mx.float32))
    )
    mx.eval(scores)
    scores_np = np.asarray(scores)
    chosen = np.argpartition(scores_np + np.asarray(correction), -16)[-16:]
    weights = scores_np[chosen]
    weights /= weights.sum() + 1e-20
    return chosen, weights


def layer1_after_routing(
    hidden: mx.array,
    block_residual: mx.array,
    state: KDAState,
    attention: dict[str, mx.array],
    static: dict[str, mx.array],
    experts: list[dict[str, mx.array]],
    route_weights: np.ndarray,
) -> tuple[mx.array, KDAState]:
    prefix_sum = hidden
    attention_input = apply_attention_residual(
        prefix_sum,
        block_residual,
        static["self_attention_res_proj"],
        static["self_attention_res_norm"],
    )
    attention_input = rms_norm(attention_input, static["input_layernorm"])
    attention_output, next_state = kda_step(attention_input, attention, state)
    prefix_sum = prefix_sum + attention_output
    moe_input = apply_attention_residual(
        prefix_sum,
        block_residual,
        static["mlp_res_proj"],
        static["mlp_res_norm"],
    )
    moe_input = rms_norm(moe_input, static["post_attention_layernorm"])
    moe_output = selected_layer1_moe(
        moe_input[None, :],
        static["routed_down"],
        static["routed_up"],
        static["routed_norm"],
        experts,
        route_weights,
        static["shared_gate"],
        static["shared_up"],
        static["shared_down"],
    )
    return prefix_sum + moe_output, next_state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--shard", type=Path, default=SHARD)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()
    shard = SafeTensorShard(args.shard)

    rng = np.random.default_rng(20260727)
    hidden = mx.array(rng.standard_normal(7168, dtype=np.float32), dtype=mx.float16)
    # Layer 1 receives the first prefix saved by Layer 0's Attention Residual block.
    block_residual = mx.array(
        rng.standard_normal((1, 7168), dtype=np.float32), dtype=mx.float16
    )

    load_started = time.perf_counter()
    attention = load_attention(shard)
    static_names = {
        "input_layernorm": f"{LAYER}.input_layernorm.weight",
        "post_attention_layernorm": f"{LAYER}.post_attention_layernorm.weight",
        "self_attention_res_norm": f"{LAYER}.self_attention_res_norm.weight",
        "self_attention_res_proj": f"{LAYER}.self_attention_res_proj.weight",
        "mlp_res_norm": f"{LAYER}.mlp_res_norm.weight",
        "mlp_res_proj": f"{LAYER}.mlp_res_proj.weight",
        "gate": f"{BLOCK}.gate.weight",
        "routed_down": f"{BLOCK}.routed_expert_down_proj.weight",
        "routed_up": f"{BLOCK}.routed_expert_up_proj.weight",
        "routed_norm": f"{BLOCK}.routed_expert_norm.weight",
        "shared_gate": f"{BLOCK}.shared_experts.gate_proj.weight",
        "shared_up": f"{BLOCK}.shared_experts.up_proj.weight",
        "shared_down": f"{BLOCK}.shared_experts.down_proj.weight",
    }
    static = {key: load_bf16(shard, name) for key, name in static_names.items()}
    correction = mx.array(
        shard.numpy(f"{BLOCK}.gate.e_score_correction_bias"), dtype=mx.float32
    )
    mx.eval(correction)
    nonexpert_load_ms = (time.perf_counter() - load_started) * 1000

    zero_state = KDAState.zeros()
    # Produce the actual post-attention input used by the real router.
    prefix = hidden
    attention_input = apply_attention_residual(
        prefix,
        block_residual,
        static["self_attention_res_proj"],
        static["self_attention_res_norm"],
    )
    attention_input = rms_norm(attention_input, static["input_layernorm"])
    attention_started = time.perf_counter()
    attention_output, _ = kda_step(attention_input, attention, zero_state)
    mx.eval(attention_output)
    attention_ms = (time.perf_counter() - attention_started) * 1000
    for _ in range(args.warmup):
        warm_attention, warm_state = kda_step(attention_input, attention, zero_state)
        mx.eval(warm_attention, warm_state.recurrent)
    attention_samples = []
    for _ in range(args.iterations):
        attention_started = time.perf_counter()
        warm_attention, warm_state = kda_step(attention_input, attention, zero_state)
        mx.eval(warm_attention, warm_state.recurrent)
        attention_samples.append((time.perf_counter() - attention_started) * 1000)
    prefix = prefix + attention_output
    moe_input = apply_attention_residual(
        prefix, block_residual, static["mlp_res_proj"], static["mlp_res_norm"]
    )
    moe_input = rms_norm(moe_input, static["post_attention_layernorm"])

    router_started = time.perf_counter()
    chosen, route_weights = choose_experts(moe_input, static["gate"], correction)
    router_ms = (time.perf_counter() - router_started) * 1000
    expert_load_started = time.perf_counter()
    experts = [load_packed_expert(shard, int(expert)) for expert in chosen]
    expert_load_ms = (time.perf_counter() - expert_load_started) * 1000

    staged_output, staged_state = layer1_after_routing(
        hidden,
        block_residual,
        zero_state,
        attention,
        static,
        experts,
        route_weights,
    )
    mx.eval(staged_output, staged_state.recurrent)
    output_np = np.asarray(staged_output)

    for _ in range(args.warmup):
        output, next_state = layer1_after_routing(
            hidden, block_residual, zero_state, attention, static, experts, route_weights
        )
        mx.eval(output, next_state.recurrent)
    samples = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        output, next_state = layer1_after_routing(
            hidden, block_residual, zero_state, attention, static, experts, route_weights
        )
        mx.eval(output, next_state.recurrent)
        samples.append((time.perf_counter() - started) * 1000)
    repeated_np = np.asarray(output)
    error = np.abs(repeated_np - output_np)
    # A real generation step must consume the state produced by the prior token.
    second_output, second_state = layer1_after_routing(
        hidden,
        block_residual,
        staged_state,
        attention,
        static,
        experts,
        route_weights,
    )
    mx.eval(second_output, second_state.recurrent)
    second_np = np.asarray(second_output)

    result = {
        "chosen_experts": chosen.tolist(),
        "route_weights": route_weights.tolist(),
        "nonexpert_load_ms": nonexpert_load_ms,
        "selected_expert_load_ms": expert_load_ms,
        "attention_first_ms": attention_ms,
        "attention_steady_ms": {
            "median": float(np.median(attention_samples)),
            "p10": float(np.percentile(attention_samples, 10)),
            "p90": float(np.percentile(attention_samples, 90)),
            "iterations": args.iterations,
        },
        "router_ms": router_ms,
        "complete_layer1_after_routing_ms": {
            "median": float(np.median(samples)),
            "p10": float(np.percentile(samples, 10)),
            "p90": float(np.percentile(samples, 90)),
            "iterations": args.iterations,
        },
        "repeat_max_abs_error": float(error.max()),
        "output": {
            "shape": list(output_np.shape),
            "min": float(output_np.min()),
            "max": float(output_np.max()),
            "finite": bool(np.isfinite(output_np).all()),
        },
        "state": {
            "shape": list(staged_state.recurrent.shape),
            "finite": bool(np.isfinite(np.asarray(staged_state.recurrent)).all()),
            "second_token_finite": bool(
                np.isfinite(np.asarray(second_state.recurrent)).all()
            ),
            "second_token_output_finite": bool(np.isfinite(second_np).all()),
            "second_token_output_change_l2": float(
                np.linalg.norm(second_np - output_np)
            ),
        },
        "metal_memory_mib": {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        },
    }
    print("chosen_experts=" + ",".join(map(str, chosen.tolist())))
    print(
        f"nonexpert_load_ms={nonexpert_load_ms:.2f} "
        f"selected_expert_load_ms={expert_load_ms:.2f}"
    )
    print(
        f"attention_first_ms={attention_ms:.3f} "
        f"attention_steady_ms median={np.median(attention_samples):.3f} "
        f"p10={np.percentile(attention_samples, 10):.3f} "
        f"p90={np.percentile(attention_samples, 90):.3f} "
        f"router_ms={router_ms:.3f}"
    )
    print(
        f"complete_layer1_after_routing_ms median={np.median(samples):.3f} "
        f"p10={np.percentile(samples, 10):.3f} p90={np.percentile(samples, 90):.3f}"
    )
    print(
        f"output shape={output_np.shape} min={output_np.min():.5g} "
        f"max={output_np.max():.5g} finite={np.isfinite(output_np).all()} "
        f"repeat_max_abs_error={error.max():.6g}"
    )
    print(
        f"kda_state shape={staged_state.recurrent.shape} "
        f"finite={np.isfinite(np.asarray(staged_state.recurrent)).all()} "
        f"second_token_finite={np.isfinite(second_np).all()} "
        f"second_token_change_l2={np.linalg.norm(second_np - output_np):.6g}"
    )
    print(
        f"metal_memory active={mx.get_active_memory() / 2**20:.1f}MiB "
        f"peak={mx.get_peak_memory() / 2**20:.1f}MiB"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
