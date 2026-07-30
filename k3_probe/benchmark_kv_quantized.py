#!/usr/bin/env python3
"""Quantize a real MLA layer's growing KV cache and measure output drift.

Reimplements mla_step's math locally (rather than importing it) so the KV
cache can be stored as MLX affine-quantized entries, quantized per stored
token as it is appended, and dequantized on use -- matching what a real
runtime would do rather than a single bulk quantize at the end.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import mlx.core as mx
import numpy as np

from benchmark_multilayer import CACHE, load_attention
from kda import rms_norm
from safetensor_reader import SafeTensorShard

NUM_HEADS = 96
Q_HEAD_DIM = 192
V_HEAD_DIM = 128
KV_RANK = 512
ROPE_DIM = 64
KDA_FIXED_BYTES_ALL_LAYERS = 464_633_856
MLA_KV_BYTES_PER_TOKEN_ALL_LAYERS = 1_474_560
NON_EXPERT_WEIGHTS_GIB_8BIT = 57.0
ACTIVE_ROUTE_GIB = 24.06
MEMORY_BUDGET_GIB = 128.0
GIB = 2**30


def quantize_entry(x: mx.array, bits: int, group_size: int) -> dict:
    if bits == 16:
        return {"bits": 16, "value": x}
    packed, scales, biases = mx.quantize(x, group_size=group_size, bits=bits, mode="affine")
    return {
        "bits": bits,
        "group_size": group_size,
        "packed": packed,
        "scales": scales,
        "biases": biases,
    }


def append_entry(cache: Optional[dict], entry: dict) -> dict:
    expanded = {
        key: (value[:, None, :] if isinstance(value, mx.array) else value)
        for key, value in entry.items()
    }
    if cache is None:
        return expanded
    merged = dict(entry)
    for key in ("value", "packed", "scales", "biases"):
        if key in entry:
            merged[key] = mx.concatenate((cache[key], expanded[key]), axis=1)
    return merged


def dequantize_cache(cache: dict, dtype: mx.Dtype) -> mx.array:
    if cache["bits"] == 16:
        return cache["value"].astype(dtype)
    return mx.dequantize(
        cache["packed"],
        cache["scales"],
        cache["biases"],
        group_size=cache["group_size"],
        bits=cache["bits"],
        mode="affine",
    ).astype(dtype)


def cache_nbytes(cache: dict) -> int:
    if cache["bits"] == 16:
        return int(cache["value"].nbytes)
    return (
        int(cache["packed"].nbytes)
        + int(cache["scales"].nbytes)
        + int(cache["biases"].nbytes)
    )


def mla_step_quantized(
    hidden: mx.array,
    weights: dict[str, mx.array],
    key_cache: Optional[dict],
    value_cache: Optional[dict],
    *,
    key_bits: int,
    value_bits: int,
    group_size: int,
    num_heads: int = NUM_HEADS,
    kv_rank: int = KV_RANK,
    rope_dim: int = ROPE_DIM,
) -> tuple[mx.array, dict, dict]:
    """The mla_step equations from mla.py, with a quantizable KV cache."""
    q_low = hidden @ mx.transpose(weights["q_a_proj"])
    q_low = rms_norm(q_low, weights["q_a_layernorm"])
    q = q_low @ mx.transpose(weights["q_b_proj"])
    q_head_dim = q.shape[-1] // num_heads
    q = q.reshape(num_heads, q_head_dim)

    compressed_kv = hidden @ mx.transpose(weights["kv_a_proj_with_mqa"])
    kv_low = compressed_kv[:kv_rank]
    k_rot = compressed_kv[kv_rank : kv_rank + rope_dim]
    kv_low = rms_norm(kv_low, weights["kv_a_layernorm"])
    expanded_kv = kv_low @ mx.transpose(weights["kv_b_proj"])
    expanded_dim = expanded_kv.shape[-1] // num_heads
    qk_nope_dim = q_head_dim - rope_dim
    expanded_kv = expanded_kv.reshape(num_heads, expanded_dim)
    k_pass = expanded_kv[:, :qk_nope_dim]
    value = expanded_kv[:, qk_nope_dim:]
    key = mx.concatenate(
        (k_pass, mx.broadcast_to(k_rot[None, :], (num_heads, rope_dim))), axis=-1
    )

    key_cache = append_entry(key_cache, quantize_entry(key, key_bits, group_size))
    value_cache = append_entry(value_cache, quantize_entry(value, value_bits, group_size))

    # NOTE: kv_low's rms_norm upcasts to float32, and mx.concatenate then
    # promotes the whole cache to float32 on the very first token despite
    # MLAState.empty() declaring float16 -- this is mla.py's actual current
    # behaviour (keys AND values end up float32-native, not float16), so
    # dequantizing to float32 here is what makes kv-bits=16 a true no-op.
    keys = dequantize_cache(key_cache, mx.float32)
    values = dequantize_cache(value_cache, mx.float32)
    scores = mx.sum(q[:, None, :].astype(mx.float32) * keys, axis=-1)
    probabilities = mx.softmax(scores * (q_head_dim**-0.5), axis=-1).astype(hidden.dtype)
    attended = mx.sum(probabilities[:, :, None] * values, axis=1).reshape(-1)
    if "g_proj" in weights:
        gate = mx.sigmoid(hidden @ mx.transpose(weights["g_proj"]))
        attended = attended * gate
    output = attended @ mx.transpose(weights["o_proj"])
    return output, key_cache, value_cache


def run_sequence(
    inputs: list[mx.array],
    weights: dict[str, mx.array],
    *,
    key_bits: int,
    value_bits: int,
    group_size: int,
) -> tuple[list[mx.array], dict, dict, float]:
    key_cache: Optional[dict] = None
    value_cache: Optional[dict] = None
    outputs = []
    started = time.perf_counter()
    for hidden in inputs:
        output, key_cache, value_cache = mla_step_quantized(
            hidden,
            weights,
            key_cache,
            value_cache,
            key_bits=key_bits,
            value_bits=value_bits,
            group_size=group_size,
        )
        eval_targets = [output]
        eval_targets += [v for k, v in key_cache.items() if isinstance(v, mx.array)]
        eval_targets += [v for k, v in value_cache.items() if isinstance(v, mx.array)]
        mx.eval(*eval_targets)
        outputs.append(output)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return outputs, key_cache, value_cache, elapsed_ms


def compare_sequences(
    baseline: list[mx.array], candidate: list[mx.array]
) -> list[dict]:
    per_token = []
    for index, (base, cand) in enumerate(zip(baseline, candidate)):
        base_np = np.asarray(base.astype(mx.float32))
        cand_np = np.asarray(cand.astype(mx.float32))
        diff = cand_np - base_np
        relative_l2 = float(
            np.linalg.norm(diff) / (np.linalg.norm(base_np) + 1e-20)
        )
        per_token.append(
            {
                "token": index,
                "relative_l2": relative_l2,
                "max_abs_error": float(np.max(np.abs(diff))),
                "finite": bool(np.isfinite(cand_np).all()),
            }
        )
    return per_token


def _rows_for_anchor(
    anchor_bytes_per_token_all_layers: float, compression_ratios: dict[int, float]
) -> list[dict]:
    contexts = (4096, 8192, 16384, 32768, 65536)
    rows = []
    for context in contexts:
        row = {"context_tokens": context}
        for bits in (16, 8, 4):
            ratio = compression_ratios.get(bits)
            if ratio is None:
                continue
            mla_bytes = anchor_bytes_per_token_all_layers * context / ratio
            total_bytes = KDA_FIXED_BYTES_ALL_LAYERS + mla_bytes
            total_gib = total_bytes / GIB
            headroom_gib = (
                MEMORY_BUDGET_GIB
                - NON_EXPERT_WEIGHTS_GIB_8BIT
                - ACTIVE_ROUTE_GIB
                - total_gib
            )
            row[f"kv{bits}_attention_state_gib"] = total_gib
            row[f"kv{bits}_expert_cache_headroom_gib"] = headroom_gib
        rows.append(row)
    return rows


def extrapolate(
    compression_ratios: dict[int, float], measured_fp32_bytes_per_token_per_layer: float
) -> dict:
    """PROJECTION, not measurement. Two anchors are used because this
    benchmark discovered that mla.py's actual current keys/values are
    float32-native (kv_a_layernorm's rms_norm upcasts to float32, and
    mx.concatenate then promotes the whole cache to float32 on the very
    first token), not float16 as MLAState.empty()'s dtype hint suggests and
    as attention_state_budget_2026-07-27.json's 1.406 GiB/1024-token figure
    assumed. 'as_instructed' takes that documented figure literally, per the
    task's request; 'corrected_fp32_baseline' instead anchors on this run's
    directly measured float32 bytes/token, which is what unquantized K3
    actually allocates today and is exactly 2x the documented figure.
    """
    measured_fp32_bytes_all_layers = measured_fp32_bytes_per_token_per_layer * 24
    return {
        "note": "PROJECTION, not measurement -- assumes the measured compression "
        "ratio (from an 8-token run of one layer) holds unchanged at scale and "
        "across all 24 MLA layers, and that only the MLA KV cache is quantized "
        "(the 69 KDA layers' fixed recurrent state is untouched).",
        "assumptions": {
            "non_expert_weights_gib_8bit": NON_EXPERT_WEIGHTS_GIB_8BIT,
            "active_route_gib": ACTIVE_ROUTE_GIB,
            "memory_budget_gib": MEMORY_BUDGET_GIB,
            "kda_fixed_bytes_all_layers": KDA_FIXED_BYTES_ALL_LAYERS,
            "compression_ratios_used": compression_ratios,
        },
        "as_instructed": {
            "anchor": "documented 1.406 GiB/1024-token figure "
            "(attention_state_budget_2026-07-27.json), taken as the kv-bits=16 "
            "baseline literally as instructed -- this assumes an explicit "
            "float16 cast that mla.py's code does not currently perform",
            "mla_kv_bytes_per_token_all_layers_16bit": MLA_KV_BYTES_PER_TOKEN_ALL_LAYERS,
            "rows": _rows_for_anchor(MLA_KV_BYTES_PER_TOKEN_ALL_LAYERS, compression_ratios),
        },
        "corrected_fp32_baseline": {
            "anchor": "this run's measured float32 KV bytes/token/layer x 24 "
            "MLA layers -- what mla.py's current unquantized code actually "
            "allocates (2x the documented figure)",
            "measured_fp32_bytes_per_token_per_layer": measured_fp32_bytes_per_token_per_layer,
            "measured_fp32_bytes_per_token_all_layers": measured_fp32_bytes_all_layers,
            "rows": _rows_for_anchor(measured_fp32_bytes_all_layers, compression_ratios),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--kv-bits", type=int, choices=(16, 8, 4), default=8)
    parser.add_argument("--key-bits", type=int, choices=(16, 8, 4))
    parser.add_argument("--value-bits", type=int, choices=(16, 8, 4))
    parser.add_argument("--kv-group-size", type=int, default=64)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    group_size = args.kv_group_size
    if Q_HEAD_DIM % group_size or V_HEAD_DIM % group_size:
        raise ValueError(
            f"--kv-group-size={group_size} must divide both "
            f"{Q_HEAD_DIM} (key head dim) and {V_HEAD_DIM} (value head dim)"
        )
    key_bits = args.key_bits if args.key_bits is not None else args.kv_bits
    value_bits = args.value_bits if args.value_bits is not None else args.kv_bits
    asymmetric = key_bits != value_bits

    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()

    shard_path = args.cache / f"model-{args.layer + 1:05d}-of-000096.safetensors"
    shard = SafeTensorShard(shard_path)
    prefix = f"language_model.model.layers.{args.layer}"
    load_started = time.perf_counter()
    kind, weights = load_attention(shard, prefix)
    load_ms = (time.perf_counter() - load_started) * 1000
    if kind != "mla":
        raise ValueError(
            f"layer {args.layer} is '{kind}', not 'mla' -- pick an MLA layer (e.g. 3 or 7)"
        )

    # Validation: reproduce benchmark_attention.py's single/second-token
    # protocol exactly (same rng seed, same draw order) at kv-bits=16 to
    # confirm this reimplementation matches the recorded mla.py behaviour.
    validation_rng = np.random.default_rng(20260727 + args.layer)
    val_hidden = mx.array(validation_rng.standard_normal(7168), dtype=mx.float16)
    val_second_hidden = mx.array(validation_rng.standard_normal(7168), dtype=mx.float16)
    first_out, k1, v1 = mla_step_quantized(
        val_hidden, weights, None, None, key_bits=16, value_bits=16, group_size=group_size
    )
    second_out, _, _ = mla_step_quantized(
        val_second_hidden, weights, k1, v1, key_bits=16, value_bits=16, group_size=group_size
    )
    second_without_history, _, _ = mla_step_quantized(
        val_second_hidden, weights, None, None, key_bits=16, value_bits=16, group_size=group_size
    )
    compressed = val_hidden @ mx.transpose(weights["kv_a_proj_with_mqa"])
    kv_low = rms_norm(compressed[:KV_RANK], weights["kv_a_layernorm"])
    expanded = (kv_low @ mx.transpose(weights["kv_b_proj"])).reshape(96, 256)
    oracle_value = expanded[:, 128:].reshape(-1)
    oracle_gate = mx.sigmoid(val_hidden @ mx.transpose(weights["g_proj"]))
    oracle = (oracle_value * oracle_gate) @ mx.transpose(weights["o_proj"])
    mx.eval(first_out, second_out, second_without_history, oracle)
    first_np = np.asarray(first_out)
    second_np = np.asarray(second_out)
    second_without_history_np = np.asarray(second_without_history)
    validation = {
        "first_token_oracle_max_abs_error": float(
            np.max(np.abs(np.asarray(oracle) - first_np))
        ),
        "second_token_change_l2": float(np.linalg.norm(second_np - first_np)),
        "history_effect_l2": float(
            np.linalg.norm(second_np - second_without_history_np)
        ),
        "output_finite": bool(np.isfinite(second_np).all()),
        "reference_layer3_mla_json": {
            "note": "recorded from benchmark_results/layer3_mla_2026-07-27.json; "
            "only expected to match when --layer 3",
            "second_token_change_l2": 14.593548774719238,
            "history_effect_l2": 9.914904594421387,
            "first_token_oracle_max_abs_error": 0.0,
        },
    }

    # Build the reference input trajectory once, at 16-bit precision, by
    # feeding each token's output forward as the next token's hidden input.
    # Every kv-bits configuration below replays this identical input
    # sequence with its own growing cache, so the cache genuinely grows
    # across distinct tokens and the measured drift isolates the effect of
    # KV precision rather than compounding feedback error from a prior
    # quantized output.
    seed_rng = np.random.default_rng(20260727 + args.layer)
    hidden = mx.array(seed_rng.standard_normal(7168), dtype=mx.float16)
    inputs = []
    trajectory_key_cache: Optional[dict] = None
    trajectory_value_cache: Optional[dict] = None
    for _ in range(args.tokens):
        inputs.append(hidden)
        hidden, trajectory_key_cache, trajectory_value_cache = mla_step_quantized(
            hidden,
            weights,
            trajectory_key_cache,
            trajectory_value_cache,
            key_bits=16,
            value_bits=16,
            group_size=group_size,
        )
        mx.eval(hidden)

    baseline_outputs, baseline_key_cache, baseline_value_cache, baseline_ms = run_sequence(
        inputs, weights, key_bits=16, value_bits=16, group_size=group_size
    )
    baseline_bytes = cache_nbytes(baseline_key_cache) + cache_nbytes(baseline_value_cache)
    baseline_bytes_per_token = baseline_bytes / args.tokens

    sweep = []
    compression_ratios: dict[int, float] = {16: 1.0}
    for bits in (16, 8, 4):
        outputs, key_cache, value_cache, elapsed_ms = run_sequence(
            inputs, weights, key_bits=bits, value_bits=bits, group_size=group_size
        )
        cache_bytes = cache_nbytes(key_cache) + cache_nbytes(value_cache)
        compression_ratio = baseline_bytes / cache_bytes
        compression_ratios[bits] = compression_ratio
        per_token = compare_sequences(baseline_outputs, outputs)
        sweep.append(
            {
                "kv_bits": bits,
                "key_bits": bits,
                "value_bits": bits,
                "group_size": group_size,
                "elapsed_ms": elapsed_ms,
                "cache_bytes": cache_bytes,
                "cache_bytes_per_token": cache_bytes / args.tokens,
                "compression_ratio": compression_ratio,
                "per_token": per_token,
                "max_relative_l2": max(row["relative_l2"] for row in per_token),
                "max_abs_error": max(row["max_abs_error"] for row in per_token),
                "all_finite": all(row["finite"] for row in per_token),
            }
        )

    asymmetric_result = None
    if asymmetric:
        outputs, key_cache, value_cache, elapsed_ms = run_sequence(
            inputs, weights, key_bits=key_bits, value_bits=value_bits, group_size=group_size
        )
        cache_bytes = cache_nbytes(key_cache) + cache_nbytes(value_cache)
        per_token = compare_sequences(baseline_outputs, outputs)
        asymmetric_result = {
            "kv_bits": None,
            "key_bits": key_bits,
            "value_bits": value_bits,
            "group_size": group_size,
            "elapsed_ms": elapsed_ms,
            "cache_bytes": cache_bytes,
            "cache_bytes_per_token": cache_bytes / args.tokens,
            "compression_ratio": baseline_bytes / cache_bytes,
            "per_token": per_token,
            "max_relative_l2": max(row["relative_l2"] for row in per_token),
            "max_abs_error": max(row["max_abs_error"] for row in per_token),
            "all_finite": all(row["finite"] for row in per_token),
        }

    headline = next(row for row in sweep if row["kv_bits"] == args.kv_bits)

    result = {
        "layer": args.layer,
        "attention": kind,
        "shard": shard_path.name,
        "tokens": args.tokens,
        "requested": {
            "kv_bits": args.kv_bits,
            "key_bits": key_bits,
            "value_bits": value_bits,
            "group_size": group_size,
            "asymmetric": asymmetric,
        },
        "weight_load_ms": load_ms,
        "validation_vs_layer3_mla_json": validation,
        "baseline_16bit": {
            "cache_bytes": baseline_bytes,
            "cache_bytes_per_token": baseline_bytes_per_token,
            "elapsed_ms": baseline_ms,
            "matches_attention_state_budget_bytes_per_token_per_layer": (
                abs(baseline_bytes_per_token - 61440) < 1e-6
            ),
        },
        "sweep": sweep,
        "asymmetric_result": asymmetric_result,
        "headline_kv_bits": args.kv_bits,
        "extrapolation": extrapolate(compression_ratios, baseline_bytes_per_token),
    }

    print(f"layer={args.layer} attention={kind} tokens={args.tokens} group_size={group_size}")
    print(
        f"baseline_16bit_cache_bytes={baseline_bytes} "
        f"bytes_per_token={baseline_bytes_per_token:.1f} "
        f"matches_budget_json={result['baseline_16bit']['matches_attention_state_budget_bytes_per_token_per_layer']}"
    )
    for row in sweep:
        print(
            f"kv_bits={row['kv_bits']:>2} compression={row['compression_ratio']:.3f}x "
            f"max_relative_l2={row['max_relative_l2']:.6g} "
            f"max_abs_error={row['max_abs_error']:.6g} "
            f"all_finite={row['all_finite']}"
        )
    if asymmetric_result is not None:
        print(
            f"asymmetric key_bits={key_bits} value_bits={value_bits} "
            f"compression={asymmetric_result['compression_ratio']:.3f}x "
            f"max_relative_l2={asymmetric_result['max_relative_l2']:.6g} "
            f"all_finite={asymmetric_result['all_finite']}"
        )
    print(
        f"validation second_token_change_l2={validation['second_token_change_l2']:.6g} "
        f"(reference 14.593548774719238) "
        f"history_effect_l2={validation['history_effect_l2']:.6g} "
        f"(reference 9.914904594421387) "
        f"oracle_max_abs_error={validation['first_token_oracle_max_abs_error']:.6g}"
    )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
