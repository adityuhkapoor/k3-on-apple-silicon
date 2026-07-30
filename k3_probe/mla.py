"""Single-token recurrent Multi-Latent Attention used by K3 full-attention layers."""

from __future__ import annotations

import time
from dataclasses import dataclass

import mlx.core as mx

from kda import rms_norm
from quantized_linear import linear as _quantized_linear


@dataclass(frozen=True)
class MLAState:
    keys: mx.array
    values: mx.array

    @classmethod
    def empty(
        cls, num_heads: int = 96, q_head_dim: int = 192, v_head_dim: int = 128
    ) -> "MLAState":
        return cls(
            keys=mx.zeros((num_heads, 0, q_head_dim), dtype=mx.float16),
            values=mx.zeros((num_heads, 0, v_head_dim), dtype=mx.float16),
        )

    def nbytes(self) -> int:
        return self.keys.nbytes + self.values.nbytes


def mla_step(
    hidden: mx.array,
    weights: dict[str, mx.array],
    state: MLAState,
    *,
    num_heads: int = 96,
    kv_rank: int = 512,
    rope_dim: int = 64,
) -> tuple[mx.array, MLAState]:
    """Run the official eager MLA equations for one token and update its KV cache.

    q_a_proj/q_b_proj/kv_a_proj_with_mqa/kv_b_proj/g_proj/o_proj are routed
    through quantized_linear.linear so a resident weight arriving as a
    (quantized, scales, biases, bits, group_size, mode) tuple (see
    resident_weights.py) is computed via mx.quantized_matmul with no dense
    dequantize intermediate; a plain mx.array still gets the exact original
    `x @ mx.transpose(weight)`. q_a_layernorm/kv_a_layernorm are 1D norm
    vectors, never quantized, and are untouched here.
    """
    q_low = _quantized_linear(hidden, weights["q_a_proj"])
    q_low = rms_norm(q_low, weights["q_a_layernorm"])
    q = _quantized_linear(q_low, weights["q_b_proj"])
    q_head_dim = q.shape[-1] // num_heads
    q = q.reshape(num_heads, q_head_dim)

    compressed_kv = _quantized_linear(hidden, weights["kv_a_proj_with_mqa"])
    kv_low = compressed_kv[:kv_rank]
    k_rot = compressed_kv[kv_rank : kv_rank + rope_dim]
    kv_low = rms_norm(kv_low, weights["kv_a_layernorm"])
    expanded_kv = _quantized_linear(kv_low, weights["kv_b_proj"])
    expanded_dim = expanded_kv.shape[-1] // num_heads
    qk_nope_dim = q_head_dim - rope_dim
    v_head_dim = expanded_dim - qk_nope_dim
    expanded_kv = expanded_kv.reshape(num_heads, expanded_dim)
    k_pass = expanded_kv[:, :qk_nope_dim]
    value = expanded_kv[:, qk_nope_dim:]
    key = mx.concatenate(
        (k_pass, mx.broadcast_to(k_rot[None, :], (num_heads, rope_dim))), axis=-1
    )

    keys = mx.concatenate((state.keys, key[:, None, :]), axis=1)
    values = mx.concatenate((state.values, value[:, None, :]), axis=1)
    scores = mx.sum(q[:, None, :].astype(mx.float32) * keys.astype(mx.float32), axis=-1)
    probabilities = mx.softmax(scores * (q_head_dim**-0.5), axis=-1).astype(
        hidden.dtype
    )
    attended = mx.sum(probabilities[:, :, None] * values, axis=1).reshape(-1)
    if "g_proj" in weights:
        gate = mx.sigmoid(_quantized_linear(hidden, weights["g_proj"]))
        attended = attended * gate
    output = _quantized_linear(attended, weights["o_proj"])
    return output, MLAState(keys=keys, values=values)


def mla_step_profiled(
    hidden: mx.array,
    weights: dict[str, mx.array],
    state: MLAState,
    *,
    num_heads: int = 96,
    kv_rank: int = 512,
    rope_dim: int = 64,
) -> tuple[mx.array, MLAState, dict[str, float]]:
    """Diagnostic-only eager MLA path with exact equations and barriers."""
    profile: dict[str, float] = {}

    def evaluate(label: str, *arrays: mx.array) -> None:
        started = time.perf_counter()
        mx.eval(*arrays)
        profile[label] = (time.perf_counter() - started) * 1000

    q_low = _quantized_linear(hidden, weights["q_a_proj"])
    evaluate("q_a_projection_ms", q_low)
    q_low = rms_norm(q_low, weights["q_a_layernorm"])
    evaluate("q_low_norm_ms", q_low)
    q = _quantized_linear(q_low, weights["q_b_proj"])
    evaluate("q_b_projection_ms", q)
    q_head_dim = q.shape[-1] // num_heads
    q = q.reshape(num_heads, q_head_dim)

    compressed_kv = _quantized_linear(hidden, weights["kv_a_proj_with_mqa"])
    evaluate("kv_a_projection_ms", compressed_kv)
    kv_low = compressed_kv[:kv_rank]
    k_rot = compressed_kv[kv_rank : kv_rank + rope_dim]
    kv_low = rms_norm(kv_low, weights["kv_a_layernorm"])
    evaluate("kv_low_norm_ms", kv_low)
    expanded_kv = _quantized_linear(kv_low, weights["kv_b_proj"])
    evaluate("kv_b_projection_ms", expanded_kv)
    expanded_dim = expanded_kv.shape[-1] // num_heads
    qk_nope_dim = q_head_dim - rope_dim
    expanded_kv = expanded_kv.reshape(num_heads, expanded_dim)
    k_pass = expanded_kv[:, :qk_nope_dim]
    value = expanded_kv[:, qk_nope_dim:]
    key = mx.concatenate(
        (k_pass, mx.broadcast_to(k_rot[None, :], (num_heads, rope_dim))),
        axis=-1,
    )
    keys = mx.concatenate((state.keys, key[:, None, :]), axis=1)
    values = mx.concatenate((state.values, value[:, None, :]), axis=1)
    evaluate("kv_assembly_and_cache_append_ms", keys, values)

    scores = mx.sum(
        q[:, None, :].astype(mx.float32) * keys.astype(mx.float32), axis=-1
    )
    evaluate("attention_scores_ms", scores)
    probabilities = mx.softmax(
        scores * (q_head_dim**-0.5), axis=-1
    ).astype(hidden.dtype)
    evaluate("softmax_ms", probabilities)
    attended = mx.sum(
        probabilities[:, :, None] * values, axis=1
    ).reshape(-1)
    evaluate("weighted_value_reduction_ms", attended)
    if "g_proj" in weights:
        gate = mx.sigmoid(_quantized_linear(hidden, weights["g_proj"]))
        evaluate("output_gate_projection_sigmoid_ms", gate)
        attended = attended * gate
        evaluate("output_gating_ms", attended)
    output = _quantized_linear(attended, weights["o_proj"])
    evaluate("output_projection_ms", output)
    profile["total_ms"] = sum(profile.values())
    return output, MLAState(keys=keys, values=values), profile
