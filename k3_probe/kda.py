"""Single-token recurrent Kimi Delta Attention for K3 inference."""

from __future__ import annotations

import time
from dataclasses import dataclass

import mlx.core as mx

from quantized_linear import linear as _quantized_linear

USE_FAST_UNIT_RMS = False

HEADS = 96
HEAD_DIM = 128
PROJECTION = HEADS * HEAD_DIM
CONV_KERNEL = 4
EPSILON = 1e-5
GATE_LOWER_BOUND = -5.0


@dataclass
class KDAState:
    """Recurrent KDA and causal-convolution state for one sequence."""

    recurrent: mx.array
    q_conv: mx.array
    k_conv: mx.array
    v_conv: mx.array

    @classmethod
    def zeros(cls) -> "KDAState":
        return cls(
            recurrent=mx.zeros((HEADS, HEAD_DIM, HEAD_DIM), dtype=mx.float32),
            q_conv=mx.zeros((CONV_KERNEL - 1, PROJECTION), dtype=mx.float32),
            k_conv=mx.zeros((CONV_KERNEL - 1, PROJECTION), dtype=mx.float32),
            v_conv=mx.zeros((CONV_KERNEL - 1, PROJECTION), dtype=mx.float32),
        )


def rms_norm(x: mx.array, weight: mx.array, eps: float = EPSILON) -> mx.array:
    value = x.astype(mx.float32)
    return value * mx.rsqrt(mx.mean(value * value, axis=-1, keepdims=True) + eps) * weight


def causal_conv_step(
    x: mx.array, state: mx.array, weight: mx.array
) -> tuple[mx.array, mx.array]:
    """One depthwise causal convolution step followed by SiLU."""
    window = mx.concatenate((state, x.astype(mx.float32)[None, :]), axis=0)
    # Official weights are [channels, 1, kernel]. PyTorch conv1d correlation
    # pairs the newest sample with the final kernel coefficient.
    convolved = mx.sum(mx.transpose(window) * weight[:, 0, :], axis=-1)
    output = convolved * mx.sigmoid(convolved)
    return output, window[1:]


def recurrent_kda_step(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    raw_gate: mx.array,
    raw_beta: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    recurrent: mx.array,
) -> tuple[mx.array, mx.array]:
    """Reference-equivalent single-token update from FLA's recurrent KDA."""
    q = q.reshape(HEADS, HEAD_DIM).astype(mx.float32)
    k = k.reshape(HEADS, HEAD_DIM).astype(mx.float32)
    v = v.reshape(HEADS, HEAD_DIM).astype(mx.float32)
    raw_gate = raw_gate.reshape(HEADS, HEAD_DIM).astype(mx.float32)

    q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q = q * (HEAD_DIM**-0.5)
    beta = mx.sigmoid(raw_beta.astype(mx.float32))[:, None]

    gate_input = raw_gate + dt_bias.reshape(HEADS, HEAD_DIM)
    if a_log.shape[0] < HEADS:
        raise ValueError("A_log does not contain one value per KDA head")
    # K3 stores A_log padded to 128 entries although the layer has 96 heads.
    # FLA's recurrent kernel indexes it by head, so only the first 96 are live.
    live_a_log = a_log[:HEADS]
    decay_log = GATE_LOWER_BOUND * mx.sigmoid(
        mx.exp(live_a_log)[:, None] * gate_input
    )
    recurrent = recurrent * mx.exp(decay_log)[:, :, None]
    prediction = mx.sum(k[:, :, None] * recurrent, axis=1)
    delta = beta * (v - prediction)
    recurrent = recurrent + k[:, :, None] * delta[:, None, :]
    output = mx.sum(q[:, :, None] * recurrent, axis=1)
    return output, recurrent


@dataclass(frozen=True)
class WindowExactTelemetry:
    """Proof that a *_window_exact call ran exactly T sequential single-
    position recurrence steps, not something batched or fused pretending to
    be one. `window_length` is the number of leading positions in the input;
    `sequential_recurrence_steps` is how many times the underlying
    single-position step function was actually invoked, in order. Both are
    always equal for a correct window-exact primitive -- they are kept as
    two separate fields so a caller/test can independently verify neither
    invariant was violated, rather than trusting one combined number.

    Shared between kda.py's kda_window_exact and mla.py's mla_window_exact.
    """

    window_length: int
    sequential_recurrence_steps: int


def validate_window_hidden_states(hidden_states: mx.array) -> int:
    """Validate `hidden_states` as an ordered (T, hidden_dim) window of
    per-position hidden vectors and return T. Rejects anything that is not
    an mx.array, is not 2D, or has zero positions. Shared by
    kda_window_exact and mla.mla_window_exact so both primitives reject
    malformed input identically.
    """
    if not isinstance(hidden_states, mx.array):
        raise TypeError(
            f"hidden_states must be an mlx.core.array, got {type(hidden_states).__name__}"
        )
    if hidden_states.ndim != 2:
        raise ValueError(
            f"hidden_states must be a 2D (T, hidden_dim) array, got ndim={hidden_states.ndim}"
        )
    window_length = hidden_states.shape[0]
    if window_length == 0:
        raise ValueError("hidden_states must contain at least one position (T >= 1)")
    return window_length


def kda_window_exact(
    hidden_states: mx.array,
    weights: dict[str, mx.array],
    state: KDAState,
) -> tuple[mx.array, KDAState, WindowExactTelemetry]:
    """Exact multi-position KDA window: calls kda_step once per position, in
    order, threading its returned KDAState into the next call and stacking
    its per-position outputs in order.

    This is layer-local scaffolding, not a batched or fused kernel: it does
    not batch any projection, does not touch recurrent_kda_step's
    arithmetic, and performs exactly the same computation as T sequential
    kda_step calls made by hand -- this function only removes the loop
    boilerplate and returns telemetry (WindowExactTelemetry) proving T
    sequential steps actually ran. It is not a speedup and does not claim
    losslessness beyond exact equivalence to repeated single-position
    kda_step calls.
    """
    window_length = validate_window_hidden_states(hidden_states)
    outputs = []
    steps = 0
    for t in range(window_length):
        output, state = kda_step(hidden_states[t], weights, state)
        outputs.append(output)
        steps += 1
    stacked = mx.stack(outputs, axis=0)
    telemetry = WindowExactTelemetry(
        window_length=window_length,
        sequential_recurrence_steps=steps,
    )
    return stacked, state, telemetry


def kda_step(
    hidden: mx.array,
    weights: dict[str, mx.array],
    state: KDAState,
    *,
    fuse_qkv: bool = False,
) -> tuple[mx.array, KDAState]:
    """Run official K3 Layer 1 KDA for one generation token.

    Every 2D projection (q/k/v/g/f_a/f_b/b/o_proj) is routed through
    quantized_linear.linear so a resident weight arriving as a
    (quantized, scales, biases, bits, group_size, mode) tuple (see
    resident_weights.py) is computed via mx.quantized_matmul with no dense
    dequantize intermediate; a plain mx.array still gets the exact original
    `hidden @ mx.transpose(weight)`. q_conv1d/k_conv1d/v_conv1d/A_log/
    dt_bias/o_norm are never quantized and are untouched here.
    """
    if fuse_qkv:
        fused = weights.get("qkv_proj")
        if fused is None:
            raise ValueError("fuse_qkv requested but qkv_proj is unavailable")
        q_projected, k_projected, v_projected = mx.split(
            _quantized_linear(hidden, fused),
            [PROJECTION, 2 * PROJECTION],
            axis=-1,
        )
    else:
        q_projected = _quantized_linear(hidden, weights["q_proj"])
        k_projected = _quantized_linear(hidden, weights["k_proj"])
        v_projected = _quantized_linear(hidden, weights["v_proj"])
    q, q_state = causal_conv_step(
        q_projected, state.q_conv, weights["q_conv1d"]
    )
    k, k_state = causal_conv_step(
        k_projected, state.k_conv, weights["k_conv1d"]
    )
    v, v_state = causal_conv_step(
        v_projected, state.v_conv, weights["v_conv1d"]
    )
    raw_decay = _quantized_linear(
        _quantized_linear(hidden, weights["f_a_proj"]), weights["f_b_proj"]
    )
    raw_beta = _quantized_linear(hidden, weights["b_proj"])
    output, recurrent = recurrent_kda_step(
        q,
        k,
        v,
        raw_decay,
        raw_beta,
        weights["A_log"],
        weights["dt_bias"],
        state.recurrent,
    )
    output_gate = _quantized_linear(hidden, weights["g_proj"])
    output = rms_norm(output, weights["o_norm"]) * mx.sigmoid(
        output_gate.reshape(HEADS, HEAD_DIM)
    )
    output = _quantized_linear(output.reshape(PROJECTION), weights["o_proj"])
    return output, KDAState(recurrent, q_state, k_state, v_state)


def kda_step_profiled(
    hidden: mx.array,
    weights: dict[str, mx.array],
    state: KDAState,
    *,
    fuse_qkv: bool = False,
) -> tuple[mx.array, KDAState, dict[str, float]]:
    """Diagnostic-only KDA path with exact equations and stage barriers."""
    profile: dict[str, float] = {}

    def evaluate(label: str, *arrays: mx.array) -> None:
        started = time.perf_counter()
        mx.eval(*arrays)
        profile[label] = (time.perf_counter() - started) * 1000

    if fuse_qkv:
        fused = weights.get("qkv_proj")
        if fused is None:
            raise ValueError("fuse_qkv requested but qkv_proj is unavailable")
        q_projected, k_projected, v_projected = mx.split(
            _quantized_linear(hidden, fused),
            [PROJECTION, 2 * PROJECTION],
            axis=-1,
        )
        evaluate("qkv_projection_ms", q_projected, k_projected, v_projected)
    else:
        q_projected = _quantized_linear(hidden, weights["q_proj"])
        evaluate("q_projection_ms", q_projected)
        k_projected = _quantized_linear(hidden, weights["k_proj"])
        evaluate("k_projection_ms", k_projected)
        v_projected = _quantized_linear(hidden, weights["v_proj"])
        evaluate("v_projection_ms", v_projected)

    q, q_state = causal_conv_step(
        q_projected, state.q_conv, weights["q_conv1d"]
    )
    evaluate("q_causal_conv_ms", q, q_state)
    k, k_state = causal_conv_step(
        k_projected, state.k_conv, weights["k_conv1d"]
    )
    evaluate("k_causal_conv_ms", k, k_state)
    v, v_state = causal_conv_step(
        v_projected, state.v_conv, weights["v_conv1d"]
    )
    evaluate("v_causal_conv_ms", v, v_state)

    decay_low = _quantized_linear(hidden, weights["f_a_proj"])
    evaluate("decay_a_projection_ms", decay_low)
    raw_decay = _quantized_linear(decay_low, weights["f_b_proj"])
    evaluate("decay_b_projection_ms", raw_decay)
    raw_beta = _quantized_linear(hidden, weights["b_proj"])
    evaluate("beta_projection_ms", raw_beta)

    output, recurrent = recurrent_kda_step(
        q,
        k,
        v,
        raw_decay,
        raw_beta,
        weights["A_log"],
        weights["dt_bias"],
        state.recurrent,
    )
    evaluate("recurrent_update_and_query_ms", output, recurrent)

    output_gate = _quantized_linear(hidden, weights["g_proj"])
    evaluate("output_gate_projection_ms", output_gate)
    output = rms_norm(output, weights["o_norm"]) * mx.sigmoid(
        output_gate.reshape(HEADS, HEAD_DIM)
    )
    evaluate("output_norm_and_gate_ms", output)
    output = _quantized_linear(output.reshape(PROJECTION), weights["o_proj"])
    evaluate("output_projection_ms", output)
    profile["total_ms"] = sum(profile.values())
    return output, KDAState(recurrent, q_state, k_state, v_state), profile


def apply_attention_residual(
    prefix_sum: mx.array,
    block_residual: mx.array,
    projection: mx.array,
    norm: mx.array,
) -> mx.array:
    """Official Attention Residual weighted mixture for one token."""
    values = mx.concatenate((block_residual, prefix_sum[None, :]), axis=0)
    if USE_FAST_UNIT_RMS:
        value32 = values.astype(mx.float32)
        normalized = value32 * mx.rsqrt(
            mx.mean(value32 * value32, axis=-1, keepdims=True) + EPSILON
        )
    else:
        normalized = rms_norm(values, mx.ones_like(norm))
    score_weight = norm.astype(mx.float32) * projection.reshape(-1).astype(mx.float32)
    probabilities = mx.softmax(mx.sum(normalized * score_weight, axis=-1))
    return probabilities @ values.astype(mx.float32)
