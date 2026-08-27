from __future__ import annotations

import numpy as np
import mlx.core as mx

import kda
from quantized_linear import concatenate_rows, linear


def test_quantized_row_concatenation_preserves_each_projection_exactly() -> None:
    rng = np.random.default_rng(20260803)
    rows, hidden = kda.PROJECTION, 128
    weights = []
    for _ in range(3):
        dense = mx.array(rng.standard_normal((rows, hidden)).astype(np.float16))
        quantized, scales, biases = mx.quantize(
            dense, group_size=64, bits=8, mode="affine"
        )
        mx.eval(quantized, scales, biases)
        weights.append((quantized, scales, biases, 8, 64, "affine"))
    fused = concatenate_rows(*weights)
    hidden_state = mx.array(rng.standard_normal(hidden).astype(np.float16))
    separate = [linear(hidden_state, weight) for weight in weights]
    split = mx.split(linear(hidden_state, fused), [rows, 2 * rows], axis=-1)
    mx.eval(*separate, *split)
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(separate, split))


def test_kda_fused_qkv_dense_path_preserves_output_and_recurrent_state() -> None:
    rng = np.random.default_rng(20260804)
    hidden_size, projection = 128, kda.PROJECTION
    dense = lambda shape, dtype=mx.float16: mx.array(  # noqa: E731
        (rng.standard_normal(shape).astype(np.float32) * 0.03), dtype=dtype
    )
    weights = {
        "q_proj": dense((projection, hidden_size)),
        "k_proj": dense((projection, hidden_size)),
        "v_proj": dense((projection, hidden_size)),
        "q_conv1d": dense((projection, 1, kda.CONV_KERNEL), mx.float32),
        "k_conv1d": dense((projection, 1, kda.CONV_KERNEL), mx.float32),
        "v_conv1d": dense((projection, 1, kda.CONV_KERNEL), mx.float32),
        "f_a_proj": dense((64, hidden_size)),
        "f_b_proj": dense((projection, 64)),
        "b_proj": dense((kda.HEADS, hidden_size)),
        "g_proj": dense((projection, hidden_size)),
        "o_proj": dense((projection, projection)),
        "A_log": dense((128,), mx.float32),
        "dt_bias": dense((projection,), mx.float32),
        "o_norm": dense((kda.HEADS, kda.HEAD_DIM), mx.float32),
    }
    weights["qkv_proj"] = concatenate_rows(
        weights["q_proj"], weights["k_proj"], weights["v_proj"]
    )
    hidden = dense((hidden_size,))
    state = kda.KDAState.zeros()
    reference, reference_state = kda.kda_step(hidden, weights, state)
    fused, fused_state = kda.kda_step(hidden, weights, state, fuse_qkv=True)
    mx.eval(
        reference,
        fused,
        reference_state.recurrent,
        fused_state.recurrent,
        reference_state.q_conv,
        fused_state.q_conv,
        reference_state.k_conv,
        fused_state.k_conv,
        reference_state.v_conv,
        fused_state.v_conv,
    )
    assert np.array_equal(np.asarray(reference), np.asarray(fused))
    assert np.array_equal(
        np.asarray(reference_state.recurrent), np.asarray(fused_state.recurrent)
    )
    assert np.array_equal(np.asarray(reference_state.q_conv), np.asarray(fused_state.q_conv))
    assert np.array_equal(np.asarray(reference_state.k_conv), np.asarray(fused_state.k_conv))
    assert np.array_equal(np.asarray(reference_state.v_conv), np.asarray(fused_state.v_conv))
