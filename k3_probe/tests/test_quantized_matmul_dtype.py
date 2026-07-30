"""Regression tests for MLX's built-in quantized-matmul paths.

Historical context: MLX 0.29.3's `mx.quantized_matmul(..., mode="mxfp4")`
silently returned numerically garbage output for float16 activations (see
METHODOLOGY.md, "MLX MXFP4/float16 trap"). The bug is fixed upstream in MLX
0.29.4 and later; this project now runs MLX 0.32.0 under `.venv312`, where it
does not occur (confirmed: relative L2 0.000316 under 0.32.0 versus 1.561588
under 0.29.3 on the same repro). These tests are kept as a permanent
regression check against a dequantized reference, not because the bug is
currently live.
"""

import mlx.core as mx
import numpy as np


def _relative_l2(output: mx.array, reference: mx.array) -> float:
    output_f32 = np.asarray(output.astype(mx.float32))
    reference_f32 = np.asarray(reference.astype(mx.float32))
    error = output_f32 - reference_f32
    return float(np.linalg.norm(error) / (np.linalg.norm(reference_f32) + 1e-20))


def test_mxfp4_bfloat16_activation_matches_dequantized_reference():
    rng = np.random.default_rng(20260727)
    weight = mx.array(rng.standard_normal((256, 512)), dtype=mx.bfloat16)
    hidden = mx.array(rng.standard_normal(512), dtype=mx.bfloat16)

    quantized, scales = mx.quantize(weight, group_size=32, bits=4, mode="mxfp4")
    output = mx.quantized_matmul(
        hidden, quantized, scales, group_size=32, bits=4, mode="mxfp4"
    )
    mx.eval(output)

    dequantized = mx.dequantize(
        quantized, scales, group_size=32, bits=4, mode="mxfp4"
    )
    reference = hidden @ mx.transpose(dequantized)
    mx.eval(reference)

    relative_l2 = _relative_l2(output, reference)
    assert relative_l2 < 0.05


def test_mxfp4_float32_activation_matches_dequantized_reference():
    # METHODOLOGY.md's MLX MXFP4/float16 trap (historical, fixed in MLX 0.29.4+):
    # under the buggy MLX 0.29.3, float32 activations were exact (unlike
    # float16, which was ~4,500x too large). Weight dtype didn't matter to
    # the bug, so this deliberately mirrors the bfloat16 test above with only
    # the activation dtype changed. Under the project's current MLX 0.32.0,
    # this path is simply correct, not a workaround.
    rng = np.random.default_rng(20260727)
    weight = mx.array(rng.standard_normal((256, 512)), dtype=mx.bfloat16)
    hidden = mx.array(rng.standard_normal(512), dtype=mx.float32)

    quantized, scales = mx.quantize(weight, group_size=32, bits=4, mode="mxfp4")
    output = mx.quantized_matmul(
        hidden, quantized, scales, group_size=32, bits=4, mode="mxfp4"
    )
    mx.eval(output)

    dequantized = mx.dequantize(
        quantized, scales, group_size=32, bits=4, mode="mxfp4"
    )
    reference = hidden @ mx.transpose(dequantized.astype(mx.float32))
    mx.eval(reference)

    relative_l2 = _relative_l2(output, reference)
    assert relative_l2 < 0.01


def test_affine_bits8_float16_activation_matches_dequantized_reference():
    rng = np.random.default_rng(20260727)
    weight = mx.array(rng.standard_normal((256, 512)), dtype=mx.float16)
    hidden = mx.array(rng.standard_normal(512), dtype=mx.float16)

    quantized, scales, biases = mx.quantize(
        weight, group_size=64, bits=8, mode="affine"
    )
    output = mx.quantized_matmul(
        hidden, quantized, scales, biases, group_size=64, bits=8, mode="affine"
    )
    mx.eval(output)

    dequantized = mx.dequantize(
        quantized, scales, biases, group_size=64, bits=8, mode="affine"
    )
    reference = hidden @ mx.transpose(dequantized)
    mx.eval(reference)

    relative_l2 = _relative_l2(output, reference)
    assert relative_l2 < 0.05
