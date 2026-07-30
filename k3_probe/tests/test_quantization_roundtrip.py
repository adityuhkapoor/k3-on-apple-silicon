"""Guardrails against a silent MLX behaviour change in affine quantization.

Not correctness proofs -- generous bands, just enough to catch mx.quantize /
mx.dequantize suddenly getting much worse (or a group_size/bits argument
being silently ignored).
"""

import mlx.core as mx
import numpy as np
import pytest


def _relative_l2(output: mx.array, reference: mx.array) -> float:
    output_f32 = np.asarray(output.astype(mx.float32))
    reference_f32 = np.asarray(reference.astype(mx.float32))
    error = output_f32 - reference_f32
    return float(np.linalg.norm(error) / (np.linalg.norm(reference_f32) + 1e-20))


@pytest.mark.parametrize("bits,group_size", [(8, 32), (8, 64), (4, 32), (4, 64)])
def test_affine_round_trip_relative_l2_within_generous_band(bits, group_size):
    rng = np.random.default_rng(20260727)
    weight = mx.array(rng.standard_normal((256, 512)), dtype=mx.float32)

    quantized, scales, biases = mx.quantize(
        weight, group_size=group_size, bits=bits, mode="affine"
    )
    dequantized = mx.dequantize(
        quantized, scales, biases, group_size=group_size, bits=bits, mode="affine"
    )
    mx.eval(dequantized)

    relative_l2 = _relative_l2(dequantized, weight)
    # 8-bit affine should stay well under 1% relative L2; 4-bit is coarser
    # but per METHODOLOGY.md's Layer 0 quantization sweep should stay well under
    # 15%. Both bands are deliberately generous guardrails, not tight
    # correctness bounds.
    band = 0.01 if bits == 8 else 0.15
    assert relative_l2 < band, (
        f"bits={bits} group_size={group_size} relative_l2={relative_l2:.4f} "
        f"exceeded the {band:.0%} guardrail"
    )
