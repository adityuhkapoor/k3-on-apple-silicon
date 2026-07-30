"""Shared quantized-linear dispatch helper.

Canonical home for the `(quantized, scales, biases, bits, group_size, mode)`
tuple convention used throughout this repo to represent an MLX-quantized 2D
projection weight, and the `linear(x, weight)` dispatcher that transparently
accepts either that tuple or a plain dense `mx.array`.

Originally defined inline in benchmark_token_window.py for its Layer-0-only
`--quantize-mode` sweep; moved here so resident_weights.py's consumers
(kda.py, mla.py, benchmark_moe_packed.py, generate_token.py) can reuse the
exact same dispatch without importing benchmark_token_window (which would
create a circular import, since resident_weights.py already imports
benchmark_token_window and generate_token).

Deliberately has NO imports from any other project module -- only
mlx.core -- to stay safely importable from anywhere.
"""

from __future__ import annotations

import mlx.core as mx


def linear(x: mx.array, weight: mx.array | tuple) -> mx.array:
    """Compute x @ weight.T, transparently using a quantized weight if given.

    If `weight` is a `(quantized, scales, biases, bits, group_size, mode)`
    tuple (the house convention for an MLX-quantized 2D projection), this
    dispatches to `mx.quantized_matmul`, which fuses the dequantization into
    the matmul kernel instead of materializing a dense intermediate array.
    Otherwise `weight` is a plain dense `mx.array` and this is the ordinary
    `x @ weight.T`.
    """
    if isinstance(weight, tuple):
        quantized, scales, biases, bits, group_size, mode = weight
        return mx.quantized_matmul(
            x,
            quantized,
            scales,
            biases,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
    return x @ mx.transpose(weight)

