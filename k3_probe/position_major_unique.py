"""Exact position-major routed-expert consumer with a unique expert bank.

This module intentionally does not perform I/O or own production state.  The
caller supplies one six-array MXFP4 record per unique expert and a position
major slot table.  Each unique expert is evaluated once for all positions that
selected it; reductions then follow the original position/slot order.
"""
from __future__ import annotations

import numpy as np
import mlx.core as mx

from benchmark_moe_packed import situ


def routed_experts_unique_position_major(
    latents: mx.array,
    expert_bank: dict[int, dict[str, mx.array]],
    expert_ids: np.ndarray,
    route_weights: np.ndarray,
) -> mx.array:
    """Compute routed MoE output from a deduplicated expert bank.

    ``expert_ids`` and ``route_weights`` are ``[positions, 16]`` and retain
    the production route order.  The function never stacks expert weights;
    only activations for positions sharing one expert are batched.  The final
    per-position reduction is explicitly left-to-right to preserve the
    reference accumulation order.
    """
    if latents.ndim != 2 or expert_ids.ndim != 2 or route_weights.ndim != 2:
        raise ValueError("latents, expert_ids and route_weights must be rank 2")
    positions, slots = expert_ids.shape
    if slots != 16 or route_weights.shape != expert_ids.shape:
        raise ValueError("routes must have shape [positions, 16]")
    if latents.shape[0] != positions:
        raise ValueError("latent position count does not match routes")
    if len(set(map(int, expert_ids.reshape(-1)))) != len(expert_bank):
        raise ValueError("expert bank must contain exactly all unique route IDs")
    if set(map(int, expert_ids.reshape(-1))) != set(expert_bank):
        raise ValueError("expert bank IDs do not match route IDs")

    latent32 = latents if latents.dtype == mx.float32 else latents.astype(mx.float32)
    outputs: dict[int, dict[int, mx.array]] = {}
    for expert_id in sorted(expert_bank):
        locations = np.argwhere(expert_ids == expert_id)
        selected_positions = locations[:, 0]
        inputs = latent32[mx.array(selected_positions, dtype=mx.uint32)][:, None, :]
        arrays = expert_bank[expert_id]

        def projection(value: mx.array, name: str) -> mx.array:
            packed = arrays[f"{name}_packed"]
            packed = packed.view(mx.uint32)
            return mx.quantized_matmul(
                value,
                packed,
                arrays[f"{name}_scale"],
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
            )

        gate = projection(inputs, "w1")
        up = projection(inputs, "w3")
        down = projection(situ(gate, up), "w2")[:, 0, :]
        for row, position in enumerate(selected_positions):
            outputs.setdefault(int(position), {})[int(expert_id)] = down[row]

    rows = []
    for position in range(positions):
        accumulated = None
        for slot in range(slots):
            value = outputs[position][int(expert_ids[position, slot])]
            weighted = value * float(route_weights[position, slot])
            accumulated = weighted if accumulated is None else accumulated + weighted
        rows.append(accumulated)
    result = mx.stack(rows)
    mx.eval(result)
    return result
