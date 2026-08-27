#!/usr/bin/env python3
"""Run K3 Layer 1's selected experts directly from packed MXFP4 bytes."""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_moe import BLOCK, load_bf16
import benchmark_packed_expert
from benchmark_packed_expert import packed_expert, situ
from quantized_linear import linear as _quantized_linear
from safetensor_reader import SafeTensorShard


SHARD = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe" / "model-00002-of-000096.safetensors"
EXPERTS = f"{BLOCK}.experts"


@lru_cache(maxsize=None)
def packed_expert_names(experts_prefix: str, expert: int) -> tuple[str, ...]:
    return tuple(
        f"{experts_prefix}.{expert}.{projection}.weight_{kind}"
        for projection in ("w1", "w2", "w3")
        for kind in ("packed", "scale")
    )


def read_packed_expert(
    shard: SafeTensorShard,
    expert: int,
    experts_prefix: str = EXPERTS,
    *,
    use_mmap: bool = False,
    coalesce: bool = False,
    cache_plan: bool = False,
) -> dict[str, np.ndarray]:
    """Read one expert's six tensors without constructing MLX arrays."""
    if coalesce:
        names = packed_expert_names(experts_prefix, expert)
        loaded = shard.numpy_many(
            list(names),
            max_gap=0,
            bf16_as_float32=False,
            cache_plan=cache_plan,
        )
        return {
            f"{projection}_{kind}": loaded[
                f"{experts_prefix}.{expert}.{projection}.weight_{kind}"
            ]
            for projection in ("w1", "w2", "w3")
            for kind in ("packed", "scale")
        }
    reader = shard.numpy_mmap if use_mmap else shard.numpy
    raw: dict[str, np.ndarray] = {}
    for projection in ("w1", "w2", "w3"):
        base = f"{experts_prefix}.{expert}.{projection}"
        raw[f"{projection}_packed"] = reader(f"{base}.weight_packed")
        raw[f"{projection}_scale"] = reader(f"{base}.weight_scale")
    return raw


def packed_expert_arrays(
    raw: dict[str, np.ndarray], *, evaluate: bool = True
) -> dict[str, mx.array]:
    """Convert one expert's already-read NumPy tensors to MLX arrays."""
    arrays: dict[str, mx.array] = {}
    for projection in ("w1", "w2", "w3"):
        packed = mx.array(raw[f"{projection}_packed"])
        if benchmark_packed_expert.USE_NATIVE_MXFP4:
            packed = packed.view(mx.uint32)
        arrays[f"{projection}_packed"] = packed
        arrays[f"{projection}_scale"] = mx.array(raw[f"{projection}_scale"])
    if evaluate:
        mx.eval(*arrays.values())
    return arrays


def load_packed_expert(
    shard: SafeTensorShard,
    expert: int,
    experts_prefix: str = EXPERTS,
    *,
    evaluate: bool = True,
    use_mmap: bool = False,
    coalesce: bool = False,
) -> dict[str, mx.array]:
    raw = read_packed_expert(
        shard,
        expert,
        experts_prefix,
        use_mmap=use_mmap,
        coalesce=coalesce,
    )
    return packed_expert_arrays(raw, evaluate=evaluate)


def load_packed_experts(
    shard: SafeTensorShard,
    experts: list[int],
    experts_prefix: str = EXPERTS,
    *,
    evaluate: bool = True,
) -> dict[int, dict[str, mx.array]]:
    """Load several experts with one coalesced read per contiguous expert.

    K3 stores each expert's six packed/scale tensors adjacently.  Requesting
    the entire selection through ``numpy_many(max_gap=0)`` preserves exact
    tensor boundaries (zero over-read) while replacing six preads per expert
    with one on the current checkpoint layout.
    """
    if not experts:
        return {}
    names: list[str] = []
    for expert in experts:
        for projection in ("w1", "w2", "w3"):
            base = f"{experts_prefix}.{expert}.{projection}"
            names.extend((f"{base}.weight_packed", f"{base}.weight_scale"))
    numpy_arrays = shard.numpy_many(names, max_gap=0, bf16_as_float32=False)
    loaded: dict[int, dict[str, mx.array]] = {}
    for expert in experts:
        arrays: dict[str, mx.array] = {}
        for projection in ("w1", "w2", "w3"):
            base = f"{experts_prefix}.{expert}.{projection}"
            packed = mx.array(numpy_arrays[f"{base}.weight_packed"])
            if benchmark_packed_expert.USE_NATIVE_MXFP4:
                packed = packed.view(mx.uint32)
            arrays[f"{projection}_packed"] = packed
            arrays[f"{projection}_scale"] = mx.array(
                numpy_arrays[f"{base}.weight_scale"]
            )
        loaded[expert] = arrays
    if evaluate:
        mx.eval(*(array for arrays in loaded.values() for array in arrays.values()))
    return loaded


def routed_experts(
    latent: mx.array,
    experts: list[dict[str, mx.array]],
    weights: np.ndarray,
) -> mx.array:
    """Build all selected expert work first and synchronize only at the end."""
    # Cast once: every selected expert consumes the same latent, and the
    # native mxfp4 path needs float32. Casting per expert repeated this 16x
    # per layer for no benefit.
    latent32 = latent if latent.dtype == mx.float32 else latent.astype(mx.float32)
    contributions = [
        packed_expert(latent32, **arrays) * float(route_weight)
        for arrays, route_weight in zip(experts, weights)
    ]
    return mx.sum(mx.stack(contributions), axis=0)


def routed_experts_batched(
    latent: mx.array,
    experts: list[dict[str, mx.array]],
    weights: np.ndarray,
) -> mx.array:
    """Evaluate all selected experts with three batched MXFP4 dispatches."""
    latent32 = latent if latent.dtype == mx.float32 else latent.astype(mx.float32)
    count = len(experts)
    inputs = mx.broadcast_to(latent32, (count, 1, latent32.shape[-1]))

    def stacked(name: str) -> mx.array:
        values = [arrays[name] for arrays in experts]
        if name.endswith("_packed"):
            values = [
                value if value.dtype == mx.uint32 else value.view(mx.uint32)
                for value in values
            ]
        return mx.stack(values)

    def projection(x: mx.array, name: str) -> mx.array:
        return mx.quantized_matmul(
            x,
            stacked(f"{name}_packed"),
            stacked(f"{name}_scale"),
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )

    gate = projection(inputs, "w1")
    up = projection(inputs, "w3")
    outputs = projection(situ(gate, up), "w2")[:, 0, :]
    return mx.sum(outputs * mx.array(weights, dtype=mx.float32)[:, None], axis=0)


def routed_experts_position_major(
    latents: mx.array,
    stacked_experts: dict[str, mx.array],
    weights: np.ndarray,
) -> mx.array:
    """Exact position-major routed-MoE arithmetic for a verified window.

    ``stacked_experts`` contains six arrays shaped ``[positions, 16, ...]``
    and ``weights`` is ``[positions, 16]``.  The route dimension remains in
    the original per-position order; only independent positions share the
    three quantized projection dispatches.  This is the same arithmetic as
    the validated real-route position-major oracle, exposed as a reusable
    operator so a staged verifier can protect its intermediate recurrent
    states separately from its MoE calculation.

    The caller owns the bank and must keep it alive until the returned MLX
    graph is evaluated.  No route sorting or reduction reordering occurs here.
    """
    required = {
        "w1_packed", "w1_scale", "w2_packed", "w2_scale",
        "w3_packed", "w3_scale",
    }
    if set(stacked_experts) != required:
        raise ValueError("position-major expert bank must contain exactly six arrays")
    if not isinstance(weights, np.ndarray) or weights.ndim != 2:
        raise ValueError("position-major route weights must have shape [positions, 16]")
    if weights.shape[1] != 16:
        raise ValueError("position-major route weights must contain 16 routes")
    if latents.ndim == 3 and latents.shape[1] == 1:
        latent32 = latents[:, 0, :]
    elif latents.ndim == 2:
        latent32 = latents
    else:
        raise ValueError("position-major latents must have shape [positions, hidden]")
    positions = int(latent32.shape[0])
    if weights.shape[0] != positions:
        raise ValueError("position-major latent and route position counts differ")
    for name, value in stacked_experts.items():
        if value.shape[0] != positions or value.shape[1] != 16:
            raise ValueError(f"{name} does not have shape [positions, 16, ...]")

    latent32 = latent32 if latent32.dtype == mx.float32 else latent32.astype(mx.float32)
    inputs = mx.broadcast_to(
        latent32[:, None, None, :],
        (positions, 16, 1, latent32.shape[-1]),
    )

    def projection(value: mx.array, name: str) -> mx.array:
        packed = stacked_experts[f"{name}_packed"]
        if packed.dtype != mx.uint32:
            packed = packed.view(mx.uint32)
        scales = stacked_experts[f"{name}_scale"]
        return mx.quantized_matmul(
            value,
            packed,
            scales,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )

    gate = projection(inputs, "w1")
    up = projection(inputs, "w3")
    outputs = projection(situ(gate, up), "w2")[:, :, 0, :]
    return mx.sum(
        outputs * mx.array(weights, dtype=mx.float32)[:, :, None],
        axis=1,
    )


def routed_experts_sparse_position_major(
    latents: mx.array,
    experts_by_id: dict[int, dict[str, mx.array]],
    expert_ids: np.ndarray,
    weights: np.ndarray,
) -> mx.array:
    """Compute a position window grouped by unique expert, preserving order.

    Each expert's selected positions share one weight reference and one set
    of three quantized dispatches.  Unlike a dense ``[positions,16,...]``
    stack, this does not materialize duplicate expert weights.  Contributions
    are placed back into their original position/route slots and reduced in
    the same left-to-right route order as ``routed_experts``.
    """
    if expert_ids.ndim != 2 or weights.shape != expert_ids.shape:
        raise ValueError("expert IDs and weights must have shape [positions, 16]")
    if latents.ndim == 3 and latents.shape[1] == 1:
        latents = latents[:, 0, :]
    if latents.ndim != 2 or latents.shape[0] != expert_ids.shape[0]:
        raise ValueError("latents must have shape [positions, hidden]")
    latent32 = latents if latents.dtype == mx.float32 else latents.astype(mx.float32)
    positions = int(expert_ids.shape[0])
    contributions: list[list[mx.array | None]] = [
        [None] * int(expert_ids.shape[1]) for _ in range(positions)
    ]
    for expert_id in dict.fromkeys(int(value) for value in expert_ids.reshape(-1)):
        if expert_id not in experts_by_id:
            raise ValueError(f"missing expert {expert_id}")
        slots = [
            (position, slot)
            for position in range(positions)
            for slot in range(int(expert_ids.shape[1]))
            if int(expert_ids[position, slot]) == expert_id
        ]
        inputs = mx.stack([latent32[position] for position, _slot in slots])[:, None, :]
        arrays = experts_by_id[expert_id]

        def projection(value: mx.array, name: str) -> mx.array:
            packed = arrays[f"{name}_packed"]
            if packed.dtype != mx.uint32:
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

        activated = situ(projection(inputs, "w1"), projection(inputs, "w3"))
        outputs = projection(activated, "w2")
        for index, (position, slot) in enumerate(slots):
            contributions[position][slot] = outputs[index] * float(weights[position, slot])
    rows = []
    for row in contributions:
        if any(value is None for value in row):
            raise RuntimeError("sparse position-major reduction has an empty slot")
        # Match routed_experts exactly: stack route contributions, then let
        # the same MLX reduction kernel perform the ordered route reduction.
        rows.append(mx.sum(mx.stack(row), axis=0))
    return mx.concatenate(rows, axis=0)


def routed_experts_grouped(
    latent: mx.array,
    grouped_u8: tuple[mx.array, ...],
    weights: np.ndarray,
) -> mx.array:
    """Run 16 experts from persistent projection-major external buffers.

    The expression is the bit-exact grouped implementation validated by the
    routed-expert harness. Unlike ``routed_experts_batched``, its inputs are
    already grouped, so it constructs no per-expert MLX arrays and performs
    no ``mx.stack``.
    """
    if len(grouped_u8) != 6:
        raise ValueError("grouped expert input must contain six arrays")
    if grouped_u8[0].shape[0] != 16 or len(weights) != 16:
        raise ValueError("grouped expert computation requires exactly 16 experts")
    packed = tuple(
        value.view(mx.uint32) if index in (0, 2, 4) else value
        for index, value in enumerate(grouped_u8)
    )
    latent32 = latent if latent.dtype == mx.float32 else latent.astype(mx.float32)
    inputs = mx.broadcast_to(latent32, (16, 1, latent32.shape[-1]))

    def projection(value: mx.array, packed_index: int, scale_index: int) -> mx.array:
        return mx.quantized_matmul(
            value,
            packed[packed_index],
            packed[scale_index],
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )

    gate = projection(inputs, 0, 1)
    up = projection(inputs, 4, 5)
    down = projection(situ(gate, up), 2, 3)[:, 0, :]
    return mx.sum(
        down * mx.array(weights, dtype=mx.float32)[:, None],
        axis=0,
    )


def routed_experts_profiled(
    latent: mx.array,
    experts: list[dict[str, mx.array]],
    weights: np.ndarray,
) -> tuple[mx.array, dict[str, float | int]]:
    """Barrier-based diagnostic decomposition of the production expression.

    The arithmetic and expert order match ``routed_experts``. Barriers are
    intentionally inserted between logical stages, so these timings rank
    isolated work but are not additive production latency.
    """
    latent32 = latent if latent.dtype == mx.float32 else latent.astype(mx.float32)

    started = time.perf_counter()
    gates = [
        benchmark_packed_expert._mxfp4_matvec(
            latent32, arrays["w1_packed"], arrays["w1_scale"]
        )
        for arrays in experts
    ]
    ups = [
        benchmark_packed_expert._mxfp4_matvec(
            latent32, arrays["w3_packed"], arrays["w3_scale"]
        )
        for arrays in experts
    ]
    mx.eval(*gates, *ups)
    gate_up_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    activated = [situ(gate, up) for gate, up in zip(gates, ups)]
    mx.eval(*activated)
    activation_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    downs = [
        benchmark_packed_expert._mxfp4_matvec(
            value, arrays["w2_packed"], arrays["w2_scale"]
        )
        for value, arrays in zip(activated, experts)
    ]
    mx.eval(*downs)
    down_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    weighted = [
        output * float(route_weight)
        for output, route_weight in zip(downs, weights)
    ]
    mx.eval(*weighted)
    route_weight_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    result = mx.sum(mx.stack(weighted), axis=0)
    mx.eval(result)
    combine_ms = (time.perf_counter() - started) * 1000

    profile: dict[str, float | int] = {
        "gate_up_ms": gate_up_ms,
        "activation_ms": activation_ms,
        "down_ms": down_ms,
        "route_weight_ms": route_weight_ms,
        "combine_ms": combine_ms,
        "barrier_total_ms": (
            gate_up_ms
            + activation_ms
            + down_ms
            + route_weight_ms
            + combine_ms
        ),
        "expert_count": len(experts),
        "quantized_matmul_ops": len(experts) * 3,
        "gate_up_quantized_matmul_ops": len(experts) * 2,
        "down_quantized_matmul_ops": len(experts),
    }
    return result, profile


def selected_moe(
    hidden: mx.array,
    routed_down: mx.array,
    routed_up: mx.array,
    routed_norm: mx.array,
    experts: list[dict[str, mx.array]],
    weights: np.ndarray,
    shared_gate: mx.array,
    shared_up: mx.array,
    shared_down: mx.array,
    *,
    batch_expert_compute: bool = False,
) -> mx.array:
    """Complete K3 MoE calculation after a layer's real router selects experts.

    routed_down/routed_up/shared_gate/shared_up/shared_down are routed
    through quantized_linear.linear so a resident weight arriving as a
    (quantized, scales, biases, bits, group_size, mode) tuple (see
    resident_weights.py) is computed via mx.quantized_matmul with no dense
    dequantize intermediate; a plain mx.array still gets the exact original
    `@ mx.transpose(weight)`. routed_norm is a 1D norm vector, never
    quantized, and is untouched here. `hidden` is 2D (1, dim) here (unlike
    kda.py/mla.py's 1D hidden) -- verified empirically that
    mx.quantized_matmul handles this batch dimension correctly.
    """
    latent, shared = prepare_selected_moe(
        hidden, routed_down, shared_gate, shared_up, shared_down
    )
    return finish_selected_moe(
        latent,
        routed_up,
        routed_norm,
        experts,
        weights,
        shared,
        batch_expert_compute=batch_expert_compute,
    )


def prepare_selected_moe(
    hidden: mx.array,
    routed_down: mx.array,
    shared_gate: mx.array,
    shared_up: mx.array,
    shared_down: mx.array,
) -> tuple[mx.array, mx.array]:
    """Build the expert-independent MoE work, suitable for async evaluation."""
    latent = _quantized_linear(hidden, routed_down)[0]
    shared = _quantized_linear(
        situ(
            _quantized_linear(hidden, shared_gate),
            _quantized_linear(hidden, shared_up),
        ),
        shared_down,
    )
    return latent, shared


def finish_selected_moe(
    latent: mx.array,
    routed_up: mx.array,
    routed_norm: mx.array,
    experts: list[dict[str, mx.array]],
    weights: np.ndarray,
    shared: mx.array,
    *,
    batch_expert_compute: bool = False,
) -> mx.array:
    """Finish MoE after expert-independent work and expert bytes are ready."""
    routed_sum = (
        routed_experts_batched(latent, experts, weights)
        if batch_expert_compute
        else routed_experts(latent, experts, weights)
    )
    return finish_routed_sum(routed_sum, routed_up, routed_norm, shared)


def finish_routed_sum(
    routed_sum: mx.array,
    routed_up: mx.array,
    routed_norm: mx.array,
    shared: mx.array,
) -> mx.array:
    """Apply the post-expert normalization/up projection and shared residual."""
    variance = mx.mean(routed_sum**2, keepdims=True)
    routed = routed_sum * mx.rsqrt(variance + 1e-5) * routed_norm
    routed = _quantized_linear(routed, routed_up)
    return routed + shared[0]


# Compatibility name retained for the recorded Layer 1 benchmark.
selected_layer1_moe = selected_moe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--shard", type=Path, default=SHARD)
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

    def router_scores() -> mx.array:
        return mx.sigmoid(
            hidden.astype(mx.float32) @ mx.transpose(gate.astype(mx.float32))
        )

    # Compile before measuring the steady router.
    mx.eval(router_scores())
    router_started = time.perf_counter()
    scores = router_scores()
    mx.eval(scores)
    scores_np = np.asarray(scores[0])
    correction_np = np.asarray(correction)
    chosen = np.argpartition(scores_np + correction_np, -16)[-16:]
    weights = scores_np[chosen]
    weights /= weights.sum() + 1e-20
    router_ms = (time.perf_counter() - router_started) * 1000

    mx.eval(hidden @ mx.transpose(routed_down))
    projection_started = time.perf_counter()
    latent = hidden @ mx.transpose(routed_down)
    mx.eval(latent)
    down_project_ms = (time.perf_counter() - projection_started) * 1000
    latent = latent[0]

    # Compile the packed shapes once. Expert 0 need not be one of the choices.
    warm_arrays = load_packed_expert(shard, 0)
    mx.eval(packed_expert(latent, **warm_arrays))
    del warm_arrays
    mx.clear_cache()

    expert_load_ms = 0.0
    details = []
    selected_arrays = []
    for expert in chosen.tolist():
        load_started = time.perf_counter()
        arrays = load_packed_expert(shard, expert)
        load_ms = (time.perf_counter() - load_started) * 1000
        expert_load_ms += load_ms
        details.append((expert, load_ms))
        selected_arrays.append(arrays)

    # The old synchronized accumulation is retained as a numerical oracle.
    reference = mx.zeros((3584,), dtype=mx.float32)
    for arrays, route_weight in zip(selected_arrays, weights.tolist()):
        reference = reference + packed_expert(latent, **arrays) * route_weight
        mx.eval(reference)
    reference_np = np.asarray(reference)

    routed_sum = routed_experts(latent, selected_arrays, weights)
    mx.eval(routed_sum)
    optimized_np = np.asarray(routed_sum)
    routed_error = np.abs(optimized_np - reference_np)
    routed_relative_l2 = float(
        np.linalg.norm(routed_error) / (np.linalg.norm(reference_np) + 1e-20)
    )

    for _ in range(args.warmup):
        mx.eval(routed_experts(latent, selected_arrays, weights))
    expert_samples = []
    for _ in range(args.iterations):
        compute_started = time.perf_counter()
        mx.eval(routed_experts(latent, selected_arrays, weights))
        expert_samples.append((time.perf_counter() - compute_started) * 1000)
    expert_compute_ms = float(np.median(expert_samples))

    finish_started = time.perf_counter()
    variance = mx.mean(routed_sum**2, keepdims=True)
    routed = routed_sum * mx.rsqrt(variance + 1e-5) * routed_norm
    routed = routed @ mx.transpose(routed_up)
    mx.eval(routed)
    finish_ms = (time.perf_counter() - finish_started) * 1000

    shared_load_started = time.perf_counter()
    shared_gate = load_bf16(shard, f"{BLOCK}.shared_experts.gate_proj.weight")
    shared_up = load_bf16(shard, f"{BLOCK}.shared_experts.up_proj.weight")
    shared_down = load_bf16(shard, f"{BLOCK}.shared_experts.down_proj.weight")
    shared_load_ms = (time.perf_counter() - shared_load_started) * 1000
    shared_compute_started = time.perf_counter()
    shared = situ(
        hidden @ mx.transpose(shared_gate), hidden @ mx.transpose(shared_up)
    ) @ mx.transpose(shared_down)
    output = routed + shared[0]
    mx.eval(output)
    shared_compute_ms = (time.perf_counter() - shared_compute_started) * 1000

    output_np = np.asarray(output)
    complete = selected_layer1_moe(
        hidden,
        routed_down,
        routed_up,
        routed_norm,
        selected_arrays,
        weights,
        shared_gate,
        shared_up,
        shared_down,
    )
    mx.eval(complete)
    complete_np = np.asarray(complete)
    complete_error = np.abs(complete_np - output_np)
    for _ in range(args.warmup):
        mx.eval(
            selected_layer1_moe(
                hidden,
                routed_down,
                routed_up,
                routed_norm,
                selected_arrays,
                weights,
                shared_gate,
                shared_up,
                shared_down,
            )
        )
    complete_samples = []
    for _ in range(args.iterations):
        complete_started = time.perf_counter()
        mx.eval(
            selected_layer1_moe(
                hidden,
                routed_down,
                routed_up,
                routed_norm,
                selected_arrays,
                weights,
                shared_gate,
                shared_up,
                shared_down,
            )
        )
        complete_samples.append((time.perf_counter() - complete_started) * 1000)
    complete_median_ms = float(np.median(complete_samples))
    print("chosen_experts=" + ",".join(map(str, chosen.tolist())))
    print(
        f"static_load_ms={static_load_ms:.2f} router_ms={router_ms:.3f} "
        f"down_project_ms={down_project_ms:.3f}"
    )
    print(
        f"packed_expert_load_ms={expert_load_ms:.2f} "
        f"packed_expert_compute_ms median={expert_compute_ms:.3f} "
        f"p10={np.percentile(expert_samples, 10):.3f} "
        f"p90={np.percentile(expert_samples, 90):.3f}"
    )
    print(
        f"batched_vs_sequential max_abs_error={routed_error.max():.6g} "
        f"relative_l2={routed_relative_l2:.6g}"
    )
    print(
        f"norm_and_up_ms={finish_ms:.3f} shared_load_ms={shared_load_ms:.2f} "
        f"shared_compute_ms={shared_compute_ms:.3f}"
    )
    print(
        f"output shape={output_np.shape} min={output_np.min():.5g} "
        f"max={output_np.max():.5g} finite={np.isfinite(output_np).all()}"
    )
    print(
        f"complete_selected_layer1_moe_ms median={complete_median_ms:.3f} "
        f"p10={np.percentile(complete_samples, 10):.3f} "
        f"p90={np.percentile(complete_samples, 90):.3f} "
        f"max_abs_error={complete_error.max():.6g}"
    )
    print(
        f"metal_memory active={mx.get_active_memory() / 2**20:.1f}MiB "
        f"peak={mx.get_peak_memory() / 2**20:.1f}MiB"
    )
    print("per_expert:")
    for expert, load_ms in details:
        print(f"  id={expert:3d} load_ms={load_ms:.2f}")

    if args.json:
        result = {
            "chosen_experts": chosen.tolist(),
            "route_weights": weights.tolist(),
            "static_load_ms": static_load_ms,
            "router_ms": router_ms,
            "down_project_ms": down_project_ms,
            "packed_expert_load_ms": expert_load_ms,
            "packed_expert_compute_ms": {
                "median": expert_compute_ms,
                "p10": float(np.percentile(expert_samples, 10)),
                "p90": float(np.percentile(expert_samples, 90)),
                "iterations": args.iterations,
            },
            "batched_vs_sequential": {
                "max_abs_error": float(routed_error.max()),
                "relative_l2": routed_relative_l2,
            },
            "norm_and_up_ms": finish_ms,
            "shared_load_ms": shared_load_ms,
            "shared_compute_ms": shared_compute_ms,
            "complete_selected_layer1_moe_ms": {
                "median": complete_median_ms,
                "p10": float(np.percentile(complete_samples, 10)),
                "p90": float(np.percentile(complete_samples, 90)),
                "iterations": args.iterations,
                "max_abs_error_vs_staged": float(complete_error.max()),
            },
            "output": {
                "shape": list(output_np.shape),
                "min": float(output_np.min()),
                "max": float(output_np.max()),
                "finite": bool(np.isfinite(output_np).all()),
            },
            "metal_memory_mib": {
                "active": mx.get_active_memory() / 2**20,
                "peak": mx.get_peak_memory() / 2**20,
            },
            "per_expert_load_ms": [
                {"expert": expert, "load_ms": load_ms}
                for expert, load_ms in details
            ],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
