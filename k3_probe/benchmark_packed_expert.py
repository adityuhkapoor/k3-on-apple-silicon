#!/usr/bin/env python3
"""Validate and time a complete K3 expert using packed Metal matvecs."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_expert import run_expert
from mxfp4 import decode_mxfp4
from mxfp4_metal import mxfp4_matvec_parallel
from safetensor_reader import SafeTensorShard


PREFIX = "language_model.model.layers.1.block_sparse_moe.experts"


def situ(gate: mx.array, up: mx.array) -> mx.array:
    return (4.0 * mx.tanh(gate / 4.0) * mx.sigmoid(gate)) * (
        25.0 * mx.tanh(up / 25.0)
    )


USE_NATIVE_MXFP4 = True


def _mxfp4_matvec(x: mx.array, packed: mx.array, scale: mx.array) -> mx.array:
    """One packed-MXFP4 matvec.

    MLX 0.29.4+ computes this natively and measured 2.56x faster than
    mxfp4_metal.mxfp4_matvec_parallel on a real K3 expert (0.1828 ms vs
    0.4675 ms, agreement rel_L2 7.7e-08). The custom kernel was written when
    mx.quantized_matmul(mode="mxfp4") returned garbage for float16
    activations -- a real MLX bug, fixed in 0.29.4 -- and outlived its reason.
    It is kept behind USE_NATIVE_MXFP4 for comparison.

    K3 stores the packed nibbles as uint8; mx.quantized_matmul wants uint32.
    A plain reinterpret works, so K3's nibble order already matches MLX's.
    """
    if not USE_NATIVE_MXFP4:
        return mxfp4_matvec_parallel(x, packed, scale, threads=32)
    return mx.quantized_matmul(
        x if x.dtype == mx.float32 else x.astype(mx.float32),
        packed if packed.dtype == mx.uint32 else packed.view(mx.uint32),
        scale,
        transpose=True,
        group_size=32,
        bits=4,
        mode="mxfp4",
    )


def packed_expert(
    x: mx.array,
    w1_packed: mx.array,
    w1_scale: mx.array,
    w2_packed: mx.array,
    w2_scale: mx.array,
    w3_packed: mx.array,
    w3_scale: mx.array,
) -> mx.array:
    gate = _mxfp4_matvec(x, w1_packed, w1_scale)
    up = _mxfp4_matvec(x, w3_packed, w3_scale)
    return _mxfp4_matvec(situ(gate, up), w2_packed, w2_scale)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--shard",
        type=Path,
        default=Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe" / "model-00002-of-000096.safetensors",
    )
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    shard = SafeTensorShard(args.shard)
    prefix = f"{PREFIX}.{args.expert}"

    raw = {}
    load_started = time.perf_counter()
    for projection in ("w1", "w2", "w3"):
        raw[f"{projection}_packed"] = shard.numpy(
            f"{prefix}.{projection}.weight_packed"
        )
        raw[f"{projection}_scale"] = shard.numpy(
            f"{prefix}.{projection}.weight_scale"
        )
    disk_read_ms = (time.perf_counter() - load_started) * 1000
    arrays = {name: mx.array(value) for name, value in raw.items()}
    mx.eval(*arrays.values())

    rng = np.random.default_rng(20260727)
    x_np = rng.standard_normal(3584, dtype=np.float32)
    x = mx.array(x_np, dtype=mx.float16)
    direct = packed_expert(x, **arrays)

    dense_weights = {
        projection: mx.array(
            decode_mxfp4(
                raw[f"{projection}_packed"], raw[f"{projection}_scale"]
            ),
            dtype=mx.float32,
        )
        for projection in ("w1", "w2", "w3")
    }
    reference = run_expert(
        mx.array(x_np)[None, :],
        dense_weights["w1"],
        dense_weights["w2"],
        dense_weights["w3"],
    )[0]
    mx.eval(direct, reference)
    direct_np = np.asarray(direct)
    reference_np = np.asarray(reference)
    error = np.abs(direct_np - reference_np)

    del dense_weights
    mx.clear_cache()
    for _ in range(args.warmup):
        mx.eval(packed_expert(x, **arrays))
    samples = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        mx.eval(packed_expert(x, **arrays))
        samples.append((time.perf_counter() - started) * 1000)

    print(f"expert={args.expert} packed_bytes={sum(v.nbytes for v in raw.values())}")
    print(f"disk_read_ms={disk_read_ms:.3f}")
    print(
        f"correctness max_abs_error={error.max():.6g} "
        f"mean_abs_error={error.mean():.6g} "
        f"relative_l2={np.linalg.norm(error) / np.linalg.norm(reference_np):.6g}"
    )
    print(
        f"packed_expert_ms median={np.median(samples):.3f} "
        f"p10={np.percentile(samples, 10):.3f} "
        f"p90={np.percentile(samples, 90):.3f}"
    )
    print(
        f"metal_memory active={mx.get_active_memory() / 2**20:.1f}MiB "
        f"peak={mx.get_peak_memory() / 2**20:.1f}MiB"
    )


if __name__ == "__main__":
    main()
