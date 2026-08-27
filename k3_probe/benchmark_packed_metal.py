#!/usr/bin/env python3
"""Validate and time direct packed K3 MXFP4 Metal calculation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mxfp4 import decode_mxfp4
from mxfp4_metal import mxfp4_matvec, mxfp4_matvec_parallel
from safetensor_reader import SafeTensorShard


PREFIX = "language_model.model.layers.1.block_sparse_moe.experts.0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--projection", choices=("w1", "w2", "w3"), default="w1")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument(
        "--shard",
        type=Path,
        default=Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe" / "model-00002-of-000096.safetensors",
    )
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()

    shard = SafeTensorShard(args.shard)
    base = f"{PREFIX}.{args.projection}"
    packed_np = shard.numpy(f"{base}.weight_packed")
    scales_np = shard.numpy(f"{base}.weight_scale")
    packed = mx.array(packed_np)
    scales = mx.array(scales_np)
    rng = np.random.default_rng(20260727)
    x_np = rng.standard_normal(packed_np.shape[1] * 2, dtype=np.float32)
    x = mx.array(x_np, dtype=mx.float16)
    mx.eval(packed, scales, x)

    # Dense reference, used only for validation.
    dense = mx.array(decode_mxfp4(packed_np, scales_np), dtype=mx.float32)
    reference = mx.array(x_np) @ mx.transpose(dense)
    operation = (
        (lambda: mxfp4_matvec_parallel(x, packed, scales, threads=args.threads))
        if args.parallel
        else (lambda: mxfp4_matvec(x, packed, scales))
    )
    direct = operation()
    mx.eval(reference, direct)
    reference_np = np.asarray(reference)
    direct_np = np.asarray(direct)
    error = np.abs(reference_np - direct_np)

    for _ in range(args.warmup):
        mx.eval(operation())
    samples = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        mx.eval(operation())
        samples.append((time.perf_counter() - started) * 1000)

    print(
        f"projection={args.projection} parallel={args.parallel} "
        f"threads={args.threads} packed={packed.shape} "
        f"input={x.shape} output={direct.shape}"
    )
    print(
        f"correctness max_abs_error={error.max():.6g} "
        f"mean_abs_error={error.mean():.6g} "
        f"relative_l2={np.linalg.norm(error) / np.linalg.norm(reference_np):.6g}"
    )
    print(
        f"packed_metal_ms median={np.median(samples):.3f} "
        f"p10={np.percentile(samples, 10):.3f} "
        f"p90={np.percentile(samples, 90):.3f}"
    )


if __name__ == "__main__":
    main()
