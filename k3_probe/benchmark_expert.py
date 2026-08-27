#!/usr/bin/env python3
"""Run and time one genuine Kimi K3 routed expert on Apple Metal."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mxfp4 import decode_mxfp4
from safetensor_reader import SafeTensorShard


PREFIX = "language_model.model.layers.1.block_sparse_moe.experts"


def situ(gate: mx.array, up: mx.array) -> mx.array:
    # Official K3 configuration: beta=4, linear_beta=25.
    gate = 4.0 * mx.tanh(gate / 4.0) * mx.sigmoid(gate)
    up = 25.0 * mx.tanh(up / 25.0)
    return gate * up


def load_projection(
    shard: SafeTensorShard, expert: int, projection: str
) -> tuple[mx.array, float]:
    name = f"{PREFIX}.{expert}.{projection}"
    started = time.perf_counter()
    packed = shard.numpy(f"{name}.weight_packed")
    scales = shard.numpy(f"{name}.weight_scale")
    dense = decode_mxfp4(packed, scales)
    weight = mx.array(dense, dtype=mx.float16)
    mx.eval(weight)
    return weight, time.perf_counter() - started


def run_expert(
    x: mx.array, w1: mx.array, w2: mx.array, w3: mx.array
) -> mx.array:
    gate = x @ mx.transpose(w1)
    up = x @ mx.transpose(w3)
    return situ(gate, up) @ mx.transpose(w2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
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
    mx.reset_peak_memory()

    shard = SafeTensorShard(args.shard)
    weights = {}
    load_times = {}
    for projection in ("w1", "w2", "w3"):
        weights[projection], load_times[projection] = load_projection(
            shard, args.expert, projection
        )

    rng = np.random.default_rng(20260727)
    x = mx.array(
        rng.standard_normal((args.batch, 3584), dtype=np.float32),
        dtype=mx.float16,
    )
    mx.eval(x)

    for _ in range(args.warmup):
        mx.eval(run_expert(x, weights["w1"], weights["w2"], weights["w3"]))

    samples = []
    output = None
    for _ in range(args.iterations):
        started = time.perf_counter()
        output = run_expert(x, weights["w1"], weights["w2"], weights["w3"])
        mx.eval(output)
        samples.append(time.perf_counter() - started)

    assert output is not None
    samples_ms = np.asarray(samples) * 1000
    output_np = np.asarray(output, dtype=np.float32)
    print(f"expert={args.expert} batch={args.batch}")
    print(
        "load_and_decode_ms "
        + " ".join(f"{name}={value * 1000:.2f}" for name, value in load_times.items())
    )
    print(
        f"metal_ms median={np.median(samples_ms):.3f} "
        f"p10={np.percentile(samples_ms, 10):.3f} "
        f"p90={np.percentile(samples_ms, 90):.3f}"
    )
    print(f"per_token_ms={np.median(samples_ms) / args.batch:.3f}")
    print(
        f"output shape={output_np.shape} min={output_np.min():.5g} "
        f"max={output_np.max():.5g} finite={np.isfinite(output_np).all()}"
    )
    print(
        f"metal_memory active={mx.get_active_memory() / 2**20:.1f}MiB "
        f"peak={mx.get_peak_memory() / 2**20:.1f}MiB"
    )


if __name__ == "__main__":
    main()
