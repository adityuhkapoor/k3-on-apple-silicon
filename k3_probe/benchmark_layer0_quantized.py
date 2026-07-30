#!/usr/bin/env python3
"""Quantize K3's dense Layer 0 MLP to MXFP4 and benchmark direct MLX kernels."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_moe import load_bf16
from benchmark_multilayer import CACHE
from benchmark_packed_expert import situ
from safetensor_reader import SafeTensorShard


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--mode", choices=("mxfp4", "affine"), default="mxfp4")
    parser.add_argument("--bits", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument(
        "--down-bits",
        type=int,
        choices=(2, 4, 8),
        help="override precision for down_proj",
    )
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument(
        "--activation-dtype",
        choices=("float16", "bfloat16", "float32"),
        help="dtype for the quantized-path activation "
        "(default: bfloat16 for mxfp4, float16 for affine)",
    )
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    activation_dtype = args.activation_dtype or (
        "bfloat16" if args.mode == "mxfp4" else "float16"
    )
    activation_mx_dtype = {
        "float16": mx.float16,
        "bfloat16": mx.bfloat16,
        "float32": mx.float32,
    }[activation_dtype]
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()
    shard = SafeTensorShard(args.cache / "model-00001-of-000096.safetensors")
    prefix = "language_model.model.layers.0.mlp"
    rng = np.random.default_rng(20260727)
    hidden_values = rng.standard_normal(7168)
    hidden_fp16 = mx.array(hidden_values, dtype=mx.float16)
    hidden = mx.array(hidden_values, dtype=activation_mx_dtype)

    weights = {}
    packed = {}
    quantize_ms = {}
    for name in ("gate_proj", "up_proj", "down_proj"):
        projection_bits = (
            args.down_bits
            if name == "down_proj" and args.down_bits is not None
            else args.bits
        )
        weight = load_bf16(shard, f"{prefix}.{name}.weight")
        weights[name] = weight
        started = time.perf_counter()
        quantized, scales = mx.quantize(
            weight,
            group_size=args.group_size,
            bits=projection_bits,
            mode=args.mode,
        ) if args.mode == "mxfp4" else (None, None)
        if args.mode == "affine":
            quantized, scales, biases = mx.quantize(
                weight,
                group_size=args.group_size,
                bits=projection_bits,
                mode=args.mode,
            )
            arrays = (quantized, scales, biases)
        else:
            arrays = (quantized, scales)
        mx.eval(*arrays)
        quantize_ms[name] = (time.perf_counter() - started) * 1000
        packed[name] = (arrays, projection_bits)

    def fp16_mlp() -> mx.array:
        return situ(
            hidden_fp16 @ mx.transpose(weights["gate_proj"]),
            hidden_fp16 @ mx.transpose(weights["up_proj"]),
        ) @ mx.transpose(weights["down_proj"])

    reference = fp16_mlp()
    mx.eval(reference)
    reference_np = np.asarray(reference)

    def quantized_mlp() -> mx.array:
        gate = mx.quantized_matmul(
            hidden,
            *packed["gate_proj"][0],
            group_size=args.group_size,
            bits=packed["gate_proj"][1],
            mode=args.mode,
        )
        up = mx.quantized_matmul(
            hidden,
            *packed["up_proj"][0],
            group_size=args.group_size,
            bits=packed["up_proj"][1],
            mode=args.mode,
        )
        return mx.quantized_matmul(
            situ(gate, up),
            *packed["down_proj"][0],
            group_size=args.group_size,
            bits=packed["down_proj"][1],
            mode=args.mode,
        )

    output = quantized_mlp()
    mx.eval(output)
    output_np = np.asarray(output.astype(mx.float32))
    reference_f32 = reference_np.astype(np.float32)
    output_f32 = output_np.astype(np.float32)
    error = output_f32 - reference_f32
    relative_l2 = float(
        np.linalg.norm(error) / (np.linalg.norm(reference_f32) + 1e-20)
    )
    if relative_l2 > 1.0:
        print(
            f"WARNING: relative_l2={relative_l2:.3f} > 1.0 -- this configuration "
            "is numerically broken (activation_dtype vs mode mismatch?)"
        )
    for _ in range(args.warmup):
        mx.eval(quantized_mlp())
        mx.eval(fp16_mlp())
    samples = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        mx.eval(quantized_mlp())
        samples.append((time.perf_counter() - started) * 1000)
    fp16_samples = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        mx.eval(fp16_mlp())
        fp16_samples.append((time.perf_counter() - started) * 1000)

    original_bytes = sum(int(weight.nbytes) for weight in weights.values())
    packed_bytes = sum(
        sum(int(array.nbytes) for array in arrays)
        for arrays, _ in packed.values()
    )
    result = {
        "layer": 0,
        "component": "dense_mlp",
        "quantization": (
            f"MLX {args.mode} bits={args.bits} group_size={args.group_size}"
            + (
                f" down_bits={args.down_bits}"
                if args.down_bits is not None
                else ""
            )
        ),
        "quantize_ms": quantize_ms,
        "activation_dtype": activation_dtype,
        "bits_per_projection": {
            name: projection_bits for name, (_, projection_bits) in packed.items()
        },
        "original_fp16_bytes": original_bytes,
        "packed_mxfp4_bytes": packed_bytes,
        "compression_ratio": original_bytes / packed_bytes,
        "steady_ms": {
            "median": float(np.median(samples)),
            "p10": float(np.percentile(samples, 10)),
            "p90": float(np.percentile(samples, 90)),
            "iterations": args.iterations,
        },
        "fp16_steady_ms": {
            "median": float(np.median(fp16_samples)),
            "p10": float(np.percentile(fp16_samples, 10)),
            "p90": float(np.percentile(fp16_samples, 90)),
            "iterations": args.iterations,
        },
        "quantized_speedup": float(np.median(fp16_samples) / np.median(samples)),
        "correctness": {
            "max_abs_error": float(np.max(np.abs(error))),
            "mean_abs_error": float(np.mean(np.abs(error))),
            "relative_l2": relative_l2,
            "reference_l2": float(np.linalg.norm(reference_f32)),
            "output_finite": bool(np.isfinite(output_np).all()),
        },
        "metal_memory_mib": {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        },
    }
    print(
        f"fp16_bytes={original_bytes} packed_bytes={packed_bytes} "
        f"compression={result['compression_ratio']:.3f}x"
    )
    print(
        f"quantize_ms={quantize_ms} steady_median_ms={np.median(samples):.3f} "
        f"p10={np.percentile(samples, 10):.3f} "
        f"p90={np.percentile(samples, 90):.3f}"
    )
    print(
        f"fp16_steady_median_ms={np.median(fp16_samples):.3f} "
        f"quantized_speedup={np.median(fp16_samples) / np.median(samples):.3f}x"
    )
    print(
        f"relative_l2={relative_l2:.6g} "
        f"max_abs_error={np.max(np.abs(error)):.6g} "
        f"finite={np.isfinite(output_np).all()}"
    )
    print(
        f"metal_active={mx.get_active_memory() / 2**20:.1f}MiB "
        f"peak={mx.get_peak_memory() / 2**20:.1f}MiB"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
