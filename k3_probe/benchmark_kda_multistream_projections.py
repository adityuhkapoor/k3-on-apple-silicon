#!/usr/bin/env python3
"""Isolated, default-off probe for independent KDA projection streams.

This intentionally does not alter ``kda.py``.  It compares the six independent
hidden-input projections in their production order (q, k, v, g, b, f_a),
using the same quantized_linear.linear -> mx.quantized_matmul path.  Timing
includes graph construction and complete synchronization of every result.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time

import mlx.core as mx
import numpy as np

from quantized_linear import linear
from safetensor_reader import SafeTensorShard


ORDER = ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_a_proj")
PREFIX = "language_model.model.layers.1.self_attn"
DEFAULT_SHARD = Path.home() / "Library/Caches/kimi-k3-probe/model-00002-of-000096.safetensors"


def packed_real_weights(path: Path) -> dict[str, tuple]:
    shard = SafeTensorShard(path)
    result = {}
    for name in ORDER:
        tensor_name = f"{PREFIX}.{name}.weight"
        dense = mx.array(shard.numpy(tensor_name), dtype=mx.float16)
        packed, scales, biases = mx.quantize(
            dense, group_size=64, bits=8, mode="affine"
        )
        mx.eval(packed, scales, biases)
        result[name] = (packed, scales, biases, 8, 64, "affine")
        del dense
        gc.collect()
        mx.clear_cache()
    return result


def packed_synthetic_weights(seed: int) -> dict[str, tuple]:
    # Exact production dimensions, verified from the real Layer-1 shard.
    rng = np.random.default_rng(seed)
    rows = {name: 12_288 for name in ORDER}
    rows["b_proj"] = 96
    rows["f_a_proj"] = 128
    result = {}
    for name in ORDER:
        dense = mx.array(
            rng.standard_normal((rows[name], 7168), dtype=np.float32) * 0.01,
            dtype=mx.float16,
        )
        packed, scales, biases = mx.quantize(
            dense, group_size=64, bits=8, mode="affine"
        )
        mx.eval(packed, scales, biases)
        result[name] = (packed, scales, biases, 8, 64, "affine")
        del dense
        gc.collect()
        mx.clear_cache()
    return result


def sequential(hidden, weights):
    outputs = tuple(linear(hidden, weights[name]) for name in ORDER)
    mx.eval(*outputs)
    return outputs


def multistream(hidden, weights, streams):
    outputs = []
    for name, stream in zip(ORDER, streams):
        with mx.stream(stream):
            outputs.append(linear(hidden, weights[name]))
    # mx.eval is the same completion barrier used by production profiling and
    # guarantees all requested result bytes are ready, including arrays whose
    # operations were assigned to non-default streams.
    mx.eval(*outputs)
    return tuple(outputs)


def digest(array) -> str:
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def summarize(samples):
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, default=DEFAULT_SHARD)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    mx.set_default_device(mx.gpu)
    weights = (
        packed_synthetic_weights(args.seed)
        if args.synthetic
        else packed_real_weights(args.shard)
    )
    rng = np.random.default_rng(args.seed + 1)
    hidden = mx.array(rng.standard_normal(7168, dtype=np.float32), dtype=mx.float16)
    mx.eval(hidden)
    streams = [mx.new_stream(mx.gpu) for _ in ORDER]

    reference = sequential(hidden, weights)
    candidate = multistream(hidden, weights, streams)
    exact = all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(reference, candidate)
    )

    for _ in range(args.warmups):
        sequential(hidden, weights)
        multistream(hidden, weights, streams)

    seq_samples, stream_samples = [], []
    # ABBA controls short thermal/order drift.
    cases = (
        (sequential, seq_samples),
        (multistream, stream_samples),
        (multistream, stream_samples),
        (sequential, seq_samples),
    )
    while len(seq_samples) < args.repeats or len(stream_samples) < args.repeats:
        for function, samples in cases:
            if len(samples) >= args.repeats:
                continue
            mx.synchronize(mx.gpu)
            started = time.perf_counter()
            if function is multistream:
                function(hidden, weights, streams)
            else:
                function(hidden, weights)
            samples.append((time.perf_counter() - started) * 1000)

    seq = summarize(seq_samples)
    multi = summarize(stream_samples)
    speedup = (seq["median_ms"] - multi["median_ms"]) / seq["median_ms"] * 100
    report = {
        "case": "synthetic_production_shapes" if args.synthetic else "real_layer_1",
        "projection_order": list(ORDER),
        "quantization": {"mode": "affine", "bits": 8, "group_size": 64},
        "exact": exact,
        "reference_sha256": [digest(x) for x in reference],
        "multistream_sha256": [digest(x) for x in candidate],
        "sequential": seq,
        "multistream": multi,
        "speedup_percent": speedup,
        "passes_10_percent_gate": exact and speedup >= 10.0,
        "timing_scope": "graph construction through mx.eval of every result",
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.json:
        args.json.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
