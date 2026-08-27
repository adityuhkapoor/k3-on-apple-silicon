#!/usr/bin/env python3
"""Test lossless coalesced evaluation of independent router expressions."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_moe import load_bf16
from safetensor_reader import get_shard


def route_scores(hidden, gate):
    return mx.sigmoid(
        hidden.astype(mx.float32) @ mx.transpose(gate.astype(mx.float32))
    )


def sequential(hiddens, gate):
    rows = []
    started = time.perf_counter_ns()
    for hidden in hiddens:
        score = route_scores(hidden, gate)
        mx.eval(score)
        rows.append(np.asarray(score).copy())
    return (time.perf_counter_ns() - started) / 1e6, rows


def coalesced(hiddens, gate):
    started = time.perf_counter_ns()
    scores = [route_scores(hidden, gate) for hidden in hiddens]
    mx.eval(*scores)
    rows = [np.asarray(score).copy() for score in scores]
    return (time.perf_counter_ns() - started) / 1e6, rows


def summary(values):
    return {
        "median_ms": statistics.median(values),
        "mean_ms": statistics.fmean(values),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=33)
    parser.add_argument("--positions", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)

    shard = get_shard(
        args.cache / f"model-{args.layer + 1:05d}-of-000096.safetensors"
    )
    prefix = f"language_model.model.layers.{args.layer}.block_sparse_moe"
    gate = load_bf16(shard, f"{prefix}.gate.weight")
    rng = np.random.default_rng(20260730)
    hiddens = [
        mx.array(rng.standard_normal(7168), dtype=mx.float32)
        for _ in range(args.positions)
    ]
    mx.eval(gate, *hiddens)

    reference = None
    for index in range(args.warmups):
        methods = (sequential, coalesced)
        if index % 2:
            methods = methods[::-1]
        for method in methods:
            _, rows = method(hiddens, gate)
            if reference is None:
                reference = rows
            elif any(
                not np.array_equal(expected, actual)
                for expected, actual in zip(reference, rows)
            ):
                raise RuntimeError(f"{method.__name__} score mismatch")

    samples = {"sequential": [], "coalesced": []}
    for index in range(args.repeats):
        methods = (sequential, coalesced)
        if index % 2:
            methods = methods[::-1]
        for method in methods:
            elapsed, rows = method(hiddens, gate)
            if any(
                not np.array_equal(expected, actual)
                for expected, actual in zip(reference, rows)
            ):
                raise RuntimeError(f"{method.__name__} repeat mismatch")
            samples[method.__name__].append(elapsed)

    baseline = summary(samples["sequential"])
    candidate = summary(samples["coalesced"])
    result = {
        "schema": "k3.router_coalesced_eval.v1",
        "layer": args.layer,
        "positions": args.positions,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "score_bytes_exact": True,
        "sequential": baseline,
        "coalesced": candidate,
        "speedup": baseline["median_ms"] / candidate["median_ms"],
        "decision": (
            "advance" if baseline["median_ms"] / candidate["median_ms"] >= 1.1
            else "reject"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
