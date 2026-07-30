#!/usr/bin/env python3
"""Profile K3's fixed-record routed-expert transfer path, stage by stage.

This is deliberately standalone: it uses the real Layer 1 shard and the real
16-expert BOS route, but does not build the 55.5-GiB resident model.  It times
the boundaries that the full-depth ``expert_load_ms`` counter conflates:

  * parallel exact ``pread`` into fresh Python ``bytes`` objects;
  * zero-copy memoryview/NumPy tensor-view construction;
  * NumPy -> MLX array construction (submission/copy);
  * the following ``mx.eval`` materialization barrier;
  * first and repeated MXFP4 expert-kernel consumption.

It also measures a fixed-record alternative: read the same 16 discontiguous
expert records into one reusable layer arena with ``preadv``, copy that one
U8 arena into one MLX allocation, and derive all 96 tensors as fixed-offset
MLX views.  Outputs must match the production six-array representation.
Checkpoint files are opened read-only.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from benchmark_expert_storage import DEFAULT_EXPERTS
from benchmark_moe_packed import EXPERTS, SHARD, packed_expert, packed_expert_arrays
from safetensor_reader import DTYPES, SafeTensorShard


GIB = 2**30
EXPERT_BYTES = 17_547_264


def _sync() -> None:
    # A tiny already-materialized scalar is enough to establish that prior
    # queued MLX work has completed without adding a large allocation.
    marker = mx.array(0, dtype=mx.uint8)
    mx.eval(marker)


def _summary(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    return {
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "mean_ms": statistics.fmean(samples),
    }


def _expert_layout(
    shard: SafeTensorShard, expert: int
) -> tuple[int, int, list[tuple[str, int, int, tuple[int, ...], str]]]:
    """Return absolute record range and tensor offsets within that record."""
    entries: list[tuple[str, int, int, tuple[int, ...], str]] = []
    for projection in ("w1", "w2", "w3"):
        for kind in ("packed", "scale"):
            name = f"{EXPERTS}.{expert}.{projection}.weight_{kind}"
            info = shard.info(name)
            entries.append(
                (
                    f"{projection}_{kind}",
                    shard.data_start + info.start,
                    shard.data_start + info.end,
                    info.shape,
                    info.dtype,
                )
            )
    entries.sort(key=lambda item: item[1])
    start = entries[0][1]
    end = entries[-1][2]
    if end - start != EXPERT_BYTES:
        raise AssertionError(f"expert {expert}: {end - start} != {EXPERT_BYTES}")
    if any(left[2] != right[1] for left, right in zip(entries, entries[1:])):
        raise AssertionError(f"expert {expert}: six tensors are not contiguous")
    return start, end, entries


def _read_blob(
    fd: int, start: int, length: int
) -> tuple[bytes, float]:
    began = time.perf_counter_ns()
    blob = os.pread(fd, length, start)
    elapsed_ms = (time.perf_counter_ns() - began) / 1e6
    if len(blob) != length:
        raise EOFError(f"wanted {length:,} bytes, got {len(blob):,}")
    return blob, elapsed_ms


def _parallel_blobs(
    fd: int,
    layouts: dict[int, tuple[int, int, list]],
    experts: list[int],
    pool: ThreadPoolExecutor,
) -> tuple[dict[int, bytes], dict[str, Any]]:
    wall_started = time.perf_counter_ns()
    futures = {}
    for expert in experts:
        start, end, _ = layouts[expert]
        future = pool.submit(_read_blob, fd, start, end - start)
        futures[future] = expert
    blobs: dict[int, bytes] = {}
    service_ms: list[float] = []
    completion_order: list[int] = []
    for future in as_completed(futures):
        expert = futures[future]
        blob, elapsed_ms = future.result()
        blobs[expert] = blob
        service_ms.append(elapsed_ms)
        completion_order.append(expert)
    wall_ms = (time.perf_counter_ns() - wall_started) / 1e6
    return blobs, {
        "wall_ms": wall_ms,
        "worker_service_sum_ms": sum(service_ms),
        "worker_service_median_ms": statistics.median(service_ms),
        "worker_service_max_ms": max(service_ms),
        "completion_order": completion_order,
    }


def _numpy_views(
    blobs: dict[int, bytes],
    layouts: dict[int, tuple[int, int, list]],
    experts: list[int],
) -> dict[int, dict[str, np.ndarray]]:
    output: dict[int, dict[str, np.ndarray]] = {}
    for expert in experts:
        start, _, entries = layouts[expert]
        view = memoryview(blobs[expert])
        arrays: dict[str, np.ndarray] = {}
        for key, abs_start, abs_end, shape, dtype_name in entries:
            part = view[abs_start - start : abs_end - start]
            arrays[key] = np.frombuffer(part, dtype=DTYPES[dtype_name]).reshape(shape)
        output[expert] = arrays
    return output


def _mlx_six_arrays(
    numpy_arrays: dict[int, dict[str, np.ndarray]], experts: list[int]
) -> dict[int, dict[str, mx.array]]:
    return {
        expert: packed_expert_arrays(numpy_arrays[expert], evaluate=False)
        for expert in experts
    }


def _arena_read(
    fd: int,
    arena: bytearray,
    layouts: dict[int, tuple[int, int, list]],
    experts: list[int],
    pool: ThreadPoolExecutor,
) -> dict[str, Any]:
    """Read each fixed record directly into its disjoint reusable arena slot."""
    arena_view = memoryview(arena)

    def fill(position: int, expert: int) -> float:
        start, end, _ = layouts[expert]
        destination = arena_view[
            position * EXPERT_BYTES : (position + 1) * EXPERT_BYTES
        ]
        began = time.perf_counter_ns()
        got = os.preadv(fd, [destination], start)
        elapsed_ms = (time.perf_counter_ns() - began) / 1e6
        if got != end - start:
            raise EOFError(f"expert {expert}: wanted {end-start:,}, got {got:,}")
        return elapsed_ms

    wall_started = time.perf_counter_ns()
    service_ms = list(pool.map(lambda pair: fill(*pair), enumerate(experts)))
    return {
        "wall_ms": (time.perf_counter_ns() - wall_started) / 1e6,
        "worker_service_sum_ms": sum(service_ms),
        "worker_service_median_ms": statistics.median(service_ms),
        "worker_service_max_ms": max(service_ms),
    }


def _mlx_views_from_arena(
    arena_array: mx.array,
    layouts: dict[int, tuple[int, int, list]],
    experts: list[int],
) -> dict[int, dict[str, mx.array]]:
    output: dict[int, dict[str, mx.array]] = {}
    for position, expert in enumerate(experts):
        record_start, _, entries = layouts[expert]
        slot_start = position * EXPERT_BYTES
        arrays: dict[str, mx.array] = {}
        for key, abs_start, abs_end, shape, _dtype_name in entries:
            start = slot_start + abs_start - record_start
            end = slot_start + abs_end - record_start
            array = arena_array[start:end].reshape(shape)
            if key.endswith("_packed"):
                array = array.view(mx.uint32)
            arrays[key] = array
        output[expert] = arrays
    return output


def _flatten(arrays: dict[int, dict[str, mx.array]], experts: list[int]) -> list[mx.array]:
    return [value for expert in experts for value in arrays[expert].values()]


def _expert_outputs(
    arrays: dict[int, dict[str, mx.array]],
    experts: list[int],
    latent: mx.array,
) -> list[mx.array]:
    return [packed_expert(latent, **arrays[expert]) for expert in experts]


def _measure_iteration(
    fd: int,
    layouts: dict[int, tuple[int, int, list]],
    experts: list[int],
    pool: ThreadPoolExecutor,
    latent: mx.array,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    _sync()
    blobs, read_stats = _parallel_blobs(fd, layouts, experts, pool)

    began = time.perf_counter_ns()
    numpy_arrays = _numpy_views(blobs, layouts, experts)
    numpy_views_ms = (time.perf_counter_ns() - began) / 1e6

    _sync()
    began = time.perf_counter_ns()
    mlx_arrays = _mlx_six_arrays(numpy_arrays, experts)
    mlx_construct_ms = (time.perf_counter_ns() - began) / 1e6

    began = time.perf_counter_ns()
    mx.eval(*_flatten(mlx_arrays, experts))
    mlx_eval_ms = (time.perf_counter_ns() - began) / 1e6

    _sync()
    began = time.perf_counter_ns()
    outputs = _expert_outputs(mlx_arrays, experts, latent)
    mx.eval(*outputs)
    first_compute_ms = (time.perf_counter_ns() - began) / 1e6

    began = time.perf_counter_ns()
    repeated = _expert_outputs(mlx_arrays, experts, latent)
    mx.eval(*repeated)
    repeated_compute_ms = (time.perf_counter_ns() - began) / 1e6
    output_np = [np.asarray(value) for value in repeated]

    result = {
        "parallel_pread": read_stats,
        "numpy_views_ms": numpy_views_ms,
        "mlx_construct_ms": mlx_construct_ms,
        "mlx_eval_ms": mlx_eval_ms,
        "first_compute_ms": first_compute_ms,
        "repeated_compute_ms": repeated_compute_ms,
        "sum_serial_stages_ms": (
            read_stats["wall_ms"]
            + numpy_views_ms
            + mlx_construct_ms
            + mlx_eval_ms
            + first_compute_ms
        ),
    }
    del repeated, outputs, mlx_arrays, numpy_arrays, blobs
    gc.collect()
    mx.clear_cache()
    return result, output_np


def _measure_arena_iteration(
    fd: int,
    arena: bytearray,
    layouts: dict[int, tuple[int, int, list]],
    experts: list[int],
    pool: ThreadPoolExecutor,
    latent: mx.array,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    _sync()
    read_stats = _arena_read(fd, arena, layouts, experts, pool)

    numpy_arena = np.frombuffer(arena, dtype=np.uint8)
    _sync()
    began = time.perf_counter_ns()
    mlx_arena = mx.array(numpy_arena)
    mlx_construct_ms = (time.perf_counter_ns() - began) / 1e6

    began = time.perf_counter_ns()
    mx.eval(mlx_arena)
    mlx_eval_ms = (time.perf_counter_ns() - began) / 1e6

    began = time.perf_counter_ns()
    mlx_arrays = _mlx_views_from_arena(mlx_arena, layouts, experts)
    # Evaluate views separately so any slice materialization is not falsely
    # charged to the first expert matvec below.
    mx.eval(*_flatten(mlx_arrays, experts))
    mlx_view_eval_ms = (time.perf_counter_ns() - began) / 1e6

    _sync()
    began = time.perf_counter_ns()
    outputs = _expert_outputs(mlx_arrays, experts, latent)
    mx.eval(*outputs)
    first_compute_ms = (time.perf_counter_ns() - began) / 1e6
    output_np = [np.asarray(value) for value in outputs]

    result = {
        "parallel_preadv_into_reused_arena": read_stats,
        "mlx_construct_one_array_ms": mlx_construct_ms,
        "mlx_eval_one_array_ms": mlx_eval_ms,
        "mlx_view_eval_ms": mlx_view_eval_ms,
        "first_compute_ms": first_compute_ms,
        "sum_serial_stages_ms": (
            read_stats["wall_ms"]
            + mlx_construct_ms
            + mlx_eval_ms
            + mlx_view_eval_ms
            + first_compute_ms
        ),
    }
    del outputs, mlx_arrays, mlx_arena, numpy_arena
    gc.collect()
    mx.clear_cache()
    return result, output_np


def _aggregate(rows: list[dict[str, Any]], arena: bool) -> dict[str, Any]:
    if arena:
        paths = {
            "pread_wall": ("parallel_preadv_into_reused_arena", "wall_ms"),
            "mlx_construct": ("mlx_construct_one_array_ms",),
            "mlx_eval": ("mlx_eval_one_array_ms",),
            "mlx_views_eval": ("mlx_view_eval_ms",),
            "first_compute": ("first_compute_ms",),
            "serial_sum": ("sum_serial_stages_ms",),
        }
    else:
        paths = {
            "pread_wall": ("parallel_pread", "wall_ms"),
            "numpy_views": ("numpy_views_ms",),
            "mlx_construct": ("mlx_construct_ms",),
            "mlx_eval": ("mlx_eval_ms",),
            "first_compute": ("first_compute_ms",),
            "repeated_compute": ("repeated_compute_ms",),
            "serial_sum": ("sum_serial_stages_ms",),
        }
    result = {}
    for label, path in paths.items():
        values = []
        for row in rows:
            value: Any = row
            for part in path:
                value = value[part]
            values.append(float(value))
        result[label] = _summary(values)
    return result


def main() -> None:
    global EXPERTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path)
    parser.add_argument(
        "--layer",
        type=int,
        default=1,
        help="MoE layer number; default shard is model-(layer+1)-of-96",
    )
    parser.add_argument("--experts", default=",".join(map(str, DEFAULT_EXPERTS)))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--skip-arena", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not 1 <= args.layer <= 92:
        raise SystemExit("--layer must be in [1, 92]")
    EXPERTS = (
        f"language_model.model.layers.{args.layer}."
        "block_sparse_moe.experts"
    )
    if args.shard is None:
        args.shard = SHARD.parent / f"model-{args.layer + 1:05d}-of-000096.safetensors"
    experts = [int(item) for item in args.experts.split(",")]
    if len(experts) != 16 or len(set(experts)) != 16:
        raise SystemExit("--experts must contain 16 distinct IDs")

    shard = SafeTensorShard(args.shard)
    layouts = {expert: _expert_layout(shard, expert) for expert in experts}
    fd = os.open(args.shard, os.O_RDONLY)
    if args.no_cache:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    latent = mx.array(np.linspace(-1.0, 1.0, 3584, dtype=np.float32))
    mx.eval(latent)
    arena = bytearray(EXPERT_BYTES * len(experts))

    production_rows = []
    arena_rows = []
    production_reference: list[np.ndarray] | None = None
    arena_identical = True
    total = args.warmup + args.iterations
    pool = ThreadPoolExecutor(
        max_workers=args.workers, thread_name_prefix="k3-transfer-profile"
    )
    # Start all persistent workers before the first measured read.
    list(pool.map(lambda value: value, range(args.workers)))
    try:
        for iteration in range(total):
            row, output = _measure_iteration(
                fd, layouts, experts, pool, latent
            )
            if iteration >= args.warmup:
                production_rows.append(row)
            production_reference = output
            print(
                f"production {iteration+1}/{total}: "
                f"pread={row['parallel_pread']['wall_ms']:.3f} "
                f"numpy={row['numpy_views_ms']:.3f} "
                f"mx.array={row['mlx_construct_ms']:.3f} "
                f"mx.eval={row['mlx_eval_ms']:.3f} "
                f"compute={row['first_compute_ms']:.3f} ms",
                flush=True,
            )
        if not args.skip_arena:
            for iteration in range(total):
                row, output = _measure_arena_iteration(
                    fd, arena, layouts, experts, pool, latent
                )
                if production_reference is None:
                    raise AssertionError("missing production reference")
                identical = all(
                    np.array_equal(left, right)
                    for left, right in zip(production_reference, output)
                )
                arena_identical = arena_identical and identical
                row["identical_to_production"] = identical
                if iteration >= args.warmup:
                    arena_rows.append(row)
                print(
                    f"arena {iteration+1}/{total}: "
                    f"preadv={row['parallel_preadv_into_reused_arena']['wall_ms']:.3f} "
                    f"mx.array={row['mlx_construct_one_array_ms']:.3f} "
                    f"mx.eval={row['mlx_eval_one_array_ms']:.3f} "
                    f"views={row['mlx_view_eval_ms']:.3f} "
                    f"compute={row['first_compute_ms']:.3f} "
                    f"identical={identical}",
                    flush=True,
                )
    finally:
        pool.shutdown()
        os.close(fd)
        shard.close()

    document = {
        "status": "complete",
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "mlx": getattr(mx, "__version__", "unknown"),
            "device": str(mx.default_device()),
        },
        "configuration": {
            "shard": str(args.shard),
            "experts": experts,
            "workers": args.workers,
            "no_cache": args.no_cache,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "bytes_per_expert": EXPERT_BYTES,
            "bytes_per_layer_selection": EXPERT_BYTES * len(experts),
            "gib_per_full_92_layer_token": EXPERT_BYTES * len(experts) * 92 / GIB,
        },
        "production_six_array": {
            "rows": production_rows,
            "aggregate": _aggregate(production_rows, arena=False),
        },
        "fixed_record_arena": (
            {
                "rows": arena_rows,
                "aggregate": _aggregate(arena_rows, arena=True),
                "all_outputs_identical_to_production": arena_identical,
            }
            if not args.skip_arena
            else None
        ),
        "measurement_notes": [
            "All stage timers begin after a completed MLX synchronization marker.",
            "mx.array construction and the following mx.eval are reported separately.",
            "F_NOCACHE bypasses normal caching for this descriptor but is not proof that already-resident system pages were absent.",
            "Stage sums are isolated serial costs, not a prediction of production wall time where static MoE work overlaps expert loading.",
        ],
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document["production_six_array"]["aggregate"], indent=2))
    if document["fixed_record_arena"] is not None:
        print(json.dumps(document["fixed_record_arena"]["aggregate"], indent=2))


if __name__ == "__main__":
    main()
