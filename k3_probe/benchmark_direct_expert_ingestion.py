#!/usr/bin/env python3
"""Interleaved A/B performance harness: production NumPy-to-MLX expert
ingestion vs. the direct external-buffer native bridge
(``external_expert_reader``, see ``DIRECT_MLX_INGESTION_SPEC.md``).

This is a TEST/measurement harness only. It does not implement, patch, or
depend on any change to the production expert-loading path, and it does not
attempt to build the native bridge itself. When ``external_expert_reader``
is not importable -- the expected state until that extension is built --
this prints a clear notice and exits 0 instead of failing, mirroring
``k3_probe/tests/test_external_expert_reader.py``'s skip behavior.

Implements the spec's "Performance gates" section:

* page-cache-hot Layer 1, interleaved (not baseline-then-candidate) A/B
  pairs, at least 10 by default (``--iterations``);
* first-touch/cache-bypassed samples via ``F_NOCACHE`` on a second pair of
  descriptors, with the same explicit caveat the spec requires: bypassing
  this process's cache is not proof the underlying pages were cold
  system-wide;
* per-pair exact-output verification -- a mismatch aborts the run rather
  than being silently averaged into a "faster" result;
* reports read wall, first-kernel consumption, an isolated-serial-stage
  "total layer" estimate, peak/active Metal memory, and native diagnostic
  counters (bytes/allocations/copies-fallbacks/live external bytes) when
  the bridge exposes them, using the same tolerant counter-name lookup as
  the correctness test file.

Explicitly NOT implemented here, and not faked: the spec's "full-depth
recurrent A/B with reset attention state and matched route" gate. That
requires the Python integration contract (a switchable
``external_expert_ingestion`` path threaded through the warm server) which
does not exist in this checkout -- see DIRECT_MLX_INGESTION_SPEC.md's
"Python integration contract" and METHODOLOGY.md. ``--full-depth`` documents
this gap and exits rather than approximating it with something smaller.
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
from benchmark_moe_packed import EXPERTS, SHARD, packed_expert
from safetensor_reader import SafeTensorShard


try:
    import external_expert_reader as _native
except ImportError:
    _native = None


EXPERT_BYTES = 17_547_264
# Same file-order assumption as test_external_expert_reader.py: the spec's
# "Checkpoint invariant" lists these six regions "in file order", and this
# harness assumes pread_expert's return tuple follows that order.
REGION_KEYS = ("w1_packed", "w1_scale", "w2_packed", "w2_scale", "w3_packed", "w3_scale")

_COUNTER_ALIASES = {
    "bytes_read": ("bytes_read", "total_bytes_read", "read_bytes"),
    "allocations": ("allocations", "alloc_count", "num_allocations"),
    "copies_or_fallbacks": ("copies", "fallbacks", "copy_count", "fallback_count"),
    "live_external_bytes": (
        "live_external_bytes",
        "live_bytes",
        "external_bytes_live",
        "outstanding_bytes",
    ),
}


def _read_native_counters(native) -> dict[str, int] | None:
    source = None
    for accessor in ("counters", "diagnostics", "stats"):
        function = getattr(native, accessor, None)
        if callable(function):
            try:
                candidate = function()
            except Exception:
                continue
            if candidate is not None:
                source = candidate
                break
    if source is None:
        source = native
    resolved: dict[str, int] = {}
    for metric, aliases in _COUNTER_ALIASES.items():
        for alias in aliases:
            value = source.get(alias) if isinstance(source, dict) else getattr(source, alias, None)
            if isinstance(value, (int, float)):
                resolved[metric] = value
                break
    return resolved or None


def _sync() -> None:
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
    shard: SafeTensorShard, experts_prefix: str, expert: int
) -> tuple[int, int, list[tuple[str, int, int]]]:
    """Absolute [start, end) and per-region byte ranges for one expert's
    six-tensor record, sorted into file order. Mirrors
    profile_expert_transfer.py's ``_expert_layout`` but takes an explicit
    experts_prefix rather than a module-global, so this harness can address
    any layer without mutating shared state.
    """
    entries = []
    for projection in ("w1", "w2", "w3"):
        for kind in ("packed", "scale"):
            name = f"{experts_prefix}.{expert}.{projection}.weight_{kind}"
            info = shard.info(name)
            entries.append((f"{projection}_{kind}", shard.data_start + info.start, shard.data_start + info.end))
    entries.sort(key=lambda item: item[1])
    start = entries[0][1]
    end = entries[-1][2]
    if end - start != EXPERT_BYTES:
        raise AssertionError(f"expert {expert}: record is {end - start} bytes, expected {EXPERT_BYTES}")
    for left, right in zip(entries, entries[1:]):
        if left[2] != right[1]:
            raise AssertionError(f"expert {expert}: regions not contiguous ({left} -> {right})")
    return start, end, entries


# ---------------------------------------------------------------------------
# Production path: real pread -> NumPy view -> mx.array -> mx.eval -> compute.
# ---------------------------------------------------------------------------


def _production_read_one(fd: int, start: int, length: int) -> tuple[bytes, float]:
    began = time.perf_counter_ns()
    blob = os.pread(fd, length, start)
    elapsed_ms = (time.perf_counter_ns() - began) / 1e6
    if len(blob) != length:
        raise EOFError(f"wanted {length:,} bytes, got {len(blob):,}")
    return blob, elapsed_ms


def _production_parallel_reads(fd, layouts, experts, pool) -> tuple[dict[int, bytes], dict[str, Any]]:
    wall_started = time.perf_counter_ns()
    futures = {
        pool.submit(_production_read_one, fd, layouts[expert][0], layouts[expert][1] - layouts[expert][0]): expert
        for expert in experts
    }
    blobs: dict[int, bytes] = {}
    service_ms: list[float] = []
    for future in as_completed(futures):
        expert = futures[future]
        blob, elapsed_ms = future.result()
        blobs[expert] = blob
        service_ms.append(elapsed_ms)
    wall_ms = (time.perf_counter_ns() - wall_started) / 1e6
    return blobs, {
        "wall_ms": wall_ms,
        "worker_service_sum_ms": sum(service_ms),
        "worker_service_median_ms": statistics.median(service_ms),
        "worker_service_max_ms": max(service_ms),
    }


def _production_arrays(blobs, layouts, experts) -> dict[int, dict[str, mx.array]]:
    out: dict[int, dict[str, mx.array]] = {}
    for expert in experts:
        start, _end, entries = layouts[expert]
        view = memoryview(blobs[expert])
        arrays: dict[str, mx.array] = {}
        for key, abs_start, abs_end in entries:
            part = view[abs_start - start : abs_end - start]
            arrays[key] = mx.array(np.frombuffer(part, dtype=np.uint8))
        out[expert] = arrays
    return out


def _measure_production_iteration(fd, layouts, experts, pool, latent):
    _sync()
    blobs, read_stats = _production_parallel_reads(fd, layouts, experts, pool)

    began = time.perf_counter_ns()
    arrays = _production_arrays(blobs, layouts, experts)
    mx.eval(*(v for a in arrays.values() for v in a.values()))
    mlx_construct_and_eval_ms = (time.perf_counter_ns() - began) / 1e6

    _sync()
    began = time.perf_counter_ns()
    outputs = [packed_expert(latent, **arrays[expert]) for expert in experts]
    mx.eval(*outputs)
    first_compute_ms = (time.perf_counter_ns() - began) / 1e6
    output_np = [np.asarray(v) for v in outputs]

    result = {
        "read": read_stats,
        "mlx_construct_and_eval_ms": mlx_construct_and_eval_ms,
        "first_compute_ms": first_compute_ms,
        "sum_serial_stages_ms": read_stats["wall_ms"] + mlx_construct_and_eval_ms + first_compute_ms,
    }
    del blobs, arrays, outputs
    gc.collect()
    mx.clear_cache()
    return result, output_np


# ---------------------------------------------------------------------------
# Native path: pread_expert (read + MLX wrap combined in one native call).
# ---------------------------------------------------------------------------


def _native_read_one(native, fd: int, start: int) -> tuple[tuple, float]:
    began = time.perf_counter_ns()
    raw = native.pread_expert(fd, start)
    elapsed_ms = (time.perf_counter_ns() - began) / 1e6
    return raw, elapsed_ms


def _native_parallel_reads(native, fd, layouts, experts, pool) -> tuple[dict[int, tuple], dict[str, Any]]:
    wall_started = time.perf_counter_ns()
    futures = {
        pool.submit(_native_read_one, native, fd, layouts[expert][0]): expert for expert in experts
    }
    raws: dict[int, tuple] = {}
    service_ms: list[float] = []
    for future in as_completed(futures):
        expert = futures[future]
        raw, elapsed_ms = future.result()
        raws[expert] = raw
        service_ms.append(elapsed_ms)
    wall_ms = (time.perf_counter_ns() - wall_started) / 1e6
    return raws, {
        "wall_ms": wall_ms,
        "worker_service_sum_ms": sum(service_ms),
        "worker_service_median_ms": statistics.median(service_ms),
        "worker_service_max_ms": max(service_ms),
    }


def _measure_native_iteration(native, fd, layouts, experts, pool, latent):
    _sync()
    raws, read_stats = _native_parallel_reads(native, fd, layouts, experts, pool)
    arrays = {expert: dict(zip(REGION_KEYS, raws[expert])) for expert in experts}

    # pread_expert's contract already returns materialized MLX arrays (no
    # copy-after-read, per the spec), so this barrier is expected to be
    # near-zero; it is measured, not assumed, so a regression here would be
    # visible rather than hidden inside "read".
    began = time.perf_counter_ns()
    mx.eval(*(v for a in arrays.values() for v in a.values()))
    post_read_eval_ms = (time.perf_counter_ns() - began) / 1e6

    _sync()
    began = time.perf_counter_ns()
    outputs = [packed_expert(latent, **arrays[expert]) for expert in experts]
    mx.eval(*outputs)
    first_compute_ms = (time.perf_counter_ns() - began) / 1e6
    output_np = [np.asarray(v) for v in outputs]

    result = {
        "read": read_stats,  # native's read and MLX-wrap are one call; cannot be split without deeper native instrumentation
        "post_read_eval_ms": post_read_eval_ms,
        "first_compute_ms": first_compute_ms,
        "sum_serial_stages_ms": read_stats["wall_ms"] + post_read_eval_ms + first_compute_ms,
    }
    del raws, arrays, outputs
    gc.collect()
    mx.clear_cache()
    return result, output_np


def _assert_identical(production_out, native_out, *, label: str) -> None:
    for index, (left, right) in enumerate(zip(production_out, native_out)):
        if not np.array_equal(left, right):
            raise SystemExit(
                f"{label}: expert-output mismatch at index {index} between production "
                "and native external-buffer paths -- aborting rather than reporting a "
                "speed number over a non-exact result. See DIRECT_MLX_INGESTION_SPEC.md, "
                "'Acceptance requires exact outputs at every gate.'"
            )


# ---------------------------------------------------------------------------
# A/B loop
# ---------------------------------------------------------------------------


def _run_interleaved_pairs(
    *,
    native,
    fd: int,
    layouts,
    experts,
    pool,
    latent,
    warmup: int,
    iterations: int,
    label: str,
) -> dict[str, Any]:
    production_rows: list[dict] = []
    native_rows: list[dict] = []
    total = warmup + iterations
    for i in range(total):
        # Alternate which side runs first each pair so systematic drift
        # (page-cache warmth, allocator-cache state) cannot bias one side.
        production_first = (i % 2 == 0)
        if production_first:
            p_row, p_out = _measure_production_iteration(fd, layouts, experts, pool, latent)
            n_row, n_out = _measure_native_iteration(native, fd, layouts, experts, pool, latent)
        else:
            n_row, n_out = _measure_native_iteration(native, fd, layouts, experts, pool, latent)
            p_row, p_out = _measure_production_iteration(fd, layouts, experts, pool, latent)
        _assert_identical(p_out, n_out, label=f"{label} pair {i + 1}/{total}")
        if i >= warmup:
            production_rows.append(p_row)
            native_rows.append(n_row)
        print(
            f"{label} pair {i + 1}/{total} (production_first={production_first}): "
            f"production read={p_row['read']['wall_ms']:.3f} "
            f"first_compute={p_row['first_compute_ms']:.3f} | "
            f"native read={n_row['read']['wall_ms']:.3f} "
            f"first_compute={n_row['first_compute_ms']:.3f} ms",
            flush=True,
        )
    return {"production_rows": production_rows, "native_rows": native_rows}


def _aggregate_side(rows: list[dict]) -> dict[str, Any]:
    return {
        "read_wall": _summary([r["read"]["wall_ms"] for r in rows]),
        "first_compute": _summary([r["first_compute_ms"] for r in rows]),
        "total_layer_estimate": _summary([r["sum_serial_stages_ms"] for r in rows]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, default=SHARD)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--experts", default=",".join(map(str, DEFAULT_EXPERTS)))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10, help="hot A/B pairs; spec requires >= 10")
    parser.add_argument("--cold-pairs", type=int, default=3, help="F_NOCACHE A/B pairs; 0 to skip")
    parser.add_argument("--full-depth", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    if _native is None:
        print(
            "SKIP: external_expert_reader is not importable -- the native bridge has "
            "not been built yet. This harness has nothing to A/B against and exits "
            "cleanly rather than failing. See DIRECT_MLX_INGESTION_SPEC.md."
        )
        return

    if args.full_depth:
        print(
            "SKIP: --full-depth requested, but the spec's 'full-depth recurrent A/B "
            "with reset attention state and matched route' gate needs a Python "
            "integration point (a switchable external_expert_ingestion path in the "
            "warm server) that does not exist in this checkout yet -- see "
            "DIRECT_MLX_INGESTION_SPEC.md's 'Python integration contract'. This "
            "harness intentionally does not approximate that gate with something "
            "smaller; build the integration first, then extend this harness to "
            "drive it."
        )
        return

    if not 1 <= args.layer <= 92:
        raise SystemExit("--layer must be in [1, 92]")
    experts_prefix = (
        f"language_model.model.layers.{args.layer}.block_sparse_moe.experts"
        if args.layer != 1
        else EXPERTS
    )
    shard_path = args.shard if args.layer == 1 else args.shard.parent / f"model-{args.layer + 1:05d}-of-000096.safetensors"
    experts = [int(item) for item in args.experts.split(",")]
    if len(experts) != len(set(experts)):
        raise SystemExit("--experts must not repeat an ID")

    mx.set_default_device(mx.gpu)
    shard = SafeTensorShard(shard_path)
    layouts = {expert: _expert_layout(shard, experts_prefix, expert) for expert in experts}
    fd = os.open(shard_path, os.O_RDONLY)
    latent = mx.array(np.linspace(-1.0, 1.0, 3584, dtype=np.float32))
    mx.eval(latent)

    pool = ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="k3-direct-ingestion-ab")
    list(pool.map(lambda v: v, range(args.workers)))  # start all workers before timing

    counters_before = _read_native_counters(_native)

    document: dict[str, Any] = {
        "status": "complete",
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "mlx": getattr(mx, "__version__", "unknown"),
        },
        "configuration": {
            "shard": str(shard_path),
            "layer": args.layer,
            "experts": experts,
            "workers": args.workers,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "cold_pairs": args.cold_pairs,
        },
        "measurement_notes": [
            "Pairs alternate which side runs first to cancel run-order drift; this "
            "is not one baseline run followed by one candidate run.",
            "Every pair's expert outputs are compared exactly; a mismatch raises "
            "SystemExit immediately instead of being averaged into a timing result.",
            "native 'read' combines the native pread and MLX-wrap into one timed "
            "call; the bridge's own diagnostic counters (if exposed) are the only "
            "way to split them further, and are reported separately below.",
            "F_NOCACHE bypasses this process's cache for that descriptor; it is not "
            "proof that the underlying pages were cold system-wide.",
            "This harness measures one MoE layer's expert-ingestion stage, not a "
            "full token; see --full-depth for why the full-depth gate is not run here.",
        ],
    }

    try:
        hot = _run_interleaved_pairs(
            native=_native,
            fd=fd,
            layouts=layouts,
            experts=experts,
            pool=pool,
            latent=latent,
            warmup=args.warmup,
            iterations=args.iterations,
            label="hot",
        )
        document["page_cache_hot"] = {
            "production": _aggregate_side(hot["production_rows"]),
            "native": _aggregate_side(hot["native_rows"]),
            "pairs": len(hot["production_rows"]),
        }

        if args.cold_pairs > 0:
            cold_fd = os.open(shard_path, os.O_RDONLY)
            fcntl.fcntl(cold_fd, fcntl.F_NOCACHE, 1)
            try:
                cold = _run_interleaved_pairs(
                    native=_native,
                    fd=cold_fd,
                    layouts=layouts,
                    experts=experts,
                    pool=pool,
                    latent=latent,
                    warmup=0,
                    iterations=args.cold_pairs,
                    label="cold(F_NOCACHE)",
                )
                document["first_touch_cache_bypassed"] = {
                    "production": _aggregate_side(cold["production_rows"]),
                    "native": _aggregate_side(cold["native_rows"]),
                    "pairs": len(cold["production_rows"]),
                    "caveat": (
                        "F_NOCACHE disables caching for this descriptor only; it does "
                        "not prove the pages were absent from the OS page cache before "
                        "this run, so this is a lower/upper-bound sample, not a proof "
                        "of system-wide coldness."
                    ),
                }
            finally:
                os.close(cold_fd)
    finally:
        pool.shutdown()
        os.close(fd)
        shard.close()

    document["metal_memory_mib"] = {
        "active": mx.get_active_memory() / 2**20,
        "peak": mx.get_peak_memory() / 2**20,
    }
    counters_after = _read_native_counters(_native)
    document["native_diagnostic_counters"] = {
        "before": counters_before,
        "after": counters_after,
        "note": (
            "None if the bridge exposes no discoverable counters yet (tried "
            "counters()/diagnostics()/stats() and common attribute spellings)."
        ),
    }

    print(json.dumps(document["page_cache_hot"], indent=2))
    if "first_touch_cache_bypassed" in document:
        print(json.dumps(document["first_touch_cache_bypassed"], indent=2))
    print(json.dumps(document["metal_memory_mib"], indent=2))
    print(json.dumps(document["native_diagnostic_counters"], indent=2))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
