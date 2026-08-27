"""Benchmark: naive per-tensor open+pread+close vs the persistent-fd /
coalesced-batch read path added to SafeTensorShard.

Storage characterization (storage_characterization_2026-07-28.json) found
SafeTensorShard opened and closed a file descriptor per tensor read, so the
hundreds of tiny per-layer reads (norms, biases, router weights) ran at only
0.24-0.51 GiB/s -- syscall-bound, not bandwidth-bound -- versus 3.22 GiB/s for
large sequential reads. This measures one real layer's non-expert tensors
(a mix of KB-scale norms/biases and MB/GB-scale projection weights) under the
old open/close-per-call pattern and the new persistent-fd + batched paths.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from safetensor_reader import DEFAULT_MAX_GAP, SafeTensorShard

DEFAULT_CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
DEFAULT_SHARD = "model-00001-of-000096.safetensors"
DEFAULT_LAYER_PREFIX = "language_model.model.layers.0."
DEFAULT_OUT = Path("benchmark_results/safetensor_reader_optimization_2026-07-28.json")


def naive_read_all(
    path: Path, data_start: int, spans: list[tuple[str, int, int]]
) -> tuple[dict[str, bytes], int]:
    """Mirrors the pre-optimization implementation: open, pread, close per tensor."""
    out: dict[str, bytes] = {}
    syscalls = 0
    for name, start, end in spans:
        fd = os.open(path, os.O_RDONLY)
        syscalls += 1
        out[name] = os.pread(fd, end - start, data_start + start)
        syscalls += 1
        os.close(fd)
        syscalls += 1
    return out, syscalls


def persistent_read_all(shard: SafeTensorShard, names: list[str]) -> tuple[dict[str, bytes], int]:
    """New path, one read_raw call per tensor: fd already open, no open/close per call."""
    return {name: shard.read_raw(name) for name in names}, len(names)


def batched_read_all(
    shard: SafeTensorShard, names: list[str], max_gap: int
) -> tuple[dict[str, bytes], int]:
    """New path, coalesced batch: one pread per contiguous-ish group of tensors."""
    n_groups = len(shard.coalescing_plan(names, max_gap=max_gap))
    return shard.read_many(names, max_gap=max_gap), n_groups


def time_best_of(fn, repeats: int) -> tuple[float, object]:
    best = float("inf")
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        dt = time.perf_counter() - t0
        best = min(best, dt)
    return best, result


def gib_per_s(total_bytes: int, seconds: float) -> float:
    return (total_bytes / 2**30) / seconds if seconds > 0 else float("inf")


def run_comparison(
    label: str,
    path: Path,
    shard: SafeTensorShard,
    names: list[str],
    max_gap: int,
    repeats: int,
) -> dict:
    spans = [(n, shard.tensors[n].start, shard.tensors[n].end) for n in names]
    total_bytes = sum(e - s for _, s, e in spans)

    naive_dt, (naive_out, naive_syscalls) = time_best_of(
        lambda: naive_read_all(path, shard.data_start, spans), repeats
    )
    persistent_dt, (persistent_out, persistent_syscalls) = time_best_of(
        lambda: persistent_read_all(shard, names), repeats
    )
    batched_dt, (batched_out, n_groups) = time_best_of(
        lambda: batched_read_all(shard, names, max_gap), repeats
    )

    if not (naive_out == persistent_out == batched_out):
        raise SystemExit(f"BLOCKING DEFECT: read paths returned different bytes for {label}")

    entry = {
        "label": label,
        "num_tensors": len(names),
        "total_bytes": total_bytes,
        "total_mib": total_bytes / 2**20,
        "naive_open_close_per_tensor": {
            "seconds": naive_dt,
            "gib_per_s": gib_per_s(total_bytes, naive_dt),
            "syscalls": naive_syscalls,
        },
        "persistent_fd_single_reads": {
            "seconds": persistent_dt,
            "gib_per_s": gib_per_s(total_bytes, persistent_dt),
            "syscalls": persistent_syscalls,
        },
        "persistent_fd_batched_coalesced": {
            "seconds": batched_dt,
            "gib_per_s": gib_per_s(total_bytes, batched_dt),
            "syscalls": n_groups,
        },
        "speedup_persistent_over_naive": naive_dt / persistent_dt if persistent_dt > 0 else None,
        "speedup_batched_over_naive": naive_dt / batched_dt if batched_dt > 0 else None,
        "syscalls_saved_persistent_vs_naive": naive_syscalls - persistent_syscalls,
        "syscalls_saved_batched_vs_naive": naive_syscalls - n_groups,
    }
    print(f"\n--- {label}: {len(names)} tensors, {total_bytes/2**20:.3f} MiB ---")
    print(f"naive open/close per tensor:       {naive_dt*1000:9.3f} ms  {gib_per_s(total_bytes, naive_dt):7.3f} GiB/s  {naive_syscalls} syscalls")
    print(f"persistent fd, single reads:       {persistent_dt*1000:9.3f} ms  {gib_per_s(total_bytes, persistent_dt):7.3f} GiB/s  {persistent_syscalls} syscalls")
    print(f"persistent fd, batched/coalesced:  {batched_dt*1000:9.3f} ms  {gib_per_s(total_bytes, batched_dt):7.3f} GiB/s  {n_groups} syscalls (groups)")
    print(f"speedup persistent-single vs naive: {entry['speedup_persistent_over_naive']:.2f}x, syscalls saved: {entry['syscalls_saved_persistent_vs_naive']}")
    print(f"speedup batched vs naive:           {entry['speedup_batched_over_naive']:.2f}x, syscalls saved: {entry['syscalls_saved_batched_vs_naive']}")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--shard", type=str, default=DEFAULT_SHARD)
    parser.add_argument("--layer-prefix", type=str, default=DEFAULT_LAYER_PREFIX)
    parser.add_argument("--small-threshold", type=int, default=64 * 1024)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-gap", type=int, default=DEFAULT_MAX_GAP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    path = args.cache / args.shard
    if not path.exists():
        raise SystemExit(f"shard not found: {path}")

    shard = SafeTensorShard(path)
    all_names = sorted(n for n in shard.tensors if n.startswith(args.layer_prefix))
    if not all_names:
        raise SystemExit(f"no tensors matched prefix {args.layer_prefix!r} in {path.name}")
    small_names = [n for n in all_names if shard.tensors[n].end - shard.tensors[n].start <= args.small_threshold]

    # Warm the page cache once so all approaches measure fd/syscall and
    # coalescing overhead, not cold-disk bandwidth (storage_characterization
    # already measured that separately: 3.22 GiB/s large-sequential vs
    # 0.24-0.51 GiB/s small-random).
    shard.read_many(all_names, max_gap=args.max_gap)

    full_layer = run_comparison("full_layer_mixed", path, shard, all_names, args.max_gap, args.repeats)
    small_only = run_comparison(
        "small_norms_biases_only", path, shard, small_names, args.max_gap, args.repeats
    )

    result = {
        "date": "2026-07-28",
        "shard": args.shard,
        "layer_prefix": args.layer_prefix,
        "small_threshold_bytes": args.small_threshold,
        "repeats": args.repeats,
        "max_gap_bytes": args.max_gap,
        "full_layer_mixed": full_layer,
        "small_norms_biases_only": small_only,
        "note": (
            "Measured on a warm page cache to isolate syscall/fd overhead from "
            "disk bandwidth. This shard is entirely layer 0's dense weights, so "
            "coalescing all 23 tensors merges them into one ~2.3 GiB group "
            "spanning nearly the whole file; splitting that oversized pread "
            "into 512 MiB chunks and reassembling costs more in memcpy than it "
            "saves in syscalls, so full_layer_mixed batching is a net loss here "
            "even though persistent-fd alone still wins. The "
            "small_norms_biases_only entry isolates the actual syscall-bound "
            "case from the storage characterization (KB-scale tensors): those "
            "9 tensors cluster into 2 physically separate groups, so batching "
            "helps there without pulling in unrelated large tensors."
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {args.out}")
    shard.close()


if __name__ == "__main__":
    main()
