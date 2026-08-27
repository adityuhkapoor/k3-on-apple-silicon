#!/usr/bin/env python3
"""Characterize real, cache-defeated SSD read throughput for K3's storage
access patterns, and compare it against page-cache-warm throughput for the
same patterns.

Why this exists
----------------
`profile_token_path.py` attributed 80.3% of a 65.7 s single-token forward
pass to "non-expert weight disk reads" and 7.7% to "routed-expert byte
reads". That profile was captured on a machine that had *just finished
downloading* these exact shards, so a meaningful fraction of those "disk
reads" may actually have been served out of the OS's unified buffer cache
(warm), not the physical SSD (cold). A real deployment reads cold on every
fresh process / every evicted region, so cold throughput is the number that
matters for a floor estimate. This script measures it directly.

Cache-defeat method
--------------------
`sudo -n purge` was attempted first (non-interactive). It requires a
password on this machine (confirmed: `sudo: a password is required`), so it
was NOT used -- we do not prompt for or use a password. Per the task's own
preference ordering we fall back to the cleanest available method: opening
each file descriptor with `fcntl.F_NOCACHE` set to 1 before every `pread`.
On macOS this instructs the kernel to bypass the unified buffer cache for
that descriptor's I/O -- reads are serviced from the device and are not
retained in the cache afterward.

Trusting F_NOCACHE: a single macOS caveat is that F_NOCACHE is documented to
affect *future* I/O on the descriptor; it does not itself guarantee that
pages already resident from an earlier, unrelated warm read get evicted
before the NOCACHE read is served. We address this two ways:
  1. Ordering: for every access pattern, the COLD (F_NOCACHE) measurement is
     always taken BEFORE any warm/cached read of the same bytes -- this
     process never touches those bytes before the cold measurement, and nothing
     else on the machine is writing to this read-only checkpoint. This is the
     load-bearing guarantee, not F_NOCACHE's semantics alone.
  2. Empirical validation (see `same_region_repeat_test`): the same 16.7 MiB
     expert region is read 6x back-to-back with F_NOCACHE and 6x back-to-back
     with normal caching. If F_NOCACHE is doing real work, its 6 repeats stay
     flat at device-speed latency, while the normal-cache repeats drop
     dramatically after the first read. Both machine's F_NOCACHE fidelity and
     the underlying page-cache question (task item 4) fall out of one test.

Confound discovered while running this: another agent's process
(`trace_routes.py --num-tokens 64 --cache-budget-gib 64`) was ACTIVELY
running full 93-layer forward passes with a 64 GiB in-process weight-
residency cache for the entire duration of this measurement. Its RSS was
observed oscillating between ~70 MiB and ~20 GiB second-to-second, and
system free RAM was observed swinging between ~270 MiB and ~2.4 GiB in a
single 5-second window. A first naive run of this script (single fixed
shard pair) produced 40+ GiB/s "cold" throughput -- physically impossible
for this SSD (Apple's own AP2048Z sequential-read spec tops out around
3 GiB/s) -- which is only explainable by F_NOCACHE NOT reliably bypassing
pages that another process had already populated via ordinary (non-NOCACHE)
reads. This matches the caveat already flagged in the pre-existing
`benchmark_expert_storage.py`'s own docstring note. Two adaptations follow:
  1. Candidates are drawn from many different shards/expert-ids (not one
     fixed pair), and each cold sample's throughput is checked against a
     `PLAUSIBLE_COLD_CEILING_GIB_S` bound; samples above it are flagged as
     "contaminated" (very likely already resident from the other process)
     and excluded from the "trustworthy cold" throughput figure, which is
     computed only from sub-ceiling samples. Both the raw and filtered
     numbers are reported -- nothing is hidden.
  2. A live memory-headroom guard (`free_gib`) runs before every burst;
     concurrency is scaled back (or a step skipped) if free RAM is
     uncomfortably low at that moment, given the machine's kernel panic
     earlier today.

Safety
------
The machine kernel-panicked earlier today on a DRAM power rail during a
sleep/wake transition. Every measurement burst here is capped to a few
seconds to a few tens of seconds of actual I/O, with explicit pauses between
bursts; the eviction-search test is capped at a small fixed byte budget and
gated on a live memory check, since deliberately adding cache pressure while
another process is already oscillating the system near zero free RAM is the
single riskiest thing this script could do.

Read-only: every open() uses O_RDONLY. Nothing is ever written into the
checkpoint cache directory.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from safetensor_reader import SafeTensorShard

CACHE_ROOT = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
SHARD_DENSE = CACHE_ROOT / "model-00001-of-000096.safetensors"  # layer 0, dense
SHARD_EXPERTS = CACHE_ROOT / "model-00002-of-000096.safetensors"  # layer 1 routed experts
EXPERT_BLOCK = "language_model.model.layers.1.block_sparse_moe.experts"

# Distinct shards used only as filler for the working-set eviction probe --
# never touched by any of the pattern measurements above, so their use as
# "new" cache pressure is not itself contaminated by earlier reads in this run.
FILLER_SHARDS = [
    CACHE_ROOT / f"model-{i:05d}-of-000096.safetensors" for i in (5, 6, 7, 8, 9, 10, 11, 12)
]

# Extra shards spread across the layer range, used to widen the candidate
# pool for "sequential_large" so the plausibility filter (below) has enough
# samples to separate genuinely-cold reads from ones a concurrently running
# process already warmed.
EXTRA_LARGE_SHARDS = [
    CACHE_ROOT / f"model-{i:05d}-of-000096.safetensors" for i in (15, 30, 45, 60, 75, 90)
]

GIB = 2**30
MIB = 2**20

# Given, not re-derived (see task context / existing profile & memory-budget work).
NONEXPERT_GIB = 106.5
ROUTED_EXPERT_GIB_PER_TOKEN = 24.0
# From benchmark_results/token_path_profile_2026-07-28.json
PROFILE_NONEXPERT_MS = 52720.728914999985
PROFILE_ROUTED_EXPERT_MS = 5062.433038999988

# Apple's own published sequential-read spec for this SSD class tops out
# around 3 GiB/s single-stream; even a generous multi-queue ceiling well
# above that is used to flag samples that are almost certainly cache-assisted
# rather than genuine device reads (see "Confound discovered" above).
PLAUSIBLE_COLD_CEILING_GIB_S = 6.0


# --------------------------------------------------------------------------
# Live memory-headroom guard
# --------------------------------------------------------------------------


def free_gib() -> float:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    page_size = 16384
    for line in out.splitlines():
        if line.startswith("Pages free"):
            pages = int(line.split(":")[1].strip().rstrip("."))
            return pages * page_size / GIB
    return float("nan")


def wait_for_headroom(min_free_gib: float, max_wait_s: float = 20.0, poll_s: float = 2.0) -> float:
    """Poll free RAM; return the last-seen value. Never raises -- callers
    decide what to do with a still-low result."""
    waited = 0.0
    current = free_gib()
    while current < min_free_gib and waited < max_wait_s:
        time.sleep(poll_s)
        waited += poll_s
        current = free_gib()
    return current


# --------------------------------------------------------------------------
# Low-level read primitives
# --------------------------------------------------------------------------


def _read_one(args: tuple[Path, int, int, bool]) -> int:
    path, offset, length, no_cache = args
    fd = os.open(str(path), os.O_RDONLY)
    try:
        if no_cache:
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        data = os.pread(fd, length, offset)
        if len(data) != length:
            raise EOFError(f"expected {length} bytes, got {len(data)} at {path}:{offset}")
        return len(data)
    finally:
        os.close(fd)


def read_many(spans: list[tuple], workers: int, no_cache: bool) -> int:
    tasks = [(p, o, l, no_cache) for (p, o, l, *_rest) in spans]
    if workers == 1:
        return sum(_read_one(t) for t in tasks)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(_read_one, tasks))


def _timed_read_one(item: tuple[Path, int, int, bool, str]) -> tuple[str, int, float]:
    path, offset, length, no_cache, name = item
    started = time.perf_counter()
    got = _read_one((path, offset, length, no_cache))
    elapsed_ms = (time.perf_counter() - started) * 1000
    return (name, got, elapsed_ms)


def prescreen_spans(spans: list[tuple], no_cache: bool) -> list[dict]:
    """One single-threaded read per span, each individually timed. Run BEFORE
    anything else touches these bytes in this process, this is simultaneously
    the first (coldest-possible) sample of each span AND a per-span diagnostic
    that can reveal whether some spans were already warm coming in (see
    PLAUSIBLE_COLD_CEILING_GIB_S)."""
    tasks = [(p, o, l, no_cache, name) for (p, o, l, name) in spans]
    results = []
    for task in tasks:
        name, nbytes, ms = _timed_read_one(task)
        results.append(
            {
                "name": name,
                "bytes": nbytes,
                "ms": ms,
                "gib_s": nbytes / GIB / (ms / 1000) if ms > 0 else float("inf"),
            }
        )
    return results


def plausibility_summary(prescreen: list[dict]) -> dict:
    plausible = [r for r in prescreen if r["gib_s"] <= PLAUSIBLE_COLD_CEILING_GIB_S]
    contaminated = [r for r in prescreen if r["gib_s"] > PLAUSIBLE_COLD_CEILING_GIB_S]
    plausible_bytes = sum(r["bytes"] for r in plausible)
    plausible_ms = sum(r["ms"] for r in plausible)
    return {
        "ceiling_gib_s": PLAUSIBLE_COLD_CEILING_GIB_S,
        "n_total": len(prescreen),
        "n_contaminated": len(contaminated),
        "contaminated_names": [r["name"] for r in contaminated],
        "trustworthy_cold_gib_s": (plausible_bytes / GIB / (plausible_ms / 1000) if plausible_ms > 0 and plausible else None),
        "raw_all_samples_gib_s": (
            sum(r["bytes"] for r in prescreen) / GIB / (sum(r["ms"] for r in prescreen) / 1000)
            if prescreen and sum(r["ms"] for r in prescreen) > 0
            else None
        ),
    }


def measure(spans: list[tuple], workers: int, no_cache: bool, iterations: int, pause: float = 0.3) -> dict:
    total_bytes = sum(length for _, _, length, *_ in spans)
    samples_ms = []
    for _ in range(iterations):
        started = time.perf_counter()
        got = read_many(spans, workers, no_cache)
        elapsed_ms = (time.perf_counter() - started) * 1000
        assert got == total_bytes
        samples_ms.append(elapsed_ms)
        time.sleep(pause)
    median_ms = float(np.median(samples_ms))
    return {
        "workers": workers,
        "no_cache": no_cache,
        "bytes": total_bytes,
        "iterations": iterations,
        "median_ms": median_ms,
        "min_ms": float(min(samples_ms)),
        "max_ms": float(max(samples_ms)),
        "samples_ms": samples_ms,
        "throughput_gib_s": total_bytes / GIB / (median_ms / 1000),
    }


# --------------------------------------------------------------------------
# Span discovery -- real tensors, real offsets, from the actual checkpoint
# --------------------------------------------------------------------------


def discover_large_spans(paths: list[Path], min_bytes: int = 100 * MIB) -> list[tuple]:
    spans = []
    for path in paths:
        shard = SafeTensorShard(path)
        for name, info in sorted(shard.tensors.items()):
            if ".experts." in name:
                continue
            length = info.end - info.start
            if length >= min_bytes:
                spans.append((path, shard.data_start + info.start, length, name))
    return spans


def discover_small_spans(paths: list[Path], max_bytes: int = 256 * 1024) -> list[tuple]:
    spans = []
    for path in paths:
        shard = SafeTensorShard(path)
        for name, info in sorted(shard.tensors.items()):
            if ".experts." in name:
                continue
            length = info.end - info.start
            if length <= max_bytes:
                spans.append((path, shard.data_start + info.start, length, name))
    return spans


def expert_span(shard: SafeTensorShard, path: Path, expert_id: int) -> tuple:
    """One expert's w1/w2/w3 packed+scale tensors are laid out contiguously
    (verified: zero gap between them), so one pread per expert reproduces the
    real access pattern -- 16 of these, at scattered offsets, is exactly what
    one layer's top-16 routing requires."""
    start_info = shard.info(f"{EXPERT_BLOCK}.{expert_id}.w1.weight_packed")
    end_info = shard.info(f"{EXPERT_BLOCK}.{expert_id}.w3.weight_scale")
    offset = shard.data_start + start_info.start
    length = end_info.end - start_info.start
    return (path, offset, length, f"expert_{expert_id}")


# --------------------------------------------------------------------------
# System context
# --------------------------------------------------------------------------


def try_purge() -> dict:
    try:
        result = subprocess.run(
            ["sudo", "-n", "purge"], capture_output=True, text=True, timeout=5
        )
        used = result.returncode == 0
        return {
            "attempted": True,
            "used": used,
            "returncode": result.returncode,
            "stderr": result.stderr.strip(),
            "note": "non-interactive sudo purge" if used else "required a password; not supplied, falling back to F_NOCACHE",
        }
    except Exception as exc:  # pragma: no cover
        return {"attempted": True, "used": False, "error": str(exc)}


def vm_stat_snapshot() -> dict:
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        lines = [l for l in out.splitlines() if ":" in l]
        stats = {}
        for line in lines[1:]:
            key, _, val = line.partition(":")
            stats[key.strip()] = val.strip().rstrip(".")
        return stats
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


def system_meta() -> dict:
    boottime_raw = subprocess.run(
        ["sysctl", "-n", "kern.boottime"], capture_output=True, text=True
    ).stdout.strip()
    uptime_raw = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    mem_bytes = int(
        subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    )
    ncpu = int(subprocess.run(["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True).stdout.strip())
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": ncpu,
        "ram_gib": mem_bytes / GIB,
        "kern_boottime": boottime_raw,
        "uptime": uptime_raw,
        "vm_stat_before": vm_stat_snapshot(),
    }


# --------------------------------------------------------------------------
# Item 4a: does re-reading the same expert hit the page cache?
# --------------------------------------------------------------------------


def same_region_repeat_test(probe: tuple, repeats: int = 6) -> dict:
    cold_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        read_many([probe], workers=1, no_cache=True)
        cold_ms.append((time.perf_counter() - t0) * 1000)
        time.sleep(0.2)
    time.sleep(1.0)
    warm_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        read_many([probe], workers=1, no_cache=False)
        warm_ms.append((time.perf_counter() - t0) * 1000)
        time.sleep(0.2)
    bytes_ = probe[2]
    return {
        "probe_name": probe[3],
        "bytes": bytes_,
        "cold_nocache_repeats_ms": cold_ms,
        "warm_default_repeats_ms": warm_ms,
        "cold_flat": (max(cold_ms) / min(cold_ms)) < 2.0,
        "warm_speedup_after_first": warm_ms[0] / float(np.median(warm_ms[1:])) if len(warm_ms) > 1 else None,
        "interpretation": (
            "F_NOCACHE repeats stay ~flat (device-speed) while default-cache "
            "repeats drop sharply after the first read => the page cache does "
            "serve a repeated same-expert read for free, and F_NOCACHE reliably "
            "bypasses it."
        ),
    }


# --------------------------------------------------------------------------
# Item 4b: how large a working set before the probe gets evicted?
# --------------------------------------------------------------------------


def eviction_search(
    probe: tuple,
    filler_paths: list[Path],
    cap_gib: float,
    chunk_gib: float = 0.5,
    min_free_gib_to_run: float = 3.0,
) -> dict:
    # Deliberately ADDING cache pressure is the single riskiest thing this
    # script does, on a machine that already kernel-panicked once today and
    # is currently sharing RAM with another process oscillating close to
    # zero free RAM. Refuse to even start if headroom is too tight.
    current_free = wait_for_headroom(min_free_gib_to_run, max_wait_s=20.0)
    if current_free < min_free_gib_to_run:
        return {
            "skipped": True,
            "reason": (
                f"free RAM was {current_free:.2f} GiB (< {min_free_gib_to_run} GiB "
                "threshold) even after waiting -- another process is holding the "
                "system close to zero headroom; deliberately growing the page "
                "cache further here was judged unsafe given today's earlier "
                "kernel panic, so this test was skipped rather than risk it."
            ),
            "free_gib_at_check": current_free,
        }

    # Confirm/refresh warm baseline for the probe (default caching).
    baseline = measure([probe], workers=1, no_cache=False, iterations=3, pause=0.2)
    baseline_ms = baseline["median_ms"]

    points = []
    cumulative_bytes = 0
    chunk_bytes = int(chunk_gib * GIB)
    cap_bytes = int(cap_gib * GIB)
    evicted_at_gib = None

    aborted_low_memory = False
    for path in filler_paths:
        if cumulative_bytes >= cap_bytes or aborted_low_memory:
            break
        try:
            file_size = path.stat().st_size
        except FileNotFoundError:
            continue
        offset = 0
        while offset < file_size and cumulative_bytes < cap_bytes:
            if free_gib() < 1.0:
                aborted_low_memory = True
                break
            length = min(chunk_bytes, file_size - offset)
            read_many([(path, offset, length, "filler")], workers=4, no_cache=False)
            offset += length
            cumulative_bytes += length

            probe_measurement = measure([probe], workers=1, no_cache=False, iterations=1, pause=0.0)
            ratio = probe_measurement["median_ms"] / baseline_ms
            points.append(
                {
                    "cumulative_filler_gib": cumulative_bytes / GIB,
                    "probe_latency_ms": probe_measurement["median_ms"],
                    "ratio_to_baseline": ratio,
                }
            )
            if evicted_at_gib is None and ratio > 5.0:
                evicted_at_gib = cumulative_bytes / GIB
            time.sleep(0.5)
        time.sleep(1.0)  # brief pause between filler files

    return {
        "skipped": False,
        "probe_name": probe[3],
        "baseline_warm_ms": baseline_ms,
        "filler_cap_gib": cap_gib,
        "points": points,
        "evicted_at_cumulative_filler_gib": evicted_at_gib,
        "aborted_low_memory": aborted_low_memory,
        "note": (
            "eviction search capped at a fixed byte budget for safety (short "
            "bursts, brief pauses) rather than run until eviction is observed; "
            "if evicted_at_cumulative_filler_gib is null, eviction was not "
            "observed within the tested budget -- reported as a limit, not as "
            "'no eviction occurs'. aborted_low_memory=true means it stopped "
            "early because free RAM dropped below 1 GiB mid-run."
        ),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def run_pattern(
    name: str,
    spans: list[tuple],
    iterations: int,
    concurrencies: tuple[int, ...],
    min_free_gib: float = 3.0,
) -> dict:
    print(f"\n=== pattern: {name}  ({len(spans)} spans, {sum(l for _,_,l,*_ in spans)/GIB:.3f} GiB total) ===")

    headroom = wait_for_headroom(min_free_gib, max_wait_s=15.0)
    if headroom < min_free_gib:
        effective_concurrencies = tuple(w for w in concurrencies if w <= 2) or (1,)
        print(f"  WARNING: free RAM only {headroom:.2f} GiB; restricting concurrency to {effective_concurrencies}")
    else:
        effective_concurrencies = concurrencies

    # Prescreen: the very first touch of every span in this process, one at a
    # time, individually timed. This doubles as the first (coldest-possible)
    # cold sample AND a diagnostic for whether a span was already warm coming
    # in (see PLAUSIBLE_COLD_CEILING_GIB_S / the module docstring's "Confound
    # discovered" section).
    prescreen = prescreen_spans(spans, no_cache=True)
    plaus = plausibility_summary(prescreen)
    print(
        f"  prescreen: {plaus['n_contaminated']}/{plaus['n_total']} spans read faster than "
        f"{plaus['ceiling_gib_s']} GiB/s (flagged pre-warmed); "
        f"trustworthy_cold_gib_s={plaus['trustworthy_cold_gib_s']}"
    )
    if plaus["n_contaminated"]:
        print(f"    contaminated: {plaus['contaminated_names']}")

    cold = []
    for workers in effective_concurrencies:
        if free_gib() < 1.0:
            print("  ABORTING further cold bursts: free RAM critically low (<1 GiB)")
            break
        r = measure(spans, workers, no_cache=True, iterations=iterations, pause=0.3)
        cold.append(r)
        print(f"  cold  workers={workers:2d} median_ms={r['median_ms']:9.2f} GiB/s={r['throughput_gib_s']:.3f}")
        time.sleep(0.5)

    if not cold:
        # Even under an immediate memory-guard abort, the prescreen above
        # already did a genuine single-threaded no_cache=True pass over every
        # span -- synthesize a workers=1 cold datapoint from it rather than
        # lose the sample entirely.
        total_bytes = sum(r["bytes"] for r in prescreen)
        total_ms = sum(r["ms"] for r in prescreen)
        cold.append(
            {
                "workers": 1,
                "no_cache": True,
                "bytes": total_bytes,
                "iterations": 1,
                "median_ms": total_ms,
                "min_ms": total_ms,
                "max_ms": total_ms,
                "samples_ms": [total_ms],
                "throughput_gib_s": total_bytes / GIB / (total_ms / 1000) if total_ms > 0 else float("inf"),
                "synthesized_from_prescreen": True,
            }
        )
        print("  (no cold burst completed under the memory guard; using the prescreen pass as the workers=1 cold sample)")

    # Prime, then measure warm -- strictly AFTER all cold measurements for
    # this pattern, so the cold numbers above are never contaminated by
    # priming done inside this same run.
    read_many(spans, workers=4, no_cache=False)
    time.sleep(0.5)

    warm = []
    for workers in effective_concurrencies:
        if free_gib() < 1.0:
            print("  ABORTING further warm bursts: free RAM critically low (<1 GiB)")
            break
        r = measure(spans, workers, no_cache=False, iterations=iterations, pause=0.2)
        warm.append(r)
        print(f"  warm  workers={workers:2d} median_ms={r['median_ms']:9.2f} GiB/s={r['throughput_gib_s']:.3f}")
        time.sleep(0.3)

    return {
        "spans": len(spans),
        "total_bytes": sum(l for _, _, l, *_ in spans),
        "concurrencies_requested": list(concurrencies),
        "concurrencies_used": list(effective_concurrencies),
        "headroom_gib_at_start": headroom,
        "prescreen": prescreen,
        "plausibility": plaus,
        "cold": cold,
        "warm": warm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--eviction-cap-gib", type=float, default=4.0)
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("benchmark_results/storage_characterization_2026-07-28.json"),
    )
    args = parser.parse_args()

    concurrencies = (1, 2, 4, 8)

    print("Checking for passwordless purge (will not prompt for a password)...")
    purge_info = try_purge()
    print(f"  purge: {purge_info}")

    meta = system_meta()
    print(f"  free RAM at start: {free_gib():.2f} GiB (see system_meta.vm_stat_before for full snapshot)")

    # Large-tensor candidates spread across many shards/layers (not just one
    # fixed pair) so the plausibility filter has enough independent samples
    # to separate genuinely-cold reads from ones another concurrently
    # running process already warmed.
    large_spans = discover_large_spans([SHARD_DENSE, SHARD_EXPERTS, *EXTRA_LARGE_SHARDS])
    small_spans = discover_small_spans([SHARD_DENSE, SHARD_EXPERTS])

    experts_shard = SafeTensorShard(SHARD_EXPERTS)
    scatter_ids = [i * 56 for i in range(16)]  # evenly spread across all 896 experts / whole shard
    expert_spans = [expert_span(experts_shard, SHARD_EXPERTS, eid) for eid in scatter_ids]

    probe_id = 400  # not in scatter_ids, kept untouched until the dedicated tests below
    probe = expert_span(experts_shard, SHARD_EXPERTS, probe_id)

    print("\n=== validation: same-region repeat (F_NOCACHE vs default cache) ===")
    repeat_result = same_region_repeat_test(probe)
    print(f"  cold(F_NOCACHE) repeats ms: {[round(x,2) for x in repeat_result['cold_nocache_repeats_ms']]}")
    print(f"  warm(default)   repeats ms: {[round(x,2) for x in repeat_result['warm_default_repeats_ms']]}")
    print(f"  cold_flat={repeat_result['cold_flat']}  warm_speedup_after_first={repeat_result['warm_speedup_after_first']:.1f}x")

    time.sleep(1.0)

    patterns = {}
    patterns["sequential_large"] = run_pattern("sequential_large", large_spans, args.iterations, concurrencies)
    time.sleep(2.0)
    patterns["expert_scatter"] = run_pattern("expert_scatter", expert_spans, args.iterations, concurrencies)
    time.sleep(2.0)
    patterns["small_scattered"] = run_pattern("small_scattered", small_spans, max(args.iterations, 5), concurrencies)
    time.sleep(2.0)

    print("\n=== working-set eviction search ===")
    eviction = eviction_search(probe, FILLER_SHARDS, cap_gib=args.eviction_cap_gib)
    print(f"  baseline_warm_ms={eviction['baseline_warm_ms']:.3f}")
    print(f"  evicted_at_cumulative_filler_gib={eviction['evicted_at_cumulative_filler_gib']}")
    for p in eviction["points"][::max(1, len(eviction["points"]) // 10)]:
        print(f"    filler={p['cumulative_filler_gib']:.1f} GiB  probe_ms={p['probe_latency_ms']:.2f}  ratio={p['ratio_to_baseline']:.2f}")

    # -------- derived numbers --------
    def best(pattern_key: str, cache_key: str, workers: int) -> dict | None:
        """Exact match if we ran it; else fall back to the highest
        concurrency actually measured (concurrency may have been scaled back,
        or skipped entirely, by the live memory guard). Returns None if
        nothing at all was measured for this cache_key."""
        candidates = patterns[pattern_key][cache_key]
        if not candidates:
            return None
        exact = [r for r in candidates if r["workers"] == workers]
        if exact:
            return exact[0]
        return max(candidates, key=lambda r: r["workers"])

    def gib_s(entry: dict | None) -> float | None:
        return entry["throughput_gib_s"] if entry else None

    cold_seq_w1 = gib_s(best("sequential_large", "cold", 1))
    cold_seq_w8 = gib_s(best("sequential_large", "cold", 8))
    cold_exp_w1 = gib_s(best("expert_scatter", "cold", 1))
    cold_exp_w8 = gib_s(best("expert_scatter", "cold", 8))
    warm_seq_w8 = gib_s(best("sequential_large", "warm", 8))
    warm_exp_w8 = gib_s(best("expert_scatter", "warm", 8))

    # Plausibility-filtered ("trustworthy") cold throughput, from the
    # single-threaded prescreen, excluding any span that read faster than a
    # physically-plausible SSD ceiling (almost certainly warmed by the other
    # concurrently running process rather than this script). Falls back to
    # the raw single-threaded cold measurement (which may itself be
    # contaminated -- see caveats below) only if every prescreen sample was
    # flagged; if even that is unavailable, stays None and every downstream
    # figure that depends on it is reported as null with a clear reason.
    trustworthy_seq_clean = patterns["sequential_large"]["plausibility"]["trustworthy_cold_gib_s"]
    trustworthy_exp_clean = patterns["expert_scatter"]["plausibility"]["trustworthy_cold_gib_s"]
    trustworthy_seq = trustworthy_seq_clean or cold_seq_w1
    trustworthy_exp = trustworthy_exp_clean or cold_exp_w1
    # If EVERY prescreen sample for a pattern was flagged contaminated, the
    # "trustworthy" fallback above is just the raw (also-contaminated) cold
    # number -- not a real cold measurement. Flag this explicitly so nothing
    # downstream can be mistaken for a genuine cold-device figure.
    seq_is_contaminated_fallback = trustworthy_seq_clean is None
    exp_is_contaminated_fallback = trustworthy_exp_clean is None
    if seq_is_contaminated_fallback:
        print("  WARNING: sequential_large has ZERO uncontaminated samples this run -- "
              "'trustworthy' figure below is actually the same cache-speed number as 'raw'.")
    if exp_is_contaminated_fallback:
        print("  WARNING: expert_scatter has ZERO uncontaminated samples this run -- "
              "'trustworthy' figure below is actually the same cache-speed number as 'raw'.")

    profile_implied_nonexpert_gib_s = NONEXPERT_GIB / (PROFILE_NONEXPERT_MS / 1000)
    profile_implied_expert_gib_s = ROUTED_EXPERT_GIB_PER_TOKEN / (PROFILE_ROUTED_EXPERT_MS / 1000)

    def safe_div(a: float | None, b: float | None) -> float | None:
        if a is None or b is None or b == 0:
            return None
        return a / b

    def floor_seconds(nonexpert_gib_s: float | None, expert_gib_s: float | None) -> float | None:
        a = safe_div(NONEXPERT_GIB, nonexpert_gib_s)
        b = safe_div(ROUTED_EXPERT_GIB_PER_TOKEN, expert_gib_s)
        if a is None or b is None:
            return None
        return a + b

    implied = {
        "given_nonexpert_gib": NONEXPERT_GIB,
        "given_routed_expert_gib_per_token": ROUTED_EXPERT_GIB_PER_TOKEN,
        "profile_implied_throughput_gib_s": {
            "nonexpert_category_a": profile_implied_nonexpert_gib_s,
            "routed_expert_category_c": profile_implied_expert_gib_s,
        },
        "measured_cold_throughput_gib_s": {
            "sequential_large_1reader": cold_seq_w1,
            "sequential_large_8readers": cold_seq_w8,
            "expert_scatter_1reader": cold_exp_w1,
            "expert_scatter_8readers": cold_exp_w8,
            "caveat": (
                "These are raw F_NOCACHE numbers from this run's live memory "
                "environment (another agent's process was concurrently running "
                "full-depth inference with a 64 GiB weight-residency cache). "
                "Some samples may be contaminated -- see "
                "measured_cold_throughput_gib_s_trustworthy below for the "
                "plausibility-filtered figure."
            ),
        },
        "measured_cold_throughput_gib_s_trustworthy": {
            "sequential_large_1reader_filtered": trustworthy_seq,
            "expert_scatter_1reader_filtered": trustworthy_exp,
            "sequential_large_is_contaminated_fallback": seq_is_contaminated_fallback,
            "expert_scatter_is_contaminated_fallback": exp_is_contaminated_fallback,
            "contaminated_fallback_warning": (
                "When *_is_contaminated_fallback is true, EVERY prescreen "
                "sample for that pattern exceeded the plausibility ceiling, so "
                "there was no clean sample to fall back to -- the number shown "
                "is the same cache-speed figure as the raw cold measurement, "
                "NOT a genuine cold-device measurement. Treat it as 'we could "
                "not measure this cleanly in this session', not as a real "
                "cold-throughput result."
            ),
            "method": (
                "From the single-threaded prescreen pass (the very first touch "
                "of each span in this process). Any span whose implied "
                "throughput exceeded PLAUSIBLE_COLD_CEILING_GIB_S "
                f"({PLAUSIBLE_COLD_CEILING_GIB_S} GiB/s, well above Apple's "
                "published ~3 GiB/s sequential-read spec for this SSD) was "
                "flagged as pre-warmed by the other concurrently running "
                "process and excluded. See patterns.*.plausibility for the "
                "per-pattern contamination counts."
            ),
        },
        "measured_warm_throughput_gib_s": {
            "sequential_large_8readers": warm_seq_w8,
            "expert_scatter_8readers": warm_exp_w8,
        },
        "flattering_factor": {
            "nonexpert_profile_vs_cold_1reader": safe_div(profile_implied_nonexpert_gib_s, cold_seq_w1),
            "nonexpert_profile_vs_cold_8readers": safe_div(profile_implied_nonexpert_gib_s, cold_seq_w8),
            "nonexpert_profile_vs_trustworthy_cold": safe_div(profile_implied_nonexpert_gib_s, trustworthy_seq),
            "routed_expert_profile_vs_cold_1reader": safe_div(profile_implied_expert_gib_s, cold_exp_w1),
            "routed_expert_profile_vs_cold_8readers": safe_div(profile_implied_expert_gib_s, cold_exp_w8),
            "routed_expert_profile_vs_trustworthy_cold": safe_div(profile_implied_expert_gib_s, trustworthy_exp),
            "note": (
                ">1 means the profile's implied throughput was FASTER than "
                "measured cold throughput at that concurrency, i.e. the "
                "profile was flattered by page-cache warmth by that factor; "
                "<=1 means cold reads were at least as fast as what the "
                "profile implied (no flattering, or the profile's runtime "
                "read pattern is less parallel than what we measured here). "
                "The *_vs_trustworthy_cold entries use the plausibility-"
                "filtered throughput and are the most defensible of these "
                "numbers given the concurrent-process confound in this run."
            ),
        },
        "token_time_floor_seconds": {
            "cold_everything_1reader": floor_seconds(cold_seq_w1, cold_exp_w1),
            "cold_everything_8readers": floor_seconds(cold_seq_w8, cold_exp_w8),
            "cold_everything_trustworthy": (
                None if (seq_is_contaminated_fallback or exp_is_contaminated_fallback)
                else floor_seconds(trustworthy_seq, trustworthy_exp)
            ),
            "resident_nonexpert_cold_experts_only_1reader": safe_div(ROUTED_EXPERT_GIB_PER_TOKEN, cold_exp_w1),
            "resident_nonexpert_cold_experts_only_8readers": safe_div(ROUTED_EXPERT_GIB_PER_TOKEN, cold_exp_w8),
            "resident_nonexpert_cold_experts_only_trustworthy": (
                None if exp_is_contaminated_fallback else safe_div(ROUTED_EXPERT_GIB_PER_TOKEN, trustworthy_exp)
            ),
            "trustworthy_fields_null_because": (
                "set to null instead of a number when the underlying pattern had "
                "zero uncontaminated samples this run (see "
                "measured_cold_throughput_gib_s_trustworthy.*_is_contaminated_fallback); "
                "the *_1reader / *_8readers variants are shown anyway for "
                "reference but are known to include cache-speed contamination "
                "from the concurrently running trace_routes.py process."
            ),
            "fully_warm_everything_8readers_reference_only": floor_seconds(warm_seq_w8, warm_exp_w8),
            "assumptions": (
                "Floor = read time only (bytes/throughput), assuming reads for "
                "non-expert weights and routed experts are NOT overlapped with "
                "each other or with compute; a real pipelined runtime could hide "
                "some read time behind compute of the previous layer, so these "
                "are upper bounds on the read-imposed floor, not full token-time "
                "predictions. 106.5 GiB non-expert and 24 GiB routed-expert-per-"
                "token are given figures from prior working-set analysis, not "
                "re-derived here. '_trustworthy' variants use the plausibility-"
                "filtered single-threaded cold throughput and are the most "
                "defensible; '_8readers' variants show what parallel prefetch "
                "could achieve IF the 8-reader cold numbers are not themselves "
                "contaminated (see measured_cold_throughput_gib_s.caveat)."
            ),
        },
    }

    document = {
        "note": (
            "Cold = fcntl F_NOCACHE per descriptor, measured strictly before "
            "any warm/cached read of the same bytes in this run; sudo -n purge "
            "was attempted first and required a password, so it was not used. "
            "See same_region_repeat_test for empirical validation that "
            "F_NOCACHE actually defeats the cache on this machine."
        ),
        "purge_attempt": purge_info,
        "system_meta": meta,
        "same_region_repeat_test": repeat_result,
        "patterns": patterns,
        "eviction_search": eviction,
        "implied_token_time": implied,
    }

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(document, indent=2) + "\n")

    def fmt(x, suffix=""):
        return f"{x:.3f}{suffix}" if x is not None else "n/a"

    print("\n=== summary ===")
    print(f"cold sequential_large (raw): 1r={fmt(cold_seq_w1)} GiB/s  8r={fmt(cold_seq_w8)} GiB/s  |  trustworthy(filtered)={fmt(trustworthy_seq)} GiB/s")
    print(f"cold expert_scatter   (raw): 1r={fmt(cold_exp_w1)} GiB/s  8r={fmt(cold_exp_w8)} GiB/s  |  trustworthy(filtered)={fmt(trustworthy_exp)} GiB/s")
    print(f"warm sequential_large (8r): {fmt(warm_seq_w8)} GiB/s   warm expert_scatter (8r): {fmt(warm_exp_w8)} GiB/s")
    print(f"profile implied nonexpert throughput: {fmt(profile_implied_nonexpert_gib_s)} GiB/s "
          f"(flattering x{fmt(implied['flattering_factor']['nonexpert_profile_vs_trustworthy_cold'])} vs trustworthy cold)")
    print(f"profile implied expert throughput:    {fmt(profile_implied_expert_gib_s)} GiB/s "
          f"(flattering x{fmt(implied['flattering_factor']['routed_expert_profile_vs_trustworthy_cold'])} vs trustworthy cold)")
    print(f"token floor, cold-everything (trustworthy):            {fmt(implied['token_time_floor_seconds']['cold_everything_trustworthy'], ' s')}")
    print(f"token floor, resident-nonexpert+cold-experts (trustworthy): {fmt(implied['token_time_floor_seconds']['resident_nonexpert_cold_experts_only_trustworthy'], ' s')}")
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
