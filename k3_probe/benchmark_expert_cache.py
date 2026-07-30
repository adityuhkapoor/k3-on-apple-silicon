#!/usr/bin/env python3
"""End-to-end validation + benchmark of expert_cache.py (ExpertCache) against
the real K3 checkpoint, full depth (93 layers).

Runs, in order, all in ONE process (so the ~100-146s resident non-expert
weight load -- resident_weights.ResidentWeightCache -- is paid exactly once):

  1. Cold warmup token (BOS): populates the resident (non-expert) weight
     cache and determines "the steady-state token" (BOS's own greedily
     predicted next token, same convention benchmark_results/token_breakdown
     _7s_2026-07-28.json uses) for later single-token comparisons.
  2. BIT-IDENTICAL CHECK: the steady-state token, full depth, cache OFF vs
     cache ON. Compares final_hidden_l2, top-5 output, per-layer chosen
     experts, and the raw logits array itself. Any mismatch aborts the run
     immediately and is written to the output JSON as a headline failure --
     this is a correctness bug, not a tradeoff to average away.
  3. INTERLEAVED STEADY-STATE TIMING: the same steady-state token run 4x
     (OFF, ON, OFF, ON) with ONE shared ExpertCache instance across the ON
     runs, each run's wall time and expert-read time reported individually
     (not just an average) -- deliberately not all-OFF-then-all-ON, per
     warm_protocol.py's own documented page-cache-warmth confound.
  4. CAPACITY SWEEP: a >=16-token GENUINE AUTOREGRESSIVE sequence (greedy
     decode, attention state threaded across steps, same technique as
     trace_routes.run_autoregressive_trace) run once per cache capacity
     (0 GiB = cache off, then increasing GiB), each from a fresh
     ExpertCache and fresh attention state so every capacity sees the exact
     same deterministic token/expert-selection sequence. Requested sweep is
     0/8/16/24/32 GiB per the task; actual capacities used are capped by
     MEASURED memory (see MEMORY SAFETY below) so baseline resident
     (non-expert weights) + expert cache + working overhead never
     approaches the 70 GiB combined ceiling. Skipped capacities and the
     reason are recorded explicitly in the output.
  5. LRU VS HEURISTIC at the sweep's largest safe non-zero capacity: reuses
     that capacity's LRU result from step 4, runs the SAME token sequence
     once more with policy="heuristic", and reports the hit-rate/token-time
     delta.

MEMORY SAFETY: an EARLIER version of this script used `ps -o rss=` (actual
process RSS) as its sole memory signal. That was WRONG and is fixed here:
empirically confirmed (see the incident note below) that `ps` RSS drastically
UNDER-COUNTS MLX/Metal GPU-resident memory on this machine -- a deliberate
2 GiB mx.array allocation showed active_memory_gib=1.86 GiB (correct) but
ps RSS=0.03 GiB (wrong by ~60x). The authoritative per-process signal here is
now `mx.get_active_memory()` (what resident_weights.ResidentWeightCache's own
ceiling check already uses). As a second line of defense against memory
pressure from OTHER processes on the machine (exactly what happened in the
incident below), `system_free_gib()` parses `vm_stat` for actual system-wide
free+inactive+speculative pages and aborts if that drops too low, independent
of what this process itself has allocated. `checkpoint()` still records ps
RSS too, labeled informational-only, so the discrepancy stays visible in the
output JSON rather than silently disappearing.

INCIDENT (2026-07-28, mid this validation run): a SEPARATE process from
another session (k3_probe/validate_expert_cache.py, not authored by this
script) started its own full resident-weight load about a minute after this
script started its own -- i.e. two heavy resident-weight-loading jobs ran
concurrently, which the task's own safety rule explicitly forbids. System-
wide free memory collapsed from ~110 GiB to ~50 MiB with active swapping
before this was caught (by an external status check, not by this script's
own -- then broken -- ps-based guard). This script's own process was killed
to relieve pressure (it had only completed the cold warmup + bit-identical
check by then, both already captured in the output JSON) and the OTHER
process independently crashed on an unrelated bug shortly after
(AttributeError: 'ResidentWeightCache' object has no attribute
'bytes_resident'), so no further collision occurred. This script now checks
`pgrep`-visible resident-weight processes are absent before starting (see
main()) and re-validates via `system_free_gib()` throughout, in addition to
the per-process mx.get_active_memory() ceiling.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_multilayer import CACHE, run_layer
from benchmark_token_window import BOS_TOKEN_ID, load_embedding, run_layer0
from expert_cache import ExpertCache
from generate_token import (
    TOTAL_LAYERS,
    apply_exit_path,
    max_available_layer,
    top_candidates,
)
from k3_tokenizer import load_tokenizer
from resident_weights import (
    DEFAULT_BITS,
    DEFAULT_GROUP_SIZE,
    ResidentWeightCache,
    install_residency_patches,
)

GIB = 2**30
HARD_TOTAL_RESIDENT_CEILING_GIB = 70.0
SAFETY_BUFFER_GIB = 4.0
REQUESTED_SWEEP_GIB = [0, 8, 16, 24, 32]
DEFAULT_JSON = Path("benchmark_results/expert_cache_2026-07-28.json")
TOP_CANDIDATES_N = 5


class UnsafeMemoryAbort(RuntimeError):
    pass


def current_rss_gib() -> float:
    """Actual process resident set size, via `ps`. INFORMATIONAL ONLY --
    empirically confirmed (module docstring, "INCIDENT" section) that this
    drastically UNDER-COUNTS MLX/Metal GPU-resident memory on this machine
    (a real 1.86 GiB mx.array allocation reported as 0.03 GiB here). Do NOT
    use this for safety decisions; see mx_active_gib()/system_free_gib()."""
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())]
        ).decode().strip()
        return int(out) / (1024**2)  # ps reports KiB on macOS
    except Exception:
        return float("nan")


def mx_active_gib() -> float:
    """The authoritative per-process memory signal for MLX/Metal workloads
    on this machine -- what resident_weights.ResidentWeightCache's own
    ceiling check already uses (see resident_weights.py's
    _enforce_ceiling)."""
    return mx.get_active_memory() / GIB


def system_free_gib() -> float:
    """System-wide free+inactive+speculative memory, parsed from `vm_stat`
    -- a second line of defense independent of what THIS process has
    allocated, since the 2026-07-28 incident (module docstring) was caused
    by a SEPARATE process consuming memory this process had no visibility
    into via its own mx.get_active_memory()."""
    try:
        out = subprocess.check_output(["vm_stat"]).decode()
        page_size = 4096
        free = inactive = speculative = 0
        for line in out.splitlines():
            if line.startswith("Mach Virtual Memory Statistics"):
                # "...(page size of NNNN bytes)"
                page_size = int(line.rsplit("of", 1)[1].split()[0])
            elif line.startswith("Pages free:"):
                free = int(line.split(":")[1].strip().rstrip("."))
            elif line.startswith("Pages inactive:"):
                inactive = int(line.split(":")[1].strip().rstrip("."))
            elif line.startswith("Pages speculative:"):
                speculative = int(line.split(":")[1].strip().rstrip("."))
        return (free + inactive + speculative) * page_size / GIB
    except Exception:
        return float("nan")


def safe_decode(tokenizer, token_id: int) -> str:
    try:
        return tokenizer.decode([token_id])
    except Exception as exc:  # noqa: BLE001
        return f"<decode_error: {exc}>"


def run_full_token(
    token_id: int,
    cache_dir: Path,
    last_layer: int,
    top_k: int,
    expert_cache: ExpertCache | None,
    state_by_layer: dict | None = None,
    clear_cache_interval: int = 0,
    batch_expert_reads: bool = False,
    synchronize_stages: bool = False,
    mmap_expert_reads: bool = False,
    batch_expert_compute: bool = False,
    materialize_attention_state: bool = False,
    parallel_expert_read_workers: int = 16,
    fuse_entry_exit_barriers: bool = False,
    cache_layer_bundles: bool = True,
    cache_entry_exit_bundles: bool = False,
    intermediate_diagnostics: bool = True,
    coalesce_parallel_expert_reads: bool = True,
    cache_expert_read_plans: bool = True,
    overlap_static_moe: bool = True,
    external_expert_ingestion: bool = False,
) -> dict:
    """One full embedding-through-LM-head forward pass. If `state_by_layer`
    is given, it is mutated in place with each layer's returned attention
    state (so a caller threads it across an autoregressive sequence of
    calls); if None, every layer starts from zero attention state (an
    independent, zero-history token, matching every single-token script in
    this repo)."""
    state = {} if state_by_layer is None else state_by_layer
    started = time.perf_counter()
    hidden = load_embedding(cache_dir, token_id)
    hidden, block_residual, next_state0, layer0_record = run_layer0(
        hidden,
        cache_dir,
        state=state.get(0),
        synchronize_attention=not fuse_entry_exit_barriers,
        cache_layer_bundle=cache_entry_exit_bundles,
    )
    state[0] = next_state0
    layer_records = [layer0_record]
    for layer in range(1, last_layer + 1):
        hidden, block_residual, next_state, record = run_layer(
            layer,
            hidden,
            block_residual,
            cache_dir,
            attention_state=state.get(layer),
            top_k=top_k,
            total_layers=last_layer + 1,
            expert_cache=expert_cache,
            batch_expert_reads=batch_expert_reads,
            synchronize_stages=synchronize_stages,
            mmap_expert_reads=mmap_expert_reads,
            batch_expert_compute=batch_expert_compute,
            parallel_expert_read_workers=parallel_expert_read_workers,
            cache_layer_bundle=cache_layer_bundles,
            collect_diagnostics=(
                intermediate_diagnostics or layer == last_layer
            ),
            coalesce_parallel_expert_reads=coalesce_parallel_expert_reads,
            cache_expert_read_plans=cache_expert_read_plans,
            overlap_static_moe=overlap_static_moe,
            external_expert_ingestion=external_expert_ingestion,
        )
        state[layer] = next_state
        layer_records.append(record)
        if clear_cache_interval > 0 and layer % clear_cache_interval == 0:
            mx.clear_cache()
    if materialize_attention_state:
        mx.eval(*(
            value
            for layer_state in state.values()
            for value in vars(layer_state).values()
            if isinstance(value, mx.array)
        ))
    logits, exit_info = apply_exit_path(
        hidden,
        block_residual,
        cache_dir,
        synchronize_norm=not fuse_entry_exit_barriers,
        cache_weight_bundle=cache_entry_exit_bundles,
    )
    mx.clear_cache()
    wall_ms = (time.perf_counter() - started) * 1000
    expert_read_ms_total = float(
        sum(r.get("expert_load_ms", 0.0) for r in layer_records)
    )
    return {
        "wall_time_ms": wall_ms,
        "logits": logits,
        "exit_info": exit_info,
        "layer_records": layer_records,
        "expert_read_ms_total": expert_read_ms_total,
        "final_hidden_l2": layer_records[-1]["output_l2"],
        "chosen_experts_by_layer": {
            str(r["layer"]): r["chosen_experts"]
            for r in layer_records
            if "chosen_experts" in r
        },
    }


def _other_k3_probe_processes() -> list[str]:
    """Other processes (not us) that look like a heavy k3_probe run --
    per the task's own safety protocol and the 2026-07-28 incident (module
    docstring) where a SEPARATE such process collided with this one and
    drove system memory to near-total exhaustion. Best-effort: matches any
    process command line containing "k3_probe" that isn't this PID."""
    try:
        out = subprocess.check_output(["ps", "-axo", "pid=,command="]).decode()
    except Exception:
        return []
    own_pid = str(os.getpid())
    matches = []
    for line in out.splitlines():
        line = line.strip()
        if not line or "k3_probe" not in line:
            continue
        pid = line.split(None, 1)[0]
        if pid == own_pid:
            continue
        matches.append(line)
    return matches


def _wait_for_other_processes_to_clear(
    max_wait_s: float = 1200.0, poll_interval_s: float = 60.0
) -> None:
    """Poll for up to max_wait_s (default 20 minutes, per the task's stated
    protocol) for any other k3_probe process to finish before this one loads
    resident weights. Does NOT kill anything -- only waits, then proceeds
    regardless (a final abort_if_unsafe() call still protects against
    actually running out of memory if something is still there)."""
    waited = 0.0
    while waited < max_wait_s:
        others = _other_k3_probe_processes()
        if not others:
            return
        print(
            f"[preflight] {len(others)} other k3_probe process(es) detected -- "
            f"waiting ({waited:.0f}/{max_wait_s:.0f}s so far):"
        )
        for line in others:
            print(f"    {line}")
        time.sleep(poll_interval_s)
        waited += poll_interval_s
    print(
        f"[preflight] still {len(_other_k3_probe_processes())} other process(es) "
        f"after {max_wait_s:.0f}s -- proceeding anyway (abort_if_unsafe() will "
        "still catch a genuine memory emergency)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--num-tokens-sweep", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-resident-gib", type=float, default=70.0)
    args = parser.parse_args()

    _wait_for_other_processes_to_clear()

    result: dict = {"status": "started", "checkpoints": []}

    def write_json() -> None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")

    def checkpoint(label: str) -> dict:
        entry = {
            "label": label,
            # ps RSS: INFORMATIONAL ONLY, known to under-count MLX/Metal
            # memory on this machine -- see module docstring. Kept so the
            # discrepancy is visible in the output rather than hidden.
            "rss_gib_informational_only_unreliable_for_mlx": current_rss_gib(),
            "active_memory_gib": mx_active_gib(),
            "peak_memory_gib": mx.get_peak_memory() / GIB,
            "system_free_gib": system_free_gib(),
            "wall_clock_s": time.perf_counter(),
        }
        result["checkpoints"].append(entry)
        print(
            f"[checkpoint] {label}: active={entry['active_memory_gib']:.2f} GiB "
            f"system_free={entry['system_free_gib']:.2f} GiB"
        )
        write_json()
        return entry

    def abort_if_unsafe(about_to: str) -> None:
        active = mx_active_gib()
        free = system_free_gib()
        if active > HARD_TOTAL_RESIDENT_CEILING_GIB - SAFETY_BUFFER_GIB:
            raise UnsafeMemoryAbort(
                f"mx.get_active_memory() {active:.2f} GiB is within "
                f"{SAFETY_BUFFER_GIB} GiB of the {HARD_TOTAL_RESIDENT_CEILING_GIB} "
                f"GiB hard ceiling before starting {about_to!r} -- aborting "
                "rather than risk it."
            )
        if free < SAFETY_BUFFER_GIB:
            raise UnsafeMemoryAbort(
                f"system-wide free memory {free:.2f} GiB is below the "
                f"{SAFETY_BUFFER_GIB} GiB safety buffer before starting "
                f"{about_to!r} -- likely another process is competing for "
                "memory (see the 2026-07-28 incident in this module's "
                "docstring) -- aborting rather than risk it."
            )

    try:
        mx.set_default_device(mx.gpu)
        mx.clear_cache()
        mx.reset_peak_memory()

        available = max_available_layer(args.cache)
        if available < TOTAL_LAYERS - 1:
            raise SystemExit(
                f"only layers 0-{available} of {TOTAL_LAYERS - 1} are locally "
                "complete; this validation requires full depth"
            )
        last_layer = available
        result["last_layer_executed"] = last_layer
        result["total_layers"] = TOTAL_LAYERS

        checkpoint("start")

        resident_cache = ResidentWeightCache(
            group_size=DEFAULT_GROUP_SIZE,
            bits=DEFAULT_BITS,
            max_resident_bytes=int(args.max_resident_gib * GIB),
        )
        install_residency_patches(resident_cache)
        tokenizer = load_tokenizer(args.cache)

        # -- Phase 0: cold warmup (populates resident non-expert weights) --
        print("=== Phase 0: cold warmup token (BOS), cache OFF ===")
        warmup = run_full_token(BOS_TOKEN_ID, args.cache, last_layer, args.top_k, None)
        warmup_candidates = top_candidates(warmup["logits"], tokenizer, TOP_CANDIDATES_N)
        steady_token_id = warmup_candidates[0]["token_id"]
        result["warmup"] = {
            "token_id": BOS_TOKEN_ID,
            "wall_time_ms": warmup["wall_time_ms"],
            "predicted_next_token_id": steady_token_id,
            "predicted_next_token_text": safe_decode(tokenizer, steady_token_id),
        }
        result["steady_state_token_id"] = steady_token_id
        result["steady_state_token_text"] = safe_decode(tokenizer, steady_token_id)
        result["resident_cache_stats"] = {
            **resident_cache.stats,
            "bytes_resident_gib": resident_cache.stats["bytes_resident"] / GIB,
        }
        checkpoint("after_cold_warmup")

        # Baseline is mx.get_active_memory() (the authoritative signal, see
        # module docstring's INCIDENT note -- ps RSS was confirmed wrong for
        # this) AFTER the cold warmup has populated every resident non-
        # expert weight. Headroom additionally respects system_free_gib()
        # right now, in case something ELSE on the machine is also holding
        # memory this process's own active_memory_gib can't see.
        baseline_active_gib = mx_active_gib()
        free_gib_now = system_free_gib()
        headroom_gib = min(
            HARD_TOTAL_RESIDENT_CEILING_GIB - baseline_active_gib - SAFETY_BUFFER_GIB,
            free_gib_now - SAFETY_BUFFER_GIB,
        )
        safe_sweep_gib = [g for g in REQUESTED_SWEEP_GIB if g == 0 or g <= headroom_gib]
        skipped_gib = [g for g in REQUESTED_SWEEP_GIB if g not in safe_sweep_gib]
        non_zero_safe = [g for g in safe_sweep_gib if g > 0]
        largest_below_headroom = max(0, math.floor(headroom_gib))
        if headroom_gib > 0 and (
            not non_zero_safe or largest_below_headroom > max(non_zero_safe)
        ):
            safe_sweep_gib.append(largest_below_headroom)
        safe_sweep_gib = sorted(set(safe_sweep_gib))
        result["memory_budget"] = {
            "hard_ceiling_gib": HARD_TOTAL_RESIDENT_CEILING_GIB,
            "safety_buffer_gib": SAFETY_BUFFER_GIB,
            "measured_baseline_active_memory_gib_after_resident_warmup": baseline_active_gib,
            "measured_system_free_gib_at_planning_time": free_gib_now,
            "computed_headroom_for_expert_cache_gib": headroom_gib,
            "requested_sweep_gib": REQUESTED_SWEEP_GIB,
            "safe_sweep_gib": safe_sweep_gib,
            "skipped_sweep_gib": skipped_gib,
            "skip_reason": (
                f"baseline active memory measured at {baseline_active_gib:.2f} GiB "
                f"(non-expert resident weights + process overhead) and/or "
                f"system-wide free memory of {free_gib_now:.2f} GiB leaves only "
                f"{headroom_gib:.2f} GiB of headroom under the "
                f"{HARD_TOTAL_RESIDENT_CEILING_GIB} GiB combined ceiling minus a "
                f"{SAFETY_BUFFER_GIB} GiB safety buffer; capacities above that "
                "were skipped rather than risk exceeding the ceiling. The "
                "largest safe value below the requested-but-skipped sizes was "
                "substituted in instead."
                if skipped_gib
                else "all requested capacities fit safely."
            ),
        }
        print(
            f"[memory budget] baseline_active={baseline_active_gib:.2f} GiB "
            f"system_free={free_gib_now:.2f} GiB headroom={headroom_gib:.2f} GiB "
            f"safe_sweep_gib={safe_sweep_gib} skipped={skipped_gib}"
        )
        write_json()

        # -- Phase 1: bit-identical check -----------------------------------
        abort_if_unsafe("bit-identical check")
        print("=== Phase 1: bit-identical check (cache OFF vs cache ON) ===")
        check_capacity_gib = min(4.0, non_zero_safe[0] if non_zero_safe else 1.0)

        off_run = run_full_token(steady_token_id, args.cache, last_layer, args.top_k, None)
        off_candidates = top_candidates(off_run["logits"], tokenizer, TOP_CANDIDATES_N)

        check_cache = ExpertCache(
            capacity_gib=check_capacity_gib, policy="lru", total_layers=last_layer + 1
        )
        on_run = run_full_token(
            steady_token_id, args.cache, last_layer, args.top_k, check_cache
        )
        on_candidates = top_candidates(on_run["logits"], tokenizer, TOP_CANDIDATES_N)

        off_top5 = [c["token_id"] for c in off_candidates]
        on_top5 = [c["token_id"] for c in on_candidates]
        logits_bit_identical = bool(
            np.array_equal(np.asarray(off_run["logits"]), np.asarray(on_run["logits"]))
        )
        chosen_experts_identical = (
            off_run["chosen_experts_by_layer"] == on_run["chosen_experts_by_layer"]
        )
        bit_identical = {
            "check_capacity_gib": check_capacity_gib,
            "final_hidden_l2_off": off_run["final_hidden_l2"],
            "final_hidden_l2_on": on_run["final_hidden_l2"],
            "final_hidden_l2_identical": off_run["final_hidden_l2"] == on_run["final_hidden_l2"],
            "top5_off": off_top5,
            "top5_on": on_top5,
            "top5_identical": off_top5 == on_top5,
            "chosen_experts_identical_all_layers": chosen_experts_identical,
            "logits_array_bit_identical": logits_bit_identical,
            "expert_cache_summary_for_check_run": check_cache.summary(),
        }
        result["bit_identical_check"] = bit_identical
        # Release check_cache's arrays (up to check_capacity_gib worth) before
        # planning the NEXT phase's capacity -- otherwise this cache would
        # still be referenced (a live Python variable in this same function
        # scope) and its memory would incorrectly count against every later
        # phase's headroom, understating what is actually free.
        del check_cache
        mx.clear_cache()
        checkpoint("after_bit_identical_check")
        print(
            f"[bit-identical] final_hidden_l2_identical={bit_identical['final_hidden_l2_identical']} "
            f"top5_identical={bit_identical['top5_identical']} "
            f"chosen_experts_identical={chosen_experts_identical} "
            f"logits_bit_identical={logits_bit_identical}"
        )

        all_identical = (
            bit_identical["final_hidden_l2_identical"]
            and bit_identical["top5_identical"]
            and chosen_experts_identical
            and logits_bit_identical
        )
        if not all_identical:
            result["status"] = "ABORTED_BIT_IDENTICAL_MISMATCH"
            result["headline"] = (
                "CRITICAL: expert_cache ON produced a DIFFERENT result than "
                "expert_cache OFF for the identical token/layers. This is a "
                "correctness bug in the cache wiring, not a tradeoff -- "
                "stopping here rather than proceeding to timing/sweep "
                "measurements that would be built on a broken cache."
            )
            write_json()
            print("ABORTED: " + result["headline"])
            return

        # -- Phase 2: interleaved steady-state timing (OFF, ON, OFF, ON) ----
        abort_if_unsafe("interleaved steady-state timing")
        print("=== Phase 2: interleaved steady-state timing OFF/ON/OFF/ON ===")
        interleave_capacity_gib = non_zero_safe[-1] if non_zero_safe else 1.0
        shared_cache = ExpertCache(
            capacity_gib=interleave_capacity_gib, policy="lru", total_layers=last_layer + 1
        )
        interleaved_runs = []
        for i, mode in enumerate(("off", "on", "off", "on")):
            expert_cache = shared_cache if mode == "on" else None
            run = run_full_token(
                steady_token_id, args.cache, last_layer, args.top_k, expert_cache
            )
            active = mx_active_gib()
            entry = {
                "run_index": i,
                "mode": mode,
                "wall_time_ms": run["wall_time_ms"],
                "expert_read_ms_total": run["expert_read_ms_total"],
                "active_memory_gib": active,
                "cache_summary_snapshot": shared_cache.summary() if mode == "on" else None,
            }
            interleaved_runs.append(entry)
            print(
                f"[interleave] run={i} mode={mode:>3} wall_ms={run['wall_time_ms']:8.1f} "
                f"expert_read_ms={run['expert_read_ms_total']:8.1f} active={active:.2f}GiB"
            )
        result["interleaved_steady_state_timing"] = {
            "capacity_gib": interleave_capacity_gib,
            "policy": "lru",
            "runs": interleaved_runs,
        }
        del shared_cache
        mx.clear_cache()
        checkpoint("after_interleaved_timing")

        # -- Phase 3: capacity sweep, >=16-token autoregressive sequence ----
        print(
            f"=== Phase 3: capacity sweep over {safe_sweep_gib} GiB, "
            f"{args.num_tokens_sweep}-token autoregressive sequence each ==="
        )
        sweep_results = []
        for capacity_gib in safe_sweep_gib:
            abort_if_unsafe(f"capacity sweep at {capacity_gib} GiB")
            expert_cache = (
                None
                if capacity_gib == 0
                else ExpertCache(
                    capacity_gib=capacity_gib, policy="lru", total_layers=last_layer + 1
                )
            )
            state_by_layer: dict = {}
            token_id = BOS_TOKEN_ID
            per_step = []
            seq_started = time.perf_counter()
            for step in range(args.num_tokens_sweep):
                step_result = run_full_token(
                    token_id, args.cache, last_layer, args.top_k, expert_cache, state_by_layer
                )
                candidates = top_candidates(step_result["logits"], tokenizer, TOP_CANDIDATES_N)
                per_step.append(
                    {
                        "step": step,
                        "token_id_in": token_id,
                        "predicted_next_token_id": candidates[0]["token_id"],
                        "wall_time_ms": step_result["wall_time_ms"],
                        "expert_read_ms_total": step_result["expert_read_ms_total"],
                    }
                )
                token_id = candidates[0]["token_id"]
            seq_wall_ms = (time.perf_counter() - seq_started) * 1000
            cache_summary = expert_cache.summary() if expert_cache is not None else None
            entry = {
                "capacity_gib": capacity_gib,
                "policy": "lru" if expert_cache is not None else None,
                "num_tokens": args.num_tokens_sweep,
                "sequence_wall_time_ms": seq_wall_ms,
                "mean_token_time_ms": seq_wall_ms / args.num_tokens_sweep,
                "per_step": per_step,
                "cache_summary": cache_summary,
                "predicted_token_sequence": [s["predicted_next_token_id"] for s in per_step],
            }
            sweep_results.append(entry)
            hit_rate = cache_summary["hit_rate"] if cache_summary is not None else 0.0
            print(
                f"[sweep] capacity={capacity_gib:>4} GiB "
                f"seq_wall_s={seq_wall_ms / 1000:6.1f} "
                f"mean_token_ms={entry['mean_token_time_ms']:8.1f} "
                f"hit_rate={hit_rate if hit_rate is not None else 0.0:.3f}"
            )
            # Drop this iteration's cache (if any) before the NEXT iteration
            # plans/allocates its own -- `expert_cache` is reassigned next
            # loop anyway, but doing it explicitly here documents the intent
            # and lets clear_cache() run while nothing else references it.
            del expert_cache
            mx.clear_cache()
            checkpoint(f"after_sweep_capacity_{capacity_gib}gib")

        result["capacity_sweep"] = sweep_results

        # -- Phase 4: LRU vs heuristic at matched capacity -------------------
        matched_capacity_gib = non_zero_safe[-1] if non_zero_safe else safe_sweep_gib[-1]
        lru_entry = next(
            e for e in sweep_results if e["capacity_gib"] == matched_capacity_gib
        )
        if matched_capacity_gib > 0:
            abort_if_unsafe("LRU vs heuristic comparison")
            print(
                f"=== Phase 4: LRU vs heuristic at matched capacity "
                f"{matched_capacity_gib} GiB ==="
            )
            heuristic_cache = ExpertCache(
                capacity_gib=matched_capacity_gib,
                policy="heuristic",
                total_layers=last_layer + 1,
            )
            state_by_layer = {}
            token_id = BOS_TOKEN_ID
            per_step = []
            seq_started = time.perf_counter()
            for step in range(args.num_tokens_sweep):
                step_result = run_full_token(
                    token_id, args.cache, last_layer, args.top_k, heuristic_cache, state_by_layer
                )
                candidates = top_candidates(step_result["logits"], tokenizer, TOP_CANDIDATES_N)
                per_step.append(
                    {
                        "step": step,
                        "token_id_in": token_id,
                        "predicted_next_token_id": candidates[0]["token_id"],
                        "wall_time_ms": step_result["wall_time_ms"],
                        "expert_read_ms_total": step_result["expert_read_ms_total"],
                    }
                )
                token_id = candidates[0]["token_id"]
            seq_wall_ms = (time.perf_counter() - seq_started) * 1000
            heuristic_entry = {
                "capacity_gib": matched_capacity_gib,
                "policy": "heuristic",
                "num_tokens": args.num_tokens_sweep,
                "sequence_wall_time_ms": seq_wall_ms,
                "mean_token_time_ms": seq_wall_ms / args.num_tokens_sweep,
                "per_step": per_step,
                "cache_summary": heuristic_cache.summary(),
                "predicted_token_sequence": [s["predicted_next_token_id"] for s in per_step],
            }
            del heuristic_cache
            mx.clear_cache()
            checkpoint("after_heuristic_run")
            lru_hit_rate = lru_entry["cache_summary"]["hit_rate"]
            heuristic_hit_rate = heuristic_entry["cache_summary"]["hit_rate"]
            result["lru_vs_heuristic"] = {
                "matched_capacity_gib": matched_capacity_gib,
                "lru": lru_entry,
                "heuristic": heuristic_entry,
                "predicted_sequence_matches_lru": (
                    lru_entry["predicted_token_sequence"]
                    == heuristic_entry["predicted_token_sequence"]
                ),
                "hit_rate_delta_heuristic_minus_lru": (
                    (heuristic_hit_rate - lru_hit_rate)
                    if heuristic_hit_rate is not None and lru_hit_rate is not None
                    else None
                ),
                "mean_token_time_delta_ms_heuristic_minus_lru": (
                    heuristic_entry["mean_token_time_ms"] - lru_entry["mean_token_time_ms"]
                ),
            }
            print(
                f"[lru_vs_heuristic] lru_hit_rate={lru_hit_rate:.3f} "
                f"heuristic_hit_rate={heuristic_hit_rate:.3f} "
                f"lru_mean_ms={lru_entry['mean_token_time_ms']:.1f} "
                f"heuristic_mean_ms={heuristic_entry['mean_token_time_ms']:.1f}"
            )
        else:
            result["lru_vs_heuristic"] = {
                "skipped": True,
                "reason": "no non-zero safe capacity available to compare policies at",
            }

        result["status"] = "complete"
        checkpoint("end")
        write_json()
        print(f"wrote {args.json} status={result['status']}")

    except UnsafeMemoryAbort as exc:
        result["status"] = "aborted_memory_safety"
        result["abort_reason"] = str(exc)
        write_json()
        print(f"ABORTED (memory safety): {exc}")
    except Exception as exc:  # noqa: BLE001 -- always persist partial results
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        write_json()
        raise


if __name__ == "__main__":
    main()
