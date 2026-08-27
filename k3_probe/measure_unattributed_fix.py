#!/usr/bin/env python3
"""Measure the shard-cache fix's effect on the steady-state token's
z_unattributed_ms bucket, before vs after, in ONE process session.

BACKGROUND: token_breakdown_7s_2026-07-28.json (profile_steady_state.py)
measured 682.00ms (10.9%) of the steady-state token's 6266.45ms wall time as
"z_unattributed_ms" -- time inside the wall clock that no category timer
covers. Root cause found: `benchmark_multilayer.run_layer`, `benchmark_
token_window.run_layer0`/`load_embedding`, and `generate_token.
apply_exit_path` each called `SafeTensorShard(path)` fresh on every call --
once per layer per token -- and SafeTensorShard.__init__ opens the file and
JSON-parses its header (~5,400 tensor entries for a typical MoE-layer shard:
~256 experts x several tensors each). That parse costs ~5.3ms EVEN FULLY
OS-page-cache warm (pure CPU-bound JSON-parse + TensorInfo/dict-construction
cost, confirmed by repeatedly constructing the same shard in a loop) --
92 MoE layers x ~5.3ms = ~488ms, all of it spent BEFORE each function's own
`load_started = time.perf_counter()` timer starts, so none of it was ever
attributed to any category. The fix: safetensor_reader.get_shard(path)
memoizes SafeTensorShard by path so each of the ~96 shard files is opened
and parsed at most once per process (see safetensor_reader.py's module
docstring above get_shard for the full rationale). This changes only WHEN
the header is parsed -- reads still go through read_raw/read_raw_region at
identical offsets -- so it has no numerical effect.

METHOD (one process, so OS-page-cache and resident-weight-cache warmth are
identical for the before/after comparison):
  1. Token 1 (BOS) cold pass with the REAL (fixed) code: populates the
     resident weight cache AND the real shard cache. Not a timed metric.
  2. token_s = token 1's predicted top-1 token (a genuine autoregressive
     continuation, same choice profile_steady_state.py makes).
  3. Pass BEFORE: monkeypatch benchmark_multilayer.get_shard / benchmark_
     token_window.get_shard / generate_token.get_shard to bypass the cache
     (construct a fresh SafeTensorShard every call, reproducing the
     ORIGINAL pre-fix behavior exactly) and run token_s through the full
     93-layer + exit path once, uninstrumented. This does NOT touch the
     real _SHARD_CACHE, so it doesn't spoil the after-pass measurement.
  4. Restore the real (memoized) get_shard and run token_s again,
     uninstrumented -- this is the AFTER number, on equal OS-page-cache
     footing with BEFORE (both ran after token 1's cold pass touched every
     shard's bytes already).
  5. Run one INSTRUMENTED pass (profile_steady_state.run_full_pass_
     instrumented, which now also goes through the fixed get_shard) to get
     the updated categorized breakdown / z_unattributed_ms for the AFTER
     state.
  6. Numerical check: final_hidden_l2 and top-5 token ids must be identical
     across BEFORE, AFTER-uninstrumented, and AFTER-instrumented, and must
     match the previously recorded reference values.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx

import benchmark_multilayer
import benchmark_token_window
import generate_token
import profile_steady_state
import resident_weights
import safetensor_reader
from generate_token import BOS_TOKEN_ID, TOP_N, TOTAL_LAYERS, max_available_layer, top_candidates
from k3_tokenizer import load_tokenizer
from resident_weights import (
    DEFAULT_BITS,
    DEFAULT_GROUP_SIZE,
    DEFAULT_MAX_RESIDENT_GIB,
    ResidentMemoryError,
    ResidentWeightCache,
    install_residency_patches,
)
from safetensor_reader import SafeTensorShard


GIB = 2**30
CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"

REFERENCE_FINAL_HIDDEN_L2 = 95.74699401855469
REFERENCE_STEADY_STATE_TOP5 = [16, 15, 17, 18, 19]
REFERENCE_BOS_TOP5 = [220, 25, 12, 378, 382]


def _uncached_get_shard(path):
    """Reproduces the pre-fix behaviour exactly: a brand-new SafeTensorShard
    (fresh open + header parse) on every call, bypassing safetensor_reader's
    process-wide cache entirely (does not read or write _SHARD_CACHE)."""
    return SafeTensorShard(path)


def install_uncached_shard_patch():
    benchmark_multilayer.get_shard = _uncached_get_shard
    benchmark_token_window.get_shard = _uncached_get_shard
    generate_token.get_shard = _uncached_get_shard


def install_cached_shard_patch():
    benchmark_multilayer.get_shard = safetensor_reader.get_shard
    benchmark_token_window.get_shard = safetensor_reader.get_shard
    generate_token.get_shard = safetensor_reader.get_shard


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--first-token-id", type=int, default=BOS_TOKEN_ID)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-resident-gib", type=float, default=DEFAULT_MAX_RESIDENT_GIB)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    args.json.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {"status": "started"}

    try:
        available = max_available_layer(args.cache)
        if available < TOTAL_LAYERS - 1:
            raise SystemExit(
                f"only layers 0-{available} are locally complete; needs all "
                f"{TOTAL_LAYERS} layers"
            )

        mx.set_default_device(mx.gpu)
        mx.clear_cache()
        mx.reset_peak_memory()

        resident_cache = ResidentWeightCache(
            group_size=DEFAULT_GROUP_SIZE,
            bits=DEFAULT_BITS,
            max_resident_bytes=int(args.max_resident_gib * GIB),
        )
        install_residency_patches(resident_cache)
        tokenizer = load_tokenizer(args.cache)

        result["note"] = __doc__
        result["max_resident_gib_ceiling"] = args.max_resident_gib

        print("=== token 1 (cold, fixed code: populates resident + shard caches) ===")
        window1 = resident_weights.run_full_pass(args.first_token_id, args.cache, args.top_k)
        candidates1 = top_candidates(window1["logits"], tokenizer, TOP_N)
        token_s = candidates1[0]["token_id"]
        top5_bos = [c["token_id"] for c in candidates1[:5]]
        result["token1_cold"] = {
            "token_id": args.first_token_id,
            "wall_time_ms": window1["wall_time_ms"],
            "predicted_next_token_id": token_s,
            "top5_token_ids": top5_bos,
            "matches_reference_top5": top5_bos == REFERENCE_BOS_TOP5,
        }
        print(f"token1 wall_time_ms={window1['wall_time_ms']:.1f} token_s={token_s}")
        mx.clear_cache()

        # --- Naive first-touch/second-touch comparison (position-confounded:
        # pass_before is token_s's FIRST touch, pass_after is its SECOND --
        # some of the delta is genuine cold-vs-warm expert-read improvement,
        # not just the shard-cache fix). Kept for transparency, but the
        # controlled comparison below (both passes at the SAME, plateaued
        # touch-position) is the trustworthy number. ---
        print(f"=== pass BEFORE: token_s={token_s}, uncached SafeTensorShard (pre-fix behavior, FIRST touch) ===")
        install_uncached_shard_patch()
        pass_before = resident_weights.run_full_pass(token_s, args.cache, args.top_k)
        candidates_before = top_candidates(pass_before["logits"], tokenizer, TOP_N)
        print(f"pass_before wall_time_ms={pass_before['wall_time_ms']:.1f}")
        mx.clear_cache()

        print(f"=== pass AFTER: token_s={token_s}, cached get_shard (post-fix behavior, SECOND touch) ===")
        install_cached_shard_patch()
        pass_after = resident_weights.run_full_pass(token_s, args.cache, args.top_k)
        candidates_after = top_candidates(pass_after["logits"], tokenizer, TOP_N)
        print(f"pass_after wall_time_ms={pass_after['wall_time_ms']:.1f}")
        mx.clear_cache()

        # --- Warm-up token_s further so its routed-expert SSD reads plateau
        # (page-cache warm), so the CONTROLLED comparison below isolates
        # just the shard-cache fix, not residual cold-read improvement. ---
        print("=== warm-up passes (cached, plateau token_s's expert-read warmth) ===")
        for i in range(2):
            warm = resident_weights.run_full_pass(token_s, args.cache, args.top_k)
            print(f"warmup[{i}] wall_time_ms={warm['wall_time_ms']:.1f}")
            mx.clear_cache()

        # --- Controlled comparison: cached / uncached / cached again, all at
        # the SAME (plateaued) touch-position, so the delta is attributable
        # to the shard-cache fix alone. ---
        print("=== controlled comparison at plateaued warmth: cached_1 ===")
        install_cached_shard_patch()
        ctrl_cached_1 = resident_weights.run_full_pass(token_s, args.cache, args.top_k)
        print(f"ctrl_cached_1 wall_time_ms={ctrl_cached_1['wall_time_ms']:.1f}")
        mx.clear_cache()

        print("=== controlled comparison at plateaued warmth: uncached ===")
        install_uncached_shard_patch()
        ctrl_uncached = resident_weights.run_full_pass(token_s, args.cache, args.top_k)
        print(f"ctrl_uncached wall_time_ms={ctrl_uncached['wall_time_ms']:.1f}")
        mx.clear_cache()

        print("=== controlled comparison at plateaued warmth: cached_2 ===")
        install_cached_shard_patch()
        ctrl_cached_2 = resident_weights.run_full_pass(token_s, args.cache, args.top_k)
        print(f"ctrl_cached_2 wall_time_ms={ctrl_cached_2['wall_time_ms']:.1f}")
        mx.clear_cache()

        ctrl_cached_avg_ms = (ctrl_cached_1["wall_time_ms"] + ctrl_cached_2["wall_time_ms"]) / 2.0
        result["controlled_plateaued_comparison"] = {
            "note": (
                "All three passes run AFTER 2 warm-up passes so token_s's "
                "routed-expert SSD reads have plateaued (page-cache warm) "
                "and no longer improve pass-over-pass; the only thing "
                "toggled between these three passes is whether get_shard() "
                "is memoized. This isolates the shard-cache fix's true "
                "contribution from touch-order/cold-read-warmup effects, "
                "unlike the naive pass_before/pass_after comparison above."
            ),
            "cached_1_wall_ms": ctrl_cached_1["wall_time_ms"],
            "uncached_wall_ms": ctrl_uncached["wall_time_ms"],
            "cached_2_wall_ms": ctrl_cached_2["wall_time_ms"],
            "cached_avg_wall_ms": ctrl_cached_avg_ms,
            "delta_ms": ctrl_uncached["wall_time_ms"] - ctrl_cached_avg_ms,
            "delta_pct_of_uncached": (
                (ctrl_uncached["wall_time_ms"] - ctrl_cached_avg_ms)
                / ctrl_uncached["wall_time_ms"]
                * 100.0
            ),
        }

        print(f"=== pass AFTER (instrumented categorized breakdown, cached) ===")
        install_cached_shard_patch()
        pass_after_instrumented = profile_steady_state.run_full_pass_instrumented(
            token_s, args.cache, args.top_k
        )
        candidates_after_instrumented = top_candidates(
            pass_after_instrumented["logits"], tokenizer, TOP_N
        )
        print(f"pass_after_instrumented wall_time_ms={pass_after_instrumented['wall_time_ms']:.1f}")

        def top5(cands):
            return [c["token_id"] for c in cands[:5]]

        candidates_ctrl_cached_1 = top_candidates(ctrl_cached_1["logits"], tokenizer, TOP_N)
        candidates_ctrl_uncached = top_candidates(ctrl_uncached["logits"], tokenizer, TOP_N)
        candidates_ctrl_cached_2 = top_candidates(ctrl_cached_2["logits"], tokenizer, TOP_N)

        hidden_l2_before = pass_before["records"][-1]["output_l2"]
        hidden_l2_after = pass_after["records"][-1]["output_l2"]
        hidden_l2_after_instr = pass_after_instrumented["records"][-1]["output_l2"]
        hidden_l2_ctrl_cached_1 = ctrl_cached_1["records"][-1]["output_l2"]
        hidden_l2_ctrl_uncached = ctrl_uncached["records"][-1]["output_l2"]
        hidden_l2_ctrl_cached_2 = ctrl_cached_2["records"][-1]["output_l2"]

        all_hidden_l2 = [
            hidden_l2_before,
            hidden_l2_after,
            hidden_l2_after_instr,
            hidden_l2_ctrl_cached_1,
            hidden_l2_ctrl_uncached,
            hidden_l2_ctrl_cached_2,
        ]
        all_top5 = [
            top5(candidates_before),
            top5(candidates_after),
            top5(candidates_after_instrumented),
            top5(candidates_ctrl_cached_1),
            top5(candidates_ctrl_uncached),
            top5(candidates_ctrl_cached_2),
        ]

        result["numerical_consistency"] = {
            "top5_before": top5(candidates_before),
            "top5_after": top5(candidates_after),
            "top5_after_instrumented": top5(candidates_after_instrumented),
            "top5_ctrl_cached_1": top5(candidates_ctrl_cached_1),
            "top5_ctrl_uncached": top5(candidates_ctrl_uncached),
            "top5_ctrl_cached_2": top5(candidates_ctrl_cached_2),
            "all_six_passes_top5_match": all(t == all_top5[0] for t in all_top5),
            "final_hidden_l2_before": hidden_l2_before,
            "final_hidden_l2_after": hidden_l2_after,
            "final_hidden_l2_after_instrumented": hidden_l2_after_instr,
            "final_hidden_l2_ctrl_cached_1": hidden_l2_ctrl_cached_1,
            "final_hidden_l2_ctrl_uncached": hidden_l2_ctrl_uncached,
            "final_hidden_l2_ctrl_cached_2": hidden_l2_ctrl_cached_2,
            "all_six_passes_hidden_l2_match": all(h == all_hidden_l2[0] for h in all_hidden_l2),
            "matches_recorded_reference_final_hidden_l2": (
                all(h == REFERENCE_FINAL_HIDDEN_L2 for h in all_hidden_l2)
            ),
            "matches_recorded_reference_top5": (
                all(t == REFERENCE_STEADY_STATE_TOP5 for t in all_top5)
            ),
        }

        breakdown_after = profile_steady_state.summarize_categories(pass_after_instrumented)

        speedup = (
            pass_before["wall_time_ms"] / pass_after["wall_time_ms"]
            if pass_after["wall_time_ms"]
            else None
        )
        result["steady_state_token_id"] = token_s
        result["same_session_before_after"] = {
            "pass_before_uncached_shard_wall_ms": pass_before["wall_time_ms"],
            "pass_after_cached_shard_wall_ms": pass_after["wall_time_ms"],
            "pass_after_instrumented_wall_ms": pass_after_instrumented["wall_time_ms"],
            "delta_ms": pass_before["wall_time_ms"] - pass_after["wall_time_ms"],
            "delta_pct_of_before": (
                (pass_before["wall_time_ms"] - pass_after["wall_time_ms"])
                / pass_before["wall_time_ms"]
                * 100.0
            ),
            "speedup_before_over_after": speedup,
        }
        result["steady_state_categorized_breakdown_after_fix"] = breakdown_after

        result["metal_memory_mib_final"] = {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        }
        result["status"] = "complete"

    except ResidentMemoryError as exc:
        result["status"] = "aborted_memory_ceiling"
        result["error"] = str(exc)
        args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
        print(f"ABORTED (memory ceiling): {exc}")
        return
    except Exception as exc:  # noqa: BLE001 -- always persist partial results
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
        raise
    finally:
        if result.get("status") not in ("failed", "aborted_memory_ceiling"):
            args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")

    print(f"wrote {args.json} (status={result.get('status')})")


if __name__ == "__main__":
    main()
