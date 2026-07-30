#!/usr/bin/env python3
"""Measure where a full-depth K3 token generation's 72-80 seconds actually go.

Two modes, both reusing the existing benchmark code paths rather than
reimplementing model numerics:

`--mode profile` (default): runs ONE full 93-layer forward pass for a single
token via `benchmark_token_window.run_window` (embedding -> dense Layer 0 ->
MoE Layers 1-92), then an exit path that is functionally identical to
`generate_token.apply_exit_path` but with its single combined weight-load
timer split in two, so the LM head's disk read (~2.3 GB) is reported
separately from the tiny final-norm / attention-residual weights. Every
per-layer timing field this script sums (`nonexpert_load_ms`,
`expert_load_ms`, `attention_ms`, `router_ms`, `moe_compute_ms`,
`weight_load_ms`, `quantize_ms`, `dense_mlp_ms`) already exists, unmodified,
in `run_layer0`'s and `run_layer`'s returned records -- this script only
aggregates them into the eight requested categories and fills in the one gap
(LM-head vs. other exit-path weights) with a thin instrumented copy of
`apply_exit_path`. Verifies the run reproduces the recorded top-5 tokens for
BOS 163584 from benchmark_results/first_token_full_depth_2026-07-27.json.

`--mode residency`: a controlled residency experiment over a CONTIGUOUS
layer subset (default layers 0-20). Monkeypatches the `load_bf16` /
`load_attention` names inside `benchmark_token_window` and
`benchmark_multilayer` with a caching wrapper -- same functions, same
returned arrays, just memoized by (shard path, tensor name) so a second call
for the same tensor returns the identical, already-realized mx.array instead
of re-reading it from disk. Routed-expert loading (`load_packed_expert`) is
deliberately left unpatched, so expert bytes are re-read from disk on every
pass, matching the real per-token routing cost that residency of
NON-expert weights does not remove. Runs the identical single-token,
zero-history forward pass twice (cold pass populates the cache, warm pass
should hit it), and reports first-vs-second wall time for the subset plus
the specific drop in weight-load time. Extrapolates to all 93 layers,
clearly labelled as extrapolation. Aborts cleanly, writing partial results,
if `mx.get_active_memory()` approaches the 60 GiB safety cap.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import benchmark_multilayer
import benchmark_token_window
from benchmark_moe import load_bf16 as _uncached_load_bf16
from benchmark_multilayer import CACHE, run_layer
from benchmark_token_window import (
    BOS_TOKEN_ID,
    EMBEDDING_SHARD,
    load_embedding,
    run_layer0,
    run_window,
)
from generate_token import (
    FINAL_NORM_NAME,
    LM_HEAD_NAME,
    OUTPUT_RES_NORM_NAME,
    OUTPUT_RES_PROJ_NAME,
    TOTAL_LAYERS,
    TOP_N,
    max_available_layer,
    top_candidates,
)
from k3_tokenizer import load_tokenizer
from kda import apply_attention_residual, rms_norm
from safetensor_reader import SafeTensorShard


GIB = 2**30
RESIDENCY_MEMORY_CAP_BYTES = 60 * GIB
RESIDENCY_ABORT_THRESHOLD_BYTES = 55 * GIB  # abort with margin below the 60 GiB cap
RECORDED_BASELINE_JSON = Path(
    "benchmark_results/first_token_full_depth_2026-07-27.json"
)


# ---------------------------------------------------------------------------
# Mode "profile": one instrumented full-depth run, categorized breakdown.
# ---------------------------------------------------------------------------


def instrumented_exit_path(hidden: mx.array, block_residual: mx.array, cache: Path):
    """Functionally identical to generate_token.apply_exit_path, with its one
    weight_load_ms timer split into "small non-expert weights" (final norm +
    output attention-residual norm/proj) vs. "LM head" (the ~2.3 GB
    lm_head.weight read), so LM head disk time can be its own category. Same
    load_bf16 / apply_attention_residual / rms_norm / mx.matmul calls, same
    order, same dtypes -- no numeric change from apply_exit_path.
    """
    shard = SafeTensorShard(cache / EMBEDDING_SHARD)

    nonexpert_started = time.perf_counter()
    final_norm = load_bf16(shard, FINAL_NORM_NAME)
    output_res_norm = load_bf16(shard, OUTPUT_RES_NORM_NAME)
    output_res_proj = load_bf16(shard, OUTPUT_RES_PROJ_NAME)
    nonexpert_weight_load_ms = (time.perf_counter() - nonexpert_started) * 1000

    lm_head_started = time.perf_counter()
    lm_head = load_bf16(shard, LM_HEAD_NAME)
    lm_head_load_ms = (time.perf_counter() - lm_head_started) * 1000

    mix_started = time.perf_counter()
    mixed = hidden
    if block_residual.shape[0]:
        mixed = apply_attention_residual(
            hidden, block_residual, output_res_proj, output_res_norm
        )
    normed = rms_norm(mixed, final_norm)
    mx.eval(normed)
    mix_ms = (time.perf_counter() - mix_started) * 1000

    project_started = time.perf_counter()
    logits = mx.matmul(lm_head.astype(mx.float32), normed.astype(mx.float32))
    mx.eval(logits)
    project_ms = (time.perf_counter() - project_started) * 1000

    logits_np = np.asarray(logits)
    return logits, {
        "final_norm_name": FINAL_NORM_NAME,
        "lm_head_name": LM_HEAD_NAME,
        "lm_head_shape": list(lm_head.shape),
        "nonexpert_weight_load_ms": nonexpert_weight_load_ms,
        "lm_head_load_ms": lm_head_load_ms,
        "attention_residual_fold_and_norm_ms": mix_ms,
        "lm_head_project_ms": project_ms,
        "block_residual_entries_folded_in": int(block_residual.shape[0]),
        "final_hidden_l2": float(np.linalg.norm(np.asarray(normed))),
        "logits_length": int(logits_np.shape[0]),
        "logits_finite": bool(np.isfinite(logits_np).all()),
    }


def load_bf16(shard, name):
    """Module-local name so residency mode's monkeypatch of
    benchmark_token_window.load_bf16 / benchmark_multilayer.load_bf16 has no
    bearing on this function -- the exit path always reads cold, matching the
    fact that generate_token.py never caches the LM head either."""
    return _uncached_load_bf16(shard, name)


def run_profile(args: argparse.Namespace) -> dict:
    cache = args.cache
    available = max_available_layer(cache)
    if available < TOTAL_LAYERS - 1:
        raise SystemExit(
            f"only layers 0-{available} are locally complete; full-depth "
            f"profiling needs all {TOTAL_LAYERS} layers"
        )

    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()

    started = time.perf_counter()
    window = run_window(
        args.token_id,
        cache,
        TOTAL_LAYERS - 1,
        quantize_mode="off",
        top_k=args.top_k,
    )
    logits, exit_info = instrumented_exit_path(
        window["hidden"], window["block_residual"], cache
    )
    tokenizer = load_tokenizer(cache)
    candidates = top_candidates(logits, tokenizer, TOP_N)
    wall_time_ms = (time.perf_counter() - started) * 1000
    metal_active_mib = mx.get_active_memory() / 2**20
    metal_peak_mib = mx.get_peak_memory() / 2**20
    mx.clear_cache()

    records = window["records"]
    layer0 = records[0]
    later_layers = records[1:]

    nonexpert_read_ms = (
        window["embedding_load_ms"]
        + layer0["weight_load_ms"]
        + sum(r["nonexpert_load_ms"] for r in later_layers)
        + exit_info["nonexpert_weight_load_ms"]
    )
    quantize_ms = layer0["quantize_ms"] + 0.0  # run_layer never quantizes
    expert_read_ms = sum(r["expert_load_ms"] for r in later_layers)
    attention_ms = layer0["attention_ms"] + sum(
        r["attention_ms"] for r in later_layers
    )
    router_ms = sum(r["router_ms"] for r in later_layers)  # layer 0 is dense, no router
    expert_compute_ms = layer0["dense_mlp_ms"] + sum(
        r["moe_compute_ms"] for r in later_layers
    )
    lm_head_ms = exit_info["lm_head_load_ms"] + exit_info["lm_head_project_ms"]

    accounted_ms = (
        nonexpert_read_ms
        + quantize_ms
        + expert_read_ms
        + attention_ms
        + router_ms
        + expert_compute_ms
        + lm_head_ms
    )
    other_ms = wall_time_ms - accounted_ms

    categories = {
        "a_nonexpert_weight_read_disk_ms": nonexpert_read_ms,
        "b_convert_quantize_ms": quantize_ms,
        "c_routed_expert_read_disk_ms": expert_read_ms,
        "d_attention_compute_ms": attention_ms,
        "e_router_compute_ms": router_ms,
        "f_expert_compute_ms": expert_compute_ms,
        "g_lm_head_ms": lm_head_ms,
        "h_everything_else_ms": other_ms,
    }
    percentages = {
        key.replace("_ms", "_pct"): (value / wall_time_ms * 100.0)
        for key, value in categories.items()
    }

    recorded_match = compare_to_recorded_baseline(candidates)

    result = {
        "note": (
            "Single instrumented full 93-layer forward pass for one token, "
            "reusing benchmark_token_window.run_window (embedding, dense "
            "Layer 0, MoE Layers 1-92, unmodified) plus a timing-split copy "
            "of generate_token.apply_exit_path (identical numerics, LM-head "
            "read timed separately from the small final-norm/residual "
            "weights)."
        ),
        "token_id_in": args.token_id,
        "layers_executed": TOTAL_LAYERS,
        "top_k": args.top_k,
        "wall_time_ms": wall_time_ms,
        "category_definitions": {
            "a": "reading non-expert weights from disk (embedding row, "
            "Layer 0 dense weights, per-layer attention+gate+norm+shared-"
            "expert weights, final norm / output-residual weights)",
            "b": "converting/quantizing non-expert weights (quantize_mode="
            "off in this run, so this is the true, measured zero -- no "
            "quantization occurs anywhere in the current cold path)",
            "c": "reading routed expert bytes (packed w1/w2/w3) from disk",
            "d": "attention compute (KDA recurrent step or MLA step)",
            "e": "router compute (gate matmul + top-16 selection)",
            "f": "expert compute: routed-expert matmuls + shared-expert "
            "matmuls for layers 1-92, plus Layer 0's dense MLP compute "
            "(Layer 0 has no router/experts -- it is the one dense FFN "
            "layer, bucketed here as the closest analogue to routed-"
            "expert compute)",
            "g": "LM head: reading lm_head.weight (~2.3 GB) from disk plus "
            "the vocab-projection matmul",
            "h": "everything else: wall_time_ms minus categories a-g -- "
            "tokenizer loading, top-candidate softmax, the tiny final "
            "attention-residual fold-in, and per-layer mx.clear_cache() / "
            "Python-loop overhead not captured by an inner timer",
        },
        "categories_ms": categories,
        "categories_pct": percentages,
        "accounted_ms": accounted_ms,
        "dominant_category": max(categories, key=categories.get),
        "top_candidates": candidates,
        "recorded_baseline_comparison": recorded_match,
        "metal_memory_mib": {"active": metal_active_mib, "peak": metal_peak_mib},
        "per_layer_records": records,
        "exit_path": exit_info,
    }
    return result


def compare_to_recorded_baseline(candidates: list[dict]) -> dict:
    if not RECORDED_BASELINE_JSON.exists():
        return {"compared": False, "reason": f"{RECORDED_BASELINE_JSON} not found"}
    recorded = json.loads(RECORDED_BASELINE_JSON.read_text())
    recorded_top5 = [c["token_id"] for c in recorded["top_candidates"][:5]]
    new_top5 = [c["token_id"] for c in candidates[:5]]
    recorded_logit_by_id = {c["token_id"]: c["logit"] for c in recorded["top_candidates"]}
    max_abs_logit_diff = 0.0
    for candidate in candidates:
        if candidate["token_id"] in recorded_logit_by_id:
            diff = abs(candidate["logit"] - recorded_logit_by_id[candidate["token_id"]])
            max_abs_logit_diff = max(max_abs_logit_diff, diff)
    return {
        "compared": True,
        "recorded_file": str(RECORDED_BASELINE_JSON),
        "recorded_top5_token_ids": recorded_top5,
        "new_top5_token_ids": new_top5,
        "top5_token_ids_match": recorded_top5 == new_top5,
        "max_abs_logit_diff_over_shared_top10": max_abs_logit_diff,
    }


# ---------------------------------------------------------------------------
# Mode "residency": cache non-expert weights across two identical passes.
# ---------------------------------------------------------------------------

_bf16_cache: dict[tuple[str, str], mx.array] = {}
_attention_cache: dict[tuple[str, str], tuple] = {}
_cache_stats = {"bf16_hits": 0, "bf16_misses": 0, "attention_hits": 0, "attention_misses": 0}


def install_caching_patches() -> None:
    """Monkeypatch the `load_bf16` / `load_attention` names bound inside
    benchmark_token_window and benchmark_multilayer with memoizing wrappers.
    Each wrapper calls straight through to the real, untouched function on a
    cache miss and returns the exact same mx.array object on a hit -- so a
    warm-pass result is not merely numerically equal, it is the identical
    object, which is the strongest possible guarantee that residency changes
    nothing about the computation. `load_packed_expert` (routed experts) is
    intentionally never patched: expert bytes stay cold on both passes.
    """
    real_bf16_by_module = {
        benchmark_token_window: benchmark_token_window.load_bf16,
        benchmark_multilayer: benchmark_multilayer.load_bf16,
    }
    real_attention_by_module = {
        benchmark_token_window: benchmark_token_window.load_attention,
        benchmark_multilayer: benchmark_multilayer.load_attention,
    }

    def make_cached_bf16(real):
        def cached(shard, name):
            key = (str(shard.path), name)
            hit = _bf16_cache.get(key)
            if hit is not None:
                _cache_stats["bf16_hits"] += 1
                return hit
            _cache_stats["bf16_misses"] += 1
            value = real(shard, name)
            _bf16_cache[key] = value
            return value

        return cached

    def make_cached_attention(real):
        def cached(shard, layer_prefix):
            key = (str(shard.path), layer_prefix)
            hit = _attention_cache.get(key)
            if hit is not None:
                _cache_stats["attention_hits"] += 1
                return hit
            _cache_stats["attention_misses"] += 1
            value = real(shard, layer_prefix)
            _attention_cache[key] = value
            return value

        return cached

    for module, real in real_bf16_by_module.items():
        module.load_bf16 = make_cached_bf16(real)
    for module, real in real_attention_by_module.items():
        module.load_attention = make_cached_attention(real)


def run_window_monitored(
    token_id: int,
    cache: Path,
    last_layer: int,
    top_k: int,
    memory_cap_bytes: int,
    label: str,
) -> dict:
    """Same layer-loop body as benchmark_token_window.run_window (calls the
    identical, unmodified run_layer0 / run_layer functions in the identical
    order), inlined here only so each layer boundary can check
    mx.get_active_memory() and abort cleanly before the residency
    experiment's cache could approach the safety cap. No model numerics are
    reimplemented -- this is the same orchestration run_window performs.
    """
    embedding_started = time.perf_counter()
    hidden = load_embedding(cache, token_id)
    embedding_load_ms = (time.perf_counter() - embedding_started) * 1000
    hidden, block_residual, _, layer0 = run_layer0(hidden, cache)
    records = [layer0]

    active = mx.get_active_memory()
    if active > memory_cap_bytes:
        print(
            f"ABORT [{label}]: active memory {active / GIB:.2f} GiB exceeds "
            f"the {memory_cap_bytes / GIB:.0f} GiB cap after layer 0"
        )
        return {
            "aborted": True,
            "abort_layer": 0,
            "active_memory_at_abort_gib": active / GIB,
            "records": records,
            "embedding_load_ms": embedding_load_ms,
        }

    for layer in range(1, last_layer + 1):
        hidden, block_residual, _, record = run_layer(
            layer, hidden, block_residual, cache, top_k=top_k
        )
        records.append(record)
        active = mx.get_active_memory()
        if active > memory_cap_bytes:
            print(
                f"ABORT [{label}]: active memory {active / GIB:.2f} GiB "
                f"exceeds the {memory_cap_bytes / GIB:.0f} GiB cap after "
                f"layer {layer}"
            )
            return {
                "aborted": True,
                "abort_layer": layer,
                "active_memory_at_abort_gib": active / GIB,
                "records": records,
                "embedding_load_ms": embedding_load_ms,
            }
        mx.clear_cache()

    return {
        "aborted": False,
        "records": records,
        "embedding_load_ms": embedding_load_ms,
        "hidden": hidden,
        "block_residual": block_residual,
    }


def summarize_pass(window: dict) -> dict:
    records = window["records"]
    layer0 = records[0]
    later_layers = records[1:]
    nonexpert_ms = layer0["weight_load_ms"] + sum(
        r["nonexpert_load_ms"] for r in later_layers
    )
    expert_read_ms = sum(r["expert_load_ms"] for r in later_layers)
    attention_ms = layer0["attention_ms"] + sum(
        r["attention_ms"] for r in later_layers
    )
    router_ms = sum(r["router_ms"] for r in later_layers)
    compute_ms = layer0["dense_mlp_ms"] + sum(
        r["moe_compute_ms"] for r in later_layers
    )
    return {
        "aborted": window["aborted"],
        "layers_completed": len(records),
        "embedding_load_ms": window["embedding_load_ms"],
        "nonexpert_weight_read_ms": nonexpert_ms,
        "expert_byte_read_ms": expert_read_ms,
        "attention_compute_ms": attention_ms,
        "router_compute_ms": router_ms,
        "expert_dense_compute_ms": compute_ms,
    }


def run_residency(args: argparse.Namespace) -> dict:
    cache = args.cache
    last_layer = args.last_layer
    first_layer = args.first_layer
    if first_layer != 0:
        raise SystemExit(
            "residency mode currently only supports first_layer=0 (Layer 0 "
            "is dense and always the entry point of run_layer0)"
        )
    num_layers = last_layer + 1

    install_caching_patches()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()

    result: dict = {
        "note": (
            f"Residency experiment over layers 0-{last_layer} "
            f"({num_layers} of {TOTAL_LAYERS} total layers). The SAME BOS "
            "token is run through the SAME layer window twice in one "
            "process. Between the two passes, load_bf16/load_attention "
            "(non-expert weights) are memoized; load_packed_expert (routed "
            "experts) is left untouched and re-reads from disk both times, "
            "matching the fact that a real deployment would still pay "
            "per-token expert-read cost even with non-expert weights "
            "resident."
        ),
        "token_id_in": args.token_id,
        "first_layer": first_layer,
        "last_layer": last_layer,
        "num_layers": num_layers,
        "memory_cap_gib": RESIDENCY_MEMORY_CAP_BYTES / GIB,
    }

    cold_started = time.perf_counter()
    cold_window = run_window_monitored(
        args.token_id,
        cache,
        last_layer,
        args.top_k,
        RESIDENCY_ABORT_THRESHOLD_BYTES,
        "cold pass (populating cache)",
    )
    cold_wall_ms = (time.perf_counter() - cold_started) * 1000
    cold_active_gib = mx.get_active_memory() / GIB
    result["cold_pass"] = {
        "wall_time_ms": cold_wall_ms,
        "active_memory_gib_after": cold_active_gib,
        **summarize_pass(cold_window),
    }
    result["cache_stats_after_cold_pass"] = dict(_cache_stats)

    if cold_window["aborted"]:
        result["aborted_before_warm_pass"] = True
        return result

    warm_started = time.perf_counter()
    warm_window = run_window_monitored(
        args.token_id,
        cache,
        last_layer,
        args.top_k,
        RESIDENCY_ABORT_THRESHOLD_BYTES,
        "warm pass (cache hits expected)",
    )
    warm_wall_ms = (time.perf_counter() - warm_started) * 1000
    warm_active_gib = mx.get_active_memory() / GIB
    warm_peak_gib = mx.get_peak_memory() / GIB
    result["warm_pass"] = {
        "wall_time_ms": warm_wall_ms,
        "active_memory_gib_after": warm_active_gib,
        **summarize_pass(warm_window),
    }
    result["cache_stats_after_warm_pass"] = dict(_cache_stats)
    result["peak_memory_gib_both_passes"] = warm_peak_gib

    # Verify residency changed nothing about the numbers, only the timing.
    cold_records, warm_records = cold_window["records"], warm_window["records"]
    output_l2_matches = [
        abs(c["output_l2"] - w["output_l2"]) < 1e-3
        for c, w in zip(cold_records, warm_records)
    ]
    result["numerical_consistency"] = {
        "layers_compared": len(output_l2_matches),
        "all_output_l2_match": all(output_l2_matches),
        "cold_final_output_l2": cold_records[-1]["output_l2"],
        "warm_final_output_l2": warm_records[-1]["output_l2"],
    }

    delta_ms = cold_wall_ms - warm_wall_ms
    delta_nonexpert_ms = (
        result["cold_pass"]["nonexpert_weight_read_ms"]
        - result["warm_pass"]["nonexpert_weight_read_ms"]
    )
    result["measured_delta"] = {
        "first_pass_minus_second_pass_wall_ms": delta_ms,
        "first_pass_minus_second_pass_wall_pct": delta_ms / cold_wall_ms * 100.0,
        "nonexpert_weight_read_drop_ms": delta_nonexpert_ms,
    }

    # Extrapolation to all 93 layers, clearly labelled as such.
    avg_nonexpert_cold_per_layer_ms = (
        result["cold_pass"]["nonexpert_weight_read_ms"] / num_layers
    )
    avg_nonexpert_warm_per_layer_ms = (
        result["warm_pass"]["nonexpert_weight_read_ms"] / num_layers
    )
    result["extrapolation_to_93_layers"] = {
        "method": "linear scaling of this subset's per-layer average "
        "non-expert-read time to all 93 layers -- an extrapolation, not a "
        "measurement of the full model",
        "avg_nonexpert_read_ms_per_layer_cold": avg_nonexpert_cold_per_layer_ms,
        "avg_nonexpert_read_ms_per_layer_warm": avg_nonexpert_warm_per_layer_ms,
        "extrapolated_full_93_layer_nonexpert_read_cold_ms": (
            avg_nonexpert_cold_per_layer_ms * TOTAL_LAYERS
        ),
        "extrapolated_full_93_layer_nonexpert_read_warm_ms": (
            avg_nonexpert_warm_per_layer_ms * TOTAL_LAYERS
        ),
        "extrapolated_full_93_layer_recoverable_ms": (
            (avg_nonexpert_cold_per_layer_ms - avg_nonexpert_warm_per_layer_ms)
            * TOTAL_LAYERS
        ),
    }
    return result


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("profile", "residency"), default="profile")
    parser.add_argument("--token-id", type=int, default=BOS_TOKEN_ID)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--first-layer", type=int, default=0)
    parser.add_argument("--last-layer", type=int, default=20)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    args.json.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {"mode": args.mode, "status": "started"}
    try:
        if args.mode == "profile":
            result = run_profile(args)
            result["mode"] = "profile"
            result["status"] = "complete"
        else:
            result = run_residency(args)
            result["mode"] = "residency"
            result["status"] = (
                "aborted" if result.get("aborted_before_warm_pass") else "complete"
            )
    except Exception as exc:  # noqa: BLE001 -- always persist partial results
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
        raise
    finally:
        if result.get("status") != "failed":
            args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")

    print(f"wrote {args.json} (status={result.get('status')})")


if __name__ == "__main__":
    main()
