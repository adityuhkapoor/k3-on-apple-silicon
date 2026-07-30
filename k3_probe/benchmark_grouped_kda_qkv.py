#!/usr/bin/env python3
"""Interleaved A/B microbenchmark: grouped/fused KDA Q/K/V projection versus
the three independent production quantized_linear calls.

No grouped/fused KDA Q/K/V API exists in kda.py yet (see
test_grouped_kda_qkv.py's module docstring for the discovery list this file
shares). Optimization priority #1 in
benchmark_results/KDA_MLA_BOTTLENECK_ANALYSIS_2026-07-28.md calls for
"KDA Q/K/V projection launch fusion or batching" but explicitly does not
claim it will be faster in production once real MLX scheduling/fusion is
back in play -- the diagnostic 82.8% figure there is a barrier-profile
ranking, inflated by the same per-stage mx.eval barriers that make relative
ranking useful and absolute numbers misleading (see that report's own
"Measurement caveat"). This benchmark measures; it does not assume batching
wins, and reports whichever mode is faster without preferring one.

Every timed sample separates three phases so a construction-only regression
(e.g. an accidentally eager implementation) is visible on its own, not
hidden inside a combined number:

  - construction_ms: time to build the lazy MLX graph for q/k/v (no eval).
  - eval_ms: time for the following mx.eval to materialize results.
  - total_ms: construction_ms + eval_ms.

Pair order alternates baseline/grouped and grouped/baseline across
iterations to reduce temporal-order and cache-warmth bias, the same
convention used by benchmark_external_expert_ingestion.py and
validate_external_expert_ingestion_full_depth.py. Every pair's outputs are
compared for exact equality; a single mismatch marks the whole run failed.

Skips cleanly (prints a message, exits 0, writes no JSON) when no grouped/
fused API is discoverable on the kda module -- this file activates for real
the moment one exists, with no changes needed here beyond keeping
_CANDIDATE_ATTR_NAMES in sync with test_grouped_kda_qkv.py.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import kda
from quantized_linear import linear as _quantized_linear

HEADS = kda.HEADS
HEAD_DIM = kda.HEAD_DIM
PROJECTION = kda.PROJECTION

QUANTIZE_GROUP_SIZE = 64
QUANTIZE_BITS = 8
QUANTIZE_MODE = "affine"
DEFAULT_HIDDEN_SIZE = 7168  # real K3 hidden size

# Kept identical to test_grouped_kda_qkv.py's list on purpose -- update both
# together if a real implementation lands under a different name.
_CANDIDATE_ATTR_NAMES = (
    "grouped_kda_qkv",
    "fused_kda_qkv",
    "grouped_qkv_projection",
    "kda_qkv_grouped",
    "batched_kda_qkv",
    "grouped_qkv",
)


def discover_grouped_qkv():
    for name in _CANDIDATE_ATTR_NAMES:
        candidate = getattr(kda, name, None)
        if callable(candidate):
            return name, candidate
    return None, None


def _invoke_grouped(fn, hidden, weights):
    attempts = (
        lambda: fn(hidden, weights),
        lambda: fn(hidden, weights["q_proj"], weights["k_proj"], weights["v_proj"]),
        lambda: fn(
            hidden,
            q_weight=weights["q_proj"],
            k_weight=weights["k_proj"],
            v_weight=weights["v_proj"],
        ),
    )
    last_error = None
    for attempt in attempts:
        try:
            result = attempt()
            break
        except TypeError as exc:
            last_error = exc
            continue
    else:
        raise AssertionError(
            "grouped/fused KDA Q/K/V API exists but none of the tried call "
            f"conventions matched its signature (last TypeError: {last_error})."
        )
    if isinstance(result, dict):
        return result["q"], result["k"], result["v"]
    q, k, v = result
    return q, k, v


def _dense(rng, rows, cols, dtype=mx.float16, scale=0.02):
    return mx.array(
        (rng.standard_normal((rows, cols)).astype(np.float32) * scale), dtype=dtype
    )


def _maybe_quantize(weight, quantize):
    if not quantize:
        mx.eval(weight)
        return weight
    quantized, scales, biases = mx.quantize(
        weight, group_size=QUANTIZE_GROUP_SIZE, bits=QUANTIZE_BITS, mode=QUANTIZE_MODE
    )
    mx.eval(quantized, scales, biases)
    return (quantized, scales, biases, QUANTIZE_BITS, QUANTIZE_GROUP_SIZE, QUANTIZE_MODE)


def make_qkv_weights(rng, hidden_size: int, quantize: bool) -> dict:
    return {
        "q_proj": _maybe_quantize(_dense(rng, PROJECTION, hidden_size), quantize),
        "k_proj": _maybe_quantize(_dense(rng, PROJECTION, hidden_size), quantize),
        "v_proj": _maybe_quantize(_dense(rng, PROJECTION, hidden_size), quantize),
    }


def _reference_qkv_construct(hidden, weights):
    q = _quantized_linear(hidden, weights["q_proj"])
    k = _quantized_linear(hidden, weights["k_proj"])
    v = _quantized_linear(hidden, weights["v_proj"])
    return q, k, v


def _time_construct_and_eval(build_fn) -> tuple[tuple, float, float]:
    started = time.perf_counter_ns()
    outputs = build_fn()
    construction_ms = (time.perf_counter_ns() - started) / 1e6

    started = time.perf_counter_ns()
    mx.eval(*outputs)
    eval_ms = (time.perf_counter_ns() - started) / 1e6
    return outputs, construction_ms, eval_ms


def _run_one(mode: str, hidden, weights, grouped_fn) -> tuple[dict, list[np.ndarray]]:
    if mode == "grouped":
        build_fn = lambda: _invoke_grouped(grouped_fn, hidden, weights)
    else:
        build_fn = lambda: _reference_qkv_construct(hidden, weights)

    outputs, construction_ms, eval_ms = _time_construct_and_eval(build_fn)
    values = [np.asarray(output) for output in outputs]
    row = {
        "mode": mode,
        "construction_ms": construction_ms,
        "eval_ms": eval_ms,
        "total_ms": construction_ms + eval_ms,
        "active_gib": mx.get_active_memory() / 2**30,
    }
    del outputs
    gc.collect()
    mx.clear_cache()
    return row, values


def _aggregate(rows: list[dict], key: str) -> dict:
    values = [float(row[key]) for row in rows]
    return {
        "median_ms": statistics.median(values),
        "mean_ms": statistics.fmean(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples_ms": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--quantize", action="store_true", help="use resident-style affine 8-bit quantized weight tuples instead of dense arrays")
    parser.add_argument("--warmup-pairs", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    name, grouped_fn = discover_grouped_qkv()
    if grouped_fn is None:
        print(
            "grouped/fused KDA Q/K/V API not found on the kda module "
            f"(tried: {', '.join(_CANDIDATE_ATTR_NAMES)}); nothing to "
            "benchmark yet. This script activates automatically once one "
            "is added."
        )
        return
    print(f"using kda.{name} as the grouped/fused implementation")

    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(args.seed)
    weights = make_qkv_weights(rng, args.hidden_size, args.quantize)

    total_pairs = args.warmup_pairs + args.iterations
    rows: list[dict] = []
    all_identical = True
    for pair in range(total_pairs):
        order = ("baseline", "grouped") if pair % 2 == 0 else ("grouped", "baseline")
        hidden = mx.array(
            rng.standard_normal(args.hidden_size).astype(np.float32), dtype=mx.float16
        )
        mx.eval(hidden)

        pair_rows = {}
        outputs = {}
        for mode in order:
            row, values = _run_one(mode, hidden, weights, grouped_fn)
            pair_rows[mode] = row
            outputs[mode] = values

        identical = all(
            np.array_equal(left, right)
            for left, right in zip(outputs["baseline"], outputs["grouped"])
        )
        all_identical = all_identical and identical
        pair_row = {
            "pair": pair,
            "order": list(order),
            "baseline": pair_rows["baseline"],
            "grouped": pair_rows["grouped"],
            "identical": identical,
        }
        if pair >= args.warmup_pairs:
            rows.append(pair_row)
        print(
            f"pair={pair} order={order} "
            f"baseline_total_ms={pair_rows['baseline']['total_ms']:.4f} "
            f"grouped_total_ms={pair_rows['grouped']['total_ms']:.4f} "
            f"identical={identical}",
            flush=True,
        )

    baseline_rows = [row["baseline"] for row in rows]
    grouped_rows = [row["grouped"] for row in rows]
    document = {
        "status": "complete" if all_identical else "failed_not_identical",
        "note": (
            "This benchmark measures; it does not assume grouping/fusing is "
            "faster. See this file's module docstring for why the KDA "
            "bottleneck report's 82.8% diagnostic figure is a barrier-"
            "profile ranking, not a production latency claim."
        ),
        "configuration": {
            "grouped_api_name": name,
            "hidden_size": args.hidden_size,
            "quantized_weights": args.quantize,
            "warmup_pairs": args.warmup_pairs,
            "iterations": args.iterations,
            "interleaved": True,
        },
        "all_identical": all_identical,
        "rows": rows,
        "baseline": {
            key: _aggregate(baseline_rows, key)
            for key in ("construction_ms", "eval_ms", "total_ms")
        },
        "grouped": {
            key: _aggregate(grouped_rows, key)
            for key in ("construction_ms", "eval_ms", "total_ms")
        },
    }
    document["total_ms_ratio_baseline_over_grouped"] = (
        document["baseline"]["total_ms"]["median_ms"]
        / document["grouped"]["total_ms"]["median_ms"]
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps({k: v for k, v in document.items() if k != "rows"}, indent=2))
    if not all_identical:
        raise SystemExit("grouped KDA Q/K/V output was not bit-identical to the baseline")


if __name__ == "__main__":
    main()
