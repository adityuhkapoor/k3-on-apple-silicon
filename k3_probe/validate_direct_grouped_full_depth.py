#!/usr/bin/env python3
"""Independent full-depth A/B for direct grouped expert ingestion.

Requires a rebuilt warm server exposing the default-off
``direct_grouped_expert_ingestion`` request/response field. Every BOS token
starts after a fresh attention reset. This client never changes production.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

import warm_protocol


DEFAULT_OUTPUT = Path(
    "benchmark_results/experiments/"
    "direct_grouped_full_depth_ab_2026-07-29.json"
)
MODE_KEY = "direct_grouped_expert_ingestion"
GROUPED_STATS_KEYS = (
    "direct_grouped_expert_stats",
    "grouped_expert_batch_stats",
    "grouped_expert_reader_stats",
)


def _call(socket_path: str, request: dict) -> dict:
    response = warm_protocol.send_request(
        request, socket_path=socket_path, timeout=1800
    )
    if not response.get("ok"):
        raise RuntimeError(response.get("error") or f"{request['cmd']} failed")
    return response["result"]


def _grouped_stats(result: dict, *, required: bool) -> dict | None:
    found = [(key, result.get(key)) for key in GROUPED_STATS_KEYS if result.get(key) is not None]
    if len(found) > 1:
        raise RuntimeError(f"ambiguous grouped stats fields: {[key for key, _ in found]}")
    if not found:
        if required:
            raise RuntimeError(
                "candidate response omitted grouped native stats; expected one of "
                f"{GROUPED_STATS_KEYS}"
            )
        return None
    key, value = found[0]
    if not isinstance(value, dict):
        raise RuntimeError(f"{key} must be an object")
    return {"response_key": key, **value}


def _run_mode(socket_path: str, grouped: bool, token_id: int) -> dict:
    _call(socket_path, {"cmd": "reset"})
    result = _call(
        socket_path,
        {
            "cmd": "generate",
            "token_id": token_id,
            "last_layer": 92,
            "top_k": 16,
            "include_routes": True,
            "include_output_digest": True,
            "external_expert_ingestion": True,
            MODE_KEY: grouped,
            "batch_expert_compute": False,
            "prefetch": False,
            "expert_cache": False,
            "profile_router": False,
            "profile_upstream": False,
            "profile_attention": False,
            "profile_routed_experts": False,
            "allocator_cache_policy": "always",
        },
    )
    if result.get("external_expert_ingestion") is not True:
        raise RuntimeError("external ingestion was not engaged")
    if result.get(MODE_KEY) is not grouped:
        raise RuntimeError(
            f"server did not attest {MODE_KEY}={grouped}; "
            f"reported {result.get(MODE_KEY)!r}"
        )
    if result.get("prefetch") is not None or result.get("expert_cache") is not None:
        raise RuntimeError("cache or prefetch unexpectedly engaged")
    if result.get("routed_expert_profiles") is not None:
        raise RuntimeError("routed-expert profiling unexpectedly engaged")
    stats = _grouped_stats(result, required=grouped)
    if grouped:
        if int(stats.get("failed_fills", -1)) != 0:
            raise RuntimeError(f"grouped native fill failure reported: {stats}")
        if int(stats.get("short_reads", -1)) != 0:
            raise RuntimeError(f"grouped native short read reported: {stats}")
    if "peak_memory_gib" not in result:
        raise RuntimeError("generate response omitted peak_memory_gib")
    return result


def _exact(left: dict, right: dict) -> tuple[bool, dict]:
    if "final_hidden_sha256" not in left or "final_hidden_sha256" not in right:
        raise RuntimeError("generate response omitted final_hidden_sha256")
    checks = {
        "logits_sha256": left["logits_sha256"] == right["logits_sha256"],
        "final_hidden_sha256": (
            left["final_hidden_sha256"] == right["final_hidden_sha256"]
        ),
        "routes": left["chosen_experts_by_layer"] == right["chosen_experts_by_layer"],
        "top5": left["top5"] == right["top5"],
        "predicted_token": (
            left["predicted_next_token_id"] == right["predicted_next_token_id"]
        ),
        "final_hidden_l2": left["final_hidden_l2"] == right["final_hidden_l2"],
        "post_norm_hidden_l2": (
            left["final_hidden_l2_post_final_norm"]
            == right["final_hidden_l2_post_final_norm"]
        ),
    }
    return all(checks.values()), checks


def _percentile(values: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def _summary(values: list[float]) -> dict:
    return {
        "samples_ms": values,
        "median_ms": statistics.median(values),
        "p90_ms": _percentile(values, 90),
        "minimum_ms": min(values),
        "mean_ms": statistics.fmean(values),
    }


def _mode_metrics(rows: list[dict], mode: str) -> dict:
    results = [row[mode] for row in rows]
    return {
        "wall": _summary([float(result["wall_time_ms"]) for result in results]),
        "expert_load": _summary(
            [float(result["expert_read_ms_total"]) for result in results]
        ),
        "moe_compute": _summary(
            [
                float(result["stage_ms_totals"]["moe_compute_ms"])
                for result in results
            ]
        ),
        "active_memory_gib": [float(result["active_memory_gib"]) for result in results],
        "peak_memory_gib": [float(result["peak_memory_gib"]) for result in results],
        "grouped_native_stats": [
            _grouped_stats(result, required=(mode == "direct_grouped"))
            for result in results
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", default=warm_protocol.DEFAULT_SOCKET_PATH)
    parser.add_argument("--token-id", type=int, default=163584)
    parser.add_argument("--warmup-pairs", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.pairs < 4:
        parser.error("--pairs must be at least 4")

    warmups = []
    for pair in range(args.warmup_pairs):
        by_mode = {}
        order = (False, True) if pair % 2 == 0 else (True, False)
        for grouped in order:
            name = "direct_grouped" if grouped else "external_scalar"
            by_mode[name] = _run_mode(args.socket, grouped, args.token_id)
        identical, checks = _exact(
            by_mode["external_scalar"], by_mode["direct_grouped"]
        )
        if not identical:
            raise RuntimeError(f"warmup exactness failed: {checks}")
        warmups.append(
            {
                "pair": pair,
                "order": [
                    "direct_grouped" if value else "external_scalar"
                    for value in order
                ],
                "checks": checks,
            }
        )

    rows = []
    for pair in range(args.pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        by_mode = {}
        for grouped in order:
            name = "direct_grouped" if grouped else "external_scalar"
            by_mode[name] = _run_mode(args.socket, grouped, args.token_id)
        identical, checks = _exact(
            by_mode["external_scalar"], by_mode["direct_grouped"]
        )
        rows.append(
            {
                "pair": pair,
                "order": [
                    "direct_grouped" if value else "external_scalar"
                    for value in order
                ],
                "identical": identical,
                "checks": checks,
                **by_mode,
            }
        )
        print(
            f"pair={pair} exact={identical} "
            f"scalar={by_mode['external_scalar']['wall_time_ms']:.3f}ms "
            f"grouped={by_mode['direct_grouped']['wall_time_ms']:.3f}ms"
        )
        if not identical:
            raise RuntimeError(f"measured exactness failed at pair {pair}: {checks}")

    baseline = _mode_metrics(rows, "external_scalar")
    candidate = _mode_metrics(rows, "direct_grouped")
    wall_speedup = baseline["wall"]["median_ms"] / candidate["wall"]["median_ms"]
    all_exact = all(row["identical"] for row in rows)
    decision = (
        "PROMOTE_DEFAULT_OFF"
        if all_exact and wall_speedup >= 1.10
        else "STOP"
    )
    result = {
        "schema": "k3.direct_grouped_full_depth_ab.v1",
        "configuration": {
            "token_id": args.token_id,
            "last_layer": 92,
            "top_k": 16,
            "warmup_pairs": args.warmup_pairs,
            "abba_pairs": args.pairs,
            "attention_reset_before_every_run": True,
            "external_expert_ingestion": True,
            "cache_prefetch_profiles_capture": False,
            "allocator_cache_policy": "always",
        },
        "all_exact": all_exact,
        "warmups": warmups,
        "rows": rows,
        "summary": {
            "external_scalar": baseline,
            "direct_grouped": candidate,
            "wall_speedup": wall_speedup,
            "wall_improvement_percent": (1.0 - 1.0 / wall_speedup) * 100.0,
            "decision_threshold_speedup": 1.10,
        },
        "decision": decision,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
