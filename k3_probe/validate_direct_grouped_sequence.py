#!/usr/bin/env python3
"""Prepared 3-token recurrent A/B for direct grouped expert ingestion.

Each scalar or grouped sequence begins from reset attention state. The
validator compares the generated token chain and every step's exact hashes,
routes and top-five output. It is not invoked automatically.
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
    "direct_grouped_sequence3_ab_2026-07-29.json"
)
MODE_KEY = "direct_grouped_expert_ingestion"


def _call(socket_path: str, request: dict) -> dict:
    response = warm_protocol.send_request(
        request, socket_path=socket_path, timeout=1800
    )
    if not response.get("ok"):
        raise RuntimeError(response.get("error") or f"{request['cmd']} failed")
    return response["result"]


def _run_sequence(socket_path: str, grouped: bool, token_id: int) -> dict:
    _call(socket_path, {"cmd": "reset"})
    result = _call(
        socket_path,
        {
            "cmd": "sequence",
            "start_token_id": token_id,
            "num_tokens": 3,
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
    if len(result.get("steps", ())) != 3:
        raise RuntimeError("sequence response did not contain exactly three steps")
    for index, step in enumerate(result["steps"]):
        if step.get(MODE_KEY) is not grouped:
            raise RuntimeError(f"step {index} did not attest {MODE_KEY}={grouped}")
        if step.get("external_expert_ingestion") is not True:
            raise RuntimeError(f"step {index} did not engage external ingestion")
        if step.get("prefetch") is not None or step.get("expert_cache") is not None:
            raise RuntimeError(f"step {index} unexpectedly used cache/prefetch")
        if step.get("routed_expert_profiles") is not None:
            raise RuntimeError(f"step {index} unexpectedly used profiling")
        for required in (
            "logits_sha256",
            "final_hidden_sha256",
            "chosen_experts_by_layer",
            "top5",
        ):
            if step.get(required) is None:
                raise RuntimeError(f"step {index} omitted {required}")
        stats = step.get("grouped_expert_batch_stats")
        if grouped:
            if not isinstance(stats, dict):
                raise RuntimeError(f"step {index} omitted grouped stats")
            if stats.get("failed_fills") != 0 or stats.get("short_reads") != 0:
                raise RuntimeError(f"step {index} reported grouped fill errors")
    return result


def _exact(left: dict, right: dict) -> tuple[bool, dict]:
    checks = {
        "text": left["text"] == right["text"],
        "token_chain": [
            step["token_id_in"] for step in left["steps"]
        ] == [step["token_id_in"] for step in right["steps"]],
        "predicted_chain": [
            step["predicted_next_token_id"] for step in left["steps"]
        ] == [step["predicted_next_token_id"] for step in right["steps"]],
        "per_step_logits": [
            step["logits_sha256"] for step in left["steps"]
        ] == [step["logits_sha256"] for step in right["steps"]],
        "per_step_hidden": [
            step["final_hidden_sha256"] for step in left["steps"]
        ] == [step["final_hidden_sha256"] for step in right["steps"]],
        "per_step_routes": [
            step["chosen_experts_by_layer"] for step in left["steps"]
        ] == [step["chosen_experts_by_layer"] for step in right["steps"]],
        "per_step_top5": [
            step["top5"] for step in left["steps"]
        ] == [step["top5"] for step in right["steps"]],
        "per_step_hidden_norms": [
            (
                step["final_hidden_l2"],
                step["final_hidden_l2_post_final_norm"],
            )
            for step in left["steps"]
        ] == [
            (
                step["final_hidden_l2"],
                step["final_hidden_l2_post_final_norm"],
            )
            for step in right["steps"]
        ],
    }
    return all(checks.values()), checks


def _summary(values: list[float]) -> dict:
    return {
        "samples_ms": values,
        "median_ms": statistics.median(values),
        "p90_ms": float(np.percentile(np.asarray(values), 90)),
        "minimum_ms": min(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", default=warm_protocol.DEFAULT_SOCKET_PATH)
    parser.add_argument("--token-id", type=int, default=163584)
    parser.add_argument("--warmup-pairs", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("--pairs must be at least 2")

    warmups = []
    for pair in range(args.warmup_pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        by_mode = {}
        for grouped_mode in order:
            name = "direct_grouped" if grouped_mode else "external_scalar"
            by_mode[name] = _run_sequence(
                args.socket, grouped_mode, args.token_id
            )
        identical, checks = _exact(
            by_mode["external_scalar"], by_mode["direct_grouped"]
        )
        if not identical:
            raise RuntimeError(f"warmup sequence exactness failed: {checks}")
        warmups.append(
            {
                "pair": pair,
                "order": [
                    "direct_grouped" if value else "external_scalar"
                    for value in order
                ],
                "identical": identical,
                "checks": checks,
            }
        )

    rows = []
    for pair in range(args.pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        by_mode = {}
        for grouped in order:
            name = "direct_grouped" if grouped else "external_scalar"
            by_mode[name] = _run_sequence(args.socket, grouped, args.token_id)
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
        if not identical:
            raise RuntimeError(f"sequence exactness failed at pair {pair}: {checks}")
        print(
            f"pair={pair} exact={identical} "
            f"scalar={by_mode['external_scalar']['wall_time_ms_total']:.3f}ms "
            f"grouped={by_mode['direct_grouped']['wall_time_ms_total']:.3f}ms"
        )

    scalar = _summary(
        [row["external_scalar"]["wall_time_ms_total"] for row in rows]
    )
    grouped = _summary(
        [row["direct_grouped"]["wall_time_ms_total"] for row in rows]
    )
    speedup = scalar["median_ms"] / grouped["median_ms"]
    result = {
        "schema": "k3.direct_grouped_sequence3_ab.v1",
        "configuration": {
            "start_token_id": args.token_id,
            "num_tokens": 3,
            "warmup_pairs": args.warmup_pairs,
            "pairs": args.pairs,
            "attention_reset_before_every_sequence": True,
            "external_expert_ingestion": True,
            "cache_prefetch_profiles_capture": False,
        },
        "all_exact": all(row["identical"] for row in rows),
        "warmups": warmups,
        "rows": rows,
        "summary": {
            "external_scalar": scalar,
            "direct_grouped": grouped,
            "wall_speedup": speedup,
            "wall_improvement_percent": (1.0 - 1.0 / speedup) * 100.0,
        },
        "decision": (
            "PASS" if all(row["identical"] for row in rows) and speedup >= 1.10
            else "STOP"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
