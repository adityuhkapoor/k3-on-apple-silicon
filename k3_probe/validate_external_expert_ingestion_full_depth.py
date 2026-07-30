#!/usr/bin/env python3
"""Interleaved, lossless full-depth A/B for external expert ingestion.

Requires an already-running warm_server built with the native extension on
PYTHONPATH. Every timed token starts from reset attention state. Pair order
alternates A/B then B/A to reduce page-cache and temporal-order bias.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import warm_protocol


DEFAULT_OUTPUT = Path(
    "benchmark_results/external_expert_ingestion_full_depth_2026-07-28.json"
)


def _call(socket_path: str, request: dict) -> dict:
    response = warm_protocol.send_request(request, socket_path=socket_path)
    if not response.get("ok"):
        raise RuntimeError(response.get("error") or f"{request['cmd']} failed")
    return response["result"]


def _run_mode(socket_path: str, external: bool, token_id: int) -> dict:
    _call(socket_path, {"cmd": "reset"})
    return _call(
        socket_path,
        {
            "cmd": "generate",
            "token_id": token_id,
            "last_layer": 92,
            "top_k": 16,
            "include_routes": True,
            "include_output_digest": True,
            "external_expert_ingestion": external,
        },
    )


def _lossless(left: dict, right: dict) -> bool:
    return (
        left["logits_sha256"] == right["logits_sha256"]
        and left["chosen_experts_by_layer"] == right["chosen_experts_by_layer"]
        and left["predicted_next_token_id"] == right["predicted_next_token_id"]
        and left["final_hidden_l2"] == right["final_hidden_l2"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", default=warm_protocol.DEFAULT_SOCKET_PATH)
    parser.add_argument("--token-id", type=int, default=163584)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = []
    for pair in range(args.pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        by_mode = {}
        for external in order:
            name = "external" if external else "production"
            by_mode[name] = _run_mode(args.socket, external, args.token_id)
        identical = _lossless(by_mode["production"], by_mode["external"])
        rows.append(
            {
                "pair": pair,
                "order": ["external" if value else "production" for value in order],
                "identical": identical,
                "production": by_mode["production"],
                "external": by_mode["external"],
            }
        )
        print(
            f"pair={pair} identical={identical} "
            f"production={by_mode['production']['wall_time_ms']:.3f}ms "
            f"external={by_mode['external']['wall_time_ms']:.3f}ms"
        )

    production_ms = [row["production"]["wall_time_ms"] for row in rows]
    external_ms = [row["external"]["wall_time_ms"] for row in rows]
    production_read_ms = [
        row["production"]["expert_read_ms_total"] for row in rows
    ]
    external_read_ms = [row["external"]["expert_read_ms_total"] for row in rows]
    summary = {
        "production_wall_ms_median": statistics.median(production_ms),
        "external_wall_ms_median": statistics.median(external_ms),
        "wall_speedup": (
            statistics.median(production_ms) / statistics.median(external_ms)
        ),
        "production_expert_read_ms_median": statistics.median(
            production_read_ms
        ),
        "external_expert_read_ms_median": statistics.median(external_read_ms),
        "expert_read_speedup": (
            statistics.median(production_read_ms)
            / statistics.median(external_read_ms)
        ),
    }
    result = {
        "status": "complete" if all(row["identical"] for row in rows) else "failed",
        "configuration": {
            "token_id": args.token_id,
            "pairs": args.pairs,
            "last_layer": 92,
            "top_k": 16,
            "interleaved": True,
            "attention_reset_before_every_run": True,
        },
        "all_identical": all(row["identical"] for row in rows),
        "summary": summary,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not result["all_identical"]:
        raise SystemExit("lossless gate failed")


if __name__ == "__main__":
    main()
