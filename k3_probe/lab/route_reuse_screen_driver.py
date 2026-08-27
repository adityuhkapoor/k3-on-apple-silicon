#!/usr/bin/env python3
"""Coordinator driver for the production-connected route-reuse screen.

This is deliberately a preliminary 8-token screen: it proves the real warm
wire and exact output fields before spending a 16/64-token hardware window.
The result is written into the repository so a reboot cannot erase it.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "k3_probe"))
import warm_protocol  # noqa: E402


SOCKET = "/tmp/k3_route_reuse_screen.sock"
RESULT = Path(
    os.environ.get(
        "K3_BENCH_CANDIDATE_RESULT",
        str(ROOT / "benchmark_results/experiments/route_reuse_screen8_clean.json"),
    )
)
BOS = 163584
TOKENS = 8


def request(payload: dict, timeout: float = 900.0) -> dict:
    return warm_protocol.send_request(payload, SOCKET, timeout=timeout)


def wait_for_server(timeout: float = 900.0) -> dict:
    deadline = time.monotonic() + timeout
    last: Exception | None = None
    while time.monotonic() < deadline:
        try:
            response = request({"cmd": "ping"}, timeout=10.0)
            if response.get("ok"):
                return response
            last = RuntimeError(str(response))
        except Exception as exc:  # startup races are expected
            last = exc
        time.sleep(1.0)
    raise TimeoutError(f"warm server did not become ready: {last}")


def arm(route_reuse: bool) -> dict:
    return {
        "cmd": "sequence",
        "start_token_id": BOS,
        "num_tokens": TOKENS,
        "last_layer": 92,
        "top_k": 16,
        "external_expert_ingestion": True,
        "direct_grouped_expert_ingestion": True,
        "persistent_grouped_workers": True,
        "double_buffered_grouped": True,
        "route_reuse_prefetch": route_reuse,
        "include_routes": True,
        "include_output_digest": True,
        "allocator_cache_policy": "always",
    }


def reset() -> None:
    response = request({"cmd": "reset"})
    if not response.get("ok"):
        raise RuntimeError(f"reset failed: {response}")


def digest_steps(steps: list[dict]) -> str:
    canonical = []
    for step in steps:
        canonical.append(
            {
                "token_id_in": step.get("token_id_in"),
                "predicted_next_token_id": step.get("predicted_next_token_id"),
                "logits_sha256": step.get("logits_sha256"),
                "final_hidden_sha256": step.get("final_hidden_sha256"),
                "chosen_experts_by_layer": step.get("chosen_experts_by_layer"),
            }
        )
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def summarize(response: dict) -> dict:
    if not response.get("ok"):
        raise RuntimeError(f"sequence failed: {response}")
    result = response["result"]
    steps = result["steps"]
    return {
        "wall_time_ms_total": float(result["wall_time_ms_total"]),
        "expert_read_ms_total": float(result["expert_read_ms_total"]),
        "steps": steps,
        "chain_digest": digest_steps(steps),
        "tokens": [step["predicted_next_token_id"] for step in steps],
        "route_prefetch": [step.get("route_reuse_prefetch") for step in steps],
    }


def exact_equal(left: dict, right: dict) -> dict:
    fields = ("token_id_in", "predicted_next_token_id", "logits_sha256", "final_hidden_sha256", "chosen_experts_by_layer")
    checks = {
        field: [a.get(field) for a in left["steps"]] == [b.get(field) for b in right["steps"]]
        for field in fields
    }
    checks["chain_digest"] = left["chain_digest"] == right["chain_digest"]
    return checks


def main() -> int:
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "k3_probe/warm_server.py"),
            "--socket",
            SOCKET,
            "--max-resident-gib",
            "62",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "k3_probe")},
        start_new_session=True,
    )
    runs: list[dict] = []
    try:
        ping = wait_for_server()
        # Interleaved ordering; reset makes recurrent state independent between
        # arms while the one warm process and OS page cache remain shared.
        for label, route_reuse in (("A", False), ("B", True), ("B", True), ("A", False)):
            response = request(arm(route_reuse))
            summary = summarize(response)
            summary.update({"arm": label, "route_reuse": route_reuse, "run_index": response.get("run_index")})
            runs.append(summary)
            reset()
        a = [run["wall_time_ms_total"] for run in runs if run["arm"] == "A"]
        b = [run["wall_time_ms_total"] for run in runs if run["arm"] == "B"]
        checks_ab = exact_equal(runs[0], runs[1])
        checks_ba = exact_equal(runs[2], runs[3])
        exact_checks = {"A_then_B": checks_ab, "B_then_A": checks_ba}
        exact = all(checks_ab.values()) and all(checks_ba.values())
        speedup = statistics.median(a) / statistics.median(b)
        result = {
            "schema": "k3.route-reuse-screen.v1",
            "status": "complete",
            "candidate": "route_reuse_page_prefetch",
            "scope": "8-token real warm-server preliminary screen",
            "fallback_used": False,
            "host_gate": {"pageout_allowance": 0, "single_server": True},
            "ping": ping,
            "runs": runs,
            "exact": exact,
            "exact_checks": exact_checks,
            "A_median_ms": statistics.median(a),
            "B_median_ms": statistics.median(b),
            "speedup": speedup,
            "protected_scope": {
                "tokens_logits_hidden_routes": True,
                "kda_mla_roots": "not_exposed_by_sequence_preliminary_screen",
                "fallback": False,
            },
            "decision": (
                "advance_to_16_token_full_gate"
                if exact and speedup >= 1.0
                else "reject_slower"
                if exact
                else "reject_exactness"
            ),
        }
        RESULT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ("status", "exact", "A_median_ms", "B_median_ms", "speedup", "decision")}, sort_keys=True))
        return 0 if exact else 2
    finally:
        try:
            request({"cmd": "shutdown"}, timeout=20.0)
        except Exception:
            pass
        try:
            os.killpg(server.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        server.wait(timeout=30)


if __name__ == "__main__":
    raise SystemExit(main())
