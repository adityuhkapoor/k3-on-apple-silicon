"""Run one exact warm-server autoregressive session for the coordinator.

This driver deliberately reports the server response as evidence rather than
publishing a promotion decision.  The coordinator owns the end-to-end clock;
the client round-trip timer is retained only as a diagnostic cross-check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# warm_client uses the historical top-level module layout when invoked from
# ``PYTHONPATH=k3_probe``.  Make the driver work both as a module and as a file.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from warm_client import call  # noqa: E402


BOS_TOKEN_ID = 163584


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--num-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--reset-before", action="store_true")
    parser.add_argument("--fuse-kda-qkv", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=Path(os.environ.get("K3_BENCH_CANDIDATE_RESULT", "hot_session.json")))
    args = parser.parse_args()
    if args.num_tokens <= 0:
        parser.error("--num-tokens must be positive")

    reset_response = None
    if args.reset_before:
        reset_response = call("reset", socket_path=args.socket, timeout=args.timeout)
        if reset_response.get("ok") is not True:
            raise RuntimeError(f"warm reset failed: {reset_response}")

    request = {
        "start_token_id": BOS_TOKEN_ID,
        "num_tokens": args.num_tokens,
        "last_layer": 91,
        "top_k": 16,
        "mla_latent": False,
        "prefetch": False,
        "include_routes": True,
        "include_output_digest": True,
        "external_expert_ingestion": True,
        "direct_grouped_expert_ingestion": True,
        "allocator_cache_policy": "always",
        "fuse_kda_qkv": bool(args.fuse_kda_qkv),
    }
    started = time.monotonic()
    response = call("sequence", socket_path=args.socket, timeout=args.timeout, **request)
    client_elapsed = time.monotonic() - started
    if response.get("ok") is not True:
        raise RuntimeError(f"warm sequence failed: {response}")
    result = response.get("result")
    if not isinstance(result, dict) or int(result.get("num_tokens", -1)) != args.num_tokens:
        raise RuntimeError(f"warm sequence returned malformed result: {response}")
    steps = result.get("steps")
    if not isinstance(steps, list) or len(steps) != args.num_tokens:
        raise RuntimeError("warm sequence did not return every step")

    token_ids = [int(step["predicted_next_token_id"]) for step in steps]
    logits = [step.get("logits_sha256") for step in steps]
    hidden = [step.get("final_hidden_sha256") for step in steps]
    routes = [step.get("chosen_experts_by_layer") for step in steps]
    if any(not isinstance(value, str) or len(value) != 64 for value in logits + hidden):
        raise RuntimeError("sequence omitted exact output digests")
    if any(not isinstance(value, dict) for value in routes):
        raise RuntimeError("sequence omitted ordered route payloads")

    evidence = {
        "schema": "k3.warm_sequence_session.v1",
        "ok": True,
        "session_complete": True,
        "num_tokens": args.num_tokens,
        "request": {"cmd": "sequence", **request},
        "reset_before": reset_response is not None,
        "reset_response": reset_response,
        "response": response,
        # Diagnostic only: this is intentionally not used for the headline.
        "client_round_trip_seconds": client_elapsed,
        "token_ids_out": token_ids,
        "logits_sha256": logits,
        "final_hidden_sha256": hidden,
        "routes_sha256": _digest(routes),
        "token_chain_sha256": _digest(token_ids),
    }
    _write(args.output, evidence)
    print(json.dumps({
        "output": str(args.output),
        "num_tokens": args.num_tokens,
        "client_round_trip_seconds": client_elapsed,
        "server_wall_time_ms_total": result.get("wall_time_ms_total"),
        "token_chain_sha256": evidence["token_chain_sha256"],
        "routes_sha256": evidence["routes_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
