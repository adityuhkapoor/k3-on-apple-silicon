#!/usr/bin/env python3
"""CLI + importable client for warm_server.py.

Sends one newline-delimited JSON request over the warm server's Unix domain
socket and reads one newline-delimited JSON response (see warm_protocol.py
for the wire format). `call()` is for other scripts to import; `main()` is
the CLI entry point that pretty-prints the response.

See warm_protocol.py's module docstring for why results from different calls
in the same server process are not automatically comparable to each other --
run_index and config_run_count in every response are the signal to watch.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import warm_protocol

BOS_TOKEN_ID = 163584


def call(
    cmd: str,
    socket_path: str = warm_protocol.DEFAULT_SOCKET_PATH,
    timeout: float = warm_protocol.DEFAULT_TIMEOUT_S,
    **params: Any,
) -> dict:
    request = {"cmd": cmd, **params}
    return warm_protocol.send_request(request, socket_path=socket_path, timeout=timeout)


def _build_params(args: argparse.Namespace) -> dict:
    params: dict[str, Any] = {}
    if args.token_id is not None:
        params["token_id"] = args.token_id
    if args.num_tokens is not None:
        params["num_tokens"] = args.num_tokens
    if args.last_layer is not None:
        params["last_layer"] = args.last_layer
    if args.top_k is not None:
        params["top_k"] = args.top_k
    if args.mla_latent:
        params["mla_latent"] = True
    if args.prefetch:
        params["prefetch"] = True
    if args.prefetch_topk is not None:
        params["prefetch_topk"] = args.prefetch_topk
    if args.expert_cache:
        params["expert_cache"] = True
    if args.compact:
        params["include_routes"] = False
    if args.expert_cache_gib is not None:
        params["expert_cache_gib"] = args.expert_cache_gib
    if args.expert_cache_experts_per_layer is not None:
        params["expert_cache_experts_per_layer"] = args.expert_cache_experts_per_layer
    if args.expert_cache_policy is not None:
        params["expert_cache_policy"] = args.expert_cache_policy
    if args.allocator_cache_policy is not None:
        params["allocator_cache_policy"] = args.allocator_cache_policy
    if getattr(args, "direct_grouped_expert_ingestion", False):
        params["direct_grouped_expert_ingestion"] = True
    if args.json:
        try:
            extra = json.loads(args.json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"warm_client: --json is not valid JSON: {exc}")
        if not isinstance(extra, dict):
            raise SystemExit("warm_client: --json must decode to an object")
        params.update(extra)
    return params


def _print_success(cmd: str, response: dict) -> None:
    result = response.get("result") or {}
    print(f"ok: {cmd}")
    print(f"  run_index: {response.get('run_index')}")
    print(f"  config_run_count: {response.get('config_run_count')}")
    if response.get("config_run_count", 0) > 1:
        print(
            "  WARNING: this exact config has run before in this process -- "
            "page-cache warmth may be flattering this timing"
        )
    print(f"  elapsed_ms: {response.get('elapsed_ms')}")

    if cmd == "generate":
        print(f"  wall_time_ms: {result.get('wall_time_ms')}")
        print(f"  final_hidden_l2: {result.get('final_hidden_l2')}")
        top5 = result.get("top5_candidates") or result.get("top5") or []
        print("  top5:")
        for i, cand in enumerate(top5[:5]):
            prob = cand.get("probability")
            text = cand.get("text")
            token_id = cand.get("token_id")
            prob_str = f"{prob:.4f}" if isinstance(prob, (int, float)) else prob
            print(f"    {i+1}. token_id={token_id} prob={prob_str} text={text!r}")
    else:
        print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=warm_protocol.COMMANDS)
    parser.add_argument("--socket", default=warm_protocol.DEFAULT_SOCKET_PATH)
    parser.add_argument("--timeout", type=float, default=warm_protocol.DEFAULT_TIMEOUT_S)
    parser.add_argument("--json", default=None, help="extra request params as a JSON object")
    parser.add_argument("--token-id", type=int, default=None)
    parser.add_argument("--num-tokens", type=int, default=None)
    parser.add_argument("--last-layer", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--mla-latent", action="store_true")
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--prefetch-topk", type=int, default=None)
    parser.add_argument("--expert-cache", action="store_true")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="omit per-layer expert-route lists from the response",
    )
    parser.add_argument("--expert-cache-gib", type=float, default=None)
    parser.add_argument("--expert-cache-experts-per-layer", type=float, default=None)
    parser.add_argument(
        "--expert-cache-policy",
        choices=("lru", "heuristic", "layer_heuristic"),
        default=None,
    )
    parser.add_argument(
        "--allocator-cache-policy",
        choices=("always", "never"),
        default=None,
        help="clear MLX's free-buffer cache after every token (default) or retain it",
    )
    parser.add_argument(
        "--direct-grouped-expert-ingestion",
        action="store_true",
        help="use reusable projection-major native expert buffers (default: off)",
    )
    args = parser.parse_args()

    params = _build_params(args)

    try:
        response = call(args.cmd, socket_path=args.socket, timeout=args.timeout, **params)
    except (OSError, TimeoutError, ConnectionError) as exc:
        print(f"error: could not reach warm server: {exc}", file=sys.stderr)
        raise SystemExit(1)

    if not response.get("ok"):
        print(f"error: {response.get('error')}", file=sys.stderr)
        print(f"  run_index: {response.get('run_index')}", file=sys.stderr)
        print(f"  config_run_count: {response.get('config_run_count')}", file=sys.stderr)
        raise SystemExit(1)

    _print_success(args.cmd, response)


if __name__ == "__main__":
    main()
