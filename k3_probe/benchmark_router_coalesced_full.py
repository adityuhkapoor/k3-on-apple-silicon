#!/usr/bin/env python3
"""Paired real-state A/B for layer-major router-score coalescing."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from benchmark_perfect_draft import _baseline, _exact, _summary
from perfect_draft import verify_layer_major_exact
from warm_handlers import WarmContext


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--token-ids", required=True)
    parser.add_argument("--last-layer", type=int, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("--pairs must be at least 2")
    token_ids = [int(value) for value in args.token_ids.split(",")]
    ctx = WarmContext(args.cache)

    reference, _ = _baseline(ctx, token_ids, args.last_layer)
    samples = {"sequential": [], "coalesced": []}
    checks = []
    for pair in range(args.pairs):
        order = (
            ("sequential", "coalesced")
            if pair % 2 == 0
            else ("coalesced", "sequential")
        )
        for mode in order:
            ctx.reset()
            result = verify_layer_major_exact(
                ctx,
                token_ids,
                last_layer=args.last_layer,
                coalesced_router_scoring=(mode == "coalesced"),
            )
            step_checks, state_checks, exact = _exact(
                reference, result["steps"], result
            )
            checks.append(
                {
                    "pair": pair,
                    "mode": mode,
                    "exact": exact,
                    "steps": step_checks,
                    "states": state_checks,
                }
            )
            if not exact:
                raise RuntimeError(f"{mode} pair={pair} failed exactness")
            samples[mode].append(result["wall_time_ms"])

    summaries = {mode: _summary(values) for mode, values in samples.items()}
    speedup = (
        summaries["sequential"]["median_ms"]
        / summaries["coalesced"]["median_ms"]
    )
    result = {
        "schema": "k3.router_coalesced_full_ab.v1",
        "scope": "paired layer-major real KDA/MLA state; identical arithmetic",
        "token_ids": token_ids,
        "last_layer": args.last_layer,
        "pairs": args.pairs,
        "checks": checks,
        "sequential": summaries["sequential"],
        "coalesced": summaries["coalesced"],
        "median_speedup": speedup,
        "decision": "advance" if speedup >= 1.10 else "reject",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "all_exact": all(row["exact"] for row in checks),
                "median_speedup": speedup,
                "decision": result["decision"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
