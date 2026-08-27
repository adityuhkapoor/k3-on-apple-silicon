#!/usr/bin/env python3
"""Offline analysis of exact previous-token route reuse.

This does not alter inference.  It asks how many of token ``t``'s selected
experts would already be available if token ``t-1``'s exact route set were
prefetched.  It is a cheap feasibility gate for a lossless prefetch candidate:
prefetching changes only timing, while the current token's router remains the
sole authority.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def analyze(routes: list[dict[str, list[int]]]) -> dict:
    if len(routes) < 2:
        raise ValueError("at least two consecutive route records are required")
    per_layer: dict[str, list[float]] = {}
    all_values: list[float] = []
    for previous, current in zip(routes, routes[1:]):
        if set(previous) != set(current):
            raise ValueError("consecutive route records cover different layers")
        for layer in current:
            old = set(int(v) for v in previous[layer])
            new = set(int(v) for v in current[layer])
            if len(old) != 16 or len(new) != 16:
                raise ValueError("route reuse analysis requires top-16 routes")
            value = len(old & new) / 16.0
            per_layer.setdefault(layer, []).append(value)
            all_values.append(value)
    return {
        "transitions": len(routes) - 1,
        "layers": len(per_layer),
        "mean_recall": statistics.fmean(all_values),
        "median_recall": statistics.median(all_values),
        "p10_recall": sorted(all_values)[max(0, int(len(all_values) * 0.10) - 1)],
        "p90_recall": sorted(all_values)[min(len(all_values) - 1, int(len(all_values) * 0.90))],
        "full_set_recall_fraction": sum(v == 1.0 for v in all_values) / len(all_values),
        "per_layer_mean": {
            layer: statistics.fmean(values)
            for layer, values in sorted(per_layer.items(), key=lambda item: int(item[0]))
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("routes", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    document = json.loads(args.routes.read_text())
    arm = document["arms"][0]
    result = analyze(arm["routes"])
    result["source"] = str(args.routes)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
