#!/usr/bin/env python3
"""Measure exact same-layer expert reuse across adjacent token windows."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.width < 1:
        parser.error("--width must be positive")

    trace = json.loads(args.trace.read_text())
    tokens = trace["tokens"]
    if len(tokens) < args.width:
        raise RuntimeError("trace is shorter than the requested window")

    windows = []
    reductions = []
    for start in range(0, len(tokens) - args.width + 1, args.width):
        window = tokens[start : start + args.width]
        layers = {}
        for token in window:
            for record in token["layers"]:
                layers.setdefault(int(record["layer"]), []).append(
                    tuple(int(expert) for expert in record["chosen_experts"])
                )

        layer_rows = []
        for layer, routes in sorted(layers.items()):
            if len(routes) != args.width:
                raise RuntimeError(
                    f"window {start}: layer {layer} has {len(routes)} routes"
                )
            references = sum(len(route) for route in routes)
            unique = len({expert for route in routes for expert in route})
            reduction = 1.0 - unique / references
            reductions.append(reduction)
            layer_rows.append(
                {
                    "layer": layer,
                    "references": references,
                    "unique_experts": unique,
                    "fill_reduction": reduction,
                }
            )
        windows.append(
            {
                "start_step": int(window[0]["step"]),
                "end_step": int(window[-1]["step"]),
                "mean_fill_reduction": statistics.fmean(
                    row["fill_reduction"] for row in layer_rows
                ),
                "layers": layer_rows,
            }
        )

    result = {
        "schema": "k3.expert_union_trace_analysis.v1",
        "source_trace": str(args.trace),
        "window_width": args.width,
        "windows": len(windows),
        "layers_per_window": len(windows[0]["layers"]),
        "aggregate": {
            "mean_unique_experts_per_layer": statistics.fmean(
                row["unique_experts"]
                for window in windows
                for row in window["layers"]
            ),
            "mean_fill_reduction": statistics.fmean(reductions),
            "minimum_window_mean_fill_reduction": min(
                window["mean_fill_reduction"] for window in windows
            ),
            "maximum_window_mean_fill_reduction": max(
                window["mean_fill_reduction"] for window in windows
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
