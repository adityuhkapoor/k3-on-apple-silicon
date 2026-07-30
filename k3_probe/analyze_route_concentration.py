#!/usr/bin/env python3
"""Quantify how concentrated K3's real-token router weight is across the
top-16 experts it selects per MoE layer.

Loads a benchmark_token_window.py run recorded at --top-k 16 (so every
layer's `route_weights` field holds the full, untruncated router weight for
all 16 selected experts, sorted descending -- see benchmark_multilayer.
run_layer) and reports, per layer and averaged across layers 1-9:

  * the sorted route weights themselves
  * what fraction of the total route weight the top N experts carry, for
    N in (2, 4, 6, 8, 12, 14, 15) -- 14/15 expose the tail: how much weight
    sits in the single lowest-weighted expert (16 - top15) and the two
    lowest (16 - top14)
  * the entropy of the 16-way weight distribution, normalized against a
    uniform 16-way distribution (1.0 = perfectly flat, lower = more
    concentrated)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


DEFAULT_INPUT = Path("benchmark_results/bos_layers0-9_topk16_2026-07-27.json")
DEFAULT_OUTPUT = Path("benchmark_results/route_concentration_2026-07-27.json")
TOP_N_FRACTIONS = (2, 4, 6, 8, 12, 14, 15)


def normalized_entropy(weights: list[float]) -> float:
    total = sum(weights)
    if total <= 0:
        return 0.0
    probs = [w / total for w in weights]
    entropy = -sum(p * math.log(p) for p in probs if p > 0)
    max_entropy = math.log(len(weights))
    return entropy / max_entropy if max_entropy > 0 else 0.0


def top_n_fraction(sorted_weights: list[float], n: int) -> float:
    total = sum(sorted_weights)
    if total <= 0:
        return 0.0
    return sum(sorted_weights[:n]) / total


def analyze_layer(record: dict) -> dict | None:
    weights = record.get("route_weights")
    if weights is None:
        return None
    # route_weights is already sorted descending by benchmark_multilayer.
    # run_layer, but sort defensively in case an older/foreign run is given.
    sorted_weights = sorted((float(w) for w in weights), reverse=True)
    n = len(sorted_weights)
    return {
        "layer": record["layer"],
        "top_k_recorded": record.get("top_k"),
        "route_weights_sorted": sorted_weights,
        "sum_route_weights": sum(sorted_weights),
        "top_n_fraction": {
            str(k): top_n_fraction(sorted_weights, k)
            for k in TOP_N_FRACTIONS
            if k <= n
        },
        "bottom_1_fraction": (
            1.0 - top_n_fraction(sorted_weights, n - 1) if n >= 1 else None
        ),
        "bottom_2_fraction": (
            1.0 - top_n_fraction(sorted_weights, n - 2) if n >= 2 else None
        ),
        "normalized_entropy": normalized_entropy(sorted_weights),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--first-layer",
        type=int,
        default=1,
        help="first MoE layer to include in the layers-1-9 average (default 1, "
        "Layer 0 is dense and carries no route_weights so it is always excluded)",
    )
    parser.add_argument("--last-layer", type=int, default=9)
    parser.add_argument("--json", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    run = json.loads(args.input.read_text())
    per_layer = []
    for record in run.get("layers", []):
        analysis = analyze_layer(record)
        if analysis is not None:
            per_layer.append(analysis)

    moe_layers = [
        entry
        for entry in per_layer
        if args.first_layer <= entry["layer"] <= args.last_layer
    ]
    if not moe_layers:
        raise SystemExit(
            f"no layers with route_weights found in {args.input} in range "
            f"[{args.first_layer}, {args.last_layer}] -- was this run recorded "
            "with the route-weight-reporting benchmark_multilayer.run_layer?"
        )

    n_weights = len(moe_layers[0]["route_weights_sorted"])
    averaged_sorted_weights = [
        sum(entry["route_weights_sorted"][i] for entry in moe_layers) / len(moe_layers)
        for i in range(n_weights)
    ]
    averaged_fraction = {
        str(k): sum(entry["top_n_fraction"][str(k)] for entry in moe_layers)
        / len(moe_layers)
        for k in TOP_N_FRACTIONS
        if k <= n_weights
    }
    averaged_bottom_1 = sum(entry["bottom_1_fraction"] for entry in moe_layers) / len(
        moe_layers
    )
    averaged_bottom_2 = sum(entry["bottom_2_fraction"] for entry in moe_layers) / len(
        moe_layers
    )
    averaged_entropy = sum(entry["normalized_entropy"] for entry in moe_layers) / len(
        moe_layers
    )

    result = {
        "source_run": str(args.input),
        "source_run_top_k": run.get("top_k"),
        "token_id": run.get("token_id"),
        "layers_analyzed": [entry["layer"] for entry in moe_layers],
        "per_layer": per_layer,
        "averaged_layers": {
            "first_layer": args.first_layer,
            "last_layer": args.last_layer,
            "route_weights_sorted": averaged_sorted_weights,
            "top_n_fraction": averaged_fraction,
            "bottom_1_fraction": averaged_bottom_1,
            "bottom_2_fraction": averaged_bottom_2,
            "normalized_entropy": averaged_entropy,
        },
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"layers {args.first_layer}-{args.last_layer} averaged: "
        + ", ".join(
            f"top{k}={averaged_fraction[str(k)]:.6f}" for k in TOP_N_FRACTIONS
        )
        + f", bottom1={averaged_bottom_1:.6f}, bottom2={averaged_bottom_2:.6f}, "
        f"normalized_entropy={averaged_entropy:.6f}"
    )


if __name__ == "__main__":
    main()
