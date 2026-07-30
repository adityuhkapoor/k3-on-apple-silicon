#!/usr/bin/env python3
"""Compare expert-route divergence and per-layer output L2 drift across
benchmark_token_window.py runs -- e.g. a bf16 baseline vs Layer-0-quantized
variants -- to answer whether quantizing Layer 0's dense weights changes the
downstream routers' selected expert IDs in Layers 1-9."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_run(path: Path) -> dict:
    return json.loads(path.read_text())


def compare_layers(baseline: dict, other: dict) -> list[dict]:
    baseline_layers = {record["layer"]: record for record in baseline["layers"]}
    other_layers = {record["layer"]: record for record in other["layers"]}
    comparisons = []
    for layer in sorted(baseline_layers):
        if layer not in other_layers:
            continue
        base_record = baseline_layers[layer]
        other_record = other_layers[layer]
        base_l2 = base_record["output_l2"]
        other_l2 = other_record["output_l2"]
        entry = {
            "layer": layer,
            "output_l2_baseline": base_l2,
            "output_l2_compare": other_l2,
            "output_l2_abs_diff": abs(other_l2 - base_l2),
            "output_l2_relative_diff": (
                abs(other_l2 - base_l2) / base_l2 if base_l2 else None
            ),
        }
        base_experts = base_record.get("chosen_experts")
        other_experts = other_record.get("chosen_experts")
        if base_experts is not None and other_experts is not None:
            base_set = set(base_experts)
            other_set = set(other_experts)
            entry.update(
                {
                    "chosen_experts_baseline": base_experts,
                    "chosen_experts_compare": other_experts,
                    "expert_overlap_count": len(base_set & other_set),
                    "expert_overlap_total": 16,
                    "identical_expert_set": base_set == other_set,
                }
            )
            # route_weights (added alongside descending-order chosen_experts
            # in benchmark_multilayer.run_layer) makes chosen_experts[0] the
            # true top-1-by-weight expert, so a real top-1 comparison is
            # possible whenever both records carry it. Older run JSONs
            # (recorded before that fix) only have the unordered argpartition
            # order and fall back to the old set-only disclaimer.
            if "route_weights" in base_record and "route_weights" in other_record:
                entry.update(
                    {
                        "route_weights_baseline": base_record["route_weights"],
                        "route_weights_compare": other_record["route_weights"],
                        "top1_expert_baseline": base_experts[0],
                        "top1_expert_compare": other_experts[0],
                        "top1_expert_match": base_experts[0] == other_experts[0],
                    }
                )
            else:
                entry["top1_note"] = (
                    "chosen_experts is an unordered top-16 set in at least "
                    "one of these two runs (numpy argpartition only "
                    "guarantees the -16th element's sorted position, not a "
                    "full rank order), and no route_weights field is present "
                    "to recover true rank. identical_expert_set=True is "
                    "presumptive evidence the top-1 expert is also "
                    "unchanged; identical_expert_set=False means the route "
                    "diverged, but which member is top-1 is not "
                    "determinable from this data."
                )
        comparisons.append(entry)
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="reference run JSON (e.g. quantize-mode off / bf16)",
    )
    parser.add_argument(
        "compare",
        type=Path,
        nargs="+",
        help="one or more benchmark_token_window.py run JSONs to compare against --baseline",
    )
    parser.add_argument("--json", type=Path, help="write the comparison report here")
    args = parser.parse_args()

    baseline = load_run(args.baseline)
    result = {
        "baseline_file": str(args.baseline),
        "baseline_quantization": baseline.get("quantization"),
        "comparisons": [],
    }
    for path in args.compare:
        other = load_run(path)
        layers = compare_layers(baseline, other)
        route_layers = [entry for entry in layers if "expert_overlap_count" in entry]
        divergent = [
            entry["layer"] for entry in route_layers if not entry["identical_expert_set"]
        ]
        base_final_l2 = baseline.get("final_output_l2")
        other_final_l2 = other.get("final_output_l2")
        final_l2_abs_diff = (
            abs(other_final_l2 - base_final_l2)
            if base_final_l2 is not None and other_final_l2 is not None
            else None
        )
        comparison = {
            "compare_file": str(path),
            "compare_quantization": other.get("quantization"),
            "baseline_top_k": baseline.get("top_k"),
            "compare_top_k": other.get("top_k"),
            "wall_time_ms": {
                "baseline": baseline.get("wall_time_ms"),
                "compare": other.get("wall_time_ms"),
            },
            "metal_memory_mib_peak": {
                "baseline": baseline.get("metal_memory_mib", {}).get("peak"),
                "compare": other.get("metal_memory_mib", {}).get("peak"),
            },
            "final_output_l2": {
                "baseline": base_final_l2,
                "compare": other_final_l2,
                "abs_diff": final_l2_abs_diff,
                "relative_diff": (
                    final_l2_abs_diff / base_final_l2
                    if final_l2_abs_diff is not None and base_final_l2
                    else None
                ),
            },
            "layers": layers,
            "any_route_divergence": bool(divergent),
            "first_divergent_layer": min(divergent) if divergent else None,
            "divergent_layer_count": len(divergent),
            "divergent_layers": divergent,
            "downstream_layers_compared": len(route_layers),
        }
        result["comparisons"].append(comparison)
        print(
            f"{path.name}: final_output_l2 baseline={baseline.get('final_output_l2'):.6g} "
            f"compare={other.get('final_output_l2'):.6g} "
            f"any_route_divergence={comparison['any_route_divergence']} "
            f"first_divergent_layer={comparison['first_divergent_layer']}"
        )
        for entry in route_layers:
            print(
                f"  layer={entry['layer']} overlap={entry['expert_overlap_count']}/16 "
                f"identical_set={entry['identical_expert_set']} "
                f"output_l2_rel_diff={entry['output_l2_relative_diff']:.6g}"
            )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
