"""Aggregate synchronization-delimited routed-expert stage profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any, Iterable, Mapping

import numpy as np

STAGES = (
    "gate_up_ms",
    "activation_ms",
    "down_ms",
    "route_weight_ms",
    "combine_ms",
)


def summarize_profiles(
    profiles: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = list(profiles)
    if not rows:
        raise ValueError("at least one routed-expert profile is required")
    stages: dict[str, Any] = {}
    for name in STAGES:
        samples = [float(row[name]) for row in rows]
        stages[name] = {
            "median_ms": statistics.median(samples),
            "p10_ms": float(np.percentile(samples, 10)),
            "p90_ms": float(np.percentile(samples, 90)),
            "min_ms": min(samples),
            "max_ms": max(samples),
        }
    totals = [float(row["barrier_total_ms"]) for row in rows]
    median_stage_sum = sum(stage["median_ms"] for stage in stages.values())
    for stage in stages.values():
        stage["share_of_median_stage_sum_pct"] = (
            100.0 * stage["median_ms"] / median_stage_sum
        )
    return {
        "case_count": len(rows),
        "stages": stages,
        "barrier_total": {
            "median_ms": statistics.median(totals),
            "p10_ms": float(np.percentile(totals, 10)),
            "p90_ms": float(np.percentile(totals, 90)),
            "min_ms": min(totals),
            "max_ms": max(totals),
        },
        "logical_operations_per_case": {
            "quantized_matmul": int(rows[0]["quantized_matmul_ops"]),
            "gate_up_quantized_matmul": int(rows[0]["gate_up_quantized_matmul_ops"]),
            "down_quantized_matmul": int(rows[0]["down_quantized_matmul_ops"]),
        },
        "dispatch_count": {
            "actual_metal_dispatches": None,
            "available": False,
            "reason": (
                "MLX does not expose a dispatch counter; the installed Command Line "
                "Tools do not include xctrace for decoding a Metal capture."
            ),
        },
        "measurement_note": (
            "Each stage is terminated with mx.eval. These medians isolate lazy work "
            "but are not additive with the unsynchronized production latency."
        ),
    }


def profiles_from_capture(
    document: Mapping[str, Any],
    *,
    layers: set[int] | None = None,
) -> list[dict[str, Any]]:
    profiles = []
    for step in document["result"]["steps"]:
        for raw_layer, profile in step["routed_expert_profiles"].items():
            layer = int(raw_layer)
            if layers is None or layer in layers:
                profiles.append(
                    {"sequence_index": int(step["step"]), "layer": layer, **profile}
                )
    return profiles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="*")
    args = parser.parse_args(argv)
    document = json.loads(args.capture_run.read_text())
    rows = profiles_from_capture(
        document, layers=None if args.layers is None else set(args.layers)
    )
    report = {
        "schema_version": 1,
        "source_capture_run": str(args.capture_run),
        "layers": sorted({row["layer"] for row in rows}),
        "summary": summarize_profiles(rows),
        "profiles": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
