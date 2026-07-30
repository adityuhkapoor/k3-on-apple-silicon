"""Repeated isolated stage profiling over verified routed-expert captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import gpu_lock
from .profile_reporting import summarize_profiles
from .reporting import environment_metadata, write_json
from .runner import load_cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.warmups < 1 or args.repeats < 1:
        parser.error("warmups and repeats must be positive")

    import mlx.core as mx
    from benchmark_moe_packed import routed_experts_profiled

    cases = load_cases(args.cases, checkpoint_root=args.checkpoint_root)
    samples = []
    correctness = []
    with gpu_lock():
        for case in cases:
            call = lambda: routed_experts_profiled(
                case["hidden_state"],
                list(case["expert_records"]),
                case["routing_scores"],
            )
            for _ in range(args.warmups):
                call()
            first_output, first_profile = call()
            first = np.asarray(first_output)
            exact = (
                first.shape == case["reference_output"].shape
                and first.dtype == case["reference_output"].dtype
                and np.array_equal(first, case["reference_output"])
            )
            correctness.append(
                {
                    "capture_hash": case["capture_hash"],
                    "layer": case["layer"],
                    "sequence_index": case["sequence_index"],
                    "exact": bool(exact),
                }
            )
            if not exact:
                raise RuntimeError(
                    f"profiled expression mismatched capture {case['capture_hash']}"
                )
            samples.append(
                {
                    "capture_hash": case["capture_hash"],
                    "layer": case["layer"],
                    "sequence_index": case["sequence_index"],
                    **first_profile,
                }
            )
            for _ in range(args.repeats - 1):
                _, profile = call()
                samples.append(
                    {
                        "capture_hash": case["capture_hash"],
                        "layer": case["layer"],
                        "sequence_index": case["sequence_index"],
                        **profile,
                    }
                )

    report = {
        "schema_version": 1,
        "operator": "routed_experts_profiled",
        "settings": {
            "case_count": len(cases),
            "warmups_per_case": args.warmups,
            "repeats_per_case": args.repeats,
        },
        "environment": environment_metadata(cases[0]["checkpoint_fingerprint"]),
        "correctness": correctness,
        "summary": summarize_profiles(samples),
        "samples": samples,
        "interpretation": (
            "Weights are materialized before timing. Forced mx.eval boundaries "
            "isolate stages but inhibit intact MLX scheduling, so stage shares "
            "are not shares of production latency."
        ),
    }
    write_json(args.output, report)
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
