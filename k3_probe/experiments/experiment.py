"""Command-line entry point for isolated K3 experiments."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from k3_probe.experiments.benchmark import gpu_lock
    from k3_probe.experiments.reporting import markdown_table, write_json
    from k3_probe.experiments.runner import load_cases, run_experiment
else:
    from .benchmark import gpu_lock
    from .reporting import markdown_table, write_json
    from .runner import load_cases, run_experiment


def _registry() -> object:
    module = importlib.import_module("k3_probe.experiments.registry")
    for name in ("REGISTRY", "registry", "get_registry"):
        value = getattr(module, name, None)
        if value is not None:
            return value() if callable(value) and name == "get_registry" else value
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("routed_experts",), required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--reference", default="production_mlx")
    parser.add_argument("--sweep", action="append", default=[])
    parser.add_argument("--warmups", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", default="benchmark_results/experiments/latest.json")
    parser.add_argument("--checkpoint-fingerprint")
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument(
        "--allow-external-paths",
        action="store_true",
        help="allow captured shard references outside checkpoint-root",
    )
    parser.add_argument(
        "--second-clean-session", action="store_true",
        help="mark this as an independent clean confirmation session",
    )
    args = parser.parse_args(argv)
    with gpu_lock():
        cases = load_cases(
            args.cases,
            checkpoint_root=args.checkpoint_root,
            allow_external_paths=args.allow_external_paths,
        )
    report = run_experiment(
        cases, _registry(), args.candidates.split(","),
        reference_name=args.reference, sweeps=args.sweep,
        warmups=args.warmups, repeats=args.repeats,
        checkpoint_fingerprint=args.checkpoint_fingerprint,
        second_clean_session=args.second_clean_session,
    )
    write_json(args.output, report)
    print(markdown_table(report["results"]))
    print(f"\nJSON: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
