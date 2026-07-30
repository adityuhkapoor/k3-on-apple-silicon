#!/usr/bin/env python3
"""Real K3 exactness/timing gate for layer-major perfect-draft verification."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from perfect_draft import verify_layer_major_exact
from warm_handlers import DEFAULT_LAST_LAYER, DEFAULT_TOKEN_ID, WarmContext


def _summary(values):
    ordered = sorted(values)
    return {
        "median_ms": statistics.median(ordered),
        "minimum_ms": ordered[0],
        "maximum_ms": ordered[-1],
        "mean_ms": statistics.fmean(ordered),
    }


def _baseline(ctx, token_ids, last_layer):
    ctx.reset()
    started = time.perf_counter()
    rows = []
    for step, token_id in enumerate(token_ids):
        rows.append(
            ctx._run_token_step(
                token_id,
                last_layer,
                16,
                False,
                False,
                16,
                include_routes=True,
                external_expert_ingestion=True,
                direct_grouped_expert_ingestion=True,
                include_output_digest=True,
                golden_trace_step=step,
            )
        )
    return rows, (time.perf_counter() - started) * 1000


def _exact(reference, candidate, candidate_result):
    checks = []
    for ref, got in zip(reference, candidate):
        checks.append(
            {
                "token_id_in": ref["token_id_in"] == got["token_id_in"],
                "predicted_next_token_id": (
                    ref["predicted_next_token_id"] == got["predicted_next_token_id"]
                ),
                "final_hidden_sha256": (
                    ref["final_hidden_sha256"] == got["final_hidden_sha256"]
                ),
                "logits_sha256": ref["logits_sha256"] == got["logits_sha256"],
                "chosen_experts_by_layer": (
                    ref["chosen_experts_by_layer"]
                    == got["chosen_experts_by_layer"]
                ),
                "routes_sha256": (
                    ref["golden_observables"]["routes_sha256"]
                    == got["routes_sha256"]
                ),
            }
        )
    final_golden = reference[-1]["golden_observables"]
    state_checks = {
        "kda_state_root_sha256": (
            final_golden["kda_state_root_sha256"]
            == candidate_result["kda_state_root_sha256"]
        ),
        "mla_state_root_sha256": (
            final_golden["mla_state_root_sha256"]
            == candidate_result["mla_state_root_sha256"]
        ),
    }
    return checks, state_checks, (
        all(all(row.values()) for row in checks) and all(state_checks.values())
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--widths", default="2,3,4,8")
    parser.add_argument(
        "--token-ids",
        help="comma-separated known target token IDs; skips sequence discovery",
    )
    parser.add_argument("--last-layer", type=int, default=DEFAULT_LAST_LAYER)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "benchmark_results/experiments/perfect_draft_layer_major.json"
        ),
    )
    args = parser.parse_args()
    widths = [int(value) for value in args.widths.split(",")]
    maximum = max(widths)
    ctx = WarmContext(args.cache)

    # Produce a deterministic target sequence once.  A perfect drafter is an
    # upper-bound experiment: it proposes exactly these already-known target
    # tokens, isolating verifier economics from draft-model quality.
    if args.token_ids:
        token_ids = [int(value) for value in args.token_ids.split(",")]
        if len(token_ids) < maximum:
            raise ValueError("--token-ids must contain at least max(widths) IDs")
    else:
        token_ids = [DEFAULT_TOKEN_ID]
        while len(token_ids) < maximum:
            previous, _ = _baseline(ctx, token_ids, args.last_layer)
            token_ids.append(int(previous[-1]["predicted_next_token_id"]))

    results = {}
    for width in widths:
        proposed = token_ids[:width]
        reference_times = []
        candidate_times = []
        exact_checks = None
        for _repeat in range(args.repeats):
            reference, elapsed = _baseline(ctx, proposed, args.last_layer)
            reference_times.append(elapsed)
            ctx.reset()
            candidate = verify_layer_major_exact(
                ctx,
                proposed,
                last_layer=args.last_layer,
            )
            candidate_times.append(candidate["wall_time_ms"])
            exact_checks, state_checks, exact = _exact(
                reference, candidate["steps"], candidate
            )
            if not exact:
                raise RuntimeError(
                    f"perfect-draft width={width} failed exactness: "
                    f"steps={exact_checks} states={state_checks}"
                )
        baseline_summary = _summary(reference_times)
        candidate_summary = _summary(candidate_times)
        results[str(width)] = {
            "exact": True,
            "checks": exact_checks,
            "state_checks": state_checks,
            "baseline": baseline_summary,
            "layer_major": candidate_summary,
            "speedup": (
                baseline_summary["median_ms"] / candidate_summary["median_ms"]
            ),
            "baseline_tokens_per_second": (
                1000 * width / baseline_summary["median_ms"]
            ),
            "candidate_tokens_per_second": (
                1000 * width / candidate_summary["median_ms"]
            ),
        }
        print(f"width={width} exact speedup={results[str(width)]['speedup']:.4f}x")

    payload = {
        "schema": "k3.perfect_draft_layer_major.v1",
        "scope": (
            "perfect-draft upper bound; genuine layer-major target execution; "
            "per-position MoE remains sequential"
        ),
        "token_ids": token_ids,
        "last_layer": args.last_layer,
        "repeats": args.repeats,
        "results": results,
        "decision": (
            "advance_to_position_major_moe"
            if all(row["exact"] for row in results.values())
            else "reject"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
