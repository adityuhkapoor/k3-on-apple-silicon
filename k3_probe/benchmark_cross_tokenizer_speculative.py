#!/usr/bin/env python3
"""Empirical gate for the pinned Qwen3 admission drafter.

This command deliberately refuses to claim a benchmark when the pinned
assistant or the K3 cache is unavailable.  It compares exact emitted IDs and
reports proposal latency, acceptance, and median end-to-end tok/s.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from cross_tokenizer_speculative import (
    DraftModelUnavailable,
    Qwen3AdmissionDrafter,
    download_pinned_qwen3_06b,
)
from perfect_draft import speculate_cross_tokenizer
from warm_handlers import WarmContext


def _run_target(ctx, token_ids, last_layer):
    rows = []
    for token_id in token_ids:
        rows.append(ctx._run_token_step(
            int(token_id), last_layer, 16, False, False, 16,
            include_routes=True, external_expert_ingestion=True,
            direct_grouped_expert_ingestion=True,
        ))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--context-token-ids", required=True)
    parser.add_argument("--last-layer", type=int, default=92)
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--draft-device", default="mps")
    parser.add_argument(
        "--coalesced-router-scoring",
        action="store_true",
        help="use the exact default-off coalesced-router verifier candidate",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    context = [int(value) for value in args.context_token_ids.split(",") if value]
    result = {
        "schema": "k3.cross_tokenizer_speculative.v1",
        "model_id": "Qwen/Qwen3-0.6B-Base",
        "width": args.width,
        "steps": args.steps,
        "repeats": args.repeats,
        "decision": "reject",
    }
    try:
        draft_dir = download_pinned_qwen3_06b()
        drafter = Qwen3AdmissionDrafter(draft_dir, device=args.draft_device)
    except Exception as exc:
        result["blocked"] = f"{type(exc).__name__}: {exc}"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(result["blocked"])
        return 2

    baseline_times = []
    speculative_times = []
    acceptance = []
    baseline_ids_by_repeat = []
    speculative_ids_by_repeat = []
    proposal_latencies = []
    ctx = WarmContext(args.cache)
    for _repeat in range(args.repeats):
        ctx.reset()
        _run_target(ctx, context[:-1], args.last_layer)
        started = time.perf_counter()
        current = context[-1]
        generated = []
        while len(generated) < args.steps:
            row = _run_target(ctx, [current], args.last_layer)[0]
            current = int(row["predicted_next_token_id"])
            generated.append(current)
        baseline_times.append((time.perf_counter() - started) * 1000)
        baseline_ids_by_repeat.append(generated)

        ctx.reset()
        _run_target(ctx, context[:-1], args.last_layer)
        current_context = list(context)
        generated = []
        accepted = 0
        started = time.perf_counter()
        while len(generated) < args.steps:
            remaining = args.steps - len(generated)
            if remaining == 1:
                row = _run_target(
                    ctx, [current_context[-1]], args.last_layer
                )[0]
                token_id = int(row["predicted_next_token_id"])
                generated.append(token_id)
                current_context.append(token_id)
                continue
            outcome = speculate_cross_tokenizer(
                ctx, current_context, drafter, last_layer=args.last_layer,
                width=min(args.width, remaining - 1), enabled=True,
                coalesced_router_scoring=args.coalesced_router_scoring,
            )
            if outcome.fallback_reason and not outcome.emitted_token_ids:
                raise DraftModelUnavailable(outcome.fallback_reason)
            generated.extend(outcome.emitted_token_ids)
            accepted += outcome.accepted_draft_tokens
            proposal_latencies.append(outcome.proposal_latency_ms)
            current_context.extend(outcome.emitted_token_ids)
        speculative_times.append((time.perf_counter() - started) * 1000)
        speculative_ids_by_repeat.append(generated[:args.steps])
        acceptance.append(accepted)

    exact = all(
        baseline == speculative
        for baseline, speculative in zip(
            baseline_ids_by_repeat, speculative_ids_by_repeat
        )
    )
    base_ms = statistics.median(baseline_times)
    spec_ms = statistics.median(speculative_times)
    result.update({
        "exact_token_ids": exact,
        "baseline_token_ids_by_repeat": baseline_ids_by_repeat,
        "speculative_token_ids_by_repeat": speculative_ids_by_repeat,
        "acceptance": {"accepted_draft_tokens": acceptance},
        "proposal_latency_ms_median": statistics.median(proposal_latencies),
        "baseline_median_ms": base_ms,
        "speculative_median_ms": spec_ms,
        "baseline_tok_s": 1000 * args.steps / base_ms,
        "speculative_tok_s": 1000 * args.steps / spec_ms,
        "proposal_latency_included": True,
        "draft_device": args.draft_device,
        "coalesced_router_scoring": args.coalesced_router_scoring,
        "decision": "accept" if exact and spec_ms < base_ms else "reject",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["decision"] == "accept" else 1


if __name__ == "__main__":
    raise SystemExit(main())
