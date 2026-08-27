#!/usr/bin/env python3
"""Offline acceptance analysis for exact, model-free prompt-lookup drafts."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def propose(history: list[int], width: int, max_ngram: int) -> list[int]:
    """Copy tokens following the longest earlier suffix match."""
    for size in range(min(max_ngram, len(history) - 1), 0, -1):
        suffix = history[-size:]
        for start in range(len(history) - size - 1, -1, -1):
            if history[start : start + size] != suffix:
                continue
            following = history[start + size : start + size + width]
            if following:
                return following
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--max-ngram", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text())
    tokens = [int(row["token_id_in"]) for row in trace["tokens"]]

    rows = []
    accepted = []
    proposed_total = 0
    for position in range(1, len(tokens)):
        draft = propose(tokens[:position], args.width, args.max_ngram)
        if not draft:
            continue
        truth = tokens[position : position + len(draft)]
        prefix = 0
        for candidate, target in zip(draft, truth):
            if candidate != target:
                break
            prefix += 1
        rows.append(
            {
                "position": position,
                "proposed": len(draft),
                "accepted_prefix": prefix,
                "full_accept": prefix == len(draft),
            }
        )
        proposed_total += len(draft)
        accepted.append(prefix)

    result = {
        "schema": "k3.prompt_lookup_offline_acceptance.v1",
        "source_trace": str(args.trace),
        "width": args.width,
        "max_ngram": args.max_ngram,
        "opportunities": len(rows),
        "tokens_in_trace": len(tokens),
        "coverage": len(rows) / max(1, len(tokens) - 1),
        "accepted_tokens": sum(accepted),
        "proposed_tokens": proposed_total,
        "token_acceptance_rate": sum(accepted) / max(1, proposed_total),
        "mean_accepted_prefix": statistics.fmean(accepted) if accepted else 0.0,
        "full_acceptance_rate": (
            sum(row["full_accept"] for row in rows) / len(rows) if rows else 0.0
        ),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in result if key != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
