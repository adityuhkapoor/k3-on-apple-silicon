#!/usr/bin/env python3
"""Stage profile one exact width-8 layer-major target-verification pass."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from perfect_draft import verify_layer_major_exact
from warm_handlers import WarmContext


DEFAULT_TOKENS = (163584, 220, 41325, 378, 375, 4068, 59, 136129)
STAGES = (
    "nonexpert_load_ms",
    "attention_ms",
    "router_ms",
    "expert_load_ms",
    "moe_compute_ms",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--last-layer", type=int, default=92)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ctx = WarmContext(args.cache)
    baseline_stages = defaultdict(float)
    baseline_wall_ms = 0.0
    baseline_golden = None
    ctx.reset()
    for step, token_id in enumerate(DEFAULT_TOKENS):
        row = ctx._run_token_step(
            token_id,
            args.last_layer,
            16,
            False,
            False,
            16,
            include_routes=False,
            external_expert_ingestion=True,
            direct_grouped_expert_ingestion=True,
            include_output_digest=True,
            golden_trace_step=step,
        )
        baseline_wall_ms += float(row["wall_time_ms"])
        baseline_golden = row["golden_observables"]
        for name in STAGES:
            baseline_stages[name] += float(row["stage_ms_totals"][name])

    candidate_stages = defaultdict(float)

    def observe(_layer: int, _position: int, record: dict) -> None:
        for name in STAGES:
            candidate_stages[name] += float(record.get(name, 0.0))

    ctx.reset()
    candidate = verify_layer_major_exact(
        ctx,
        list(DEFAULT_TOKENS),
        last_layer=args.last_layer,
        include_routes=False,
        on_layer_position=observe,
    )

    def summarize(wall_ms, stages):
        known = sum(stages.values())
        return {
            "wall_ms": wall_ms,
            "tokens_per_second": 8000.0 / wall_ms,
            "stages_ms": dict(stages),
            "known_stage_sum_ms": known,
            "unattributed_ms": wall_ms - known,
            "stage_wall_fractions": {
                name: value / wall_ms for name, value in stages.items()
            },
        }

    result = {
        "schema": "k3.perfect_draft_stage_profile.v1",
        "scope": "one diagnostic pass; stage timers may overlap and are not attribution barriers",
        "tokens": list(DEFAULT_TOKENS),
        "baseline": summarize(baseline_wall_ms, baseline_stages),
        "layer_major": summarize(
            float(candidate["wall_time_ms"]), candidate_stages
        ),
        "exactness": {
            "kda_state_root_exact": (
                baseline_golden["kda_state_root_sha256"]
                == candidate["kda_state_root_sha256"]
            ),
            "mla_state_root_exact": (
                baseline_golden["mla_state_root_sha256"]
                == candidate["mla_state_root_sha256"]
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
