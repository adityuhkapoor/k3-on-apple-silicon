"""Production MLX candidate: routes packed MXFP4 experts through routed_experts.

This module must stay importable without MLX or a checkpoint present -- the
real `benchmark_moe_packed.routed_experts` dependency (which pulls in
`mlx.core`) is imported lazily inside the call, never at module import time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
from typing import Any

import numpy as np

from ..models import CandidateMetadata

CANDIDATE_NAME = "production_mlx"

METADATA = CandidateMetadata(
    name=CANDIDATE_NAME,
    supported_hardware=frozenset({"apple_silicon_mlx"}),
    supported_shapes=((3584,), (1, 3584)),
    supported_weight_formats=frozenset({"mxfp4_packed"}),
    configuration_options={},
    implementation_version="1.0.0",
)


class ExpertRecordError(ValueError):
    """Raised when expert_ids/expert_records do not form a valid, unambiguous mapping."""


def _ordered_records(expert_records: Any, expert_ids: Sequence[int]) -> list[Any]:
    if len(expert_ids) == 0:
        raise ExpertRecordError("expert_ids must not be empty")

    seen: set[int] = set()
    duplicates: list[int] = []
    for expert_id in expert_ids:
        if isinstance(expert_id, bool) or not isinstance(expert_id, (int, np.integer)):
            raise ExpertRecordError(
                f"expert_ids must contain integers, got {expert_id!r}"
            )
        if int(expert_id) < 0:
            raise ExpertRecordError(f"expert_ids must be non-negative, got {expert_id}")
        if expert_id in seen:
            duplicates.append(expert_id)
        seen.add(expert_id)
    if duplicates:
        raise ExpertRecordError(f"duplicate expert_ids: {duplicates!r}")

    if isinstance(expert_records, Mapping):
        missing = [eid for eid in expert_ids if eid not in expert_records]
        if missing:
            raise ExpertRecordError(f"missing expert records for ids: {missing!r}")
        unexpected = [eid for eid in expert_records if eid not in seen]
        if unexpected:
            raise ExpertRecordError(
                f"expert_records contains ids absent from expert_ids: {unexpected!r}"
            )
        return [expert_records[eid] for eid in expert_ids]

    if isinstance(expert_records, Sequence) and not isinstance(expert_records, (str, bytes)):
        if len(expert_records) != len(expert_ids):
            raise ExpertRecordError(
                "expert_records length "
                f"{len(expert_records)} does not match expert_ids length {len(expert_ids)}"
            )
        return list(expert_records)

    raise ExpertRecordError(
        "expert_records must be a Mapping[int, record] or an ordered sequence of "
        f"records, got {type(expert_records)!r}"
    )


def production_mlx_candidate(
    hidden_state: Any,
    expert_records: Any,
    expert_ids: Sequence[int],
    routing_scores: Any,
) -> Any:
    """Route `hidden_state` through the selected experts via routed_experts.

    `expert_records` may be a `Mapping[int, record]` (looked up in
    `expert_ids` order) or an ordered sequence of records already aligned
    1:1 with `expert_ids`. Any mismatch, duplicate, or missing record raises
    `ExpertRecordError` rather than silently falling back.
    """
    ordered_records = _ordered_records(expert_records, expert_ids)

    scores = np.asarray(routing_scores)
    if scores.ndim != 1:
        raise ExpertRecordError(
            f"routing_scores must be one-dimensional, got shape {scores.shape!r}"
        )
    if len(scores) != len(expert_ids):
        raise ExpertRecordError(
            f"routing_scores length {len(scores)} does not match expert_ids length "
            f"{len(expert_ids)}"
        )
    if not np.issubdtype(scores.dtype, np.number):
        raise ExpertRecordError("routing_scores must be numeric")
    if not np.all(np.isfinite(scores)):
        raise ExpertRecordError("routing_scores must contain only finite values")

    # Keep the production/MLX import after all cheap validation. Invalid cases
    # must remain testable on machines where MLX or the checkpoint is absent.
    probe_dir = str(Path(__file__).resolve().parents[2])
    if probe_dir not in sys.path:
        sys.path.insert(0, probe_dir)
    from benchmark_moe_packed import routed_experts

    return routed_experts(hidden_state, ordered_records, scores)
