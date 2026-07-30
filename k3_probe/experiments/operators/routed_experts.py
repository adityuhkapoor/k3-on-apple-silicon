"""Candidate-neutral routed-experts interface."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Callable, Mapping

import numpy as np

from ..capture import EXPERT_COUNT, RoutedExpertCase


def validate_case(case: RoutedExpertCase) -> None:
    if len(case.expert_ids) != EXPERT_COUNT:
        raise ValueError(f"routed-expert case requires {EXPERT_COUNT} experts")
    if len(case.expert_records) != EXPERT_COUNT:
        raise ValueError("expert record count does not match routed expert count")
    if tuple(record.expert_id for record in case.expert_records) != case.expert_ids:
        raise ValueError("expert record order does not match expert_ids")
    if case.routing_scores.shape != (EXPERT_COUNT,):
        raise ValueError(f"routing_scores must have shape ({EXPERT_COUNT},)")
    if not np.all(np.isfinite(case.routing_scores)):
        raise ValueError("routing_scores contain non-finite values")


def invoke_candidate(candidate: Callable[..., Any], case: RoutedExpertCase) -> Any:
    """Call exactly the registered implementation; never substitute fallback."""
    validate_case(case)
    result = candidate(
        case.hidden_state,
        case.expert_records,
        case.expert_ids,
        case.routing_scores,
    )
    array = np.asarray(result)
    if array.shape != case.reference_output.shape:
        raise ValueError(
            f"candidate output shape {array.shape} != {case.reference_output.shape}"
        )
    if array.dtype.hasobject or not np.issubdtype(array.dtype, np.number):
        raise ValueError("candidate output must be numeric")
    if not np.all(np.isfinite(array)):
        raise ValueError("candidate output contains non-finite values")
    return result


def materialize_case(
    case: RoutedExpertCase,
    *,
    record_loader: Callable[[Any], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve one verified capture into a candidate-ready mapping.

    This is deliberately a separate preparation step: checkpoint reads and
    MLX allocation happen once before correctness checks or timed iterations.
    A loader can be injected for tests or alternate storage implementations.
    """
    validate_case(case)
    if record_loader is None:
        record_loader = _load_mxfp4_record
    records = tuple(record_loader(record) for record in case.expert_records)
    if len(records) != EXPERT_COUNT:
        raise ValueError("materializer did not return all expert records")

    hidden: Any = case.hidden_state
    if record_loader is _load_mxfp4_record:
        import mlx.core as mx

        hidden = mx.array(case.hidden_state)
        mx.eval(hidden, *(array for record in records for array in record.values()))

    return {
        "layer": case.layer,
        "token_index": case.token_index,
        "sequence_index": case.sequence_index,
        "hidden_state": hidden,
        "expert_ids": case.expert_ids,
        "routing_scores": case.routing_scores,
        "expert_records": records,
        "expert_weight_references": case.expert_records,
        "reference_output": case.reference_output,
        "checkpoint_fingerprint": case.checkpoint_fingerprint,
        "source_fingerprint": case.source_fingerprint,
        "capture_hash": case.capture_hash,
        "manifest_path": str(case.manifest_path),
        "hardware": "apple_silicon_mlx",
        "weight_format": "mxfp4_packed",
    }


def _load_mxfp4_record(record: Any) -> Mapping[str, Any]:
    """Load exactly the six named tensors for one captured expert."""
    import mlx.core as mx

    probe_dir = str(Path(__file__).resolve().parents[2])
    if probe_dir not in sys.path:
        sys.path.insert(0, probe_dir)
    from safetensor_reader import SafeTensorShard

    required = {
        f"{projection}_{kind}"
        for projection in ("w1", "w2", "w3")
        for kind in ("packed", "scale")
    }
    names = dict(record.tensor_names)
    if set(names) != required:
        missing = sorted(required - set(names))
        extra = sorted(set(names) - required)
        raise ValueError(
            f"expert {record.expert_id} tensor-name schema mismatch; "
            f"missing={missing}, extra={extra}"
        )
    shard_path = Path(record.shard_path)
    if not shard_path.is_file():
        raise FileNotFoundError(f"expert shard does not exist: {shard_path}")
    shard = SafeTensorShard(shard_path)
    return {key: mx.array(shard.numpy(tensor_name)) for key, tensor_name in names.items()}
