"""Strict correctness gates for isolated operator candidates."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Any, Callable, Mapping, Sequence

import numpy as np


def _array(value: Any) -> np.ndarray:
    if isinstance(value, Mapping) and "output" in value:
        value = value["output"]
    return np.asarray(value)


def output_hash(value: Any) -> str:
    array = np.ascontiguousarray(_array(value))
    header = f"{array.dtype.str}:{array.shape}".encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def fallback_used(value: Any, candidate: Any) -> bool:
    result_flag = bool(value.get("fallback_used", False)) if isinstance(value, Mapping) else False
    metadata = getattr(candidate, "metadata", {})
    if callable(metadata):
        metadata = metadata()
    return result_flag or bool((metadata or {}).get("fallback_used", False))


def invoke(candidate: Any, case: Mapping[str, Any], config: Mapping[str, Any] | None = None) -> Any:
    fn = getattr(candidate, "run", candidate)
    config = dict(config or {})
    args = (
        case["hidden_state"], case["expert_records"],
        case["expert_ids"], case["routing_scores"],
    )
    try:
        return fn(*args, **config)
    except TypeError:
        if config and hasattr(candidate, "configure"):
            candidate.configure(**config)
            return fn(*args)
        raise


@dataclass
class CorrectnessResult:
    passed: bool
    exact: bool
    shape_ok: bool
    dtype_ok: bool
    finite: bool
    deterministic: bool
    buffer_stable: bool
    expert_order_ok: bool
    fallback_used: bool
    max_abs: float
    max_rel: float
    output_hash: str
    reference_hash: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_case(
    candidate: Any,
    case: Mapping[str, Any],
    reference_output: Any | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    require_exact: bool = True,
    repeats: int = 2,
    max_abs_allowed: float = 0.0,
    max_rel_allowed: float = 0.0,
) -> tuple[CorrectnessResult, Any]:
    reference = _array(case["reference_output"] if reference_output is None else reference_output)
    outputs = [invoke(candidate, case, config) for _ in range(max(2, repeats))]
    arrays = [_array(output) for output in outputs]
    output = arrays[0]
    shape_ok = output.shape == reference.shape
    dtype_ok = output.dtype == reference.dtype
    finite = bool(np.isfinite(output).all())
    exact = shape_ok and dtype_ok and np.array_equal(output, reference, equal_nan=False)
    deterministic = all(
        array.shape == output.shape and array.dtype == output.dtype
        and np.array_equal(array, output, equal_nan=False)
        for array in arrays[1:]
    )
    # A later run must not mutate the bytes returned by the first run.
    first_snapshot = output.copy()
    invoke(candidate, case, config)
    buffer_stable = np.array_equal(output, first_snapshot, equal_nan=False)
    if shape_ok:
        diff = np.abs(output.astype(np.float64) - reference.astype(np.float64))
        max_abs = float(diff.max(initial=0.0))
        denom = np.maximum(np.abs(reference.astype(np.float64)), np.finfo(np.float64).tiny)
        max_rel = float((diff / denom).max(initial=0.0))
    else:
        max_abs = max_rel = float("inf")
    expected_ids = list(case["expert_ids"])
    reported = None
    if isinstance(outputs[0], Mapping):
        reported = outputs[0].get("expert_ids")
    expert_order_ok = reported is None or list(reported) == expected_ids
    used_fallback = fallback_used(outputs[0], candidate)
    tolerance_ok = max_abs <= max_abs_allowed and max_rel <= max_rel_allowed
    passed = (
        shape_ok and dtype_ok and finite and deterministic and buffer_stable
        and expert_order_ok and not used_fallback
        and (exact if require_exact else tolerance_ok)
    )
    failures = [
        name for name, ok in (
            ("shape", shape_ok), ("dtype", dtype_ok), ("finite", finite),
            ("determinism", deterministic), ("buffer lifetime", buffer_stable),
            ("expert ordering", expert_order_ok), ("no fallback", not used_fallback),
            ("exactness" if require_exact else "tolerance", exact if require_exact else tolerance_ok),
        ) if not ok
    ]
    result = CorrectnessResult(
        passed, exact, shape_ok, dtype_ok, finite, deterministic, buffer_stable,
        expert_order_ok, used_fallback, max_abs, max_rel, output_hash(output),
        output_hash(reference), ", ".join(failures),
    )
    return result, outputs[0]
