"""Fail-closed comparison engine for candidate golden-trace submissions.

This module never runs a reference or candidate model. It only compares a
trusted, previously-published golden suite (see storage.py) against a
candidate-controlled submission mapping, per the acceptance rules in
GOLDEN_TRACE_VERIFIER_SPEC.md section 10.

The comparison engine consumes plain mappings and a small structural
protocol rather than importing storage.GoldenSuite directly, so it can later
accept a richer schema object without changing this module.

Two distinct failure channels exist:

- Malformed input from the *trusted* caller (golden_suite, required trace
  ids, step counts, layer policy) raises GoldenVerificationError. That is a
  programming error in trusted orchestration code, not a candidate defect.
- Anything wrong with the *candidate-controlled* submission -- missing,
  null, duplicated, mismatched, or fallback-tainted data -- produces a
  failed VerificationOutcome instead of raising, so the caller can report a
  location and component without a crash.

VerificationOutcome.trusted_diagnostics may hold expected values (including
held-out expected digests). Only VerificationOutcome.public_view() is safe
to return to a coding agent or other untrusted consumer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .storage import ORACLE_IDENTITY_FIELDS, canonical_json_bytes, is_sha256_hex

FAST_TIER = "fast"
PROMOTION_TIER = "promotion"
FAST_STEP_COUNT = 3

_SUBMISSION_KEYS = frozenset({"suite_root", "identity", "fallback_used", "execution_sites", "traces"})
_EXECUTION_SITE_KEYS = frozenset({"layer", "fill_count", "compute_count", "fallback_count"})
_SUBMISSION_TRACE_KEYS = frozenset({"input_token_ids", "reset_confirmed", "generated_steps"})
_SUBMISSION_STEP_KEYS = frozenset(
    {
        "step",
        "token_id_in",
        "token_id_out",
        "logits",
        "final_hidden",
        "routes_sha256",
        "kda_state_root_sha256",
        "mla_state_root_sha256",
    }
)
_DIGEST_KEYS = frozenset({"dtype", "shape", "sha256"})
_RECURRENT_STATE_FIELDS = ("kda_state_root_sha256", "mla_state_root_sha256")
CANDIDATE_IDENTITY_FIELDS = frozenset(
    {
        "candidate_commit",
        "candidate_source_fingerprint",
        "candidate_native_extension_sha256",
        "candidate_loaded_modules_sha256",
        "candidate_launch_sha256",
        "candidate_git_dirty",
    }
)


class GoldenVerificationError(ValueError):
    """Raised when trusted-caller-controlled verification input is malformed."""


@dataclass(frozen=True)
class VerificationFailure:
    trace_id: str | None
    step: int | None
    component: str
    reason: str


@dataclass(frozen=True)
class VerificationOutcome:
    passed: bool
    failure: VerificationFailure | None
    trusted_diagnostics: Mapping[str, Any]

    def public_view(self) -> dict[str, Any]:
        """Safe to hand to a coding agent: never carries an expected digest."""
        if self.failure is None:
            return {"passed": True}
        return {
            "passed": False,
            "trace_id": self.failure.trace_id,
            "step": self.failure.step,
            "component": self.failure.component,
            "reason": self.failure.reason,
        }


def _fail(
    trace_id: str | None,
    step: int | None,
    component: str,
    reason: str,
    *,
    expected: Any = None,
    actual: Any = None,
) -> VerificationOutcome:
    diagnostics: dict[str, Any] = {"component": component, "trace_id": trace_id, "step": step}
    if expected is not None:
        diagnostics["expected"] = expected
    if actual is not None:
        diagnostics["actual"] = actual
    return VerificationOutcome(
        passed=False,
        failure=VerificationFailure(trace_id=trace_id, step=step, component=component, reason=reason),
        trusted_diagnostics=MappingProxyType(diagnostics),
    )


def _require_golden_suite(golden_suite: Any) -> None:
    if not (
        hasattr(golden_suite, "suite_root")
        and hasattr(golden_suite, "oracle_manifest")
        and hasattr(golden_suite, "traces")
    ):
        raise GoldenVerificationError(
            "golden_suite does not satisfy the required suite_root/oracle_manifest/traces interface"
        )
    if not is_sha256_hex(golden_suite.suite_root):
        raise GoldenVerificationError("golden_suite.suite_root is not a valid digest")


def _require_unique_trace_ids(trace_ids: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(trace_ids, Sequence) or isinstance(trace_ids, (str, bytes)) or not trace_ids:
        raise GoldenVerificationError("required_trace_ids must be a non-empty sequence of strings")
    ids = tuple(trace_ids)
    if not all(isinstance(t, str) and t for t in ids):
        raise GoldenVerificationError("required_trace_ids must contain only non-empty strings")
    if len(set(ids)) != len(ids):
        raise GoldenVerificationError("required_trace_ids must not contain duplicates")
    return ids


def _require_layer_policy(layer_policy: Mapping[int, Mapping[str, int]]) -> dict[int, dict[str, int]]:
    if not isinstance(layer_policy, Mapping) or not layer_policy:
        raise GoldenVerificationError(
            "layer_policy must be a non-empty mapping of layer index to expected counts"
        )
    normalized: dict[int, dict[str, int]] = {}
    for layer, expected in layer_policy.items():
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise GoldenVerificationError(f"layer_policy has an invalid layer index: {layer!r}")
        if not isinstance(expected, Mapping) or set(expected.keys()) != {"fill_count", "compute_count"}:
            raise GoldenVerificationError(
                f"layer_policy[{layer}] must define exactly fill_count and compute_count"
            )
        fill = expected["fill_count"]
        compute = expected["compute_count"]
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (fill, compute)):
            raise GoldenVerificationError(f"layer_policy[{layer}] counts must be non-negative integers")
        normalized[layer] = {"fill_count": int(fill), "compute_count": int(compute)}
    if set(normalized) != set(range(len(normalized))):
        raise GoldenVerificationError("layer_policy must be layer-indexed contiguously from 0")
    return normalized


def _check_identity(golden_manifest: Mapping[str, Any], submitted: Any) -> VerificationOutcome | None:
    if not isinstance(submitted, Mapping):
        return _fail(None, None, "identity", "identity must be an object")
    submitted_keys = set(submitted.keys())
    expected_keys = set(ORACLE_IDENTITY_FIELDS)
    if submitted_keys != expected_keys:
        missing = sorted(expected_keys - submitted_keys)
        extra = sorted(submitted_keys - expected_keys)
        return _fail(
            None, None, "identity", f"identity has invalid fields (missing={missing}, extra={extra})"
        )
    for field in ORACLE_IDENTITY_FIELDS:
        submitted_value = submitted[field]
        golden_value = golden_manifest[field]
        if submitted_value is None:
            return _fail(None, None, "identity", f"identity field {field!r} is null")
        if submitted_value != golden_value:
            return _fail(
                None,
                None,
                "identity",
                f"identity field {field!r} does not match the oracle",
                expected=golden_value,
                actual=submitted_value,
            )
    return None


def _check_execution_sites(
    execution_sites: Any, policy: Mapping[int, Mapping[str, int]],
    *, enforce_counts: bool = True,
) -> VerificationOutcome | None:
    if not isinstance(execution_sites, list):
        return _fail(None, None, "execution_sites", "execution_sites must be a list")
    if len(execution_sites) != len(policy):
        return _fail(
            None,
            None,
            "execution_sites",
            f"execution_sites has {len(execution_sites)} records but policy requires {len(policy)}",
        )
    seen_layers: set[int] = set()
    for position, record in enumerate(execution_sites):
        if not isinstance(record, Mapping) or set(record.keys()) != _EXECUTION_SITE_KEYS:
            return _fail(
                None, None, "execution_sites", f"execution_sites[{position}] has invalid fields"
            )
        layer = record["layer"]
        if isinstance(layer, bool) or not isinstance(layer, int):
            return _fail(
                None, None, "execution_sites", f"execution_sites[{position}].layer must be an integer"
            )
        if layer not in policy:
            return _fail(
                None, None, "execution_sites", f"execution_sites[{position}] references out-of-range layer {layer}"
            )
        if layer in seen_layers:
            return _fail(
                None, None, "execution_sites", f"duplicate execution-site record for layer {layer}"
            )
        seen_layers.add(layer)
        counts = {}
        for field in ("fill_count", "compute_count", "fallback_count"):
            value = record[field]
            if value is None or isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return _fail(
                    None,
                    None,
                    "execution_sites",
                    f"layer {layer} field {field!r} must be a non-negative integer",
                )
            counts[field] = value
        if counts["fallback_count"] != 0:
            return _fail(
                None, None, "execution_sites", f"layer {layer} reported a non-zero fallback_count"
            )
        expected = policy[layer]
        if enforce_counts and (counts["fill_count"] != expected["fill_count"] or counts["compute_count"] != expected["compute_count"]):
            return _fail(
                None,
                None,
                "execution_sites",
                f"layer {layer} implementation counts do not match policy",
                expected=dict(expected),
                actual={"fill_count": counts["fill_count"], "compute_count": counts["compute_count"]},
            )
    if seen_layers != set(policy):
        missing = sorted(set(policy) - seen_layers)
        return _fail(None, None, "execution_sites", f"missing execution-site records for layers {missing}")
    return None


def _check_digest(
    trace_id: str, index: int, field: str, golden_digest: Mapping[str, Any], submitted: Any
) -> VerificationOutcome | None:
    if not isinstance(submitted, Mapping) or set(submitted.keys()) != _DIGEST_KEYS:
        return _fail(trace_id, index, field, f"{field} has invalid fields")
    dtype, shape, digest = submitted["dtype"], submitted["shape"], submitted["sha256"]
    if dtype is None or not isinstance(dtype, str):
        return _fail(trace_id, index, field, f"{field}.dtype is null or not a string")
    if dtype != golden_digest["dtype"]:
        return _fail(
            trace_id,
            index,
            f"{field}.dtype",
            "dtype does not match the frozen reference",
            expected=golden_digest["dtype"],
            actual=dtype,
        )
    if (
        shape is None
        or not isinstance(shape, list)
        or any(isinstance(d, bool) or not isinstance(d, int) for d in shape)
    ):
        return _fail(trace_id, index, field, f"{field}.shape is null or malformed")
    if list(shape) != list(golden_digest["shape"]):
        return _fail(
            trace_id,
            index,
            f"{field}.shape",
            "shape does not match the frozen reference",
            expected=golden_digest["shape"],
            actual=shape,
        )
    if digest is None or not is_sha256_hex(digest):
        return _fail(trace_id, index, field, f"{field}.sha256 is null or malformed")
    if digest != golden_digest["sha256"]:
        return _fail(
            trace_id,
            index,
            f"{field}.sha256",
            "digest does not match the frozen reference",
            expected=golden_digest["sha256"],
            actual=digest,
        )
    return None


def _check_hash_field(
    trace_id: str, index: int, field: str, golden_value: str, submitted: Any
) -> VerificationOutcome | None:
    if submitted is None or not is_sha256_hex(submitted):
        return _fail(trace_id, index, field, f"{field} is null or malformed")
    if submitted != golden_value:
        return _fail(
            trace_id,
            index,
            field,
            f"{field} does not match the frozen reference",
            expected=golden_value,
            actual=submitted,
        )
    return None


def _check_step(
    trace_id: str,
    index: int,
    golden_step: Mapping[str, Any],
    submitted_step: Any,
    check_recurrent_state: bool,
) -> VerificationOutcome | None:
    if not isinstance(submitted_step, Mapping) or set(submitted_step.keys()) != _SUBMISSION_STEP_KEYS:
        return _fail(trace_id, index, "step", "step submission has invalid fields")
    step_number = submitted_step["step"]
    if isinstance(step_number, bool) or not isinstance(step_number, int) or step_number != index:
        return _fail(trace_id, index, "step", "step index does not match the expected position")
    for field in ("token_id_in", "token_id_out"):
        value = submitted_step[field]
        if value is None or isinstance(value, bool) or not isinstance(value, int):
            return _fail(trace_id, index, field, f"{field} is null or not an integer")
        if value != golden_step[field]:
            return _fail(
                trace_id,
                index,
                field,
                f"{field} does not match the frozen reference",
                expected=golden_step[field],
                actual=value,
            )
    for field in ("logits", "final_hidden"):
        result = _check_digest(trace_id, index, field, golden_step[field], submitted_step[field])
        if result is not None:
            return result
    result = _check_hash_field(
        trace_id, index, "routes_sha256", golden_step["routes_sha256"], submitted_step["routes_sha256"]
    )
    if result is not None:
        return result
    if check_recurrent_state:
        for field in _RECURRENT_STATE_FIELDS:
            result = _check_hash_field(trace_id, index, field, golden_step[field], submitted_step[field])
            if result is not None:
                return result
    return None


def _check_trace(
    trace_id: str,
    golden_trace: Mapping[str, Any],
    submitted_trace: Any,
    step_count: int,
    check_recurrent_state: bool,
) -> VerificationOutcome | None:
    if not isinstance(submitted_trace, Mapping) or set(submitted_trace.keys()) != _SUBMISSION_TRACE_KEYS:
        return _fail(trace_id, None, "trace", "trace submission has invalid fields")
    if submitted_trace["reset_confirmed"] is not True:
        return _fail(
            trace_id, None, "reset_confirmed", "attention state reset was not confirmed empty before this trace"
        )
    submitted_ids = submitted_trace["input_token_ids"]
    if (
        not isinstance(submitted_ids, list)
        or any(isinstance(v, bool) or not isinstance(v, int) for v in submitted_ids)
        or list(submitted_ids) != list(golden_trace["input_token_ids"])
    ):
        return _fail(
            trace_id, None, "input_token_ids", "supplied token prefix was not consumed exactly and in order"
        )
    steps = submitted_trace["generated_steps"]
    if not isinstance(steps, list) or len(steps) != step_count:
        return _fail(trace_id, None, "generated_steps", f"expected exactly {step_count} generated steps")
    golden_steps = golden_trace["generated_steps"]
    for index in range(step_count):
        result = _check_step(trace_id, index, golden_steps[index], steps[index], check_recurrent_state)
        if result is not None:
            return result
    return None


def verify(
    golden_suite: Any,
    submission: Mapping[str, Any],
    *,
    required_trace_ids: Sequence[str],
    steps_per_trace: Mapping[str, int],
    check_recurrent_state: bool,
    layer_policy: Mapping[int, Mapping[str, int]],
    enforce_execution_counts: bool = True,
) -> VerificationOutcome:
    """Fail-closed comparison of one candidate submission against a golden suite.

    Stops and reports the first divergence. Only ``.public_view()`` on the
    result is safe to hand to a coding agent; ``.trusted_diagnostics`` may
    include held-out expected digests.
    """
    _require_golden_suite(golden_suite)
    required_ids = _require_unique_trace_ids(required_trace_ids)
    policy = _require_layer_policy(layer_policy)

    if not isinstance(steps_per_trace, Mapping):
        raise GoldenVerificationError("steps_per_trace must be a mapping of trace_id to step count")
    for trace_id in required_ids:
        if trace_id not in golden_suite.traces:
            raise GoldenVerificationError(f"required_trace_ids references unknown trace: {trace_id!r}")
        if trace_id not in steps_per_trace:
            raise GoldenVerificationError(f"steps_per_trace is missing an entry for {trace_id!r}")
        count = steps_per_trace[trace_id]
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise GoldenVerificationError(f"steps_per_trace[{trace_id!r}] must be a positive integer")
        available = len(golden_suite.traces[trace_id]["generated_steps"])
        if count > available:
            raise GoldenVerificationError(
                f"steps_per_trace[{trace_id!r}]={count} exceeds the {available} steps recorded in the golden suite"
            )

    if not isinstance(submission, Mapping):
        return _fail(None, None, "submission", "candidate submission must be an object")

    submitted_keys = set(submission.keys())
    if submitted_keys != _SUBMISSION_KEYS:
        missing = sorted(_SUBMISSION_KEYS - submitted_keys)
        extra = sorted(submitted_keys - _SUBMISSION_KEYS)
        return _fail(
            None, None, "submission", f"submission has invalid top-level fields (missing={missing}, extra={extra})"
        )

    if submission["suite_root"] != golden_suite.suite_root:
        return _fail(
            None,
            None,
            "suite_root",
            "candidate ran against a stale or mismatched golden suite",
            expected=golden_suite.suite_root,
            actual=submission["suite_root"],
        )

    identity_result = _check_identity(golden_suite.oracle_manifest, submission["identity"])
    if identity_result is not None:
        return identity_result

    if submission["fallback_used"] is not False:
        return _fail(
            None, None, "fallback", "fallback was observed, or the fallback flag is missing or non-boolean"
        )

    execution_result = _check_execution_sites(
        submission["execution_sites"], policy,
        enforce_counts=enforce_execution_counts,
    )
    if execution_result is not None:
        return execution_result

    traces_submission = submission["traces"]
    if not isinstance(traces_submission, Mapping):
        return _fail(None, None, "traces", "traces must be an object keyed by trace_id")
    submitted_trace_ids = set(traces_submission.keys())
    if submitted_trace_ids != set(required_ids):
        missing = sorted(set(required_ids) - submitted_trace_ids)
        extra = sorted(submitted_trace_ids - set(required_ids))
        return _fail(
            None, None, "traces", f"trace set mismatch (missing={missing}, extra={extra})"
        )

    for trace_id in required_ids:
        result = _check_trace(
            trace_id,
            golden_suite.traces[trace_id],
            traces_submission[trace_id],
            steps_per_trace[trace_id],
            check_recurrent_state,
        )
        if result is not None:
            return result

    return VerificationOutcome(
        passed=True,
        failure=None,
        trusted_diagnostics=MappingProxyType(
            {"suite_root": golden_suite.suite_root, "checked_traces": tuple(required_ids)}
        ),
    )


def verify_attested(
    golden_suite: Any,
    submission: Mapping[str, Any],
    *,
    expected_candidate_identity: Mapping[str, Any],
    required_trace_ids: Sequence[str],
    steps_per_trace: Mapping[str, int],
    check_recurrent_state: bool,
    layer_policy: Mapping[int, Mapping[str, int]],
    enforce_execution_counts: bool = True,
) -> VerificationOutcome:
    """Verify outputs plus an independently computed candidate identity.

    ``identity`` in the existing wire document remains the immutable oracle
    runtime/checkpoint identity.  The candidate's commit, source, native
    binary, loaded-module set, launch configuration, and dirty state are
    separate and are compared with values computed by trusted orchestration.
    This avoids the previous impossible contract where a modified candidate
    had to claim the oracle's source fingerprint.
    """
    if not isinstance(expected_candidate_identity, Mapping):
        raise GoldenVerificationError("expected_candidate_identity must be a mapping")
    if set(expected_candidate_identity) != CANDIDATE_IDENTITY_FIELDS:
        raise GoldenVerificationError(
            "expected_candidate_identity has invalid fields"
        )
    if not isinstance(submission, Mapping):
        return _fail(None, None, "submission", "candidate submission must be an object")
    if "candidate_identity" not in submission:
        return _fail(
            None, None, "candidate_identity", "candidate identity attestation is missing"
        )
    actual_identity = submission["candidate_identity"]
    if not isinstance(actual_identity, Mapping):
        return _fail(
            None, None, "candidate_identity", "candidate identity must be an object"
        )
    if set(actual_identity) != CANDIDATE_IDENTITY_FIELDS:
        return _fail(
            None, None, "candidate_identity", "candidate identity has invalid fields"
        )
    for field in sorted(CANDIDATE_IDENTITY_FIELDS):
        actual = actual_identity[field]
        expected = expected_candidate_identity[field]
        if actual is None or actual != expected:
            return _fail(
                None,
                None,
                f"candidate_identity.{field}",
                "candidate identity does not match trusted launch attestation",
                expected=expected,
                actual=actual,
            )
    if actual_identity["candidate_git_dirty"] is not False:
        return _fail(
            None,
            None,
            "candidate_identity.candidate_git_dirty",
            "candidate worktree must be clean",
        )

    legacy_submission = dict(submission)
    del legacy_submission["candidate_identity"]
    return verify(
        golden_suite,
        legacy_submission,
        required_trace_ids=required_trace_ids,
        steps_per_trace=steps_per_trace,
        check_recurrent_state=check_recurrent_state,
        layer_policy=layer_policy,
        enforce_execution_counts=enforce_execution_counts,
    )


def verify_promotion(
    golden_suite: Any, submission: Mapping[str, Any], *, layer_policy: Mapping[int, Mapping[str, int]]
) -> VerificationOutcome:
    """All traces in the golden suite, at their full recorded step depth, with recurrent state checked."""
    _require_golden_suite(golden_suite)
    trace_ids = tuple(sorted(golden_suite.traces))
    steps_per_trace = {tid: len(golden_suite.traces[tid]["generated_steps"]) for tid in trace_ids}
    return verify(
        golden_suite,
        submission,
        required_trace_ids=trace_ids,
        steps_per_trace=steps_per_trace,
        check_recurrent_state=True,
        layer_policy=layer_policy,
        # Dispatch topology is diagnostic; exact protected observables and
        # zero fallback are the promotion invariants.  This allows valid
        # coalescing/persistent-bank candidates to change fill/compute counts.
        enforce_execution_counts=False,
    )


def verify_fast(
    golden_suite: Any,
    submission: Mapping[str, Any],
    *,
    fast_trace_ids: Sequence[str],
    layer_policy: Mapping[int, Mapping[str, int]],
    steps_per_trace: int = FAST_STEP_COUNT,
    enforce_execution_counts: bool = False,
) -> VerificationOutcome:
    """A small subset of traces at reduced step depth.

    Dispatch/fill counts are diagnostic by default because fast validation is
    also used to screen coalesced and persistent-bank candidates.  Callers
    doing a strict topology diagnostic can opt back in explicitly; protected
    observables and fallback checks remain enforced either way.
    """
    if isinstance(steps_per_trace, bool) or not isinstance(steps_per_trace, int) or steps_per_trace <= 0:
        raise GoldenVerificationError("steps_per_trace must be a positive integer")
    ids = _require_unique_trace_ids(fast_trace_ids)
    return verify(
        golden_suite,
        submission,
        required_trace_ids=ids,
        steps_per_trace={tid: steps_per_trace for tid in ids},
        check_recurrent_state=False,
        layer_policy=layer_policy,
        enforce_execution_counts=enforce_execution_counts,
    )


def candidate_result_root(submission: Mapping[str, Any]) -> str:
    if not isinstance(submission, Mapping):
        raise GoldenVerificationError("submission must be an object to compute its result root")
    return hashlib.sha256(canonical_json_bytes(submission)).hexdigest()


def verify_reproducible(
    golden_suite: Any,
    submission_a: Mapping[str, Any],
    submission_b: Mapping[str, Any],
    *,
    required_trace_ids: Sequence[str],
    steps_per_trace: Mapping[str, int],
    check_recurrent_state: bool,
    layer_policy: Mapping[int, Mapping[str, int]],
) -> VerificationOutcome:
    """Two consecutive candidate runs must both pass and produce identical results."""
    outcome_a = verify(
        golden_suite,
        submission_a,
        required_trace_ids=required_trace_ids,
        steps_per_trace=steps_per_trace,
        check_recurrent_state=check_recurrent_state,
        layer_policy=layer_policy,
    )
    if not outcome_a.passed:
        return outcome_a
    outcome_b = verify(
        golden_suite,
        submission_b,
        required_trace_ids=required_trace_ids,
        steps_per_trace=steps_per_trace,
        check_recurrent_state=check_recurrent_state,
        layer_policy=layer_policy,
    )
    if not outcome_b.passed:
        return outcome_b
    root_a = candidate_result_root(submission_a)
    root_b = candidate_result_root(submission_b)
    if root_a != root_b:
        return _fail(
            None,
            None,
            "reproducibility",
            "two consecutive candidate verification runs produced different results",
            expected=root_a,
            actual=root_b,
        )
    return outcome_b


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise GoldenVerificationError(f"duplicate key in candidate submission JSON: {key!r}")
        result[key] = value
    return result


def load_submission_json(text: str) -> Mapping[str, Any]:
    """Parse a candidate submission, rejecting duplicate JSON object keys at any depth."""
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise GoldenVerificationError(f"malformed candidate submission JSON: {exc}") from exc
