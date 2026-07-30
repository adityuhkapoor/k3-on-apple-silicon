"""Strict adapters between warm ``golden_trace`` responses and golden suites."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

from . import storage


class WarmIntegrationError(ValueError):
    pass


_STEP_FIELDS = {
    "step",
    "token_id_in",
    "token_id_out",
    "logits",
    "final_hidden",
    "routes_sha256",
    "kda_state_root_sha256",
    "mla_state_root_sha256",
}


def _result(response: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(response, Mapping) or response.get("ok") is not True:
        raise WarmIntegrationError("warm trace response did not succeed")
    result = response.get("result")
    if not isinstance(result, Mapping):
        raise WarmIntegrationError("warm trace response has no result object")
    return result


def trace_record_from_response(
    trace_id: str,
    input_token_ids: Sequence[int],
    response: Mapping[str, Any],
) -> dict[str, Any]:
    result = _result(response)
    ids = list(input_token_ids)
    if result.get("input_token_ids") != ids:
        raise WarmIntegrationError("worker returned a different input prefix")
    if result.get("consumed_prefix_token_ids") != ids:
        raise WarmIntegrationError("worker did not consume the complete prefix in order")
    if result.get("reset_confirmed") is not True:
        raise WarmIntegrationError("worker did not confirm an empty-state reset")
    steps = result.get("generated_steps")
    if not isinstance(steps, list) or not steps:
        raise WarmIntegrationError("worker returned no generated steps")
    normalized_steps = []
    for index, step in enumerate(steps):
        if not isinstance(step, Mapping) or set(step) != _STEP_FIELDS:
            raise WarmIntegrationError(f"generated step {index} has invalid fields")
        if step.get("step") != index:
            raise WarmIntegrationError(f"generated step {index} has an invalid index")
        normalized_steps.append(deepcopy(dict(step)))
    return {
        "trace_id": trace_id,
        "input_token_ids": ids,
        "input_token_ids_sha256": storage.hash_token_ids(ids),
        "reset_state": True,
        "generated_steps": normalized_steps,
    }


def candidate_submission_from_responses(
    *,
    golden_suite: Any,
    candidate_identity: Mapping[str, Any],
    trace_responses: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if set(trace_responses) != set(golden_suite.traces):
        raise WarmIntegrationError("candidate response trace set does not match the suite")
    traces = {}
    common_sites = None
    fallback_used = False
    for trace_id in sorted(golden_suite.traces):
        golden_trace = golden_suite.traces[trace_id]
        response = trace_responses[trace_id]
        record = trace_record_from_response(
            trace_id, golden_trace["input_token_ids"], response
        )
        traces[trace_id] = {
            "input_token_ids": record["input_token_ids"],
            "reset_confirmed": True,
            "generated_steps": record["generated_steps"],
        }
        result = _result(response)
        sites = result.get("execution_sites")
        if not isinstance(sites, list):
            raise WarmIntegrationError("worker omitted execution-site telemetry")
        if common_sites is None:
            common_sites = deepcopy(sites)
        elif sites != common_sites:
            raise WarmIntegrationError("execution-site telemetry differs between traces")
        if result.get("fallback_used") is not False:
            fallback_used = True
    return {
        "suite_root": golden_suite.suite_root,
        "identity": {
            field: golden_suite.oracle_manifest[field]
            for field in storage.ORACLE_IDENTITY_FIELDS
        },
        "candidate_identity": dict(candidate_identity),
        "fallback_used": fallback_used,
        "execution_sites": common_sites or [],
        "traces": traces,
    }
