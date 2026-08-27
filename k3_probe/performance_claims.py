"""Pure, fail-closed semantic validation for performance claims.

This module intentionally has no dependency on model execution, MLX, benchmark
runners, or evidence files.  A claim is reportable only when its raw coordinator
records support the semantic facts asserted by the claim.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any, Mapping


CLAIM_TYPES = frozenset({
    "sustained_decode", "hot_single_token_diagnostic", "prefill",
    "speculative_upper_bound", "operator_microbenchmark",
})
_MISSING = object()
_MAX_SAFE_INT = 2**63 - 1


def _error(errors: list[dict[str, str]], code: str, message: str) -> None:
    errors.append({"code": code, "message": message})


def _mapping(value: Any, name: str, errors: list[dict[str, str]]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _error(errors, f"missing_or_invalid_{name}", f"{name} must be an object")
        return {}
    return value


def _required(mapping: Mapping[str, Any], key: str, section: str, errors: list[dict[str, str]]) -> Any:
    value = mapping.get(key, _MISSING)
    if value is _MISSING:
        _error(errors, f"missing_{section}_{key}", f"{section}.{key} is required")
    return value


def _boolean(value: Any, name: str, errors: list[dict[str, str]], *, required: bool = True) -> bool | None:
    if value is _MISSING:
        if required:
            _error(errors, f"missing_{name.replace('.', '_')}", f"{name} is required")
        return None
    if type(value) is not bool:
        _error(errors, f"invalid_boolean_{name.replace('.', '_')}", f"{name} must be a boolean")
        return None
    return value


def _integer(value: Any, name: str, errors: list[dict[str, str]], *, nonnegative: bool = True) -> int | None:
    if value is _MISSING:
        _error(errors, f"missing_{name.replace('.', '_')}", f"{name} is required")
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        _error(errors, f"invalid_integer_{name.replace('.', '_')}", f"{name} must be an integer")
        return None
    if nonnegative and value < 0:
        _error(errors, f"negative_{name.replace('.', '_')}", f"{name} must be nonnegative")
        return None
    if abs(value) > _MAX_SAFE_INT:
        _error(errors, f"integer_overflow_{name.replace('.', '_')}", f"{name} is outside the safe integer range")
        return None
    return value


def _number(value: Any, name: str, errors: list[dict[str, str]], *, positive: bool = False) -> float | None:
    if value is _MISSING:
        _error(errors, f"missing_{name.replace('.', '_')}", f"{name} is required")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _error(errors, f"invalid_number_{name.replace('.', '_')}", f"{name} must be finite numeric")
        return None
    try:
        result = float(value)
    except (OverflowError, ValueError):
        result = math.inf
    if not math.isfinite(result):
        _error(errors, f"invalid_number_{name.replace('.', '_')}", f"{name} must be finite numeric")
        return None
    if (positive and result <= 0) or (not positive and result < 0):
        adjective = "positive" if positive else "nonnegative"
        _error(errors, f"invalid_value_{name.replace('.', '_')}", f"{name} must be {adjective}")
        return None
    return result


def _text(value: Any, name: str, errors: list[dict[str, str]]) -> str | None:
    if not isinstance(value, str) or not value.strip():
        _error(errors, f"invalid_{name.replace('.', '_')}", f"{name} must be a non-empty string")
        return None
    return value


def _list(value: Any, name: str, errors: list[dict[str, str]]) -> list[Any] | None:
    if not isinstance(value, list):
        _error(errors, f"missing_or_invalid_{name.replace('.', '_')}", f"{name} must be a list")
        return None
    return value


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def _class_contradictions(document: Mapping[str, Any], claim_type: str, errors: list[dict[str, str]]) -> None:
    class_fields = {
        "prefill": "prefill",
        "speculative": "speculative_upper_bound",
        "draft": "speculative_upper_bound",
        "operator": "operator_microbenchmark",
    }
    for key, owner in class_fields.items():
        if key in document and claim_type != owner and document[key] not in (None, {}):
            _error(errors, "contradictory_claim_class_fields", f"{key} fields contradict claim_type={claim_type}")
    if claim_type == "sustained_decode":
        forbidden = ("supplied_or_perfect_draft", "perfect_draft", "supplied_draft", "diagnostic", "hot_token_rate", "median_hot_token_rate")
        if any(key in document for key in forbidden):
            _error(errors, "contradictory_claim_class_fields", "diagnostic or draft fields contradict sustained_decode")
        def walk(value: Any, path: str = "") -> None:
            if isinstance(value, Mapping):
                for key, child in value.items():
                    child_path = f"{path}.{key}" if path else str(key)
                    if key in {"perfect_draft", "supplied_draft", "supplied_or_perfect_draft", "known_future_tokens"} and child not in (False, None):
                        _error(errors, "hidden_non_decode_semantics", f"{child_path} contradicts sustained_decode")
                    if key == "teacher_forced" and child is True and child_path != "workload.teacher_forced":
                        _error(errors, "hidden_non_decode_semantics", f"{child_path} contradicts sustained_decode")
                    walk(child, child_path)
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    walk(child, f"{path}[{index}]")
        walk(document)


def _validate_observability(observability: Mapping[str, Any], count: int, tokens: int,
                            errors: list[dict[str, str]]) -> tuple[list[list[float]], list[list[int]]]:
    latencies = _list(observability.get("per_token_latency_ms", _MISSING), "observability.per_token_latency_ms", errors) or []
    chains = _list(observability.get("token_chains", _MISSING), "observability.token_chains", errors) or []
    if len(latencies) != count:
        _error(errors, "latency_session_count_mismatch", "latency data must have one entry per accepted session")
    if len(chains) != count:
        _error(errors, "token_chain_session_count_mismatch", "token-chain data must have one entry per accepted session")
    clean_latencies: list[list[float]] = []
    clean_chains: list[list[int]] = []
    for index in range(max(len(latencies), len(chains))):
        raw_latencies = latencies[index] if index < len(latencies) else []
        raw_chain = chains[index] if index < len(chains) else []
        if not isinstance(raw_latencies, list) or not isinstance(raw_chain, list):
            _error(errors, "invalid_session_observability", f"observability session {index} must contain lists")
            continue
        if len(raw_latencies) != tokens:
            _error(errors, "latency_length_mismatch", f"session {index} latency length must equal declared token count")
        if len(raw_chain) != tokens:
            _error(errors, "token_chain_length_mismatch", f"session {index} token-chain length must equal declared token count")
        values: list[float] = []
        ids: list[int] = []
        for sample in raw_latencies:
            number = _number(sample, f"per_token_latency_ms[{index}]", errors, positive=True)
            if number is not None:
                values.append(number)
        for token in raw_chain:
            integer = _integer(token, f"token_chains[{index}]", errors)
            if integer is not None:
                ids.append(integer)
        clean_latencies.append(values)
        clean_chains.append(ids)
    return clean_latencies, clean_chains


def _validate_raw_sessions(document: Mapping[str, Any], sessions: list[Any], expected: int, tokens: int,
                           latencies: list[list[float]], chains: list[list[int]],
                           errors: list[dict[str, str]],
                           warnings: list[dict[str, str]]) -> tuple[float | None, list[Mapping[str, Any]]]:
    if len(sessions) < expected:
        _error(errors, "missing_raw_session_records", "one raw session record is required for every independent session")
    ids: list[str] = []
    fingerprints: list[str] = []
    accepted: list[Mapping[str, Any]] = []
    for index, raw in enumerate(sessions):
        session = _mapping(raw, f"sessions[{index}]", errors)
        sid = _text(session.get("session_id", _MISSING), f"sessions[{index}].session_id", errors)
        fingerprint = _text(session.get("session_fingerprint", _MISSING), f"sessions[{index}].session_fingerprint", errors)
        if sid is not None: ids.append(sid)
        if fingerprint is not None: fingerprints.append(fingerprint)
        produced = _boolean(session.get("coordinator_produced", _MISSING), f"sessions[{index}].coordinator_produced", errors)
        if produced is not True:
            _error(errors, "session_not_coordinator_produced", f"sessions[{index}] must be coordinator-produced")
        status = _boolean(session.get("accepted", _MISSING), f"sessions[{index}].accepted", errors)
        attempt = _integer(session.get("attempt_index", _MISSING), f"sessions[{index}].attempt_index", errors)
        _integer(session.get("process_id", _MISSING), f"sessions[{index}].process_id", errors)
        _text(session.get("lock_run_id", _MISSING), f"sessions[{index}].lock_run_id", errors)
        start = _integer(session.get("start_monotonic_ns", _MISSING), f"sessions[{index}].start_monotonic_ns", errors)
        end = _integer(session.get("end_monotonic_ns", _MISSING), f"sessions[{index}].end_monotonic_ns", errors)
        wall = _number(session.get("wall_time_ms", _MISSING), f"sessions[{index}].wall_time_ms", errors, positive=True)
        if start is not None and end is not None:
            if end <= start: _error(errors, "non_monotonic_session_wall_time", f"sessions[{index}] end must be after start")
            elif wall is not None and not _close(wall, (end - start) / 1_000_000.0):
                _error(errors, "session_wall_time_mismatch", f"sessions[{index}].wall_time_ms disagrees with monotonic timestamps")
        token_in = _list(session.get("token_ids_in", _MISSING), f"sessions[{index}].token_ids_in", errors) or []
        token_out = _list(session.get("token_ids_out", _MISSING), f"sessions[{index}].token_ids_out", errors) or []
        in_ids, out_ids = [], []
        for token in token_in:
            value = _integer(token, f"sessions[{index}].token_ids_in", errors)
            if value is not None: in_ids.append(value)
        for token in token_out:
            value = _integer(token, f"sessions[{index}].token_ids_out", errors)
            if value is not None: out_ids.append(value)
        if len(out_ids) != tokens or len(in_ids) < tokens:
            _error(errors, "session_token_count_mismatch", f"sessions[{index}] must contain the declared generated token count")
        if len(in_ids) >= tokens and len(out_ids) >= tokens:
            for position in range(tokens - 1):
                if out_ids[position] != in_ids[position + 1]:
                    _error(errors, "autoregressive_continuity", f"sessions[{index}] output token is not the next input token")
                    break
            # Repeated tokens are valid autoregressive behavior (for example
            # whitespace or newline runs).  Continuity, reset events, state
            # roots, and coordinator provenance are the anti-fixture checks;
            # token diversity itself is not evidence of teacher forcing.
        reset_events = _list(session.get("reset_events", _MISSING), f"sessions[{index}].reset_events", errors) or []
        if reset_events: _error(errors, "derived_reset_event", f"sessions[{index}] contains reset events")
        for field in ("state_transition_digests", "exact_comparison_digests"):
            values = _list(session.get(field, _MISSING), f"sessions[{index}].{field}", errors) or []
            if len(values) != tokens:
                _error(errors, "session_evidence_length_mismatch", f"sessions[{index}].{field} must have one record per token")
            if any(_text(value, f"sessions[{index}].{field}", errors) is None for value in values):
                pass
        for field in ("expert_working_set", "cache_state", "environment_before", "environment_after"):
            evidence = _mapping(session.get(field, _MISSING), f"sessions[{index}].{field}", errors)
            if field == "expert_working_set":
                experts = _integer(evidence.get("unique_experts", _MISSING), f"sessions[{index}].expert_working_set.unique_experts", errors)
                if experts is not None and experts <= 0:
                    _error(errors, "invalid_expert_working_set", f"sessions[{index}] must report a positive expert working set")
            elif field == "cache_state":
                _text(evidence.get("kind", _MISSING), f"sessions[{index}].cache_state.kind", errors)
            else:
                _boolean(evidence.get("contaminated", _MISSING), f"sessions[{index}].{field}.contaminated", errors)
                _boolean(evidence.get("exclusive_benchmark_lock", _MISSING), f"sessions[{index}].{field}.exclusive_benchmark_lock", errors)
                _integer(evidence.get("competing_model_processes", _MISSING), f"sessions[{index}].{field}.competing_model_processes", errors)
                _number(evidence.get("swap_growth_bytes", _MISSING), f"sessions[{index}].{field}.swap_growth_bytes", errors)
        if status is True: accepted.append(session)
    if len(ids) != len(set(ids)): _error(errors, "duplicate_session_ids", "raw session IDs must be unique")
    if len(fingerprints) != len(set(fingerprints)): _error(errors, "duplicate_session_fingerprints", "raw session fingerprints must be unique")
    if len(accepted) != expected: _error(errors, "accepted_session_count_mismatch", "accepted raw sessions must equal independent_sessions")
    durations = []
    for index, session in enumerate(accepted):
        wall = _number(session.get("wall_time_ms", _MISSING), f"accepted_session[{index}].wall_time_ms", errors, positive=True)
        if wall is None: continue
        if index >= len(latencies) or len(latencies[index]) != tokens: continue
        if index >= len(chains) or chains[index] != session.get("token_ids_out", [])[:tokens]:
            _error(errors, "token_chain_raw_mismatch", f"accepted session {index} token chain disagrees with raw token_ids_out")
        sample_total = math.fsum(latencies[index])
        if not math.isfinite(sample_total) or sample_total <= 0:
            _error(errors, "invalid_latency_total", f"accepted session {index} latency total must be finite and positive")
        # Per-token samples may be inclusive in a pipelined implementation,
        # so their sum is not an invariant of wall time.  Wall time is the
        # authoritative throughput denominator; retain a diagnostic warning
        # when samples are non-additive instead of rejecting a valid overlap.
        if not _close(sample_total, wall):
            warnings.append({
                "code": "latency_samples_non_additive",
                "message": f"accepted session {index} per-token samples do not sum to wall time; wall time is authoritative",
            })
        durations.append(wall)
    if len(durations) != expected: return None, accepted
    try:
        total_ms = math.fsum(durations)
        rate = (expected * tokens * 1000.0) / total_ms
    except (OverflowError, ZeroDivisionError):
        rate = 0.0
    if not math.isfinite(rate) or rate <= 0:
        _error(errors, "invalid_recomputed_throughput", "recomputed throughput must be finite and strictly positive")
        return None, accepted
    return rate, accepted


def _validate_attempt_ledger(document: Mapping[str, Any], sessions: list[Mapping[str, Any]], errors: list[dict[str, str]]) -> None:
    policy = _mapping(document.get("acceptance_policy", _MISSING), "acceptance_policy", errors)
    _text(policy.get("name", _MISSING), "acceptance_policy.name", errors)
    _text(policy.get("version", _MISSING), "acceptance_policy.version", errors)
    before = _boolean(policy.get("declared_before_timing", _MISSING), "acceptance_policy.declared_before_timing", errors)
    if before is not True: _error(errors, "acceptance_policy_timing_order", "acceptance policy must be declared before timing")
    ledger = _list(document.get("attempt_ledger", _MISSING), "attempt_ledger", errors) or []
    if not ledger: _error(errors, "missing_attempt_ledger", "every attempted session must appear in the attempt ledger")
    expected_indexes = list(range(len(ledger)))
    seen_indexes, seen_ids = [], []
    session_by_id = {s.get("session_id"): s for s in sessions}
    for index, raw in enumerate(ledger):
        entry = _mapping(raw, f"attempt_ledger[{index}]", errors)
        attempt = _integer(entry.get("attempt_index", _MISSING), f"attempt_ledger[{index}].attempt_index", errors)
        sid = _text(entry.get("session_id", _MISSING), f"attempt_ledger[{index}].session_id", errors)
        status = entry.get("status", _MISSING)
        if status not in {"accepted", "rejected"}:
            _error(errors, "invalid_attempt_status", f"attempt_ledger[{index}].status must be accepted or rejected")
        if status == "rejected": _text(entry.get("reason", _MISSING), f"attempt_ledger[{index}].reason", errors)
        if attempt is not None: seen_indexes.append(attempt)
        if sid is not None: seen_ids.append(sid)
        if sid not in session_by_id: _error(errors, "ledger_unknown_session", f"attempt_ledger[{index}] references no raw session")
        else:
            linked = session_by_id[sid]
            if linked.get("attempt_index") != attempt:
                _error(errors, "ledger_attempt_mismatch", f"attempt_ledger[{index}] attempt_index disagrees with raw session")
            if status in {"accepted", "rejected"} and linked.get("accepted") != (status == "accepted"):
                _error(errors, "ledger_status_mismatch", f"attempt_ledger[{index}] status disagrees with raw session")
    if seen_indexes != expected_indexes: _error(errors, "incomplete_attempt_ledger", "attempt ledger must be complete and ordered")
    if len(seen_ids) != len(set(seen_ids)) or len(seen_ids) != len(sessions):
        _error(errors, "incomplete_attempt_ledger", "each raw session must appear exactly once in the attempt ledger")


def _validate_sustained(document: Mapping[str, Any], errors: list[dict[str, str]], warnings: list[dict[str, str]]) -> float | None:
    workload = _mapping(document.get("workload", _MISSING), "workload", errors)
    correctness = _mapping(document.get("correctness", _MISSING), "correctness", errors)
    environment = _mapping(document.get("environment", _MISSING), "environment", errors)
    observability = _mapping(document.get("observability", _MISSING), "observability", errors)
    metrics = _mapping(document.get("metrics", _MISSING), "metrics", errors)
    schema = _text(document.get("schema_version", _MISSING), "schema_version", errors)
    if schema is not None and schema != "1": _error(errors, "unsupported_schema_version", "schema_version must be \"1\"")
    required_workload_values = {
        "autoregressive": True, "teacher_forced": False, "known_future_tokens": False,
        "state_continuous": True, "reset_between_tokens": False, "full_depth": True,
    }
    for field, required_value in required_workload_values.items():
        value = _boolean(_required(workload, field, "workload", errors), f"workload.{field}", errors)
        if value is not None and value != required_value:
            _error(errors, f"sustained_gate_{field}", f"workload.{field} does not satisfy sustained_decode gate")
    # Repeated token IDs are legal in genuine autoregressive text (for
    # example punctuation or common words).  Continuity, reset, and token
    # chain evidence establish the workload semantics; repetition alone is
    # not evidence of teacher forcing and must remain diagnostic only.
    repeated = workload.get("same_input_token_repeated", _MISSING)
    if repeated is not _MISSING:
        _boolean(repeated, "workload.same_input_token_repeated", errors)
    tokens = _integer(_required(workload, "consecutive_tokens_per_session", "workload", errors), "workload.consecutive_tokens_per_session", errors)
    expected = _integer(_required(workload, "independent_sessions", "workload", errors), "workload.independent_sessions", errors)
    if tokens is not None:
        if tokens < 16: _error(errors, "insufficient_consecutive_tokens", "each session must contain at least 16 consecutive generated tokens")
        elif tokens < 64: warnings.append({"code": "short_sustained_session", "message": "16–63 tokens are accepted but 64 or more is recommended"})
    if expected is not None and expected < 3: _error(errors, "insufficient_independent_sessions", "at least three independent sessions are required")
    for field in ("exact", "token_chain", "logits", "routes", "kda_state", "mla_state"):
        value = _boolean(_required(correctness, field, "correctness", errors), f"correctness.{field}", errors)
        if value is not None and not value: _error(errors, f"correctness_{field}", f"correctness.{field} does not satisfy sustained_decode gate")
    fallback = _boolean(_required(correctness, "fallback_used", "correctness", errors), "correctness.fallback_used", errors)
    if fallback is True: _error(errors, "correctness_fallback_used", "fallback_used must be false")
    lock = _boolean(_required(environment, "exclusive_benchmark_lock", "environment", errors), "environment.exclusive_benchmark_lock", errors)
    contaminated = _boolean(_required(environment, "contaminated", "environment", errors), "environment.contaminated", errors)
    if lock is False: _error(errors, "environment_exclusive_benchmark_lock", "exclusive benchmark lock must be held")
    if contaminated is True: _error(errors, "environment_contaminated", "benchmark must not be contaminated")
    competing = _integer(_required(environment, "competing_model_processes", "environment", errors), "environment.competing_model_processes", errors)
    swap = _number(_required(environment, "swap_growth_bytes", "environment", errors), "environment.swap_growth_bytes", errors)
    if competing is not None and competing != 0: _error(errors, "competing_model_processes", "no competing model processes may exist")
    if swap is not None and swap != 0: _error(errors, "swap_growth", "swap growth must be zero")
    _text(_required(environment, "source_fingerprint", "environment", errors), "environment.source_fingerprint", errors)
    _text(_required(environment, "checkpoint_fingerprint", "environment", errors), "environment.checkpoint_fingerprint", errors)
    if expected is None or tokens is None: return None
    latencies, chains = _validate_observability(observability, expected, tokens, errors)
    for field in ("expert_working_set_reported", "cache_state_reported"):
        reported = _boolean(_required(observability, field, "observability", errors), f"observability.{field}", errors)
        if reported is not True: _error(errors, f"missing_{field}", f"{field} must be true")
    if metrics.get("aggregate_method") != "total_tokens_over_total_wall_time": _error(errors, "invalid_aggregate_method", "sustained throughput must use total_tokens_over_total_wall_time")
    supplied = _number(_required(metrics, "tokens_per_second", "metrics", errors), "metrics.tokens_per_second", errors, positive=True)
    sessions = _list(document.get("sessions", _MISSING), "sessions", errors) or []
    raw_rate, accepted = _validate_raw_sessions(
        document, sessions, expected, tokens, latencies, chains, errors, warnings
    )
    _validate_attempt_ledger(document, sessions, errors)
    if raw_rate is not None and supplied is not None and not _close(supplied, raw_rate): _error(errors, "throughput_recomputation_mismatch", "supplied tokens_per_second does not match raw monotonic wall time")
    # Convenience booleans are display-only: the raw records establish these facts.
    derived_continuous = bool(accepted) and not any(s.get("reset_events") for s in accepted)
    derived_repeated = any(
        len(s.get("token_ids_out", [])) >= tokens and len(set(s.get("token_ids_out", [])[:tokens])) == 1
        for s in accepted
    )
    derived_expert = bool(accepted) and all(isinstance(s.get("expert_working_set"), Mapping) and s["expert_working_set"].get("unique_experts", 0) > 0 for s in accepted)
    derived_cache = bool(accepted) and all(isinstance(s.get("cache_state"), Mapping) and bool(s["cache_state"].get("kind")) for s in accepted)
    derived_clean = bool(accepted) and all(
        isinstance(s.get("environment_before"), Mapping) and isinstance(s.get("environment_after"), Mapping)
        and s["environment_before"].get("exclusive_benchmark_lock") is True
        and s["environment_after"].get("exclusive_benchmark_lock") is True
        and s["environment_before"].get("contaminated") is False
        and s["environment_after"].get("contaminated") is False
        and s["environment_before"].get("competing_model_processes") == 0
        and s["environment_after"].get("competing_model_processes") == 0
        and s["environment_after"].get("swap_growth_bytes", 1) <= s["environment_before"].get("swap_growth_bytes", 0)
        for s in accepted
    )
    if workload.get("state_continuous") is not _MISSING and type(workload.get("state_continuous")) is bool and workload["state_continuous"] != derived_continuous:
        _error(errors, "contradictory_derived_continuity", "workload.state_continuous contradicts raw state evidence")
    if type(workload.get("reset_between_tokens")) is bool and workload["reset_between_tokens"] != (not derived_continuous):
        _error(errors, "contradictory_derived_reset", "workload.reset_between_tokens contradicts raw reset evidence")
    if type(workload.get("same_input_token_repeated")) is bool and workload["same_input_token_repeated"] != derived_repeated:
        _error(errors, "contradictory_derived_repetition", "workload.same_input_token_repeated contradicts raw token evidence")
    if observability.get("expert_working_set_reported") is True and not derived_expert: _error(errors, "derived_expert_working_set", "raw expert working-set evidence is incomplete")
    if observability.get("cache_state_reported") is True and not derived_cache: _error(errors, "derived_cache_state", "raw cache-state evidence is incomplete")
    if not derived_clean: _error(errors, "derived_environment", "raw pre/post environment evidence does not establish a clean run")
    return raw_rate


def _validate_non_decode(document: Mapping[str, Any], claim_type: str, errors: list[dict[str, str]]) -> None:
    schema = _text(document.get("schema_version", _MISSING), "schema_version", errors)
    if schema is not None and schema != "1": _error(errors, "unsupported_schema_version", "schema_version must be \"1\"")
    metrics = document.get("metrics", {})
    if not isinstance(metrics, Mapping):
        _error(errors, "invalid_metrics", "metrics must be an object")
    else:
        for key, value in metrics.items():
            try:
                numeric = float(value) if not isinstance(value, bool) and isinstance(value, (int, float)) else math.nan
            except (OverflowError, ValueError):
                numeric = math.nan
            if not math.isfinite(numeric) or numeric < 0:
                _error(errors, "invalid_non_decode_metric", f"metrics.{key} must be finite nonnegative numeric")
    if claim_type == "hot_single_token_diagnostic":
        workload = _mapping(document.get("workload", _MISSING), "workload", errors)
        tokens = _integer(workload.get("consecutive_tokens_per_session", _MISSING), "workload.consecutive_tokens_per_session", errors)
        reset = _boolean(workload.get("reset_between_tokens", _MISSING), "workload.reset_between_tokens", errors, required=False)
        repeated = _boolean(workload.get("same_input_token_repeated", _MISSING), "workload.same_input_token_repeated", errors, required=False)
        if tokens != 1 and reset is not True and repeated is not True: _error(errors, "invalid_hot_diagnostic_classification", "diagnostic requires one token, reset, or repeated input")
    elif claim_type == "prefill":
        workload = _mapping(document.get("workload", _MISSING), "workload", errors)
        if _boolean(workload.get("teacher_forced", _MISSING), "workload.teacher_forced", errors, required=False) is not True and _boolean(workload.get("known_future_tokens", _MISSING), "workload.known_future_tokens", errors, required=False) is not True: _error(errors, "prefill_requires_known_tokens", "prefill requires teacher_forced or known_future_tokens")
        correctness = _mapping(document.get("correctness", _MISSING), "correctness", errors)
        comparisons = _integer(correctness.get("exact_comparisons", _MISSING), "exact_comparisons", errors)
        if comparisons is not None and comparisons < 2: _error(errors, "insufficient_prefill_comparisons", "prefill requires at least two exact compared runs")
        metrics = document.get("metrics") or {}
        metric_keys = ("prompt_tokens_per_second", "time_to_first_token_ms", "prefill_seconds")
        if not any(key in metrics for key in metric_keys):
            _error(errors, "missing_prefill_metric", "prefill requires an explicit metric")
        for key in metric_keys:
            if key in metrics: _number(metrics[key], f"metrics.{key}", errors, positive=True)
    elif claim_type == "speculative_upper_bound":
        speculative = _mapping(document.get("speculative", _MISSING), "speculative", errors)
        if _boolean(speculative.get("supplied_or_perfect_draft", _MISSING), "speculative.supplied_or_perfect_draft", errors) is not True or _boolean(speculative.get("exact_target_verification", _MISSING), "speculative.exact_target_verification", errors) is not True: _error(errors, "invalid_speculative_upper_bound", "speculative claim requires supplied/perfect draft and exact target verification")
    elif claim_type == "operator_microbenchmark":
        operator = _mapping(document.get("operator", _MISSING), "operator", errors)
        _text(operator.get("identity", _MISSING), "operator.identity", errors)
        for field in ("captured_real_input", "reference_comparison"):
            if _boolean(operator.get(field, _MISSING), f"operator.{field}", errors) is not True: _error(errors, f"operator_{field}", f"operator.{field} must be true")
        if _boolean(document.get("fallback_used", _MISSING), "fallback_used", errors) is not False: _error(errors, "operator_fallback_used", "operator microbenchmark cannot use fallback")


def _trusted(attestation: Any) -> bool:
    if callable(attestation):
        try: return bool(attestation())
        except Exception: return False
    if not isinstance(attestation, Mapping):
        return False
    if attestation.get("verified") is not True or attestation.get("coordinator") is not True:
        return False
    # New coordinator callers must provide invocation-boundary identity
    # attestation.  Preserve the two-key form for model-free compatibility
    # with older diagnostic callers; it is never used by the coordinator.
    for key in ("process_id_match", "lock_run_id_match"):
        if key in attestation and attestation.get(key) is not True:
            return False
    return True


def validate_performance_claim(document: Mapping[str, Any], *, trusted_evidence: Any = None) -> dict[str, Any]:
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    if not isinstance(document, Mapping):
        return {"valid": False, "claim_type": None, "headline_eligible": False, "promotion_eligible": False, "trusted_evidence": False, "classification": "rejected_invalid_document", "recomputed_tokens_per_second": None, "errors": [{"code": "invalid_document", "message": "claim must be an object"}], "warnings": []}
    claim_type = document.get("claim_type", _MISSING)
    if not isinstance(claim_type, str) or claim_type not in CLAIM_TYPES:
        _error(errors, "unknown_claim_type", "claim_type must be exactly one supported claim class")
    recomputed = None
    if claim_type == "sustained_decode":
        _class_contradictions(document, claim_type, errors)
        recomputed = _validate_sustained(document, errors, warnings)
    elif isinstance(claim_type, str) and claim_type in CLAIM_TYPES:
        _class_contradictions(document, claim_type, errors)
        _validate_non_decode(document, claim_type, errors)
    valid = not errors
    trusted = _trusted(trusted_evidence)
    # Raw JSON can be internally consistent while still being self-authored.
    # Neither a public headline nor promotion is allowed until the benchmark
    # coordinator independently attests to the evidence boundary.
    headline = valid and claim_type == "sustained_decode" and trusted
    promotion = headline
    return {"valid": valid, "claim_type": None if claim_type is _MISSING else claim_type,
            "headline_eligible": headline, "promotion_eligible": promotion,
            "trusted_evidence": trusted, "classification": ("accepted_" if valid else "rejected_") + (claim_type if isinstance(claim_type, str) else "unknown"),
            "recomputed_tokens_per_second": recomputed, "errors": errors, "warnings": warnings}


def semantic_promotion_check(document: Mapping[str, Any], trusted_evidence: Any = None) -> bool:
    """Backward-compatible integration helper for report/promotion writers."""
    return validate_performance_claim(document, trusted_evidence=trusted_evidence)["promotion_eligible"] is True


# Names used by older report writers during the semantic-envelope rollout.
validate_for_promotion = semantic_promotion_check
semantic_promotion_decision = semantic_promotion_check


validate_claim = validate_performance_claim


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a performance claim JSON document")
    parser.add_argument("artifact")
    parser.add_argument("--require-headline", action="store_true")
    parser.add_argument("--require-promotion", action="store_true")
    args = parser.parse_args()
    try:
        with open(args.artifact, encoding="utf-8") as handle:
            document = json.load(handle)
        result = validate_performance_claim(document)
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({"valid": False, "headline_eligible": False, "promotion_eligible": False, "errors": [{"code": "malformed_artifact", "message": str(exc)}]}, indent=2, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["valid"] or (args.require_headline and not result["headline_eligible"]) or (args.require_promotion and not result["promotion_eligible"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
