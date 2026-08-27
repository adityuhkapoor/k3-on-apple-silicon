"""Correctness-first orchestration for routed-expert experiments."""
from __future__ import annotations

from dataclasses import dataclass
import glob
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .benchmark import benchmark_pair, parse_sweeps
from .correctness import check_case
from .reporting import case_hash, environment_metadata, promotion_decision


def _supports(candidate: Any, case: Mapping[str, Any], config: Mapping[str, Any]) -> tuple[bool, str]:
    supports = getattr(candidate, "supports", None)
    if supports is None:
        return True, ""
    try:
        answer = supports(case, **config)
    except TypeError:
        answer = supports(case)
    if isinstance(answer, tuple):
        return bool(answer[0]), str(answer[1])
    return bool(answer), "" if answer else "unsupported case or configuration"


def load_cases(
    patterns: Iterable[str],
    *,
    checkpoint_root: str | Path,
    allow_external_paths: bool = False,
    record_loader=None,
) -> list[dict[str, Any]]:
    from .capture import load_routed_expert_case
    from .operators.routed_experts import materialize_case

    paths = sorted({path for pattern in patterns for path in glob.glob(pattern)})
    if not paths:
        raise FileNotFoundError("no captured cases matched")
    cases: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.suffix.lower() != ".json":
            raise ValueError(
                f"captured cases must be verified JSON manifests, not {path.name!r}"
            )
        captured = load_routed_expert_case(
            path,
            checkpoint_root=checkpoint_root,
            allow_external_paths=allow_external_paths,
        )
        cases.append(materialize_case(captured, record_loader=record_loader))
    return cases


def _resolve(registry: Any, name: str) -> Any:
    implementation_for = getattr(registry, "implementation_for", None)
    if implementation_for:
        implementation = implementation_for(name)
        metadata_for = getattr(registry, "metadata_for", None)
        metadata = metadata_for(name) if metadata_for else None
        if metadata is None:
            return implementation

        class RegisteredCandidate:
            def __call__(self, *args, **kwargs):
                return implementation(*args, **kwargs)

            def supports(self, case, **config):
                hardware = case.get("hardware")
                weight_format = case.get("weight_format")
                shape = tuple(np.asarray(case["hidden_state"]).shape)
                shapes = {shape, (1, *shape) if len(shape) == 1 else shape}
                return (
                    (hardware is None or hardware in metadata.supported_hardware)
                    and (weight_format is None or weight_format in metadata.supported_weight_formats)
                    and bool(shapes.intersection(metadata.supported_shapes))
                    and set(config).issubset(metadata.configuration_options)
                )

            @property
            def metadata(self):
                return {
                    "name": metadata.name,
                    "implementation_version": metadata.implementation_version,
                    "fallback_used": False,
                }
        return RegisteredCandidate()
    for method_name in ("get", "get_candidate"):
        method = getattr(registry, method_name, None)
        if method:
            return method(name)
    if isinstance(registry, Mapping):
        return registry[name]
    raise TypeError("registry must be mapping-like or expose get/get_candidate/resolve")


def run_experiment(
    cases: list[Mapping[str, Any]], registry: Any, candidate_names: list[str], *,
    reference_name: str = "production_mlx", sweeps: Iterable[str] = (),
    warmups: int = 25, repeats: int = 100, correctness_repeats: int = 2,
    require_exact: bool = True, sync=None, clock=None, lock_path=None,
    checkpoint_fingerprint: str | None = None,
    second_clean_session: bool = False,
) -> dict[str, Any]:
    if not cases:
        raise ValueError("at least one case is required")
    checkpoint_fingerprints = {str(case["checkpoint_fingerprint"]) for case in cases}
    source_fingerprints = {str(case["source_fingerprint"]) for case in cases}
    if len(checkpoint_fingerprints) != 1:
        raise ValueError("all cases in one experiment must use the same checkpoint")
    if len(source_fingerprints) != 1:
        raise ValueError("all cases in one experiment must use the same captured source")
    captured_checkpoint = next(iter(checkpoint_fingerprints))
    captured_source = next(iter(source_fingerprints))
    if (
        checkpoint_fingerprint is not None
        and checkpoint_fingerprint != captured_checkpoint
    ):
        raise ValueError("CLI checkpoint fingerprint conflicts with captured cases")
    reference = _resolve(registry, reference_name)
    configurations = parse_sweeps(sweeps)
    results: list[dict[str, Any]] = []
    kwargs = {"warmups": warmups, "repeats": repeats, "lock_path": lock_path}
    if sync is not None:
        kwargs["sync"] = sync
    if clock is not None:
        kwargs["clock"] = clock

    for name in candidate_names:
        candidate = _resolve(registry, name)
        configs = [{}] if name == reference_name else configurations
        variants: list[dict[str, Any]] = []
        for config in configs:
            unsupported = [_supports(candidate, case, config) for case in cases]
            if not all(ok for ok, _ in unsupported):
                variants.append({
                    "name": name, "settings": config, "status": "skipped",
                    "skip_reason": next(reason for ok, reason in unsupported if not ok),
                    "correctness": [], "fallback_used": False, "decision": "Skip",
                })
                continue
            correctness = []
            for case in cases:
                reference_result, _ = check_case(
                    reference, case, require_exact=require_exact,
                    repeats=correctness_repeats,
                )
                # Captures must agree with current reference before candidates are judged.
                if not reference_result.passed:
                    correctness.append(reference_result.to_dict())
                    break
                candidate_result, _ = check_case(
                    candidate, case, case["reference_output"], config=config,
                    require_exact=require_exact, repeats=correctness_repeats,
                )
                correctness.append(candidate_result.to_dict())
                if not candidate_result.passed:
                    break
            result: dict[str, Any] = {
                "name": name, "settings": config, "status": "valid"
                if correctness and all(item["passed"] for item in correctness) else "failed",
                "correctness": correctness,
                "fallback_used": any(item.get("fallback_used") for item in correctness),
                "reference": name == reference_name,
            }
            # This gate is deliberately before benchmark_pair.
            if result["status"] == "valid":
                ref_timings, candidate_timings = [], []
                ref_memory, candidate_memory = [], []
                ref_dispatches, candidate_dispatches = [], []
                for case in cases:
                    ref_time, cand_time = benchmark_pair(
                        reference, candidate, case, candidate_config=config, **kwargs,
                    )
                    ref_timings.extend(ref_time.samples_ms)
                    candidate_timings.extend(cand_time.samples_ms)
                    if ref_time.memory_bytes is not None:
                        ref_memory.append(ref_time.memory_bytes)
                    if cand_time.memory_bytes is not None:
                        candidate_memory.append(cand_time.memory_bytes)
                    if ref_time.dispatch_count is not None:
                        ref_dispatches.append(ref_time.dispatch_count)
                    if cand_time.dispatch_count is not None:
                        candidate_dispatches.append(cand_time.dispatch_count)
                from .benchmark import summarize
                ref_summary = summarize(
                    ref_timings,
                    memory_bytes=max(ref_memory, default=None),
                    dispatch_count=max(ref_dispatches, default=None),
                )
                cand_summary = summarize(
                    candidate_timings,
                    memory_bytes=max(candidate_memory, default=None),
                    dispatch_count=max(candidate_dispatches, default=None),
                )
                result["reference_timing"] = ref_summary.to_dict()
                result["timing"] = cand_summary.to_dict()
                result["speedup"] = ref_summary.median_ms / cand_summary.median_ms
            result["second_clean_session"] = second_clean_session
            result["decision"] = promotion_decision(result)
            variants.append(result)
        # Never discard a valid configuration merely because a faster
        # configuration was rejected by a gate.  Select only measured
        # non-rejected variants; retain all variants in the report so the
        # decision remains auditable.
        valid = [
            v for v in variants
            if v.get("timing") and v.get("decision") != "Reject"
        ]
        if valid:
            results.append(min(valid, key=lambda value: value["timing"]["median_ms"]))
        else:
            measured = [v for v in variants if v.get("timing")]
            results.append(measured[0] if measured else variants[0])
    metadata = environment_metadata(captured_checkpoint)
    metadata["captured_source_fingerprint"] = captured_source
    metadata["case_hashes"] = [case_hash(case) for case in cases]
    return {
        "schema_version": 1,
        "operator": "routed_experts",
        "settings": {"warmups": warmups, "repeats": repeats, "require_exact": require_exact},
        "environment": metadata,
        "results": results,
    }
