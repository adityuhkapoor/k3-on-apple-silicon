"""Strict versioned parsing for oracle manifests and trace records.

Every `from_dict` here is fail-closed: unknown schema versions, missing or
null required fields, unknown extra fields, wrong types (including `bool`
where an `int` is required -- Python's `bool` is an `int` subclass, so this
must be checked explicitly), malformed shapes/dtypes, out-of-order or
duplicated keyed records, and mappings used where an explicit ordered list is
required all raise `SchemaError` rather than being coerced or ignored.

This module builds on `golden.canonical` for dtype validation and for
cross-checking that a trace record's declared `input_token_ids_sha256`
actually matches the canonical digest of its own `input_token_ids` -- a
manifest that has been hand-edited to change tokens without updating the
hash is rejected here, not just left for a later comparison stage.

Do not import MLX at module import time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from . import canonical

_HEX_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_FULL_GIT_SHA_RE = re.compile(r"[0-9a-f]{40}")

_SUPPORTED_ORACLE_SCHEMA_VERSIONS = frozenset({1})
_SUPPORTED_TRACE_SUITE_SCHEMA_VERSIONS = frozenset({1})
_SUPPORTED_DECODE_POLICIES = frozenset({"greedy"})


class SchemaError(ValueError):
    """Raised when a manifest or trace record fails strict schema validation."""


def _require_dict(data: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(data, dict):
        raise SchemaError(f"{context}: expected a JSON object, got {type(data).__name__}")
    return data


def _reject_unknown_keys(data: Mapping[str, Any], allowed: Tuple[str, ...], context: str) -> None:
    extra = sorted(set(data.keys()) - set(allowed))
    if extra:
        raise SchemaError(f"{context}: unknown field(s) {extra!r}")


def _field(data: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in data:
        raise SchemaError(f"{context}: missing required field {key!r}")
    value = data[key]
    if value is None:
        raise SchemaError(f"{context}: required field {key!r} is null")
    return value


def _require_list(data: Mapping[str, Any], key: str, context: str) -> list:
    value = _field(data, key, context)
    if not isinstance(value, list):
        raise SchemaError(
            f"{context}: field {key!r} must be an explicit ordered array, got "
            f"{type(value).__name__} (a mapping's key order is never treated as canonical)"
        )
    return value


def _require_str(data: Mapping[str, Any], key: str, context: str) -> str:
    value = _field(data, key, context)
    if not isinstance(value, str) or not value:
        raise SchemaError(f"{context}: field {key!r} must be a non-empty string, got {value!r}")
    return value


def _require_int(
    data: Mapping[str, Any], key: str, context: str, *, minimum: Optional[int] = None
) -> int:
    value = _field(data, key, context)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError(f"{context}: field {key!r} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise SchemaError(f"{context}: field {key!r} must be >= {minimum}, got {value}")
    return value


def _require_bool(data: Mapping[str, Any], key: str, context: str) -> bool:
    value = _field(data, key, context)
    if not isinstance(value, bool):
        raise SchemaError(f"{context}: field {key!r} must be a boolean, got {value!r}")
    return value


def _require_hex_digest(data: Mapping[str, Any], key: str, context: str) -> str:
    value = _require_str(data, key, context)
    if not _HEX_DIGEST_RE.fullmatch(value):
        raise SchemaError(
            f"{context}: field {key!r} must be a 64-character lowercase hex sha256 digest, got {value!r}"
        )
    return value


def _validate_dtype_string(dtype_str: str, *, context: str) -> None:
    try:
        dtype_obj = np.dtype(dtype_str)
    except TypeError as exc:
        raise SchemaError(f"{context}: unparseable dtype string {dtype_str!r}") from exc
    try:
        canonical.validate_dtype(dtype_obj)
    except canonical.CanonicalizationError as exc:
        raise SchemaError(f"{context}: {exc}") from exc
    if dtype_obj.str != dtype_str:
        raise SchemaError(
            f"{context}: dtype string {dtype_str!r} is not in canonical explicit-byte-order "
            f"form (expected {dtype_obj.str!r}); ambiguous/native dtype spellings such as "
            "'float32' are rejected"
        )


def _require_shape(data: Mapping[str, Any], key: str, context: str) -> Tuple[int, ...]:
    raw_shape = _require_list(data, key, context)
    shape = []
    for axis, dim in enumerate(raw_shape):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise SchemaError(
                f"{context}: {key}[{axis}] must be a non-negative integer, got {dim!r}"
            )
        shape.append(dim)
    return tuple(shape)


_ARRAY_SPEC_FIELDS = ("dtype", "shape", "sha256")


@dataclass(frozen=True)
class ArraySpec:
    """A stored array observable: dtype, shape, and its canonical digest only.

    The golden artifact never stores full logits/hidden tensors -- only this
    metadata plus the digest, per the spec's storage budget.
    """

    dtype: str
    shape: Tuple[int, ...]
    sha256: str

    @staticmethod
    def from_dict(data: Any, *, context: str) -> "ArraySpec":
        data = _require_dict(data, context)
        _reject_unknown_keys(data, _ARRAY_SPEC_FIELDS, context)
        dtype_str = _require_str(data, "dtype", context)
        _validate_dtype_string(dtype_str, context=context)
        shape = _require_shape(data, "shape", context)
        sha256 = _require_hex_digest(data, "sha256", context)
        return ArraySpec(dtype=dtype_str, shape=shape, sha256=sha256)


_GENERATED_STEP_FIELDS = (
    "step",
    "token_id_in",
    "token_id_out",
    "logits",
    "final_hidden",
    "routes_sha256",
    "kda_state_root_sha256",
    "mla_state_root_sha256",
)


@dataclass(frozen=True)
class GeneratedStep:
    """One teacher-forced decode step within a trace.

    All fields are required and non-null in every stored record: golden
    generation always runs at full promotion depth, and the fast gate simply
    checks a subset of traces/steps/fields at verification time -- it is not
    a different stored shape.
    """

    step: int
    token_id_in: int
    token_id_out: int
    logits: ArraySpec
    final_hidden: ArraySpec
    routes_sha256: str
    kda_state_root_sha256: str
    mla_state_root_sha256: str

    @staticmethod
    def from_dict(data: Any, *, context: str) -> "GeneratedStep":
        data = _require_dict(data, context)
        _reject_unknown_keys(data, _GENERATED_STEP_FIELDS, context)
        step = _require_int(data, "step", context, minimum=0)
        token_id_in = _require_int(data, "token_id_in", context, minimum=0)
        token_id_out = _require_int(data, "token_id_out", context, minimum=0)
        logits = ArraySpec.from_dict(_field(data, "logits", context), context=f"{context}.logits")
        final_hidden = ArraySpec.from_dict(
            _field(data, "final_hidden", context), context=f"{context}.final_hidden"
        )
        routes_sha256 = _require_hex_digest(data, "routes_sha256", context)
        kda_state_root_sha256 = _require_hex_digest(data, "kda_state_root_sha256", context)
        mla_state_root_sha256 = _require_hex_digest(data, "mla_state_root_sha256", context)
        return GeneratedStep(
            step=step,
            token_id_in=token_id_in,
            token_id_out=token_id_out,
            logits=logits,
            final_hidden=final_hidden,
            routes_sha256=routes_sha256,
            kda_state_root_sha256=kda_state_root_sha256,
            mla_state_root_sha256=mla_state_root_sha256,
        )


_TRACE_RECORD_FIELDS = (
    "trace_id",
    "input_token_ids",
    "input_token_ids_sha256",
    "reset_state",
    "generated_steps",
)


@dataclass(frozen=True)
class TraceRecord:
    """One deterministic trace: its exact input prefix and generated steps."""

    trace_id: str
    input_token_ids: Tuple[int, ...]
    input_token_ids_sha256: str
    reset_state: bool
    generated_steps: Tuple[GeneratedStep, ...]

    @staticmethod
    def from_dict(data: Any, *, context: str = "TraceRecord") -> "TraceRecord":
        data = _require_dict(data, context)
        trace_id = _require_str(data, "trace_id", context)
        ctx = f"{context}[{trace_id!r}]"
        _reject_unknown_keys(data, _TRACE_RECORD_FIELDS, ctx)

        raw_ids = _require_list(data, "input_token_ids", ctx)
        token_ids = []
        for i, token_id in enumerate(raw_ids):
            if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
                raise SchemaError(
                    f"{ctx}.input_token_ids[{i}]: must be a non-negative integer, got {token_id!r}"
                )
            token_ids.append(token_id)
        if not token_ids:
            raise SchemaError(f"{ctx}: input_token_ids must contain at least one token")
        input_token_ids = tuple(token_ids)

        input_token_ids_sha256 = _require_hex_digest(data, "input_token_ids_sha256", ctx)
        expected_ids_digest = canonical.canonical_int_sequence_digest(
            "input_token_ids", input_token_ids
        )
        if expected_ids_digest != input_token_ids_sha256:
            raise SchemaError(
                f"{ctx}: input_token_ids_sha256 {input_token_ids_sha256!r} does not match the "
                f"canonical digest of input_token_ids ({expected_ids_digest!r}); tokens were "
                "mutated or the hash was tampered with"
            )

        reset_state = _require_bool(data, "reset_state", ctx)
        if reset_state is not True:
            raise SchemaError(
                f"{ctx}: reset_state must be true; every trace resets attention state before running"
            )

        raw_steps = _require_list(data, "generated_steps", ctx)
        if not raw_steps:
            raise SchemaError(f"{ctx}: generated_steps must contain at least one step")
        steps = []
        for i, raw_step in enumerate(raw_steps):
            step = GeneratedStep.from_dict(raw_step, context=f"{ctx}.generated_steps[{i}]")
            if step.step != i:
                raise SchemaError(
                    f"{ctx}.generated_steps[{i}]: step field {step.step} does not match its "
                    f"position {i} in the ordered list; reordered, duplicated, or gapped steps "
                    "are rejected"
                )
            steps.append(step)

        return TraceRecord(
            trace_id=trace_id,
            input_token_ids=input_token_ids,
            input_token_ids_sha256=input_token_ids_sha256,
            reset_state=reset_state,
            generated_steps=tuple(steps),
        )


_TRACE_SUITE_FIELDS = ("schema_version", "traces")


@dataclass(frozen=True)
class TraceSuiteManifest:
    """A versioned, ordered collection of `TraceRecord`s (one golden suite)."""

    schema_version: int
    traces: Tuple[TraceRecord, ...]

    @staticmethod
    def from_dict(data: Any, *, context: str = "TraceSuiteManifest") -> "TraceSuiteManifest":
        data = _require_dict(data, context)
        _reject_unknown_keys(data, _TRACE_SUITE_FIELDS, context)
        schema_version = _require_int(data, "schema_version", context, minimum=0)
        if schema_version not in _SUPPORTED_TRACE_SUITE_SCHEMA_VERSIONS:
            raise SchemaError(
                f"{context}: unsupported schema_version {schema_version}; supported versions "
                f"are {sorted(_SUPPORTED_TRACE_SUITE_SCHEMA_VERSIONS)}"
            )
        raw_traces = _require_list(data, "traces", context)
        if not raw_traces:
            raise SchemaError(f"{context}: traces must contain at least one entry")
        seen_trace_ids = set()
        traces = []
        for i, raw_trace in enumerate(raw_traces):
            trace = TraceRecord.from_dict(raw_trace, context=f"{context}.traces[{i}]")
            if trace.trace_id in seen_trace_ids:
                raise SchemaError(f"{context}: duplicate trace_id {trace.trace_id!r}")
            seen_trace_ids.add(trace.trace_id)
            traces.append(trace)
        return TraceSuiteManifest(schema_version=schema_version, traces=tuple(traces))


_ORACLE_MANIFEST_FIELDS = (
    "schema_version",
    "reference_commit",
    "production_source_fingerprint",
    "checkpoint_fingerprint",
    "checkpoint_shard_count",
    "checkpoint_manifest_sha256",
    "model_config_sha256",
    "tokenizer_sha256",
    "native_extension_sha256",
    "trusted_digest_helper_sha256",
    "mlx_version",
    "python_version",
    "macos_version",
    "hardware",
    "decode_policy",
    "trace_suite_root",
)


@dataclass(frozen=True)
class OracleManifest:
    """The frozen oracle identity described in spec section 4."""

    schema_version: int
    reference_commit: str
    production_source_fingerprint: str
    checkpoint_fingerprint: str
    checkpoint_shard_count: int
    checkpoint_manifest_sha256: str
    model_config_sha256: str
    tokenizer_sha256: str
    native_extension_sha256: str
    trusted_digest_helper_sha256: str
    mlx_version: str
    python_version: str
    macos_version: str
    hardware: str
    decode_policy: str
    trace_suite_root: str

    @staticmethod
    def from_dict(data: Any, *, context: str = "OracleManifest") -> "OracleManifest":
        data = _require_dict(data, context)
        _reject_unknown_keys(data, _ORACLE_MANIFEST_FIELDS, context)

        schema_version = _require_int(data, "schema_version", context, minimum=0)
        if schema_version not in _SUPPORTED_ORACLE_SCHEMA_VERSIONS:
            raise SchemaError(
                f"{context}: unsupported schema_version {schema_version}; supported versions "
                f"are {sorted(_SUPPORTED_ORACLE_SCHEMA_VERSIONS)}"
            )

        reference_commit = _require_str(data, "reference_commit", context)
        if not _FULL_GIT_SHA_RE.fullmatch(reference_commit):
            raise SchemaError(
                f"{context}: reference_commit must be a full 40-character hex git sha, got "
                f"{reference_commit!r}"
            )

        production_source_fingerprint = _require_hex_digest(
            data, "production_source_fingerprint", context
        )
        checkpoint_fingerprint = _require_hex_digest(data, "checkpoint_fingerprint", context)
        checkpoint_shard_count = _require_int(
            data, "checkpoint_shard_count", context, minimum=1
        )
        checkpoint_manifest_sha256 = _require_hex_digest(
            data, "checkpoint_manifest_sha256", context
        )
        model_config_sha256 = _require_hex_digest(data, "model_config_sha256", context)
        tokenizer_sha256 = _require_hex_digest(data, "tokenizer_sha256", context)
        native_extension_sha256 = _require_hex_digest(data, "native_extension_sha256", context)
        trusted_digest_helper_sha256 = _require_hex_digest(
            data, "trusted_digest_helper_sha256", context
        )
        mlx_version = _require_str(data, "mlx_version", context)
        python_version = _require_str(data, "python_version", context)
        macos_version = _require_str(data, "macos_version", context)
        hardware = _require_str(data, "hardware", context)

        decode_policy = _require_str(data, "decode_policy", context)
        if decode_policy not in _SUPPORTED_DECODE_POLICIES:
            raise SchemaError(
                f"{context}: unsupported decode_policy {decode_policy!r}; only "
                f"{sorted(_SUPPORTED_DECODE_POLICIES)} is supported in this version"
            )

        trace_suite_root = _require_hex_digest(data, "trace_suite_root", context)

        return OracleManifest(
            schema_version=schema_version,
            reference_commit=reference_commit,
            production_source_fingerprint=production_source_fingerprint,
            checkpoint_fingerprint=checkpoint_fingerprint,
            checkpoint_shard_count=checkpoint_shard_count,
            checkpoint_manifest_sha256=checkpoint_manifest_sha256,
            model_config_sha256=model_config_sha256,
            tokenizer_sha256=tokenizer_sha256,
            native_extension_sha256=native_extension_sha256,
            trusted_digest_helper_sha256=trusted_digest_helper_sha256,
            mlx_version=mlx_version,
            python_version=python_version,
            macos_version=macos_version,
            hardware=hardware,
            decode_policy=decode_policy,
            trace_suite_root=trace_suite_root,
        )
