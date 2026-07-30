"""Immutable, create-new-only storage for frozen golden-trace suites.

A golden suite is assembled once, fully, in a private staging directory on
the same filesystem as its final location, fsynced, permission-hardened, and
then published with a single atomic rename. There is no update or overwrite
entry point: recreating an already-published suite root is rejected, and
loading a suite independently recomputes its content hash so on-disk
tampering or corruption is detected rather than trusted.

Only hashes, shapes, dtypes, token IDs, and metadata are stored -- never full
logits or full recurrent tensors (see spec section 6).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from . import canonical

SCHEMA_VERSION = 1

SUITE_MANIFEST_NAME = "oracle_manifest.json"
TRACES_DIR_NAME = "traces"

_FILE_MODE = 0o400
_DIR_MODE = 0o500

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# trace_id becomes a bare filename component (traces/<trace_id>.json); reject
# anything that could be a path separator or traversal segment.
_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_ORACLE_MANIFEST_STRING_FIELDS = (
    "reference_commit",
    "mlx_version",
    "python_version",
    "macos_version",
    "hardware",
    "decode_policy",
)
_ORACLE_MANIFEST_HASH_FIELDS = (
    "production_source_fingerprint",
    "checkpoint_fingerprint",
    "checkpoint_manifest_sha256",
    "model_config_sha256",
    "tokenizer_sha256",
    "native_extension_sha256",
    "trusted_digest_helper_sha256",
)
_ORACLE_MANIFEST_KEYS = frozenset(
    _ORACLE_MANIFEST_STRING_FIELDS
    + _ORACLE_MANIFEST_HASH_FIELDS
    + ("schema_version", "checkpoint_shard_count")
)
# Deterministic (non-dict-order) field list for identity comparison.
ORACLE_IDENTITY_FIELDS = tuple(sorted(_ORACLE_MANIFEST_KEYS))

_TRACE_RECORD_KEYS = frozenset(
    {"trace_id", "input_token_ids", "input_token_ids_sha256", "reset_state", "generated_steps"}
)
_STEP_KEYS = frozenset(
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
_HASH_ROOT_STEP_FIELDS = ("routes_sha256", "kda_state_root_sha256", "mla_state_root_sha256")


class GoldenStorageError(ValueError):
    """Raised when golden-suite construction or loading input is invalid."""


@dataclass(frozen=True)
class GoldenSuite:
    suite_root: str
    suite_dir: Path
    oracle_manifest: Mapping[str, Any]
    traces: Mapping[str, Mapping[str, Any]]


def is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _json_default(value: Any) -> Any:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (tuple, set, frozenset)):
        return list(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=_json_default,
    ).encode("utf-8")


def _validate_token_ids(value: Any) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise GoldenStorageError("input_token_ids must be a non-empty list of integers")
    ids = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise GoldenStorageError("input_token_ids must contain only integers")
        if item < 0:
            raise GoldenStorageError("input_token_ids must be non-negative")
        ids.append(int(item))
    return tuple(ids)


def hash_token_ids(token_ids: Sequence[int]) -> str:
    ids = _validate_token_ids(token_ids)
    return canonical.canonical_int_sequence_digest("input_token_ids", ids)


def compute_suite_root(
    oracle_manifest: Mapping[str, Any], traces: Mapping[str, Mapping[str, Any]]
) -> str:
    if "trace_suite_root" in oracle_manifest:
        raise GoldenStorageError(
            "cannot compute a suite root from a manifest that already declares one"
        )
    ordered_traces = [traces[trace_id] for trace_id in sorted(traces)]
    payload = {"oracle_manifest": oracle_manifest, "traces": ordered_traces}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _validate_oracle_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(manifest, Mapping):
        raise GoldenStorageError("oracle manifest must be an object")
    if "trace_suite_root" in manifest:
        raise GoldenStorageError(
            "oracle manifest must not declare trace_suite_root; it is computed by storage"
        )
    keys = set(manifest.keys())
    if keys != _ORACLE_MANIFEST_KEYS:
        missing = sorted(_ORACLE_MANIFEST_KEYS - keys)
        extra = sorted(keys - _ORACLE_MANIFEST_KEYS)
        raise GoldenStorageError(
            f"oracle manifest has invalid fields (missing={missing}, extra={extra})"
        )
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise GoldenStorageError(
            f"unsupported oracle manifest schema_version: {manifest['schema_version']!r}"
        )
    for field in _ORACLE_MANIFEST_STRING_FIELDS:
        value = manifest[field]
        if not isinstance(value, str) or not value:
            raise GoldenStorageError(f"oracle manifest field {field!r} must be a non-empty string")
    for field in _ORACLE_MANIFEST_HASH_FIELDS:
        value = manifest[field]
        if not is_sha256_hex(value):
            raise GoldenStorageError(
                f"oracle manifest field {field!r} must be a 64-character lowercase hex digest"
            )
    shard_count = manifest["checkpoint_shard_count"]
    if isinstance(shard_count, bool) or not isinstance(shard_count, int) or shard_count <= 0:
        raise GoldenStorageError("checkpoint_shard_count must be a positive integer")
    return {
        "schema_version": SCHEMA_VERSION,
        **{field: manifest[field] for field in _ORACLE_MANIFEST_STRING_FIELDS},
        **{field: manifest[field] for field in _ORACLE_MANIFEST_HASH_FIELDS},
        "checkpoint_shard_count": int(shard_count),
    }


def _validate_digest(value: Any, field_label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value.keys()) != _DIGEST_KEYS:
        raise GoldenStorageError(f"{field_label} must be an object with exactly dtype/shape/sha256")
    dtype = value["dtype"]
    shape = value["shape"]
    digest = value["sha256"]
    if not isinstance(dtype, str) or not dtype:
        raise GoldenStorageError(f"{field_label}.dtype must be a non-empty string")
    try:
        dtype_obj = np.dtype(dtype)
        canonical.validate_dtype(dtype_obj)
    except (TypeError, canonical.CanonicalizationError) as exc:
        raise GoldenStorageError(f"{field_label}.dtype is not canonical: {exc}") from exc
    if dtype_obj.str != dtype:
        raise GoldenStorageError(
            f"{field_label}.dtype must use canonical explicit-byte-order form "
            f"(expected {dtype_obj.str!r})"
        )
    if not isinstance(shape, (list, tuple)) or any(
        isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape
    ):
        raise GoldenStorageError(f"{field_label}.shape must be a list of non-negative integers")
    if not is_sha256_hex(digest):
        raise GoldenStorageError(
            f"{field_label}.sha256 must be a 64-character lowercase hex digest"
        )
    return {"dtype": dtype, "shape": [int(d) for d in shape], "sha256": digest}


def _validate_step(step: Any, index: int, trace_id: str) -> dict[str, Any]:
    if not isinstance(step, Mapping) or set(step.keys()) != _STEP_KEYS:
        raise GoldenStorageError(
            f"generated_steps[{index}] has invalid fields in trace {trace_id!r}"
        )
    step_number = step["step"]
    if isinstance(step_number, bool) or not isinstance(step_number, int) or step_number != index:
        raise GoldenStorageError(
            f"generated_steps[{index}].step must equal its position in trace {trace_id!r}"
        )
    for field in ("token_id_in", "token_id_out"):
        value = step[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise GoldenStorageError(
                f"{field} must be a non-negative integer in trace {trace_id!r} step {index}"
            )
    logits = _validate_digest(step["logits"], f"logits (trace {trace_id!r} step {index})")
    final_hidden = _validate_digest(
        step["final_hidden"], f"final_hidden (trace {trace_id!r} step {index})"
    )
    roots = {}
    for field in _HASH_ROOT_STEP_FIELDS:
        value = step[field]
        if not is_sha256_hex(value):
            raise GoldenStorageError(
                f"{field} must be a 64-character lowercase hex digest in trace {trace_id!r} step {index}"
            )
        roots[field] = value
    return {
        "step": index,
        "token_id_in": int(step["token_id_in"]),
        "token_id_out": int(step["token_id_out"]),
        "logits": logits,
        "final_hidden": final_hidden,
        **roots,
    }


def _validate_trace_record(record: Any) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise GoldenStorageError("trace record must be an object")
    keys = set(record.keys())
    if keys != _TRACE_RECORD_KEYS:
        missing = sorted(_TRACE_RECORD_KEYS - keys)
        extra = sorted(keys - _TRACE_RECORD_KEYS)
        raise GoldenStorageError(
            f"trace record has invalid fields (missing={missing}, extra={extra})"
        )
    trace_id = record["trace_id"]
    if not isinstance(trace_id, str) or not trace_id or not _TRACE_ID_RE.fullmatch(trace_id):
        raise GoldenStorageError(
            "trace_id must be a non-empty string of letters, digits, '.', '_', or '-'"
        )
    token_ids = _validate_token_ids(record["input_token_ids"])
    expected_hash = hash_token_ids(token_ids)
    if record["input_token_ids_sha256"] != expected_hash:
        raise GoldenStorageError(
            f"input_token_ids_sha256 does not match input_token_ids for trace {trace_id!r}"
        )
    if record["reset_state"] is not True:
        raise GoldenStorageError(f"reset_state must be true for trace {trace_id!r}")
    steps = record["generated_steps"]
    if not isinstance(steps, (list, tuple)) or not steps:
        raise GoldenStorageError(f"generated_steps must be a non-empty list for trace {trace_id!r}")
    normalized_steps = [_validate_step(step, index, trace_id) for index, step in enumerate(steps)]
    return {
        "trace_id": trace_id,
        "input_token_ids": list(token_ids),
        "input_token_ids_sha256": expected_hash,
        "reset_state": True,
        "generated_steps": normalized_steps,
    }


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_json_durable(path: Path, document: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, sort_keys=True, indent=2, default=_json_default)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(path, _FILE_MODE)


def _load_json(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GoldenStorageError(f"failed to read {path}: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise GoldenStorageError(f"failed to parse {path}: {exc}") from exc


def _cleanup_staging(staging_dir: Path) -> None:
    if not staging_dir.exists():
        return
    for root, dirs, files in os.walk(staging_dir):
        for name in dirs:
            os.chmod(Path(root) / name, 0o700)
        for name in files:
            os.chmod(Path(root) / name, 0o600)
    os.chmod(staging_dir, 0o700)
    shutil.rmtree(staging_dir, ignore_errors=True)


def create_golden_suite(
    suite_root_dir: str | Path,
    *,
    oracle_manifest: Mapping[str, Any],
    traces: Sequence[Mapping[str, Any]],
) -> GoldenSuite:
    """Validate and publish a new golden suite. Never overwrites an existing one."""
    normalized_manifest = _validate_oracle_manifest(oracle_manifest)
    if not isinstance(traces, Sequence) or isinstance(traces, (str, bytes)) or not traces:
        raise GoldenStorageError("traces must be a non-empty sequence of trace records")

    normalized_traces: dict[str, dict[str, Any]] = {}
    for trace in traces:
        record = _validate_trace_record(trace)
        if record["trace_id"] in normalized_traces:
            raise GoldenStorageError(f"duplicate trace_id in input: {record['trace_id']!r}")
        normalized_traces[record["trace_id"]] = record

    suite_root = compute_suite_root(normalized_manifest, normalized_traces)
    full_manifest = {**normalized_manifest, "trace_suite_root": suite_root}

    root_dir = Path(suite_root_dir)
    root_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Content-addressed: identical (oracle_manifest, traces) always resolves to the
    # same directory, so recreating an existing suite is rejected rather than
    # silently producing a bit-identical "new version".
    final_dir = root_dir / suite_root
    if final_dir.exists():
        raise GoldenStorageError(f"golden suite already exists and cannot be overwritten: {final_dir}")

    staging_dir = Path(tempfile.mkdtemp(prefix=".staging-", dir=root_dir))
    try:
        traces_dir = staging_dir / TRACES_DIR_NAME
        traces_dir.mkdir(mode=0o700)
        for trace_id, record in normalized_traces.items():
            _write_json_durable(traces_dir / f"{trace_id}.json", record)
        _write_json_durable(staging_dir / SUITE_MANIFEST_NAME, full_manifest)
        _fsync_dir(traces_dir)
        os.chmod(traces_dir, _DIR_MODE)
        os.chmod(staging_dir, _DIR_MODE)
        if final_dir.exists():
            raise GoldenStorageError(
                f"golden suite already exists and cannot be overwritten: {final_dir}"
            )
        os.rename(staging_dir, final_dir)
    except BaseException:
        _cleanup_staging(staging_dir)
        raise
    _fsync_dir(root_dir)

    return GoldenSuite(
        suite_root=suite_root,
        suite_dir=final_dir,
        oracle_manifest=MappingProxyType(dict(full_manifest)),
        traces=MappingProxyType({k: MappingProxyType(dict(v)) for k, v in normalized_traces.items()}),
    )


def load_golden_suite(suite_dir: str | Path) -> GoldenSuite:
    """Load a previously published suite, rejecting any content that fails re-validation."""
    suite_path = Path(suite_dir)
    manifest_path = suite_path / SUITE_MANIFEST_NAME
    traces_dir = suite_path / TRACES_DIR_NAME
    if not manifest_path.is_file():
        raise GoldenStorageError(f"missing oracle manifest: {manifest_path}")
    if not traces_dir.is_dir():
        raise GoldenStorageError(f"missing traces directory: {traces_dir}")

    manifest = _load_json(manifest_path)
    if not isinstance(manifest, Mapping):
        raise GoldenStorageError("oracle manifest must be an object")
    claimed_root = manifest.get("trace_suite_root")
    if not is_sha256_hex(claimed_root):
        raise GoldenStorageError("oracle manifest is missing a valid trace_suite_root")
    manifest_without_root = {k: v for k, v in manifest.items() if k != "trace_suite_root"}
    normalized_manifest = _validate_oracle_manifest(manifest_without_root)

    entries = sorted(traces_dir.iterdir(), key=lambda p: p.name)
    traces: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if entry.suffix != ".json" or not entry.is_file():
            raise GoldenStorageError(f"unexpected entry in traces directory: {entry.name}")
        record = _validate_trace_record(_load_json(entry))
        if entry.stem != record["trace_id"]:
            raise GoldenStorageError(
                f"trace filename does not match its trace_id: {entry.name}"
            )
        if record["trace_id"] in traces:
            raise GoldenStorageError(f"duplicate trace_id on disk: {record['trace_id']!r}")
        traces[record["trace_id"]] = record

    if not traces:
        raise GoldenStorageError(f"suite contains no traces: {suite_path}")

    recomputed_root = compute_suite_root(normalized_manifest, traces)
    if recomputed_root != claimed_root:
        raise GoldenStorageError(
            "suite root hash mismatch: golden suite content has been tampered with or corrupted"
        )

    full_manifest = {**normalized_manifest, "trace_suite_root": recomputed_root}
    return GoldenSuite(
        suite_root=recomputed_root,
        suite_dir=suite_path,
        oracle_manifest=MappingProxyType(full_manifest),
        traces=MappingProxyType({k: MappingProxyType(v) for k, v in traces.items()}),
    )
