"""Capture and load self-contained routed-expert benchmark cases.

Only operator inputs/outputs are stored.  Expert weights remain in their
checkpoint shards and are represented by exact, checkpoint-relative refs.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = 1
EXPERT_COUNT = 16
_TENSOR_KEYS = ("hidden_state", "routing_scores", "reference_output")


@dataclass(frozen=True)
class ExpertWeightReference:
    expert_id: int
    shard_path: str
    tensor_names: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "tensor_names", MappingProxyType(dict(self.tensor_names)))


@dataclass(frozen=True)
class ResolvedExpertRecord:
    expert_id: int
    shard_path: Path
    tensor_names: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "tensor_names", MappingProxyType(dict(self.tensor_names)))


@dataclass(frozen=True)
class RoutedExpertCase:
    layer: int
    token_index: int
    sequence_index: int | None
    hidden_state: np.ndarray
    expert_ids: tuple[int, ...]
    routing_scores: np.ndarray
    expert_records: tuple[ResolvedExpertRecord, ...]
    reference_output: np.ndarray
    checkpoint_fingerprint: str
    source_fingerprint: str
    capture_hash: str
    manifest_path: Path


def _array(value: Any, name: str, *, one_dimensional: bool = False) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(value))
    if array.dtype.hasobject:
        raise ValueError(f"{name} cannot have object dtype")
    if one_dimensional and array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.ndim == 0:
        raise ValueError(f"{name} must not be scalar")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must have a numeric dtype")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    array.setflags(write=False)
    return array


def _validate_ids(expert_ids: Sequence[int]) -> tuple[int, ...]:
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in expert_ids):
        raise ValueError("expert_ids must contain integers")
    ids = tuple(int(value) for value in expert_ids)
    if len(ids) != EXPERT_COUNT:
        raise ValueError(f"expert_ids must contain exactly {EXPERT_COUNT} IDs")
    if any(value < 0 for value in ids):
        raise ValueError("expert_ids must be non-negative")
    if len(set(ids)) != len(ids):
        raise ValueError("expert_ids must be unique")
    return ids


def _validate_relative_shard(path: str) -> None:
    parsed = PurePosixPath(path)
    if not path or parsed.is_absolute() or ".." in parsed.parts:
        raise ValueError(f"unsafe checkpoint-relative shard path: {path!r}")


def _normalize_refs(
    references: Sequence[ExpertWeightReference | Mapping[str, Any]],
    expert_ids: tuple[int, ...],
    *,
    allow_external_paths: bool = False,
) -> tuple[ExpertWeightReference, ...]:
    if len(references) != EXPERT_COUNT:
        raise ValueError(f"expert_references must contain exactly {EXPERT_COUNT} records")
    normalized = []
    for expected_id, value in zip(expert_ids, references, strict=True):
        ref = value if isinstance(value, ExpertWeightReference) else ExpertWeightReference(
            expert_id=int(value["expert_id"]),
            shard_path=str(value["shard_path"]),
            tensor_names=value["tensor_names"],
        )
        if ref.expert_id != expected_id:
            raise ValueError("expert references must preserve expert_ids ordering")
        if not allow_external_paths:
            _validate_relative_shard(ref.shard_path)
        if not ref.tensor_names or any(
            not isinstance(key, str) or not key or not isinstance(name, str) or not name
            for key, name in ref.tensor_names.items()
        ):
            raise ValueError("each expert reference needs non-empty exact tensor names")
        normalized.append(ref)
    return tuple(normalized)


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def _capture_hash(metadata: Mapping[str, Any], tensors: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    digest.update(_canonical_json(metadata))
    for key in sorted(tensors):
        array = np.ascontiguousarray(tensors[key])
        descriptor = {
            "key": key,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "nbytes": array.nbytes,
        }
        digest.update(_canonical_json(descriptor))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _atomic_npz(path: Path, tensors: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        with temporary_path.open("wb") as stream:
            np.savez_compressed(stream, **tensors)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(document, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def capture_routed_expert_case(
    manifest_path: str | Path,
    *,
    layer: int,
    token_index: int,
    sequence_index: int | None,
    hidden_state: Any,
    expert_ids: Sequence[int],
    routing_scores: Any,
    expert_references: Sequence[ExpertWeightReference | Mapping[str, Any]],
    reference_output: Any,
    checkpoint_fingerprint: str,
    source_fingerprint: str,
    allow_external_paths: bool = False,
) -> str:
    """Persist values already observed by production; never loads the model."""
    path = Path(manifest_path)
    if path.suffix.lower() != ".json":
        raise ValueError("manifest_path must end in .json")
    ids = _validate_ids(expert_ids)
    scores = _array(routing_scores, "routing_scores", one_dimensional=True)
    if scores.shape != (EXPERT_COUNT,):
        raise ValueError(f"routing_scores must have shape ({EXPERT_COUNT},)")
    hidden = _array(hidden_state, "hidden_state")
    output = _array(reference_output, "reference_output")
    refs = _normalize_refs(
        expert_references, ids, allow_external_paths=allow_external_paths
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "operator": "routed_experts",
        "layer": int(layer),
        "token_index": int(token_index),
        "sequence_index": None if sequence_index is None else int(sequence_index),
        "expert_ids": list(ids),
        "expert_references": [
            {
                "expert_id": ref.expert_id,
                "shard_path": ref.shard_path,
                "tensor_names": dict(ref.tensor_names),
            }
            for ref in refs
        ],
        "checkpoint_fingerprint": str(checkpoint_fingerprint),
        "source_fingerprint": str(source_fingerprint),
    }
    if layer < 0 or token_index < 0 or (sequence_index is not None and sequence_index < 0):
        raise ValueError("layer and token/sequence indices must be non-negative")
    if not checkpoint_fingerprint or not source_fingerprint:
        raise ValueError("checkpoint and source fingerprints must be non-empty")
    tensors = {
        "hidden_state": hidden,
        "routing_scores": scores,
        "reference_output": output,
    }
    # Content-address the payload before binding its name into the final hash.
    # Re-capturing a different case never replaces the payload referenced by
    # an already-visible manifest.
    payload_seed = _capture_hash(metadata, tensors)
    payload_name = f"{path.stem}.{payload_seed[:20]}.npz"
    metadata["tensor_payload"] = payload_name
    digest = _capture_hash(metadata, tensors)
    # Commit payload first and manifest last: readers never see a manifest
    # until its complete payload is durable.
    _atomic_npz(path.parent / payload_name, tensors)
    _atomic_json(path, {**metadata, "capture_hash": digest})
    return digest


def _resolve_shard(
    shard: str, checkpoint_root: Path, *, allow_external_paths: bool
) -> Path:
    candidate = Path(shard)
    if not allow_external_paths:
        _validate_relative_shard(shard)
        root = checkpoint_root.resolve()
        resolved = (root / candidate).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"shard escapes checkpoint root: {shard!r}")
        return resolved
    return candidate.resolve() if candidate.is_absolute() else (checkpoint_root / candidate).resolve()


def load_routed_expert_case(
    manifest_path: str | Path,
    *,
    checkpoint_root: str | Path,
    allow_external_paths: bool = False,
) -> RoutedExpertCase:
    path = Path(manifest_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported capture schema: {document.get('schema_version')!r}")
    if document.get("operator") != "routed_experts":
        raise ValueError("capture is not a routed_experts case")
    digest = document.get("capture_hash")
    if not isinstance(digest, str):
        raise ValueError("capture_hash is missing")
    payload_name = document.get("tensor_payload")
    if (
        not isinstance(payload_name, str)
        or Path(payload_name).name != payload_name
        or Path(payload_name).suffix != ".npz"
    ):
        raise ValueError("unsafe tensor_payload path")
    try:
        with np.load(path.parent / payload_name, allow_pickle=False) as archive:
            if set(archive.files) != set(_TENSOR_KEYS):
                raise ValueError("tensor payload contains unexpected or missing arrays")
            tensors = {key: _array(archive[key], key) for key in _TENSOR_KEYS}
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid tensor payload: {exc}") from exc
    metadata = {key: value for key, value in document.items() if key != "capture_hash"}
    if _capture_hash(metadata, tensors) != digest:
        raise ValueError("capture hash mismatch")
    ids = _validate_ids(document["expert_ids"])
    layer = int(document["layer"])
    token_index = int(document["token_index"])
    sequence_index = document["sequence_index"]
    if (
        layer < 0
        or token_index < 0
        or (sequence_index is not None and int(sequence_index) < 0)
    ):
        raise ValueError("layer and token/sequence indices must be non-negative")
    scores = tensors["routing_scores"]
    if scores.shape != (EXPERT_COUNT,):
        raise ValueError(f"routing_scores must have shape ({EXPERT_COUNT},)")
    refs = _normalize_refs(
        document["expert_references"],
        ids,
        allow_external_paths=allow_external_paths,
    )
    root = Path(checkpoint_root)
    records = tuple(
        ResolvedExpertRecord(
            ref.expert_id,
            _resolve_shard(
                ref.shard_path, root, allow_external_paths=allow_external_paths
            ),
            ref.tensor_names,
        )
        for ref in refs
    )
    return RoutedExpertCase(
        layer=layer,
        token_index=token_index,
        sequence_index=None if sequence_index is None else int(sequence_index),
        hidden_state=tensors["hidden_state"],
        expert_ids=ids,
        routing_scores=scores,
        expert_records=records,
        reference_output=tensors["reference_output"],
        checkpoint_fingerprint=str(document["checkpoint_fingerprint"]),
        source_fingerprint=str(document["source_fingerprint"]),
        capture_hash=digest,
        manifest_path=path,
    )
