"""Verifier-owned identity sealing and durable evidence storage.

The store is intentionally provider-agnostic about public-key cryptography:
the production launcher must inject an Ed25519 signer/verifier.  The built-in
HMAC provider remains useful only for local model-free tests and is explicitly
not a promotion-isolated key boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any, Callable, Mapping, Sequence

from .evidence import EvidenceChain, EvidenceError, EvidenceRecord


class StoreError(ValueError):
    """Raised for invalid sealed identities or evidence-store state."""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise StoreError(f"value is not canonical JSON: {exc}") from exc


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(raw)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_canonical(value) + b"\n")
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _safe_relative(path: str) -> PurePosixPath:
    parsed = PurePosixPath(path)
    if not path or parsed.is_absolute() or any(part in {"", ".", ".."} for part in parsed.parts):
        raise StoreError(f"unsafe relative path: {path!r}")
    return parsed


class IdentitySealer:
    """Content-address execution-relevant files before launching a worker."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve(strict=True)

    def seal(self, relative_paths: Sequence[str]) -> dict[str, Any]:
        if not relative_paths or len(set(relative_paths)) != len(relative_paths):
            raise StoreError("relative_paths must be non-empty and unique")
        entries = []
        for raw in sorted(relative_paths):
            rel = _safe_relative(raw)
            path = self.root.joinpath(*rel.parts)
            if not path.exists() or path.is_symlink() or not path.is_file():
                raise StoreError(f"execution file is missing, symlinked, or not regular: {raw}")
            data = path.read_bytes()
            entries.append({"path": str(rel), "mode": path.stat().st_mode & 0o777,
                            "bytes": len(data), "sha256": _sha256_bytes(data)})
        # Never publish the user's absolute project path in an identity artifact.
        manifest = {"schema_version": 1, "files": entries}
        manifest["merkle_root"] = _sha256_bytes(_canonical(manifest))
        return manifest


class EvidenceStore:
    """Verifier-owned append-only evidence directory with reload checks."""

    def __init__(self, root: str | Path,
                 *, verifier: Callable[[bytes, Mapping[str, str]], bool] | None = None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        self.verifier = verifier
        self.chain = EvidenceChain(verifier=verifier)
        self._checkpoint = self.root / "checkpoint.json"
        self._load_existing()

    def _load_existing(self) -> None:
        records = sorted(self.root.glob("record-*.json"))
        for path in records:
            try:
                value = json.loads(path.read_text())
                record = _record_from_dict(value)
                self.chain.append(record)
            except (OSError, json.JSONDecodeError, EvidenceError, KeyError, TypeError) as exc:
                raise StoreError(f"invalid evidence record {path.name}: {exc}") from exc
        # ``append`` checks predecessor links and signatures; verify again
        # after reload so every persisted root is recomputed before exposing
        # the chain tip to a promotion caller.
        try:
            self.chain.verify()
        except EvidenceError as exc:
            raise StoreError(f"evidence chain verification failed: {exc}") from exc
        if self._checkpoint.exists():
            try:
                checkpoint = json.loads(self._checkpoint.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise StoreError("invalid evidence checkpoint") from exc
            if checkpoint.get("tip") != self.chain.tip:
                raise StoreError("evidence checkpoint tip mismatch")

    @property
    def tip(self) -> str | None:
        return self.chain.tip

    def append(self, record: EvidenceRecord) -> EvidenceRecord:
        try:
            self.chain.append(record)
        except EvidenceError as exc:
            raise StoreError(str(exc)) from exc
        path = self.root / f"record-{len(self.chain.records)-1:06d}-{record.record_root}.json"
        if path.exists():
            raise StoreError("evidence record already exists")
        _atomic_json(path, record.to_dict())
        _atomic_json(self._checkpoint, {"schema_version": 1, "tip": self.tip,
                                        "count": len(self.chain.records)})
        return record


def _record_from_dict(value: Mapping[str, Any]) -> EvidenceRecord:
    from .evidence import GateVerdict
    if not isinstance(value, Mapping):
        raise StoreError("record must be an object")
    allowed = {"schema_version", "experiment_id", "stage", "verdict", "predecessor_root",
               "manifest_root", "matrix_root", "oracle_root", "candidate_root",
               "trusted_raw_event_root", "gates", "measurements", "failures",
               "verifier_signature", "record_root"}
    if set(value) != allowed:
        raise StoreError("record has unknown or missing fields")
    gates = value["gates"]
    if not isinstance(gates, Mapping):
        raise StoreError("record gates must be an object")
    return EvidenceRecord(
        schema_version=value["schema_version"], experiment_id=value["experiment_id"],
        stage=value["stage"], verdict=GateVerdict(value["verdict"]),
        predecessor_root=value["predecessor_root"], manifest_root=value["manifest_root"],
        matrix_root=value["matrix_root"], oracle_root=value["oracle_root"],
        candidate_root=value["candidate_root"], trusted_raw_event_root=value["trusted_raw_event_root"],
        gates={str(k): GateVerdict(v) for k, v in gates.items()},
        measurements=value["measurements"], failures=tuple(value["failures"]),
        verifier_signature=value["verifier_signature"], record_root=value["record_root"],
    )


__all__ = ["EvidenceStore", "IdentitySealer", "StoreError"]
