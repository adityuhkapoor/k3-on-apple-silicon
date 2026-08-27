"""Fail-closed evidence envelopes for the autonomous experiment laboratory.

This module is model-free.  Candidate JSON is never a trusted verdict: a
promotion envelope must carry a trusted raw-event root, a resolved-manifest
root, and a verifier signature supplied by an external signer.  The default
signer is deliberately absent so same-user diagnostics cannot accidentally be
represented as promotion evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import hmac
import json
import re
import base64
from typing import Any, Callable, Mapping


class EvidenceError(ValueError):
    """Raised when an evidence record or chain is malformed."""


_HEX = re.compile(r"^[0-9a-f]{64}$")
_SIGNATURE_FIELDS = frozenset({"key_id", "alg", "signature"})


class GateVerdict(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PASS = "PASS"
    FAIL = "FAIL"
    INCOMPLETE = "INCOMPLETE"
    UNMEASURED = "UNMEASURED"
    RETAINED_DIAGNOSTIC = "RETAINED_DIAGNOSTIC"
    REJECTED = "REJECTED"
    PROMOTABLE = "PROMOTABLE"


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise EvidenceError(f"evidence is not canonical JSON: {exc}") from exc


def _root(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


@dataclass(frozen=True)
class EvidenceRecord:
    """One immutable stage result, including its hash-chain predecessor."""

    schema_version: int
    experiment_id: str
    stage: str
    verdict: GateVerdict
    predecessor_root: str | None
    manifest_root: str
    matrix_root: str
    oracle_root: str
    candidate_root: str
    trusted_raw_event_root: str | None
    gates: Mapping[str, GateVerdict]
    measurements: Mapping[str, Any]
    failures: tuple[Mapping[str, Any], ...]
    verifier_signature: Mapping[str, str] | None
    record_root: str

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise EvidenceError("unsupported evidence schema version")
        for name in ("manifest_root", "matrix_root", "oracle_root", "candidate_root", "record_root"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _HEX.fullmatch(value):
                raise EvidenceError(f"{name} must be a lowercase SHA-256 digest")
        for name in ("predecessor_root", "trusted_raw_event_root"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not _HEX.fullmatch(value)):
                raise EvidenceError(f"{name} must be null or a lowercase SHA-256 digest")
        if not isinstance(self.verdict, GateVerdict):
            raise EvidenceError("verdict must be a GateVerdict")
        # A valid-looking digest is not enough for persisted evidence.  Check
        # the canonical payload at construction time so forged records cannot
        # enter an EvidenceStore and survive until a later audit.
        if self.record_root != hashlib.sha256(_record_payload(self)).hexdigest():
            raise EvidenceError("record_root does not match the canonical record payload")
        if self.verifier_signature is not None:
            sig = self.verifier_signature
            if set(sig) != _SIGNATURE_FIELDS or sig.get("alg") not in {"hmac-sha256", "ed25519"} or not sig.get("key_id"):
                raise EvidenceError("verifier_signature has an invalid structured format")
            if not isinstance(sig.get("signature"), str) or not sig["signature"]:
                raise EvidenceError("verifier_signature.signature must be non-empty text")
            if sig["alg"] == "hmac-sha256" and not _HEX.fullmatch(sig["signature"]):
                raise EvidenceError("HMAC signature must be a lowercase SHA-256 digest")
            if sig["alg"] == "ed25519":
                try:
                    if len(base64.b64decode(sig["signature"], validate=True)) != 64:
                        raise ValueError
                except (ValueError, TypeError):
                    raise EvidenceError("Ed25519 signature must be base64-encoded 64 bytes")

    @classmethod
    def create(
        cls,
        *,
        experiment_id: str,
        stage: str,
        verdict: GateVerdict,
        manifest_root: str,
        matrix_root: str,
        oracle_root: str,
        candidate_root: str,
        predecessor_root: str | None = None,
        trusted_raw_event_root: str | None = None,
        gates: Mapping[str, GateVerdict] | None = None,
        measurements: Mapping[str, Any] | None = None,
        failures: tuple[Mapping[str, Any], ...] = (),
        signer: Callable[[bytes], Mapping[str, str]] | None = None,
    ) -> "EvidenceRecord":
        for name, value in (("experiment_id", experiment_id), ("stage", stage),
                            ("manifest_root", manifest_root), ("matrix_root", matrix_root),
                            ("oracle_root", oracle_root), ("candidate_root", candidate_root)):
            if not isinstance(value, str) or not value:
                raise EvidenceError(f"{name} must be a non-empty string")
        if not isinstance(verdict, GateVerdict):
            raise EvidenceError("verdict must be a GateVerdict")
        if predecessor_root is not None and (not isinstance(predecessor_root, str) or not predecessor_root):
            raise EvidenceError("predecessor_root must be null or non-empty")
        if trusted_raw_event_root is None and verdict is GateVerdict.PROMOTABLE:
            raise EvidenceError("PROMOTABLE evidence requires trusted raw events")
        normalized_gates = {str(k): GateVerdict(v) for k, v in dict(gates or {}).items()}
        payload = {
            "schema_version": 1, "experiment_id": experiment_id, "stage": stage,
            "verdict": verdict.value, "predecessor_root": predecessor_root,
            "manifest_root": manifest_root, "matrix_root": matrix_root,
            "oracle_root": oracle_root, "candidate_root": candidate_root,
            "trusted_raw_event_root": trusted_raw_event_root,
            "gates": {k: v.value for k, v in sorted(normalized_gates.items())},
            "measurements": dict(measurements or {}),
            "failures": list(failures),
        }
        encoded = _canonical(payload)
        signature = signer(encoded) if signer is not None else None
        if signature is not None and not isinstance(signature, Mapping):
            raise EvidenceError("signer must return a structured signature")
        return cls(
            schema_version=1,
            experiment_id=experiment_id,
            stage=stage,
            verdict=verdict,
            predecessor_root=predecessor_root,
            manifest_root=manifest_root,
            matrix_root=matrix_root,
            oracle_root=oracle_root,
            candidate_root=candidate_root,
            trusted_raw_event_root=trusted_raw_event_root,
            gates=normalized_gates,
            measurements=dict(measurements or {}),
            failures=tuple(failures),
            verifier_signature=signature,
            record_root=_root(payload),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "stage": self.stage,
            "verdict": self.verdict.value,
            "predecessor_root": self.predecessor_root,
            "manifest_root": self.manifest_root,
            "matrix_root": self.matrix_root,
            "oracle_root": self.oracle_root,
            "candidate_root": self.candidate_root,
            "trusted_raw_event_root": self.trusted_raw_event_root,
            "gates": {k: v.value for k, v in sorted(self.gates.items())},
            "measurements": dict(self.measurements),
            "failures": list(self.failures),
            "verifier_signature": self.verifier_signature,
            "record_root": self.record_root,
        }

    def verify_signature(self, verifier: Callable[[bytes, Mapping[str, str]], bool] | None) -> None:
        if self.verifier_signature is None:
            raise EvidenceError("evidence record is unsigned")
        if verifier is None or not verifier(_record_payload(self), self.verifier_signature):
            raise EvidenceError("verifier signature did not validate")


class EvidenceChain:
    """Append-only in-memory chain; persistence belongs to the trusted writer."""

    def __init__(self, *, verifier: Callable[[bytes, Mapping[str, str]], bool] | None = None) -> None:
        self._records: list[EvidenceRecord] = []
        self._verifier = verifier

    @property
    def records(self) -> tuple[EvidenceRecord, ...]:
        return tuple(self._records)

    @property
    def tip(self) -> str | None:
        return self._records[-1].record_root if self._records else None

    def append(self, record: EvidenceRecord) -> EvidenceRecord:
        if record.predecessor_root != self.tip:
            raise EvidenceError("evidence predecessor does not match chain tip")
        if record.verdict is GateVerdict.PROMOTABLE and not record.verifier_signature:
            raise EvidenceError("PROMOTABLE evidence requires a verifier signature")
        if record.verifier_signature is not None:
            if self._verifier is None:
                raise EvidenceError("signed evidence requires a trusted verifier")
            if not self._verifier(_record_payload(record), record.verifier_signature):
                raise EvidenceError("verifier signature did not validate")
        if any(existing.record_root == record.record_root for existing in self._records):
            raise EvidenceError("duplicate evidence record")
        self._records.append(record)
        return record

    def verify(self) -> None:
        previous = None
        for record in self._records:
            if record.predecessor_root != previous:
                raise EvidenceError("broken evidence hash chain")
            if record.record_root != _root({
                "schema_version": record.schema_version,
                "experiment_id": record.experiment_id,
                "stage": record.stage,
                "verdict": record.verdict.value,
                "predecessor_root": record.predecessor_root,
                "manifest_root": record.manifest_root,
                "matrix_root": record.matrix_root,
                "oracle_root": record.oracle_root,
                "candidate_root": record.candidate_root,
                "trusted_raw_event_root": record.trusted_raw_event_root,
                "gates": {k: v.value for k, v in sorted(record.gates.items())},
                "measurements": dict(record.measurements),
                "failures": list(record.failures),
            }):
                raise EvidenceError("evidence record root mismatch")
            if record.verifier_signature is not None:
                if self._verifier is None or not self._verifier(_record_payload(record), record.verifier_signature):
                    raise EvidenceError("verifier signature did not validate")
            previous = record.record_root


def _record_payload(record: EvidenceRecord) -> bytes:
    return _canonical({
        "schema_version": record.schema_version,
        "experiment_id": record.experiment_id,
        "stage": record.stage,
        "verdict": record.verdict.value,
        "predecessor_root": record.predecessor_root,
        "manifest_root": record.manifest_root,
        "matrix_root": record.matrix_root,
        "oracle_root": record.oracle_root,
        "candidate_root": record.candidate_root,
        "trusted_raw_event_root": record.trusted_raw_event_root,
        "gates": {k: v.value for k, v in sorted(record.gates.items())},
        "measurements": dict(record.measurements),
        "failures": list(record.failures),
    })


def hmac_signer(key_id: str, secret: bytes) -> Callable[[bytes], Mapping[str, str]]:
    """Build a verifier-owned signer for tests/local trusted storage."""
    if not key_id or not isinstance(secret, bytes) or not secret:
        raise EvidenceError("key_id and non-empty secret are required")
    def sign(payload: bytes) -> Mapping[str, str]:
        return {"key_id": key_id, "alg": "hmac-sha256",
                "signature": hmac.new(secret, payload, hashlib.sha256).hexdigest()}
    return sign


def hmac_verifier(secrets: Mapping[str, bytes]) -> Callable[[bytes, Mapping[str, str]], bool]:
    """Build a verifier-owned signature checker; secrets never enter evidence."""
    frozen = dict(secrets)
    def verify(payload: bytes, signature: Mapping[str, str]) -> bool:
        key = frozen.get(signature.get("key_id"))
        if key is None or signature.get("alg") != "hmac-sha256":
            return False
        expected = hmac.new(key, payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, signature.get("signature", ""))
    return verify


def ed25519_signer(key_id: str, private_key: bytes) -> Callable[[bytes], Mapping[str, str]]:
    """Create an Ed25519 signer when the optional crypto backend is installed.

    The dependency is intentionally optional: absence is a hard error, never a
    fallback to HMAC.  The domain prefix prevents a signature from being
    replayed as an unrelated artifact type.
    """
    if not isinstance(key_id, str) or not key_id or not isinstance(private_key, bytes):
        raise EvidenceError("key_id and private_key are required")
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        key = Ed25519PrivateKey.from_private_bytes(private_key)
    except ImportError as exc:
        raise EvidenceError("Ed25519 provider unavailable; install cryptography") from exc
    except ValueError as exc:
        raise EvidenceError("invalid Ed25519 private key") from exc
    def sign(payload: bytes) -> Mapping[str, str]:
        signed = key.sign(b"K3-EVIDENCE-V1\\0" + payload)
        return {"key_id": key_id, "alg": "ed25519", "signature": base64.b64encode(signed).decode("ascii")}
    return sign


def ed25519_verifier(public_keys: Mapping[str, bytes]) -> Callable[[bytes, Mapping[str, str]], bool]:
    """Create a strict public-key verifier; unknown keys fail closed."""
    frozen = dict(public_keys)
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as exc:
        raise EvidenceError("Ed25519 provider unavailable; install cryptography") from exc
    def verify(payload: bytes, signature: Mapping[str, str]) -> bool:
        if signature.get("alg") != "ed25519":
            return False
        raw_key = frozen.get(signature.get("key_id"))
        try:
            key = Ed25519PublicKey.from_public_bytes(raw_key) if isinstance(raw_key, bytes) else None
            raw_sig = base64.b64decode(signature.get("signature", ""), validate=True)
            if key is None or len(raw_sig) != 64:
                return False
            key.verify(raw_sig, b"K3-EVIDENCE-V1\\0" + payload)
            return True
        except (ValueError, TypeError):
            return False
    return verify
