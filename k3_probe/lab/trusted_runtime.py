"""Trusted raw-event collection primitives for promotion verification.

Workers are allowed to supply only bytes at verifier-defined locations.  In
particular, a worker does *not* choose what an event means: the verifier-owned
``EventDescriptor`` table fixes the event identity, ordering domain, tensor
metadata, and framing before the worker starts.  The collector derives all
hashes and trace roots from those bytes.

This is deliberately model-free and transport-agnostic.  A future warm-runtime
adapter can put it behind a verifier-created Unix socket without changing its
canonicalization or fail-closed behaviour.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping, Sequence

from .manifest import TrustLevel


class RuntimeProtocolError(ValueError):
    """Raised when a worker violates the verifier-owned raw-event protocol."""


MAX_EVENT_BYTES = 64 * 1024 * 1024
MAX_TOTAL_EVENT_BYTES = 4 * 1024 * 1024 * 1024
_HANDSHAKE_FIELDS = frozenset({
    "pid", "parent_pid", "nonce", "source_root", "executable_root",
})
_EVENT_FIELDS = frozenset({"seq", "event_id", "chunk_index", "payload_b64"})
_CANONICAL_BYTE_ORDERS = frozenset({"little", "big", "native"})


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise RuntimeProtocolError(f"non-canonical protocol value: {exc}") from exc


@dataclass(frozen=True)
class EventDescriptor:
    """Verifier-owned declaration for one complete logical raw observable.

    ``chunk_sizes`` is the required ordered framing of the observable.  It is
    explicit even for a one-frame event, which prevents a worker from changing
    chunking to hide omitted or duplicated bytes.  The descriptor table order
    is the trusted event order; the worker may not select a different event.
    """

    event_id: str
    sequence_domain: str
    layer: int | None
    position: int | None
    dtype: str
    shape: tuple[int, ...]
    byte_order: str
    expected_bytes: int
    chunk_sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id or len(self.event_id) > 256:
            raise RuntimeProtocolError("event descriptor event_id must be a bounded non-empty string")
        if not isinstance(self.sequence_domain, str) or not self.sequence_domain or len(self.sequence_domain) > 128:
            raise RuntimeProtocolError("event descriptor sequence_domain must be a bounded non-empty string")
        for name, value in (("layer", self.layer), ("position", self.position)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise RuntimeProtocolError(f"event descriptor {name} must be a non-negative integer or None")
        if not isinstance(self.dtype, str) or not self.dtype or len(self.dtype) > 64:
            raise RuntimeProtocolError("event descriptor dtype must be a bounded non-empty string")
        if self.byte_order not in _CANONICAL_BYTE_ORDERS:
            raise RuntimeProtocolError("event descriptor byte_order is not canonical")
        # ``()`` is the canonical shape of a scalar observable.
        if not isinstance(self.shape, tuple):
            raise RuntimeProtocolError("event descriptor shape must be a tuple")
        if any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in self.shape):
            raise RuntimeProtocolError("event descriptor shape dimensions must be non-negative integers")
        if isinstance(self.expected_bytes, bool) or not isinstance(self.expected_bytes, int) or not (0 < self.expected_bytes <= MAX_TOTAL_EVENT_BYTES):
            raise RuntimeProtocolError("event descriptor expected_bytes is out of bounds")
        if not isinstance(self.chunk_sizes, tuple) or not self.chunk_sizes:
            raise RuntimeProtocolError("event descriptor chunk_sizes must be a non-empty tuple")
        if any(isinstance(size, bool) or not isinstance(size, int) or not (0 < size <= MAX_EVENT_BYTES)
               for size in self.chunk_sizes):
            raise RuntimeProtocolError("event descriptor chunk size is out of bounds")
        if sum(self.chunk_sizes) != self.expected_bytes:
            raise RuntimeProtocolError("event descriptor chunk sizes do not equal expected_bytes")

    @property
    def chunk_count(self) -> int:
        return len(self.chunk_sizes)


@dataclass(frozen=True)
class LaunchAttestation:
    """Expected identity computed by the trusted launcher, not the worker."""

    pid: int
    parent_pid: int
    nonce: str
    source_root: str
    executable_root: str
    trust_level: TrustLevel

    def __post_init__(self) -> None:
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in (self.pid, self.parent_pid)):
            raise RuntimeProtocolError("launch PIDs must be positive integers")
        if not all(isinstance(v, str) and v for v in
                   (self.nonce, self.source_root, self.executable_root)):
            raise RuntimeProtocolError("launch identity fields must be non-empty")
        if not isinstance(self.trust_level, TrustLevel):
            raise RuntimeProtocolError("trust_level must be a TrustLevel")


@dataclass(frozen=True)
class TrustedEvent:
    """An event canonicalized using its verifier-owned descriptor."""

    sequence: int
    event_id: str
    chunk_index: int
    sequence_domain: str
    layer: int | None
    position: int | None
    dtype: str
    shape: tuple[int, ...]
    byte_order: str
    payload: bytes
    payload_sha256: str

    @property
    def kind(self) -> str:
        """Compatibility alias; new consumers must use ``event_id``."""
        return self.event_id


class TrustedTraceCollector:
    """Collect raw bytes under a trusted attestation and descriptor schedule.

    All protocol and finalization failures terminally abort the collector.
    The launcher must then kill/reap the corresponding worker; this class
    exposes ``aborted`` and ``abort_reason`` so that adapter can do so without
    trying to repair a failed trace.
    """

    def __init__(
        self,
        attestation: LaunchAttestation,
        descriptors: Sequence[EventDescriptor],
        *,
        max_events: int = 100_000,
        max_total_bytes: int | None = None,
    ) -> None:
        if isinstance(max_events, bool) or not isinstance(max_events, int) or not (0 < max_events <= 10_000_000):
            raise RuntimeProtocolError("max_events must be a bounded positive integer")
        if not isinstance(descriptors, Sequence) or isinstance(descriptors, (str, bytes)):
            raise RuntimeProtocolError("descriptors must be a non-empty sequence")
        table = tuple(descriptors)
        if not table or any(not isinstance(item, EventDescriptor) for item in table):
            raise RuntimeProtocolError("descriptors must be a non-empty EventDescriptor sequence")
        if len({item.event_id for item in table}) != len(table):
            raise RuntimeProtocolError("event descriptor IDs must be unique")
        expected_frame_count = sum(item.chunk_count for item in table)
        if expected_frame_count > max_events:
            raise RuntimeProtocolError("descriptor table exceeds max_events")
        expected_total_bytes = sum(item.expected_bytes for item in table)
        if max_total_bytes is None:
            max_total_bytes = expected_total_bytes
        if (isinstance(max_total_bytes, bool) or not isinstance(max_total_bytes, int)
                or not (0 < max_total_bytes <= MAX_TOTAL_EVENT_BYTES)):
            raise RuntimeProtocolError("max_total_bytes must be a bounded positive integer")
        if expected_total_bytes > max_total_bytes:
            raise RuntimeProtocolError("descriptor table exceeds global byte cap")

        self.attestation = attestation
        self.descriptors = table
        self.max_events = max_events
        self.max_total_bytes = max_total_bytes
        self._schedule = tuple(
            (descriptor, chunk_index)
            for descriptor in table
            for chunk_index in range(descriptor.chunk_count)
        )
        self._events: list[TrustedEvent] = []
        self._total_bytes = 0
        self._handshake_ok = False
        self._finalized = False
        self._aborted = False
        self._abort_reason: str | None = None

    def _ensure_live(self) -> None:
        if self._aborted:
            raise RuntimeProtocolError(f"trace is terminally aborted: {self._abort_reason}")

    def _abort(self, exc: RuntimeProtocolError) -> None:
        self._aborted = True
        self._abort_reason = str(exc)

    def abort_from_transport(self, reason: str) -> None:
        """Terminally abort after a verifier-owned transport failure.

        Socket framing, peer identity, and deadline failures happen before a
        worker message can reach :meth:`accept_handshake` or
        :meth:`accept_event`.  A transport adapter uses this narrow method so
        such failures cannot leave a collector reusable with another worker.
        ``reason`` must be a verifier-generated summary; callers must never
        pass raw worker payloads, token prefixes, or paths.
        """
        if self._finalized:
            raise RuntimeProtocolError("cannot abort a finalized trace")
        if self._aborted:
            return
        if not isinstance(reason, str) or not reason or len(reason) > 256:
            raise RuntimeProtocolError("transport abort reason is invalid")
        self._aborted = True
        self._abort_reason = f"transport: {reason}"

    def _run_protocol(self, operation):
        self._ensure_live()
        try:
            return operation()
        except RuntimeProtocolError as exc:
            self._abort(exc)
            raise

    def accept_handshake(self, worker_message: Mapping[str, Any]) -> None:
        def operation() -> None:
            if self._handshake_ok:
                raise RuntimeProtocolError("duplicate handshake")
            if not isinstance(worker_message, Mapping) or set(worker_message) != _HANDSHAKE_FIELDS:
                raise RuntimeProtocolError("handshake has invalid fields")
            expected = {
                "pid": self.attestation.pid,
                "parent_pid": self.attestation.parent_pid,
                "nonce": self.attestation.nonce,
                "source_root": self.attestation.source_root,
                "executable_root": self.attestation.executable_root,
            }
            if dict(worker_message) != expected:
                raise RuntimeProtocolError("worker handshake does not match trusted launch attestation")
            self._handshake_ok = True

        self._run_protocol(operation)

    def accept_event(self, worker_message: Mapping[str, Any]) -> TrustedEvent:
        def operation() -> TrustedEvent:
            if not self._handshake_ok:
                raise RuntimeProtocolError("event arrived before handshake")
            if self._finalized:
                raise RuntimeProtocolError("event arrived after finalization")
            if len(self._events) >= self.max_events:
                raise RuntimeProtocolError("event limit exceeded")
            if len(self._events) >= len(self._schedule):
                raise RuntimeProtocolError("worker sent more frames than the descriptor schedule")
            if not isinstance(worker_message, Mapping) or set(worker_message) != _EVENT_FIELDS:
                raise RuntimeProtocolError("event has invalid fields; worker digests, roots, and verdicts are forbidden")
            seq = worker_message["seq"]
            if isinstance(seq, bool) or not isinstance(seq, int) or seq != len(self._events):
                raise RuntimeProtocolError("event sequence is not contiguous")
            expected_descriptor, expected_chunk_index = self._schedule[seq]
            event_id = worker_message["event_id"]
            chunk_index = worker_message["chunk_index"]
            if event_id != expected_descriptor.event_id or chunk_index != expected_chunk_index:
                raise RuntimeProtocolError("event does not match the verifier-owned descriptor schedule")
            encoded = worker_message["payload_b64"]
            if not isinstance(encoded, str):
                raise RuntimeProtocolError("payload_b64 must be a string")
            try:
                payload = base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError) as exc:
                raise RuntimeProtocolError("payload_b64 is not valid base64") from exc
            expected_size = expected_descriptor.chunk_sizes[expected_chunk_index]
            if len(payload) != expected_size:
                raise RuntimeProtocolError("event payload length does not match descriptor chunk size")
            if self._total_bytes + len(payload) > self.max_total_bytes:
                raise RuntimeProtocolError("global raw-event byte cap exceeded")
            event = TrustedEvent(
                sequence=seq,
                event_id=expected_descriptor.event_id,
                chunk_index=expected_chunk_index,
                sequence_domain=expected_descriptor.sequence_domain,
                layer=expected_descriptor.layer,
                position=expected_descriptor.position,
                dtype=expected_descriptor.dtype,
                shape=expected_descriptor.shape,
                byte_order=expected_descriptor.byte_order,
                payload=payload,
                payload_sha256=_digest(payload),
            )
            self._events.append(event)
            self._total_bytes += len(payload)
            return event

        return self._run_protocol(operation)

    def finalize(self) -> str:
        def operation() -> str:
            if not self._handshake_ok:
                raise RuntimeProtocolError("cannot finalize before handshake")
            if self._finalized:
                raise RuntimeProtocolError("trace already finalized")
            if len(self._events) != len(self._schedule):
                raise RuntimeProtocolError("required verifier-owned raw events are missing")
            if self._total_bytes != sum(descriptor.expected_bytes for descriptor in self.descriptors):
                raise RuntimeProtocolError("raw-event byte total does not match descriptor table")
            leaves = [
                _json_bytes({
                    "seq": event.sequence,
                    "event_id": event.event_id,
                    "chunk_index": event.chunk_index,
                    "sequence_domain": event.sequence_domain,
                    "layer": event.layer,
                    "position": event.position,
                    "dtype": event.dtype,
                    "shape": event.shape,
                    "byte_order": event.byte_order,
                    "payload_sha256": event.payload_sha256,
                })
                for event in self._events
            ]
            root = _digest(b"".join(hashlib.sha256(leaf).digest() for leaf in leaves))
            self._finalized = True
            return root

        return self._run_protocol(operation)

    @property
    def events(self) -> tuple[TrustedEvent, ...]:
        return tuple(self._events)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def finalized(self) -> bool:
        return self._finalized

    @property
    def aborted(self) -> bool:
        return self._aborted

    @property
    def abort_reason(self) -> str | None:
        return self._abort_reason

    def assert_promotion_ready(self) -> None:
        self._ensure_live()
        if self.attestation.trust_level is not TrustLevel.PROMOTION_ISOLATED:
            raise RuntimeProtocolError("same-host diagnostic evidence cannot promote")
        if not self._finalized:
            raise RuntimeProtocolError("trace must be finalized before promotion")
