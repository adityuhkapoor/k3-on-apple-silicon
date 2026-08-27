"""Verifier-owned trace request and coverage validation.

This adapter is transport-neutral: the warm-runtime launcher supplies the
events to :class:`TrustedTraceCollector`; this module validates the request,
descriptor root, and consecutive-token coverage before evidence is created.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping, Sequence

from .trusted_runtime import EventDescriptor, RuntimeProtocolError, TrustedEvent, TrustedTraceCollector


class TraceRequestError(ValueError):
    pass


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise TraceRequestError(f"non-canonical trace request: {exc}") from exc


def descriptor_root(descriptors: Sequence[EventDescriptor]) -> str:
    payload = []
    for item in descriptors:
        payload.append({"event_id": item.event_id, "sequence_domain": item.sequence_domain,
                        "layer": item.layer, "position": item.position, "dtype": item.dtype,
                        "shape": list(item.shape), "byte_order": item.byte_order,
                        "expected_bytes": item.expected_bytes, "chunk_sizes": list(item.chunk_sizes)})
    return hashlib.sha256(_canonical(payload)).hexdigest()


@dataclass(frozen=True)
class TraceRequest:
    trace_id: str
    input_token_ids: tuple[int, ...]
    reset_nonce: str
    generated_steps: int
    descriptor_root: str
    stage: str
    cache_policy: str

    @classmethod
    def parse(cls, value: Mapping[str, Any]) -> "TraceRequest":
        required = {"trace_id", "input_token_ids", "reset_nonce", "generated_steps",
                    "descriptor_root", "stage", "cache_policy"}
        if not isinstance(value, Mapping) or set(value) != required:
            raise TraceRequestError("trace request has unknown or missing fields")
        ids = value["input_token_ids"]
        if not isinstance(ids, list) or not ids or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in ids):
            raise TraceRequestError("input_token_ids must be non-empty non-negative integers")
        if not isinstance(value["generated_steps"], int) or isinstance(value["generated_steps"], bool) or value["generated_steps"] <= 0:
            raise TraceRequestError("generated_steps must be positive")
        for key in ("trace_id", "reset_nonce", "descriptor_root", "stage", "cache_policy"):
            if not isinstance(value[key], str) or not value[key]:
                raise TraceRequestError(f"{key} must be non-empty")
        return cls(value["trace_id"], tuple(ids), value["reset_nonce"], value["generated_steps"],
                   value["descriptor_root"], value["stage"], value["cache_policy"])


@dataclass(frozen=True)
class TraceCoverage:
    event_root: str
    generated_steps: int
    layers: tuple[int, ...]
    event_count: int


class VerifierTraceAdapter:
    """Bind one collector to one trusted request and derive coverage."""

    def __init__(self, request: TraceRequest, descriptors: Sequence[EventDescriptor], collector: TrustedTraceCollector):
        if request.descriptor_root != descriptor_root(descriptors):
            raise TraceRequestError("request descriptor root does not match trusted table")
        if collector.descriptors != tuple(descriptors):
            raise TraceRequestError("collector descriptor table differs from trusted table")
        self.request = request
        self.descriptors = tuple(descriptors)
        self.collector = collector

    def finalize(self) -> TraceCoverage:
        try:
            event_root = self.collector.finalize()
        except RuntimeProtocolError:
            raise
        token_in = {event.position for event in self.collector.events if event.event_id.startswith("token_in:")}
        token_out = {event.position for event in self.collector.events if event.event_id.startswith("token_out:")}
        required_steps = set(range(self.request.generated_steps))
        if token_in != required_steps or token_out != required_steps:
            raise TraceRequestError("trace lacks complete consecutive token input/output coverage")
        layers = tuple(sorted({event.layer for event in self.collector.events if event.layer is not None}))
        if not layers:
            raise TraceRequestError("trace lacks layer coverage")
        return TraceCoverage(event_root, self.request.generated_steps, layers, len(self.collector.events))


__all__ = ["TraceCoverage", "TraceRequest", "TraceRequestError", "VerifierTraceAdapter", "descriptor_root"]
