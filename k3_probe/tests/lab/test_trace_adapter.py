import base64

import pytest

from k3_probe.lab.manifest import TrustLevel
from k3_probe.lab.trace_adapter import TraceRequest, TraceRequestError, VerifierTraceAdapter, descriptor_root
from k3_probe.lab.trusted_runtime import EventDescriptor, LaunchAttestation, TrustedTraceCollector


def _descriptors():
    return tuple(EventDescriptor(event_id=name, sequence_domain="decode", layer=0 if "logits" in name else None,
                                 # The three observables belong to the same
                                 # generated position; descriptor position is
                                 # trusted metadata, not the table index.
                                 position=0, dtype="u1", shape=(1,), byte_order="little",
                                 expected_bytes=1, chunk_sizes=(1,))
                 for pos, name in enumerate(("token_in:0", "token_out:0", "logits:0")))


def _adapter():
    descriptors = _descriptors()
    request = TraceRequest("trace", (42,), "reset", 1, descriptor_root(descriptors), "isolated_real_case", "cold")
    collector = TrustedTraceCollector(LaunchAttestation(10, 1, "n", "s", "e", TrustLevel.PROMOTION_ISOLATED), descriptors)
    collector.accept_handshake({"pid": 10, "parent_pid": 1, "nonce": "n", "source_root": "s", "executable_root": "e"})
    return VerifierTraceAdapter(request, descriptors, collector)


def test_trace_adapter_requires_consecutive_token_events():
    adapter = _adapter()
    for seq, event_id in enumerate(("token_in:0", "token_out:0", "logits:0")):
        adapter.collector.accept_event({"seq": seq, "event_id": event_id, "chunk_index": 0,
                                        "payload_b64": base64.b64encode(b"x").decode()})
    coverage = adapter.finalize()
    assert coverage.generated_steps == 1
    assert coverage.event_count == 3


def test_trace_request_and_descriptor_root_are_closed():
    with pytest.raises(TraceRequestError):
        TraceRequest.parse({"trace_id": "x"})
    descriptors = _descriptors()
    with pytest.raises(TraceRequestError):
        VerifierTraceAdapter(TraceRequest("trace", (42,), "reset", 1, "0" * 64,
                                          "isolated_real_case", "cold"), descriptors,
                             TrustedTraceCollector(LaunchAttestation(10, 1, "n", "s", "e", TrustLevel.PROMOTION_ISOLATED), descriptors))
