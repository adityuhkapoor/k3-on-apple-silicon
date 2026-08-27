"""Fail-closed entry point for warm-runtime verification.

The model-free transport and evidence primitives are usable today.  The real
oracle/golden ceremony and OS-isolated warm adapter are deliberately not
silently emulated here: until they are installed, this command returns a
terminal ``UNMEASURED`` result instead of manufacturing promotion evidence.
``--protocol-self-test`` is the only zero-model execution path and exercises
the verifier-owned framing boundary without touching production inference.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence


class VerificationUnavailable(RuntimeError):
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m k3_probe.lab.verify_runtime")
    parser.add_argument("--oracle")
    parser.add_argument("--suite")
    parser.add_argument("--candidate")
    parser.add_argument("--stage")
    parser.add_argument("--evidence-store")
    parser.add_argument("--protocol-self-test", action="store_true",
                        help="run only the model-free worker framing self-test")
    return parser


def _protocol_self_test() -> dict[str, str]:
    # Keep this deliberately small and deterministic.  The detailed adversarial
    # cases live in tests/lab/test_launch.py and test_trusted_runtime.py.
    from .trusted_runtime import EventDescriptor, LaunchAttestation, TrustLevel, TrustedTraceCollector
    descriptor = EventDescriptor("self_test", "diagnostic", None, 0, "u1", (1,), "little", 1, (1,))
    collector = TrustedTraceCollector(
        LaunchAttestation(1, 1, "self-test", "s" * 64, "e" * 64, TrustLevel.DIAGNOSTIC_SAME_HOST),
        (descriptor,),
    )
    collector.accept_handshake({"pid": 1, "parent_pid": 1, "nonce": "self-test",
                                "source_root": "s" * 64, "executable_root": "e" * 64})
    collector.accept_event({"seq": 0, "event_id": "self_test", "chunk_index": 0, "payload_b64": "eA=="})
    return {"status": "PASS", "trace_root": collector.finalize()}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.protocol_self_test:
        print(json.dumps(_protocol_self_test(), sort_keys=True))
        return 0
    required = (args.oracle, args.suite, args.candidate, args.stage, args.evidence_store)
    if any(value is None for value in required):
        build_parser().error("oracle, suite, candidate, stage, and evidence-store are required")
    # This is intentionally a hard stop.  A future implementation must wire
    # sealed oracle/suite certificates, OS attestation, and Ed25519-backed
    # evidence before this branch can launch a warm runtime.
    print("UNMEASURED: warm-runtime verifier adapter and isolated oracle ceremony are not installed",
          file=sys.stderr)
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
