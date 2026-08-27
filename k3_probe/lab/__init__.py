"""Trusted, model-free primitives for the autonomous experiment laboratory.

The laboratory layer is intentionally separate from inference and the existing
operator harness.  It validates experiment metadata and evidence envelopes;
only a future verifier-owned runtime adapter may issue promotion evidence.
"""

from .evidence import (
    EvidenceChain, EvidenceError, EvidenceRecord, GateVerdict,
    ed25519_signer, ed25519_verifier, hmac_signer, hmac_verifier,
)
from .trusted_runtime import (
    EventDescriptor,
    LaunchAttestation,
    RuntimeProtocolError,
    TrustedEvent,
    TrustedTraceCollector,
)
from .store import EvidenceStore, IdentitySealer, StoreError
from .trace_adapter import TraceCoverage, TraceRequest, TraceRequestError, VerifierTraceAdapter, descriptor_root
from .manifest import (
    CandidateProposal,
    ClaimClass,
    ManifestValidationError,
    PromotionStateMachine,
    PromotionTransitionError,
    ResolvedExperimentManifest,
    Stage,
    StageStatus,
    TrustedResolution,
    TrustLevel,
    resolve_proposal,
)

__all__ = [
    "CandidateProposal", "ClaimClass", "EvidenceChain", "EvidenceError", "EvidenceRecord",
    "EventDescriptor", "GateVerdict", "LaunchAttestation", "ManifestValidationError", "PromotionStateMachine", "PromotionTransitionError",
    "hmac_signer", "hmac_verifier",
    "ed25519_signer", "ed25519_verifier",
    "RuntimeProtocolError", "TrustedEvent", "TrustedTraceCollector",
    "EvidenceStore", "IdentitySealer", "StoreError",
    "TraceCoverage", "TraceRequest", "TraceRequestError", "VerifierTraceAdapter", "descriptor_root",
    "ResolvedExperimentManifest", "Stage", "StageStatus", "TrustedResolution", "TrustLevel",
    "resolve_proposal",
]
