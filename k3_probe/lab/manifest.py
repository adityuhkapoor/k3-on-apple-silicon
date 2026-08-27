"""Closed experiment manifests and an enforced promotion graph.

This module is deliberately model-free.  A :class:`CandidateProposal` is
untrusted input; it is useful only after :func:`resolve_proposal` has checked
its closed schema against trusted identities and the legal predecessor of the
requested stage.  The resulting :class:`ResolvedExperimentManifest` is a
canonical, content-addressed description suitable for a verifier-owned
evidence store.

The state machine here is intentionally smaller than the future runtime
launcher.  It makes two promises now: callers cannot skip a promotion stage,
and only an autoregressive decode claim at ``promotion_isolated`` may finish
as ``PROMOTABLE``.  It does *not* make candidate code trusted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = 1
_HEX = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_CASE_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")
_RELATIVE_PATH = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+-]*$")


class ManifestValidationError(ValueError):
    """Raised when an untrusted proposal cannot become a trusted manifest."""


class PromotionTransitionError(ManifestValidationError):
    """Raised when a caller tries to skip or rewrite promotion history."""


class Stage(StrEnum):
    MANIFEST_AUDIT = "manifest_audit"
    ISOLATED_REAL_CASE = "isolated_real_case"
    CAPTURED_REPLAY = "captured_replay"
    FULL_LAYER = "full_layer"
    ALL_92_LAYERS = "all_92_layers"
    RECURRENT_16 = "recurrent_16"
    RECURRENT_64 = "recurrent_64"
    CONFIRMATION_64_1 = "confirmation_64_1"
    CONFIRMATION_64_2 = "confirmation_64_2"
    CONFIRMATION_64_3 = "confirmation_64_3"
    DEFAULT_OFF_INTEGRATION = "default_off_integration"


class ClaimClass(StrEnum):
    """The strongest conclusion a candidate is permitted to seek."""

    OPERATOR = "operator"
    LAYER = "layer"
    PREFILL = "prefill"
    PERFECT_DRAFT_UPPER_BOUND = "perfect_draft_upper_bound"
    SPECULATIVE_UPPER_BOUND = "speculative_upper_bound"
    DECODE = "decode"


class TrustLevel(StrEnum):
    DIAGNOSTIC_SAME_HOST = "diagnostic_same_host"
    PROMOTION_ISOLATED = "promotion_isolated"


class StageStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PASS = "PASS"
    FAIL = "FAIL"
    INCOMPLETE = "INCOMPLETE"
    UNMEASURED = "UNMEASURED"
    RETAINED_DIAGNOSTIC = "RETAINED_DIAGNOSTIC"
    REJECTED = "REJECTED"
    PROMOTABLE = "PROMOTABLE"


_STAGES: tuple[Stage, ...] = tuple(Stage)
_PREDECESSOR: dict[Stage, Stage | None] = {
    stage: (_STAGES[index - 1] if index else None)
    for index, stage in enumerate(_STAGES)
}
_MAX_STAGE: dict[ClaimClass, Stage] = {
    ClaimClass.OPERATOR: Stage.FULL_LAYER,
    ClaimClass.LAYER: Stage.FULL_LAYER,
    ClaimClass.PREFILL: Stage.ALL_92_LAYERS,
    ClaimClass.PERFECT_DRAFT_UPPER_BOUND: Stage.RECURRENT_64,
    ClaimClass.SPECULATIVE_UPPER_BOUND: Stage.RECURRENT_64,
    ClaimClass.DECODE: Stage.DEFAULT_OFF_INTEGRATION,
}
_SURFACE_FOR_CLAIM: dict[ClaimClass, str] = {
    ClaimClass.OPERATOR: "operator",
    ClaimClass.LAYER: "layer",
    ClaimClass.PREFILL: "prefill",
    ClaimClass.PERFECT_DRAFT_UPPER_BOUND: "runtime",
    ClaimClass.SPECULATIVE_UPPER_BOUND: "runtime",
    ClaimClass.DECODE: "runtime",
}
_ALLOWED_ROUTE_STRATA = frozenset({"common", "rare", "cold"})
_IDENTITY_FIELDS = frozenset({
    "experiment_id", "family_id", "version", "hypothesis", "baseline_id",
    "candidate_source_root", "candidate_native_root", "oracle_root", "matrix_root",
    "driver_sha256", "launch_policy_root", "stage", "predecessor_evidence_root",
    "trust_level", "claim_class",
})
_SCOPE_FIELDS = frozenset({"surface", "optimized_boundaries", "allowed_files", "forbidden_paths"})
_INVARIANT_FIELDS = frozenset({
    "token", "logits", "hidden", "routes", "route_weights", "kda", "mla",
    "arithmetic_order", "quantization",
})
_MATRIX_FIELDS = frozenset({
    "public_case_ids", "held_out_matrix_root", "layers", "positions", "route_strata", "sessions",
})
_PERFORMANCE_FIELDS = frozenset({
    "metric", "minimum_speedup", "p90_regression_limit_ratio", "memory_limit_bytes",
    "memory_delta_limit_bytes", "search_space", "exploration_repeats", "confirmation_sessions",
})
_PROMOTION_FIELDS = frozenset({
    "required_previous_stage", "required_ablations", "rollback_conditions", "default_off",
})
_TOP_FIELDS = frozenset({
    "schema_version", "identity", "scope", "invariants", "matrix", "performance", "promotion",
})
_RESOLUTION_TOKEN = object()


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(_thaw_json(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ManifestValidationError(f"value is not canonical JSON: {exc}") from exc


def _root(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _freeze_json(value: Any) -> Any:
    """Make parsed JSON recursively immutable without changing its encoding."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    """Return ordinary JSON containers for canonical encoding/caller copies."""
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _closed_object(value: Any, required: frozenset[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestValidationError(f"{name} must be an object")
    fields = set(value)
    missing = required - fields
    extra = fields - required
    if missing or extra:
        raise ManifestValidationError(
            f"{name} has invalid fields (missing={sorted(missing)}, extra={sorted(extra)})"
        )
    return value


def _string(value: Any, name: str, *, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(value, str) or not value:
        raise ManifestValidationError(f"{name} must be a non-empty string")
    if pattern is not None and not pattern.fullmatch(value):
        raise ManifestValidationError(f"{name} has invalid syntax")
    return value


def _digest(value: Any, name: str, *, nullable: bool = False) -> str | None:
    if value is None and nullable:
        return None
    value = _string(value, name)
    if not _HEX.fullmatch(value):
        raise ManifestValidationError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _positive_int(value: Any, name: str, *, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ManifestValidationError(f"{name} must be a positive integer")
    if maximum is not None and value > maximum:
        raise ManifestValidationError(f"{name} must be <= {maximum}")
    return value


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ManifestValidationError(f"{name} must be a positive number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ManifestValidationError(f"{name} must be finite")
    return normalized


def _string_list(value: Any, name: str, *, pattern: re.Pattern[str] | None = None,
                 nonempty: bool = True) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or (nonempty and not value):
        raise ManifestValidationError(f"{name} must be a non-empty list")
    result = tuple(_string(item, f"{name}[]", pattern=pattern) for item in value)
    if len(result) != len(set(result)):
        raise ManifestValidationError(f"{name} must not contain duplicates")
    return result


def _parse_search_space(value: Any) -> str | Mapping[str, tuple[Any, ...]]:
    if value == "not_applicable":
        return value
    if not isinstance(value, Mapping) or not value:
        raise ManifestValidationError("performance.search_space must be 'not_applicable' or a non-empty object")
    normalized: dict[str, tuple[Any, ...]] = {}
    for key, choices in value.items():
        _string(key, "performance.search_space key", pattern=_IDENTIFIER)
        if not isinstance(choices, list) or not choices:
            raise ManifestValidationError(f"search dimension {key!r} must have a non-empty finite list")
        if any(isinstance(choice, (Mapping, list, tuple)) or choice is None for choice in choices):
            raise ManifestValidationError(f"search dimension {key!r} choices must be scalar canonical JSON values")
        encoded = [_canonical(choice) for choice in choices]
        if len(set(encoded)) != len(encoded):
            raise ManifestValidationError(f"search dimension {key!r} has duplicate choices")
        normalized[key] = tuple(choices)
    return MappingProxyType(dict(sorted(normalized.items())))


def predecessor_for(stage: Stage) -> Stage | None:
    """Return the one legal predecessor stage, or ``None`` for the audit."""
    return _PREDECESSOR[stage]


def max_stage_for(claim_class: ClaimClass) -> Stage:
    return _MAX_STAGE[claim_class]


@dataclass(frozen=True)
class TrustedResolution:
    """Trusted inputs supplied by the orchestrator, never by candidate code."""

    baseline_id: str
    candidate_source_root: str
    candidate_native_root: str
    oracle_root: str
    matrix_root: str
    driver_sha256: str
    launch_policy_root: str
    held_out_matrix_root: str
    public_case_ids: tuple[str, ...]
    trust_level: TrustLevel
    predecessor_evidence_root: str | None

    def __post_init__(self) -> None:
        _string(self.baseline_id, "trusted.baseline_id", pattern=_IDENTIFIER)
        for name in (
            "candidate_source_root", "candidate_native_root", "oracle_root", "matrix_root",
            "driver_sha256", "launch_policy_root", "held_out_matrix_root",
        ):
            _digest(getattr(self, name), f"trusted.{name}")
        if not isinstance(self.trust_level, TrustLevel):
            raise ManifestValidationError("trusted.trust_level must be a TrustLevel")
        _string_list(list(self.public_case_ids), "trusted.public_case_ids", pattern=_CASE_ID)
        _digest(self.predecessor_evidence_root, "trusted.predecessor_evidence_root", nullable=True)


@dataclass(frozen=True)
class CandidateProposal:
    """A parsed but still untrusted closed proposal."""

    value: Mapping[str, Any]
    proposal_root: str

    def __post_init__(self) -> None:
        _validate_proposal(self.value)
        if not isinstance(self.proposal_root, str) or self.proposal_root != _root(_thaw_json(self.value)):
            raise ManifestValidationError("candidate proposal root does not match its content")

    @classmethod
    def parse(cls, value: Mapping[str, Any]) -> "CandidateProposal":
        _validate_proposal(value)
        normalized = json.loads(_canonical(value))
        return cls(value=_freeze_json(normalized), proposal_root=_root(normalized))

    def to_dict(self) -> dict[str, Any]:
        return _thaw_json(self.value)


@dataclass(frozen=True)
class ResolvedExperimentManifest:
    """The trusted, canonical manifest that a coordinator may execute."""

    value: Mapping[str, Any]
    manifest_root: str
    _trusted_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._trusted_token is not _RESOLUTION_TOKEN:
            raise ManifestValidationError(
                "resolved manifests may only be constructed by resolve_proposal"
            )
        if not isinstance(self.value, Mapping) or not isinstance(self.manifest_root, str) or not _HEX.fullmatch(self.manifest_root):
            raise ManifestValidationError("resolved manifest identity is malformed")
        if _root(_thaw_json(self.value)) != self.manifest_root:
            raise ManifestValidationError("resolved manifest root does not match its content")

    @property
    def stage(self) -> Stage:
        return Stage(self.value["identity"]["stage"])

    @property
    def claim_class(self) -> ClaimClass:
        return ClaimClass(self.value["identity"]["claim_class"])

    @property
    def trust_level(self) -> TrustLevel:
        return TrustLevel(self.value["identity"]["trust_level"])

    @property
    def experiment_id(self) -> str:
        return str(self.value["identity"]["experiment_id"])

    @property
    def predecessor_evidence_root(self) -> str | None:
        return self.value["identity"]["predecessor_evidence_root"]

    def to_dict(self) -> dict[str, Any]:
        return json.loads(_canonical(self.value))


def _validate_proposal(value: Mapping[str, Any]) -> None:
    proposal = _closed_object(value, _TOP_FIELDS, "proposal")
    if proposal["schema_version"] != SCHEMA_VERSION:
        raise ManifestValidationError("unsupported proposal schema_version")

    identity = _closed_object(proposal["identity"], _IDENTITY_FIELDS, "identity")
    _string(identity["experiment_id"], "identity.experiment_id", pattern=_IDENTIFIER)
    _string(identity["family_id"], "identity.family_id", pattern=_IDENTIFIER)
    _positive_int(identity["version"], "identity.version")
    hypothesis = _string(identity["hypothesis"], "identity.hypothesis")
    if len(hypothesis) > 500:
        raise ManifestValidationError("identity.hypothesis must be <= 500 characters")
    _string(identity["baseline_id"], "identity.baseline_id", pattern=_IDENTIFIER)
    for field in (
        "candidate_source_root", "candidate_native_root", "oracle_root", "matrix_root",
        "driver_sha256", "launch_policy_root",
    ):
        _digest(identity[field], f"identity.{field}")
    try:
        stage = Stage(identity["stage"])
        claim_class = ClaimClass(identity["claim_class"])
        TrustLevel(identity["trust_level"])
    except ValueError as exc:
        raise ManifestValidationError("identity contains an unknown stage, claim class, or trust level") from exc
    predecessor = _digest(identity["predecessor_evidence_root"], "identity.predecessor_evidence_root", nullable=True)
    if (stage is Stage.MANIFEST_AUDIT) != (predecessor is None):
        raise ManifestValidationError("manifest audit requires null predecessor; later stages require one")
    if _STAGES.index(stage) > _STAGES.index(max_stage_for(claim_class)):
        raise ManifestValidationError("stage exceeds the maximum diagnostic/decode claim class")

    scope = _closed_object(proposal["scope"], _SCOPE_FIELDS, "scope")
    surface = _string(scope["surface"], "scope.surface")
    if surface != _SURFACE_FOR_CLAIM[claim_class]:
        raise ManifestValidationError("scope.surface contradicts identity.claim_class")
    boundaries = _string_list(scope["optimized_boundaries"], "scope.optimized_boundaries", pattern=_IDENTIFIER)
    allowed = _string_list(scope["allowed_files"], "scope.allowed_files", pattern=_RELATIVE_PATH)
    forbidden = _string_list(scope["forbidden_paths"], "scope.forbidden_paths", pattern=_RELATIVE_PATH)
    if not {"reference_fallback", "quantization_change", "order_change"}.issubset(forbidden):
        raise ManifestValidationError("scope.forbidden_paths must forbid fallback, quantization, and arithmetic-order changes")
    if set(allowed) & set(forbidden):
        raise ManifestValidationError("scope.allowed_files and scope.forbidden_paths overlap")
    if not boundaries:
        raise ManifestValidationError("scope.optimized_boundaries must not be empty")

    invariants = _closed_object(proposal["invariants"], _INVARIANT_FIELDS, "invariants")
    for field in ("token", "logits", "hidden", "routes", "route_weights", "kda", "mla"):
        if invariants[field] is not True:
            raise ManifestValidationError(f"invariants.{field} must be true")
    if invariants["arithmetic_order"] != "oracle" or invariants["quantization"] != "oracle":
        raise ManifestValidationError("arithmetic order and quantization must remain oracle")

    matrix = _closed_object(proposal["matrix"], _MATRIX_FIELDS, "matrix")
    _string_list(matrix["public_case_ids"], "matrix.public_case_ids", pattern=_CASE_ID)
    _digest(matrix["held_out_matrix_root"], "matrix.held_out_matrix_root")
    layers = matrix["layers"]
    if not isinstance(layers, (list, tuple)) or not layers:
        raise ManifestValidationError("matrix.layers must be a non-empty list")
    parsed_layers = tuple(_positive_int(layer, "matrix.layers[]", maximum=92) for layer in layers)
    if len(parsed_layers) != len(set(parsed_layers)):
        raise ManifestValidationError("matrix.layers must not contain duplicates")
    positions = matrix["positions"]
    if not isinstance(positions, (list, tuple)) or not positions:
        raise ManifestValidationError("matrix.positions must be a non-empty list")
    parsed_positions = tuple(_positive_int(position, "matrix.positions[]") for position in positions)
    if len(parsed_positions) != len(set(parsed_positions)):
        raise ManifestValidationError("matrix.positions must not contain duplicates")
    strata = _string_list(matrix["route_strata"], "matrix.route_strata")
    if not set(strata) <= _ALLOWED_ROUTE_STRATA:
        raise ManifestValidationError("matrix.route_strata contains an unknown stratum")
    _positive_int(matrix["sessions"], "matrix.sessions")
    if _STAGES.index(stage) >= _STAGES.index(Stage.ALL_92_LAYERS) and set(parsed_layers) != set(range(1, 93)):
        raise ManifestValidationError("all_92_layers and later stages require every layer")
    if _STAGES.index(stage) >= _STAGES.index(Stage.RECURRENT_16) and 16 not in parsed_positions:
        raise ManifestValidationError("recurrent_16 and later stages require position 16")
    if _STAGES.index(stage) >= _STAGES.index(Stage.RECURRENT_64) and 64 not in parsed_positions:
        raise ManifestValidationError("recurrent_64 and later stages require position 64")
    if stage in {Stage.CONFIRMATION_64_1, Stage.CONFIRMATION_64_2, Stage.CONFIRMATION_64_3} and matrix["sessions"] != 1:
        raise ManifestValidationError("each independent confirmation stage has exactly one session")

    performance = _closed_object(proposal["performance"], _PERFORMANCE_FIELDS, "performance")
    metric = performance["metric"]
    if metric not in {"isolated_wall_time", "positions_over_total_wall_time", "total_tokens_over_total_wall_time"}:
        raise ManifestValidationError("performance.metric is unknown")
    if claim_class is ClaimClass.DECODE:
        if metric != "total_tokens_over_total_wall_time":
            raise ManifestValidationError("decode claims require total_tokens_over_total_wall_time")
    elif metric == "total_tokens_over_total_wall_time":
        raise ManifestValidationError("only decode claims may use sustained token throughput")
    _positive_number(performance["minimum_speedup"], "performance.minimum_speedup")
    _positive_number(performance["p90_regression_limit_ratio"], "performance.p90_regression_limit_ratio")
    _positive_int(performance["memory_limit_bytes"], "performance.memory_limit_bytes")
    _positive_int(performance["memory_delta_limit_bytes"], "performance.memory_delta_limit_bytes")
    _parse_search_space(performance["search_space"])
    _positive_int(performance["exploration_repeats"], "performance.exploration_repeats")
    confirmations = _positive_int(performance["confirmation_sessions"], "performance.confirmation_sessions")
    if claim_class is ClaimClass.DECODE and confirmations != 3:
        raise ManifestValidationError("decode claims require exactly three confirmation sessions")

    promotion = _closed_object(proposal["promotion"], _PROMOTION_FIELDS, "promotion")
    expected = predecessor_for(stage)
    expected_value = None if expected is None else expected.value
    if promotion["required_previous_stage"] != expected_value:
        raise ManifestValidationError("promotion.required_previous_stage does not name the legal predecessor")
    _string_list(promotion["required_ablations"], "promotion.required_ablations", pattern=_IDENTIFIER,
                 nonempty=False)
    _string_list(promotion["rollback_conditions"], "promotion.rollback_conditions", nonempty=True)
    if promotion["default_off"] is not True:
        raise ManifestValidationError("promotion.default_off must be true")


def resolve_proposal(proposal: CandidateProposal | Mapping[str, Any], trusted: TrustedResolution) -> ResolvedExperimentManifest:
    """Resolve a closed proposal against trusted identities and predecessor state.

    Identity equality is intentionally strict.  A candidate cannot swap in a
    different driver, source tree, matrix, or an invented predecessor root
    merely by changing its JSON document.
    """
    if isinstance(proposal, CandidateProposal):
        # Reparse even typed input: callers cannot forge a stale root by
        # constructing a dataclass directly or mutating nested JSON before
        # resolution.
        proposal = CandidateProposal.parse(proposal.to_dict())
    else:
        proposal = CandidateProposal.parse(proposal)
    value = proposal.to_dict()
    identity = value["identity"]
    checks = {
        "baseline_id": trusted.baseline_id,
        "candidate_source_root": trusted.candidate_source_root,
        "candidate_native_root": trusted.candidate_native_root,
        "oracle_root": trusted.oracle_root,
        "matrix_root": trusted.matrix_root,
        "driver_sha256": trusted.driver_sha256,
        "launch_policy_root": trusted.launch_policy_root,
        "trust_level": trusted.trust_level.value,
    }
    for field, expected in checks.items():
        if identity[field] != expected:
            raise ManifestValidationError(f"untrusted identity.{field} does not match trusted resolution")
    if tuple(value["matrix"]["public_case_ids"]) != trusted.public_case_ids:
        raise ManifestValidationError("proposal public cases do not match the sealed trusted matrix selection")
    if value["matrix"]["held_out_matrix_root"] != trusted.held_out_matrix_root:
        raise ManifestValidationError("proposal held-out matrix root does not match trusted resolution")
    stage = Stage(identity["stage"])
    if identity["predecessor_evidence_root"] != trusted.predecessor_evidence_root:
        raise PromotionTransitionError("proposal predecessor root does not match the trusted stage tip")
    if stage is Stage.MANIFEST_AUDIT:
        if trusted.predecessor_evidence_root is not None:
            raise PromotionTransitionError("manifest audit cannot have predecessor evidence")
    elif trusted.predecessor_evidence_root is None:
        raise PromotionTransitionError("non-audit stage requires a trusted predecessor evidence root")

    # The resolved manifest carries trusted material only, plus a hash of the
    # original proposal for auditability.  It contains no filesystem path or
    # candidate-supplied timing/evidence result.
    value["proposal_root"] = proposal.proposal_root
    resolved = json.loads(_canonical(value))
    return ResolvedExperimentManifest(value=_freeze_json(resolved), manifest_root=_root(resolved),
                                      _trusted_token=_RESOLUTION_TOKEN)


@dataclass(frozen=True)
class StageAttempt:
    stage: Stage
    status: StageStatus
    manifest_root: str
    evidence_root: str | None


class PromotionStateMachine:
    """In-memory trusted state for one candidate's non-skippable promotion path."""

    def __init__(self, *, experiment_id: str, claim_class: ClaimClass,
                 evidence_verifier=None) -> None:
        _string(experiment_id, "experiment_id", pattern=_IDENTIFIER)
        if not isinstance(claim_class, ClaimClass):
            raise ManifestValidationError("claim_class must be a ClaimClass")
        self.experiment_id = experiment_id
        self.claim_class = claim_class
        self._evidence_verifier = evidence_verifier
        self._campaign_identity: tuple[str, str, str, str, str] | None = None
        self._attempts: list[StageAttempt] = []
        self._terminal: StageStatus | None = None

    @property
    def attempts(self) -> tuple[StageAttempt, ...]:
        return tuple(self._attempts)

    @property
    def status(self) -> StageStatus:
        if self._terminal is not None:
            return self._terminal
        if self._attempts and self._attempts[-1].status is StageStatus.RUNNING:
            return StageStatus.RUNNING
        return StageStatus.PENDING

    @property
    def evidence_tip(self) -> str | None:
        for attempt in reversed(self._attempts):
            if attempt.status is StageStatus.PASS:
                return attempt.evidence_root
        return None

    def next_stage(self) -> Stage | None:
        if self._terminal is not None:
            return None
        if not self._attempts:
            return Stage.MANIFEST_AUDIT
        last = self._attempts[-1]
        if last.status is StageStatus.RUNNING:
            return last.stage
        if last.status is not StageStatus.PASS:
            return None
        if last.stage is max_stage_for(self.claim_class):
            return None
        return _STAGES[_STAGES.index(last.stage) + 1]

    def begin(self, manifest: ResolvedExperimentManifest) -> None:
        """Mark the one legal next stage RUNNING after all graph checks."""
        if not isinstance(manifest, ResolvedExperimentManifest):
            raise PromotionTransitionError("only a resolved manifest may begin a stage")
        if self._terminal is not None:
            raise PromotionTransitionError("terminal candidates cannot begin another stage")
        if manifest.experiment_id != self.experiment_id or manifest.claim_class is not self.claim_class:
            raise PromotionTransitionError("manifest belongs to a different candidate or claim class")
        expected = self.next_stage()
        if manifest.stage is not expected:
            raise PromotionTransitionError(
                f"illegal stage {manifest.stage.value}; expected {expected.value if expected else 'none'}"
            )
        if manifest.predecessor_evidence_root != self.evidence_tip:
            raise PromotionTransitionError("manifest predecessor root does not match promotion evidence tip")
        identity = manifest.value["identity"]
        campaign = (identity["candidate_source_root"], identity["candidate_native_root"],
                    identity["oracle_root"], identity["matrix_root"], identity["trust_level"])
        if self._campaign_identity is None:
            self._campaign_identity = campaign
        elif campaign != self._campaign_identity:
            raise PromotionTransitionError("campaign identity changed between stages")
        self._attempts.append(StageAttempt(
            stage=manifest.stage, status=StageStatus.RUNNING,
            manifest_root=manifest.manifest_root, evidence_root=None,
        ))

    def finish(self, manifest: ResolvedExperimentManifest, *, status: StageStatus,
               record) -> StageStatus:
        """Finish the active stage; failure is permanent negative evidence.

        The evidence root is created by a trusted verifier outside this module.
        ``PASS`` advances the graph, while every negative terminal result
        rejects the candidate and remains retained in :attr:`attempts`.
        """
        if status not in {StageStatus.PASS, StageStatus.FAIL, StageStatus.INCOMPLETE, StageStatus.UNMEASURED}:
            raise PromotionTransitionError("stage finish requires PASS, FAIL, INCOMPLETE, or UNMEASURED")
        from .evidence import EvidenceError, EvidenceRecord, GateVerdict
        if not isinstance(record, EvidenceRecord):
            raise PromotionTransitionError("finish requires a trusted EvidenceRecord")
        try:
            record.verify_signature(self._evidence_verifier)
        except EvidenceError as exc:
            raise PromotionTransitionError(str(exc)) from exc
        if record.stage != manifest.stage.value or record.experiment_id != self.experiment_id:
            raise PromotionTransitionError("evidence record does not match active candidate stage")
        identity = manifest.value["identity"]
        if any((record.manifest_root != manifest.manifest_root,
                record.candidate_root != identity["candidate_source_root"],
                record.oracle_root != identity["oracle_root"],
                record.matrix_root != identity["matrix_root"],
                record.predecessor_root != self.evidence_tip)):
            raise PromotionTransitionError("evidence record identity or predecessor does not match campaign")
        expected_verdict = GateVerdict.PASS if status is StageStatus.PASS else GateVerdict(status.value)
        if record.verdict is not expected_verdict:
            raise PromotionTransitionError("evidence verdict does not match requested stage status")
        if not self._attempts or self._attempts[-1].status is not StageStatus.RUNNING:
            raise PromotionTransitionError("no running stage to finish")
        running = self._attempts[-1]
        if running.stage is not manifest.stage or running.manifest_root != manifest.manifest_root:
            raise PromotionTransitionError("finish manifest is not the active stage manifest")
        self._attempts[-1] = StageAttempt(
            stage=running.stage, status=status, manifest_root=running.manifest_root,
            evidence_root=record.record_root,
        )
        if status is not StageStatus.PASS:
            self._terminal = StageStatus.REJECTED
            return self._terminal

        if running.stage is max_stage_for(self.claim_class):
            if self.claim_class is ClaimClass.DECODE:
                if manifest.trust_level is not TrustLevel.PROMOTION_ISOLATED:
                    self._terminal = StageStatus.RETAINED_DIAGNOSTIC
                else:
                    self._terminal = StageStatus.PROMOTABLE
            else:
                self._terminal = StageStatus.RETAINED_DIAGNOSTIC
        return self.status


__all__ = [
    "CandidateProposal", "ClaimClass", "ManifestValidationError", "PromotionStateMachine",
    "PromotionTransitionError", "ResolvedExperimentManifest", "SCHEMA_VERSION", "Stage",
    "StageAttempt", "StageStatus", "TrustedResolution", "TrustLevel", "max_stage_for",
    "predecessor_for", "resolve_proposal",
]
