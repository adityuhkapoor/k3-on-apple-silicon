"""Model-free contract tests for closed manifests and promotion transitions."""

from __future__ import annotations

from copy import deepcopy

import pytest

from k3_probe.lab.manifest import (
    CandidateProposal,
    ClaimClass,
    ManifestValidationError,
    PromotionStateMachine,
    PromotionTransitionError,
    Stage,
    StageStatus,
    TrustedResolution,
    TrustLevel,
    resolve_proposal,
)
from k3_probe.lab.evidence import EvidenceRecord, GateVerdict, hmac_signer, hmac_verifier


def _digest(number: int) -> str:
    return f"{number:064x}"


def _proposal(
    *,
    stage: Stage = Stage.MANIFEST_AUDIT,
    claim_class: ClaimClass = ClaimClass.DECODE,
    predecessor: str | None = None,
    trust_level: TrustLevel = TrustLevel.PROMOTION_ISOLATED,
) -> dict:
    layers = [1, 2]
    positions = [1]
    if stage in {Stage.ALL_92_LAYERS, Stage.RECURRENT_16, Stage.RECURRENT_64,
                 Stage.CONFIRMATION_64_1, Stage.CONFIRMATION_64_2,
                 Stage.CONFIRMATION_64_3, Stage.DEFAULT_OFF_INTEGRATION}:
        layers = list(range(1, 93))
    if stage in {Stage.RECURRENT_16, Stage.RECURRENT_64, Stage.CONFIRMATION_64_1,
                 Stage.CONFIRMATION_64_2, Stage.CONFIRMATION_64_3,
                 Stage.DEFAULT_OFF_INTEGRATION}:
        positions = [1, 16]
    if stage in {Stage.RECURRENT_64, Stage.CONFIRMATION_64_1, Stage.CONFIRMATION_64_2,
                 Stage.CONFIRMATION_64_3, Stage.DEFAULT_OFF_INTEGRATION}:
        positions = [1, 16, 64]
    return {
        "schema_version": 1,
        "identity": {
            "experiment_id": "candidate-a", "family_id": "expert_ingestion", "version": 1,
            "hypothesis": "A direct expert bank decreases reads while preserving exact output.",
            "baseline_id": "oracle-v1", "candidate_source_root": _digest(1),
            "candidate_native_root": _digest(2), "oracle_root": _digest(3),
            "matrix_root": _digest(4), "driver_sha256": _digest(5),
            "launch_policy_root": _digest(6), "stage": stage.value,
            "predecessor_evidence_root": predecessor, "trust_level": trust_level.value,
            "claim_class": claim_class.value,
        },
        "scope": {
            "surface": "runtime" if claim_class in {
                ClaimClass.DECODE, ClaimClass.PERFECT_DRAFT_UPPER_BOUND,
                ClaimClass.SPECULATIVE_UPPER_BOUND,
            } else claim_class.value,
            "optimized_boundaries": ["expert_read"], "allowed_files": ["candidate/driver.py"],
            "forbidden_paths": ["reference_fallback", "quantization_change", "order_change"],
        },
        "invariants": {
            "token": True, "logits": True, "hidden": True, "routes": True,
            "route_weights": True, "kda": True, "mla": True,
            "arithmetic_order": "oracle", "quantization": "oracle",
        },
        "matrix": {
            "public_case_ids": ["case-1"], "held_out_matrix_root": _digest(7), "layers": layers,
            "positions": positions, "route_strata": ["common", "cold"], "sessions": 1,
        },
        "performance": {
            "metric": "total_tokens_over_total_wall_time" if claim_class is ClaimClass.DECODE else "isolated_wall_time",
            "minimum_speedup": 1.1, "p90_regression_limit_ratio": 1.02,
            "memory_limit_bytes": 1, "memory_delta_limit_bytes": 1,
            "search_space": "not_applicable", "exploration_repeats": 1,
            "confirmation_sessions": 3 if claim_class is ClaimClass.DECODE else 1,
        },
        "promotion": {
            "required_previous_stage": None if stage is Stage.MANIFEST_AUDIT else {
                Stage.ISOLATED_REAL_CASE: "manifest_audit", Stage.CAPTURED_REPLAY: "isolated_real_case",
                Stage.FULL_LAYER: "captured_replay", Stage.ALL_92_LAYERS: "full_layer",
                Stage.RECURRENT_16: "all_92_layers", Stage.RECURRENT_64: "recurrent_16",
                Stage.CONFIRMATION_64_1: "recurrent_64", Stage.CONFIRMATION_64_2: "confirmation_64_1",
                Stage.CONFIRMATION_64_3: "confirmation_64_2",
                Stage.DEFAULT_OFF_INTEGRATION: "confirmation_64_3",
            }[stage],
            "required_ablations": [], "rollback_conditions": ["any exactness mismatch"], "default_off": True,
        },
    }


def _trusted(*, predecessor: str | None = None,
             trust_level: TrustLevel = TrustLevel.PROMOTION_ISOLATED) -> TrustedResolution:
    return TrustedResolution(
        baseline_id="oracle-v1", candidate_source_root=_digest(1), candidate_native_root=_digest(2),
        oracle_root=_digest(3), matrix_root=_digest(4), driver_sha256=_digest(5),
        launch_policy_root=_digest(6), held_out_matrix_root=_digest(7), public_case_ids=("case-1",),
        trust_level=trust_level, predecessor_evidence_root=predecessor,
    )


def _resolve(stage: Stage, *, predecessor: str | None = None,
             claim_class: ClaimClass = ClaimClass.DECODE,
             trust_level: TrustLevel = TrustLevel.PROMOTION_ISOLATED):
    return resolve_proposal(
        _proposal(stage=stage, predecessor=predecessor, claim_class=claim_class, trust_level=trust_level),
        _trusted(predecessor=predecessor, trust_level=trust_level),
    )


def _finish(machine, manifest, *, status=StageStatus.PASS):
    record = EvidenceRecord.create(
        experiment_id=manifest.experiment_id, stage=manifest.stage.value,
        verdict=GateVerdict.PASS if status is StageStatus.PASS else GateVerdict.FAIL,
        predecessor_root=machine.evidence_tip,
        manifest_root=manifest.manifest_root,
        matrix_root=manifest.value["identity"]["matrix_root"],
        oracle_root=manifest.value["identity"]["oracle_root"],
        candidate_root=manifest.value["identity"]["candidate_source_root"],
        trusted_raw_event_root=_digest(90), signer=hmac_signer("test", b"secret"),
    )
    return machine.finish(manifest, status=status, record=record)


def test_parse_and_resolution_are_closed_and_content_addressed():
    proposal = CandidateProposal.parse(_proposal())
    resolved = resolve_proposal(proposal, _trusted())
    assert resolved.value["proposal_root"] == proposal.proposal_root
    assert len(resolved.manifest_root) == 64
    assert resolved.to_dict()["identity"]["oracle_root"] == _digest(3)


@pytest.mark.parametrize("path", [
    ("extra",), ("identity", "extra"), ("scope", "extra"), ("matrix", "extra"),
    ("performance", "extra"), ("promotion", "extra"),
])
def test_unknown_fields_fail_closed(path):
    value = _proposal()
    target = value
    for item in path[:-1]:
        target = target[item]
    target[path[-1]] = "not allowed"
    with pytest.raises(ManifestValidationError, match="invalid fields"):
        CandidateProposal.parse(value)


def test_candidate_cannot_change_trusted_identity_or_matrix():
    value = _proposal()
    value["identity"]["driver_sha256"] = _digest(99)
    with pytest.raises(ManifestValidationError, match="trusted resolution"):
        resolve_proposal(value, _trusted())
    value = _proposal()
    value["matrix"]["public_case_ids"] = ["candidate-picked"]
    with pytest.raises(ManifestValidationError, match="public cases"):
        resolve_proposal(value, _trusted())


def test_stage_cannot_skip_or_invent_predecessor():
    value = _proposal(stage=Stage.CAPTURED_REPLAY, predecessor=_digest(8))
    value["promotion"]["required_previous_stage"] = "manifest_audit"
    with pytest.raises(ManifestValidationError, match="legal predecessor"):
        CandidateProposal.parse(value)
    value = _proposal(stage=Stage.ISOLATED_REAL_CASE, predecessor=_digest(8))
    with pytest.raises(PromotionTransitionError, match="trusted stage tip"):
        resolve_proposal(value, _trusted(predecessor=_digest(9)))


def test_nondecode_claim_cannot_make_sustained_claim_or_reach_decode_stages():
    value = _proposal(claim_class=ClaimClass.OPERATOR)
    value["performance"]["metric"] = "total_tokens_over_total_wall_time"
    with pytest.raises(ManifestValidationError, match="only decode"):
        CandidateProposal.parse(value)
    value = _proposal(stage=Stage.ALL_92_LAYERS, claim_class=ClaimClass.OPERATOR, predecessor=_digest(8))
    with pytest.raises(ManifestValidationError, match="exceeds"):
        CandidateProposal.parse(value)


def test_decode_requires_all_layers_recurrent_positions_and_three_confirmations():
    value = _proposal(stage=Stage.RECURRENT_64, predecessor=_digest(8))
    value["matrix"]["layers"] = [1]
    with pytest.raises(ManifestValidationError, match="every layer"):
        CandidateProposal.parse(value)
    value = _proposal(stage=Stage.RECURRENT_64, predecessor=_digest(8))
    value["matrix"]["positions"] = [16]
    with pytest.raises(ManifestValidationError, match="position 64"):
        CandidateProposal.parse(value)
    value = _proposal()
    value["performance"]["confirmation_sessions"] = 2
    with pytest.raises(ManifestValidationError, match="exactly three"):
        CandidateProposal.parse(value)


def test_required_invariants_and_forbidden_paths_cannot_be_relaxed():
    value = _proposal()
    value["invariants"]["logits"] = False
    with pytest.raises(ManifestValidationError, match="logits"):
        CandidateProposal.parse(value)
    value = _proposal()
    value["scope"]["forbidden_paths"].remove("reference_fallback")
    with pytest.raises(ManifestValidationError, match="must forbid"):
        CandidateProposal.parse(value)


def test_promotion_path_is_non_skippable_and_rejections_are_terminal():
    machine = PromotionStateMachine(experiment_id="candidate-a", claim_class=ClaimClass.DECODE,
                                    evidence_verifier=hmac_verifier({"test": b"secret"}))
    audit = _resolve(Stage.MANIFEST_AUDIT)
    machine.begin(audit)
    audit_root = _digest(10)
    audit_result = _finish(machine, audit)
    audit_root = machine.evidence_tip
    assert audit_result is StageStatus.PENDING
    skipped = _resolve(Stage.CAPTURED_REPLAY, predecessor=_digest(8))
    with pytest.raises(PromotionTransitionError, match="expected isolated_real_case"):
        machine.begin(skipped)
    isolated = _resolve(Stage.ISOLATED_REAL_CASE, predecessor=audit_root)
    machine.begin(isolated)
    assert _finish(machine, isolated, status=StageStatus.FAIL) is StageStatus.REJECTED
    assert machine.attempts[-1].status is StageStatus.FAIL
    with pytest.raises(PromotionTransitionError, match="terminal"):
        machine.begin(isolated)


def test_decode_becomes_promotable_only_after_all_stages_and_isolation():
    machine = PromotionStateMachine(experiment_id="candidate-a", claim_class=ClaimClass.DECODE,
                                    evidence_verifier=hmac_verifier({"test": b"secret"}))
    predecessor = None
    for stage in Stage:
        manifest = _resolve(stage, predecessor=predecessor)
        machine.begin(manifest)
        resulting = _finish(machine, manifest)
        predecessor = machine.evidence_tip
    assert resulting is StageStatus.PROMOTABLE
    assert len(machine.attempts) == len(Stage)


def test_same_host_decode_finishes_as_diagnostic_not_promotable():
    machine = PromotionStateMachine(experiment_id="candidate-a", claim_class=ClaimClass.DECODE,
                                    evidence_verifier=hmac_verifier({"test": b"secret"}))
    predecessor = None
    for stage in Stage:
        manifest = _resolve(stage, predecessor=predecessor, trust_level=TrustLevel.DIAGNOSTIC_SAME_HOST)
        machine.begin(manifest)
        resulting = _finish(machine, manifest)
        predecessor = machine.evidence_tip
    assert resulting is StageStatus.RETAINED_DIAGNOSTIC


def test_operator_finishes_retained_diagnostic_at_its_maximum_stage():
    machine = PromotionStateMachine(experiment_id="candidate-a", claim_class=ClaimClass.OPERATOR,
                                    evidence_verifier=hmac_verifier({"test": b"secret"}))
    predecessor = None
    for stage in (Stage.MANIFEST_AUDIT, Stage.ISOLATED_REAL_CASE, Stage.CAPTURED_REPLAY, Stage.FULL_LAYER):
        manifest = _resolve(stage, predecessor=predecessor, claim_class=ClaimClass.OPERATOR)
        machine.begin(manifest)
        resulting = _finish(machine, manifest)
        predecessor = machine.evidence_tip
    assert resulting is StageStatus.RETAINED_DIAGNOSTIC


def test_direct_resolved_manifest_and_stale_proposal_are_rejected():
    with pytest.raises(ManifestValidationError):
        from k3_probe.lab.manifest import ResolvedExperimentManifest
        ResolvedExperimentManifest(value={}, manifest_root=_digest(1))
    parsed = CandidateProposal.parse(_proposal())
    with pytest.raises(ManifestValidationError):
        CandidateProposal(value=parsed.value, proposal_root=_digest(99))


def test_forged_evidence_root_cannot_advance_state_machine():
    machine = PromotionStateMachine(experiment_id="candidate-a", claim_class=ClaimClass.DECODE,
                                    evidence_verifier=hmac_verifier({"test": b"secret"}))
    manifest = _resolve(Stage.MANIFEST_AUDIT)
    machine.begin(manifest)
    with pytest.raises(PromotionTransitionError):
        machine.finish(manifest, status=StageStatus.PASS, record="0" * 64)
