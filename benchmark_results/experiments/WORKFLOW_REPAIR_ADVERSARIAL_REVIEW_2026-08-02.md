# Adversarial review of the Fable workflow report

The completed Fable report was checked against the implementation and current
artifacts before repair work began.

## Accepted findings

- **Confirmed:** `bench_coordinator.py` and `persistent_controller.py` passed a
  literal `{"verified": true, "coordinator": true}` into claim validation.
- **Confirmed:** the coordinator's repository fingerprint did not hash
  untracked-file contents, so edits to untracked trust code were invisible.
- **Confirmed:** progress was latest-state-only; reusing a progress path could
  erase earlier failure states.
- **Confirmed:** `system_snapshot()` reported memory pressure as the literal
  `unknown`.
- **Confirmed:** the operational coordinator path did not invoke the lab
  promotion state machine or golden verifier.
- **Confirmed:** the most recent route-reuse result was exact but slower and was
  correctly rejected as a screening result, not promoted.

## Bounded corrections to the report

- These repairs improve evidence integrity; they do not themselves increase
  tokens/second.
- Coordinator PID/run-ID matching is an invocation-boundary attestation, not a
  cryptographic proof against a malicious child. Signed evidence and true
  process isolation remain later requirements.
- Moving to coordinator-owned token timing requires a wire-level token-boundary
  protocol; a whole-child timer is not equivalent and is not being represented
  as such here.
- The report's checkpoint was marked complete while retaining an earlier
  timestamp and stale `next_action`; this is itself a resumability defect.

## Decision

Implement the small, testable repairs in `WORKFLOW_REPAIR_SPEC.md` first. Do not
run another expensive model experiment until the focused tests and one negative
attestation test pass.
