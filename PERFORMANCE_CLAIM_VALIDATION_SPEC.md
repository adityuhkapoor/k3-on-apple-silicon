# Performance claim semantic validator

Status: normative implementation contract.

## Purpose

Correct arithmetic is not enough to justify a performance headline. This validator
must prove that the benchmark workload matches the claim being made. A repeated,
page-cache-hot BOS token may be a valid diagnostic, but it must never be promoted as
sustained autoregressive throughput.

The validator is deterministic, pure Python, and independent of MLX/model weights.
Agents may propose claims; only this validator may mark them headline-eligible or
promotion-eligible.

The semantic envelope is not a self-attestation form. Headline eligibility requires
coordinator-produced raw session evidence. Convenience booleans may be included for
display, but the validator must derive and cross-check them from the raw records.

## Scope

Implement:

```text
k3_probe/performance_claims.py
k3_probe/tests/test_performance_claims.py
```

Optionally add a small CLI in the same module:

```text
python -m k3_probe.performance_claims artifact.json
```

Do not modify model execution, benchmark timing, canonical state, or existing evidence
artifacts. Do not run inference.

## Claim classes

Exactly one `claim_type` is required:

- `sustained_decode`: real consecutive autoregressive generation.
- `hot_single_token_diagnostic`: repeated/reset token best-case diagnostic.
- `prefill`: processing known prompt tokens or teacher-forced positions.
- `speculative_upper_bound`: target verification using perfect/provided drafts.
- `operator_microbenchmark`: isolated layer/operator/kernel measurement.

Unknown types fail closed.

Only `sustained_decode` may populate a general generation `tok/s` headline. Other
classes remain reportable under their explicit labels, with
`headline_eligible=false` and `promotion_eligible=false` for decode promotion.

## Input schema

The validator accepts a mapping with this semantic envelope:

```json
{
  "claim_type": "sustained_decode",
  "workload": {
    "autoregressive": true,
    "teacher_forced": false,
    "known_future_tokens": false,
    "state_continuous": true,
    "reset_between_tokens": false,
    "full_depth": true,
    "consecutive_tokens_per_session": 64,
    "independent_sessions": 3,
    "same_input_token_repeated": false
  },
  "correctness": {
    "exact": true,
    "token_chain": true,
    "logits": true,
    "routes": true,
    "kda_state": true,
    "mla_state": true,
    "fallback_used": false
  },
  "environment": {
    "exclusive_benchmark_lock": true,
    "contaminated": false,
    "competing_model_processes": 0,
    "swap_growth_bytes": 0,
    "source_fingerprint": "non-empty",
    "checkpoint_fingerprint": "non-empty"
  },
  "observability": {
    "per_token_latency_ms": [[1.0]],
    "token_chains": [[1, 2]],
    "expert_working_set_reported": true,
    "cache_state_reported": true
  },
  "sessions": [
    {
      "session_id": "unique",
      "session_fingerprint": "unique non-empty digest",
      "attempt_index": 0,
      "accepted": true,
      "start_monotonic_ns": 1,
      "end_monotonic_ns": 2,
      "wall_time_ms": 1.0,
      "process_id": 123,
      "lock_run_id": "coordinator-owned",
      "token_ids_in": [1],
      "token_ids_out": [2],
      "reset_events": [],
      "state_transition_digests": ["digest"],
      "exact_comparison_digests": ["digest"],
      "expert_working_set": {"unique_experts": 1},
      "cache_state": {"kind": "measured"},
      "environment_before": {"competing_model_processes": 0},
      "environment_after": {"competing_model_processes": 0}
    }
  ],
  "attempt_ledger": [{"attempt_index": 0, "session_id": "unique", "status": "accepted"}],
  "metrics": {
    "aggregate_method": "total_tokens_over_total_wall_time",
    "tokens_per_second": 0.28
  }
}
```

Validation must never use truthiness for booleans (`1`, `"true"`, and non-empty lists
are invalid). Integers must reject booleans. Numeric values must be finite and
nonnegative where applicable.

## Sustained-decode gate

`sustained_decode` is headline- and promotion-eligible only when all are true:

1. `autoregressive=true`.
2. `teacher_forced=false` and `known_future_tokens=false`.
3. `state_continuous=true` and `reset_between_tokens=false`.
4. `same_input_token_repeated=false`.
5. `full_depth=true`.
6. At least 16 consecutive generated tokens per session; 64 or more is recommended
   but not required by the minimal gate.
7. At least three independent sessions.
8. Exact token chain, logits, routes, KDA state, and MLA state checks all pass.
9. `fallback_used=false`.
10. The exclusive benchmark lock was held, contamination is false, no competing model
    processes existed, and swap did not grow during accepted sessions.
11. Source and checkpoint fingerprints are non-empty.
12. Per-token latency and token-chain data are present for every declared session and
    their lengths agree with the declared token count. Values must be finite and
    positive; token IDs must be nonnegative integers.
13. Expert-working-set and cache-state observability are reported.
14. Throughput uses `total_tokens_over_total_wall_time`. Recompute throughput from raw
    monotonic session wall times—not selected per-token timers—and reject a supplied
    value outside a strict floating tolerance. Per-token samples must reconcile with the
    declared wall time and may not exceed it.
15. Exactly one raw coordinator-produced session record exists for each declared
    independent session. Session IDs and fingerprints are mandatory and unique. Process,
    lock, timing, token input/output, reset-event, state-transition, exact-comparison,
    expert-working-set, cache-state, and pre/post environment evidence are mandatory.
16. Every attempted session appears in a complete ordered attempt ledger. Selection of
    only the fastest attempts is forbidden; rejected attempts remain visible with a
    reason. The acceptance policy must be declared before timing and applied mechanically.
17. Autoregressive continuity is derived: each output token becomes the next input token,
    no reset event occurs, and one state-transition record exists per token. Identical
    repeated-token fixtures cannot pass merely by asserting a boolean.
18. The schema is versioned and closed for promotion. Sustained decode rejects
    teacher-forcing, supplied/perfect-draft, operator-only, reset, and diagnostic fields.

The validator must not accept median-of-reciprocals, fastest-session selection, or a
median hot-token rate as the sustained headline.

## Other claim gates

### Hot single-token diagnostic

Accept as correctly classified when tokens per session equal one or the workload resets
or repeats the same input. It is always decode-headline-ineligible. A document claiming
`sustained_decode` with any of those properties is rejected, not automatically relabeled.

### Prefill

Requires `teacher_forced=true` or `known_future_tokens=true`, at least two exact compared
implementations/runs, and an explicit prefill metric such as prompt tokens/second or
time-to-first-token contribution. It is never generation-throughput-eligible.

### Speculative upper bound

Requires an explicit supplied/perfect-draft declaration and exact target verification.
It is never production-decode-eligible unless a separate `sustained_decode` artifact
measures the integrated real drafter and acceptance/rollback loop.

### Operator microbenchmark

Requires the operator identity, captured-real-input flag, reference comparison, and
fallback check. It can recommend elevation to a full-model A/B but cannot promote a
production generation claim.

## Output

Return an immutable result or plain serializable mapping containing:

```json
{
  "valid": true,
  "claim_type": "sustained_decode",
  "headline_eligible": true,
  "promotion_eligible": true,
  "classification": "accepted_sustained_decode",
  "recomputed_tokens_per_second": 0.28,
  "errors": [],
  "warnings": []
}
```

Errors are stable machine-readable codes plus human explanations. Collect all independent
errors in one pass; do not stop at the first missing field. Warnings may note 16–63-token
sessions, but warnings cannot override a failed hard gate.

The CLI exits `0` only when the requested gate passes. Default CLI behavior requires
`valid=true`; `--require-headline` and `--require-promotion` additionally require the
corresponding eligibility flag. Rejected or malformed claims exit nonzero.

All aggregate duration and throughput calculations must remain finite and strictly
positive. Reject overflow, underflow-to-zero, NaN, infinity, and very large integers that
cannot be safely converted. Use an overflow-safe mean/rate calculation.

## Required adversarial tests

At minimum:

1. A complete valid sustained-decode document passes.
2. Repeated BOS resets at 1.48 tok/s fail sustained classification.
3. N=1, N=2, N=4 autoregressive runs fail the 16-token floor.
4. Prefill and perfect-drafter artifacts cannot become decode headlines.
5. Missing/false exactness fields fail closed.
6. A fallback path fails promotion.
7. Missing lock, competing process, contamination, or swap growth fails promotion.
8. One good session plus two duplicated references does not satisfy three independent
   sessions when session IDs/fingerprints are provided.
9. Raw sample/session length mismatches fail.
10. NaN, infinity, zero/negative latency, boolean-as-integer, string booleans, and
    negative token IDs fail.
11. A falsified supplied tok/s value fails recomputation.
12. Median-of-per-token rates is rejected as the aggregate method.
13. Unknown claim type fails closed.
14. Validation does not mutate the input.
15. Existing isolated candidate `promotion_decision` behavior remains backward
    compatible unless it is explicitly given a semantic claim document; no unrelated
    suite regression is allowed.
16. Missing session identities, three duplicated sessions with fake unique IDs,
    contradictory speculative/prefill/operator fields, missing reset/state evidence, and
    incomplete attempt ledgers fail sustained promotion.
17. Session wall time disagreement, omitted attempts, fastest-run selection, aggregate
    overflow, zero recomputed throughput, and malformed non-decode metrics fail.
18. The CLI exits nonzero for invalid, headline-ineligible, and promotion-ineligible
    documents when the respective gate is requested.

## Integration rule

New benchmark reports intended for `CURRENT_STATE`, README headlines, release posts, or
production promotion must include this envelope and pass the validator. Legacy artifacts
remain historical and are not silently reclassified. Any result lacking semantic
validation may be described only as diagnostic evidence.

The validator must expose an explicit integration helper for promotion/report writers.
Existing isolated operator promotion remains backward compatible, but any result carrying
a semantic performance claim must be rejected unless semantic validation passes. Actual
README/CURRENT_STATE publication enforcement belongs to the benchmark coordinator; this
module must not pretend self-authored JSON is cryptographically trusted. Until coordinator
attestation exists, output must include `trusted_evidence=false` and promotion eligibility
must remain false unless a caller supplies a verifier-approved trusted-evidence callback or
attestation result.
