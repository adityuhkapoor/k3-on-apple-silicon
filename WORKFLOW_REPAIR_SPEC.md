# K3 workflow repair contract

Status: implementation contract derived from the adversarial Fable review in
`benchmark_results/experiments/FABLE_WORKFLOW_REVIEW_2026-08-02.md`.

This contract repairs the evidence path before another autonomous hardware
experiment is allowed to influence promotion. It does not change model
arithmetic, production defaults, or the sustained-throughput target.

## Canonical objective

A candidate is successful only when one resolved candidate manifest produces
both arithmetic-mean and median sustained autoregressive throughput of at least
1.0 token/second across three independent 64-token sessions and one continuous
session of at least 512 tokens. Throughput is committed tokens divided by
coordinator-owned end-to-end wall time. Prefill, batching, teacher forcing,
perfect-draft verification, hot-token diagnostics, and selected-prefix timing
are diagnostic only.

Every promoted artifact must also prove exact token IDs, logits, final hidden
states, ordered routes and weights, KDA roots, MLA roots, quantization and
arithmetic order, no fallback, bounded memory, zero swap/page-out growth, and
fresh process/lock identity. The coordinator must independently attest the
child/lock identity; candidate-authored booleans are insufficient.

## Required workflow repairs

1. `repository_identity()` hashes the bytes of tracked and untracked source
   files, not merely paths and tracked diffs. A child changing an untracked
   trust module must be detected.
2. Every run has a coordinator-owned immutable `run_id`. Performance-claim
   sessions must identify the coordinator child PID and that run ID. The
   coordinator derives the trust attestation and rejects mismatches.
3. Progress has both an atomically replaced latest-state document and an
   append-only JSONL history. Retrying with the same path cannot erase prior
   failures.
4. macOS memory pressure is queried when available and is recorded; `unknown`
   is not treated as healthy for a promotion claim. Warm-server preflight can
   probe `ping` and `stats` and records the response identity.
5. The final promotion path consumes the coordinator-produced validation and
   attestation; it must not hardcode `trusted_evidence=True`.

## Fail-closed rules

- Missing coordinator attestation, mismatched child PID, mismatched run ID, or
  unknown memory pressure rejects promotion.
- A timing claim remains provisional until its token-boundary timestamps are
  emitted through the coordinator-owned protocol. Candidate self-reported
  durations may be retained for diagnostics but cannot alone prove success.
- A driver decision such as `promote` or `reject` is data, never a gate.
- A preliminary screen that omits KDA/MLA roots cannot advance past screening.

## Verification ladder

Model-free tests must pass first. Then use one resident process and the existing
coordinator for: captured replay, full layer, all 92 layers, 16 recurrent
tokens, 64 recurrent tokens, and three clean 64-token sessions. No candidate
becomes production-default-on as part of this repair.
