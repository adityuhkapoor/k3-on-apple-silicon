# Sustained 1+ tok/s re-derivation contract

Status: normative objective contract. Workflow enforcement details are in
`WORKFLOW_REPAIR_SPEC.md`; this contract targets the measured gap
between the current 64-token production median of roughly 0.282 tok/s and the
required sustained median and average of at least 1.0 tok/s.

## Goal and non-goals

The claim is valid only for genuine consecutive autoregressive decoding through
all 92 layers, with exactly one resident target-model process and, when
speculation is tested, exactly one separately sealed drafter process; no
duplicate target workers are allowed. There is no teacher forcing, no repeated BOS,
no perfect draft, and no quality relaxation. Protected observables are token
IDs, logits, final hidden states, ordered routes and route weights, KDA state,
MLA state, arithmetic order, quantization identity, fallback status, memory,
swap, and process isolation.

Hot single-token measurements, prefill, batch throughput, perfect-draft upper
bounds, or a speculative verifier without a measured drafter are diagnostic
only and cannot satisfy this goal.

## Baseline to pin before each experiment

Use the default-on production path for the primary claim, not the default-off
candidate. The canonical production reference is the fresh four-step record
in `benchmark_results/warm_sequence_optimized_final_2026-07-28.json` and the
canonical sustained reference is the fresh 64-token record in
`benchmark_results/direct_grouped_sequence64_fresh_2026-07-30.json`; the
resolved manifest must pin exactly one artifact, source/native fingerprint,
checkpoint root, token prefix, cache policy, and resident-memory policy before
the run. The 0.1665 tok/s historical headline and the 0.2798 tok/s direct-
grouped default-off result must never be mixed in one comparator.
Each A/B session must generate the same number of tokens and report total
tokens divided by total trusted wall time, plus median per-token latency and
arithmetic mean per-token latency.

The sustained result is `committed_target_tokens / end_to_end_wall_seconds`.
That wall interval includes draft inference, proposal construction, route
selection, expert reads, all synchronization, verification, rollback, output
selection, and completion. It begins after the predeclared readiness point and
ends only after the final committed token. No verifier-only or accepted-prefix
subinterval may be reported as throughput.

## Candidate family under test

The first decisive candidate is a verifier-controlled multi-position execution
engine, tested in two nested forms:

1. **Exact layer-major bank:** for a supplied sequence of already-known token
   IDs, load each unique expert once per layer into a projection-major bank and
   evaluate the positions without `mx.stack`, generic gathers, scratch-to-final
   copies, or duplicate expert reads.
2. **Real-draft decode:** connect the exact engine to a same-vocabulary draft
   model. The draft proposes a bounded prefix; K3 verifies it and commits only
   the exact accepted prefix with transactional KDA/MLA rollback.

The first form is an upper-bound diagnostic and must exceed 1 tok/s before the
second form receives hardware time. A candidate that is exact but below the
threshold is retained as evidence and rejected for production promotion.

## Required decisive experiments

### A. Reproduce the baseline

Three interleaved clean baseline sessions, each 64 consecutive tokens after an
equivalent warmup. Require one resident target process, no swap growth, and exact
repetition of the protected baseline chain and roots.

### B. Isolated unique-expert bank

Run widths 2, 4, and 8 on captured real consecutive routes, then full 92-layer
width-8 perfect-draft verification. This is explicitly an upper bound: future
token IDs are supplied, target token selection and proposal cost are excluded,
and routes must be generated from each position's causal hidden state rather
than copied from the oracle. It cannot satisfy the final decode claim.
Counters must prove:

- every unique `(shard, expert_id)` is read once per layer window;
- no duplicate source read, `mx.stack`, generic gather, or scratch-to-final
  copy occurs inside the candidate boundary;
- all position routers are coalesced only where dependency order permits;
- recurrent state updates and each position's reduction order remain ordered;
- memory stays below 62 GiB and swap/page-out growth is zero.

Promotion from the isolated stage requires exact protected observables on all
captured windows, at least 35% lower expert-loading time, and at least 20%
lower full-path latency. It must reach >1 tok/s in the full-depth width-8
perfect-draft upper bound before real drafting is attempted.

### C. Real-draft verification

Use a same-vocabulary draft only after B passes. For each 64-token session,
record proposed length, accepted length, rejection position, verifier work,
rollback count, and exact state roots. No draft output is trusted as an oracle;
K3 remains authoritative. Require at least three independent sessions with
fresh run IDs and randomized baseline/candidate order.

## Exactness and anti-cheating gates

Any mismatch, fallback, changed quantization/arithmetic order, candidate-
reported digest, hidden instrumentation-only branch, teacher forcing, perfect
draft in a decode claim, cache-policy mismatch, swap growth, or incomplete
consecutive transition rejects the candidate. Correctness traces and timing
traces are separate artifacts. Timing uses verifier-owned timestamps and
equivalent readiness/cache policy.

## Promotion thresholds

For isolated candidates: exact on every case, p90 not materially worse, memory
safe, and >=10% end-to-end improvement. The width-8 upper-bound experiment has
a stricter diagnostic gate of >=20% full-path improvement and >1 tok/s; this is
not a production promotion gate. For the final decode claim:

- median sustained throughput >= 1.0 tok/s;
- arithmetic-mean sustained throughput >= 1.0 tok/s;
- three independent 64-token sessions satisfy both thresholds;
- a continuous 512-token session (or the longest available finite corpus with
  an explicit justification) remains above both thresholds in aggregate;
- sessions use at least three predeclared prompts/seeds and report p50, p90,
  arithmetic mean, standard deviation, and tail failure counts;
- all protected observables and recurrent state roots match;
- no fallback, swap growth, or unsealed artifact;
- result survives a clean repeat session.

The 512-token continuous session is mandatory for promotion, not an optional
diagnostic. A finite corpus may replace it only when the artifact records the
corpus limitation and receives an explicit diagnostic-only classification.

Otherwise retain the evidence as diagnostic and continue with the next ranked
hypothesis; never silently enable a slower or less exact candidate.

## Ranked hypotheses after the first bank experiment

Implementation note: the existing `IndexedExpertBank` is not this candidate.
It maps each expert into separate MLX arrays and consumes them through generic
indexing (`mx.take`), so it violates the no-gather/no-scratch contract and is
rejected before hardware timing. A valid implementation must expose a
verifier-audited contiguous virtual slot bank (or an equivalent direct native
layout) and prove its mapping/lifetime behavior first.

1. persistent projection-major expert bank with cross-position reuse;
2. verifier-owned route-index buffers in unified memory, eliminating Python
   route materialization;
3. overlap shared/static work with expert reads using persistent native workers;
4. same-vocabulary speculative verification with transactional state snapshots;
5. reduced command-buffer/barrier count while preserving exact dependency and
   reduction order.

## Speculative-decoding semantic contract

The first promotion target is **greedy decoding** (`temperature=0`, fixed
tie-break, fixed EOS handling, tokenizer, and prompt) so sequential and
speculative token IDs are directly comparable. A non-greedy target is out of
scope until a separate contract pins the exact RNG stream, proposal/acceptance
residual algorithm, RNG consumption on rejection, and distributional rather
than bit-identical comparison semantics.

The drafter must be a separately sealed artifact with pinned source/native
fingerprints and checkpoint root. It runs in a process that cannot read target
logits, target tokens beyond its declared prefix input, target caches, golden
files, or recorded target continuations. Every proposed token carries a
verifier-owned provenance record containing the drafter PID/attestation,
invocation ID, sealed artifact root, checkpoint root, input-prefix root,
proposal-bytes hash, and proposal timestamp; it is emitted over authenticated
verifier-owned IPC so it cannot be retrofitted after target execution.
Target-derived or replayed proposals are rejected. All draft
inference, proposal construction, and rejected work is included in the
end-to-end wall interval. The drafter's proposals are never authoritative.

For every proposed prefix, the verifier records zero-, partial-, and full-
acceptance cases and compares the committed token sequence, logits, hidden
states, KDA state, and MLA state against an unmodified sequential target run
from the same pre-token state. Snapshots are taken before proposal
verification; rejected suffixes restore the snapshot and the next committed
token is recomputed causally. Exhaustive rejection at every proposal position
is mandatory before timing. Any RNG, sampling, rollback, provenance, or
state-root ambiguity is an immediate reject.

## Run cleanliness

Each hardware session checks exactly one resident target process, and for
speculative runs exactly one sealed drafter process, with no other GPU/model
processes. It also checks stable power/thermal state, no swap/page-out growth,
bounded combined memory, and no benchmark-worker overlap. A contaminated
session is discarded, not selected away. The final claim requires three independent 64-token sessions
plus the long-run session, all satisfying the same gates.

Every candidate gets an isolated contract and adversarial review before code is
written. Luna workspaces remain under `/tmp/k3-1tok-workspaces/`; no Luna agent
may modify or commit the main repository.
