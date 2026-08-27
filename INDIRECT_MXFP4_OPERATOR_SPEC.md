# Indirect MXFP4 position-major operator contract

Status: draft for adversarial review. This is the only remaining candidate
with a plausible budget to lift the verified 0.476 tok/s perfect-draft upper
bound above 1 tok/s.

## Objective

For a layer window of eight already-known causal positions, read each unique
expert record once into a verifier-owned MLX-compatible projection-major bank.
The native MXFP4 consumer receives a `[positions,16]` slot table and addresses
the bank directly while computing gate, up, SiLU, down, route weighting, and
ordered reduction. It must not materialize indexed tensors.

This is an upper-bound verifier experiment only. It cannot claim autoregressive
throughput until a real drafter is included in the same end-to-end wall clock.

## Forbidden substitutions

The candidate is rejected if it uses `mx.take`, `mx.gather`, `mx.stack`, a
generic gather kernel, per-position scratch duplication, a second source read,
worker-reported timing, or a fallback to the sequential path. The slot table
must be consumed by the native operator, not interpreted by Python to build
ordinary MLX arrays.

## Exact arithmetic contract

Use the existing MXFP4 bits=4/group_size=32/mode=mxfp4 arithmetic and the
current gate/up/SiLU/down expression. Preserve each position's 16 expert order,
route weights, accumulation order, dtype casts, quantization metadata, and
reduction order. KDA/MLA recurrent state remains layer-major and position-causal;
only independent expert weight addressing may be shared.

## Decisive captured-case gate

Use eight-position real route windows captured from consecutive production
tokens. Compare against eight sequential direct-grouped finishes with matched
readiness and cache policy. The timed interval includes unique expert reads,
bank placement, kernel dispatch, synchronization, route weighting, and output.

Require:

- exact output, logits, hidden, routes, route weights, KDA and MLA roots;
- one native source read per unique `(shard, expert_id)`;
- zero `mx.take`, `mx.gather`, `mx.stack`, scratch copies, and fallback;
- memory below 62 GiB, zero swap/page-out growth, one resident process;
- at least 20 randomized ABBA pairs across held-out layers/routes;
- verifier-owned timestamps immediately before first source access through final
  synchronized output, with a predeclared paired estimator and p90 delta limit;
- declared cold/hot cache state, identical for A and B, with bank construction
  inside the timed interval and all source/read counters reset at its start;
- externally audited source byte ranges for every packed/scale/metadata tensor,
  proving each `(shard, expert_id, component)` is read once and no hidden
  repack, gather, or copy occurs;
- measured peak unified allocation, RSS/page-outs, swap, thermal/system-load,
  and one target process; all must stay within the manifest limits;
- minimum captured-window speedup 2.30× as a prefilter, followed by a complete
  92-layer width-8 run whose *whole critical-path* speedup is at least 2.11×.

The complete 92-layer gate inherits every condition above: fresh matched A/B
readiness and cache state, bank construction inside the timer, verifier-owned
start/end synchronization, randomized ABBA ordering, deterministic greedy
inputs and recurrent state roots, and the same audited source/allocation trace.
It requires at least 40 valid pairs, a predeclared paired bootstrap estimator
whose one-sided 95% lower confidence bound for whole-path speedup is >=2.11×,
and candidate p90 <= baseline p90 * 1.05. A pair is invalid if any process,
thermal, swap, memory, cache, or audit condition fails; invalid pairs are not
silently discarded.

The 2.11× whole-critical-path threshold is derived: the current full-depth
width-8 perfect-draft upper bound is 0.4756 tok/s, and `1 / 0.4756 = 2.103`.
The 2.30× captured prefilter supplies practical uncertainty margin; a local
window result cannot substitute for the complete 92-layer gate because of
Amdahl overhead. Exact but slower candidates are retained as rejected evidence.

## Elevation

Only a passing captured gate may advance to full 92-layer width-8 perfect-draft
verification, then three clean 64-token greedy decode sessions with a sealed
same-vocabulary drafter. Draft inference, proposal provenance, acceptance,
rollback, and all target work count in end-to-end throughput. No default-on
production change is allowed before the final sustained gates.

## Required artifacts

Acceptance compares raw protected output/state bytes byte-for-byte against the
sequential reference. Canonical hashes are supplemental audit artifacts only;
they cannot substitute for the byte comparator.

The numeric resource limits are immutable: peak unified allocation and RSS
must remain below 62 GiB, swap/page-out delta must be exactly zero, no competing
GPU process may exist, and system-load/thermal checks must remain within the
same declared baseline envelope for every paired run. If the host cannot expose
these measurements, the gate is `UNMEASURED`.

The driver writes machine-readable A/B evidence containing source/native roots,
slot-table root, kernel identity, externally audited read/allocation/copy
counters, exact byte-comparison definitions, deterministic
inputs/state roots, cache/readiness policy, memory/swap/thermal snapshots,
randomized paired timings, and an explicit `advance` or `reject`. Any internal
alternate kernel, cached-result reuse, hidden generic gather, or unobserved
fallback is a rejection even if output hashes match. The audit binds every
source read and device allocation to the changed input/state root and kernel
invocation, so prior outputs cannot be replayed.
The driver must fail closed if the native indirect operator is unavailable.
