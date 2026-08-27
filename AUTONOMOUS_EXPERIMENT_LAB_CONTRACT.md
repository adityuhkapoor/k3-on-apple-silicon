# K3 Autonomous Experiment Laboratory Contract

Status: normative design contract.  This document defines the laboratory that
may run many optimization candidates without relying on human interpretation of
each result.  It does not itself claim that the implementation is complete.

## 1. Objective

The laboratory must make it cheap to submit many independent K3 optimization
hypotheses and produce trustworthy, comparable verdicts for:

```text
complete · exact · no-fallback · resource-safe · benchmark-clean
generalizes · confirmed-faster · causally-supported · promotable
```

The target remains greater than 1 sustained autoregressive token/second with
the selected quantized baseline and protected observables unchanged.

No candidate may receive a promotion verdict from its own claims, hashes,
timers, or execution-site telemetry.

## 2. Non-negotiable invariants

The trusted oracle fixes:

- checkpoint content and manifest;
- reference source and native-extension identities;
- tokenizer, model configuration, MLX/Python/macOS versions;
- quantization format and arithmetic order;
- greedy decoding policy and input token IDs.

Lossless means byte-identical canonical outputs for every required check:

- generated token IDs and full logits;
- final hidden states;
- ordered expert IDs and routing weights;
- KDA/convolution state roots;
- MLA/cache state roots;
- declared execution-site behavior.

Changing only the selected token, matching within tolerance, changing addition
order, changing quantization, or silently using the reference path is not
lossless.

## 3. Trust boundary

The candidate is untrusted. It may propose code and emit raw diagnostic data,
but it may not own any acceptance decision.

The laboratory has two explicit assurance levels:

- `diagnostic_same_host`: candidate-controlled execution may be measured and
  compared, but verdicts are provisional and cannot promote;
- `promotion_isolated`: the verifier runs under a different OS principal or VM
  boundary; candidates cannot read goldens, expected digests, verifier keys, or
  reference-fallback artifacts. Only this level may issue `PROMOTABLE`.

Mode-0700 directories, same-user permissions, candidate self-reported
telemetry, and private IPC are not a hostile-code security boundary. Checkpoint
files may be read-only to candidates; goldens must not be mounted or readable
by candidates at all.

## 4. Experiment manifest

Every candidate submits an untrusted, versioned `CandidateProposal`. The
trusted orchestrator validates it, resolves all paths, identities, stage
requirements, driver hash, and sealed matrix reference, then writes one
canonical `ResolvedExperimentManifest`. Only the resolved manifest is
admissible evidence; candidate claims are never trusted merely because they
appear in the proposal.

```json
{
  "schema_version": 1,
  "identity": {
    "experiment_id": "stable_id",
    "family_id": "expert_ingestion",
    "version": 1,
    "hypothesis": "one falsifiable sentence",
    "baseline_id": "oracle_v1",
    "candidate_source_root": "trusted_merkle_root",
    "candidate_native_root": "trusted_merkle_root",
    "oracle_root": "trusted_root",
    "matrix_root": "trusted_root",
    "driver_sha256": "trusted_sha256",
    "launch_policy_root": "trusted_root",
    "stage": "isolated_real_case",
    "predecessor_evidence_root": null,
    "trust_level": "diagnostic_same_host"
  },
  "scope": {
    "surface": "operator",
    "optimized_boundaries": ["expert_read", "grouped_compute"],
    "allowed_files": ["..."],
    "forbidden_paths": ["reference_fallback", "quantization_change", "order_change"]
  },
  "invariants": {
    "token": true,
    "logits": true,
    "hidden": true,
    "routes": true,
    "route_weights": true,
    "kda": true,
    "mla": true,
    "arithmetic_order": "oracle",
    "quantization": "oracle"
  },
  "matrix": {
    "public_case_ids": ["case_id"],
    "held_out_matrix_root": "sealed_root",
    "layers": [33, 44],
    "positions": [1, 16, 64],
    "route_strata": ["common"],
    "sessions": 3
  },
  "performance": {
    "metric": "total_tokens_over_total_wall_time",
    "minimum_speedup": 1.10,
    "p90_regression_limit_ratio": 1.02,
    "memory_limit_bytes": 1,
    "memory_delta_limit_bytes": 1,
    "search_space": {},
    "exploration_repeats": 1,
    "confirmation_sessions": 3
  },
  "promotion": {
    "required_previous_stage": "...",
    "required_ablations": ["..."],
    "rollback_conditions": ["..."],
    "default_off": true
  }
}
```

The illustrative values above are placeholders only; the normative schema uses
closed objects (`additionalProperties: false` at every level), explicit enums,
explicit units and bounds, opaque case IDs, and nonzero stage-specific repeat
counts. `search_space` must be a finite canonical description or the literal
`not_applicable`. Unknown fields, missing fields, contradictory scope, and
undeclared external resources fail closed. The resolved manifest is
content-addressed and signed before execution.

## 5. Candidate completeness

Before model execution, the trusted structural audit must verify:

- the candidate worktree is isolated and clean;
- every declared source/native artifact exists and is hashed;
- every optimized boundary has a required independent probe;
- every required output, event, allocation counter, and fallback counter has a
  schema and producer;
- the launch command, environment allowlist, Python path, loaded modules, and
  native dependencies are recorded;
- forbidden imports, reference calls, fallback symbols, and undeclared network
  or subprocess activity are rejected;
- the candidate cannot read held-out expected outputs or golden digests.

Completeness is not inferred from a successful return code or a candidate JSON
boolean. Missing mandatory telemetry is `INCOMPLETE`, never “unknown but
accepted.”

## 6. Fidelity gate

The trusted verifier executes a transactionally reset worker and compares raw
outputs to the oracle.  It must verify:

- exact token chain, logits, hidden state, ordered routes and weights;
- KDA and MLA roots at every required step;
- dtype, shape, canonical byte order, and finite values;
- candidate-specific, verifier-approved execution policy;
- deterministic repeated execution;
- no reference fallback;
- source/checkpoint/runtime identity.

Exact trace equality proves observed equivalence on the matrix; it does not by
itself prove a particular arithmetic schedule or the absence of a fallback.
Those claims require trusted runtime probes, a candidate-specific execution
policy, and promotion isolation that removes reference-fallback entry points.
If unavailable, the verdict is `INCOMPLETE`, not `NO_FALLBACK`.

Correctness and performance runs are separate artifacts. Correctness runs may
materialize raw tensors and use diagnostic barriers. Timed production-shape
runs must not include host-copy/hash instrumentation; they are validated
afterward by a separate trusted trace or independently attested final
observables. Instrumented timings cannot establish sustained throughput.

The verifier-created IPC channel uses a nonce/PID handshake, bounded framed
messages, opaque held-out inputs supplied only at run time, trusted
canonicalization, and worker destruction on any protocol or verification error.

Fast and promotion tiers are separate. Public cases may guide development;
sealed held-out cases decide promotion. A candidate must not receive the
reference output directly as an input. Anti-oracle tests perturb inputs and
verify that the candidate actually executes the declared path.

## 7. Resource and cleanliness gate

The coordinator owns and independently records:

- process tree and executable identities;
- exclusive benchmark lock and run ID;
- resident model identity;
- system memory pressure, active memory, peak memory, swap delta, and pageouts;
- network/process-spawn violations;
- source tree identity before and after execution.

The candidate may not write the main repository, goldens, checkpoint, or final
result.  Any missing or unavailable resource counter is `UNMEASURED`; it cannot
silently satisfy a bounded-resource claim.

## 8. Test matrix and generalization

The verifier owns a versioned matrix with disjoint strata:

- public development traces;
- sealed held-out traces;
- representative and rare/cold expert routes;
- all 92 layers for promoted runtime candidates;
- isolated case, captured replay, full layer, all layers;
- 16 recurrent tokens, 64 recurrent tokens;
- three independent 64-token sessions;
- hot/cold cache states and declared memory limits.

Promotion requires every required stratum to pass.  Selecting only favorable
cases, fastest sessions, or common routes is invalid.  The matrix identity and
case hashes are part of the evidence root.

## 9. Performance and statistical validity

Exploration and confirmation are separate phases.

Exploration may sweep configurations and select a provisional winner.  The
winner is then frozen before a fresh confirmation session on interleaved
reference/candidate ordering. Confirmation requires the declared repeats,
median/p10/p90/minimum/stdev, total wall time, memory, and all telemetry marked
mandatory by the resolved manifest. Missing mandatory telemetry yields
`UNMEASURED` and blocks the corresponding claim.

The trusted recorder owns monotonic timestamps for each accepted session. The
interval begins after the equivalently warmed resident model is ready and
immediately before the first generated token; it ends after the final generated
token and required completion synchronization. Startup, checkpoint loading,
and verification instrumentation are excluded only when excluded identically
from baseline and candidate under the resolved manifest.

Independent sessions require a fresh worker/model process or a declared,
verified-reset protocol, unique trusted run IDs and process identities, separate
environment snapshots, a predeclared cache policy, and interleaved baseline /
candidate ordering.

Sustained decode throughput is always:

```text
total generated tokens / total coordinator-owned wall time
```

Hot BOS, teacher forcing, perfect drafts, prefill, isolated operator timing,
median-of-reciprocals, and fastest-session selection cannot populate the
sustained headline.

“Optimal” means only “best confirmed point within the declared search space and
resource budget.”  Global optimality is never claimed unless the search space is
formally finite and exhaustively covered.  Reports must include search-space
coverage and a Pareto frontier over speed, p90, memory, dispatches, and
engineering complexity.

## 10. Causal evidence and ablations

Any claim that a mechanism caused a speedup requires a predeclared ablation:

- baseline;
- candidate with mechanism enabled;
- candidate with mechanism disabled but all other changes held constant;
- identical matrix and confirmation protocol.

Interacting changes must also have a factorial or staged comparison.  A speedup
without causal evidence may be reported as correlation only and cannot be used
to choose architecture automatically.

## 11. Promotion state machine

The controller, not Fable, enforces this graph:

```text
manifest audit
  → isolated real case
  → captured replay
  → full layer
  → all 92 layers
  → 16 recurrent tokens
  → 64 recurrent tokens
  → three independent 64-token confirmations
  → default-off integration eligibility
```

Each candidate declares its maximum eligible claim class. Operator, layer,
prefill, and perfect/speculative-upper-bound candidates may terminate as
`RETAINED_DIAGNOSTIC` but can never become `PROMOTABLE_DECODE`. Only a decode
candidate may traverse all stages through three 64-token autoregressive
confirmations.

Stage state is one of `PENDING`, `RUNNING`, `PASS`, `FAIL`, `INCOMPLETE`,
`UNMEASURED`, `RETAINED_DIAGNOSTIC`, `REJECTED`, or `PROMOTABLE`. Each
transition requires an immutable trusted predecessor evidence root. No
decision prompt or benchmark command can skip a stage. Failed attempts are
permanent negative-evidence records with the exact gate and artifact root.

## 12. Evidence and verdicts

Every stage publishes an append-only evidence record containing:

- manifest, matrix, oracle, candidate, launch, and environment roots;
- trusted raw-event root;
- gate results and machine-readable failure codes;
- complete attempt ledger, including rejected attempts;
- timing distributions and resource deltas;
- ablation and search-coverage results;
- predecessor stage root and promotion decision.

Every evidence record is canonicalized, hash-chained to its predecessor, signed
by a verifier key inaccessible to candidates, and copied to a verifier-owned
location. Candidate-visible copies are caches, not authority.

The only promotable artifact is a coordinator-attested envelope containing the
trusted verifier identity and evidence root. Candidate result JSON remains
diagnostic input and is never itself a verdict.

## 13. Controller policy

Persistent orchestration must:

- accept only this closed manifest/decision schema;
- maintain one active experiment and one coordinator lock;
- enforce API and compute budgets from the run manifest;
- recover from interruption using the durable stage/evidence state;
- delegate only isolated mechanical work to Luna;
- prevent Fable/Luna from reading held-out goldens or writing trusted state;
- stop on budget exhaustion, external dependency, or verified success.

The controller must reject arbitrary extra decision fields, unrestricted
benchmark commands, and decisions that do not name the next legal stage. The
trusted launcher starts from a minimal environment allowlist. Credentials,
keychain values, tokens, home-directory paths, unrelated environment variables,
and raw prompt text are never passed to candidates or written to evidence. A
trusted privacy scanner rejects or redacts secrets, user/host identifiers, and
sensitive paths before publication/export unless explicitly authorized.

## 14. Minimum implementation acceptance tests

The laboratory is not complete until model-free tests cover:

1. candidate-controlled `exact=true` cannot pass without trusted raw evidence;
2. candidate-provided digests cannot satisfy promotion;
3. held-out goldens are unreadable from candidate workspaces;
4. missing boundary telemetry yields `INCOMPLETE`;
5. fallback/reference calls are detected independently;
6. stale source, native, checkpoint, tokenizer, or environment identity fails;
7. a stage skip is rejected by the controller;
8. duplicate/fastest-session selection fails sustained validation;
9. search and confirmation data are separated;
10. search coverage and Pareto results are emitted;
11. ablation omissions block causal promotion;
12. swap, memory, process, network, and repository mutations fail closed;
13. every failed attempt remains queryable;
14. project-root test invocation works without undocumented `PYTHONPATH` hacks;
15. an end-to-end fake candidate can pass only through the complete state machine.

## 15. Current implementation status

The existing repository partially satisfies this contract:

- operator harness: substantial coverage;
- coordinator and semantic performance validator: strong foundations;
- golden schemas and comparison engine: substantial foundation;
- no verifier-owned sealed golden suite or promotion-isolated raw-runtime
  verification path has yet been demonstrated;
- trusted raw-runtime evidence path: not complete;
- generic manifest/matrix: not complete;
- completeness probes: not complete;
- enforced promotion graph: not complete;
- optimality/search/ablation engine: not complete;
- hostile-candidate isolation: not complete.

Until those missing pieces are implemented, results may be called diagnostic,
isolated, or provisional, but not independently proven laboratory promotions.
