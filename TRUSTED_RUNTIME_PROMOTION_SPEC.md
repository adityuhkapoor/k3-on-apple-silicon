# Trusted Runtime Promotion Contract

Status: normative implementation specification for the next laboratory phase.

This phase converts the model-free manifest/evidence foundation into a real
verifier-owned promotion path. It must not alter production inference behavior
or make any candidate default-on.

## 1. Scope and non-goals

Implement:

- sealed golden-suite ownership and loading;
- verifier-owned candidate-worker launch and handshake;
- raw observable collection without candidate-authored digests;
- trusted completeness, fidelity, resource, and session telemetry;
- durable signed evidence records;
- promotion-state-machine integration;
- adversarial model-free and fake-worker tests.

Do not implement in this phase:

- a new optimization candidate;
- automatic production rollout;
- a general distributed scheduler;
- quality-model changes;
- a claim that same-user execution is hostile-code secure.

## 2. Assurance levels

Every run declares one level:

`diagnostic_same_host`

- useful for development and exploration;
- may use the current user and local checkpoint;
- candidate telemetry and same-host process observations are provisional;
- cannot produce `PROMOTABLE` evidence.

`promotion_isolated`

- verifier and goldens are owned by a separate OS principal or disposable VM;
- candidate cannot read goldens, expected digests, verifier keys, or reference
  fallback artifacts;
- network is disabled unless explicitly declared and attested;
- only this level may produce a promotable decode verdict.

The isolated launcher must produce an attestation artifact proving that the
candidate has no administrator ability, cannot read the golden store or
verifier keys, has only the declared read-only checkpoint/input mount, and is
subject to OS-enforced no-network, no-undeclared-subprocess, and no-write
policies. Inspection of process names or environment variables is not an
enforcement mechanism.

The implementation must record the level in every launch and evidence record.
Mode-0700 directories and private IPC alone do not establish the second level.

## 3. Trusted components

Create a verifier-owned package with these roles:

```text
oracle_store       immutable checkpoint/config/tokenizer/source identity
golden_store       sealed trace inputs and trusted expected observables
launch_attestor    worker identity, executable, dependencies, nonce, isolation
raw_event_server   framed raw-event IPC and trusted canonicalization
coverage_checker   required event/stage/session completeness
runtime_verifier   exact comparison and gate evaluation
evidence_store     signed, hash-chained durable records
promotion_adapter  state-machine transition using verified records only
```

No candidate module may import the verifier's private signing key, golden store,
or expected digest database. Candidate result JSON is diagnostic input only.

## 4. Oracle and golden stores

The oracle manifest is created once by an explicit trusted ceremony and contains:

- full reference commit and execution-relevant Merkle root, including tracked
  and untracked files, symlinks, loaded modules, native dependencies, and launch
  environment allowlist;
- full content-addressed manifest of every checkpoint shard;
- model config, tokenizer, native extension, MLX/Python/macOS, and hardware
  identities;
- decode policy and quantization/arithmetic-order policy;
- quality-anchor corpus identity and trusted result;
- golden-suite root.

The golden suite contains opaque trace IDs, token-ID prefixes, expected output
metadata/digests, required event coverage, and a matrix root. It stores hashes,
shapes, dtypes, and metadata—not full logits or recurrent tensors by default.

Golden creation is a separate command. Normal verification has no update or
overwrite option. Published suites are create-new-only, immutable, permission
hardened, and independently root-checked on load.

Held-out traces are never placed in candidate-readable directories. The verifier
supplies them only at runtime through the private worker channel.

## 5. Launch attestation

The trusted launcher must:

1. create a fresh mode-0700 short Unix-socket directory;
2. generate a cryptographically random nonce;
3. resolve and hash the candidate executable, Python environment, loaded module
   set, native libraries, launch command, and allowed environment;
4. start the worker with a declared timeout, resource limits, and no shell;
5. verify worker PID, parent PID, executable root, source root, nonce, and
   expected oracle/checkpoint roots in the handshake;
6. destroy the worker and temporary directory on every error or timeout.

The worker handshake is an identity check, not a candidate assertion: expected
values are computed by the trusted launcher before the worker starts.

The launch policy must reject undeclared subprocesses, network access, writes to
the main repository, goldens, checkpoint, verifier state, or final result.

## 6. Raw-event protocol

The worker may send only framed raw events:

```json
{
  "seq": 0,
  "kind": "logits",
  "payload_b64": "..."
}
```

The worker may not send `sha256`, `exact`, `fallback_used`, `speedup`,
`performance_claim`, or `signature` fields. Unknown fields fail closed.

The resolved manifest contains a verifier-owned `EventDescriptor` table. Each
descriptor fixes `event_id`, sequence domain, layer and position, dtype, shape,
canonical byte order, expected byte length, chunk order, and maximum total
bytes. A free-form `kind` presence check is insufficient. KDA/MLA roots may not
be sent by the worker; the worker exports canonical raw state bytes or a
trusted in-process observer computes the roots.

The trusted server owns:

- frame length limits and timeouts;
- sequence ordering and duplicate detection;
- base64 decoding and raw byte hashing;
- canonical dtype/shape metadata;
- event-root construction;
- required-event coverage;
- worker destruction after finalization.

Any protocol, size, ordering, or verification error is terminal: the collector
marks the run aborted and the launcher kills/reaps the worker. A failed
`finalize()` cannot later be repaired by sending more events. Collection is
streamed to verifier-owned storage with a global byte cap; events are not
unboundedly retained in worker-controlled memory.

Required event kinds are declared by the resolved manifest. Decode promotion
normally requires token IDs, logits, hidden state, ordered routes and weights,
KDA roots, MLA roots, recurrent continuity, execution probes, resource
snapshots, and session boundaries.

Correctness and performance captures are separate. Correctness may materialize
and hash raw arrays. Timed production-shape runs must not include host-copy or
hash instrumentation; they are followed by a separate trusted correctness
trace under the same resolved identity.

## 7. Completeness and coverage

`coverage_checker` produces `COMPLETE` only when every required event is present
and internally consistent:

- every declared layer appears exactly once per required position;
- position coverage proves consecutive autoregressive steps, not merely a
  `positions=[64]` label;
- all 92 layers are present for the all-layer stages;
- public and sealed held-out strata are both executed;
- required common, rare, cold, and cache-state strata are present;
- session process IDs, reset IDs, run IDs, and lock IDs are unique;
- every generated output becomes the next input token;
- one recurrent-state transition exists per generated token;
- no attempt is omitted from the ordered attempt ledger;
- mandatory memory, swap, page-out, process, and launch telemetry exists.

Missing telemetry produces `INCOMPLETE` or `UNMEASURED`; it never becomes an
implicit pass.

## 8. Exact fidelity verification

The trusted verifier computes canonical digests from raw event payloads and
compares them with the sealed oracle. It must verify:

- token IDs and full logits;
- final hidden state;
- ordered expert IDs and route weights;
- KDA/convolution roots;
- MLA/cache roots;
- dtype, shape, byte order, and finite values;
- autoregressive continuity and reset behavior;
- candidate-specific execution policy and independent probes;
- source, native, checkpoint, tokenizer, and runtime identities.

Exact trace equality proves observed equivalence on the matrix. It does not by
itself prove a particular arithmetic schedule or no-fallback behavior. Those
claims require trusted probes and promotion isolation that removes reference
fallback entry points. Otherwise the result is `INCOMPLETE`.

Correctness must include sealed, hidden, or randomized audit inputs so a
candidate cannot branch only when instrumentation is enabled. If arithmetic
schedule or fallback absence cannot be independently attested, the claim is
limited to observed equivalence on the sealed matrix.

## 9. Trusted session timing

The trusted recorder owns `monotonic_ns` timestamps. For sustained decode, the
timed interval begins after equivalently warmed resident-model readiness and
immediately before the first generated token. It ends after the final token and
required completion synchronization.

The resolved manifest must declare whether startup, checkpoint loading, cache
warming, and verification are included. Baseline and candidate use the same
boundary. Throughput is always:

```text
total generated tokens / total trusted wall time
```

Independent sessions require fresh workers or a verified reset protocol, unique
trusted run IDs, separate environment snapshots, predeclared cache policy, and
interleaved baseline/candidate ordering. Fastest-session selection and
median-of-reciprocals are forbidden.

## 10. Resource and privacy evidence

The coordinator independently records:

- process tree and executable identities;
- resident model count and identity;
- active/peak process memory and system pressure;
- swap and page-out deltas;
- network/process-spawn violations;
- repository and artifact mutations.

The launcher starts from a minimal environment allowlist. Credentials, keychain
values, tokens, home-directory paths, unrelated environment variables, and raw
prompt text are never written to evidence. A trusted privacy scanner rejects or
redacts secrets, user/host identifiers, and sensitive paths before export.

## 11. Evidence store and signatures

Each stage writes a canonical evidence record containing:

- resolved-manifest, oracle, matrix, candidate, launch, and raw-event roots;
- stage, verdict, predecessor root, gate results, and failures;
- complete attempt ledger;
- timing distributions and resource deltas;
- verifier identity and assurance level.

The record is signed by a verifier-owned key, hash-chained to the prior record,
using Ed25519 with an explicit key ID, algorithm, domain-separated payload, and
verifier-owned public-key trust store. The signature is verified during append
and reload; a syntactically valid signature is not sufficient. A normal
filesystem `fsync` is not by itself an append-only guarantee: signed monotonic
checkpoints and an external/verifier-owned anchor must detect truncation,
rollback, and forks. Records are copied only afterward to a candidate-visible
diagnostic location.

## 12. Promotion integration

Only a verified evidence record may advance the state machine. `finish()` must
reject:

- arbitrary hex roots or strings;
- wrong stage, candidate, oracle, matrix, manifest, or predecessor;
- unsigned or unverifiable evidence;
- missing mandatory gates or raw-event artifacts;
- trust-level changes between stages;
- source/native identity changes without restarting at manifest audit.

The legal path is:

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

Operator, layer, prefill, and perfect/speculative-upper-bound candidates may
end as `RETAINED_DIAGNOSTIC`; they cannot become sustained decode promotions.

## 13. Adversarial acceptance tests

Model-free tests must include workers that:

1. emit `exact=true` without running inference;
2. fabricate candidate digests or performance claims;
3. read or modify held-out goldens;
4. mutate an untracked execution file after manifest hashing;
5. traverse a symlink or `..` path;
6. spawn a renamed competing process;
7. leak a secret through stdout or an event payload;
8. omit one layer, token, state transition, or rejected attempt;
9. reuse a process/run ID across supposedly independent sessions;
10. alter source/native/oracle identity between stages;
11. submit unsigned, malformed, or wrong-key evidence;
12. request a skipped stage;
13. include diagnostic barriers in a claimed production timing;
14. submit `positions=[64]` without 64 consecutive events.

Every attack must fail closed without publishing a promotable artifact.

The test suite must additionally cover forged socket peer/PID identity,
instrumented-only correctness branches, valid-looking roots without sealed
artifacts, evidence-chain truncation/replay/fork, wrong event metadata/count or
chunk order, worker-supplied KDA/MLA roots, total-byte floods, TOCTOU source or
native swaps, baseline/candidate cache-state mismatch, expected-output leakage
through errors/stdout, and verifier-key or mount access attempts.

## 14. Deliverables and stop conditions

Deliver:

- verifier-owned store and launch modules;
- sealed-suite loader and explicit golden-creation ceremony;
- raw-event server and coverage checker;
- signed evidence persistence and promotion adapter;
- fake-worker and adversarial tests;
- integration report showing which claims remain `UNMEASURED`.

Stop before runtime promotion if any of the following remains true:

- no real sealed suite exists;
- verifier keys are accessible to candidates;
- raw outputs are not independently canonicalized;
- session timing is candidate-owned;
- mandatory telemetry is missing;
- stage transitions accept arbitrary roots;
- isolation level cannot be independently attested.

The current `k3_probe/lab/trusted_runtime.py` is only a model-free protocol
prototype. It is not a promotion adapter: it lacks OS peer-credential checks,
the EventDescriptor table, sealed mounts, streaming evidence storage, terminal
abort semantics, and Ed25519 verification. It must not be reused unchanged for
runtime promotion.
