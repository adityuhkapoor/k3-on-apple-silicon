# Warm K3 Trusted Verifier Integration Contract

Status: normative next-phase implementation specification.

This contract wires the existing model-free laboratory primitives to the real
warm K3 runtime without changing inference arithmetic or enabling any candidate
by default.

## 1. Deliverable

Implement one verifier-owned command:

```text
python -m k3_probe.lab.verify_runtime \
  --oracle <sealed-oracle-id> \
  --suite <sealed-golden-suite-id> \
  --candidate <resolved-manifest-id> \
  --stage <legal-stage> \
  --evidence-store <verifier-owned-directory>
```

It must produce either a signed, durable evidence record or a terminal failure.
It must never write a promotable result from candidate JSON alone.

The command is default-off and must not alter `warm_server.py`, production
decoding, or the default benchmark path until a separate integration review.

## 2. Trust and launch boundary

The verifier owns:

- the oracle and golden stores;
- the Ed25519 private key and public-key trust store;
- the resolved manifest and stage ledger;
- the checkpoint read-only mount;
- the candidate launch policy;
- the final evidence directory.

The candidate receives only:

- its sealed executable/source artifact;
- the declared read-only checkpoint/input mount;
- opaque runtime trace requests;
- a fresh private socket endpoint and nonce.

It must not receive expected digests, golden files, verifier keys, reference
fallback artifacts, unrelated environment variables, credentials, or the
verifier's absolute paths.

`promotion_isolated` requires an independently recorded OS/VM attestation:

- candidate has no administrator capability;
- checkpoint/input mount is read-only;
- goldens and keys are not mounted or readable;
- network is disabled;
- process spawning and filesystem writes are OS-enforced by allowlist;
- worker executable and all loaded dependencies are sealed before launch.

Same-user mode remains `diagnostic_same_host` and cannot promote.

## 3. Oracle and golden ceremony

Add an explicit trusted-only `create_oracle` ceremony that:

1. resolves the selected reference commit and native extension;
2. content-hashes all execution-relevant tracked/untracked files, symlinks,
   modes, loaded modules, dependent libraries, tokenizer/configuration, and all
   checkpoint shard bytes;
3. requires a clean sealed oracle checkout and full checkpoint content hashing
   for promotion; sampled identity remains diagnostic-only;
4. records hardware, macOS, Python, MLX, quantization, arithmetic-order, and
   decode-policy identities;
5. captures a quality-anchor artifact and corpus root;
6. writes a create-new-only oracle certificate and signs its root.

Add a separate trusted-only `create_golden_suite` ceremony. It runs the oracle
against opaque token-ID prefixes, resets recurrent state transactionally, and
stores expected canonical metadata/digests for:

- public development traces;
- sealed held-out traces;
- common, rare, cold, repeated, and cache-state route strata;
- all required layer/position/session coverage.

Normal candidate execution has no goldens update option. Suite load recomputes
the root and rejects tampering, truncation, duplicate trace IDs, identity drift,
certificate rollback, or registry rollback. Oracle and suite certificates have
separate roots and a signed genesis/registry anchor.

## 4. Worker protocol and socket ownership

The preferred transport is a verifier-created connected Unix `socketpair` whose
file descriptor is inherited by the worker with `pass_fds`. This avoids a
pathname-discovery and cross-user traversal contradiction. The worker receives
no socket pathname and cannot accept connections from another process. If a
pathname socket is ever used, the implementation must document the Darwin ACL,
ownership, and peer-credential mechanism; otherwise it must fail closed.

The handshake contains only worker identity fields:

```json
{
  "pid": 123,
  "parent_pid": 456,
  "nonce": "opaque",
  "source_root": "sealed-root",
  "executable_root": "sealed-root"
}
```

The inherited FD is the primary channel-authentication mechanism. The verifier
also checks PID, parent PID, process start time, executable path, and nonce;
handshake values are supplemental and never the sole authentication. PID
existence alone is never sufficient. PID reuse, wrong parent, wrong user, stale
descriptor, or handshake replay is terminal failure. If this host lacks a
usable OS mechanism for required process identity and isolation checks, the run
remains diagnostic-only.

After handshake, the worker sends only the verifier-defined event frames from
`TrustedTraceCollector`. Worker-supplied roots, exactness, fallback, timing,
and performance fields are rejected. Protocol errors kill and reap the worker;
the collector cannot be repaired after abort.

## 5. Runtime trace adapter

Add a verifier-owned adapter around the existing warm sequence protocol. It must
support a trace request containing:

- opaque trace ID;
- exact token-ID prefix;
- reset nonce;
- generated-step count;
- required event-descriptor root;
- stage and cache policy.

The adapter must confirm:

- every prefix token was consumed in order;
- reset state was empty before execution;
- every generated output becomes the next input;
- exactly one recurrent transition is emitted per token;
- all required 92-layer route/state descriptors are emitted;
- no candidate-controlled reference path is callable in promotion isolation.

The existing `golden/launcher.py`, `warm_integration.py`, and
`runtime_capture.py` are diagnostic foundations only: they use listening warm
servers, inherited environments, and candidate-reported hashes or telemetry.
They must not participate in promotion until replaced or wrapped by this
contract. The existing `bench_coordinator.py` is likewise not a promotion
authority because it accepts candidate JSON and marks evidence as trusted.

KDA/MLA verification uses raw canonical state bytes or a trusted in-process
observer. The worker may not send precomputed state roots.

## 6. Correctness and performance separation

For each stage, run two separate artifacts:

1. trusted correctness trace: raw output/state materialization and canonical
   hashing are enabled;
2. production-shape timing trace: host-copy/hash instrumentation is disabled,
   timestamps are owned by the verifier, and the same warm/cache policy is used
   for baseline and candidate.

The timing interval starts immediately before the first generated token after
equivalent readiness and ends after the final token plus completion
synchronization. Startup/checkpoint loading is included or excluded identically
for both implementations according to the resolved manifest.

The sustained metric is total generated tokens divided by total trusted wall
time. Three independent 64-token sessions are mandatory for decode promotion;
each is a predeclared baseline/candidate pair with fresh run IDs, matched
warmup and cache/residency policy, one resident model, randomized interleaved
order, and minimum sample counts. The resolved manifest defines the primary
paired statistic and threshold before timing.
Fastest-session selection, median-of-reciprocals, hot BOS, teacher forcing, and
perfect drafts cannot satisfy this stage.

## 7. Completeness and gate derivation

The verifier derives, rather than accepts, these gates:

```text
COMPLETE
EXACT
NO_FALLBACK_OBSERVED
RESOURCE_SAFE
BENCHMARK_CLEAN
GENERALIZES
CONFIRMED_FASTER
CAUSALLY_SUPPORTED
PROMOTABLE
```

Every gate names its raw event sources and failure codes. Missing mandatory
events produce `INCOMPLETE` or `UNMEASURED`. Arithmetic-order and no-fallback
claims are limited to the approved execution policy and observed sealed matrix;
universal implementation claims are not inferred from output equality alone.
When the suite stores only canonical SHA-256 digests, the verdict wording is
“cryptographic canonical-digest equivalence,” not literal byte-equality proof.
Literal byte comparison requires sealed expected raw bytes.

## 8. Ed25519 evidence

Implement a verifier-owned Ed25519 provider with:

- key ID and algorithm (`ed25519`);
- domain-separated payload (`K3-EVIDENCE-V1`);
- canonical JSON bytes;
- public-key trust-store lookup;
- signature verification on append and reload;
- key rotation metadata without rewriting old records.

The evidence record contains resolved manifest root, oracle root, matrix root,
candidate root, launch attestation root, raw-event root, stage, predecessor
root, gate map, measurements, failures, and signature metadata.

The evidence store uses a hash chain plus signed monotonic checkpoint roots,
single-writer locking, atomic write/fsync, and an externally anchored genesis
certificate to detect truncation, replay, fork, or rollback. Candidate-visible
copies are never authoritative.

## 9. Promotion adapter

Replace direct `PromotionStateMachine.finish(..., evidence_root=...)` calls with
`finish_verified(record_id)`. The adapter loads the record from the
verifier-owned store, verifies its signature and predecessor, checks the legal
stage, pins campaign identity, confirms mandatory gates, and only then advances
the state machine.

No controller/Fable/Luna decision may select an arbitrary driver or skip a
stage. The driver is resolved from the trusted registry and its sealed hash.

## 10. Adversarial acceptance tests

The implementation is not complete until fake workers and stores demonstrate
fail-closed behavior for:

- forged peer credentials, PID reuse, wrong parent, and replayed nonce;
- candidate access to goldens, keys, absolute verifier paths, or credentials;
- worker-supplied roots, KDA/MLA roots, exactness, fallback, or timings;
- missing/duplicate/reordered layer, position, state, and route events;
- 64-token labels without 64 consecutive transitions;
- instrumentation-only candidate branches;
- baseline/candidate cache-policy mismatch;
- source/native/checkpoint TOCTOU mutation after sealing;
- malformed, wrong-key, replayed, truncated, or forked evidence;
- missing mandatory telemetry or unbounded event payloads;
- renamed competing processes, swap growth, page-outs, and repository writes;
- arbitrary driver paths and stage skips.

Every attack must leave no promotable artifact and must kill/reap the worker.

Token-ID prefixes are necessarily visible to the worker during execution; they
are never written to candidate files, diagnostics, stdout, or exported
evidence. Protocol errors must not echo payloads, prefixes, secrets, or absolute
paths.

## 11. Stop conditions

Stop before any runtime promotion if:

- no independent isolation attestation exists;
- Ed25519 verification is unavailable;
- the verifier cannot prove socket peer identity;
- expected goldens are candidate-readable;
- KDA/MLA roots are worker-authored;
- timing is candidate-owned or instrumented;
- a required event or resource counter is missing;
- evidence can be advanced by a root string rather than a verified record.
