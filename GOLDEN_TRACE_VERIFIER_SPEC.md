# K3 Frozen Golden-Trace Verifier

Status: proposed

## 1. Purpose

Create a small, immutable, model-wide correctness gate that lets automated
coding agents optimize K3 aggressively while preserving the behavior of the
chosen original quantized K3 implementation.

The verifier answers one question:

> For the same checkpoint, token inputs, recurrent state, runtime version, and
> deterministic decoding policy, does the candidate produce exactly the same
> observable model state as the frozen reference?

This is a fidelity gate, not a performance benchmark. Performance is measured
only after fidelity passes.

## 2. Definition of lossless

For this project, a candidate is lossless only when all required arrays match
the frozen reference byte-for-byte after canonical materialization:

- full logits for every decoded token;
- final hidden state for every decoded token;
- ordered routed-expert IDs and routing weights for every MoE layer;
- predicted token chain;
- KDA recurrent state and convolution history;
- MLA/cache state where present.

The fidelity target is the selected original **quantized** K3 implementation,
not the original BF16 training checkpoint. The frozen reference commit,
checkpoint fingerprint, configuration, MLX version, macOS version, and hardware
identity are part of the oracle identity.

Changing only the winning token is insufficient. Matching approximate logits
is insufficient. A tolerance-based pass is not allowed in strict mode.

## 3. Threat model and trust boundary

The first version is designed to prevent accidental verifier drift, benchmark
gaming, stale-server mistakes, silent fallback, and straightforward
reward-hacking by an autonomous coding agent. It is not a secure sandbox for
arbitrary hostile native code running as the verifier's macOS user.

Optimization agents must not be able to modify:

- the frozen reference commit or executable;
- the verifier;
- the golden manifests or expected hashes;
- the prompt/token corpus;
- acceptance thresholds;
- checkpoint identity.

The trusted verifier and goldens must live outside the optimization worktree.
For unattended optimization, the preferred boundary is a second local macOS
user that owns the verifier and goldens. The coding agent works under an
unprivileged user in disposable candidate worktrees; the trusted user launches
verification and returns only pass/fail plus non-secret diagnostics. A
restricted sandbox with a root-owned/read-only verifier is an acceptable
intermediate deployment, but `chmod` under the same unrestricted user is not a
security boundary.

Expected held-out hashes and held-out input tokens are never returned to the
coding agent. A failure reports the component and location but not the expected
digest. Detailed expected/actual hashes are available only in trusted logs.

Candidate-controlled code must not compute the authoritative digest. The
candidate worker exports canonical raw outputs or invokes a trusted,
outside-worktree digest helper whose binary hash is verified before launch.
The parent verifier owns comparison and acceptance.

The verifier must reject:

- a dirty or unexpected reference checkout;
- a changed checkpoint fingerprint;
- an unrecognized source fingerprint;
- missing outputs or hashes;
- silent fallback to the reference path;
- candidates that attempt to update golden data.

Golden generation is a separate, explicit ceremony. The normal verifier has no
`--update-goldens` capability.

The verifier launches its own candidate worker/server. It never connects to a
well-known shared socket such as `$TMPDIR/k3_warm.sock`. The socket lives in a
fresh mode-0700 temporary directory, uses a random name, and performs a startup
handshake containing the expected process ID, executable identity, source
root, nonce, and oracle/candidate fingerprints. The verifier terminates that
worker after the run.

## 4. Oracle identity

Before implementation, select and record the exact Git commit and native
extension representing the intended original quantized baseline. Do not
automatically use the newest production commit. Resolve explicitly whether the
oracle means the original packed MXFP4 experts plus the project's derived
8-bit resident non-expert path, and record exceptions such as a full-precision
router gate. "Original quantized K3" is otherwise ambiguous.

The oracle manifest contains:

```json
{
  "schema_version": 1,
  "reference_commit": "<full git sha>",
  "production_source_fingerprint": "<sha256>",
  "checkpoint_fingerprint": "<sha256>",
  "checkpoint_shard_count": 96,
  "checkpoint_manifest_sha256": "<content-addressed manifest hash>",
  "model_config_sha256": "<sha256>",
  "tokenizer_sha256": "<sha256>",
  "native_extension_sha256": "<sha256>",
  "trusted_digest_helper_sha256": "<sha256>",
  "mlx_version": "<exact version>",
  "python_version": "<exact version>",
  "macos_version": "<exact version>",
  "hardware": "Apple M5 Max",
  "decode_policy": "greedy",
  "trace_suite_root": "<sha256>"
}
```

The existing checkpoint is reused. The verifier must not duplicate the
1.42-TiB checkpoint.

### 4.1 Real source identity

Do not trust `benchmark_results/CURRENT_STATE.json` as a declaration of its own
source hash. At launch, the trusted verifier independently hashes:

- the reference/candidate Git tree and diff state;
- every Python module actually loaded from the project, obtained from the
  worker's resolved module paths;
- native extension binaries and dependent project-built dynamic libraries;
- model configuration and tokenizer artifacts;
- launch command and environment variables that affect execution.

A hand-maintained source-file allowlist is insufficient because a new
production module could otherwise remain unhashed.

### 4.2 Checkpoint identity and immutability

The current name-and-file-size checkpoint fingerprint is not sufficient.
Golden generation records a content-addressed manifest for all 96 shards. The
strong form hashes every shard byte once. If that one-time scan is considered
too costly, the minimum first version combines:

- APFS snapshot or immutable-file flags controlled by the trusted user;
- safetensors header hashes;
- file identity, size, and modification metadata;
- deterministic content samples from every shard;
- a background full-content hash completed before unattended promotion.

No candidate is promoted on size-only checkpoint identity.

### 4.3 Quality anchor

The oracle intentionally targets the chosen quantized implementation, but
freezing it also freezes any pre-existing quantization error. Record a small
quality anchor—such as the trusted teacher-forced quality/perplexity artifact
and its corpus hash—so future oracle recertification cannot silently move
farther from the intended quantized model. This does not turn the verifier into
a BF16-equivalence claim.

## 5. Trace corpus

### 5.1 Initial suite

Use eight deterministic tokenized traces:

1. short conversational English;
2. technical/code content;
3. mathematical notation and numbers;
4. long repeated structure;
5. multilingual or non-ASCII text;
6. whitespace, punctuation, and unusual token boundaries;
7. a trace chosen to exercise less-common expert routes;
8. a held-out trace not exposed to optimization agents.

Store canonical token IDs and a hash of the original text. Token IDs, not live
tokenization, are the execution input so tokenizer upgrades cannot silently
change the test.

Generate eight autoregressive tokens per trace with greedy decoding. Reset all
attention state before each trace.

### 5.2 Two execution tiers

Fast gate, run for every candidate:

- two public traces;
- three generated tokens each;
- token, logits, final-hidden, and complete route hashes.

Promotion gate, run before full-model benchmarking or default-off integration:

- all eight traces;
- eight generated tokens each;
- token, logits, final-hidden, routes, KDA state, and MLA/cache state hashes.

The held-out trace is executed by the trusted verifier without revealing its
expected hashes to the coding agent.

### 5.3 Required trace execution interface

The current warm `sequence` command is not adequate: it starts from one token
and follows its own greedy continuation, so eight supplied prompts would not
actually be eight distinct traces.

Add a trusted `trace` execution contract that accepts a complete token-ID
prefix, resets state, performs teacher-forced prefill over that exact prefix,
then generates the requested deterministic decode steps. It must return or
export the required raw observables. The verifier confirms that every supplied
prefix token was consumed in order.

A request is transactional. On timeout, exception, cancellation, or missing
output, the worker is destroyed; its partially updated attention state is
never reused.

## 6. Canonical hashing

Use SHA-256 over a canonical byte encoding. Each array digest includes:

```text
field name
layer/token index
dtype
rank and shape
little-endian contiguous raw bytes
```

Before hashing in the trusted verifier/helper:

1. call `mx.eval` on the exact array/state being inspected;
2. copy to a canonical contiguous host representation;
3. preserve the original dtype;
4. reject NaN canonicalization or dtype conversion;
5. hash ordered collections in declared order.

Routing records include both ordered expert IDs and exact routing-score bytes.
KDA and MLA state collections include the layer number, state type, component
name, dtype, shape, and digest. Dictionary iteration order must never define
the canonical order.

The golden artifact stores hashes, shapes, dtypes, token IDs, and metadata—not
full logits or full recurrent tensors.

Router selection must have a documented deterministic tie contract. The first
version need not change the frozen reference's routing semantics, but golden
generation must detect a top-16/top-17 boundary tie and either reject that
trace or record and reproduce an explicit stable tie-break. IDs alone are not
enough: exact routing-score bytes are mandatory.

## 7. Trace record

Each trace stores:

```json
{
  "trace_id": "technical-01",
  "input_token_ids": [],
  "input_token_ids_sha256": "",
  "reset_state": true,
  "generated_steps": [
    {
      "step": 0,
      "token_id_in": 0,
      "token_id_out": 0,
      "logits": {"dtype": "", "shape": [], "sha256": ""},
      "final_hidden": {"dtype": "", "shape": [], "sha256": ""},
      "routes_sha256": "",
      "kda_state_root_sha256": "",
      "mla_state_root_sha256": ""
    }
  ]
}
```

Use a Merkle-style root for per-layer routes and recurrent states while
retaining the ordered per-layer component hashes in the manifest. This keeps a
compact top-level result and permits locating the first mismatch.

## 8. Verification modes

### `golden-generate`

Runs only from the trusted frozen reference. Produces a new versioned suite in
a new directory, never overwriting an existing suite. Prints the suite root
hash for independent recording.

### `golden-verify`

Runs the candidate against an existing suite. Exits nonzero on the first
mismatch and prints:

- trace and token step;
- mismatching component;
- source/checkpoint/runtime identity;
- whether any fallback was observed.

Public output does not print held-out expected hashes or inputs. Trusted logs
may contain both expected and actual digests.

### `golden-diagnose`

Used only after a failure. Replays the failing trace with explicit per-layer
barriers and compares per-layer hidden, KDA, MLA, and route hashes to locate
the first divergence. Diagnostic timing is never used as a performance result.

## 9. Candidate integration contract

Candidates run behind explicit default-off flags or registered implementations.
Execution-site counters—not echoed request flags—report the implementation
actually used at every optimized boundary. For a 92-layer MoE candidate, the
verifier requires 92 layer-indexed implementation records with expected fill,
compute, and fallback counts. Missing, `null`, duplicated, or out-of-range
records fail closed.

Reference and candidate should run sequentially, not as two simultaneous
55-GiB model processes:

```text
trusted reference -> generate immutable hashes -> exit
candidate -> verify against hashes
```

Within one implementation, the existing warm server may be reused across
traces, but attention state must be reset and confirmed empty before every
trace.

Digest instrumentation can introduce `mx.eval` barriers and mask lazy-graph or
external-buffer lifetime bugs. Therefore promotion runs both:

1. an instrumented trace that exposes internal state for exact comparison;
2. a production-shape trace with normal synchronization, comparing final raw
   logits/token outputs and execution-site counters.

Repeat the production-shape trace under harmless runtime perturbations that
must not change output, including supported allocator-cache policies and reader
worker counts. These are correctness stress tests, not performance samples.

## 10. Acceptance and promotion

A candidate passes fidelity only if:

- oracle identity matches;
- every required fast- or promotion-tier field is present;
- every required digest matches exactly;
- every token matches;
- every route and routing score matches exactly;
- every recurrent-state digest matches exactly;
- no fallback occurred;
- all required values are non-null and have the expected dtype and shape;
- execution-site counts prove the candidate actually ran;
- two consecutive candidate verification runs produce the same suite root.

Only then may the separate performance harness run.

Performance promotion additionally requires the project’s existing controlled
A/B rules: complete lifecycle inside the timer, warmups, interleaved ordering,
memory ceiling, repeat session, recurrent validation, and default-off rollout.

Production may advance repeatedly, but the oracle remains the original selected
quantized baseline. Do not replace the fidelity oracle with the newest
production implementation.

## 11. Storage and memory budget

- Reuse the existing checkpoint.
- Store hashes by default.
- Store raw tensors only for the first failing trace and delete them after
  diagnosis unless explicitly retained.
- Initial suite target: less than 1 GiB.
- Hard verifier artifact budget: 10 GiB.
- Run reference and candidate sequentially.
- Respect the existing 62-GiB active-memory guard for each run.

## 12. Known limits

Passing a finite trace suite proves exact behavior for those executions; it is
not a mathematical proof for every possible prompt or state.

Bit-exact results may legitimately change after MLX, compiler, macOS, hardware,
or checkpoint changes. Such a change requires explicit oracle recertification,
not silent golden regeneration.

The first version deliberately uses deterministic greedy decoding. Sampling and
RNG-state equivalence can be added later, but exact logits already verifies the
model distribution before sampling.

Because full recurrent-state export can be expensive, the fast gate may omit
per-layer raw-state transfer, but the promotion gate may not. A trusted digest
helper may stream state components one at a time so the verifier never retains
the full state twice.

The eight traces cover only a small fraction of 82,432 layer-experts. Add a
separate promotion-only ingestion sweep over roughly 500 deterministic sampled
experts. It verifies exact packed bytes, shapes, scales, external-buffer
lifetimes, and repeated refill behavior against the frozen reader. This is a
high-value complement to model traces, not a substitute for them.

## 13. Minimal implementation plan

1. Establish the trusted execution boundary and separate candidate worktree.
2. Select and record the frozen reference commit, quantization definition, and
   native binary.
3. Replace self-declared source/checkpoint fingerprints with independently
   computed identities.
4. Implement private worker launch, handshake, nonce, and transactional
   teardown.
5. Implement the token-prefix `trace` execution contract.
6. Extract canonical array/state hashing into the trusted verifier/helper.
7. Add fail-closed raw state/route-score export and execution-site counters.
8. Create the eight token-ID traces.
9. Generate goldens from a clean reference checkout.
10. Make the golden directory trusted-user-owned and record its root hash
    externally.
11. Implement fast and promotion verification commands.
12. Add unit tests for canonicalization, ordering, null/missing fields,
    tampering, fallback, stale/impersonated server, runtime mismatch,
    half-updated state, tie handling, and first-divergence reporting.
13. Validate by injecting deliberate faults into routes, routing weights,
    logits, hidden state, KDA state, MLA state, dtype, ordering, metadata,
    native binary, checkpoint bytes, and execution telemetry.
14. Add the deterministic expert-ingestion sweep.
15. Run one known-good optimized implementation and one deliberately corrupted
    implementation through both instrumented and production-shape gates.

## 14. Definition of done

The verifier is ready for autonomous optimization when:

- coding agents cannot write the oracle or expected results;
- the verifier computes source, native, and checkpoint identity independently;
- traces consume the supplied token prefixes exactly;
- a one-command fast gate rejects deliberate model changes;
- the promotion gate detects injected faults in every protected component;
- the gate rejects `null`, missing, echoed, stale-server, and fallback results;
- a known bit-exact optimization passes;
- failure output identifies the first divergent trace/token/component;
- the suite stays within disk and memory budgets;
- performance code cannot run automatically after a fidelity failure.
