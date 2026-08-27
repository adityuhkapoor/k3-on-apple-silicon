# Golden-trace verifier implementation status

The verifier foundation and its opt-in warm-runtime integration are
implemented. Normal inference behavior is unchanged.

## Implemented

- Canonical dtype/shape/index-bound SHA-256 array hashing.
- Immutable, create-new-only golden suite storage.
- Strict fail-closed schemas and verification.
- Separate immutable oracle identity and independently computed candidate
  attestation.
- Candidate commit, dirty state, source, native extension, loaded modules,
  and launch configuration identities.
- Verifier-owned mode-0700 temporary directory and randomized Unix socket.
- PID, parent PID, executable, source root, nonce, source fingerprint, and
  checkpoint fingerprint handshake.
- Transactional `golden_trace` warm command.
- Exact teacher-forced token-prefix consumption followed by greedy decoding.
- Canonical full-logit and final-hidden records.
- Ordered expert-ID and exact float32 routing-weight roots.
- Per-component KDA and MLA recurrent-state roots.
- Layer-indexed observed fill/compute/fallback telemetry.
- State reset after any failed or cancelled trace.
- Strict adapters from warm responses to oracle traces and attested candidate
  submissions.

## Live validation

A real full-depth BOS trace completed through the trusted launch path:

- handshake verified;
- prefix consumed: `[163584]`;
- predicted token: `220`;
- logits: `<f4`, shape `[163840]`;
- final hidden: `<f4`, shape `[7168]`;
- 92 MoE execution-site records;
- fallback: false;
- routes, KDA state, and MLA state roots all produced.

The live digests are not committed as a golden oracle. Golden generation is
an explicit trusted ceremony and must not happen implicitly during ordinary
tests or candidate verification.

### Compact confidence campaign

Two independent fresh warm workers each executed four diverse teacher-forced
prefixes—English explanation, Python code, multilingual text, and
numbers/unusual punctuation—and generated three greedy tokens per trace.

- 4 trace families;
- 12 generated steps per session;
- 24 traced generated-token executions total;
- every token ID, full-logit record, final-hidden record, route root, KDA
  root, and MLA root matched exactly between fresh processes;
- zero fallbacks;
- zero mismatches.

Evidence:
`benchmark_results/golden_trace_compact_campaign_2026-07-30.json`.

## Remaining deployment ceremony

1. Select and freeze the reference commit and native extension.
2. Create the eight token-ID trace corpus, including a held-out trace.
3. Complete or independently record the strong checkpoint manifest.
4. Generate the immutable suite from the trusted reference.
5. Move verifier and goldens outside candidate write access.
6. Run two consecutive known-good candidate verifications.
7. Inject deliberate faults into every protected observable and confirm
   fail-closed behavior.

Until that ceremony is complete, this is a working verifier implementation,
not a certified immutable oracle deployment.
