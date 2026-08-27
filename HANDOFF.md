# Kimi K3 on a 128 GB M5 Max — Project Handoff

Updated: July 29, 2026
Project directory: `$REPO_ROOT`

## Goal

Build the first practical Mac-native, storage-backed runtime capable of running
the official 2.8-trillion-parameter Kimi K3 model on a 128 GB Apple Silicon Mac.

The design is not to place the entire model in memory. It keeps always-used
weights in unified memory, streams the 16 selected experts per layer from SSD
or the OS page cache, and calculates directly from K3's packed four-bit
representation using Metal. Application-level expert caching and cross-layer
prediction exist as experimental switches but are disabled because both
measured slower than the production path.

**Status, July 28, 2026: the model runs end to end, including genuine
autoregressive decoding.** The original cold streaming path produced four
valid full-depth predictions at 72–80 seconds/token. The current warm runtime
keeps 55.54 GiB of route-preserving non-expert weights resident, streams the
selected MXFP4 experts, threads every layer's attention state, and has
generated the exact chain `163584 → 220 → 41325 → 378 → 375` through all 93
layers. The newly accepted direct external-buffer ingestion path completed
the same exact four-step chain in 24.026 seconds (1.323, 12.988, 6.221, and
3.494 s), versus the prior 29.921-second production record and 50.71 seconds
before the earlier lossless hot-path work. The route and OS page-cache state
still cause substantial step-to-step variation. A bounded 16-position
teacher-forced prose smoke test now exists (perplexity 3.988, 13/16 top-1
matches), but a full corpus and trusted-reference comparison remain open.
The compact generation record is
`benchmark_results/warm_sequence_optimized_final_2026-07-28.json`.
The continually updated headline baseline lives in
`benchmark_results/CURRENT_STATE.json`, with a human-readable companion at
`benchmark_results/CURRENT_STATE.md`; update those only after the same
lossless/full-depth gates pass.

### Direct grouped expert ingestion (Codex + independent test lanes, July 29)

The strongest new lossless candidate is integrated behind the default-off
`direct_grouped_expert_ingestion` warm-protocol switch. One reusable native
`GroupedExpertBatch` owns six projection-major buffers for 16 experts. Sixteen
parallel `preadv` calls scatter each checkpoint expert directly into its final
W1/W2/W3 packed and scale slots. The grouped MLX MXFP4 expression consumes
those six arrays directly, avoiding both per-expert MLX arrays and the
267.75-MiB-per-layer `mx.stack` materialization that defeated the earlier
grouped-16 experiment.

Promotion evidence:

- 12/12 captured real cases exact; complete path 7.080 → 5.153 ms
  (1.3595x geometric-mean speedup);
- first full-depth session exact, 1,496.9 → 779.9 ms median;
- independent fresh-server repeat exact, 907.1 → 660.5 ms median
  (1.3734x; 1.102 → 1.514 tok/s);
- reset three-token recurrent A/B exact at every step,
  13.392 → 11.460 s (1.1687x; 0.224 → 0.262 tok/s);
- peak MLX memory 59.1996 GiB, one 267.75-MiB grouped batch, and no failed or
  short native fills.

Exact gates cover logits SHA-256, final-hidden SHA-256, all 92 expert routes,
top-five candidates, predicted tokens, hidden norms, and the recurrent token
chain. The switch explicitly rejects cache, prefetch, routed-expert capture,
profiling, non-16 top-k, and other ambiguous combinations rather than falling
back silently. Production remains unchanged unless the switch is requested.

The sustained sequence remains storage/cache-bound: later tokens spent about
1.55–1.99 s each loading colder expert records. Grouped arithmetic therefore
delivers a larger hot-token win than sustained throughput. Full results:
`benchmark_results/experiments/DIRECT_GROUPED_INGESTION_RESULTS_2026-07-29.md`.

### Sustained direct-grouped throughput (July 30)

A fresh warm-server process completed 64 genuine autoregressive tokens through
all 93 layers with direct grouped ingestion. The one-time 55.54-GiB residency
build was excluded. Total token time was 228.750 s: **0.2798 token/s average**
and **3.544 s median latency (0.2822 token/s)**. p90/p95/p99 were
3.815/3.867/4.005 s. The 7.493-s first token was the maximum and included
first-use compilation/startup; tokens 2–64 averaged 3.512 s (0.2847 token/s).
This is now the representative sustained headline. The 1.514 token/s result
is a hot single-token diagnostic, not average throughput.

Evidence:
`benchmark_results/direct_grouped_sequence64_fresh_2026-07-30.json` and
`benchmark_results/DIRECT_GROUPED_SEQUENCE64_RESULTS_2026-07-30.md`.

### Cold-path consultation follow-up (July 29)

Three exact candidates were measured and removed after rejection:

- expert-only `F_NOCACHE`: 47.428 → 104.977 s for eight tokens (0.4518x);
- native fill / lazy graph overlap: 32.011 → 31.864 s (1.0046x);
- intra-layer 8/4/2-expert chunk pipelines: 0.8571x/0.6014x/0.3750x.

The OS page cache is essential, independent graph-build work is too small to
hide retrieval, and smaller reads lose more throughput than they overlap.

Position-major grouped routed-expert compute was the positive result. Twelve
real cases remained exact at 2/3/4 positions with median speedups of
1.2066x/1.2981x/1.3313x. Four groups of three consecutive real-token routes
were also exact, with a 1.7278x median isolated compute speedup. This excludes
weight preparation and is not a token-level claim. Production use requires
capturing layer-entry hidden and KDA/MLA recurrent states, batching only
independent work, then replaying causal state updates in exact order.

Evidence is under `benchmark_results/experiments/`, including
`POSITION_MAJOR_EXACTNESS_RESULTS_2026-07-29.md`.

### July 29 dead ends — do not retry unchanged

- Allocator-cache retention: 0.981x, rejected.
- Exact KDA multistream projections: 4.1% slower, rejected.
- Async layer evaluation: an initially noisy apparent win became 1.1% slower
  in a clean repeat; its production flag was rolled back.
- Cached whole-shard mmap: fast only when registration was excluded, while
  four shards charged MLX roughly 62.9 GiB.
- Sixteen selected-record mmaps: 2.86x slower due per-record Metal
  registration.
- One whole-shard mmap per operation: about 30x slower because first GPU use
  paid roughly 1.15 s of deferred page-table/resource work.
- Persistent native read workers: only 0.76% faster median fill with slightly
  worse p90; spawn-per-fill stays enabled.
- Generic grouped experts with `mx.stack`: exact but 1.3% slower full-depth;
  superseded by direct grouped ingestion.
- Custom fused Metal gate/up/SiLU: maximum absolute difference
  `4.76837158203125e-7`, rejected as non-lossless.

Machine-readable evidence is under `benchmark_results/experiments/`, including
the two full-depth grouped sessions, recurrent sequence, mmap geometries,
async repeat, allocator-cache A/B, KDA multistream A/B, and persistent-worker
A/B.

### Direct external-buffer MLX ingestion (Codex + Claude Code, July 28, 2026)

The warm runtime now defaults to a native, capability-detected expert reader
installed in `.venv312`. It performs one exact `pread` per selected
17,547,264-byte expert directly into a 16-KiB-aligned buffer, exposes the six
fixed tensor regions to MLX without a payload copy, and retains the legacy
Python/NumPy path as an explicit lossless fallback. Sixteen buffers are
reused through a thread-safe bounded pool, retaining 280,756,224 bytes.

The decisive six-pair, attention-reset, full-depth interleaved A/B is
`benchmark_results/external_expert_ingestion_full_depth_pool_2026-07-28.json`.
Every pair had identical final-logit SHA-256, all 92 routed-expert selections,
predicted token, and final hidden norm. Steady medians were 1.8391 s/token for
the legacy path and 1.7069 s/token for the external path (1.0775x). Expert
loading fell from 766.1 to 435.1 ms (1.7605x). The final native counters
reported 16 system allocations, 8,816 pool hits, 0 copied arrays, 0 short
reads, and 0 live external bytes.

Claude Code independently authored the adversarial test lane; Codex reviewed
it and ran all 24 tests in both normal and 500-iteration stress modes. The
suite covers real/synthetic exact bytes, shapes, multiple layers/experts,
invalid reads, ownership and derived-view lifetime, same-FD concurrency,
exact expert/routed-MoE outputs, diagnostics, and leaks. Build and validation
commands are in `DIRECT_MLX_INGESTION_TESTS.md`; the implementation contract
is in `DIRECT_MLX_INGESTION_SPEC.md`.

### Atomic bottleneck analysis (Codex, July 28, 2026)

Router follow-up corrected an important timing attribution. The historical
`router_ms` boundary includes lazy upstream execution because routing's
`mx.eval` is the first barrier after attention, Attention Residual, and the
post-attention norm. A steady full-depth diagnostic split 754.1 ms into
693.2 ms upstream synchronization and only 60.0 ms of actual routing
(54.2 ms gate matmul/sigmoid and 5.8 ms total selection/readback/bookkeeping).
Control and diagnostic runs had exact logits hashes and all routes. Router
optimization is therefore deprioritized; the next target is the upstream
attention/residual graph. Details:
`benchmark_results/ROUTER_BOTTLENECK_ANALYSIS_2026-07-28.md`.

The follow-on attention profile found that layers 1–92 contain 68 KDA and
24 MLA layers (MLA every fourth layer starting at 3, plus layer 92). Internal
barrier profiling ranks KDA's five large Q/K/V/output-gate/output projections
as 82.8% of KDA diagnostic time. MLA is likewise projection-bound at current
1–4-token contexts: its score, softmax, and value-reduction core is only 4.5%
of MLA diagnostic time. See
`benchmark_results/KDA_MLA_BOTTLENECK_ANALYSIS_2026-07-28.md`. Internal rows
are ranking diagnostics, not additive production latency, because each
diagnostic barrier disables normal MLX fusion/overlap.

`benchmark_results/BOTTLENECK_ANALYSIS_2026-07-28.md` now reconciles a new
fixed-record expert-transfer microprofile with fresh full-depth generation.
On a page-cache-hot 16-expert layer, parallel `pread` takes 3.410 ms, NumPy
view construction 0.0425 ms, NumPy-to-MLX construction 13.985 ms, and the
following `mx.eval` 0.0994 ms. Thus MLX ingestion is 79.75% of isolated hot
expert loading; Python/NumPy metadata is negligible. Five disjoint
first-touch/cache-bypassed selections measured 20.694–24.251 ms `pread`
wall time and 14.684–15.815 ms MLX construction.

A fixed 267.75-MiB reusable layer arena with one MLX allocation reproduced
all expert outputs exactly but was 3.8% slower overall because fixed-offset
MLX views made first kernel use slower. Zstd reduced real packed experts by
only ~10.2% and took ~63.3 ms/expert to decompress, so compression is not a
viable hot-path solution.

A fresh resident server (55.5373 GiB, 120.6-s build) ran eight full-depth
tokens; after resetting attention state and warming the page cache, the
identical chain averaged 3.715 s/token: 1.531 s in the production expert-load
timer and 2.183 s elsewhere. Consequently, storage optimization alone cannot
approach 0.1 s/token. The current 79.593-GiB stored-weight traffic has a
read-only ideal floor of 139 ms even at the M5 Max's advertised 614 GB/s,
before activations, writes, commands, arithmetic, or SSD misses. The report
prioritizes direct external-buffer MLX/Metal ingestion, fixed-offset batched
MXFP4 kernels, and exact batching/speculative verification for amortized
throughput.

### Lossless hot-path optimization update (Codex, July 28, 2026)

The production warm path now includes all of the following, each retained only
after exact-logit/full-route validation:

- MLX's native MXFP4 expert matmul and 92 batched expert materialization
  barriers instead of 1,472 per token.
- MLX allocator-cache clearing once per token instead of once per layer.
- Process-cached shard headers, router-correction arrays, immutable layer
  bundles, expert-name lists, and coalesced-read plans.
- Fused attention/expert-load stage barriers.
- Sixteen parallel expert readers, with each selected expert's six tensors
  coalesced into one exact `pread`.
- Overlap of routed-down/shared-expert computation with selected-expert I/O.
- Exact partial top-N selection with a full-sort fallback for all tie cases;
  top-candidate softmax divides only returned candidates and reuses its
  exponential buffer while reproducing historical probabilities exactly.
- Warm-start logging is collapsed from roughly 800 per-tensor lines to
  one useful update per resident GiB. A controlled warm-filesystem comparison
  measured 124.4 seconds verbose versus 123.17 seconds compact (~1.0%), with
  the same 55.54-GiB resident set. An earlier 130.2→123.2 comparison included
  cache-temperature effects and is not used as the causal estimate.

The strongest adjacent recurrent A/B wins were stage-barrier fusion
(14.757→11.081 s, 1.33x), coalesced expert reads (10.473→7.212 s, 1.45x),
cached read plans (7.848→7.000 s, 1.12x), and static-MoE overlap
(8.314→6.235 s, 1.33x). These are not additive because they attack overlapping
parts of the same path. Peak Metal allocation remains about 59.20 GiB under a
62-GiB guard. The test suite is 83/83.

Rejected experiments are documented so they are not accidentally enabled:
application expert cache, cross-layer prefetch, 32 read workers, mmap reads,
batched expert compute, global batched reads, per-expert compute pipelining,
compiled attention, explicit attention-state materialization, cached float32
router gates, diagnostics-lite recurrent execution, entry/exit bundle or
barrier fusion, Darwin `F_RDADVISE`, DLPack conversion, explicit-stream
worker conversion, batched KDA q/k normalization, and file-ordered expert
submission were exact-but-slower or neutral. Compiled attention was removed
because it was non-identical.

Warm-protocol configuration counters now include the command name; `ping`,
`generate`, `sequence`, and `shutdown` can no longer be falsely reported as
repeats of one another.

The optional `warm_client.py ... --compact` response mode omits route
diagnostics without changing inference. On the verified four-step response it
cuts JSON from 28,476 to 3,147 bytes (88.9%).

### Preliminary quality smoke (not a full benchmark)

`benchmark_results/quality_perplexity_resident16_2026-07-28.json` scores the
first 16 teacher-forced positions of public-domain *Pride and Prejudice* at
full 93-layer depth with the production resident-8-bit, top-16, eager-MLA
configuration:

- perplexity 3.9880409; mean true-next-token log probability −1.3833001;
- true next token was top-1 on 13/16 positions (81.25%);
- first position includes residency build (121.697 s); the following 15
  positions average 5.201 s and median 3.850 s (3.233–11.703 s);
- peak Metal allocation 59.1996 GiB;
- the one matching position retained from the cold BF16 calibration is close:
  resident log-probability −10.2940 versus BF16 −10.2908, with the same top-1
  token 220.

Do not generalize the 3.988 figure to corpus quality: 16 adjacent tokens are
small and highly correlated, and there is no complete BF16/reference run.
This establishes that quality measurement works E2E and provides an
encouraging smoke signal, not a final accuracy claim.

**Also as of July 28, 2026, the implementation has been checked against
Moonshot's own reference implementation and found faithful** (see
"Correctness, July 28, 2026" immediately below) — this changes the project's
standing from "produces plausible output" to "verified against the
original," with one documented dtype gap and one component (KDA) that could
not be checked numerically.

## Correctness, July 28, 2026: verified faithful to Moonshot's reference implementation

Until this date, every fidelity check in this project compared our output
against our OWN earlier baseline, which cannot catch a bug present in the
original implementation. Moonshot's reference implementation was found
inside the downloaded checkpoint cache, previously unread:
`$K3_CACHE_DIR/modeling_kimi_linear.py`
(51 KB) is the TEXT model, and
`$K3_CACHE_DIR/modeling_kimi_k3.py`
(53 KB) is the VISION wrapper around it. An earlier agent, working without
the reference, wrongly assumed no reference existed and guessed at two
tensors as a result; the audit below checks those guesses against the real
reference and finds them correct.

**Code audit — every component checked, all match:** SiTU activation
(`beta * tanh(gate/beta) * sigmoid(gate)`, `up` transformed by
`linear_beta * tanh(up/linear_beta)`, config confirms
`activation_situ_beta=4.0`, `activation_situ_linear_beta=25.0`); the MoE
router (float32 logits, sigmoid not softmax, `e_score_correction_bias` added
for selection only while returned weights come from the unbiased scores,
renormalized with `+1e-20`, grouped routing correctly skipped since
`num_expert_group=1`); Attention Residual `_apply_attn_res` (scores from
RMS-normalized entries, weighted average over the UN-normalized ones,
`norm.weight * proj.weight` fused into one score vector);
`output_attn_res_norm`/`output_attn_res_proj` (the reference's
`_apply_output_attn_res` calls the same `_apply_attn_res` helper — our
inference-based handling of this, made before the reference was found, was
correct); KDA (q/k L2 normalization, beta through sigmoid,
`gate_lower_bound = -5.0`, full-rank output gate, sigmoid-gated RMS output
norm, `A_log` padded to 128 entries for 96 real heads); and MLA (low-rank q
and kv projections, kv_lora_rank(512)/rope(64) split, per-head broadcast of
the rotary slot, `q_head_dim**-0.5` scaling, sigmoid output gate, no rotary
rotation anywhere, confirming `mla_use_nope: true`).

**Numerical validation with real weights**, reference logic transcribed and
run in NumPy since the reference's own imports need CUDA/Triton
(`benchmark_results/reference_numerical_validation_2026-07-28.json`):

| component | fp32 vs reference | our native fp16 |
|---|---:|---:|
| SiTU | 8.1e-8 | 6.5e-4 |
| MoE router | 8.6e-8, expert SETS identical | 2.4e-6 |
| Attention Residual | 6.2e-8 | 2.9e-4 |
| MLA | 2.7e-6 | 5.3e-4 |

All fp32 errors are float accumulation noise. **KDA could NOT be validated
numerically** — the reference delegates it to CUDA/Triton kernels, and no
CPU-runnable transcription of it exists. This is a real, still-open
limitation, not a pass.

**One known difference:** the reference upcasts activations to float32 and
casts back; we compute in float16. Measured cost is roughly 1e-4 to 1e-3
relative per component (see table above). Interpretation, not measurement:
this is a plausible contributor to the 5-layer tail-expert divergence seen
under 8-bit non-expert weight residency
(`benchmark_results/quantized_matmul_direct_2026-07-28.json`), and the
reference's production dtype is likely bf16 rather than fp16, so real
reference rounding may differ from what is measured here. Full detail and
the two negative-result experiments run this same day are in
`benchmark_results/README.md` under "July 28, 2026: implementation verified
faithful to Moonshot's reference" and the two sections following it.

## Two negative results, July 28, 2026 — do not retry these without a new idea

Both are bit-identical to the unmodified baseline and both are slower. Full
numbers are in `benchmark_results/README.md`, "July 28, 2026: two negative
results — both bit-identical, both slower."

- **Cross-layer expert prefetch: 1.47x SLOWER** (7,550 ms baseline vs
  11,071-12,033 ms with prefetch). Prediction accuracy was only 32-43.5%
  against roughly 77% reported in the literature (Fate, arXiv 2502.12224);
  interpretation, not measurement: K3's 896 experts per layer, versus the
  8-64 in the models that literature figure came from, plausibly makes
  cross-layer prediction categorically harder here.
- **Expert cache: 0.94x and 0.91x — slower** (8 GiB: 8,526 ms off vs 9,042 ms
  on; 16 GiB: 18,696 ms off vs 20,519 ms on, cache-fill run excluded).
  Interpretation, not measurement: the OS page cache already serves expert
  bytes at an effective 7.1 GiB/s, above the measured 3.22 GiB/s sequential
  SSD read speed, so an application-level cache adds bookkeeping overhead in
  exchange for a memcpy that was already fast.

Both mechanisms were verified correct (bit-identical output at every
tested configuration); the negative result is about performance, not
correctness.

## Machine

- Apple M5 Max
- 18 CPU cores
- 128 GB unified memory
- 2 TB internal SSD
- macOS 26.5.2
- Approximately 1.3 TiB was free before downloading the probe shards

## Official model facts

Official model: <https://huggingface.co/moonshotai/Kimi-K3>

- 2.8T total parameters
- 93 transformer layers
- Layer 0 is dense
- Layers 1–92 are mixture-of-experts layers
- 896 routed experts per MoE layer
- 16 routed experts selected per token
- 2 shared experts per MoE layer
- 104B activated parameters per token
- Hidden size: 7,168
- Routed latent size: 3,584
- Routed expert internal size: 3,072
- Official checkpoint: 1,560,860,324,864 bytes, or 1.420 TiB
- 96 safetensors shards
- Routed experts use packed MXFP4 with E2M1 values and E8M0 scales
- Most non-expert weights remain BF16

## Downloaded weights

Do not download these again. They live outside the source tree:

`$K3_CACHE_DIR`

Files:

- `model-00001-of-000096.safetensors` — Layer 0, approximately 2.2 GiB
- `model-00002-of-000096.safetensors` — Layer 1, approximately 15.8 GiB

As of July 28, 2026, all 96 official shards (the full 1.42 TiB checkpoint)
have been downloaded into this same cache directory, verified complete (96
ok, 0 corrupt, 0 missing), and used to produce the full-depth token-generation
result — see "Checkpoint acquisition" and "Current interpretation" below.
The final local recheck at 17:00 EDT parsed every shard header and compared
the header-declared terminal data offset with the actual file length:
96/96 valid, 0 mismatches, 1,560,936,091,448 bytes (1.419663 TiB), 497,220
tensors. The older `verify_shards.py` command needs `$TMPDIR/k3-headers`; if that
temporary directory has expired it reports zero records and should not be
mistaken for missing model files.

The 57 MB official weight index was temporarily downloaded to:

`$TMPDIR/kimi-k3-model.index.json`

Two-megabyte header prefixes for all 96 shards were temporarily downloaded to:

`$TMPDIR/k3-headers`

The `/tmp` files may disappear after a restart. They are cheap to recreate and
contain no model payload beyond the initial header bytes.

## Exact checkpoint byte budget

Measured by parsing all 96 official safetensors headers:

| Category | Decimal GB | Percent |
|---|---:|---:|
| Routed experts | 1,446.456 | 92.670% |
| Attention | 72.404 | 4.639% |
| Shared experts | 24.310 | 1.557% |
| MoE router and latent projections | 10.637 | 0.681% |
| Embedding and LM head | 4.698 | 0.301% |
| Dense Layer 0 MLP | 1.453 | 0.093% |
| Vision tower | 0.802 | 0.051% |
| Vision projector | 0.092 | 0.006% |

By stored type:

- U8 packed routed experts: 1,446.456 GB
- BF16: 114.360 GB
- F32: 0.044 GB

Derived:

- Average packed expert: 16.734 MiB
- Sixteen selected experts across all 92 MoE layers: 24.056 GiB
- All non-expert weights: 106.547 GiB
- Approximate non-expert size if converted from BF16 to four-bit: 26.637 GiB
- Four-bit non-expert weights plus one full selected route: 50.692 GiB

This is the core feasibility finding. The always-used weights plus one full
active route can plausibly fit in 128 GB after quantizing the BF16 portion,
leaving tens of gigabytes for alternative experts, state, and working memory.

## Implemented source

Everything is under `k3_probe/`.

- `safetensor_reader.py`
  - Selective `pread` reader.
  - Reads one tensor without loading its complete 16 GB shard.
- `mxfp4.py`
  - Slow NumPy correctness decoder for K3's MXFP4 data.
- `mxfp4_metal.py`
  - Direct packed MXFP4 matrix-vector Metal kernels.
  - Scalar version: one thread per output row.
  - Parallel version: one threadgroup per output row with reduction.
- `inspect_layer.py`
  - Opens and decodes real Layer 1 Expert 0.
- `benchmark_expert.py`
  - Dense expanded-weight Metal baseline.
- `benchmark_moe.py`
  - Real Layer 1 router, latent projections, 16 experts, normalization, shared
    experts, and output projection using expanded weights.
- `benchmark_packed_metal.py`
  - Validates and benchmarks one direct packed projection.
- `benchmark_packed_expert.py`
  - Validates and benchmarks a complete direct packed expert.
- `benchmark_moe_packed.py`
  - Runs the real Layer 1 MoE path with the router's selected experts directly
    from packed bytes.
- `analyze_checkpoint.py`
  - Reproduces the complete checkpoint byte budget from shard headers.
- `benchmark_layer0_quantized.py`
  - Quantizes the dense Layer 0 MLP with `mx.quantize` and benchmarks it
    against the float16 baseline.
- `benchmark_token_window.py`
  - Runs a real token through dense Layer 0 and MoE Layers 1-9; supports
    `--quantize-mode {off,affine,mxfp4}`, `--quantize-bits`,
    `--quantize-group-size`, and `--quantize-scope {mlp,all}` to quantize
    Layer 0's weights before the run (default `off`, a verified no-op).
- `compare_route_divergence.py`
  - Compares a baseline `benchmark_token_window.py` run against others and
    reports per-layer output-L2 difference and 16-expert-ID set overlap.
- `tests/test_mxfp4.py`
  - Tests E2M1 values, scale exponent, sign bit, and nibble order.
- `tests/test_quantized_matmul_dtype.py`
  - Regression test asserting MLX's built-in quantized matmul paths agree
    with a dequantized reference, per activation dtype.
- `analyze_route_concentration.py`
  - Quantifies how concentrated real-token route weight is across the
    top-16 selected experts per layer: top-N weight fractions, single/pair
    tail fractions, and normalized entropy of the 16-way weight
    distribution.
  - `benchmark_multilayer.run_layer` gained a `top_k` parameter and now
    returns `chosen_experts` sorted descending by route weight plus a
    `route_weights` field (`benchmark_token_window.py` gained `--top-k` to
    match); `compare_route_divergence.py` gained a true top-1-by-weight
    comparison wherever both compared runs carry `route_weights`.
- `remote_safetensor_reader.py`
  - HTTP Range-request safetensors reader: fetches individual tensors
    directly from Hugging Face, mirroring `safetensor_reader.SafeTensorShard`'s
    method names and return shapes, caching headers, coalescing
    near-contiguous tensors into single requests, and falling back to a
    local `pread` once a shard finishes downloading underneath it.
- `shard_priority.py`
  - Computes a useful-work-first shard download order from the official
    weight index; reports which layers/component types each shard holds,
    the shard set needed for a forward pass through any layer K, the full
    94-shard/1,452.902 GiB text-generation set, and the vision-only shards
    text generation never touches.
- `watch_integrity.py`
  - Incrementally verifies complete shards (byte-size, header-parse,
    data-region, tensor-count, and a small spot-check read) as the live
    download completes them, without reading a growing file's tail or a
    whole multi-gigabyte shard, so it is safe to run alongside an active
    download.
- `download_shards.py`
  - Resumable parallel downloader: per-file HTTP range resume,
    retry/backoff, a free-space guard, and a `--source-ip` flag to pin the
    network interface. In active use for the full checkpoint download.
- `download_chunked.py`
  - Draft aria2c-style chunked downloader (many concurrent range requests
    per file, `os.pwrite` to fixed offsets). **UNTESTED, and unsafe to run
    alongside `download_shards.py`** — it preallocates target files to full
    size immediately, which `download_shards.py` would misread as an
    already-complete file.
- `warm_protocol.py`
  - Wire format (newline-delimited JSON request/response) and helpers shared
    by the warm server and its client.
- `warm_server.py`
  - Long-lived process: loads the 55.5 GiB resident weight set once
    (~100-204 s), then answers experiment requests one at a time over a Unix
    domain socket in about 7 s each.
- `warm_handlers.py`
  - `WarmContext`, which builds and holds the resident, GPU-quantized weight
    cache the server reuses across requests.
- `warm_client.py`
  - CLI and importable client for `warm_server.py`. Every response reports
    `run_index` and `config_run_count`, because back-to-back runs in the
    same warm process are NOT directly comparable to each other — page-cache
    warmth shifts them, so comparisons must interleave configurations.

## Decoder validation

Our MXFP4 format matches the official `compressed-tensors` implementation:

- Low nibble stores the first value.
- High nibble stores the second value.
- E2M1 magnitudes are `0, 0.5, 1, 1.5, 2, 3, 4, 6`.
- Bit 3 is the sign.
- One E8M0 scale covers 32 unpacked values.
- Scale is `2 ** (stored_byte - 127)`.

All three unit tests pass.

## Empirical results

### Dense expanded Expert 0

- Batch 1: 0.406 ms per expert
- Batch 16: 0.784 ms total, 0.049 ms per token
- CPU read/decode/expand: approximately 70–76 ms per expert

This proved the GPU math was fast and CPU expansion was the primary immediate
bottleneck.

### Direct packed projections

Scalar Metal:

- W1: 0.486 ms
- W2: 0.434 ms

Parallel threadgroup Metal:

- W1: approximately 0.230–0.240 ms
- W2: approximately 0.209–0.248 ms

Correctness relative to the dense decoder:

- Relative L2 error: approximately 0.02%
- Maximum absolute error: approximately 0.0011

### Complete packed Expert 0

Before switching the complete expert to the parallel kernel:

- Packed bytes: 17,547,264
- Cached file read: 1.637 ms
- Metal execution: 0.853 ms
- Relative L2 error: 0.0279%
- Peak Metal memory during reference validation: 142.9 MiB
- Normal packed expert residency: approximately 16.8 MiB

The source now calls the parallel kernel, but the complete-expert benchmark
needs to be rerun in the new project environment to record the improved number.

### Complete Layer 1 packed MoE path

Using a deterministic synthetic Layer 1 input and the real K3 weights:

- Real router selected 16 experts.
- Router steady calculation: 1.478 ms
- Latent down projection: 0.411 ms
- Read and transfer all 16 packed experts: 45.07 ms
- Compute all 16 selected experts: 36.344 ms
- Routed normalization and up projection: 10.089 ms
- Shared expert compute: 3.053 ms
- Output shape: 7,168
- Output was finite and ranged approximately from -9.63 to 10.00

The chosen expert IDs were:

`773,680,356,609,567,386,838,109,148,366,806,553,575,423,279,156`

These measurements include Python dispatch and frequent cache clearing. They
are not the final optimized speed.

### Dense Layer 0 MLP quantization sweep

`k3_probe/benchmark_layer0_quantized.py` quantized the dense Layer 0 MLP
(1,453,326,336 fp16 bytes) with `mx.quantize` and compared it against the
float16 baseline across seven configurations (MXFP4 and affine, 4-bit and
8-bit, group sizes 32 and 64, and mixed-precision `down_proj`). Full numbers
are in `benchmark_results/README.md` under "Dense Layer 0 MLP quantization
sweep." In short: every configuration was faster than float16 because the
dense MLP is memory-bandwidth bound, plain affine 4-bit was as accurate as
MXFP4 or more so, and 8-bit affine was about an order of magnitude more
accurate per byte than any 4-bit configuration.

**MLX MXFP4/float16 trap — historical, fixed upstream in MLX 0.29.4.** In MLX
0.29.3, `mx.quantized_matmul(..., mode="mxfp4")` silently returned numerically
garbage output — roughly 4,500x too large in relative L2 — when the
activation array was float16. bfloat16 activations gave 0.0017 relative L2
against a dequantize-and-multiply reference; float32 activations were exact.
The weight dtype did not matter, and `mx.dequantize(mode="mxfp4")` was always
correct. This project's `load_bf16` helper casts both weights and activations
to float16, which is why the first MXFP4 measurement here recorded a
meaningless 3.34 relative L2; the SiTU activation's tanh saturation (4.0 and
25.0 clamps) hid the overflow and made it look like a plausible-but-bad
number rather than an obvious blowup. `benchmark_layer0_quantized.py`
defaults to bfloat16 activations in MXFP4 mode and float16 in affine mode,
and exposes `--activation-dtype` to override it — that default is kept even
though the bug is fixed, since it costs nothing and remains correct either
way. `k3_probe/tests/test_quantized_matmul_dtype.py` regression-tests this
against a dequantized reference. The project's own custom Metal kernels in
`mxfp4_metal.py` were never affected — this was a bug in MLX's built-in path,
not in the MXFP4 format.

**Resolution, July 28, 2026:** the bug is fixed in MLX 0.29.4 and later
(root cause: `mlx/ops.cpp` promoted non-affine-mode output to float32 via
`promote_types(x.dtype(), bfloat16)` while passing the raw float16 buffer
through unconverted; fixed by MLX commit `ec72b44417`). Confirmed directly:
the repro's relative L2 went from 1.561588 (wrong) under MLX 0.29.3 to
0.000316 (correct) under MLX 0.32.0, the version this project now runs under
`.venv312`. The regression test above still passes and its history is left
in place; this bug no longer occurs in the project's current environment. See
"Environment migration, July 28, 2026" below.

This section's open question — whether Layer 0 quantization changes
downstream router decisions — has since been answered: it does, at 4-bit.
`benchmark_token_window.py` gained `--quantize-mode {off,affine,mxfp4}`,
`--quantize-bits`, `--quantize-group-size`, and `--quantize-scope {mlp,all}`
(default `off`, verified to reproduce the original BF16
`bos_layers0-9_2026-07-27.json` run exactly). `compare_route_divergence.py`
compares a baseline run against others and reports per-layer output-L2
difference and 16-expert-ID set overlap. Full numbers are in
`benchmark_results/README.md` under "Layer 0 quantization versus downstream
router decisions." In short, on the real BOS token through dense Layer 0 and
MoE Layers 1-9: affine 8-bit group=64 (MLP only, and MLP+attention) preserved
every one of the 16 selected experts in all nine downstream layers. Affine
4-bit group=64 (MLP only) flipped one expert out of 16 in two of the nine
layers; 4-bit with attention also quantized flipped one expert in one layer.
Final Layer 9 output L2 moved by under 0.05% in every configuration, so an
output-magnitude check alone would have called all four configurations safe —
the route comparison is what exposed the 4-bit divergence. This is one token
and one quantized dense layer out of 93, so it does not establish that 4-bit
is unsafe in general, only that it is not yet shown to be route-stable.
Also, the recorded `chosen_experts` is an unordered top-16 set (NumPy
`argpartition` does not rank beyond the pivot), so whether the top-1 expert
itself changed cannot currently be determined; `compare_route_divergence.py`
uses set overlap as the best available proxy.

### Route concentration and top-k truncation

`analyze_route_concentration.py` and the top-k-truncation sweep answer the
open question directly above: `benchmark_multilayer.run_layer` now returns
route weights and expert IDs sorted by descending weight, so
`chosen_experts[0]` is a true top-1-by-weight expert rather than an unordered
set member. Full numbers are in `benchmark_results/README.md` under "Route
concentration and top-k truncation." In short, on the real BOS token through
Layers 1-9: real-token routing is nearly flat (normalized entropy 0.973 of a
maximum 1.0), with the top 4 of 16 experts carrying 38.6% of route weight and
the single lowest-weighted expert carrying 4.2%. Truncating top-k with
weight renormalization left the top-1 expert unchanged at every k down to 4,
and the count of downstream layers (of 9) with a changed expert set rose
monotonically as k fell: 0 at k=15, 0 at k=14, 1 at k=12, 3 at k=8, 4 at k=6,
7 at k=4. This is one token, one position, with no prior attention state,
across 9 of 92 MoE layers — whether the near-flat entropy generalizes to
other tokens and later layers is unknown.

### On-demand remote tensor reading

`remote_safetensor_reader.py` fetches individual tensors from Hugging Face
over HTTP Range requests instead of local `pread`. Full numbers are in
`benchmark_results/README.md` under "On-demand remote tensor reading." In
short: verified byte-identical to local reads for 11 tensors plus a
96-tensor batch, with a full header comparison matching exactly for all
5,427 tensors across shards 1 and 2 combined. A 16-expert bundle (96
tensors, 267.75 MiB) coalesced into exactly 16 Range requests with 0.0%
padding overhead at 80-89 MiB/s while competing with the bulk download.
Non-expert weight total recomputed from real headers: 106.55 GiB, confirming
the earlier estimate. Interpretation, not measurement: a full forward pass
needs the non-expert weights plus only the experts each router actually
selects, roughly 130 GiB rather than the full 1.42 TiB — a first token is
reachable without the complete checkpoint on disk.

### Checkpoint layout and integrity

`shard_priority.py` confirmed from the official weight index that each of
the 93 layers lives entirely within one shard (shard N+1 holds layer N, no
layer split across shards), with shard 94 holding embedding/final-norm/LM
head and shards 95-96 holding the vision tower and projector (never needed
for text generation). Full numbers are in `benchmark_results/README.md`
under "Checkpoint layout and integrity tooling." Total checkpoint 1,453.735
GiB across 96 shards; text generation needs 94 shards / 1,452.902 GiB.
`watch_integrity.py` found 14 shards ok, 0 corrupt, 24 in progress, and 58
missing as of the check, all 14 complete shards passing byte-size,
header-parse, data-region, and tensor-count checks.

## Checkpoint acquisition

`download_shards.py` is the resumable parallel downloader in active use:
per-file HTTP range resume, retry/backoff, a free-space guard, and a
`--source-ip` flag to pin the network interface. `download_chunked.py` is an
unvalidated draft alternative (many concurrent range requests per file,
`os.pwrite` to fixed offsets) — **it is UNTESTED and must not run alongside
`download_shards.py`**, because it preallocates target files to full size
immediately, which `download_shards.py` would misread as already complete.

Measured throughput findings, recorded because they cost real time to
discover:

- The initial ethernet path delivered only 9.9 MiB/s, versus 86.5 MiB/s over
  WiFi. After the user re-cabled directly to the router, ethernet delivered
  88.8 MiB/s and the full download sustained approximately 103 MiB/s.
- Concurrency beyond 12 workers gave no gain: 12 workers measured
  103.1 MiB/s, 24 workers measured 103.4 MiB/s.
- ModelScope hosts the same repo but served only 3.9 MiB/s from New York.

**Unresolved, not concluded:** whether ~103 MiB/s is Hugging Face-side
metering or the line's own ceiling. The evidence is genuinely mixed. One
test showed a second source adding 13.2 MiB/s with no Hugging Face
degradation (total 116.3 MiB/s, implying headroom); a later test with 24
Hugging Face workers starved a concurrent Ookla speed test down to
1.08 MiB/s (implying saturation). Both `networkQuality` (653 Mbps) and Ookla
standalone (567 Mbps) reported capacity below the 824 Mbps sustained in
practice, so single-endpoint speed tests were shown to be unreliable on this
line.

The full 96-shard checkpoint finished downloading at 01:41 on July 28, 2026,
at a sustained ~102 MiB/s, and was verified complete before being used for
the full-depth generation run (see "Current interpretation" below).

## Correction, July 27, 2026: MLA cache is float32 not float16 (2x), RoPE question resolved

A measurement error was found and corrected in the attention-state budget and
the compressed-latent-cache comparison. Full numbers, arithmetic, and the
corrected context-length table are in `benchmark_results/README.md` under
"Correction, July 27, 2026"; the corrected JSON is in
`benchmark_results/attention_state_budget_2026-07-27.json` and
`benchmark_results/mla_latent_cache_2026-07-27.json` (both edited in place,
original wrong figures kept alongside under `*_original_uncorrected` keys);
full evidence is in `benchmark_results/mla_correctness_investigation_2026-07-27.json`,
reproducible via `k3_probe/investigate_mla_correctness.py`.

In short: the MLA key/value cache was recorded as 61,440 bytes/token/layer
assuming float16. Measured directly on real weights, it is actually 122,880
bytes/token/layer (float32) — `kda.rms_norm()` unconditionally upcasts to
float32, and that upcast propagates through `kv_b_proj` and the running
`mx.concatenate` cache regardless of the state's declared dtype. This is a
units/measurement correction, not a numerical-correctness bug — the
attention math itself is unaffected. The compressed-latent cache
(`k3_probe/mla_latent.py`) turned out to be undercounted too, by 1.889x
rather than 2x (its `k_rot` component never touches `rms_norm` and stays
float16, so the latent cache is mixed-dtype, not uniformly float32); net
effect, the true compression ratio (56.47x) is slightly *better* than
previously reported (53.33x), not worse. Under the corrected figures, an
uncompressed (eager) KV cache exceeds the machine's expert-cache headroom
budget by 32K context tokens; the compressed-latent cache stays well under
budget through 128K.

Also resolved, so it is not re-investigated: K3's MLA layers are trained
with no rotary position embedding by design (`mla_use_nope: true`, no
`rope_theta` in config; confirmed by the Kimi-Linear authors, mlx-lm PR
#853, and SGLang). `mla.py`'s lack of `cos`/`sin` is correct, and no prior
full-attention result in this document is invalidated by it. Position
enters the model through the interleaved KDA layers.

## Current interpretation

The project is viable as a serious research runtime, and as of July 28, 2026
it produces real model output.

The central result is that a full 93-layer forward pass through the complete
official checkpoint — layers 0-92, the final norm, and the LM head — has
produced a valid top-1 prediction, on four separate single input tokens (BOS
token 163584, plus tokens 1000, 5000, and 20000). Full details, all four
results, timings, and memory are in `benchmark_results/README.md`, "July 28,
2026: first full-depth token"; the JSON is
`benchmark_results/first_token_full_depth_2026-07-27.json` and the three
`benchmark_results/extra_token_*_full_depth_2026-07-27.json` files. All four
predictions are linguistically plausible and distinguishable from one another
in ways that track their inputs (a line-terminator token predicts
indentation, a word fragment predicts function words, a noun predicts
plausible continuations), and all differ sharply from the earlier 12-layer
truncated plumbing test's unrelated fragments. This is strong evidence, not
proof beyond doubt, that the complete path is correct end to end: selective
reads from the 1.42 TiB checkpoint, direct MXFP4 routed-expert computation,
real routing across 92 MoE layers, both KDA and MLA attention, the Attention
Residual structure, the final norm, and the LM head.

That original result did not establish multi-token decoding, but the warm
server now does: it threads per-layer KDA/MLA state and has produced a real
four-step sequence. No quality benchmark has yet been completed, so nothing
here establishes perplexity or task accuracy. Retain the 72–80 seconds/token
number only as the cold, non-resident reference; it is no longer the current
serving speed. The warm path occupies 55.54 GiB resident and about 59.20 GiB
peak, and its step time varies materially with expert-route/page-cache state.

Beyond the new full-depth result, the following were already established and
remain true:

1. Official K3 weights can be selectively read.
2. Official K3 MXFP4 experts can be decoded correctly.
3. A real routed expert runs directly from packed bytes on Metal.
4. K3's real router chooses 16 experts and the complete Layer 1 MoE path runs.
5. The active packed route is only about 24 GiB across the entire model.
6. Kimi Delta Attention, MLA (full) attention, and Attention Residuals across
   layer blocks are implemented and have now been exercised through all 92
   MoE layers, not just an isolated layer window.
7. The full 1.42 TiB, 96-shard checkpoint has been downloaded and verified
   complete: 96 ok, 0 corrupt, 0 in progress, 0 missing.

The main remaining problems are:

- Extend the 16-position quality smoke to a representative corpus and trusted
  reference.
- Reduce the remaining attention/router synchronization and expert I/O
  without changing floating-point order.
- Package prompt tokenization and a user-facing streaming generation loop
  around the proven warm protocol.
- Measure explicitly separated cold-SSD and OS-page-cache-warm regimes.
- ~~Build asynchronous expert prefetch and a real cache.~~ Tried and measured
  slower than baseline at every tested configuration — see "Two negative
  results, July 28, 2026" above. Do not retry without a new idea.

## Immediate next steps

The full 93-layer path now runs and produces a valid prediction (see
"Current interpretation" above and `benchmark_results/README.md`, "July 28,
2026: first full-depth token"), and the implementation is now verified
faithful to Moonshot's reference (see "Correctness, July 28, 2026" above).
Two previously plausible speed ideas — cross-layer expert prefetch and an
application-level expert cache — have both been tried and both measured
slower than the baseline at every tested configuration (see "Two negative
results, July 28, 2026" above); do not retry either without a genuinely new
idea about why it would behave differently here. Current priority order, and
why this order:

1. **Extend quality measurement — only a smoke result exists.** The
   16-position resident result above is encouraging but too small and lacks a
   complete trusted baseline. Every other accuracy-adjacent claim (whether 4-bit
   quantization or reduced top-k is route-stable — see "Layer 0 quantization
   versus downstream router decisions" and "Route concentration and top-k
   truncation" in `benchmark_results/README.md`) is a proxy on one token's
   routing, not a quality measurement. This needs a trusted baseline to
   compare against — the BF16/top-k=16 reference configuration does not fit
   in memory, so a slow streaming reference mode (weights read from
   disk/network layer by layer rather than held resident) is required
   first.
2. **Profile and optimize attention/router synchronization.** After the
   accepted I/O and overlap work this is the dominant measured bucket.
   Whole-step `mx.compile` was tried and rejected because it changed exact
   output; any follow-up must preserve operation order or pass the same
   exact-logit gate.
3. **Revisit the fp16-vs-fp32 activation question.** The reference upcasts
   activations to float32 and casts back; this runtime computes in float16.
   Measured cost is roughly 1e-4 to 1e-3 relative error per component (see
   "Correctness, July 28, 2026" above), and it is flagged there as a
   plausible contributor to the 5-layer tail-expert divergence seen under
   8-bit non-expert weight residency
   (`benchmark_results/quantized_matmul_direct_2026-07-28.json`). Whether
   selectively upcasting (all layers, or only the divergence-prone ones) is
   worth its cost, and whether the reference's true production dtype is
   bf16 rather than fp16, are both still open.

Still open, lower priority than the three above: add a polished prompt-facing
CLI on top of the already verified multi-token warm sequence, and wire in the
MLA latent-cache fix as the default caching path (the corrected measurements
in "Correction, July 27, 2026" show `k3_probe/mla_latent.py` is measured and
correct — 56.47x compression, staying under 6.9 GiB even at 128K context,
versus the eager cache going negative on expert-cache headroom by 32K — it
has not yet been wired in as the default).

## Environment setup

From this directory:

```bash
cd $REPO_ROOT
python3 -m venv .venv312
.venv312/bin/pip install -r k3_probe/requirements.txt
```

Run tests:

```bash
PYTHONPATH=k3_probe .venv312/bin/pytest -q k3_probe/tests
```

Run the next packed expert benchmark:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/benchmark_packed_expert.py \
  --expert 0 --warmup 10 --iterations 100
```

Run the packed Layer 1 MoE path:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/benchmark_moe_packed.py
```

Reproduce the full checkpoint budget if `$TMPDIR/k3-headers` still exists:

```bash
.venv312/bin/python k3_probe/analyze_checkpoint.py $TMPDIR/k3-headers
```

See "Environment migration, July 28, 2026" below for why `.venv312` is now
the default environment and why `.venv` is deliberately kept alongside it.

## Environment migration, July 28, 2026

The project's default environment changed from `.venv` to `.venv312` on this
date. Both virtualenvs still exist on disk; neither has been deleted.

| | `.venv` (previous default) | `.venv312` (current default) |
|---|---|---|
| Python | 3.9.6 | 3.12.13 |
| MLX | 0.29.3 | 0.32.0 |
| NumPy | 2.0.2 | 2.5.1 |
| pytest | (not separately recorded) | 9.1.1 |
| tiktoken | (not separately recorded) | 0.13.0 |
| safetensors | (not separately recorded) | 0.8.0 |
| requests | (not separately recorded) | 2.34.2 |
| huggingface_hub | (not separately recorded) | 1.25.1 |

**Why the switch happened.** `.venv` had been pinned at MLX 0.29.3, five
minor MLX versions and roughly nine months behind current. That version
carries the `mx.quantized_matmul(mode="mxfp4")` bug described above (garbage
output for float16 activations), which is fixed in MLX 0.29.4 and later. The
project moved to `.venv312` (Python 3.12.13, MLX 0.32.0) to run on a
supported, current MLX release rather than continuing to route around a
fixed upstream bug.

**Validation performed before switching the default:**

- Full test suite: 35 passed under `.venv312`, zero failures, zero skips —
  identical result to `.venv`.
- The mxfp4/float16 repro: relative L2 0.000316 (correct) under `.venv312`
  versus 1.561588 (wrong) under `.venv`, confirming the fix.
- Full-depth BOS top-5 output tokens match the previously recorded baseline
  under `.venv312`.
- `final_hidden_l2` identical to 16 significant digits between the two
  environments (275.2345886230469 in both).

**Honest finding: the switch delivered no measurable performance benefit for
this workload.** First-token time: 83.466 s new vs 83.518 s old. Second-token
time: 15.303 s new vs 15.980 s old (about 4% difference, within noise).
Active Metal memory: 55.541 GiB, identical in both. Peak Metal memory:
62.103 GiB, identical in both. The upgrade's value is currency and
correctness (running a version where the mxfp4 bug is fixed), not speed.

**Numerics are unaffected.** Because `final_hidden_l2` matches to 16
significant digits and the full-depth top-5 tokens match, no benchmark result
recorded before this date needs to be re-run or re-validated on account of the
environment change.

### `.venv` is deliberately retained — do not delete it

`.venv` (Python 3.9.6, MLX 0.29.3) stays on disk on purpose:

- Every measurement recorded in this document and in
  `benchmark_results/README.md` before July 28, 2026 was produced under
  `.venv`. It is the only environment that reproduces those results exactly
  as recorded.
- It is the only way to bisect against the old MLX build if some future
  discrepancy is ever traced back to the MLX upgrade.
- Python 3.9 is the reason `.venv` was pinned to MLX 0.29.3 in the first
  place: MLX dropped Python 3.9 support at some point after that release, so
  a Python-3.9 environment could never pick up a newer MLX. That is how the
  project ended up nine months behind without anyone noticing until this
  migration — the pin was a side effect of the Python version, not a
  deliberate choice to stay on old MLX.

## External helpers

## Routed-expert experiment harness

`k3_probe/experiments/` now provides a correctness-first, isolated
routed-expert harness. It captures real post-`routed_down` latent vectors,
ordered routes/scores, reference outputs, and exact checkpoint-relative
expert tensor references as verified JSON+NPZ cases. The loader materializes
only those 16 experts once, outside correctness repetitions and timing.

Candidates use one stable interface and immutable registry metadata.
Unsupported implementations skip explicitly; raw NPZ inputs and silent
fallbacks are rejected. Correct candidates run under an exclusive GPU lock
with synchronized ABBA timing, configuration sweeps, provenance-rich JSON,
and strict promotion rules. See `k3_probe/experiments/README.md`.

The synthetic seam plus the first real experiment passed on 2026-07-29:
12 content-addressed cases captured layers 33, 44, 47 and 61 over three
consecutive tokens. Production replay was bit-exact and deterministic for all
12 cases. Two independent 1,200-sample sessions measured 0.9465 ms and
0.9494 ms median (0.30% drift). The full regression suite now has 179 passing
tests and 28 feature-gated grouped-QKV skips.

The synchronization-delimited stage diagnostic ranks gate/up first (6.6471 ms
median), then down (1.4931 ms), activation (0.8127 ms), route weighting
(0.2917 ms) and ordered combination (0.2334 ms). Do not interpret those as
shares of the intact 0.95 ms production graph: forced barriers inhibit MLX
scheduling and make the stage total 10.8901 ms. There are 48 logical
quantized matmuls per case, but actual Metal dispatch count is not available
because MLX exposes no counter and this machine has Command Line Tools without
Xcode's `xctrace`. See
`benchmark_results/experiments/ROUTED_EXPERT_BASELINE_2026-07-28.md`.

No Metal candidate has been written. The next gate is candidate A
(gate + up + SiLU), swept at 32/64/128 rows per threadgroup. It must remain
bit-exact on all 12 cases and improve isolated median by at least 10% before
any full-layer integration.

Update, 2026-07-29: the hand-written grouped gate/up/SiLU Metal candidate was
built and rejected before timing. Rows-per-threadgroup 32, 64 and 128 all
produced the same deterministic maximum absolute difference
(`4.76837158203125e-7`), so none satisfied strict exactness. A separate
candidate grouping all 16 experts through MLX's native MXFP4 Metal primitive
was exact on all 12 cases and measured 1.386x and 1.436x faster in two clean
1,200-sample sessions. It is harness-only and not production-ready: stacked
weights duplicate 0.2615 GiB per active layer and require bounded lifetime or
direct stacked ingestion before full-layer testing. See
`benchmark_results/experiments/GROUPED_GATE_UP_RESULTS_2026-07-29.md`.

Full-depth follow-up: the grouped-16 candidate stayed exact across four
interleaved full-depth pairs but did not transfer its harness speedup. Scalar
production measured 1,951.6 ms median (0.5124 tok/s); grouped measured
1,976.6 ms (0.5059 tok/s). The grouped MoE bucket was 694.5 ms versus
635.0 ms scalar. The isolated harness prepared stacked weights outside the
timer, whereas full depth materializes 0.2615 GiB of stacked weights at each
of 92 MoE layers—about 24.1 GiB of extra traffic per token. Production remains
scalar. A future attempt must ingest directly into the final batched layout
instead of calling `mx.stack` per layer. See
`benchmark_results/experiments/GROUPED_16_FULL_DEPTH_AB_2026-07-29.md`.

## Exact layer-major perfect-draft verifier

The default-off speculative-verification scaffold in `k3_probe/perfect_draft.py`
accepts an already-proposed token window and executes the real K3 target in
layer-major order. Position order remains sequential within every layer, so
KDA/MLA recurrence and all per-position arithmetic are unchanged. It returns
a new state mapping transactionally and never mutates the warm context unless
a future caller explicitly commits it. No draft model or acceptance/rollback
policy is integrated yet.

The full-depth perfect-drafter upper-bound experiment passed widths 2, 3, 4
and 8. The strict second width-8 session used two repeats and checked every
token ID, full-logits hash, final-hidden hash, ordered route/weight root, and
final KDA/MLA state roots. All were exact. Median time for eight target
positions fell from 32,651.0 ms token-major to 16,338.3 ms layer-major:
1.998x faster, or 0.2450 to 0.4896 target positions/s on that cold-route
configuration. Evidence is in
`benchmark_results/experiments/perfect_draft_layer_major_width8_strict_2026-07-30.json`.

This is not a production speculative-decoding throughput claim. It assumes a
perfect, zero-cost drafter and all proposals are accepted. The next gate is a
real small draft model plus tokenizer translation and partial-acceptance state
handling. The measured result establishes that layer-major K3 verification
has enough headroom to justify that work; it does not establish the final
acceptance rate or net tok/s.

## Grouped KDA projection experiment — rolled back

The generic MLX batched Q/K/V and Q/K/V/G experiment was numerically exact but
slower in isolated real-weight layer-1 measurements (about 1.0% and 6.9%,
respectively). Its production code and warm-server flags were rolled back on
2026-07-28. See `GROUPED_KDA_PROJECTIONS_SPEC.md` and the
`grouped_kda_*_2026-07-28.json` benchmark artifacts. Do not reintroduce the
leading-batch implementation; pursue a specialized shared-input Metal kernel
or command-buffer fusion instead.

- The old project used a local Claude Code CLI for an independent Metal review.
- A Sonnet review call was started but interrupted before useful output was
  received. Do not assume any Claude recommendations were integrated.
- No Kimi API calls were used for this K3 runtime work.

## July 30 follow-up: exact reuse and router experiments

The sustained width-8 perfect-draft verifier was repeated five times without
benchmark contention. It remained exact for token IDs, logits, hidden states,
ordered routes, and final KDA/MLA roots. Median target throughput was
0.4756 position/s versus 0.2270 position/s token-major, a median paired
2.0959x speedup. Evidence:
`benchmark_results/experiments/perfect_draft_layer_major_width8_sustained_median_5x_2026-07-30.json`.

Real trace analysis found strong same-layer expert reuse across eight adjacent
positions: 128 references collapsed to 67.485 unique experts on average, a
47.277% potential fill reduction. The reproducible analyzer and artifact are
`k3_probe/analyze_expert_union.py` and
`benchmark_results/experiments/expert_union_width8_trace_2026-07-30.json`.

Two direct implementations were exact but rejected:

- MLX `take` from a unique-expert bank achieved only 0.619x the current
  sequential routed path. The gather/materialization dominated.
- Native read-unique plus scratch-to-final memcpy achieved only 0.870x the
  repeated grouped baseline on four real three-position windows. Removing
  duplicate reads does not pay if every final record still incurs a CPU copy.

Therefore any future union bank must provide true zero-copy aliasing/direct
resource binding; do not repeat either gather or scratch-copy formulation.

Coalescing eight unchanged router score expressions behind one MLX evaluation
barrier was exact and 2.040x faster in the isolated router microbenchmark.
A default-off split-layer seam then tested this against real KDA/MLA state.
All golden observables were exact, but the paired layer-major median gain was
only 1.0213x, below the 10% promotion gate, so it is rejected as a throughput
optimization. Evidence:
`benchmark_results/experiments/router_coalesced_layer47_width2_paired_2026-07-30.json`.

A model-free prompt-lookup drafter was also evaluated offline on the real
64-token trace. Token acceptance was 9.3% at width 2 and 2.6% at width 8, with
no full width-8 accepts. It is unsuitable for this trace. The next speculative
candidate should use a real small cross-tokenizer draft model, conservative
target verification, and partial-acceptance state rollback.

## July 30 follow-up: Qwen cross-tokenizer speculative seam

The Qwen3-0.6B-Base drafter was acquired from an independently verified Gitee
mirror (the model SHA-256 is recorded in the implementation) and loads on MPS.
The prefix-snapshot verifier seam now commits verifier-produced recurrent state
on partial acceptance instead of replaying accepted tokens. Unit coverage is
16/16 passing. On a real France context at layer 47, width 2, four generated
positions and two interleaved repeats, token IDs matched exactly, but the draft
accepted zero tokens in both repeats. Median time was 6,525.96 ms baseline
versus 12,995.11 ms speculative (0.613 versus 0.308 positions/s), so the
candidate is rejected for this route. Evidence:
`benchmark_results/experiments/cross_tokenizer_qwen06b_france_layer47_width2_prefix_snapshots_2026-07-30.json`.

This result is an empirical rejection of the current Qwen draft/configuration,
not evidence against exact speculative verification generally. A real drafter
with materially higher acceptance, or a same-vocabulary Moonshot drafter, is
required before the verifier can be promoted.

The existing per-position `routed_experts_batched()` implementation was also
tested as a default-off exact candidate in the layer-major verifier. It passed
full hidden/logit/route and final KDA/MLA state-root checks, but the stable
three-repeat layer-47 result regressed from a 1.804 tok/s median baseline to
1.314 tok/s (0.728x). The earlier one-run 3.41x result was a cold-start
artifact; it is corrected to `decision: reject` in the companion JSON. This
candidate does not justify promotion. Evidence:
`benchmark_results/experiments/perfect_draft_batched_expert_compute_layer47_width2_3x_2026-07-30.json`.

An independent architectural audit recommends a Speculative Verification
Runtime: per-position state snapshots, position-batched attention/router
projections, a genuinely zero-copy indexed expert bank, route/fill overlap, and
then a measured same-vocabulary drafter. The audit also corrected the historical
headline speedup to a conservative production-sequential comparison and
classified the router bucket as mostly deferred synchronization. Full report:
`$TMPDIR/k3-fable-architecture-report.txt` (local review artifact).

## July 31: full-depth warm median

A three-repeat full 92-layer one-position measurement remained exact for all
protected observables. The sequential baseline median was 1,553.98 ms (0.644
tok/s); the layer-major verifier median was 1,302.39 ms (0.768 tok/s), a 1.193x
speedup. One cold baseline repeat was 8,262 ms, so the medians—not the means—are
the reported steady-state values. Evidence:
`benchmark_results/experiments/perfect_draft_full92_width1_median_2026-07-31.json`.

## July 31: A3 indexed expert-bank prototype

Promoted the default-off native `IndexedExpertBank` prototype. It mmap-maps
each unique `(fd, offset)` expert record once, exposes six MLX views, and keeps
position-major slot indices without a scratch arena or final-record copy.
Native/Python tests pass and report `bytes_copied=0`. The synthetic three-
position ingestion/consumer gate measured 1.47 ms median versus 13.10 ms for
the sequential grouped-buffer control (8.91x), but this is not a full K3
throughput result: the indexed consumer is not yet wired into the production
MoE kernel. Full-depth fidelity and a >=10% integrated gate remain required
before enabling it for inference.

An initial full-depth indexed-ingestion trial completed with no competing
benchmark process but took approximately 12.36 s for one 92-layer token,
versus the established ~1.55 s direct-grouped median. A follow-up layer-47
trial terminated before producing an artifact, so no full-depth exactness claim
is made for this runtime path. Treat the current A3 integration as rejected
until its lifetime/dispatch behavior is redesigned and rerun under the golden
trace harness.

## July 31: attention slowdown hypothesis audit

Three isolated exactness-preserving investigations were run against the apparent
3--5x real-sequence attention slowdown. The large 5,031 ms first-token and
1,135 ms second-token ``attention`` totals came from ``profile_attention``:
the diagnostic functions force ``mx.eval`` after each projection/stage, so those
numbers are not production-kernel latency.

- Static-MoE overlap is not the cause. Existing full-depth overlap remains exact
  and improved the paired wall median from 1,937 ms to 1,797 ms. A forced
  concurrent-MoE isolated control was slower (KDA +18.3%, MLA +20.5%), while an
  explicit barrier restored baseline timing.
- Explicit per-projection profiling was exact but 1.72x slower for KDA and
  1.69x slower for MLA. It is diagnostic-only.
- Row-concatenated packed QKV/G projections were exact through recurrent state
  tests but did not clear the promotion gate: KDA QKV was only ~1.2% faster
  unpaired, KDA QKVG was 2.3% slower, and MLA was effectively neutral. No E2E
  promotion.
- Full-depth boundary synchronization was exact but regressed the two-token
  median by 6.74% (8,619 ms to 9,201 ms). It is retained only as a diagnostic.

Conclusion: retain the existing host-I/O/MoE overlap; do not promote new async,
barrier, or packed-projection candidates. Future attention work should measure
unsynchronized production wall time separately from forced attribution and focus
on a genuinely fused KDA/MLA projection kernel.

## July 31: empirical layer-major prefill result

An isolated Fable/Luna experiment measured the existing exact layer-major verifier
against the production teacher-forced loop on a real Pride and Prejudice prompt.
The forward arithmetic, routes, logits, hidden states, and final KDA/MLA state roots
were identical at every checked position.

- Width 16: production median 78,036.7 ms; layer-major median 28,986.5 ms;
  **2.692x** speedup; decision `recommend_prefill_promotion`.
- Width 8: production median 35,991.1 ms; layer-major median 17,355.1 ms;
  **2.074x** speedup; decision `recommend_prefill_promotion`.

This is a prefill/teacher-forced optimization, not autoregressive decode: it requires
known future input tokens and does not imply a 2x generation-throughput result. The
production verifier remains default-off. The isolated driver and full raw artifact
are retained under `$TMPDIR/k3-fable-empirical/`; the public/private production tree
was not changed except for the observability-off verifier option and its unit tests.

## Safety and integrity

- No PSN, Samsung, Tailscale, API, or account secrets are included here.
- The full K3 model download (96 shards, 1.42 TiB) started and completed on
  July 28, 2026 — see "Checkpoint acquisition" and "Current interpretation"
  above. Earlier in the project, no full download had been started; that is
  no longer the case.
- All model shards are official MoonshotAI files.
- The original mixed project remains at:
  `$OTHER_REPO_ROOT`
- This new directory is an independent copy of only the K3 source.
