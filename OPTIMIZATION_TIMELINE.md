# Optimization timeline

Progression of accepted and rejected experiments. "Accepted" means integrated
after preserving the established baseline under the validation gate recorded
for that experiment (8-bit-quantized resident non-expert weights, official
MXFP4 routed experts — see [METHODOLOGY.md](METHODOLOGY.md)); current gates
are byte-exact, while some early artifacts stored norms/routes rather than
complete tensor hashes. "Rejected" means measured and reverted or never merged
because it changed output or failed the performance gate. This file
summarizes; `benchmark_results/README.md`, `benchmark_results/CURRENT_STATE.md`,
`benchmark_results/CURRENT_STATE.json`, and `benchmark_results/experiments/*.md`
are the underlying evidence.

## Cold path and component validation

- First complete single-token Layer 1 path (KDA + routed/shared experts),
  then consecutive real-weight windows through Layers 1–5 and 1–9, then the
  real BOS token through dense Layer 0 and Layers 1–9.
- First full-depth (all 93 layers) real forward pass: **72.5–80.2 s/token**,
  peak Metal memory only ~6.7 GiB. This is the cold baseline: every weight
  streamed from disk per token, nothing kept resident.
- MLA key/value cache size corrected from an assumed float16 61,440
  bytes/token/layer to a measured float32 122,880 bytes/token/layer (a units
  bug in `rms_norm`'s float32 promotion, not a correctness bug); the
  compressed-latent cache was re-measured as mixed-dtype, netting a 56.47x
  compression ratio instead of the originally reported 53.33x.
- Dense Layer 0 MLP quantization sweep: every tested configuration
  (MXFP4 and affine, 4-bit and 8-bit) was faster than the float16 baseline;
  affine 8-bit was roughly an order of magnitude more accurate per
  compressed byte than any 4-bit configuration. Downstream router-decision
  downstream testing later confirmed 8-bit as route-preserving and
  4-bit as not.

## Full-depth generation, reference-fidelity audit, and warm path

- Full checkpoint (96 shards, ~1.42 TiB) finished downloading; four full-depth
  single-token forward passes all produced valid predictions with zero
  pipeline errors.
- **Reference-fidelity audit.** Moonshot's own reference implementation
  (`modeling_kimi_linear.py`, `modeling_kimi_k3.py`) was located inside the
  downloaded checkpoint cache and used, for the first time, as an external
  correctness oracle rather than comparing only against this project's own
  earlier baseline. Every component (SiTU activation, MoE router
  select-vs-weight subtlety, Attention Residual, KDA, MLA) was checked
  against it and matched; a NumPy transcription (the reference needs
  CUDA/Triton) gave fp32 agreement of 6–9e-8 relative error per component.
- **MLX MXFP4/float16 bug found and worked around, later fixed upstream.**
  MLX 0.29.3's `mx.quantized_matmul(mode="mxfp4")` silently returned garbage
  (~4,500x too large in relative L2) for float16 activations; bfloat16 and
  float32 activations were correct. Worked around by selecting bfloat16
  activations for MXFP4 and float16 for affine quantization. Root-caused and
  fixed upstream in MLX 0.29.4 (`promote_types` bug). The project migrated
  its default environment from `.venv` (Python 3.9.6, MLX 0.29.3) to
  `.venv312` (Python 3.12.13, MLX 0.32.0) after validating that
  `final_hidden_l2` matched to 16 significant digits and the full test suite
  passed identically in both — the migration changed no recorded numeric
  result and delivered no measurable speed change, only currency and the bug
  fix. `.venv` is deliberately retained on disk as the exact-reproduction
  environment for the earlier recorded results.
- **Lossless warm-runtime path landed.** Loads ~55.5 GiB of route-preserving
  8-bit non-expert weights once (instead of streaming per token), reused
  across a genuine multi-step autoregressive decode with real per-layer
  attention state. Accepted, all verified exact: native MLX MXFP4 expert
  compute, end-of-token allocator-cache clearing, cached shard
  metadata/router corrections/layer bundles/expert tensor names/coalescing
  plans, fused internal stage barriers, 16 parallel expert-shard readers
  with one coalesced read per expert, static MoE work overlapped with expert
  I/O, exact partial top-N selection, and GiB-granularity startup logging.
  Result: a genuine 4-step autoregressive sequence in 29.921 s (previously
  50.71 s), later 24.026 s / 6.006 s/token mean / 0.1665 token/s after
  external-buffer ingestion (below).
- **Rejected after measurement** (all correct, all slower or otherwise
  regressive): expert cache, cross-layer expert prefetch, 32 read workers,
  mmap-based reads, globally batched reads, batched expert compute,
  per-expert compute pipelining, explicit attention-state materialization,
  diagnostics-lite recurrent execution, float32-resident router gates,
  entry/exit caching and barrier fusion, Darwin `F_RDADVISE`, DLPack
  expert-array conversion, explicit-stream worker conversion, batched KDA
  q/k normalization, and physical-order expert submission. Compiled
  attention was removed because it changed exact output on the first
  full-depth A/B.
  - Cross-layer expert prefetch: 1.47x **slower** (top-16), with real-token
    prediction accuracy of only 32% versus ~77% reported in prior literature
    for models with far fewer experts per layer — output remained
    bit-identical.
  - Expert cache: 0.94x and 0.91x **slower** at 8 and 16 GiB — the OS page
    cache already serves expert bytes faster than the SSD read path, so an
    application-level cache only adds overhead.
- **MLX's native MXFP4 kernel beats the project's custom Metal kernel**,
  once the float16 bug above was fixed: 0.1828 ms vs 0.4675 ms per matvec
  (2.56x), agreeing to 7.7e-08 relative L2. The custom kernel was written to
  route around the since-fixed bug and was never revisited until MLX 0.32.0.
- Native direct external-buffer expert ingestion (bounded 16-record reuse
  pool): full-token 1.077x speedup, expert-read-stage 1.76x speedup, all
  outputs identical, zero copied arrays.
- Routed-expert harness validated against a captured, hash-verified 12-case
  reference set (4 tokens × 4 layers) with all reference outputs exact; a
  fused-Metal grouped-experts candidate was measured accurate
  (max abs diff 4.8e-7) but **rejected** because full-depth end-to-end it was
  not faster (0.987x) despite being faster in isolation, and a naive
  per-layer `mx.stack` grouping approach was rejected for the same reason.

## Direct grouped expert ingestion and further rejected candidates

- **Direct grouped expert ingestion accepted, shipped default-off.** Reads
  the 16 router-selected experts directly into six reusable
  projection-major MLX buffers and runs three grouped MXFP4 projections
  without `mx.stack` or per-layer materialization. All 12 captured reference
  cases exact; full-depth speedup 1.37–1.92x across two independent
  sessions; a 3-token recurrent sequence exact with 1.17x speedup. Left
  **default-off** (`direct_grouped_expert_ingestion=false`) pending further
  validation even though every measured case was exact.
- **Rejected after measurement, all correct, all neutral-to-slower**: async
  layer evaluation (0.989x), allocator-cache retention (0.981x), KDA
  multistream (4.1% regression), record-oriented mmap reads (0.35x),
  per-operation mmap sharding (0.033x), and persistent read workers
  (1.008x, i.e. no real gain).

## Sustained-throughput validation

- **Fresh-process, 64-token genuine autoregressive generation** with direct
  grouped expert ingestion enabled, full 93-layer recurrent attention state,
  greedy decoding from the official BOS token: **228.750 s total, 0.2798
  token/s aggregate average, 3.544 s median latency (0.2822 token/s), p90
  3.815 s / p95 3.867 s / p99 4.005 s**. This is the representative
  sustained-throughput result referenced in [README.md](README.md); the
  earlier 1.514 token/s fresh-BOS number is a hot single-token
  diagnostic, not a throughput claim. See
  `benchmark_results/DIRECT_GROUPED_SEQUENCE64_RESULTS_2026-07-30.md` and
  its evidence JSON.

## What "accepted" required

## Exact layer-major target verification

- Added a default-off, layers-outer/positions-inner execution scaffold for
  already-proposed token windows. KDA and MLA recurrence remains sequential
  within each layer.
- Five clean width-8 full-depth pairs measured **0.22698 → 0.47563 tok/s
  median**, a **2.09587x median paired speedup**.
- All pairs matched exact tokens, logits, hidden state, expert routes and
  weights, KDA state, and MLA state.
- This remains a perfect-drafter upper bound. It does not include a real
  drafter, acceptance behavior, partial rollback, or net generation speed.

Every accepted change in this timeline was checked against the pre-change
baseline using the observables captured by its evidence artifact: output logits
or hashes, final-hidden hashes or norms, per-layer expert routes, and
multi-step token chains as applicable. Current promotion evidence uses exact
content hashes. A change that was faster but produced an observed output
difference—however small—was rejected. See
[METHODOLOGY.md](METHODOLOGY.md) for the verification methodology in detail.
