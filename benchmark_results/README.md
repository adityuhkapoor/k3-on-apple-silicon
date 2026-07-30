# Reproducible benchmark results

This directory is a selected public evidence set, not the complete raw
research archive. `CURRENT_STATE.json` references files included here and is
the public machine-readable source of truth. Historical sections below also
name some archive-only artifacts so the experimental progression and original
evidence identifiers remain auditable; a filename is not a claim that the raw
artifact is included unless it resolves in this repository.

All measurements here used the official Layer 1 shard in
`$HOME/Library/Caches/kimi-k3-probe` without copying it.

For the canonical current headline and update history, see
`CURRENT_STATE.json` (machine-readable source of truth) and
`CURRENT_STATE.md` (compact human summary). Raw dated artifacts below remain
immutable.

## July 29, 2026: direct grouped expert ingestion

The default-off direct-grouped candidate reads the selected experts directly
into six reusable projection-major MLX buffers and runs three grouped MXFP4
projections without `mx.stack`.

- 12-case isolated complete path: 7.080 → 5.153 ms (1.360x).
- Fresh full-depth repeat: 907.1 → 660.5 ms/token (1.373x), all outputs exact.
- Three-token recurrent sequence: 13.392 → 11.460 s (1.169x), identical token
  chain and per-step hashes/routes.
- Peak MLX memory: 59.1996 GiB; native grouped storage: 267.75 MiB.

Production remains unchanged unless
`direct_grouped_expert_ingestion=true` is explicitly requested. See
`experiments/DIRECT_GROUPED_INGESTION_RESULTS_2026-07-29.md` for the full
promotion evidence and the July 29 rejected async, mmap, allocator-cache,
multistream, and persistent-worker experiments.

### July 30 sustained measurement

A fresh-process 64-token recurrent run measured **0.2798 token/s average**
and **3.544 s median latency (0.2822 token/s)**. p90 was 3.815 s. This is the
representative throughput result; the 1.514 token/s fresh-BOS measurement is
only a hot single-token diagnostic. See
`DIRECT_GROUPED_SEQUENCE64_RESULTS_2026-07-30.md`.

## July 28, 2026: lossless warm-runtime optimization

The current production warm path loads 55.54 GiB of route-preserving
non-expert weights once, peaks at approximately 59.20 GiB under a 62-GiB
guard, and performs genuine autoregressive decoding with per-layer attention
state. The verified four-step chain is
`163584 → 220 → 41325 → 378 → 375`. A fresh final production E2E completed
those four full-depth steps in 29.921 s (6.903, 12.411, 7.651, 2.956 s),
versus 50.71 s before the last hot-path changes. Selected-expert route and OS
page-cache state explain substantial variation. Compact artifact:
`warm_sequence_optimized_final_2026-07-28.json`.

Accepted exact-output changes:

- Native MLX MXFP4 expert compute and one selected-expert materialization
  barrier per MoE layer.
- End-of-token allocator-cache clearing.
- Cached shard metadata, router corrections, immutable layer bundles, expert
  tensor names, and exact coalescing plans.
- Fused internal stage barriers.
- Sixteen parallel readers, one coalesced read for each expert's six tensors.
- Static routed/shared MoE work overlapped with expert I/O.
- Exact partial top-N selection, with historical full-sort fallback on ties.
- Exact top-candidate probabilities with only returned candidates divided by
  the unchanged full-softmax denominator and in-place exponentiation.
- GiB-granularity warm-start progress instead of roughly 800 flushed tensor
  lines: controlled warm-filesystem load 124.4→123.17 s (~1.0%), same
  55.54-GiB resident set. The earlier 130.2→123.2 gap also contained
  cache-temperature effects.

Representative adjacent recurrent A/Bs (all exact logits, hidden norms, and
routes): stage barriers 14.757→11.081 s; coalesced reads 10.473→7.212 s;
cached read plans 7.848→7.000 s; static-MoE overlap 8.314→6.235 s. Do not add
these savings: the experiments overlap. The suite is now 83/83.

Rejected after measurement: expert cache, cross-layer prefetch, 32 read
workers (1.759 vs 1.733 s warm median), mmap, global batched reads, batched
expert compute, per-expert compute pipelining, explicit attention-state
materialization, diagnostics-lite recurrent execution, float32-resident
router gates, and entry/exit caching/barrier fusion. Compiled attention was
removed because the first full-depth A/B changed exact output. Later rejected
exact-output trials: Darwin `F_RDADVISE` (5.1% slower), DLPack expert-array
conversion (stateful regression), explicit-stream worker conversion (4.9%
slower), batched KDA q/k normalization (stateful regression despite a 2.3%
stateless win), and physical-order expert submissions (neutral/mixed).

### 16-position teacher-forced quality smoke

`quality_perplexity_resident16_2026-07-28.json` ran the production
resident-8-bit/top-16/eager-MLA configuration through all 93 layers on the
first 16 positions of public-domain *Pride and Prejudice*. Result:
perplexity 3.9880409, mean log-probability −1.3833001, and true-next-token
top-1 agreement 13/16. The first 121.697-s position built residency; the next
15 averaged 5.201 s and median 3.850 s (3.233–11.703 s). Peak Metal memory was
59.1996 GiB. The only directly matching position retained from the cold BF16
calibration was close (−10.2940 resident vs −10.2908 BF16; same top-1 220).

This is a pipeline/quality smoke result, not a corpus-quality claim: 16
adjacent positions are correlated and no complete trusted baseline exists.

## July 28, 2026: first full-depth token

The full official Kimi K3 checkpoint (96 shards) finished downloading at
01:41 on 2026-07-28. Final verification via `watch_integrity.scan`: 96 ok, 0
corrupt, 0 in progress, 0 missing; all 94 shards required for text generation
present and valid. No download relaunch was needed. The session's measured
1,161.81 GiB download portion transferred in about 2h45m (`overnight_pipeline`
phase 1 wait) at a sustained ~102 MiB/s average throughput (`logs/download.log`
reports 102.1 MiB/s over its own 3h14m13s elapsed window, which started
counting before the overnight pipeline's wait phase began).

`k3_probe/overnight_pipeline.py` then ran `k3_probe/generate_token.py` at full
depth (layers 0-92, all 93 layers, plus the final norm and LM head) for four
single tokens. All four runs recorded `valid_prediction: true` and
`full_depth: true`. Zero errors in the entire pipeline. Peak MLX Metal memory
across all four runs was 6,721.0 MiB. Per-token wall time: 72.5 s, 79.5 s,
79.8 s, 80.2 s.

Results (input token id, its decoded text, and the model's top predictions
with probabilities):

1. `163584` = `[BOS]` -> `' '` 0.0694, `':'` 0.0316, `'-'` 0.0146, `'\n\n'`
   0.0089, `'，'` 0.0087. File:
   `first_token_full_depth_2026-07-27.json`. Final hidden L2 275.379.
2. `1000` = `';\r\n'` -> `'+'` 0.1463, `'   '` 0.1081, `'\t'` 0.0810,
   `'       '` 0.0747, `'-'` 0.0577, `' '` 0.0512. File:
   `extra_token_1000_full_depth_2026-07-27.json`.
3. `5000` = `'pose'` -> `' the'` 0.0253, `','` 0.0239, `' of'` 0.0203,
   `' to'` 0.0154, `'.'` 0.0141, `'\n'` 0.0123. File:
   `extra_token_5000_full_depth_2026-07-27.json`.
4. `20000` = `' Job'` -> `' '` 0.0210, `','` 0.0172, `'\n'` 0.0136, `'\n\n'`
   0.0120, `'Status'` 0.0110, `':'` 0.0105. File:
   `extra_token_20000_full_depth_2026-07-27.json`.

Interpretation, not measurement: the outputs are linguistically appropriate
and differ from one another in ways that match their inputs — a
line-terminator token predicts indentation, an English word fragment
predicts common function words, and a noun predicts plausible continuations
including `'Status'`. Confidence is highest for the code-context token
(0.146) and lowest for the context-free BOS token (0.069), which is the
expected direction. Contrast this with the earlier 12-layer truncated
plumbing test, which produced unrelated fragments (`' HY'`, `'缩'`,
`'和监督'`). Taken together this is strong evidence that the complete path is
correct: selective reads from the official 1.42 TiB checkpoint, direct MXFP4
routed-expert computation, real routing across 92 MoE layers, both KDA and
MLA attention, the Attention Residual structure, the final norm, and the LM
head.

What is not claimed here: these are single-token forward passes from a
single input token each — no multi-token generation, no sustained sequence,
no prompt has been run. No quality benchmark has been run; nothing here
measures perplexity or task accuracy. Speed is 72-80 seconds per token, about
0.013 tokens/sec. Peak memory of only 6.7 GiB shows the run streamed
essentially all required weights from SSD per token and kept nothing
resident — this is the cold, unoptimized path, not a representative
steady-state speed. The earlier extrapolated estimate of roughly 0.6
tokens/sec assumed weights already resident; the measured 72-80 s/token does
not contradict it, since it measures a different regime (cold per-token
streaming versus warm residency). Record both numbers and what each assumes.

## July 28, 2026: implementation verified faithful to Moonshot's reference

Until this session, every fidelity check in this project compared our output
against our OWN earlier baseline, which cannot catch a bug present in the
original implementation. Moonshot's reference implementation was found
inside the downloaded checkpoint cache, previously unread:
`modeling_kimi_linear.py` (51 KB) is the text model; `modeling_kimi_k3.py`
(53 KB) is the vision wrapper around it, both in
`$HOME/Library/Caches/kimi-k3-probe`. An earlier agent, working
without the reference, wrongly assumed none existed and guessed at two
tensors as a result; the audit below checks those guesses against the real
reference.

**Code audit — every component checked, all match:**

- SiTU activation: `beta * tanh(gate/beta) * sigmoid(gate)`, with `up`
  transformed by `linear_beta * tanh(up/linear_beta)`. Config confirms
  `activation_situ_beta=4.0`, `activation_situ_linear_beta=25.0`,
  `hidden_act=situ`. Ours is identical.
- MoE router: float32 logits, sigmoid (not softmax), `e_score_correction_bias`
  added for SELECTION while the returned weights come from the UNBIASED
  scores, renormalized with `+1e-20`, `routed_scaling_factor=1.0`. Ours
  matches, including that select-vs-weight subtlety. Grouped routing is
  correctly skipped because config has `num_expert_group=1`, `topk_group=1`.
- Attention Residual `_apply_attn_res`: scores computed from RMS-normalized
  entries but the weighted average taken over the UN-normalized ones, with
  `norm.weight * proj.weight` fused into a single score vector. Ours matches.
- `output_attn_res_norm`/`output_attn_res_proj`: previously handled by
  inference because the reference was believed absent. The reference's
  `_apply_output_attn_res` calls the same `_apply_attn_res` helper — the
  inference was correct.
- KDA: q/k L2 normalization, beta through sigmoid, `gate_lower_bound = -5.0`
  from config, full-rank output gate (`use_full_rank_gate: true`),
  sigmoid-gated RMS output norm. All match. Ours also correctly handles that
  `A_log` is padded to 128 entries although the layer has 96 heads.
- MLA: low-rank q and kv projections, the kv_lora_rank(512)/rope(64) split,
  per-head broadcast of the rotary slot, `q_head_dim**-0.5` scaling, sigmoid
  output gate. No rotary rotation is applied anywhere, confirming
  `mla_use_nope: true`.

**Numerical validation with real weights.** The reference's own imports need
CUDA/Triton, so its logic was transcribed and run in NumPy instead
(`reference_numerical_validation_2026-07-28.json`, reproducible via
`k3_probe/investigate_mla_correctness.py`-style extraction; see that JSON's
`method` field for why NumPy rather than the reference's own CUDA/Triton
path):

| component | fp32 vs reference | our native fp16 |
|---|---:|---:|
| SiTU | 8.1e-8 | 6.5e-4 |
| MoE router | 8.6e-8, expert SETS identical | 2.4e-6 |
| Attention Residual | 6.2e-8 | 2.9e-4 |
| MLA | 2.7e-6 | 5.3e-4 |

All fp32 errors are float accumulation noise. KDA could NOT be validated
numerically this way — the reference delegates it to CUDA/Triton kernels, and
no CPU-runnable transcription of it was made.

**One known difference.** The reference upcasts activations to float32 and
casts back; we compute in float16. Measured cost is approximately 1e-4 to
1e-3 relative per component, as in the table above. Interpretation, not
measurement: this dtype gap is a plausible contributor to the 5-layer
tail-expert divergence seen under 8-bit non-expert weight residency
(`quantized_matmul_direct_2026-07-28.json`, divergent layers 26, 32, 51, 62,
68 of 92), and the reference's production dtype is likely bf16 rather than
fp16, so real reference rounding may differ from what is measured here.

## July 28, 2026: two negative results — both bit-identical, both slower

**Cross-layer expert prefetch: 1.47x SLOWER.**
`expert_prefetch_2026-07-28.json`, reproducible via
`k3_probe/validate_expert_prefetch.py`. Baseline 7,550 ms, prefetch top-16
11,071 ms, top-24 11,538 ms, top-32 12,033 ms. Prediction accuracy was only
32% at top-16 (38.7% at top-24, 43.5% at top-32), against roughly 77%
reported in the literature (Fate, arXiv 2502.12224). Wasted-fetch fraction
was 68-78%. The background reads never overlapped with compute. Output was
bit-identical throughout, so the mechanism itself was correct — the
prediction quality was not. Interpretation, not measurement: the published
77% figure comes from models with 8-64 experts per layer; K3 routes across
896, which plausibly makes cross-layer expert prediction categorically
harder.

**Expert cache: 0.94x and 0.91x — slower.**
`expert_cache_2026-07-28.json` and `expert_cache_validated_2026-07-28.json`,
reproducible via `k3_probe/validate_expert_cache.py`. With the cache-fill run
excluded: at 8 GiB, off 8,526 ms vs on 9,042 ms; at 16 GiB, off 18,696 ms vs
on 20,519 ms. Bit-identical output at every capacity. The 16 GiB row shows
the whole system slowing (18.7 s baseline vs 8.5 s), because 55.5 GiB
resident plus a 16 GiB cache pressures the machine. Interpretation, not
measurement: the OS page cache already serves expert bytes at an effective
7.1 GiB/s (24.6 GiB in 3,477 ms), above the 3.22 GiB/s measured for
sequential SSD reads, so an application-level cache adds dictionary lookups,
eviction bookkeeping, and retained MLX arrays that block allocator reuse, in
exchange for a memcpy that was already fast.

Neither result should be retried without a specific new idea about why it
would behave differently — both mechanisms are confirmed correct and both
are confirmed slower on this workload.

## July 28, 2026: MLX's native MXFP4 beats the custom Metal kernel

Measured on a real K3 expert weight (`w1`, packed (3072, 1792) uint8, scale
(3072, 112)), documented in `k3_probe/benchmark_packed_expert.py`'s module
comment and followed up by `k3_probe/validate_native_mxfp4.py`:

- our `mxfp4_matvec_parallel` custom Metal kernel: **0.4675 ms**
- `mx.quantized_matmul(..., mode="mxfp4")`: **0.1828 ms** — **2.56x faster**
- agreement: rel_L2 7.7e-08

MLX requires the packed weights as uint32; K3 ships uint8. A direct
`.view(mx.uint32)` reinterpret works with no repacking — (3072, 1792) uint8
becomes (3072, 448) uint32 — so K3's nibble ordering already matches MLX's
expectation. Our kernel takes float16 activations; MLX's native path needed
float32 in this test.

Interpretation, not measurement: expert compute is 1,037 ms of a 6,104 ms
token; at 2.56x that becomes roughly 405 ms, saving about 630 ms. This is a
projection, not a measurement — only a single matvec was benchmarked here,
not the full 48-per-layer path.

**Why this was missed.** The custom kernel was written when MLX's mxfp4 path
returned garbage for float16 activations (a real MLX bug, since fixed in
0.29.4 — see "MLX MXFP4/float16 trap" below). After migrating to MLX 0.32.0
(see METHODOLOGY.md, "Environment migration, July 28, 2026"), the workaround was
never revisited until now.

## July 28, 2026: also recorded

- **Batching does not help.** Batching the 16 expert matvecs into one
  stacked operation does NOT help: 16 separate calls measured 0.801 ms
  total, one pre-stacked batched call measured 0.862 ms, and stack-then-batch
  measured 2.234 ms. Dispatch count is not the bottleneck; the kernel is
  (see the section above).
- **mlx-lm's fused KDA kernel is not a drop-in.** mlx-lm's fused
  `gated_delta_kernel` implements a DIFFERENT gate variant —
  `exp(-exp(A_log) * softplus(a + dt_bias))` — versus K3's bounded-sigmoid
  form with `gate_lower_bound = -5.0`, and it does not L2-normalize q/k. It
  cannot be substituted for K3's KDA as-is.
- **A warm inference server now exists.** `k3_probe/warm_protocol.py`,
  `k3_probe/warm_server.py`, `k3_probe/warm_client.py`, and
  `k3_probe/warm_handlers.py` load the 55.5 GiB resident weight set once
  (~100-204 s) and then answer experiment requests over a Unix domain socket
  in about 7 s each. Every response reports `run_index` and
  `config_run_count`, because back-to-back runs in the same warm process are
  NOT comparable to each other — page-cache warmth shifts them, and any
  comparison across runs must interleave configurations rather than run them
  sequentially. See `k3_probe/README.md`, "Full-depth generation and the
  overnight pipeline" area, for reproduction commands.
- Test suite is at 83 (`k3_probe/tests`).

## July 27, 2026

- Environment: Python 3.9 venv, MLX 0.29.3, NumPy 2.0.2.
- Device reported by MLX: Apple M5 Max (`applegpu_g17s`), 128 GiB memory.
- Complete packed Expert 0: 0.352 ms median over 200 iterations.
- Optimized 16-expert packed stage: 2.980 ms median over 100 iterations.
- Complete selected Layer 1 MoE calculation: 4.022 ms median over 100
  iterations. This includes latent down projection, all 16 packed routed
  experts, routed normalization/up projection, and both shared experts. It
  starts after the real router's selected IDs and weights are known.
- Real router scoring plus CPU top-16 selection: 1.544 ms in the recorded run.
- Selected expert cached reads and MLX residency: 44.36 ms in the recorded run.
- Optimized versus synchronized expert accumulation: relative L2 error
  `9.32273e-08`.
- Complete fused-graph versus staged output: maximum absolute error `0`.
- Final output: shape 7,168, finite, range -9.6333 to 10.001.
- Peak Metal allocation during complete validation: 729.6 MiB.

Exact machine-readable values, chosen expert IDs, route weights, and
per-expert reads are in `layer1_packed_optimized_2026-07-27.json`.

These are warm-cache research measurements, not cold-SSD latency or full-model
token throughput. Router selection remains a CPU synchronization point.

## Complete recurrent Layer 1

`layer1_complete_recurrent_2026-07-27.json` records the first complete
single-token Layer 1 path:

- Attention Residual input mixing
- input RMS normalization
- Kimi Delta Attention with causal-convolution and recurrent state updates
- attention output residual
- Attention Residual MLP mixing and post-attention RMS normalization
- the real router and its selected 16 direct-packed MXFP4 experts
- routed and shared expert outputs
- final layer residual

The resident complete layer after route selection measured 16.694 ms median
over 100 iterations. KDA alone measured 9.622 ms median. The router and CPU
top-16 selection measured 1.497 ms. The output and recurrent state were finite,
and exact repeated runs had maximum absolute error zero. Feeding the first
token's state into a second token produced a finite, different output
(`L2 change = 0.0950065`), validating that state continuation is active.

This is an isolated Layer 1 probe. Its hidden input and the one-entry Attention
Residual history normally produced by Layer 0 are deterministic synthetic
vectors. It does not claim end-to-end token generation.

## Consecutive Layers 1–5

`layers1-5_2026-07-27.json` records the first consecutive official-weight
window. It executes KDA Layers 1–2, MLA Layer 3, and KDA Layers 4–5, including
five real router decisions, 80 direct-packed routed experts, shared experts,
and the official ongoing 12-layer Attention Residual block.

- All layer outputs were finite.
- Wall time including selective weight reads, MLX array creation, first-time
  Metal compilation, routing, and compute: 1,487.66 ms.
- Peak Metal allocation: 2,928.23 MiB.
- Active Metal allocation after per-layer streaming cleanup: 0.11 MiB.
- Final output L2 norm: 84.8796.

The original CPU float32 BF16 expansion measured 2,910.36 ms for the same
window. Reinterpreting the on-disk uint16 payload directly as MLX BF16 before
the float16 cast reduced wall time by 2.03× with identical routes and final
output norm. The canonical JSON contains the optimized run.

The initial Layer 1 hidden vector and saved earlier Attention Residual prefix
are deterministic synthetic inputs. From Layer 2 onward, each router consumes
the actual output of the preceding layer.

`layer2_kda_2026-07-27.json` and `layer3_mla_2026-07-27.json` isolate the two
attention types. Real Layer 2 KDA measured 3.469 ms median, while real Layer 3
MLA measured 3.120 ms median. MLA's first-token result had exactly zero maximum
absolute error against the simplified one-key oracle, and its second-token
state changed the output by L2 9.9149 versus a stateless calculation.

`shard_status_2026-07-27.json` is generated by `k3_probe/verify_shards.py`. It
records exact expected and present bytes, header validity, and
complete/partial/missing state for every official shard.

## Consecutive Layers 1–9

`layers1-9_2026-07-27.json` extends the same run through nine official MoE
layers: seven KDA layers, two MLA layers, one ongoing Attention Residual block,
nine routers, and 144 selected packed experts.

- All nine outputs were finite.
- Wall time including selective reads and first-time compilation: 2,766.31 ms.
- Non-expert selective load/conversion: 1,770.44 ms.
- Selected expert reads/residency: 379.87 ms.
- Attention: 370.05 ms.
- Router selection: 11.80 ms.
- MoE computation: 153.13 ms.
- Peak Metal allocation: 2,928.15 MiB.
- Active Metal allocation after streaming cleanup: 0.06 MiB.
- Final output L2 norm: 94.1880.

This remains a one-token decoder-window validation beginning from deterministic
synthetic Layer 1 state, not full token generation. Every later layer consumes
the actual output of the preceding layer.

The canonical consecutive-window files use the official
`attn_res_block_size = 12`. An earlier exploratory run incorrectly conflated
the four-layer full-attention cadence with the Attention Residual block size;
those routes were replaced after checking the official configuration.

## Real BOS token through Layers 0–9

`bos_layers0-9_2026-07-27.json` removes the synthetic model entrance. It reads
only the 14,336-byte BF16 row for official BOS token ID 163584 from the
2.35 GB embedding tensor, executes dense Layer 0, and then runs the actual
output consecutively through MoE Layers 1–9.

- All ten layer outputs were finite.
- Wall time including selective reads and first-time compilation: 3,332.54 ms.
- Dense Layer 0 weight load: 392.19 ms.
- Dense Layer 0 attention: 41.57 ms.
- Dense Layer 0 MLP: 62.01 ms.
- Peak Metal allocation: 5,012.74 MiB.
- Active Metal allocation after streaming cleanup: 0.06 MiB.
- Final Layer 9 output L2 norm: 169.8616.

This is the first real-token decoder-window execution. It still stops at
Layer 9 and therefore does not apply the final model norm or LM head.

## Recurrent BOS → EOS through Layers 0–9

`bos_eos_layers0-9_recurrent_2026-07-27.json` preserves each layer's attention
state between two official token embeddings and compares the second result
with an otherwise identical stateless oracle.

- Both token outputs were finite.
- Stateful versus stateless second-token difference: L2 50.686.
- First-token versus second-token difference: L2 166.286.
- Every KDA layer retained a 96 × 128 × 128 recurrent matrix and three-sample
  convolution histories.
- Both MLA layers grew their key/value cache to two token entries.
- Active Metal memory with all ten layer states retained: 105.86 MiB.
- Peak Metal allocation during weights and oracle execution: 5,124.97 MiB.
- Wall time for first token, stateful second token, and stateless control:
  9,137.59 ms.

The nonzero stateful/stateless difference verifies that recurrent history
materially affects the decoder-window output.

## Full-model attention-state budget

`attention_state_budget_2026-07-27.json` applies the measured state shapes to
the official 69 KDA and 24 MLA layer lists.

- Fixed KDA recurrent and convolution state: 443.11 MiB.
- MLA KV growth across all full-attention layers: 1.406 GiB per 1,024 tokens.
- Total attention state at 4,096 tokens: 6.058 GiB.
- Total attention state at 32,768 tokens: 45.433 GiB.

In plain terms, short and moderate contexts fit comfortably beside the active
weights, but a 32K context consumes a meaningful fraction of 128 GB unified
memory. KDA itself has nearly constant memory; MLA layers drive context-length
growth.

## Correction, July 27, 2026: MLA cache is float32, not float16 (2x), and RoPE-in-MLA question resolved

A measurement error in the section above and in
`mla_latent_cache_2026-07-27.json` was found and corrected. Both files now
carry the corrected figures in place, with the original wrong figures kept
alongside under `*_original_uncorrected` keys for audit. Full evidence is in
`mla_correctness_investigation_2026-07-27.json`, reproducible via
`k3_probe/investigate_mla_correctness.py`.

**What was wrong.** The MLA key/value cache was documented as 61,440
bytes/token/layer, assuming float16. Measured directly on real layer-3
weights at 1 through 16 cached tokens, it is actually 122,880
bytes/token/layer — float32, exactly 2x the recorded figure, consistently at
every step. Cause: `kda.rms_norm()` unconditionally does
`x.astype(mx.float32)` before multiplying by the (float16) norm weight, so it
always returns float32. `kv_a_layernorm`'s output feeds `kv_b_proj`, the
key/value expansion, and the running `mx.concatenate` KV cache, so MLX's
float32-wins promotion rule carries float32 through the whole cache from the
first token — despite `MLAState.empty()` declaring `dtype=mx.float16`, which
only describes the empty placeholder, never a token actually written into it.
This is a units/measurement correction, not a numerical-correctness bug: the
attention math is unaffected, the cache is simply twice as expensive to hold
as previously recorded.

**The compressed-latent cache (`mla_latent_cache_2026-07-27.json`,
`k3_probe/mla_latent.py`) was checked too, since it derives from the same
norm.** Its `cache_bytes_at_tokens` and `extrapolation` figures both came
from a hardcoded `* 2` (float16-bytes) formula rather than a real
`.dtype`/`.nbytes` read, on both the eager and the latent side — an
open question about whether the previously reported compression ratio was
"2x overstated" turned out to be checking the wrong assumption. Measured
directly: the latent cache is float32 for the same reason the eager cache is
(same `rms_norm` upcast reaches `kv_low`), but its `k_rot` component, which
never passes through `rms_norm`, stays float16 — so the latent cache is a
*mixed*-dtype cache (2,048 bytes/token for `kv_low` + 128 bytes/token for
`k_rot` = 2,176 bytes/token/layer), undercounted by 1.889x, not the full 2x
the eager cache was undercounted by. Net effect: the true compression ratio
is 56.47x, slightly *better* than the originally reported 53.33x (about
+5.9%) — not 2x worse as "overstated" implied, and not 2x better either,
because the latent side was not measured correctly to begin with.

Corrected figures, all measured (not formula), at 16 cached tokens, layer 3:

| | eager (reconstructed KV) | latent (compressed) |
|---|---:|---:|
| dtype | float32 (uniform) | mixed: `kv_low` float32, `k_rot` float16 |
| bytes at 16 tokens | 1,966,080 | 34,816 |
| bytes/token/layer | 122,880 | 2,176 |
| compression ratio | — | 56.47x |

Corrected context-length table (fixed KDA state held constant at 443.11 MiB,
unaffected by this bug since it was already float32):

| context | eager total | latent total | compression ratio | expert-cache headroom (eager) | expert-cache headroom (latent) |
|---|---:|---:|---:|---:|---:|
| 4K | 11.68 GiB | 0.63 GiB | 18.49x | 35.26 GiB | 46.31 GiB |
| 8K | 22.93 GiB | 0.83 GiB | 27.59x | 24.01 GiB | 46.11 GiB |
| 16K | 45.43 GiB | 1.23 GiB | 36.95x | 1.51 GiB | 45.71 GiB |
| 32K | 90.43 GiB | 2.03 GiB | 44.63x | -43.49 GiB | 44.91 GiB |
| 64K | 180.43 GiB | 3.62 GiB | 49.84x | -133.49 GiB | 43.32 GiB |
| 128K | 360.43 GiB | 6.81 GiB | 52.94x | -313.49 GiB | 40.13 GiB |

"Expert-cache headroom" is 128 GiB total minus 57 GiB (8-bit affine
non-expert weights, from the quantization sweep below) minus 24.06 GiB (one
active packed expert route) = 46.94 GiB, minus the attention-state total at
that context length. Under the corrected figures, eager caching leaves only
1.51 GiB of headroom at 16K and goes negative by 32K, while latent caching
stays under 6.9 GiB even at 128K. This sharpens, rather than changes, the
existing conclusion that MLA layers drive context-length memory growth, and
strengthens the case for the compressed-latent cache.

**RoPE-in-MLA question resolved, no re-investigation needed.** K3 sets
`mla_use_nope: true` in its config and has no `rope_theta` key at all. Its
MLA (full-attention) layers are trained with no rotary embedding by design —
confirmed by the Kimi-Linear authors on GitHub, by mlx-lm PR #853 (which
removed a rotary call an earlier port had mistakenly added, citing the
paper), and by SGLang's own model notes. `mla.py`'s absence of `cos`/`sin` is
therefore correct for K3, not a bug, and no prior full-attention result
above is invalidated by it. Positional information for the model as a whole
comes from the interleaved KDA layers (69 of 93), not from the MLA layers.

## Dense Layer 0 MLP quantization sweep

`layer0_mlp_mxfp4_2026-07-27.json`, `layer0_mlp_affine4_2026-07-27.json`,
`layer0_mlp_affine4_g32_2026-07-27.json`,
`layer0_mlp_affine4_down8_2026-07-27.json`,
`layer0_mlp_affine8_2026-07-27.json`,
`layer0_mlp_affine8_g32_2026-07-27.json`, and
`layer0_mlp_affine8_down4_2026-07-27.json` record `mx.quantize` applied to the
dense Layer 0 MLP (`gate_proj`, `up_proj`, `down_proj`; 1,453,326,336 fp16
bytes, the start of the 106.5 GiB non-expert portion) and benchmarked against
the existing float16 baseline with `k3_probe/benchmark_layer0_quantized.py`.
Reference is the float16 dense MLP output; error is measured on the MLP output
vector for one deterministic synthetic 7,168-wide hidden input, warmup 10,
100 iterations.

| config | compression | quantized median ms | fp16 median ms | speedup | relative L2 | max abs error | peak Metal MiB |
|---|---|---|---|---|---|---|---|
| MXFP4 bits=4 group=32 | 3.765x | 0.883 | 2.889 | 3.27x | 0.1507 | 12.375 | 11080.8 |
| affine bits=4 group=32 | 3.200x | 1.041 | 2.938 | 2.82x | 0.0980 | 8.797 | 2136.8 |
| affine bits=4 group=64 | 3.556x | 0.941 | 2.989 | 3.18x | 0.1103 | 10.371 | 2107.9 |
| affine bits=4 group=64, down_proj 8-bit | 2.743x | 1.157 | 2.914 | 2.52x | 0.0867 | 8.746 | 2107.9 |
| affine bits=8 group=32 | 1.778x | 1.744 | 2.876 | 1.65x | 0.00605 | 0.500 | 2367.8 |
| affine bits=8 group=64 | 1.882x | 1.599 | 2.928 | 1.83x | 0.00665 | 0.531 | 2338.9 |
| affine bits=8 group=64, down_proj 4-bit | 2.233x | 1.335 | 2.919 | 2.19x | 0.0702 | 5.734 | 2338.9 |

Every quantized configuration is faster than the float16 baseline; the dense
Layer 0 MLP is memory-bandwidth bound, so compression buys speed as well as
space. MXFP4 quantization cost about 2.4 seconds per projection and peaked at
11.08 GiB of Metal allocation, versus roughly 10 ms per projection and about
2.1-2.4 GiB for every affine configuration. This is a one-time offline
conversion cost, but the memory spike is unexplained and is not yet
investigated. MLX's MXFP4 mode is not more accurate than plain affine 4-bit
here: 0.1507 relative L2 at 3.765x versus 0.1103 at 3.556x for affine
group=64. 8-bit affine is roughly an order of magnitude more accurate per
compressed byte than any 4-bit configuration in this test (0.006 versus
0.09-0.15 relative L2).

**A correctness bug was found in this run — worked around at the time, and
since fixed upstream. It is the most reusable finding here.** MLX 0.29.3's
`mx.quantized_matmul(..., mode="mxfp4")` returned numerically garbage results
when the activation array was float16 — the output was roughly 4,500x too
large in relative L2 against a dequantize-and-multiply reference. With
bfloat16 activations the same call was correct to 0.0017 relative L2, and
with float32 activations it was exact. The weight dtype did not matter, and
`mx.dequantize(mode="mxfp4")` was correct in every case (it returns
bfloat16). This project's `load_bf16` helper casts every weight and
activation to float16, which is why the first MXFP4 measurement recorded a
meaningless 3.34 relative L2. The SiTU activation's tanh saturation (4.0 and
25.0 clamps) masked the true magnitude of the error, which is why it looked
like a plausible-but-bad number instead of an obvious overflow.
`benchmark_layer0_quantized.py` selected bfloat16 activations for MXFP4 mode
and float16 for affine mode as the workaround, and still does — it costs
nothing and remains correct now that the bug is fixed. It also exposes
`--activation-dtype` and prints a loud warning if relative L2 exceeds 1.0.
`k3_probe/tests/test_quantized_matmul_dtype.py` is a permanent regression
test asserting the correct paths agree with a dequantized reference; the
suite was 9 passing tests at the time. The project's own custom Metal
kernels in `mxfp4_metal.py` were never affected — this was an MLX built-in
bug, not a format problem.

**Resolution, July 28, 2026.** The bug is fixed in MLX 0.29.4 and later
(`mlx/ops.cpp` commit `ec72b44417`; root cause was `promote_types(x.dtype(),
bfloat16)` promoting non-affine-mode output to float32 while passing the raw
float16 buffer through unconverted). The project's default environment moved
from `.venv` (Python 3.9.6, MLX 0.29.3) to `.venv312` (Python 3.12.13, MLX
0.32.0); the repro's relative L2 went from 1.561588 (wrong) under the old
environment to 0.000316 (correct) under the new one. Feeding float16
activations into `mx.quantized_matmul(mode="mxfp4")` is no longer a trap in
this project's current environment, though the regression test and the
bfloat16-default workaround above remain in place. See METHODOLOGY.md,
"Environment migration, July 28, 2026," for the full migration record.

Interpretation, not measurement: applying these compression ratios to the
106.547 GiB non-expert portion of the checkpoint projects to roughly 30 GiB
at 4-bit affine group=64, roughly 33 GiB at 4-bit affine group=32, and
roughly 57 GiB at 8-bit affine group=64. The 4-bit projections keep the
handoff's "non-expert plus one active route fits in 128 GB" claim intact,
since one active packed route is 24.056 GiB; the 8-bit projection does not
comfortably. What is still unknown: this error is measured on one layer's MLP
output for a single synthetic input, not on token output quality, and it does
not yet say whether quantization changes downstream router decisions.

## Layer 0 quantization versus downstream router decisions

`bos_layers0-9_quantized_off_2026-07-27.json`,
`bos_layers0-9_q4_layer0_2026-07-27.json`,
`bos_layers0-9_q8_layer0_2026-07-27.json`,
`bos_layers0-9_q4_layer0_all_2026-07-27.json`, and
`bos_layers0-9_q8_layer0_all_2026-07-27.json` answer the open question from
the section above: whether Layer 0 quantization changes downstream router
decisions. It does, at 4-bit.

`benchmark_token_window.py` gained `--quantize-mode {off,affine,mxfp4}`,
`--quantize-bits`, `--quantize-group-size`, and `--quantize-scope {mlp,all}`.
Default is `off`, and the off run was verified to reproduce the pre-existing
`bos_layers0-9_2026-07-27.json` exactly in every per-layer output L2 and every
chosen expert set — the flags are true no-ops by default. Scope `mlp`
quantizes gate/up/down_proj; scope `all` additionally quantizes Layer 0's
eight linear attention projections (q/k/v/g/f_a/f_b/b/o_proj). Conv1d kernels
(last dim 4) and the A_log/dt_bias/o_norm vectors stay BF16 because they
cannot be group-quantized. All Layer 0 activations reaching these matmuls are
already float32 because `rms_norm` promotes, so the MLX MXFP4/float16 trap
documented above does not arise on this path.

`compare_route_divergence.py` compares a baseline run against others and
reports per-layer output-L2 difference and 16-expert-ID set overlap; its
output is `route_divergence_layer0_quant_2026-07-27.json`.

Measured on the real BOS token (163584) through dense Layer 0 and MoE Layers
1-9; BF16 baseline final Layer 9 output L2 = 169.861649:

| Layer 0 quantization | layers with all 16 expert IDs matching (of 9) | layers that diverged | final Layer 9 output L2 | change vs BF16 |
|---|---|---|---|---|
| affine 4-bit group=64, MLP only | 7 | Layer 2 (15 of 16), Layer 6 (15 of 16) | 169.814575 | -0.047, 0.028% |
| affine 8-bit group=64, MLP only | 9 | none | 169.860947 | -0.0007, 0.0004% |
| affine 4-bit group=64, MLP and attention | 8 | Layer 2 (15 of 16) | 169.784302 | -0.077, 0.045% |
| affine 8-bit group=64, MLP and attention | 9 | none | 169.858932 | -0.0027, 0.0016% |

Wall time and peak Metal memory, single token, Layers 0-9: BF16 baseline
2,758.97 ms / 5,019.16 MiB; 4-bit MLP 2,805.93 ms / 2,961.28 MiB; 8-bit MLP
2,842.6 ms / 3,308 MiB; 4-bit all 2,727 ms / 2,941.3 MiB; 8-bit all 2,969 ms /
2,941 MiB. Wall time is essentially flat across configurations because it is
dominated by Layers 1-9 expert-shard I/O, which Layer 0 quantization does not
touch. Peak Metal memory drops by roughly 2 GiB whenever Layer 0 is
quantized, but does not scale monotonically with bit width, which is more
likely a high-water-mark timing artifact than a steady-state footprint
difference.

Interpretation, not measurement: 8-bit affine quantization of Layer 0 is
route-preserving on this probe, while 4-bit is not — 4-bit flipped one of the
16 selected experts in one or two of the nine downstream layers. Final output
L2 moved by under 0.05% in every configuration, so an output-magnitude check
alone would have called all four configurations safe; the route comparison is
what exposed the difference. Also notable: quantizing attention as well as
the MLP at 4-bit removed the Layer 6 divergence while leaving Layer 2's, so
attention quantization noise partially cancelled MLP quantization noise in
this run. That is a genuine numerical effect, and it is a warning that route
stability at 4-bit is not something a single configuration can establish.

What is still unknown: this is one token, one layer window of nine MoE
layers, and one quantized dense layer out of 93. A flipped expert is not yet
known to be a quality regression, since the router's 16th-ranked expert
carries little weight. It does not measure token output quality, and it says
nothing about what happens when all 92 MoE layers' non-expert weights are
quantized rather than only Layer 0's.

One caveat to record honestly: the recorded `chosen_experts` is an unordered
top-16 set, because the selection uses NumPy `argpartition`, which does not
rank beyond the pivot. So "the top-1 expert changed" cannot currently be
determined, and `compare_route_divergence.py` reports set overlap as the best
available proxy. This is a known limitation, and a small future fix would
have the layer runner return route weights alongside IDs.

## Route concentration and top-k truncation

`route_concentration_2026-07-27.json`, `topk_truncation_divergence_2026-07-27.json`,
and `bos_layers0-9_topk{4,6,8,12,14,15,16}_2026-07-27.json` fix the caveat
above and ask a new question: is K3's real-token router weight concentrated
enough that a smaller top-k could stand in for the official top-16 selection?
New source: `k3_probe/analyze_route_concentration.py`.
`benchmark_multilayer.run_layer` gained a `top_k` parameter and now returns
route weights and expert IDs sorted by descending weight, so
`chosen_experts[0]` is the true top-1-by-weight expert rather than an
unordered set member. `benchmark_token_window.py` gained `--top-k`, and
`compare_route_divergence.py` gained a true top-1-by-weight comparison
wherever both compared runs carry `route_weights`.

Measured on the real BOS token (163584) through Layers 1-9, averaged across
those nine layers, top-k=16 baseline (`bos_layers0-9_topk16_2026-07-27.json`):

- Real-token routing is nearly flat: normalized entropy 0.973 (1.0 is
  perfectly uniform over 16 experts). Top 4 experts carry 38.6% of route
  weight, top 8 carry 62.5%, top 12 carry 82.3%. The single lowest-weighted
  expert carries 4.2%.

Truncating top-k -- with the kept experts' weights renormalized to sum to
what the full 16 summed to before the layer is computed with only those
experts -- gives, versus the k=16 baseline final Layer 9 output L2 of
169.861649:

| top-k | final layer 9 L2 | relative change | downstream layers whose expert set changed (of 9) |
|---|---|---|---|
| 15 | 169.867279 | 3.31e-5 | 0 |
| 14 | 169.876068 | 8.49e-5 | 0 |
| 12 | 169.876251 | 8.60e-5 | 1 |
| 8 | 169.860931 | 4.22e-6 | 3 |
| 6 | 169.847870 | 8.11e-5 | 4 |
| 4 | 169.808151 | 3.15e-4 | 7 |

The top-1 expert by weight never changed at any k down to 4. Renormalization
was verified to be applied and to matter: without it, k=15 alone would
shrink the MoE branch by about 5.8%, versus the ~0.003% actually observed.

Final-layer L2 is a signed-vector norm that can partially cancel and is
therefore a noisy proxy; the monotonic count of downstream layers with
changed expert sets (0, 0, 1, 3, 4, 7 as k falls from 15 to 4) is the more
trustworthy signal here.

What is still unknown: this is one token, one position, no prior attention
state, and 9 of 92 MoE layers. Hidden-state drift is not a quality
measurement. Whether the near-flat entropy generalizes to other tokens and
later layers is unknown, and is the real generalization risk before trusting
a reduced top-k anywhere.

## On-demand remote tensor reading

New source: `k3_probe/remote_safetensor_reader.py`. Fetches individual
tensors directly from Hugging Face using HTTP Range requests against
safetensors header offsets, caches headers under
`$HOME/Library/Caches/kimi-k3-probe/.headers/`, coalesces near-contiguous
tensors into single requests, and transparently falls back to a local
`pread` when a shard is fully downloaded.

- Verified byte-identical to local reads for 11 tensors across shards 1 and
  2 (sizes from 512 B to 484 MB), plus a 96-tensor batch. Full header
  comparison (dtype, shape, offsets) matched exactly for all 5,404 tensors
  in shard 2 and all 23 in shard 1.
- A 16-expert bundle (96 tensors, 267.75 MiB) coalesced into exactly 16
  Range requests with 0.0% padding overhead, fetched in 3.0-3.3 s = 80-89
  MiB/s while competing with the bulk download.
- Single-tensor latency: 115-410 ms cold, 160-235 ms with cached headers.
- Non-expert weight total recomputed from real headers: 114,404,258,816
  bytes = 106.55 GiB, confirming the earlier estimate.

Not exercised: the HTTP-200-instead-of-206 failure path and the
retry/backoff path were implemented but never triggered.

Interpretation, not measurement: a full forward pass needs the non-expert
weights (106.55 GiB) plus only the experts each router actually selects
(about 24.06 GiB), roughly 130 GiB rather than the full 1.42 TiB. This makes
a first token reachable without the complete checkpoint, though it does not
reduce what a full-fidelity local runtime eventually needs.

## Checkpoint layout and integrity tooling

New sources: `k3_probe/shard_priority.py`, `k3_probe/watch_integrity.py`.
Outputs: `shard_priority_2026-07-27.json`, `integrity_status_2026-07-27.json`.

Layout confirmed from the official weight index: each of the 93 layers
(0-92) lives entirely within one shard, shard N+1 holding layer N, with no
layer split across shards. Shard 94 holds `embed_tokens`, the final norm,
and `lm_head`. Shard 95 is the vision projector and shard 96 the vision
tower.

- Total checkpoint: 1,453.735 GiB across 96 shards. The set needed to
  generate one text token is 94 shards / 1,452.902 GiB. Shards 95-96
  (0.833 GiB) are not needed for text generation.
- Cumulative shards needed for a forward pass through Layer 0: 2 shards
  (6.6 GiB); through Layer 9: 11 shards (148 GiB); through Layer 45: 47
  shards (714 GiB); full 93 layers: 94 shards.
- Integrity check of everything complete on disk at the time: 14 ok, 0
  corrupt, 24 in progress, 58 missing. All 14 passed byte-size,
  header-parse, data-region, and tensor-count checks.
