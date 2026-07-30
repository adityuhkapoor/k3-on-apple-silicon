# Methodology

How correctness, fidelity, and performance were established. This is the
canonical target for "see METHODOLOGY.md" references throughout the code and
benchmark docs.

## Baseline and fidelity

The established baseline that every optimization is measured against:

- **Always-resident non-expert ("spine") weights** — embeddings, attention
  projections, norms, dense Layer 0 MLP, and everything else outside the
  MoE routed experts — are quantized to **MLX affine 8-bit, group size 64**
  the first time each tensor is touched, then kept GPU-resident for the
  process lifetime (`k3_probe/resident_weights.py`). This is a deliberate
  fidelity/memory tradeoff to fit a 128 GB unified-memory budget: the
  non-expert portion alone is ~106.5 GiB in float16/bf16, which does not
  leave headroom for routed-expert weights and activation/attention state on
  a 128 GB machine.
  - 8-bit was chosen over 4-bit specifically because measurement showed
    4-bit **changes downstream MoE routing decisions** on real tokens (one
    or two of nine downstream layers had a different top-16 expert set),
    while 8-bit was measured **route-preserving** (zero downstream routing
    changes) with final-output L2 movement under 0.001%. See
    `benchmark_results/README.md`, "Layer 0 quantization versus downstream
    router decisions."
  - The MoE router's own gate weight is deliberately **excluded** from
    quantization: router logits are close enough between the top and
    16th-ranked expert on real tokens that 8-bit noise applied directly to
    the gate risked flipping selections; the gate is tiny regardless
    (~896×7168 per layer) so leaving it unquantized costs negligible memory.
- **Routed expert weights stay in the official Kimi K3 native MXFP4
  format**, exactly as shipped in the checkpoint — never re-quantized,
  re-packed, or approximated. `mxfp4.py` / `mxfp4_metal.py` decode this
  format; `mx.quantized_matmul(..., mode="mxfp4")` (native MLX) is used for
  routed-expert compute in production, having been measured 2.56x faster
  than this project's own custom Metal kernel once an upstream MLX bug
  (below) was fixed.
- Every subsequently accepted optimization preserved this baseline under the
  validation gate recorded for that experiment. Current promotion gates use
  byte-identical hashes; some early artifacts retained norms/routes rather
  than complete tensor bytes. Every candidate that produced an observed
  output difference was rejected, independent of speed. See
  [OPTIMIZATION_TIMELINE.md](OPTIMIZATION_TIMELINE.md).

## Reference-fidelity audit (2026-07-28)

Before this project audited itself against an external reference, every
correctness check compared new code against this project's *own* earlier
baseline — which cannot catch a bug present from the start. Moonshot's
reference implementation (`modeling_kimi_linear.py`, the text model;
`modeling_kimi_k3.py`, the vision wrapper around it) ships inside the
official checkpoint download and was used as an independent oracle:

- SiTU activation, MoE router (including the select-vs-weight subtlety where
  selection uses bias-corrected scores but returned weights come from the
  unbiased scores), Attention Residual mixing, Kimi Delta Attention (KDA),
  and Gated MLA were each checked line-by-line against the reference and
  matched.
- Because the reference's own code path needs CUDA/Triton kernels this
  project doesn't run, its logic was independently transcribed into NumPy
  and checked numerically: fp32 agreement of roughly 6e-8 to 6e-6 relative
  error per component against the reference; this project's native fp16
  path agreed to roughly 2e-6 to 1e-3 relative error, consistent with float
  accumulation noise. KDA could not be validated this way — the reference
  delegates it entirely to CUDA/Triton kernels with no CPU-runnable
  transcription available.
- One known, accepted difference: the reference upcasts activations to
  float32 internally; this project computes primarily in float16 (with
  float32 promotion at specific normalization points, e.g. `rms_norm`).
  Measured cost is roughly 1e-4 to 1e-3 relative per component.

## Exactness verification for accepted optimizations

Current promotion gates require byte-identical hashes for logits and final
hidden state and exact equality for routes and token output. Earlier
component/reference audits used explicit floating-point tolerances, and some
early optimization artifacts stored norms rather than complete tensors. The
recorded observables include:

- Output logits and final hidden-state L2 norms.
- Per-layer chosen-expert ID sets (and, where `--top-k` route weights are
  recorded, the true top-1-by-weight expert, not just set membership —
  routing selection is computed via `argpartition`, which does not order
  beyond the pivot, so early tooling could only compare unordered sets).
- The full token chain over multi-step autoregressive generation, including
  per-step content hashes where captured.

Representative adjacent A/B pairs from the 2026-07-28 warm-path work (all
exact on the criteria above): stage-barrier fusion 14.757→11.081 s; coalesced
expert reads 10.473→7.212 s; cached expert-read plans 7.848→7.000 s;
static-MoE/IO overlap 8.314→6.235 s. These do not compose additively — later
A/Bs are measured against the already-improved baseline, not against the
original.

## Environment migration (2026-07-28)

The project's default environment moved from `.venv` (Python 3.9.6, MLX
0.29.3) to `.venv312` (Python 3.12.13, MLX 0.32.0). Both are retained on
disk; `.venv` is the only environment that exactly reproduces every result
recorded before 2026-07-28 and remains available to bisect against the old
MLX build.

**Why:** `.venv` was pinned at MLX 0.29.3 — a side effect of Python 3.9 no
longer being supported by newer MLX releases, not a deliberate choice — and
carried a real upstream bug (below). Validation before switching the
default: the full test suite passed identically in both environments;
`final_hidden_l2` matched to 16 significant digits between environments;
full-depth top-5 output tokens matched. The migration changed no recorded
numeric result and delivered no measurable performance change (first-token
time 83.466 s vs 83.518 s, within noise) — its value was currency and the
bug fix below, not speed.

## The MLX MXFP4/float16 trap (historical, fixed upstream)

In MLX 0.29.3, `mx.quantized_matmul(..., mode="mxfp4")` silently returned
numerically garbage output — roughly 4,500x too large in relative L2 —
specifically when the activation array was float16. bfloat16 activations
gave 0.0017 relative L2 against a dequantize-and-multiply reference;
float32 activations were exact; the weight dtype did not matter, and
`mx.dequantize(mode="mxfp4")` was always correct. This project's helper for
loading bf16 weights cast activations to float16, which is why the first
MXFP4 measurement recorded a meaningless relative-L2 error — the SiTU
activation's tanh saturation happened to mask the true magnitude of the
error, making it look like an ordinary numerical discrepancy rather than an
overflow.

The workaround (selecting bfloat16 activations for MXFP4 mode, float16 for
affine mode) predates the fix and is kept in place even after upgrading,
since it costs nothing and remains correct either way.
`k3_probe/tests/test_quantized_matmul_dtype.py` is a permanent regression
test for this. Root cause, fixed in MLX 0.29.4 and later: `promote_types`
was promoting non-affine-mode output to float32 while passing the raw
float16 buffer through unconverted. This project's own custom Metal MXFP4
kernel (`mxfp4_metal.py`) was never affected — the bug was in MLX's
built-in path, not in the K3 weight format.

## Known limitations of the harness itself

- Route comparisons before route-weight capture existed relied on
  `argpartition`-based unordered top-16 sets; "the top-1 expert changed" was
  not answerable until the harness was extended to record route weights.
- Several results (e.g. the 16-position teacher-forced perplexity smoke) are
  explicitly documented as smoke tests, not corpus-level quality claims —
  see the caveats recorded alongside each result in `benchmark_results/`.
- Warm-server timing comparisons across configurations must interleave runs
  rather than run each configuration's repeats back-to-back, because
  OS page-cache warmth measurably shifts results between runs in the same
  process. `warm_client.py` responses report `run_index` and
  `config_run_count` specifically so this is visible rather than silent.
