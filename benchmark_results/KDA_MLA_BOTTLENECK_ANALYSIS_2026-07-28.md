# Kimi K3 KDA/MLA attention bottleneck analysis

Date: 2026-07-28  
Machine: 128 GB Apple M5 Max, MLX 0.32.0  
Scope: layers 1–92, four recurrent steps repeated twice

## Correct layer distribution

The model does not use a simple early-KDA/late-MLA split. Among the 92 MoE
layers, 68 are KDA and 24 are MLA. MLA occurs at layers 3, 7, 11, ... 91,
plus layer 92; the remaining MoE layers are KDA. Layer 0 is also KDA but is
outside `run_layer`'s attention profile.

## Measurement caveat

The production-like upstream profile measured 583.93 ms for the combined
attention graph. The internal profiler then inserted an `mx.eval` after every
sub-operation. Those barriers deliberately destroy normal MLX fusion and
overlap, inflating the median diagnostic sum to 1,846.17 ms. Therefore the
internal rows rank optimization targets and expose relative structure, but
must not be added to production latency or presented as independent savings.

All four profiled recurrent steps exactly matched their control step in final
logit SHA-256, all expert routes, predicted token, and final hidden norm. A
second four-step profile reproduced the same token hashes.

## KDA diagnostic ranking

Eight-sample median across 68 KDA layers:

| KDA stage | Barrier-profile time | KDA diagnostic share |
|---|---:|---:|
| V projection | 321.56 ms | 21.1% |
| Q projection | 271.84 ms | 17.8% |
| K projection | 251.96 ms | 16.5% |
| Output-gate projection | 218.54 ms | 14.3% |
| Output projection | 200.25 ms | 13.1% |
| Recurrent update and query | 83.46 ms | 5.5% |
| Q causal convolution | 28.43 ms | 1.9% |
| Output norm and gate | 21.41 ms | 1.4% |
| Decay-B projection | 20.72 ms | 1.4% |
| K causal convolution | 20.67 ms | 1.4% |
| Decay-A projection | 20.44 ms | 1.3% |
| V causal convolution | 19.81 ms | 1.3% |
| Beta projection | 18.07 ms | 1.2% |
| **KDA diagnostic total** | **1,526.57 ms** | **100%** |

The five large projections account for 82.8% of the KDA diagnostic total.
The recurrent-state algorithm itself is only 5.5%; convolutions, decay,
beta, and norm/gating are individually small.

## MLA diagnostic ranking

Eight-sample median across 24 MLA layers:

| MLA stage | Barrier-profile time | MLA diagnostic share |
|---|---:|---:|
| Output projection | 89.65 ms | 28.1% |
| Output-gate projection + sigmoid | 89.45 ms | 28.0% |
| Query-B expansion | 45.69 ms | 14.3% |
| Query-A compression | 24.72 ms | 7.7% |
| KV-B expansion | 20.09 ms | 6.3% |
| KV-A compression | 11.92 ms | 3.7% |
| KV assembly/cache append | 5.95 ms | 1.9% |
| Output gating | 5.59 ms | 1.7% |
| Attention scores | 5.56 ms | 1.7% |
| KV latent norm | 5.47 ms | 1.7% |
| Query latent norm | 5.21 ms | 1.6% |
| Weighted-value reduction | 4.52 ms | 1.4% |
| Softmax | 4.45 ms | 1.4% |
| **MLA diagnostic total** | **319.59 ms** | **100%** |

At context lengths one through four, score calculation, softmax, and weighted
value reduction together account for only 4.5% of MLA's diagnostic total.
MLA is projection-bound at current context lengths, not attention-core-bound.
The cache-dependent rows did not grow materially over four steps; they will
become more important only at substantially longer contexts.

## Optimization priorities

1. **KDA Q/K/V projection launch fusion or batching.** They are independent
   for a token and represent 55.4% of KDA's diagnostic total. A candidate
   should concatenate or batch the three quantized projections without
   changing per-row quantization math or output ordering.
2. **KDA output-gate/output-projection kernel path.** Together they represent
   27.4% of KDA's diagnostic total, but they are separated by the recurrent
   result and cannot simply be executed as one matrix multiplication.
3. **Custom fused recurrent KDA kernel.** It can eliminate several state
   reads/writes and dispatches, but its measured ceiling is lower than the
   projection work. Exact state and output equality are mandatory.
4. **MLA output gate and output projection.** Together they represent 56.1%
   of MLA's diagnostic total.
5. **MLA query/KV branch concurrency or grouped dispatch.** The Q and KV
   branches are independent until score calculation. MLX's lazy scheduler may
   already overlap part of this, so only a full-token A/B can establish value.

## Deprioritized ideas

- Softmax optimization: about 1.4% of MLA diagnostics at current context.
- KV-cache append optimization: about 1.9%.
- Causal-convolution tuning: each convolution is small.
- Approximate latent MLA: the existing absorbed-latent path is not bit-exact
  and therefore does not satisfy the lossless production gate.
- Compiled attention: previously tested and removed because it was
  non-identical.

## Evidence

- `kda_mla_internal_profile_2026-07-28.json`
- `kda_mla_internal_profile_repeat_2026-07-28.json`
- `upstream_stage_attribution_2026-07-28.json`
