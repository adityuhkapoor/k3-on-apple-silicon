# KDA QKV row-fusion screen — 2026-08-03

## Decision

**Reject the first implementation and the memory-neutral follow-up for
promotion.** The row-concatenation arithmetic is exact. The first layout
duplicated all resident Q/K/V tensors; the follow-up avoided that duplication
but still did not improve end-to-end time.

## Exactness evidence

- Quantized row concatenation and split projection outputs: bit-identical on
  real MLX affine-8-bit payloads.
- Complete dense KDA output and recurrent/convolution state: bit-identical in
  focused tests (`k3_probe/tests/test_kda_qkv_row_fusion.py`).
- Full-depth eight-token screen: token-chain digest and ordered-route digest
  matched between baseline and fused arms:
  `f29ee4c737269efe35d812316036e760bb2bb914d77dd8fdc1fe732832a5e2a2` and
  `d0686a171d19d918b519ad5ce53feb50500f3670e5a89f28e26f9be05745a803`.

## Hardware screen

One resident warm server, direct grouped ingestion, identical BOS/config:

| Arm | 8-token wall | Rate | Clean gate |
|---|---:|---:|---|
| Baseline Q/K/V | 28.26 s | 0.283 tok/s | screen only (page-outs) |
| Fused QKV | 52.29 s | 0.153 tok/s | rejected (2.88 GiB swap growth) |

The candidate was approximately **0.54×** the baseline and caused 2.88 GiB
of swap growth. The resident cache already held separate Q/K/V tuples; adding
the concatenated bank pushed the 62-GiB memory guard into swap. The strict
coordinator also rejected the run for page-out growth, so this is not a
promotion claim.

### Fused-only resident layout

The follow-up launched a separate warm process with a fused-only KDA layout
from warmup, so separate Q/K/V banks were never retained. It stayed within the
resident memory guard (`55.54 GiB`, `56.27 GiB` active, no swap growth in the
published screen) and preserved the exact token/route digests. Its 8-token
screen was **31.19 s / 0.256 tok/s**, versus the 28.26 s / 0.283 tok/s baseline
screen: approximately **0.91×**. The fused-only memory design therefore fixes
the first candidate's safety defect but not its performance.

## Interpretation

The arithmetic hypothesis survives, but MLX's single larger quantized matmul
did not beat three independent projections on this workload. Retrying this
same implementation or raising the memory allowance would not be justified.

## Next branch

The offline prompt-lookup acceptance check is also complete:

- 64-token real trace, width 8, max n-gram 8;
- 22 opportunities, 156 proposed tokens, only 4 accepted;
- 2.56% token acceptance, 0.182 mean accepted prefix, 0% full windows.

This trace does not support speculative decoding as the immediate route to
1 tok/s. The next worthwhile architectural work is a memory-neutral KDA
schedule/dispatch redesign (or a dedicated fused-only layout), not another
drafter or another duplicated resident bank.
