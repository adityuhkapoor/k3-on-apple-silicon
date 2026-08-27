# RadixArk DSpark on the warm K3 MLX path

## Decision

Rejected for production autoregressive decoding. The candidate was lossless
against the current warm K3 control, but it was 5.17x slower on the measured
8-token session because the draft accepted only 1.17 emitted tokens per
verification window.

## Measured

| Path | Tokens | Wall time | Throughput | Exact IDs | Exact consumed logits | Exact consumed hidden | Decision |
|---|---:|---:|---:|---|---|---|---|
| Current warm sequential control | 8 | 27.2817 s | 0.2932 tok/s | — | — | — | Reference |
| RadixArk DSpark, width 7 | 8 | 141.1160 s | 0.0567 tok/s | Yes | Yes | Yes | Reject |

DSpark acceptance lengths were `[1, 1, 1, 1, 1, 2]`; equivalently, five
windows accepted zero draft tokens and one accepted one draft token. The
draft proposal computation took roughly 0.64–3.14 seconds per window; exact
target verification of each eight-position window took roughly 18.1–19.5 s.

The exactness check reconstructs the consumed target trajectory from the
accepted-prefix positions only. All eight control logits SHA-256 values and
all eight control final-hidden SHA-256 values match the speculative run, in
addition to the emitted token IDs.

Artifacts:

- `dspark_radix_mlx_baseline_8_2026-08-03.json`
- `dspark_radix_mlx_speculative_8_2026-08-03.json`
- `k3_probe/dspark_experiment.py` (default-off driver)
- `k3_probe/perfect_draft.py` (optional target hidden-state capture)

## Interpretation

This rejects the RadixArk draft *on this local runtime*, not speculative
decoding as a method. The candidate's target verifier is exact, but the
current 8-position layer-major verifier costs about 19 s per window. To beat
the 0.293 tok/s serial path, a width-7 draft would need near-complete
acceptance and/or a substantially faster verifier. The measured 1.17-token
acceptance is far below that requirement.

The draft checkpoint is the published RadixArk/Kimi-K3-DSpark 2B BF16 model,
loaded locally from its SHA-256-verified 4,498,585,858-byte safetensors file.
The candidate uses the target's existing 16-expert direct-grouped ingestion,
does not alter quantization or arithmetic order, and has no fallback path.

## Not promoted

- no production default changed;
- no public/private repository push made;
- no claim of a sustained speedup;
- no quality trade-off or approximate acceptance was allowed.
