# Lossless grouped KDA projection specification

## Objective

Reduce launch/scheduling overhead for KDA's independent hidden-input
projections without changing quantization, matrix arithmetic, output order,
state updates, routes, logits, or production fallback behavior.

## Phase 1: grouped Q/K/V

For resident affine-8 KDA weights, replace three independent
`mx.quantized_matmul` calls with one batched call over a prebuilt group:

- input: one vector of shape `(7168,)`;
- broadcast input: `(3, 1, 7168)`;
- grouped packed weights: `(3, 12288, packed_columns)`;
- grouped scales/biases retain one leading projection axis;
- grouped output: `(3, 1, 12288)`, sliced to Q, K, V in that exact order.

The grouped packed tensors must be assembled once during resident-cache
construction, never per token. After construction, the three original packed
allocations must be released or represented as zero-copy slices of the group;
steady resident bytes may not materially increase.

Plain dense weights and unsupported/mismatched quantized tuples use the exact
three-call fallback.

## Phase 2: Q/K/V plus output gate

The KDA output-gate projection also consumes only the original hidden vector
and has the same `(12288, 7168)` weight shape. After phase 1 passes, a second
candidate may group Q/K/V/G into one `(4, ...)` batch and start it before the
recurrent update.

Do not include the final output projection in this batch. It depends on the
recurrent result after output normalization and sigmoid gating.

## Phase 3: dependent output path

Treat recurrent update, output normalization/gating, and the final output
projection as a separate custom-kernel candidate. It must not be conflated
with phases 1–2 and requires independent exact-state and performance gates.

## Correctness gates

1. Batched Q/K/V arrays equal the three independent production calls exactly.
2. Multiple real KDA layers and deterministic inputs.
3. Plain-weight fallback is exact.
4. `kda_step` output, recurrent state, and Q/K/V convolution states are exact.
5. Four-step recurrent full-depth logits SHA-256, all routes, predictions,
   hidden norms, and token chain are exact.
6. No retained duplicate Q/K/V allocation and no memory growth across tokens.

## Performance gates

- Interleave independent and grouped modes.
- Report graph construction, first evaluation, and total.
- Measure phase 1 before phase 2.
- Run at least six steady reset-token full-depth pairs in alternating order.
- Run a four-step recurrent control/grouped pair.
- Accept only a median full-token improvement outside order noise with no
  material tail-latency, startup, or peak-memory regression.

The production default remains unchanged until all gates pass. An exact but
neutral/slower candidate stays default-off or is removed.

## Decision — rejected and rolled back (2026-07-28)

The generic leading-batch implementation was exact, but it failed the
performance gate:

- real layer-1 Q/K/V microbenchmark: 0.7261 ms grouped versus 0.7190 ms
  independent (about 1.0% slower);
- real layer-1 Q/K/V/G microbenchmark: 0.9265 ms grouped versus 0.8667 ms
  independent (about 6.9% slower);
- full-depth comparisons were contaminated by large process/thermal drift and
  therefore cannot override the isolated causal result.

The grouped resident tensors also required either retaining/copying the
original quantized arrays or materializing contiguous slices for the legacy
path. The production implementation and warm-server switches were removed.
Benchmark artifacts and the feature-gated test file remain as negative-result
evidence.

The next candidate must be a specialized Metal execution path, not a generic
batched `mx.quantized_matmul`: keep the three weight matrices independently
contiguous, issue one command/kernel where possible, cache the shared input
vector on-chip, and preserve each row's existing dot-product order exactly.
