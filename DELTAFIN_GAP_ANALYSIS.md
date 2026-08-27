# Deltafin portability gap (research note)

## Evidence

Deltafin's public optimization notes describe a native Metal MoE path that
executes MXFP4 dequantization, gate/up projections, SiTU, down projections and
ordered weighted reduction in one command buffer. It wraps page-aligned raw
expert spans with `newBufferWithBytesNoCopy`, retaining the mapping owner until
command completion. Its position-major path resolves each unique expert once
for several verified positions.

Those are architectural leads, not results for this repository. Deltafin's
published M1 Max exact-oracle median is 0.266 tok/s; its reported packed-int8
LM-head and position-major gains use a different PyTorch/Metal runtime and do
not establish K3 Apple-Silicon equivalence here.

## Current gap in this repository

- The native reader fills six separate MLX external arrays per 16-expert batch;
  it does not expose a single page-aligned expert-span ABI to Metal.
- `mxfp4_metal.py` contains a custom matvec, while the production path still
  uses MLX grouped MXFP4 expressions and separate stage dispatches.
- The existing grouped Metal gate/up candidate stacks arrays and leaves down
  projections and reduction on MLX; it is not the Deltafin whole-MoE design.
- Existing whole-shard mmap evidence was rejected because random page faults
  were much slower than pooled pread. Any zero-copy candidate therefore needs
  pooled, page-aligned pread spans, not demand-faulted whole-shard mappings.

## Exactness barrier

The Deltafin-style kernel is only eligible here if it reproduces, for every
captured case and every promoted recurrent session:

1. token IDs and logits hashes;
2. hidden-state hashes and norms;
3. ordered expert IDs and route weights;
4. KDA and MLA state roots;
5. the production MXFP4 arithmetic and reduction order;
6. no fallback, no swap growth and bounded memory.

A token-equivalent or approximate-float Metal result is not lossless under this
project's protected-observable contract. The candidate must remain default-off
until the isolated real-case → full-layer → 92-layer → 16-token → 64-token →
three-session gates pass.

## Next decisive experiment

Build a bounded native span ABI and a one-layer Metal whole-MoE candidate. The
first gate should compare one captured real layer against the MLX grouped
reference, with a CPU/MLX oracle and dispatch/copy counters. Only if exactness
passes should it be timed. The first performance threshold is 1.10x isolated
layer median; otherwise retain it as diagnostic and do not spend a full-model
run.

## First real-weight probe

The public Deltafin bridge was compiled in an isolated workspace and run on a
captured real layer-33 case. It returned successfully in 49.57 ms, but its
output differed from the protected MLX reference by max-abs `1.1920929e-7`
(bit-exact: false). The shard record began at offset 4400 modulo 16 KiB, so
the bridge also used its staging path rather than zero-copy wrapping. The
artifact is
`benchmark_results/experiments/deltafin_metal_whole_moe_real_case_rejection_2026-08-01.json`.

This rejects the unmodified Deltafin kernel for this lossless objective. It is
useful evidence about the architectural gap, not a speed claim.
