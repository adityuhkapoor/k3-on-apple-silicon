# Expert residency branch — deferred, not abandoned

## Current evidence

The sustained-hot experiment ran two exact 64-token sessions in one resident
warm process:

- Session 1: 0.2763 tok/s, 1,254 ms/token expert-loading bucket.
- Session 2: 0.2800 tok/s, 1,325 ms/token expert-loading bucket.
- Token IDs, logits, hidden digests, and ordered routes matched exactly.

The 1.3% wall improvement is noise-sized, and expert loading was actually
slower in the second session. Therefore page-cache warmth by itself is not the
current dominant bottleneck. This branch is deferred rather than rejected.

## Re-entry condition

Return to this branch after the KDA/deferred-synchronization path has been
reduced. Re-run only if expert movement is still at least 25% of total wall
time after that change. If it falls below 15%, close the branch for the current
hardware/model configuration.

## Next experiments when reopened

1. **Working-set census:** measure per-layer expert reuse over at least three
   independent 64-token sessions, separating logical payload bytes from actual
   native reads, cache hits, and page faults.
2. **Pinned native expert bank:** reserve a bounded bank for the most frequently
   reused experts, with direct grouped reads into final buffers. Compare 8, 16,
   and 32 GiB capacities against the same interleaved baseline.
3. **Route-aware asynchronous prefetch:** use only measured previous-route
   recall to issue native reads during KDA/MLA work. Do not use the rejected
   touch-worker/page-cache approach.
4. **Cross-token/layer residency:** test whether projection-major layout can
   retain experts across adjacent layers without duplicating MLX arrays or
   increasing swap.

## Gates

Every reopened candidate must preserve exact token IDs, logits, hidden states,
routes/weights, KDA/MLA roots, quantization metadata, and arithmetic order.
Require at least three interleaved 64-token sessions, coordinator-owned timing,
zero swap/page-out growth, no fallback, and at least 10% end-to-end improvement
before promotion. Isolated cache-hit gains remain diagnostic only.
