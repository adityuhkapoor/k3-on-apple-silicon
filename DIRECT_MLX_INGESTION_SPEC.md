# Direct expert ingestion into MLX-owned/external unified memory

Status: implementation contract, 2026-07-28

## Objective

Remove the measured 13.985 ms/layer NumPy-to-MLX ingestion copy while
preserving the exact current MXFP4 bytes, tensor shapes, router order,
outputs, and production fallback.

This is a transient double/ring-buffer ingestion path, not an attempt to
retain the 1.347-TiB routed-expert table in MLX memory.

## Measured reason

For a page-cache-hot 16-expert layer:

- parallel exact `pread`: 3.410 ms;
- memoryview/NumPy views: 0.0425 ms;
- `mx.array` construction: 13.985 ms;
- following `mx.eval`: 0.0994 ms.

The opportunity is the bulk host-buffer-to-MLX ingestion, not name lookup,
NumPy metadata, or the evaluation barrier.

## Checkpoint invariant

Every routed expert is one 17,547,264-byte contiguous record. Its six
regions, in file order, are:

1. `w1_packed`: U8 `(3072, 1792)`, 5,505,024 bytes;
2. `w1_scale`: U8 `(3072, 112)`, 344,064 bytes;
3. `w2_packed`: U8 `(3584, 1536)`, 5,505,024 bytes;
4. `w2_scale`: U8 `(3584, 96)`, 344,064 bytes;
5. `w3_packed`: U8 `(3072, 1792)`, 5,505,024 bytes;
6. `w3_scale`: U8 `(3072, 112)`, 344,064 bytes.

The record length and every tensor boundary are multiples of the 16-KiB
Apple VM page size. File record starts have a constant non-page-aligned
remainder in the sampled shard; normal `pread` supports this.

## Native bridge contract

Build a small nanobind extension linked against the installed MLX 0.32.0:

```python
external_expert_reader.pread_expert(
    fd: int,
    absolute_offset: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]
```

Requirements:

- allocate one page-aligned 17,547,264-byte host/unified-memory record;
- issue an exact EINTR-safe `pread` loop into that allocation;
- release the Python GIL while allocating and reading;
- create six MLX U8 arrays over fixed page-aligned offsets using MLX's
  raw-pointer constructor and lifetime-safe shared ownership;
- do not copy the payload after `pread`;
- reinterpret only packed arrays as `mx.uint32` in Python, matching the
  existing path;
- expose diagnostic counters for bytes read, allocations, copies/fallbacks,
  and live external bytes;
- close no descriptors: descriptor lifetime remains owned by
  `SafeTensorShard`;
- raise a Python exception on short read, invalid descriptor/offset, or
  allocation failure.

The bridge must prove that the arrays retain valid storage after the native
call returns and until every derived MLX view/kernel has completed.

## Python integration contract

Add a default-off `external_expert_ingestion` switch to the expert-loading
path.

- On supported macOS/MLX builds, submit 16 native reads through the existing
  persistent 16-worker pool.
- Restore arrays to the router's original order.
- Keep the existing `read_packed_expert`/NumPy/`mx.array` path as the exact
  fallback.
- Do not combine all 16 experts into generic sliced MLX arena views; that
  exact experiment was 3.8% slower.
- Do not enable application expert caching or cross-layer prediction.
- Ensure buffers are not reused or freed until the consuming Metal work is
  complete.
- After the ownership and concurrency gates pass, a bounded pool may retain
  at most 16 released records (280,756,224 bytes) for reuse. Diagnostics must
  distinguish checked-out/live bytes from retained pooled bytes and system
  allocation count. Lazy callers must materialize each layer before returning
  its records to the pool.

## Correctness gates

Claude's independent tests and the implementation tests must verify:

1. all six arrays have exact shapes, dtypes, and byte content;
2. expert 0, middle, and final IDs across multiple layers/shards;
3. short reads and invalid offsets fail safely;
4. arrays remain valid after Python/native temporary objects are destroyed;
5. 16 simultaneous reads on one descriptor are race-free;
6. production and external paths produce exact per-expert outputs;
7. selected MoE output is exact;
8. layer routes, hidden outputs, logits, and token chain match;
9. no leaked external buffers after repeated layers/tokens;
10. peak active memory stays below the 62-GiB production guard.

## Performance gates

Run interleaved controls, not one baseline followed by one candidate:

- page-cache-hot Layer 1, at least 10 A/B pairs;
- first-touch/cache-bypassed samples with explicit caveat that
  `F_NOCACHE` is not proof of system-wide coldness;
- full-depth recurrent A/B with reset attention state and matched route;
- report read wall, native wrapping, first kernel consumption, total layer,
  full token, peak memory, and external live bytes.

Acceptance requires:

- exact outputs at every gate;
- no memory/lifetime failures;
- median full-token improvement outside run-order noise;
- no material tail-latency or peak-memory regression.

If the bridge is exact but not faster, retain it default-off with the result
documented. Do not change production defaults.
