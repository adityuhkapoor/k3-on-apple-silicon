# Kimi K3 current verified baseline

Updated: 2026-07-30

This is the canonical, continually updated performance state. Raw benchmark
artifacts remain immutable; `CURRENT_STATE.json` points to the evidence and is
the machine-readable source of truth.

## Production headline

- Genuine four-step autoregressive generation with direct external expert
  ingestion: **24.026 s total**, **6.006 s/token mean**, **0.1665 token/s**.
- Per-step latency: **1.323, 12.988, 6.221, 3.494 s**.
- Token chain: `163584 → 220 → 41325 → 378 → 375`;
  decoded: `[BOS] 如图，在`.
- Resident/peak memory: **55.537 / 59.200 GiB**, guarded at 62 GiB.
- Previous production sequence: 29.921 s; current speedup: **1.245x**.
  The pre-hot-path comparable sequence was 50.71 s (**2.111x**).
- Original cold path was 72.5–80.2 s/token; warm serving is roughly
  **12.07–13.35x faster**, excluding its one-time residency build.
- Environment: Python 3.12.13, MLX 0.32.0 on GPU; checkpoint volume has
  approximately 300 GiB free.

## Best verified default-off candidate

Direct grouped expert ingestion is integrated behind
`direct_grouped_expert_ingestion=false` by default. It reads the selected 16
experts directly into six persistent projection-major MLX buffers and executes
the exact grouped MXFP4 expression without per-layer `mx.stack`.

- Twelve-case complete path: **7.080 → 5.153 ms**, 1.360x.
- Clean full-depth repeat: **907.1 → 660.5 ms/token**, 1.373x;
  **1.102 → 1.514 tok/s**.
- Three-token recurrent sequence: **13.392 → 11.460 s**, 1.169x;
  **0.224 → 0.262 tok/s**.
- Fresh 64-token recurrent generation: **228.750 s total**,
  **0.2798 tok/s average**, and **3.544 s median latency
  (0.2822 tok/s)**. p90/p95/p99 were 3.815/3.867/4.005 s.
- Exact logits/final-hidden hashes, routes, token chain, top-five output, and
  norms at every promotion gate.
- Peak memory **59.200 GiB**; grouped buffer **267.75 MiB**; zero failed or
  short native fills.

It remains default-off pending a broader sustained workload/quality run.
Details and rejected adjacent experiments are in
`experiments/DIRECT_GROUPED_INGESTION_RESULTS_2026-07-29.md`.

## Default-off layer-major verification experiment

Five uncontended, full-depth width-8 A/B repeats compared ordinary
token-major target execution with a layers-outer, positions-inner schedule:

- Token-major: **0.22698 tok/s median**, **0.22962 mean**,
  p10–p90 **0.22457–0.23754**.
- Layer-major: **0.47563 tok/s median**, **0.47723 mean**,
  p10–p90 **0.47158–0.48488**.
- Median paired speedup: **2.09587x**.
- Exact token IDs, logits hashes, hidden hashes, routes/weights, and final
  KDA/MLA state roots in all five repeats.

This is a perfect, zero-cost-drafter upper bound with 100% acceptance, not a
production generation benchmark. No draft model, acceptance policy, or
partial-accept rollback is integrated. The 64-token autoregressive result
remains the representative generation headline. Evidence:
`experiments/perfect_draft_layer_major_width8_sustained_median_5x_2026-07-30.json`.

The 64-token result is the representative throughput headline. The
1.514 tok/s fresh-BOS measurement is a hot single-token diagnostic and should
not be presented as average or median generation throughput. See
`DIRECT_GROUPED_SEQUENCE64_RESULTS_2026-07-30.md`.

## Secondary warm signal

The 16-position teacher-forced prose smoke measured **5.201 s mean** and
**3.850 s median** after startup (3.233–11.703 s), perplexity 3.988, and
13/16 true-next-token top-1 matches. This is a smoke test, not a corpus or
trusted-reference quality verdict.

## Integrity

- Checkpoint: 96/96 locally self-validating shards, 1.419663 TiB.
- Repository suite: **559 passed, 0 failed, 31 intentional feature-gated
  skips**; all Python modules compile.
- Direct expert ingestion: exact final logits/routes in six interleaved
  full-depth A/B pairs; steady median **1.839 → 1.707 s/token** (+7.75%).
  The bounded native pool retains 267.75 MiB and finishes with zero live
  external buffers and zero payload copies.
- Current read concurrency: 16 workers. Exact pairwise A/Bs retained 16 over
  both 12 workers (1.864 vs 1.915 s; +2.75%) and 14 workers
  (1.894 vs 1.933 s; +2.08%), and 15 workers
  (1.806 vs 1.836 s; +1.68%).

Update both this file and `CURRENT_STATE.json` only after an accepted change
passes the relevant exact-output and full-depth/autoregressive gates.
The canonical JSON records a SHA-256 fingerprint over the production-path
source files in addition to the Git commit history.
