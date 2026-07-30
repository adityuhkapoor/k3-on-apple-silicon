# Direct-grouped sustained 64-token generation — July 30, 2026

## Verdict

The best representative end-to-end throughput measured so far is
**0.2798 token/s average** over a fresh-process, 64-token genuine
autoregressive sequence. Median token latency was **3.544 s**, equivalent to
**0.2822 token/s**. This supersedes the short three-token sequence as the
headline sustained measurement; the 1.514 token/s fresh-BOS result remains a
hot single-token diagnostic, not representative throughput.

## Method

- Fresh warm-server process and first run of this exact configuration.
- One-time 55.54-GiB residency build excluded from token timing.
- Full 93-layer recurrent attention state.
- Greedy autoregressive generation beginning at token 163584.
- Direct grouped expert ingestion enabled.
- Expert cache and cross-layer prefetch disabled.
- Compact output with per-token output digests.

## Results

| Metric | Result |
|---|---:|
| Tokens | 64 |
| Total token time | 228.750 s |
| Aggregate average | **0.2798 token/s** |
| Mean latency | 3.574 s/token |
| Median latency | 3.544 s/token |
| Median-latency throughput | **0.2822 token/s** |
| p90 latency | 3.815 s |
| p95 latency | 3.867 s |
| p99 latency | 4.005 s |
| Minimum latency | 3.032 s |
| Maximum latency | 7.493 s |
| Mean expert-read time | 1.332 s/token |
| Median expert-read time | 1.365 s/token |

The first token took 7.493 s and included first-use compilation/startup work.
Tokens 2–64 averaged 3.512 s/token, or **0.2847 token/s**. The inclusive
64-token value remains the primary result.

An earlier independent fresh-process attempt completed 64 tokens in
234.605 s (**0.2728 token/s**) but its detailed output was truncated by an
output-formatting pipeline error. It is replication evidence only, not the
canonical per-token artifact.

Machine-readable evidence:
`direct_grouped_sequence64_fresh_2026-07-30.json`.
