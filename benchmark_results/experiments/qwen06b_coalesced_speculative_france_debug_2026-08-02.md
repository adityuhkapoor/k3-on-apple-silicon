# Qwen speculative decode with coalesced-router verifier

The Wafer GLM5.2 article's most relevant lossless mechanism is speculative
decoding with exact target verification. We connected the existing pinned
Qwen3-0.6B drafter to the existing coalesced-router layer-major verifier,
behind a default-off switch.

The real run preserved the target token IDs exactly, but accepted **0** draft
tokens. With draft latency included, two generated tokens took:

| Path | Median | Rate |
|---|---:|---:|
| Sequential target | 6,267.24 ms | 0.3191 tok/s |
| Qwen + coalesced verifier | 12,162.04 ms | 0.1644 tok/s |

Decision: reject. The candidate is exact, but this drafter does not provide
useful acceptance on the tested K3 context and its proposal/verifier work
approximately doubles wall time. It remains default-off and does not change
the sustained baseline.

Evidence: `/tmp/k3-qwen06b-coalesced-speculative-france-debug-raw.json`.
