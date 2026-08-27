# Exact route-reuse page prefetch candidate

Status: implemented default-off; model-free tests pass; hardware A/B completed and rejected as slower.

## Rationale

The captured 16-token trace shows a mean consecutive-token selected-expert
set recall of 0.4426177536 (15 transitions × 92 layers). This is a measured
hint only. The current token's router remains authoritative; previous routes
are never substituted for current routes.

## Contract

`RouteReusePagePrefetcher` receives only exact selected expert IDs from the
previous token. It schedules bounded background `read_many` calls against the
same safetensor spans used by production ingestion, discards the bytes, and
returns no arrays to the numerical path. Direct-grouped ingestion remains the
consumer of the current token's route and preserves all arithmetic and
reduction order. Errors are telemetry, not fallback or semantic changes.

## Gate

Run one resident process through interleaved baseline vs direct-grouped plus
route-reuse page prefetch. Require exact token IDs, logits, hidden states,
ordered routes/weights, KDA/MLA roots, no fallback, and no swap growth. A
candidate is not promoted unless total sustained autoregressive throughput
improves by at least 10% across three clean sessions. A smaller exact result
is retained as composable-only.

## Post-reboot result

The coordinator-certified 8-token real warm-server screen completed after a
clean reboot. Outputs were exact for token IDs, logits digests, final-hidden
digests, and ordered routes in both interleavings. Median wall time was
31.639 s for A and 54.428 s for B, giving B/A = 0.5813x. The page-cache touch
workers competed with the production expert reads and made the path slower;
the candidate is rejected and will not advance to 16/64-token testing.
