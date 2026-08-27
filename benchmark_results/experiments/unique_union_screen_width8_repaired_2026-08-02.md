# Unique-union width-8 screen — repaired coordinator

Status: **rejected for promotion**.

The full-depth width-8 perfect-draft screen passed all protected observables:
token IDs, logits, final hidden digests, ordered routes, KDA root, and MLA root.
The coordinator also observed no fallback. Median wall time improved from
33,845.32 ms to 27,857.04 ms (**1.215× isolated speedup**), but the candidate
reported 0.2872 positions/tokens per second in this perfect-draft accounting,
not sustained autoregressive generation.

The decisive rejection is the native ingestion telemetry:

- 6,664 unique source records and 6,664 source reads;
- 116.93 GB read;
- **206.64 GB copied internally**;
- 280.76 MB scratch allocation.

Therefore this is read-deduplicated but not zero-copy. It cannot advance to
production or to the >1 tok/s claim. The result is retained as evidence that
source-read deduplication alone is insufficient; the next candidate must remove
the union-bank materialization/copy path while preserving the same exactness
checks.
