# Coalesced-router width-8 screen — repaired coordinator

Status: **exact diagnostic advance; not production promotion**.

Full-depth (93 layers) width-8 perfect-draft verification passed token IDs,
logits, final hidden digests, ordered routes, KDA root, and MLA root checks with
no fallback. Median wall time fell from **32,162.61 ms** to **17,816.01 ms**,
an isolated **1.805× speedup**. The resulting perfect-draft rate is only
**0.4490 positions/tokens per second**, so it cannot satisfy the sustained
autoregressive goal.

This isolates a promising router/layer-major contribution: the previous
copy-heavy union screen was not required for the speedup. It does not justify
enabling the path or claiming a generation win. The next candidate must combine
this exact router staging with a position-major MoE implementation whose
ingestion and reduction are independently proven exact and faster.
