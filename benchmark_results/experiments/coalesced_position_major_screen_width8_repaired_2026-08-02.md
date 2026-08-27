# Coalesced router + position-major MoE screen

Status: **exact but rejected for promotion**.

The full-depth (93-layer), width-8 perfect-draft candidate combined
coalesced router staging with the position-major MoE implementation. All token,
hidden, logits, ordered-route, KDA-state, and MLA-state checks passed, with no
fallback.

| Path | Median wall time | Rate | Result |
|---|---:|---:|---|
| Reference | 32,574.81 ms | 0.2456 positions/s | baseline |
| Combined candidate | 32,257.54 ms | 0.2480 positions/s | 1.0098x |

The candidate is below the 10% isolated-promotion threshold and below the
stricter width-8 upper-bound requirement. The earlier coalesced-router-only
screen was 1.8053x, so adding the current position-major MoE implementation
does not preserve that gain. Its packed loading, gather/stack, and reduction
overhead dominate the saved router work.

This remains a useful negative result: the two switches are not additive in
their current implementations. No production default or sustained baseline
was changed.

Evidence: `/tmp/k3-coalesced-position-major-screen-width8.json` and the
coordinator progress artifact beside it.
