# Unique-union deferred-evaluation candidate

Status: implemented default-off; model-free staging/coordinator tests pass;
hardware gate pending clean memory state.

The existing unique-union layer-major path read each physical expert once but
still forced one output materialization per position. The new seam marks the
union-backed route as `defer_external_buffer_eval`, submits all positions for a
layer, then evaluates their outputs together before the union bank is reused by
the next layer. It is enabled only by `unique_grouped_ingestion`; ordinary
single-token and ordinary grouped paths retain their existing barriers.

Exactness contract:

- union bank is filled once and immutable during the layer;
- each position keeps its original route order, weights, quantized projections,
  activation, and reduction order;
- all position outputs are evaluated before the next layer refill;
- no production default changes.

The candidate has not been promoted. A full-depth hardware comparison must
prove token/logits/hidden/routes/KDA/MLA equality, no fallback, no swap growth,
and a sustained improvement before further elevation.
