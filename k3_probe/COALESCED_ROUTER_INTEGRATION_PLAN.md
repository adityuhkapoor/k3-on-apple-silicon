# Exact coalesced-router integration plan

`choose_experts_coalesced()` constructs one unchanged score expression per
position, evaluates those expressions once, and applies the existing NumPy
top-16 selection to each readback in position order.  Neither `run_layer()`
nor the warm path uses it by default.

The experimental integration is a paused continuation within `run_layer()`:

1. `prepare_layer_router_input()` executes exactly the current input
   residual, RMSNorm, KDA/MLA step, prefix accumulation,
   MoE residual, and post-attention RMSNorm for one position.  It returns an
   opaque, single-use prepared value containing `moe_input`, gate/correction,
   and the next attention state.  The caller advances the attention state
   after every position before preparing the next one.
2. `finish_layer_from_precomputed_route()` resumes the original post-router
   portion of `run_layer()`.  It accepts one prepared value plus preselected IDs and
   weights, then performs expert reads, static-MoE preparation, routed expert
   computation, and the final residual addition in the same original
   position order and the same `compute_ids` order.

`verify_layer_major_exact()` opts in only behind its explicit,
default-false `coalesced_router_scoring` argument:

```text
for layer:
    prepared = [prepare(position 0), prepare(position 1), ...]  # sequential
    routes = choose_experts_coalesced([item.moe_input for item in prepared])
    for item, route in zip(prepared, routes):
        finish_layer_from_precomputed_route(item, route)         # sequential
```

The public preparation/finish seam fails closed for malformed, duplicate,
out-of-range, nonpositive, or wrong-length routes, and preparation is
single-use. The direct grouped expert mode keeps its existing refill
synchronization in each finish call. `verify_layer_major_exact()` does not
expose profiling, prefetch, or observer options, so none are implicitly
enabled by this experimental route.

Required verification before enabling the option beyond synthetic tests:

1. Compare every prepared `moe_input`, route IDs, route weights, layer output,
   KDA state, and MLA state byte-for-byte against the old position loop for
   windows of 1, 2, and 8 tokens.
2. Compare the complete golden-route and recurrent-state roots for at least
   one KDA and one MLA layer window.
3. Confirm default `verify_layer_major_exact()` retains the current call
   schedule and output records exactly; do not infer transactional isolation
   from a shallow copy of the attention-state mapping.  Any transactional
   guarantee must be proven from the concrete state objects and their update
   behavior.
