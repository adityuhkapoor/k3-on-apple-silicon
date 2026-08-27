# Easy-win lossless sweep

This is a screening record, not a production performance claim. The current
verified sustained reference remains the 64-token direct-grouped run at about
0.280 tok/s (median per-token latency about 3.544 s). No default or production
repository path was changed by this sweep.

## Results

| Candidate | Exactness | Measured effect | Decision |
|---|---|---:|---|
| Expert absolute-offset table | 4/4 model-free tests; no output arithmetic change | 1.183x slower cold metadata, 1.113x slower warm metadata | Reject |
| Skip route sort for top-k=16 | Compute arrays unchanged; diagnostic ordering would change | At most 0.075 ms/token | Diagnostic-only |
| Exit weight-bundle cache | Existing full-depth artifact exact | 0.99945x | Reject |
| Layer bundle cache | Existing exact result | 1.0176x; already enabled | Already harvested |
| Expert read-plan cache | Existing exact result | 1.0317x; already enabled | Already harvested |

The offset-table experiment is not promoted: it eagerly validates all experts in
a layer, whereas the current lazy per-expert plan is already memoized. Its
metadata cost is tiny compared with expert movement, but it is a regression,
not a speedup. The route-sort upper bound is too small to justify changing
protected route-reporting semantics.
