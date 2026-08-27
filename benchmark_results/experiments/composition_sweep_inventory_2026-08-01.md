# Sub-10% composition sweep (2026-08-01)

This is an evidence inventory, not a promotion claim.  Every result below was
read from an existing immutable artifact; no percentages are added together.

| Candidate | Scope | Exactness | Measured result | Classification | Can compose with direct grouped? |
|---|---|---:|---:|---|---|
| Router coalescing | 2-position, layer 47, layer-major replay | yes | 1.0213x median (2.13%) | diagnostic-only | uncertain: route preparation is a different stage, but not causal AR evidence |
| Double-buffered grouped ingestion | 4 consecutive full-depth tokens | yes token chain | 1.0071x steady-state median (0.71%) | composable-only pending clean rerun | yes in code; same grouped buffers, possible overlap with reads |
| Graph-build overlap | width-8 perfect-draft sequence | yes | 1.0046x wall (0.46%) | diagnostic-only | no valid AR evidence; already uses direct grouped |
| Persistent native fill workers | captured expert-fill boundary only | yes | 1.0077x median fill (0.77%) | diagnostic-only | likely, but fill-only and below measurement noise at E2E scale |
| Allocator-cache policy | full-depth paired sequence | yes | 0.9810x (1.90% slower) | rejected | no; slower and not orthogonal evidence |
| External async layer evaluation | one-token full-depth session | yes | 0.9892x (1.09% slower) | rejected | no; later session contradicted the earlier isolated signal |
| Union direct arrays | width-3 routed replay | yes | 1.1173x | rejected/diagnostic | no promotion: non-causal replay and uses stack/materialization |

## Compatibility decision

The only candidate with both (a) real consecutive autoregressive execution and
(b) a plausible path to coexist with the already validated direct-grouped
implementation is double-buffered grouped ingestion.  Its existing run is too
short and had a resident-memory ceiling, so it is retained as composable-only,
not promoted.  Router coalescing and graph overlap cannot be elevated from
replay results to sustained decode; persistent workers measured only a fill
micro-boundary.  The allocator and external-async candidates are excluded.

The cheapest valid factorial is therefore:

```
direct grouped (A) vs direct grouped + double-buffered grouped (A+B)
```

The scalar baseline is not repeated in this pass because direct grouped is the
current default-off production candidate and its scalar comparison is already
covered by the 64-token exact artifact.  A clean run must still compare A and
A+B interleaved in one resident process, with swap growth and exact protected
observables checked.  A+B is only eligible for promotion if the full sustained
gate clears; a 3–10% result remains composable-only.

## Safety state at inventory time

The host reported approximately 9.7 GiB of existing encrypted swap use.  This
is not a clean zero-growth starting point for a 64-token resident-model test.
No hardware composition run is claimed from this inventory; the run should be
started only after the coordinator records a clean memory/swap baseline.
