# Fable workflow-level review

You are reviewing the K3 optimization laboratory as an adversarial systems-methodology consultant. Do not search for another kernel optimization and do not run a resident model. Review whether the objective and workflow can reliably discover, measure, reject, promote, and preserve a real lossless >=1.0 average and median sustained autoregressive tok/s result.

Read the current repository and these artifacts first:

- PERSISTENT_OPTIMIZATION_LOOP.md
- AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md
- BENCHMARK_COORDINATOR_SPEC.md
- PERFORMANCE_CLAIM_VALIDATION_SPEC.md
- TRUSTED_RUNTIME_PROMOTION_SPEC.md
- WARM_RUNTIME_VERIFIER_INTEGRATION_SPEC.md
- HANDOFF.md
- benchmark_results/CURRENT_STATE.md
- benchmark_results/CURRENT_STATE.json
- benchmark_results/experiments/composition_sweep_inventory_2026-08-01.md
- benchmark_results/experiments/route_reuse_prefetch_candidate_2026-08-01.md
- benchmark_results/experiments/route_reuse_screen8_postreboot_v5.json
- k3_probe/bench_coordinator.py
- k3_probe/persistent_controller.py

Questions to answer:

1. Is the >=1.0 average-and-median sustained autoregressive objective correctly defined, physically plausible, and protected against accidental substitution by prefill, batch, perfect-draft, teacher-forced, or stale-process measurements?
2. Does the promotion ladder prove completeness, exactness, generalization, reproducibility, no fallback, clean memory, and no production regression at the required scope?
3. Are the controller, coordinator, warm wire, candidate registry, result schema, and durable checkpoint/evidence ledger actually connected? Identify every path where a good candidate can be rejected or a bad claim can pass.
4. Are host-state gates (swap, page-outs, compression, cache warming, temperature, process contamination) calibrated? Distinguish model-load setup effects from timed decode effects.
5. Does the workflow preserve evidence across reboot, interruption, schema changes, and stale locks? Inspect paths and atomicity, not intentions.
6. Is the current goal too narrow, too broad, or internally inconsistent? Recommend exact wording and non-negotiable invariants without lowering the goal.
7. Rank the five most important workflow repairs by evidence value per engineering hour. Do not propose model optimizations unless needed to demonstrate a workflow gap.

Classify every finding as MEASURED, DERIVED, or HYPOTHESIS and cite the exact file/artifact supporting it. Inspect code; do not rely on previous narrative.

Resumability is mandatory. Create/update these durable artifacts after every phase:

- benchmark_results/experiments/fable_workflow_review_checkpoint.json
- benchmark_results/experiments/FABLE_WORKFLOW_REVIEW_2026-08-02.md
- benchmark_results/experiments/fable_workflow_review_experiment_log.md

Checkpoint fields: phase, completed work, commands, artifacts, findings, rejected hypotheses, blockers, and exact next action. Write a partial report before any long analysis and update it frequently. Do not modify production defaults, commit, push, or start a resident model process. Finish with a decision tree: what must be repaired before the next hardware run, what evidence would prove the workflow trustworthy, and whether the >=1.0 goal remains valid.
