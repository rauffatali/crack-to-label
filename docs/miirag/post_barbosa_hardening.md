# Post-Barbosa hardening invariants

This pass keeps Task Barbosa's architecture intact while protecting the surfaces that were most vulnerable during manual testing.

- The Annotator dataset is owned by Setup/Annotator. Human Loop and Trainer must never reload a handoff dataset into the global annotation session.
- Human Loop lifecycle state comes from the authoritative workflow state machine. Candidate decisions outrank handoffs; handoffs outrank feedback/review state.
- Resuming a Human Loop review from Setup restores the verified active model before opening Annotator.
- Dataset switching, policy mutation and lineage rollback remain locked through active review/candidate states.
- Candidate promotion remains PASS-only and training never auto-activates a model.
- Polling is single-flight and visibility-aware. Background tabs do not spend CPU repeatedly polling workflow/dashboard state.
- CPU training thread caps remain isolated to CPU workers. The existing 8-logical-CPU budget of 7 training threads is retained because it was previously validated for throughput without backend starvation; this hardening pass reduces orchestration/polling overhead rather than increasing native thread concurrency.
