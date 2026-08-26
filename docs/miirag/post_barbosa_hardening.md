# Post-Barbosa hardening invariants

This pass keeps Task Barbosa's architecture intact while protecting the surfaces that were most vulnerable during manual testing.

- The Annotator dataset is owned by Setup/Annotator. Human Loop and Trainer must never reload a handoff dataset into the global annotation session.
- Human Loop lifecycle state comes from the authoritative workflow state machine. Candidate decisions outrank handoffs; handoffs outrank feedback/review state.
- Starting or continuing Human Loop review re-establishes the durable review session and restores the verified lineage-owned active model before opening Annotator.
- Standard **Resume annotation** remains a direct standard-annotation resume; it must not unexpectedly open the Human Loop mode chooser.
- A model-bound campaign may change from Dataset A to another compatible dataset while feedback is still being collected. Setup therefore permits dataset switching during `REVIEW_IN_PROGRESS` when there are no dirty/saving/preview annotation operations. Compatibility and enrollment are enforced when the new Human Loop review session starts.
- Dataset switching locks once feedback is ready/frozen or training/candidate decision is underway. Human Loop policy mutation and lineage rollback remain locked throughout active review/candidate states.
- Candidate promotion remains PASS-only and training never auto-activates a model.
- Polling is single-flight and visibility-aware. Background tabs do not spend CPU repeatedly polling workflow/dashboard state.
- CPU training thread caps remain isolated to CPU workers. The existing 8-logical-CPU budget of 7 training threads is retained because it was previously validated for throughput without backend starvation; this hardening pass reduces orchestration/polling overhead rather than increasing native thread concurrency.
