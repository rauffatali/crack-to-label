# Human Loop feedback-aware learning follow-up

This task captures the research/engineering work requested in Rauf's review of PR #42 that is intentionally broader than the V0 -> V1 lifecycle blockers fixed in that PR.

## Goal

Make the Human Loop learn from the *meaning of each reviewed prediction*, rather than only fine-tuning on the final image-level segmentation target.

## Required work

1. **Per-prediction feedback records**
   - Give each predicted instance a stable prediction identity.
   - Record accepted, corrected, redrawn and rejected at prediction level.
   - Support mixed outcomes on one image without flattening them into one image-wide outcome.

2. **Feedback-aware training signals**
   - Preserve final supervised segmentation targets.
   - Represent rejected predicted regions as region-level hard negatives.
   - Represent corrected/redrawn predictions as correction-delta signals.
   - Represent explicitly added missed objects as missed-object signals.
   - Never silently downgrade unsupported signals; use the adapter feedback-signal capability contract.

3. **Frozen new-data evaluation holdout**
   - Freeze a holdout from newly reviewed data that is not used for V1 optimization.
   - Evaluate V0 and V1 on the exact same holdout.
   - Report per-error-type metrics for rejected false positives, missed objects and corrected geometry, alongside aggregate segmentation metrics.

4. **Replay / forgetting control**
   - Add configurable replay from the original V0 training set.
   - Freeze replay membership and provenance with the experiment.
   - Measure regression on the original validation distribution.

## Acceptance criteria

- One image with multiple predictions can retain different outcomes through freeze and materialization.
- A rejected false-positive region can coexist with a genuine crack elsewhere without turning the whole image into background.
- Missed-object feedback reaches a feedback-aware adapter as a distinct signal.
- Unsupported signals are explicitly reported by the selected adapter.
- V0 and V1 are compared on one immutable new-data holdout with per-error-type metrics.
- Replay membership is immutable and excluded from the new-data holdout.
- Existing baseline validation/test protections remain intact; the protected test set is not used for tuning or promotion.
