# Step 3B — Standalone Trainer UI audit

Purpose: validate the standalone Trainer flow without adding redundant or dataset-specific UI.

## Hard UX rules

- No EdmCrack600-specific Trainer screen or control.
- No duplicate Start Training controls.
- No placeholder navigation tabs that expose non-functional surfaces.
- Reuse the existing Trainer components, state, API calls, styling tokens, and responsive grid patterns.
- Every visible control must have a working backend/state action.
- Training progress and results stay in the existing LocalTrainingPanel / TrainingRunsPanel flow.
- Authoritative frozen-split information appears inside the existing SnapshotPlanningPanel only when the loaded dataset actually carries a verified manifest.
- Datasets without an authoritative manifest retain the existing split controls.

## Audit findings

1. `NewTrainingPanel` still rendered a legacy Trainer-foundation card with a disabled `Start Training` button. This duplicates the real executable Start Training control in `LocalTrainingPanel` and can mislead users into thinking training is unavailable.
2. Top-level `Custom Models` and `Compute` tabs render placeholder-only `EmptyPanel` content. They add navigation without functional capability. Compute is particularly misleading because hardware recommendation and local execution are already integrated into the real training workflow.
3. The core workflow components are already separated by responsibility:
   - model selection;
   - training-data readiness;
   - draft + machine-aware parameters;
   - split/snapshot planning;
   - immutable materialization;
   - execution preflight;
   - live training/progress/results;
   - run history.
4. Responsive layout already uses `grid-cols-1`, `sm:*`, `md:*`, `lg:*`, and `xl:*` breakpoints throughout the active workflow. New Step 3 work should preserve those patterns rather than introduce fixed-width duplicate panels.

## Step 3B UI action

Keep only functional top-level tabs:

- New Training
- Training Runs

Remove the obsolete disabled foundation Start Training card and placeholder-only Custom Models / Compute tabs. No workflow capability is removed: hardware recommendation, execution status, checkpoints, progress, graphs/results, and run history remain in their existing functional components.
