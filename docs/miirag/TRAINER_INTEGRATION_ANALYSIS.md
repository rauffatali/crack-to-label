# MIIRAG / Trainer Integration Analysis

Status: Phase 1 analysis only. No Trainer code has been merged into `miirag-human-loop` yet.

## 1. Branches reviewed

Current MIIRAG branch:

- `miirag-human-loop`

Trainer branch supplied by the team:

- `feature/trainer-device-recommendation-ahmad`

Both branches descend from the same Team3 `main` baseline commit:

- `66a607a4f3ee3ade9363916be00f47d7ee65d0bb` (`Add user guide and annotator layout`)

At the time of this analysis, the Trainer branch is 12 commits ahead of that baseline. The MIIRAG branch and Trainer branch have diverged from the same common ancestor, so integration must preserve two substantial independent development histories rather than treating Trainer as a small patch.

The latest Trainer feature branch includes the earlier Trainer visibility and Apple MPS work plus two later commits for machine-aware configuration recommendation and training-result presentation.

## 2. What the Trainer branch actually contains

Trainer is a standalone training subsystem, not a helper function inside the annotator.

Its implementation spans:

- `core/trainer/` — model-family capabilities, adapter/executor contracts, data readiness, snapshot planning/materialization, durable execution, path/worker identity, checkpoint policy;
- `core/models/train/ultralytics/` — checkpoint acquisition/loading boundaries;
- `models/train/ultralytics/` — real Ultralytics execution and hardware recommendation;
- `gui/web/backend/api/trainer.py` — Trainer API;
- `gui/web/frontend/src/pages/TrainerPage.tsx` and `components/trainer/` — standalone Trainer UI;
- durable run/snapshot registries and explicit lifecycle handling;
- extensive Trainer documentation and tests.

The documented Trainer lifecycle is intentionally layered:

1. Capability discovery.
2. Training-data readiness.
3. Model-specific planning / compatibility.
4. Deterministic split and immutable snapshot specification.
5. Physical immutable snapshot materialization.
6. Durable local execution / dry-run supervision.
7. Real Ultralytics local training.
8. Evaluation / model registration / activation are explicitly left for a later boundary.

This separation matches the supervisor requirement that Trainer remain an independent system entity and that Human-in-the-Loop reuse it rather than own the generic training engine.

## 3. Trainer strengths that MIIRAG should reuse

### 3.1 Standalone training architecture

Trainer can exist independently of Human Loop. A user can select training data, choose a supported model, prepare a training snapshot, start training, inspect progress, and retain the produced checkpoint without enabling MIIRAG.

This directly matches the requested architecture:

- Trainer uses images/annotations to train models.
- Human Loop collects feedback and may later invoke Trainer with feedback-derived training data.

### 3.2 Training-data readiness and provenance

Trainer distinguishes two source domains:

- `source_dataset` — annotations delivered with the dataset;
- `app_output` — annotations explicitly saved/approved inside Crack-to-Label.

It uses stable image identities, digest-bound readiness, explicit approval, class resolution, geometry validation, deterministic ordering, and non-merging source policies.

MIIRAG currently has its own dataset audit, baseline split, feedback guard, feedback store, and feedback materialization. These are scientifically important and must not simply be deleted. Instead, we should define a clean conversion boundary from a MIIRAG-approved scientific dataset/batch into a Trainer-consumable immutable training snapshot.

### 3.3 Immutable snapshot architecture

Trainer separates:

- a semantic snapshot specification;
- a materialized immutable snapshot;
- a training run;
- one or more execution attempts.

Snapshot creation physically copies and hashes data, rejects path escapes/links, records deterministic manifests, and atomically promotes a complete snapshot. This is substantially stronger than MIIRAG's current direct preparation-and-train flow for long-running/recoverable training.

### 3.4 Durable process supervision

Trainer has a durable SQLite run registry, explicit attempt history, event streams, heartbeats, cancellation, restart reconciliation, artifact verification, and process ownership checks.

MIIRAG currently uses a simpler background-job layer around direct Python training calls. For long CPU/GPU jobs, Trainer's process-supervision model is the stronger implementation and should become the shared execution layer.

### 3.5 Training progress

Trainer emits structured events including:

- training started;
- epoch started/completed;
- batch progress;
- validation started/completed;
- checkpoint saved;
- training completed.

Its frontend already plots real epoch metrics and shows best validation result. This directly addresses the earlier problem where users could not tell whether a long training operation was progressing.

### 3.6 Hardware-aware recommendation

The latest Trainer branch includes `models/train/ultralytics/hardware_recommendation.py`.

It inspects:

- CPU thread count;
- total/available system memory;
- NVIDIA CUDA availability and free/total VRAM;
- Apple MPS availability.

It recommends hardware-dependent parameters:

- device;
- batch size;
- image size;
- workers;
- AMP.

The UI presents the detected hardware and rationale and lets the user override the recommendation.

This is closer to the supervisor request than MIIRAG's current device dropdown / simple image-size defaults.

Important limitation: the recommendation is heuristic and based on available memory thresholds. It does not yet run the iterative trial allocation / mini-training search proposed during the mentoring discussion. A later integration phase should decide whether the current conservative heuristic is sufficient for the capstone or whether a bounded probe should be added.

### 3.7 Resource ownership / inference unload

Trainer has explicit policies for accelerated training while an inference model is active. It can require user confirmation before unloading inference, drain prediction locks, acquire exclusive execution ownership, and release it after terminal states.

This is useful for MIIRAG because the same local machine may be used for annotation inference and V1 training.

## 4. Critical Trainer limitation for MIIRAG

The operational Trainer adapter is currently **YOLO11 object detection**, not YOLO segmentation.

`core/trainer/families.py` knows that `yolo11-segmentation` exists in the Model Lake, but no training adapter is registered for it. The active adapter is:

- family: `yolo11-detection`
- adapter: `ultralytics-yolo-detection`
- task: object detection
- required representation: boxes

The Trainer data/snapshot pipeline therefore currently converts source annotations into canonical boxes and then YOLO detection labels.

MIIRAG's scientific experiment is based on **YOLO11 segmentation** with image masks/polygons and evaluates raster mask IoU/Dice. We must therefore **extend Trainer with a segmentation training adapter and segmentation snapshot conversion**, rather than changing MIIRAG into an object-detection experiment.

This is the main integration engineering task.

## 5. What MIIRAG already provides that Trainer does not

### 5.1 Scientific V0 baseline

MIIRAG currently owns:

- dataset audit;
- mask-semantics verification;
- a frozen train/validation/test split;
- YOLO segmentation data preparation;
- V0 training/retraining;
- versioned baseline checkpoints;
- raster mask evaluation.

The EdmCrack600 profile pins the verified 420/90/90 split.

### 5.2 Human Loop feedback semantics

MIIRAG records and classifies feedback states:

- Accepted;
- Corrected;
- Redrawn;
- Rejected.

It records proposal/final geometry and model-version attribution.

The upcoming integration must keep these semantics. In particular, Rejected will become a first-class valuable feedback state rather than being discarded from the research pipeline.

### 5.3 Train-only scientific guard

MIIRAG prevents Human Loop adaptation feedback from being collected from the frozen validation/test portions of the scientific dataset.

This is not a generic Trainer responsibility and must remain a MIIRAG scientific guard.

### 5.4 Feedback freezing and experiment snapshots

MIIRAG already freezes eligible feedback batches, creates a deterministic feedback train/validation split, materializes a feedback dataset, and freezes experiment/promotion rules before candidate evaluation.

Trainer's immutable snapshot layer should eventually replace the low-level materialization/execution mechanics where appropriate, but MIIRAG must remain the owner of **which feedback is scientifically eligible and why**.

### 5.5 Model lifecycle

MIIRAG already supports:

- baseline / candidate / active / superseded / rejected model states;
- V0 versioned retraining;
- V1 candidate registration;
- evaluation gates;
- manual promotion;
- rejection;
- rollback;
- automatic restoration of the active model into the annotator runtime.

Trainer explicitly defers evaluation, Model Lake registration, activation, and rollback to a future phase. Therefore MIIRAG's lifecycle should remain the promotion/evaluation owner after Trainer produces a checkpoint.

## 6. Important overlap / duplication

Both branches currently contain a concept named training adapter.

Trainer:

- `core/trainer/contracts.py`
- `core/trainer/registries.py`
- `models/train/ultralytics/...`

MIIRAG:

- `core/miirag/adapters.py`
- `YOLOSegmentationAdapter`
- direct `YOLO(...).train(...)` invocation.

Target direction: Trainer should become the generic execution adapter layer. MIIRAG should not maintain a second independent generic training framework once Trainer segmentation support exists.

MIIRAG may keep a small Human-Loop orchestration adapter/interface if useful, but it should delegate execution to Trainer rather than importing Ultralytics directly.

## 7. Hardware overlap

MIIRAG currently exposes a lightweight `_hardware_payload()` in `gui/web/backend/api/miirag_project.py` that:

- imports PyTorch in the backend process;
- detects CPU/CUDA/MPS;
- offers device choices;
- derives simple image-size/worker defaults.

Trainer's hardware path is stronger:

- isolated / metadata-oriented checks;
- explicit CUDA/MPS support;
- system RAM/free RAM;
- free/total VRAM;
- recommended batch size;
- AMP policy;
- training preflight;
- inference resource ownership.

Target direction: MIIRAG should consume Trainer's recommendation/preflight service rather than maintain a competing hardware policy.

## 8. Data-model mismatch to resolve

Trainer's current YOLO implementation is detection-first:

- explicit boxes are direct targets;
- polygons are reduced to bounding boxes;
- semantic masks are rejected as ambiguous;
- snapshots contain canonical detection JSON;
- the derived Ultralytics dataset writes detection labels.

MIIRAG requires segmentation:

- polygons/masks must remain segmentation geometry;
- masks must not be reduced to bounding boxes;
- empty/negative feedback requires a deliberate segmentation policy;
- raster mask IoU/Dice remain the scientific metrics.

The integration must introduce a `yolo11-segmentation` operational Trainer family/adapter and a segmentation-safe snapshot representation.

## 9. Rejected feedback requirement

The revised project requirement is that `Rejected` is valuable Human Loop feedback.

We should preserve the rejected proposal, confidence, geometry, model version, image identity, and final human decision.

The current standard segmentation baseline uses the authoritative final human annotation, not the rejected proposal geometry itself. If genuine pre-existing cracks remain, their geometry is preserved. If the authoritative final target is truly empty, Human Loop certifies the image in the frozen Trainer manifest and Trainer keeps it as a hard-negative empty-label example. Accepted no-crack reviews use the same confirmed-empty mechanism; arbitrary empty labels are never trusted.

This still does not encode the richer per-prediction meaning of a rejected region. A later research phase should choose and document a feedback-aware strategy, for example:

- region-aware negative supervision;
- loss weighting against rejected proposal regions;
- a feedback-aware auxiliary objective;
- another experimentally justified method.

Until that richer strategy is validated, the standard baseline consumes the authoritative final segmentation target while retaining the original proposal, review outcome and provenance for later feedback-aware experiments.

The Trainer hand-off now also carries a model-neutral feedback-signal contract. Each Human Loop training adapter declares the semantic signals it can consume. The current YOLO segmentation adapter consumes final segmentation targets and certified whole-image hard negatives. Correction deltas and rejected-region hard-negative signals are preserved in preparation provenance and are reported explicitly as unsupported by this adapter rather than being silently treated as equivalent supervision. Future model adapters can declare a different supported set without changing the Human Loop lifecycle contract.

## 10. Scientific split ownership

Trainer can generate or respect dataset splits. MIIRAG already has a frozen scientific baseline split, including the pinned EdmCrack600 420/90/90 split.

For MIIRAG experiments, the scientific split must remain authoritative. Trainer must consume the MIIRAG-approved split rather than regenerate it.

Trainer's generic split planner remains useful for standalone Trainer use on unrelated datasets.

Therefore:

- standalone Trainer: user may choose its split policy;
- MIIRAG V0/V1: Trainer receives the already frozen MIIRAG split/batch membership.

## 11. Protected test-set concern

MIIRAG's current V0 training helper reloads `best.pt` and evaluates both validation and test after each successful V0 run. It does not train/tune on the test set, but repeated visible test evaluation during baseline retraining can still weaken the intended 'protected final reporting' discipline if users make decisions after seeing those results.

During Trainer integration we should tighten the lifecycle:

- validation is used for checkpoint selection / candidate comparison;
- protected test is not used for tuning/promotion decisions;
- protected test is run only in the explicitly defined final-reporting stage (or, if retained earlier for compatibility, its result must be hidden from decision-making and clearly marked reporting-only).

This should be fixed before the final scientific experiment.

## 12. Recommended target architecture

```text
Crack-to-Label
├── Setup / Dataset Session
├── Annotator
│   └── inference + human review
├── Trainer (independent)
│   ├── capability registry
│   ├── data readiness
│   ├── immutable snapshots
│   ├── hardware recommendation/preflight
│   ├── durable execution
│   ├── YOLO detection adapter
│   └── YOLO segmentation adapter   <-- add
└── MIIRAG
    ├── scientific dataset/split policy
    ├── feedback capture + states
    ├── feedback eligibility / train-only guard
    ├── feedback-aware dataset policy
    ├── request V0/V1 execution from Trainer
    ├── segmentation evaluation
    ├── model lineage
    ├── promotion / rejection
    └── rollback / active-model restore
```

The ownership rule is:

> Trainer owns **how a validated training job is safely executed**. MIIRAG owns **why and when Human Loop training is scientifically allowed, which feedback enters it, and whether the resulting model is accepted**.

## 13. Recommended Git integration strategy

Do not merge Trainer directly into `miirag-human-loop`.

Create a temporary integration branch from the current MIIRAG head, for example:

- `miirag-trainer-integration`

Then merge `feature/trainer-device-recommendation-ahmad` into that integration branch with a real merge commit so both histories remain traceable.

Why merge rather than copy files manually:

- both branches share a known common ancestor;
- most Trainer subsystem files are new paths and should merge cleanly;
- retaining Trainer history helps the team and supervisors understand provenance;
- later upstream Trainer fixes can be compared/ported more easily.

Expected conflict areas include:

- `gui/web/backend/main.py`;
- shared backend schemas/session behavior;
- `gui/web/frontend/src/App.tsx`;
- `gui/web/frontend/src/api/client.ts`;
- `gui/web/frontend/src/components/panels/TopToolbar.tsx`;
- frontend shared types;
- dependency files (`pyproject.toml`, requirements/lock files);
- annotation persistence hooks.

Conflict resolution rule: preserve both features first. Do not delete MIIRAG behavior to make Trainer compile, and do not bypass Trainer safety contracts to make MIIRAG training work.

After the raw merge compiles/tests, perform refactoring as separate commits.

## 14. Integration phases after the merge checkpoint

### Phase A — bring Trainer in without changing MIIRAG behavior

Acceptance:

- existing Annotator works;
- existing MIIRAG workflow works unchanged;
- standalone Trainer page opens;
- existing Trainer detection capabilities still work at their documented level;
- all existing MIIRAG and Trainer tests pass.

### Phase B — add YOLO segmentation to Trainer

Add:

- operational `yolo11-segmentation` training capability;
- segmentation parameter schema;
- segmentation snapshot representation/conversion;
- Ultralytics segmentation execution;
- segmentation checkpoint/artifact validation;
- CPU/CUDA/MPS preflight;
- progress events/tests.

Acceptance: standalone Trainer can train a YOLO11 segmentation model without MIIRAG.

### Phase C — route MIIRAG V0 through Trainer

MIIRAG supplies its frozen scientific split and prepared segmentation dataset/snapshot. Trainer executes the run. MIIRAG evaluates/registers the resulting checkpoint.

Remove the direct Ultralytics V0 execution path only after parity tests pass.

### Phase D — route MIIRAG V1 through Trainer

MIIRAG freezes the Human Loop batch and scientific feedback split. Trainer executes the segmentation adaptation run from the exact active parent checkpoint. MIIRAG retains candidate lifecycle/evaluation/promotion.

### Phase E — unify hardware recommendation

MIIRAG consumes Trainer hardware recommendation/preflight and removes its duplicate hardware policy.

### Phase F — implement feedback-aware learning

Experimentally distinguish Accepted / Corrected / Redrawn / Rejected rather than treating all final masks identically.

### Phase G — final scientific experiments

Run EdmCrack600 first, then Crack500, with frozen experiment rules and protected reporting.

## 15. First implementation gate

Before changing runtime behavior, the next concrete engineering step is:

1. create `miirag-trainer-integration` from current `miirag-human-loop`;
2. merge `feature/trainer-device-recommendation-ahmad` into it;
3. resolve only structural conflicts;
4. run Python + frontend tests/build;
5. verify both `/trainer` and `/miirag` can coexist;
6. record failures/conflicts before refactoring.

No MIIRAG direct training path should be removed at this gate. It is our rollback/reference implementation until Trainer segmentation reaches parity.
