# MIIRAG implementation status

This document describes the MIIRAG Human Feedback Loop currently implemented on the `miirag-human-loop` branch.

## 1. Objective

MIIRAG extends Crack-to-Label with a local, versioned learning loop:

1. build and evaluate a baseline segmentation model V0;
2. use V0 in the existing annotation workflow;
3. preserve the initial model proposal and the final human-validated annotation;
4. accumulate eligible feedback until a configured threshold X is reached;
5. freeze and split the feedback batch;
6. fine-tune V0 to create candidate V1;
7. evaluate V1 against V0 using agreed model-quality and human-efficiency metrics;
8. promote V1 only after it passes the evaluation gate;
9. retain previous checkpoints for rollback.

All existing Crack-to-Label model families remain available for inference. The first registered MIIRAG training family is standard Ultralytics YOLO segmentation.

## 2. Implemented modules

| Module | Responsibility |
| --- | --- |
| `core/miirag/domain.py` | Feedback outcomes, Human Loop settings, immutable feedback records. |
| `core/miirag/store.py` | Versioned JSONL feedback persistence, threshold status, frozen batches. |
| `core/miirag/adapters.py` | Training-adapter contract, capability registry, YOLO segmentation adapter. |
| `core/miirag/lifecycle.py` | Candidate/active/superseded/rejected model states, promotion and rollback. |
| `core/miirag/service.py` | Dataset-scoped orchestration and persistent Human Loop settings. |
| `core/miirag/splits.py` | Reproducible baseline train/validation/untouched-test manifests. |
| `core/miirag/feedback_split.py` | Reproducible feedback-train/feedback-validation manifests. |
| `core/miirag/evaluation.py` | Configurable V0-versus-candidate promotion gate. |
| `core/miirag/training.py` | Safe candidate training orchestration without auto-promotion. |
| `core/miirag/proposals.py` | Stable pending proposal IDs and conservative feedback-state inference. |
| `core/miirag/runtime.py` | Runtime model-family gating and annotation snapshot conversion. |
| `gui/web/backend/miirag_capture.py` | Transparent observation of existing Predict and Save routes. |
| `gui/web/backend/api/miirag.py` | Human Loop, feedback, evaluation and model-lifecycle API. |

## 3. Data roles

The baseline labelled dataset and the operational annotation stream are deliberately separate.

### Baseline labelled dataset

- **Training split** - trains V0 and can supply replay samples during later fine-tuning.
- **Validation split** - selects checkpoints and checks overfitting.
- **Untouched test split** - never used for training, tuning, threshold calibration or feedback collection; it is reserved for fair V0-versus-V1 comparison.

`core.miirag.splits` freezes the exact image IDs and a digest of the source image set. If the source image set changes, the manifest is rejected instead of silently reusing a stale test assignment.

### Live feedback buffer

Operational images are annotated through Crack-to-Label. Each completed Human Loop session is stored against the model version that generated its proposal.

Default eligible outcomes are:

- `accepted`
- `corrected`
- `redrawn`

`rejected` proposals are retained for audit and later hard-negative experiments but do not count as supervised targets by default.

Once X eligible records and the configured minimum number of corrections are available, the current batch can be frozen. A frozen batch cannot reuse feedback already assigned to an earlier adaptation cycle.

The frozen feedback batch is then split separately, by default 80% feedback-training and 20% feedback-validation.

## 4. Automatic feedback capture without frontend IDs

The existing React prediction and annotation-save contracts are unchanged.

`MIIRAGCaptureMiddleware` observes:

- `POST /api/ai/predict`
- `PUT /api/images/{image_id}/annotations`

Capture occurs only when:

1. a dataset is loaded;
2. the Human Loop is enabled for that dataset;
3. the current model is an explicitly trainable MIIRAG family;
4. the first implementation identifies the model as standard Ultralytics YOLO instance segmentation.

YOLO object-detection models, non-Ultralytics segmentation models and YOLO-E/open-vocabulary variants continue to work for inference but are not admitted to the first training adapter.

### Prediction stage

After a successful eligible prediction, the backend stores:

- generated `feedback_session_id`;
- generated `proposal_id`;
- image ID;
- model version and family;
- annotation state that existed before prediction;
- exact initial proposal geometry;
- model metadata and prediction timestamp.

Only the latest unresolved proposal for an image is kept for the no-frontend-change MVP.

### Save stage

A feedback record is finalised only after the existing transactional annotation Save endpoint succeeds. A failed Save leaves the pending proposal unresolved and does not create training feedback.

The backend compares the final saved annotation with the pre-prediction state and initial proposal:

- **Accepted** - proposal is kept unchanged, allowing a small coordinate tolerance.
- **Rejected** - final state returns to the pre-prediction annotation state.
- **Corrected** - final geometry differs but still meaningfully overlaps the proposal.
- **Redrawn** - proposal is removed and replaced by substantially different geometry.

The inference is conservative. Feedback capture is best-effort and must never turn a successful annotation action into an HTTP failure.

## 5. Local workspace

All MIIRAG state remains local under the loaded dataset:

```text
<dataset>/output/miirag/
├── human_loop_config.json
├── feedback/
│   ├── records/
│   │   └── <model-version>.jsonl
│   └── batches/
│       └── <model-version>/
├── proposals/
│   └── pending_proposals.json
├── models/
│   └── model_registry.json
└── evaluations/
    └── <candidate-version>.json
```

Baseline and feedback split manifests are versioned experiment artifacts and should also be stored under the project dataset/experiment workspace when the real dataset is prepared.

## 6. Human Loop API

The MIIRAG router is mounted in the existing FastAPI backend.

### Configuration and capabilities

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/miirag/config` | Read dataset-scoped Human Loop settings. |
| `PUT` | `/api/miirag/config` | Enable/disable the loop and configure threshold, eligible outcomes, correction minimum and promotion mode. |
| `GET` | `/api/miirag/capabilities` | List model families with registered training adapters. |

### Feedback

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/miirag/feedback` | Persist an explicit completed feedback record. |
| `GET` | `/api/miirag/feedback/{model_version}/status` | Read eligible count, correction count and threshold readiness. |
| `POST` | `/api/miirag/feedback/{model_version}/freeze` | Freeze the next ready feedback batch. |

The explicit feedback endpoint remains useful for future UI controls or external annotation studies even though normal Predict/Save sessions can now be captured automatically.

### Model lifecycle

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/miirag/models` | List all model versions and lifecycle history. |
| `POST` | `/api/miirag/models/baseline` | Register an already-trained V0 checkpoint as the active baseline. |
| `POST` | `/api/miirag/models/{candidate}/evaluate` | Persist a configurable V0-versus-candidate evaluation report. |
| `POST` | `/api/miirag/models/{candidate}/promote` | Promote only a candidate with a current passing evaluation report. |
| `POST` | `/api/miirag/models/{candidate}/reject` | Mark a candidate as rejected without changing the active model. |
| `POST` | `/api/miirag/models/{family}/rollback` | Reactivate a superseded checkpoint. |

Promotion protection includes a stale-baseline check: if the active baseline changes after a report is created, that old report cannot authorize promotion.

## 7. Candidate training

`CandidateTrainingCoordinator` validates all identities before invoking a training adapter:

- the feedback split must belong to the frozen batch;
- the batch model version must match the requested parent version;
- the parent must currently be active;
- the model family must match;
- the candidate version must not already exist;
- the model family must have a registered training adapter.

The YOLO segmentation adapter starts from the parent checkpoint, calls the Ultralytics training API and expects `weights/best.pt`. The result is registered as **candidate**, never active.

Candidate activation remains a separate evaluation/promotion step.

## 8. Candidate evaluation

The implementation does not invent project thresholds. Evaluation rules are explicit and versionable.

Each rule specifies:

- metric name;
- whether the metric should be maximised or minimised;
- minimum required improvement, which may include an agreed regression tolerance;
- whether the metric is required.

This supports model-quality measures such as IoU, Dice, precision and recall, and human-efficiency measures such as correction time, acceptance rate and redraw rate.

Missing required metrics fail safely. Optional missing metrics are skipped.

## 9. Tests

Run the lightweight suite with:

```bash
python -m unittest discover -s tests/miirag -p "test_*.py" -v
python -m compileall -q core/miirag tests/miirag gui/web/backend/api/miirag.py gui/web/backend/miirag_capture.py gui/web/backend/main.py
```

The GitHub Actions workflow uses Python 3.12 and runs after every MIIRAG commit on the development branch.

The current suite covers domain validation, persistence, thresholding, dataset splitting, feedback splitting, training adapters, training orchestration, candidate evaluation, model lifecycle, runtime capability gating, API contracts and transparent Predict/Save integration.

## 10. Current implementation status

Implemented and tested:

- isolated MIIRAG backend package and CI;
- four feedback outcomes and threshold configuration;
- versioned feedback store and frozen batches;
- YOLO segmentation training-adapter contract;
- model registry, promotion, rejection and rollback;
- reproducible baseline and feedback split manifests;
- candidate training orchestration;
- configurable candidate evaluation gate;
- dataset-scoped FastAPI endpoints;
- automatic backend-only proposal capture and feedback finalisation through existing Predict/Save routes;
- promotion protection requiring a current passing evaluation report.

Still data-dependent:

- inspect and clean the selected road-damage dataset;
- freeze the **real** train/validation/untouched-test manifest;
- create the final YOLO segmentation dataset configuration;
- train and evaluate the real V0 checkpoint;
- register that V0 checkpoint;
- collect the first real Human Loop batch (target approximately 50-100 images, subject to mentor confirmation);
- fine-tune and evaluate V1 with real data;
- measure real annotation-efficiency metrics.

The repository does not currently contain the selected training dataset, so these steps must wait for the dataset to be supplied or mounted locally. The code deliberately does not fabricate split membership, training results or evaluation numbers.
