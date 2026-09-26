# MIIRAG implementation status

This document describes the MIIRAG Human Feedback Loop currently implemented on the `miirag-human-loop` branch.

For complete reproduction commands and the exact first-run artifacts, use [`REBUILD_RUNBOOK.md`](REBUILD_RUNBOOK.md).

## 1. Objective

MIIRAG extends Crack-to-Label with a local, versioned learning loop:

1. build and evaluate a baseline segmentation model V0;
2. use V0 in the existing annotation workflow;
3. preserve the initial model proposal and final human-validated annotation;
4. accumulate eligible feedback until a configured threshold X is reached;
5. freeze and split the feedback batch;
6. fine-tune the active model to create candidate V1;
7. evaluate V1 against the active baseline using agreed model-quality and human-efficiency metrics;
8. promote V1 only after it passes the evaluation gate;
9. retain previous checkpoints for rollback.

All existing Crack-to-Label model families remain available for inference. The first registered MIIRAG training family is standard Ultralytics YOLO segmentation.

## 2. Current milestone

The first real V0 baseline is now complete.

### Verified data

- dataset: EdmCrack600;
- 600 image/mask pairs;
- 420 training images;
- 90 validation images;
- 90 untouched-test images;
- split seed 42;
- all verified source/mask dimensions: 1920 x 1080;
- binary RGB masks with black background and white crack foreground.

### V0 training configuration

- version: `edmcrack600-yolo11n-seg-v0`;
- starting checkpoint: `yolo11n-seg.pt`;
- epochs: 50;
- image size: 640;
- batch size in the original run: 2;
- seed: 42;
- original run device: CPU.

### V0 project-native raster results

| Metric | Validation | Untouched test |
| --- | ---: | ---: |
| Mean IoU | 0.335582 | 0.299309 |
| Global IoU | 0.397983 | 0.361973 |
| Mean Dice | 0.475091 | 0.428791 |
| Global Dice | 0.569368 | 0.531542 |
| Mean pixel precision | 0.491651 | 0.445456 |
| Mean pixel recall | 0.504065 | 0.443116 |
| Zero predictions | 9 / 90 | 14 / 90 |

The untouched test metrics are reporting-only and cannot be used to tune thresholds, image size, training settings or V1.

### Artifact identity

```text
V0 best.pt SHA256:
e44ee0358f246c7c3b69c1e06ca53067b0d998f9ff4c1de1ec7dd8f72bb5f403

Baseline report SHA256:
4bea289916e42f357bf035a95afd1b81867b5d7e1817ee7e8d4e9ac5ff052da6
```

## 3. Implemented modules

| Module | Responsibility |
| --- | --- |
| `core/miirag/domain.py` | Feedback outcomes, Human Loop settings, immutable feedback records. |
| `core/miirag/store.py` | Versioned JSONL feedback persistence, threshold status and frozen batches. |
| `core/miirag/adapters.py` | Training-adapter contract, capability registry and YOLO segmentation adapter. |
| `core/miirag/lifecycle.py` | Candidate/active/superseded/rejected model states, promotion and rollback. |
| `core/miirag/service.py` | Dataset-scoped orchestration and persistent Human Loop settings. |
| `core/miirag/splits.py` | Reproducible baseline train/validation/untouched-test manifests. |
| `core/miirag/feedback_split.py` | Reproducible feedback-train/feedback-validation manifests. |
| `core/miirag/evaluation.py` | Configurable baseline-versus-candidate promotion gate. |
| `core/miirag/training.py` | Safe candidate training orchestration without auto-promotion. |
| `core/miirag/proposals.py` | Stable pending proposal IDs and conservative feedback-state inference. |
| `core/miirag/runtime.py` | Runtime model-family gating, checkpoint-identity gating and annotation snapshots. |
| `core/miirag/dataset_audit.py` | Read-only dataset integrity and inventory report. |
| `core/miirag/baseline_split.py` | Build/verify a baseline split only from a clean dataset audit. |
| `core/miirag/mask_semantics.py` | Verify source-mask color/background/foreground semantics. |
| `core/miirag/yolo_dataset.py` | Prepare the frozen EdmCrack600 YOLO segmentation view and polygon QA. |
| `core/miirag/baseline_training.py` | Reproducible V0 train/validation/test runner and baseline registration. |
| `core/miirag/mask_metrics.py` | Fixed-policy raster IoU/Dice evaluation tied to checkpoint/report hashes. |
| `gui/web/backend/miirag_capture.py` | Transparent observation of existing Predict and Save routes. |
| `gui/web/backend/api/miirag.py` | Human Loop, feedback, evaluation and model-lifecycle API. |
| `gui/web/backend/api/miirag_active_model.py` | Resolve and load the active registered checkpoint through the normal AI runner. |

## 4. Data roles

### Baseline labelled dataset

- **Training** - trains V0 and may later supply approved replay samples.
- **Validation** - selects checkpoints and supports development/evaluation decisions.
- **Untouched test** - reporting-only; never used for training, fine-tuning, threshold calibration, feedback collection or model-selection decisions.

The exact V0 membership is committed in:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
```

### Live feedback buffer

Operational images are annotated through Crack-to-Label. Each completed Human Loop session is stored against the exact model version that generated its proposal.

Feedback outcomes are:

- `accepted`;
- `corrected`;
- `rejected`;
- `redrawn`.

Default supervised eligibility is Accepted, Corrected, Redrawn and Rejected. Rejections preserve any pre-existing human crack geometry; when the authoritative final target is empty, Human Loop records the image as a confirmed-empty hard negative in the frozen Trainer manifest. Accepted no-crack reviews use the same certified-empty path, while unrelated empty label files remain ineligible.

Once X eligible records and the configured minimum number of corrections are available, the next batch can be frozen. Frozen records cannot be reused in a later adaptation batch.

## 5. Feedback capture and checkpoint identity

`MIIRAGCaptureMiddleware` observes the existing routes:

- `POST /api/ai/predict`;
- `PUT /api/images/{image_id}/annotations`.

Capture is enabled only when:

1. a dataset is loaded;
2. the Human Loop is enabled;
3. the loaded AI model belongs to a registered trainable family;
4. the actual loaded checkpoint matches the active registered MIIRAG checkpoint when an active version exists.

The final condition is important. A generic pretrained YOLO segmentation model must not generate feedback labeled as the active V0/V1 merely because both belong to the same model family.

After an eligible prediction the backend retains a stable pending proposal containing the proposal/session IDs, image ID, model identity, pre-prediction annotation state, initial proposal geometry and timestamp. A feedback record is finalized only after the normal transactional annotation save succeeds.

The backend conservatively infers:

- **Accepted** - proposal retained unchanged within tolerance;
- **Rejected** - final state returns to the pre-prediction annotation state;
- **Corrected** - proposal remains meaningfully related but geometry changed;
- **Redrawn** - proposal removed and replaced by substantially different geometry.

Feedback capture remains best-effort and must not turn a successful annotation action into an HTTP failure.

## 6. Local workspace

All data-dependent MIIRAG state remains under the loaded dataset:

```text
<dataset>/output/miirag/
├── dataset_audit.json
├── mask_semantics.json
├── v0_yolo_seg/
│   ├── data.yaml
│   └── preparation_report.json
├── training/
│   └── <model-version>/
├── human_loop_config.json
├── feedback/
│   ├── records/
│   └── batches/
├── proposals/
│   └── pending_proposals.json
├── models/
│   └── model_registry.json
└── evaluations/
    └── <candidate-version>.json
```

No cloud service is required for the MIIRAG loop.

## 7. Human Loop API

### Configuration and capabilities

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/miirag/config` | Read dataset-scoped Human Loop settings. |
| `PUT` | `/api/miirag/config` | Enable/disable the loop and configure threshold/outcome policy. |
| `GET` | `/api/miirag/capabilities` | List model families with registered training adapters. |

### Feedback

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/miirag/feedback` | Persist an explicit completed feedback record. |
| `GET` | `/api/miirag/feedback/{model_version}/status` | Read threshold progress. |
| `POST` | `/api/miirag/feedback/{model_version}/freeze` | Freeze the next ready feedback batch. |

### Model lifecycle

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/miirag/models` | List model versions and lifecycle history. |
| `POST` | `/api/miirag/models/baseline` | Register an already-trained baseline when no active family model exists. |
| `POST` | `/api/miirag/models/{candidate}/evaluate` | Persist a configurable baseline-versus-candidate evaluation report. |
| `POST` | `/api/miirag/models/{candidate}/promote` | Promote only a candidate with a current passing report. |
| `POST` | `/api/miirag/models/{candidate}/reject` | Reject a candidate without changing the active version. |
| `POST` | `/api/miirag/models/{family}/rollback` | Reactivate a superseded checkpoint. |

### Active inference bridge

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/miirag/models/active/inference` | Validate and show the active checkpoint/model mapping that would be loaded. |
| `POST` | `/api/miirag/models/active/load` | Start loading the active registered checkpoint through the existing AI loader. |

The active bridge is dataset-scoped and refuses missing, unsupported or out-of-workspace checkpoint paths.

## 8. Candidate training and promotion protection

`CandidateTrainingCoordinator` validates identities before invoking a training adapter:

- the feedback split belongs to the frozen batch;
- the batch model version matches the requested parent;
- the parent is currently active;
- the model family matches;
- the candidate version does not already exist;
- the family has a registered training adapter.

The YOLO segmentation adapter starts from the parent checkpoint and expects a versioned `weights/best.pt`. The result is registered as **candidate**, never active.

Promotion remains a separate action. A candidate requires a persisted passing evaluation report, and that report becomes stale if the active baseline changes before promotion.

## 9. Tests and CI

Run locally with:

```bash
python -m unittest discover -s tests/miirag -p "test_*.py" -v
python -m compileall -q core/miirag tests/miirag gui/web/backend/api/miirag.py gui/web/backend/api/miirag_active_model.py gui/web/backend/miirag_capture.py gui/web/backend/main.py
```

GitHub Actions uses Python 3.12 and lightweight dependencies. Real dataset conversion/training/evaluation remains a local compute operation.

The current test suite covers domain validation, persistence, thresholding, baseline/feedback splitting, adapters, baseline/candidate training orchestration, evaluation, lifecycle transitions, runtime gating, dataset audit/layout integration, mask semantics, YOLO conversion QA, raster metrics, API contracts, transparent Predict/Save capture and active-checkpoint loading safety.

## 10. Completed versus next work

### Completed and verified

- MIIRAG backend package and dedicated CI;
- feedback domain/store/freeze lifecycle;
- trainable YOLO segmentation adapter;
- candidate lifecycle/promotion/rollback;
- dataset-scoped FastAPI integration;
- automatic backend-only proposal capture;
- EdmCrack600 `annotations/` mask-layout support;
- clean real dataset audit (600/600 pairs);
- verified binary mask semantics;
- frozen 420/90/90 baseline split;
- YOLO segmentation dataset preparation and reconstruction QA;
- isolated 1-epoch smoke training;
- real 50-epoch V0 training;
- V0 registration as active;
- Ultralytics validation/test metrics;
- project-native IoU/Dice validation/test metrics;
- checkpoint/report hash provenance;
- checkpoint-identity protection for feedback attribution;
- active registered-checkpoint loading bridge.

### Next operational milestone

1. pull the latest branch on the VM;
2. start Crack-to-Label backend/application;
3. load the EdmCrack600 dataset containing the current registry;
4. inspect `GET /api/miirag/models/active/inference`;
5. call `POST /api/miirag/models/active/load`;
6. confirm `/api/ai/status` reports the model loaded;
7. run at least one real V0 prediction and normal annotation save;
8. only after that validation, enable the Human Loop and begin real feedback collection.

### Still pending after active-load validation

- collect the first real Human Loop batch (target approximately 50-100 validated sessions unless the agreed policy changes);
- inspect actual feedback records and outcome distribution;
- freeze the first feedback batch;
- finalize/verify the V1 replay/data configuration;
- train candidate V1;
- evaluate V1 against V0 without tuning on the untouched test set;
- measure real annotation-efficiency metrics such as acceptance/correction/redraw counts and correction time where captured;
- promote V1 only after the agreed gate passes;
- execute a real rollback test;
- finalize reporting/demonstration documentation.

No unexecuted training or V1 result should be presented as completed until real artifacts exist.
