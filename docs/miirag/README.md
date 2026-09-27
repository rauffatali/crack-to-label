# MIIRAG development notes

MIIRAG extends Crack-to-Label with a local human-feedback learning lifecycle. It does not replace the existing annotation or inference workflow.

## Start here

For a complete rebuild of the real experiment, including environment setup, dataset checks, frozen identities, smoke training, V0 training, evaluation, VM troubleshooting and active-model loading, use:

**[`REBUILD_RUNBOOK.md`](REBUILD_RUNBOOK.md)**

That file is the living operational source of truth and should be updated whenever a milestone changes a command, artifact, policy or recovery procedure.

For the module/API implementation overview, see:

**[`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md)**

## Scope

The first implementation targets one fully supported trainable segmentation adapter while all existing models remain available for inference.

Initial adapter: **Ultralytics YOLO segmentation**.

Why this adapter is first:

- Crack-to-Label already has a dedicated `YOLOModelRunner` for inference.
- Custom YOLO checkpoints can already be loaded by the application.
- Ultralytics exposes a direct supervised segmentation training API, which keeps the first adaptation loop small and reproducible.
- The adapter can be added without changing the inference contract used by unsupported model families.

The first executable baseline is now real rather than hypothetical: **EdmCrack600 + YOLO11n-seg V0** has been prepared, trained, evaluated and registered locally.

## Verified V0 baseline

The frozen EdmCrack600 experiment uses:

- 600 image/mask pairs;
- 420 training images;
- 90 validation images;
- 90 untouched-test images;
- split seed 42;
- YOLO11n-seg;
- 50 epochs;
- 640-pixel training/evaluation size;
- batch size 2 in the original CPU run.

The untouched test assignment is reporting-only. It must never be reused for training, fine-tuning, threshold calibration, feedback collection or model-selection decisions.

The project-native V0 raster results are:

| Metric | Validation | Untouched test |
| --- | ---: | ---: |
| Mean IoU | 0.335582 | 0.299309 |
| Global IoU | 0.397983 | 0.361973 |
| Mean Dice | 0.475091 | 0.428791 |
| Global Dice | 0.569368 | 0.531542 |
| Zero-prediction images | 9 / 90 | 14 / 90 |

Exact hashes, Ultralytics metrics and reproduction commands are recorded in `REBUILD_RUNBOOK.md`.

## Data roles

The baseline labelled dataset is split once into:

- **training data** - trains V0 and can supply approved replay samples during later fine-tuning;
- **validation data** - selects checkpoints and detects overfitting;
- **untouched test data** - reserved for fair V0-versus-V1 reporting.

Operational images annotated in Crack-to-Label are separate. Their validated results accumulate in a versioned feedback buffer. When the configured threshold is reached, the buffer is frozen and split into feedback-training and feedback-validation subsets for candidate training.

### Frozen baseline split manifest

The authoritative V0 membership is committed at:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
```

Important rules:

- the same image can appear in only one baseline role;
- changing the source image set invalidates the manifest;
- overwrite is disabled by default, so a changed split must be saved under a new versioned file;
- the untouched test assignment must never be reused for training, fine-tuning, threshold calibration or feedback collection.

## Feedback states

The MVP uses four explicit outcomes:

- `accepted` - the model proposal is kept unchanged;
- `corrected` - the proposal is retained but edited;
- `rejected` - the proposal is discarded with no replacement;
- `redrawn` - the proposal is discarded and replaced with a new manual annotation.

Default supervised eligibility includes Accepted, Corrected, Redrawn and Rejected. A rejection preserves any pre-existing human crack geometry; when the authoritative final target is truly empty, the frozen Human Loop manifest certifies it as a hard-negative training example. An accepted no-crack review follows the same confirmed-empty path. Arbitrary empty label files remain ineligible.

## Model lifecycle

The intended lifecycle is:

1. Train and evaluate V0. **Completed.**
2. Register V0 as active. **Completed.**
3. Load the active registered checkpoint in Crack-to-Label. **Backend bridge implemented; runtime app verification is next.**
4. Capture traceable human feedback.
5. Freeze the feedback batch after X eligible validated images.
6. Fine-tune the active model with feedback-training data plus the approved replay policy.
7. Produce candidate V1.
8. Evaluate V1 using feedback validation and the same reporting test policy used for V0.
9. Promote V1 only if the configured evaluation gate passes; otherwise keep V0.
10. Keep all checkpoints versioned so rollback remains possible.

## Active-model inference bridge

The backend can inspect and load the active dataset-scoped MIIRAG checkpoint through the application's existing AI loader:

```text
GET  /api/miirag/models/active/inference
POST /api/miirag/models/active/load
```

The bridge validates that the checkpoint exists inside the current dataset's `output/miirag` workspace and resolves the model descriptor from registry lineage. Feedback attribution separately verifies that the model actually loaded is the same checkpoint registered as active.

## Local backend workspace

When a dataset is loaded, the MIIRAG FastAPI endpoints use a local workspace under:

```text
<dataset>/output/miirag/
```

This workspace contains dataset verification outputs, prepared training views, Human Loop configuration, versioned feedback, training artifacts and model lifecycle state. No cloud service is required.

## Development rules

- Backend functionality is the source of truth.
- Existing model inference behaviour must remain unchanged unless a model family explicitly registers a MIIRAG training adapter.
- The active checkpoint is never overwritten in place.
- Feedback must be attributed to the checkpoint that actually produced the proposal.
- The untouched test manifest is never used for training, fine-tuning, threshold calibration or feedback collection.
- Every new MIIRAG component must include tests and docstrings.
- `REBUILD_RUNBOOK.md` must be updated when a milestone changes the reproducible workflow.

## Lightweight test command

The MIIRAG test suite is designed so core/domain tests do not require model weights or a GPU:

```bash
python -m unittest discover -s tests/miirag -p "test_*.py" -v
python -m compileall -q core/miirag tests/miirag gui/web/backend/api/miirag.py gui/web/backend/api/miirag_active_model.py gui/web/backend/miirag_capture.py gui/web/backend/main.py
```

GitHub Actions runs the lightweight suite with Python 3.12 after MIIRAG branch changes. Real model training/evaluation remains a local data/compute operation rather than a CI job.
