# MIIRAG development notes

MIIRAG extends Crack-to-Label with a local human-feedback learning lifecycle. It does not replace the existing annotation or inference workflow.

## Scope

The first implementation targets one fully supported trainable segmentation adapter while all existing models remain available for inference.

Initial adapter: **Ultralytics YOLO segmentation**.

Why this adapter is first:

- Crack-to-Label already has a dedicated `YOLOModelRunner` for inference.
- Custom YOLO checkpoints can already be loaded by the application.
- Ultralytics exposes a direct supervised segmentation training API, which keeps the first adaptation loop small and reproducible.
- The adapter can be added without changing the inference contract used by unsupported model families.

## Data roles

The baseline labelled dataset is split once into:

- training data: trains V0 and supplies replay samples during later fine-tuning;
- validation data: selects checkpoints and detects overfitting;
- untouched test data: reserved for fair V0-versus-V1 comparison.

Operational images annotated in Crack-to-Label are separate. Their validated results accumulate in a versioned feedback buffer. When the configured threshold is reached, the buffer is frozen and split into feedback-training and feedback-validation subsets for candidate training.

## Feedback states

The MVP uses four explicit outcomes:

- `accepted`: the model proposal is kept unchanged;
- `corrected`: the proposal is retained but edited;
- `rejected`: the proposal is discarded with no replacement;
- `redrawn`: the proposal is discarded and replaced with a new manual annotation.

## Model lifecycle

The intended lifecycle is:

1. Train and evaluate V0.
2. Load V0 in Crack-to-Label.
3. Capture traceable human feedback.
4. Freeze the feedback batch after X eligible validated images.
5. Fine-tune V0 with feedback-training data plus replay samples.
6. Produce candidate V1.
7. Evaluate V1 using feedback validation and the same untouched test set used for V0.
8. Promote V1 only if the configured evaluation gate passes; otherwise keep V0.
9. Keep all checkpoints versioned so rollback remains possible.

## Development rules

- Backend functionality is the source of truth.
- Existing model inference behaviour must remain unchanged unless a model family explicitly registers a MIIRAG training adapter.
- The active checkpoint is never overwritten in place.
- The untouched test manifest is never used for training, fine-tuning, threshold calibration, or feedback collection.
- Every new MIIRAG component must include tests and docstrings.

## Lightweight test command

The MIIRAG package deliberately starts with standard-library-only tests so foundational commits can be verified without installing the repository's full GPU stack:

```bash
python -m unittest discover -s tests/miirag -p "test_*.py"
python -m compileall -q core/miirag tests/miirag
```

Model-training integration tests will be added separately and will be marked so they can run only in environments with the required ML dependencies and test data.
