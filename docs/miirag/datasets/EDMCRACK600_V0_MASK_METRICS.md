# EdmCrack600 V0 raster IoU/Dice evaluation

The V0 training report records Ultralytics instance-segmentation metrics. MIIRAG
also needs project-native pixel metrics against the original verified EdmCrack600
binary masks. `scripts/miirag_evaluate_v0_masks.py` evaluates the registered V0
checkpoint on the same frozen validation and untouched-test memberships.

## Evaluation policy

- Source split: frozen 420 train / 90 validation / 90 untouched test, seed 42.
- The training split is not part of this report.
- Confidence threshold is fixed at 0.25 before test evaluation.
- Predicted mask threshold is fixed at 0.5 before test evaluation.
- Inference size is 640 by default, matching V0 training.
- `retina_masks=True` is required so predicted masks are returned in native image geometry.
- All predicted crack instances for an image are unioned into one binary crack mask.
- The untouched test split is reporting-only. Its results must not be used to tune
  confidence, mask threshold, image size, training settings, or later V1 choices.

The report records mean and global IoU/Dice, pixel precision/recall, zero-prediction
counts, per-image metrics, the baseline-report SHA256, checkpoint SHA256, split
digest, mask semantics digest, and runtime package versions.

## Run the authoritative V0 evaluation

From the repository root:

```cmd
python scripts/miirag_evaluate_v0_masks.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600"
```

The default output is:

```text
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\miirag_mask_metrics.json
```

For development checks that must not touch the test split, use:

```cmd
python scripts/miirag_evaluate_v0_masks.py "<dataset-root>" --validation-only --output "<new-output-path>.json"
```

Do not repeatedly rerun the untouched test under different thresholds and select
the best result. That would make the test split part of model selection and break
the V0-versus-V1 comparison protocol.
