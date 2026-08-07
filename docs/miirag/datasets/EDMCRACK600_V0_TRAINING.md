# EdmCrack600 V0 baseline training

## Purpose

This stage trains the first MIIRAG segmentation baseline from the frozen EdmCrack600 YOLO view created by `miirag_prepare_yolo_v0_dataset.py`.

The experiment keeps the three baseline roles separate:

- `train` trains the model;
- `validation` is used during training/checkpoint selection;
- `test` stays untouched until `best.pt` has been selected.

The test split is then evaluated explicitly from the reloaded best checkpoint. It is never used to choose the checkpoint or training hyperparameters.

## Default baseline

The first reproducible baseline uses:

```text
pretrained model: yolo11n-seg.pt
model family:     yolo-segmentation
adapter:          ultralytics-yolo-segmentation
epochs:           50
image size:       640
seed:             42
workers:          0 (Windows-safe default)
version:          edmcrack600-yolo11n-seg-v0
```

The small YOLO11n segmentation model is used as the first baseline because it provides a practical training/runtime starting point. The command-line options remain explicit so later experiments can use a larger checkpoint without changing the frozen data split.

## Run

From the repository root after pulling `miirag-human-loop`:

```powershell
python scripts/miirag_train_v0.py "C:\path\to\dataset-EdmCrack600"
```

Optional examples:

```powershell
# Force first CUDA GPU
python scripts/miirag_train_v0.py "C:\path\to\dataset-EdmCrack600" --device 0

# Conservative smaller batch
python scripts/miirag_train_v0.py "C:\path\to\dataset-EdmCrack600" --device 0 --batch 8

# CPU is supported but expected to be much slower
python scripts/miirag_train_v0.py "C:\path\to\dataset-EdmCrack600" --device cpu --batch 4
```

Do not reuse the same version ID after a failed/partial experiment directory. Use a new versioned run or remove an explicitly disposable failed local run after reviewing why it failed. MIIRAG never overwrites a registered active model in place.

## CPU smoke test

Before a long CPU-only baseline run, use a one-epoch smoke experiment to verify the complete path from prepared data to `best.pt`, validation, untouched-test evaluation and registry persistence.

The smoke run must use both a disposable version ID and an isolated registry so it cannot occupy the real MIIRAG active-model slot:

```powershell
python scripts/miirag_train_v0.py "C:\path\to\dataset-EdmCrack600" --epochs 1 --device cpu --imgsz 320 --batch 2 --version edmcrack600-yolo11n-seg-v0-smoke --registry-dir "C:\path\to\dataset-EdmCrack600\output\miirag\smoke_models"
```

The smoke checkpoint and report remain useful for debugging, but `smoke_models/model_registry.json` is deliberately separate from the authoritative `models/model_registry.json`. A successful smoke run therefore does not register or block the real V0.

## Outputs

A successful default run creates:

```text
<dataset>/output/miirag/
├── training/
│   └── edmcrack600-yolo11n-seg-v0/
│       ├── weights/
│       │   ├── best.pt
│       │   └── last.pt
│       ├── ... Ultralytics training artifacts ...
│       └── miirag_baseline_report.json
└── models/
    └── model_registry.json
```

`miirag_baseline_report.json` records:

- version/model identity;
- pretrained checkpoint;
- frozen split digest;
- train/validation/test counts;
- training seed and configuration;
- explicit statement that test was not used during training;
- metrics from the reloaded `best.pt` on validation;
- metrics from the same checkpoint on the untouched test split.

## Registration rule

The baseline is registered as `active` only after all of the following succeed:

1. prepared dataset validation;
2. training;
3. creation of `weights/best.pt`;
4. explicit validation of `best.pt`;
5. explicit untouched-test evaluation of `best.pt`;
6. baseline report persistence.

If any earlier step fails, the selected model registry remains unchanged.

## What this does not do yet

Ultralytics validation metrics are retained exactly as returned by the library. A later MIIRAG benchmark stage will add project-level pixel/annotation metrics such as IoU and Dice where required for the formal V0-versus-V1 comparison.
