# MIIRAG reproducible rebuild and recovery runbook

**Status:** Living operational source of truth. Update this file whenever a MIIRAG dependency, command, frozen artifact, model lifecycle rule, feedback procedure, evaluation policy, troubleshooting step, or recovery procedure changes.

**Last verified milestone (2026-08-08):** EdmCrack600 V0 is trained/evaluated and remains the active Crack-to-Label model. The Human Loop has been exercised end-to-end, all four feedback outcomes have been observed, the first 5-record integration batch has been frozen and split deterministically, feedback has been materialized as YOLO segmentation data, and a 3-epoch V1 **integration candidate** has been trained from the exact active V0 checkpoint and registered as `candidate` without promotion. A validation-only V0-vs-candidate comparison CLI is now implemented and is the next execution step.

---

## 1. Architecture and safety rules

MIIRAG extends the existing Crack-to-Label application with a local human-in-the-loop learning cycle. It does not replace the application and does not require an LLM, VLM, cloud service, or a new annotation UI.

Lifecycle:

1. audit/freeze the baseline dataset;
2. train/evaluate a reproducible V0 segmentation baseline;
3. register V0 and load the exact active checkpoint for inference;
4. capture each AI proposal before human review;
5. capture the final saved annotation;
6. infer `accepted`, `corrected`, `rejected`, or `redrawn`;
7. store versioned feedback locally;
8. freeze a threshold-sized feedback batch;
9. split the frozen batch deterministically;
10. materialize final human-validated polygons as YOLO segmentation data;
11. fine-tune from the active checkpoint to a V1 **candidate**;
12. compare V1 with active V0 on frozen validation data;
13. apply explicit agreed evaluation rules;
14. promote only after passing evaluation plus manual approval;
15. retain previous checkpoints for rollback.

Mandatory rules:

- development stays on `miirag-human-loop` until merge-ready;
- backend state is authoritative;
- model/data artifacts stay local;
- no training after every click;
- feedback must be attributed to the checkpoint that actually produced the proposal;
- only baseline **training-split** images may contribute feedback/adaptation data;
- the frozen 90-image baseline test set is reporting-only and must not influence thresholds, feedback collection, hyperparameters, V1 design, candidate selection, or promotion rules;
- the threshold-5 integration experiment is disposable engineering evidence and must remain separate from the later scientific 50-100 record adaptation experiment;
- candidate training never auto-promotes.

Repository and branch:

```text
NTinkicht/crack-to-label_NTT
miirag-human-loop
```

Clone/update:

```powershell
git clone https://github.com/NTinkicht/crack-to-label_NTT.git
cd crack-to-label_NTT
git checkout miirag-human-loop
git pull
```

---

## 2. Dataset and frozen identities

Dataset: **EdmCrack600**.

Verified Windows path used on both VMs:

```text
C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600
```

Source facts:

```text
images:             600
masks:              600
paired:             600
image dimensions:   1920 x 1080
mask dimensions:    1920 x 1080
image format:       PNG
mask format:        PNG
mask background:    RGB [0,0,0]
mask foreground:    RGB [255,255,255]
```

Frozen identities:

```text
Dataset inventory digest:
10d8cade50c2c767725f3038a627854a1b2c63ad17dff664af213aa74144ab1b

Baseline split source digest:
10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57

Mask-semantics digest:
a3c3dd3600896676247c8220f316e0838f256d53256239e2d689dd4fa9ed0f24
```

Authoritative split manifest:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
```

Split:

```text
seed:        42
train:      420
validation:  90
test:        90
```

Never create a fresh random baseline split during a rerun.

---

## 3. Replacement VM environment - verified 2026-08-08

Repository policy:

```text
Python >=3.12,<3.13
```

The replacement VM exposed Python 3.12 in the user profile and Python 3.11 under `C:\Python311`; global Python 3.11 installs failed with Windows permission errors. Use a project-local `.venv`.

Create it:

```powershell
Set-Location "C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Exact successful installs:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy==2.5.1 Pillow==11.3.0 opencv-python==4.14.0.94 "scipy>=1.12,<2"
.\.venv\Scripts\python.exe -m pip install ultralytics==8.4.116
.\.venv\Scripts\python.exe -m pip install fastapi==0.141.1 uvicorn==0.52.1 "uvicorn[standard]" "python-multipart>=0.0.9" "aiofiles>=23.2.1"
```

Verified runtime/components:

```text
Python:               3.12.10 (confirmed by V1 training runtime)
pip:                  26.2.1
Torch:                2.8.0+cpu
Torchvision:          0.23.0+cpu
Torchaudio:           2.8.0+cpu
CUDA available:       False
Ultralytics:          8.4.116
NumPy:                2.5.1
Pillow:               11.3.0
OpenCV package:       4.14.0.94
OpenCV import:        4.14.0
SciPy:                1.18.0
FastAPI:              0.141.1
Uvicorn:              0.52.1
aiofiles:              25.1.0
python-multipart:      0.0.32
Node.js:              v24.19.0
npm:                   11.17.0
Vite:                  5.4.21
Device used:          CPU
CPU:                   Intel Xeon Platinum 8272CL @ 2.60 GHz
```

Verify Python stack:

```powershell
.\.venv\Scripts\python.exe -c "import torch, ultralytics, numpy, cv2, scipy, fastapi, uvicorn, aiofiles; print('Python OK'); print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Ultralytics:', ultralytics.__version__); print('NumPy:', numpy.__version__); print('OpenCV:', cv2.__version__); print('SciPy:', scipy.__version__); print('FastAPI:', fastapi.__version__); print('Uvicorn:', uvicorn.__version__)"
```

Frontend:

```powershell
Set-Location "C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT\gui\web\frontend"
npm ci
npm run dev
```

Do not use `npm audit fix --force` during the experiment.

Backend:

```powershell
Set-Location "C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT"
.\.venv\Scripts\python.exe gui\web\backend\main.py
```

---

## 4. Dataset audit, semantics and V0 preparation

Audit:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_audit_dataset.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --verify-files --strict
```

Expected:

```text
Images:               600
Mask images:          600
Paired:               600
Missing masks:        0
Orphan masks:         0
Dimension mismatches: 0
Unreadable files:     0
Ready for split:      True
```

Inspect mask semantics:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_inspect_mask_semantics.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600"
```

Prepare V0 YOLO view:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_prepare_yolo_v0_dataset.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --overwrite
```

Verified prepared view:

```text
train images:          420
train segments:       1145
validation images:      90
validation segments:   234
test images:            90
test segments:         252
total segments:       1631
dropped contours:       16
mean polygon raster IoU: 0.994647
```

---

## 5. V0 training, registry and metrics

Training command:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_train_v0.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --epochs 50 --device cpu --imgsz 640 --batch 2 --version edmcrack600-yolo11n-seg-v0
```

CPU duration: approximately 5.53 hours.

Active version:

```text
edmcrack600-yolo11n-seg-v0
```

Registry:

```text
<dataset>\output\miirag\models\model_registry.json
```

V0 checkpoint:

```text
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\weights\best.pt
```

Checkpoint SHA256:

```text
e44ee0358f246c7c3b69c1e06ca53067b0d998f9ff4c1de1ec7dd8f72bb5f403
```

Baseline report SHA256:

```text
4bea289916e42f357bf035a95afd1b81867b5d7e1817ee7e8d4e9ac5ff052da6
```

Ultralytics segmentation metrics:

```text
Validation precision:  0.425087
Validation recall:     0.260684
Validation mAP50:      0.189053
Validation mAP50-95:   0.052134
Test precision:        0.310216
Test recall:           0.166667
Test mAP50:            0.113425
Test mAP50-95:         0.027415
```

Raster metrics:

```text
Validation Mean IoU:        0.335582
Validation Global IoU:      0.397983
Validation Mean Dice:       0.475091
Validation Global Dice:     0.569368
Validation pixel precision: 0.491651
Validation pixel recall:    0.504065
Validation zero predictions: 9

Test Mean IoU:              0.299309
Test Global IoU:            0.361973
Test Mean Dice:             0.428791
Test Global Dice:           0.531542
Test pixel precision:       0.445456
Test pixel recall:          0.443116
Test zero predictions:      14
```

The test metrics above are formal reporting only.

---

## 6. Load the exact active V0 into Crack-to-Label

Runtime endpoints:

```text
GET  /api/miirag/models/active/inference
POST /api/miirag/models/active/load
```

Verified active configuration:

```text
version_id:   edmcrack600-yolo11n-seg-v0
model_family: yolo-segmentation
adapter:      ultralytics-yolo-segmentation
category:     Instance Segmentation
model:        YOLO11 Segmentation
size:         n
weights:      custom
checkpoint:   exact registered V0 best.pt
```

The active resolver attributes feedback only when the actual loaded custom checkpoint matches the active registered checkpoint.

---

## 7. Human Loop configuration and integration policy

Real/scientific target:

```text
threshold: 50
recommended real collection: 50-100 high-quality training-split reviews
```

Temporary integration configuration:

```json
{
  "enabled": true,
  "threshold": 5,
  "eligible_outcomes": ["accepted", "corrected", "redrawn"],
  "minimum_corrected": 1,
  "manual_promotion": true
}
```

Restore threshold 50 before genuine data collection.

Outcome semantics:

```text
accepted  -> final saved geometry matches proposal
corrected -> final geometry differs but overlaps proposal
redrawn   -> proposal substantially replaced
rejected  -> no final validated proposal geometry
```

`corrected_records` counts both `corrected` and `redrawn` because both are correction signals.

Rejected records are retained for analysis but are not eligible supervised examples.

If the model predicts no geometry, pending feedback is cleared; a later manual-only annotation does not create model-feedback data because there was no proposal to compare against.

---

## 8. Verified Human Loop records and troubleshooting

Verified live records:

```text
582.png  accepted
581.png  redrawn
99.png   redrawn
98.png   rejected
484.png  accepted
481.png  accepted
495.png  corrected
```

Literal Corrected test (`495.png`):

```text
ProposalPolygons: 1
FinalPolygons:    2
Overlap:          1.000
Outcome:          corrected
```

Pool before freeze:

```text
total_records:       7
available_records:   7
eligible_records:    6
corrected_records:   3
threshold:           5
minimum_corrected:   1
ready:               true
```

### Zero-area polygon error

Observed UI error:

```text
polygon 23 has zero area
```

For controlled tests, use a simple prediction with 1-3 clean polygons. Preserve the clean AI polygon and add one simple non-zero-area polygon around a missed crack for a Corrected example. The feedback materializer independently rejects zero-area final polygons, so malformed targets cannot silently enter training.

---

## 9. First frozen integration batch

Batch ID:

```text
edmcrack600-v0-integration-test-001
```

Frozen membership:

```text
582.png  accepted
581.png  redrawn
99.png   redrawn
484.png  accepted
481.png  accepted
```

The rejected `98.png` was excluded. The later literal `495.png / corrected` remains outside this first batch.

Freeze response:

```text
threshold:         5
corrected_records: 2
```

After freeze:

```text
total_records:       7
available_records:   2
eligible_records:    1
corrected_records:   1
ready:               false
```

Feedback JSONL filename is sanitized and SHA-suffixed, for example:

```text
edmcrack600-yolo11n-seg-v0-40cc40f131.jsonl
```

Frozen batch manifests are immutable; source JSONL stays append-only.

---

## 10. Deterministic feedback split

Configuration:

```text
train_fraction:      0.8
validation_fraction: 0.2
seed:                42
source_count:        5
```

Feedback split digest:

```text
4349e16347082cbd804c53fa92d125a978f228c3e3f979bad6c88282144ad75f
```

Manifest:

```text
<dataset>\output\miirag\feedback\splits\edmcrack600-v0-integration-test-001-split.json
```

Assignment:

```text
TRAIN (4)
484.png  accepted
99.png   redrawn
582.png  accepted
581.png  redrawn

VALIDATION (1)
481.png  accepted
```

Rebuild command:

```powershell
.\.venv\Scripts\python.exe -c "import json; from pathlib import Path; from core.miirag.store import FrozenFeedbackBatch; from core.miirag.feedback_split import build_feedback_split_manifest, save_feedback_split_manifest; root=Path(r'C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600\output\miirag'); batch_path=next((root/'feedback'/'batches').rglob('edmcrack600-v0-integration-test-001-*.json')); batch=FrozenFeedbackBatch.from_dict(json.loads(batch_path.read_text(encoding='utf-8'))); manifest=build_feedback_split_manifest(batch); out=root/'feedback'/'splits'/'edmcrack600-v0-integration-test-001-split.json'; save_feedback_split_manifest(out, manifest); print(json.dumps(manifest.to_dict(), indent=2)); print('Saved:', out)"
```

Do not overwrite an existing persisted split casually.

---

## 11. Materialize feedback as YOLO segmentation data

Feature commit:

```text
4599ec0 feat(miirag): materialize frozen feedback for YOLO training
```

CLI import fix:

```text
f90947a fix(miirag): make feedback dataset CLI import repo modules
```

Focused test command/result:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests\miirag -p "test_feedback_dataset.py" -v
```

```text
Ran 2 tests in 0.237s
OK
```

Materialization command:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_prepare_feedback_dataset.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --split "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600\output\miirag\feedback\splits\edmcrack600-v0-integration-test-001-split.json"
```

Verified result:

```text
source_count:          5
train records:         4
train polygons:        4
train outcomes:        accepted=2, redrawn=2
validation records:    1
validation polygons:   1
validation outcomes:   accepted=1
total outcomes:        accepted=3, redrawn=2
hardlinks:             5
copies:                0
image size:            1920 x 1080 for all records
feedback split digest: 4349e16347082cbd804c53fa92d125a978f228c3e3f979bad6c88282144ad75f
```

Output:

```text
<dataset>\output\miirag\feedback_datasets\edmcrack600-v0-integration-test-001\
├── images\train
├── images\val
├── labels\train
├── labels\val
├── data.yaml
└── preparation_report.json
```

---

## 12. V1 integration candidate training - verified

Controlled training CLI commit:

```text
2200855 feat(miirag): add controlled V1 candidate training CLI
```

Candidate version:

```text
edmcrack600-yolo11n-seg-v1-integration-001
```

Command executed:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_train_candidate.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --split "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600\output\miirag\feedback\splits\edmcrack600-v0-integration-test-001-split.json" --candidate-version "edmcrack600-yolo11n-seg-v1-integration-001" --epochs 3 --imgsz 640 --batch 2 --device cpu
```

Verified training plan:

```text
active parent:     edmcrack600-yolo11n-seg-v0
base checkpoint:   exact registered V0 best.pt
feedback batch:    edmcrack600-v0-integration-test-001
feedback train:    4
feedback val:      1
candidate version: edmcrack600-yolo11n-seg-v1-integration-001
epochs:            3
image size:        640
batch:             2
device:            cpu
workers:           0
seed:              42
promotion:         DISABLED - candidate registration only
```

Ultralytics runtime confirmed:

```text
Ultralytics 8.4.116
Python 3.12.10
Torch 2.8.0+cpu
CPU: Intel Xeon Platinum 8272CL @ 2.60GHz
```

Training completed successfully in approximately 0.003 hours. Candidate checkpoint:

```text
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v1-integration-001\weights\best.pt
```

Registered lifecycle entry:

```text
version_id:       edmcrack600-yolo11n-seg-v1-integration-001
model_family:     yolo-segmentation
adapter_id:       ultralytics-yolo-segmentation
parent_version:   edmcrack600-yolo11n-seg-v0
status:           candidate
feedback batch:   edmcrack600-v0-integration-test-001
feedback train:   4
feedback val:     1
```

The active model remained V0. No promotion occurred.

The candidate's one-image feedback-validation metrics were:

```text
Mask precision:   0.881437
Mask recall:      1.000000
Mask mAP50:       0.995000
Mask mAP50-95:    0.597000
```

**Do not interpret these one-image values as evidence that V1 is better than V0.** They only confirm that the training/validation pipeline executed successfully.

---

## 13. Candidate comparison on frozen V0 validation

Feature commit:

```text
9991617 feat(miirag): compare candidate on frozen V0 validation
```

Purpose:

- evaluate the registered candidate on the exact frozen 90-image baseline **validation** membership;
- inherit the fixed V0 raster prediction policy from the saved V0 mask-metrics report (`conf=0.25`, mask threshold `0.5`, `imgsz=640`);
- compare candidate IoU/Dice/pixel metrics against the saved V0 validation metrics;
- never evaluate the protected test set in this command;
- never promote/reject automatically;
- save an auditable candidate-validation report.

Next command to execute:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_evaluate_candidate_validation.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --candidate-version "edmcrack600-yolo11n-seg-v1-integration-001" --device cpu
```

Expected report path:

```text
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v1-integration-001\miirag_candidate_validation.json
```

The command prints V0, V1, and delta for:

```text
Mean IoU
Global IoU
Mean Dice
Global Dice
Mean pixel precision
Mean pixel recall
Zero-prediction count
```

It explicitly ends with:

```text
Decision: NOT EVALUATED - integration validation comparison only.
```

No scientific promotion thresholds have been invented. The generic evaluation gate remains available for rules agreed by the team/mentor.

---

## 14. Evaluation and lifecycle policy

The generic engine in `core/miirag/evaluation.py` supports explicit rules with:

```text
metric
direction: maximize|minimize
minimum_improvement
required: true|false
```

Do not silently choose promotion thresholds from the protected test set or from the 5-record integration batch.

Integration sequence after the 90-image candidate validation succeeds:

1. inspect V0-vs-V1 validation deltas;
2. confirm V1 remains `candidate` and V0 remains `active`;
3. exercise promotion/rollback mechanics only as a clearly labeled integration lifecycle test if needed;
4. do not treat integration promotion as a scientific result;
5. restore V0 active afterwards if a temporary lifecycle test is performed.

For the real experiment, promotion criteria must be fixed before formal candidate evaluation.

---

## 15. CI milestones

Verified GitHub Actions milestones:

```text
Run 39 - commit 525d59c - success
Run 45 - commit 4599ec0 - success
Run 46 - commit f90947a - success
Run 47 - commit 8d55384 - success
Run 48 - commit 2200855 - success
Run 49 - commit 9991617 - success
```

Never claim a newer commit passed CI until its workflow result has been checked.

---

## 16. Migration/recovery checklist

When moving to another VM:

1. copy the **entire dataset directory**, including `output\miirag`;
2. preserve the same absolute dataset path when possible because registry/config entries can contain absolute checkpoint paths;
3. fresh-clone the repository and checkout `miirag-human-loop`;
4. create the Python 3.12 `.venv` with the exact commands above;
5. run `npm ci` in the frontend;
6. start backend/frontend;
7. load the dataset;
8. verify V0 registry entry and V0 `best.pt` exist;
9. verify active resolver/load/config points to exact V0 checkpoint;
10. verify feedback JSONL, batch manifest, split manifest and feedback dataset exist;
11. verify V1 integration candidate entry/checkpoint if continuing that pipeline;
12. never recreate frozen artifacts merely because the machine changed.

---

## 17. Current stop point and next work

**Current stop point:** V1 integration candidate `edmcrack600-yolo11n-seg-v1-integration-001` is trained and registered as `candidate`; V0 remains `active`. The candidate-validation implementation is committed and CI-clean, but its 90-image validation run has not yet been executed on the replacement VM.

Next sequence:

1. pull commit `9991617` plus this runbook update;
2. run `miirag_evaluate_candidate_validation.py` on the 90 baseline-validation images;
3. inspect and record V0-vs-V1 raster deltas;
4. verify registry state remains V0=`active`, V1=`candidate`;
5. optionally exercise explicit promotion/rollback lifecycle mechanics as an integration-only test;
6. restore Human Loop threshold from 5 to 50;
7. implement/enforce a code-level baseline-training-split guard before genuine bulk feedback collection;
8. isolate the threshold-5 batch/candidate from the scientific experiment artifacts;
9. collect 50-100 genuine high-quality training-split feedback examples;
10. train the real V1 candidate from active V0;
11. evaluate on frozen validation using pre-agreed rules;
12. use the protected test split only for final reporting after all choices are frozen.
