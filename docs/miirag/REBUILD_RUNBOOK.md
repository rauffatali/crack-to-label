# MIIRAG reproducible rebuild and recovery runbook

**Status:** Living operational source of truth. Update this file whenever a MIIRAG dependency, command, frozen artifact, model lifecycle rule, feedback procedure, evaluation policy, or recovery procedure changes.

**Last verified milestone (2026-08-08):** EdmCrack600 V0 is trained, evaluated, registered and loadable in Crack-to-Label. The Human Loop has been exercised end-to-end on the live application, all four feedback outcomes have been observed, the first 5-record integration batch has been frozen, a deterministic 4/1 feedback train/validation split has been persisted, and the frozen feedback has been materialized successfully as a YOLO segmentation dataset. V1 training has **not** started yet.

---

## 1. Architecture and rules

MIIRAG extends the existing Crack-to-Label application with a local human-in-the-loop learning cycle. It does not replace the application and does not require an LLM, VLM, cloud service, or a new annotation UI.

Lifecycle:

1. train/evaluate a reproducible V0 segmentation baseline;
2. load the exact active registered checkpoint for normal inference;
3. capture the AI proposal before human review;
4. capture the final saved annotation;
5. infer `accepted`, `corrected`, `rejected`, or `redrawn`;
6. store versioned feedback locally;
7. freeze a threshold-sized batch;
8. split the frozen batch deterministically;
9. materialize validated feedback polygons as YOLO segmentation data;
10. fine-tune from the active checkpoint to a V1 **candidate**;
11. evaluate V1 against fixed rules;
12. promote manually only after passing evaluation; retain rollback.

Rules:

- work on `miirag-human-loop` until merge-ready;
- backend state is authoritative;
- model/data artifacts stay local;
- no training after every click;
- feedback must be attributed to the checkpoint that actually produced the proposal;
- only **training-split** images may be used for feedback/adaptation;
- the frozen 90-image baseline test role is reporting-only and must not influence tuning, feedback, V1 design, thresholds, or promotion rules;
- integration-test feedback/batches must remain clearly separated from the later scientific 50-100 record adaptation experiment.

Repository:

```text
NTinkicht/crack-to-label_NTT
```

Development branch:

```text
miirag-human-loop
```

Verified branch milestone after the feedback-dataset CLI fix:

```text
f90947a fix(miirag): make feedback dataset CLI import repo modules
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
paired:              600
image dimensions:    1920 x 1080
mask dimensions:     1920 x 1080
image format:        PNG
mask format:         PNG
mask background:     RGB [0,0,0]
mask foreground:     RGB [255,255,255]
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

Do not create a fresh random baseline split during a rerun.

---

## 3. New VM environment - verified 2026-08-08

### 3.1 Python selection

The repository declares:

```text
Python >=3.12,<3.13
```

On the replacement VM, global Python installations were unsuitable for the experiment. `py -0p` showed Python 3.12 in the user profile and Python 3.11 under `C:\Python311`. Global installs to Python 3.11 failed with Windows permission errors such as `WinError 5` when writing under `C:\Python311`.

Use a project-local Python 3.12 virtual environment:

```powershell
Set-Location "C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 3.2 Exact successful ML/backend installs

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy==2.5.1 Pillow==11.3.0 opencv-python==4.14.0.94 "scipy>=1.12,<2"
.\.venv\Scripts\python.exe -m pip install ultralytics==8.4.116
.\.venv\Scripts\python.exe -m pip install fastapi==0.141.1 uvicorn==0.52.1 "uvicorn[standard]" "python-multipart>=0.0.9" "aiofiles>=23.2.1"
```

Verified versions:

```text
Python target:        3.12 virtual environment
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
```

Verification command:

```powershell
.\.venv\Scripts\python.exe -c "import torch, ultralytics, numpy, cv2, scipy, fastapi, uvicorn, aiofiles; print('Python OK'); print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Ultralytics:', ultralytics.__version__); print('NumPy:', numpy.__version__); print('OpenCV:', cv2.__version__); print('SciPy:', scipy.__version__); print('FastAPI:', fastapi.__version__); print('Uvicorn:', uvicorn.__version__)"
```

### 3.3 Frontend - verified on replacement VM

```text
Node.js: v24.19.0
npm:     11.17.0
Vite:    5.4.21 (verified previously from the locked frontend install)
```

Install/start:

```powershell
Set-Location "C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT\gui\web\frontend"
npm ci
npm run dev
```

Do not run `npm audit fix --force` during the experiment; it can introduce breaking/unreproducible dependency changes.

### 3.4 Start backend

```powershell
Set-Location "C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT"
.\.venv\Scripts\python.exe gui\web\backend\main.py
```

The direct development entrypoint was restored earlier and is intentionally supported.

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
train images:       420
train segments:    1145
validation images:   90
validation segments:234
test images:         90
test segments:      252
total segments:    1631
dropped contours:    16
mean raster polygon IoU: 0.994647
```

---

## 5. V0 training, registry and metrics

Training command used:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_train_v0.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --epochs 50 --device cpu --imgsz 640 --batch 2 --version edmcrack600-yolo11n-seg-v0
```

CPU run duration was approximately 5.53 hours.

Active version:

```text
edmcrack600-yolo11n-seg-v0
```

Registry:

```text
<dataset>\output\miirag\models\model_registry.json
```

Checkpoint:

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

Ultralytics mask metrics:

```text
Validation precision:    0.425087
Validation recall:       0.260684
Validation mAP50:        0.189053
Validation mAP50-95:     0.052134

Test precision:          0.310216
Test recall:             0.166667
Test mAP50:              0.113425
Test mAP50-95:           0.027415
```

Raster metrics:

```text
Validation Mean IoU:       0.335582
Validation Global IoU:     0.397983
Validation Mean Dice:      0.475091
Validation Global Dice:    0.569368
Validation pixel precision:0.491651
Validation pixel recall:   0.504065
Validation zero predictions: 9

Test Mean IoU:             0.299309
Test Global IoU:           0.361973
Test Mean Dice:            0.428791
Test Global Dice:          0.531542
Test pixel precision:      0.445456
Test pixel recall:         0.443116
Test zero predictions:     14
```

---

## 6. Load the active V0 into Crack-to-Label

The MIIRAG active-model resolver is dataset-scoped and only attributes feedback when Crack-to-Label is actually running the same registered custom checkpoint.

Verified active configuration:

```text
version_id:   edmcrack600-yolo11n-seg-v0
model_family: yolo-segmentation
adapter:      ultralytics-yolo-segmentation
category:     Instance Segmentation
model:        YOLO11 Segmentation
size:         n
weights:      custom
checkpoint:   exact registered best.pt
```

Runtime endpoints:

```text
GET  /api/miirag/models/active/inference
POST /api/miirag/models/active/load
```

The active V0 loaded successfully and `/api/ai/status` reported `loaded: true`; `/api/ai/config` pointed to the exact registered `best.pt`. Live inference was visually verified in the React annotator.

---

## 7. Human Loop configuration and integration-test policy

Default/real experiment target remains:

```text
threshold: 50
recommended real collection: 50-100 high-quality training-split reviews
```

For end-to-end integration testing only, threshold was temporarily changed to 5:

```json
{
  "enabled": true,
  "threshold": 5,
  "eligible_outcomes": ["accepted", "corrected", "redrawn"],
  "minimum_corrected": 1,
  "manual_promotion": true
}
```

**This threshold=5 configuration is not the final scientific experiment. Restore threshold 50 before genuine adaptation-data collection.**

Outcome semantics:

```text
accepted  -> final saved geometry matches proposal
corrected -> final geometry differs but still overlaps proposal
redrawn   -> proposal substantially replaced
rejected  -> no final validated proposal geometry
```

`corrected_records` is a correction-signal counter, therefore it counts **Corrected + Redrawn**, not only literal `corrected` outcomes.

Rejected records remain auditable but are not eligible supervised examples.

If the model predicts no geometry, the middleware clears the pending proposal. A later manual-only annotation is valid annotation work but does **not** create Human Loop feedback because there is no model proposal to compare against.

---

## 8. Live Human Loop integration records - verified

Verified records:

```text
images/582.png  accepted
images/581.png  redrawn
images/99.png   redrawn
images/98.png   rejected
images/484.png  accepted
images/481.png  accepted
images/495.png  corrected
```

`495.png` was the clean literal Corrected test:

```text
ProposalPolygons: 1
FinalPolygons:    2
Overlap:          1.000
Outcome:          corrected
```

The integration pool reached:

```text
total_records:       7
available_records:   7
eligible_records:    6
corrected_records:   3
threshold:           5
minimum_corrected:   1
ready:               true
```

### Polygon zero-area troubleshooting

During UI correction testing, saving could fail with errors such as:

```text
polygon 23 has zero area
```

This occurred on complex model outputs containing malformed/thin polygons. Practical workaround for testing:

- choose a simpler training image with 1-3 clean predicted polygons;
- avoid complex vertex manipulation;
- for a literal Corrected test, preserve the clean AI polygon and add one simple additional polygon around a missed crack;
- the feedback-dataset materializer also rejects zero-area final polygons so invalid geometry cannot silently enter training.

---

## 9. First frozen integration batch

Frozen batch ID:

```text
edmcrack600-v0-integration-test-001
```

Freeze response:

```text
threshold:          5
corrected_records:  2
```

Frozen membership, verified by session ID:

```text
582.png  accepted
581.png  redrawn
99.png   redrawn
484.png  accepted
481.png  accepted
```

The rejected `98.png` was excluded automatically. The later literal `495.png / corrected` remained outside this first batch.

After freeze:

```text
total_records:       7
available_records:   2
eligible_records:    1
corrected_records:   1
ready:               false
```

Frozen manifests are immutable and source JSONL history remains append-only.

---

## 10. Deterministic feedback split

The frozen 5-record batch was split with:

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

Persisted manifest:

```text
<dataset>\output\miirag\feedback\splits\edmcrack600-v0-integration-test-001-split.json
```

Verified assignment:

```text
TRAIN (4)
484.png  accepted
99.png   redrawn
582.png  accepted
581.png  redrawn

VALIDATION (1)
481.png  accepted
```

Rebuild command from repository root:

```powershell
.\.venv\Scripts\python.exe -c "import json; from pathlib import Path; from core.miirag.store import FrozenFeedbackBatch; from core.miirag.feedback_split import build_feedback_split_manifest, save_feedback_split_manifest; root=Path(r'C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600\output\miirag'); batch_path=next((root/'feedback'/'batches').rglob('edmcrack600-v0-integration-test-001-*.json')); batch=FrozenFeedbackBatch.from_dict(json.loads(batch_path.read_text(encoding='utf-8'))); manifest=build_feedback_split_manifest(batch); out=root/'feedback'/'splits'/'edmcrack600-v0-integration-test-001-split.json'; save_feedback_split_manifest(out, manifest); print(json.dumps(manifest.to_dict(), indent=2)); print('Saved:', out)"
```

Do not overwrite an existing split manifest casually; persistence intentionally protects against accidental replacement.

---

## 11. Materialize frozen feedback as YOLO segmentation data

Implemented in:

```text
core/miirag/feedback_dataset.py
scripts/miirag_prepare_feedback_dataset.py
tests/miirag/test_feedback_dataset.py
```

Feature commit:

```text
4599ec0 feat(miirag): materialize frozen feedback for YOLO training
```

CLI import-path fix:

```text
f90947a fix(miirag): make feedback dataset CLI import repo modules
```

Focused tests verified on replacement VM:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests\miirag -p "test_feedback_dataset.py" -v
```

Result:

```text
Ran 2 tests in 0.237s
OK
```

Materialization command:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_prepare_feedback_dataset.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --split "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600\output\miirag\feedback\splits\edmcrack600-v0-integration-test-001-split.json"
```

Output:

```text
<dataset>\output\miirag\feedback_datasets\edmcrack600-v0-integration-test-001\
├── images\train   (4)
├── images\val     (1)
├── labels\train   (4)
├── labels\val     (1)
├── data.yaml
└── preparation_report.json
```

Verified preparation report:

```text
schema_version:        1
source_count:          5
class:                 crack
train records:         4
train polygons:        4
train outcomes:        accepted=2, redrawn=2
validation records:    1
validation polygons:   1
validation outcomes:   accepted=1
total outcomes:        accepted=3, redrawn=2
hardlinks:             5
copies:                0
image size:            1920 x 1080 for all 5
feedback split digest: 4349e16347082cbd804c53fa92d125a978f228c3e3f979bad6c88282144ad75f
```

The builder verifies frozen-batch/split identity, uses only final human-validated polygons, normalizes coordinates to YOLO format, rejects rejected/empty targets, rejects zero-area polygons and points outside image bounds, and writes a reproducibility report.

---

## 12. CI milestones

Relevant verified GitHub Actions runs:

```text
Run 39 - commit 525d59c - success
Run 45 - commit 4599ec0 - success
Run 46 - commit f90947a - success
```

Do not state a new commit has passed CI until its workflow result has been checked.

---

## 13. Migration/recovery checklist

When moving to another VM:

1. copy the **entire dataset directory**, including `output\miirag`;
2. restore the same absolute dataset path when possible because the registry/config may contain absolute checkpoint paths;
3. fresh-clone the Git repository and checkout `miirag-human-loop`;
4. create the Python 3.12 project-local `.venv` using the commands in section 3;
5. run `npm ci` in the frontend;
6. start backend and frontend;
7. load the dataset;
8. verify model registry and `best.pt` exist;
9. verify active resolver/load/config points to the exact V0 checkpoint;
10. verify Human Loop config, feedback JSONL, batch manifests and split manifests are present;
11. never recreate frozen artifacts merely because the machine changed.

Feedback record files are not named only by model version. The store sanitizes the model version and appends a 10-character SHA256-derived suffix, e.g.:

```text
edmcrack600-yolo11n-seg-v0-40cc40f131.jsonl
```

Use discovery rather than hard-coding a plain filename when inspecting records.

---

## 14. Current stop point and next work

**Current stop point:** the integration feedback dataset has been created successfully. Do not freeze another integration batch and do not promote anything yet.

Next implementation/execution sequence:

1. inspect `preparation_report.json` and `data.yaml` one final time;
2. add/use a controlled V1 candidate-training entry point that consumes:
   - active V0 `best.pt`;
   - frozen batch `edmcrack600-v0-integration-test-001`;
   - deterministic feedback split manifest;
   - materialized feedback `data.yaml`;
3. run a small V1 **integration** fine-tune from V0, not from generic pretrained weights;
4. register output only as `candidate`, never auto-promote;
5. evaluate candidate through the existing evaluation gate;
6. exercise manual promotion/rollback workflow;
7. restore Human Loop threshold to 50;
8. implement a code-level training-split guard before genuine bulk feedback collection;
9. isolate/discard the threshold-5 integration batch from the scientific experiment dataset;
10. collect 50-100 genuine high-quality training-split feedback examples for the real V1 experiment.

The protected baseline test set remains reporting-only throughout this process.
