# MIIRAG reproducible rebuild and recovery runbook

**Status:** Living operational source of truth. Update this file whenever a MIIRAG dependency, command, frozen artifact, model lifecycle rule, feedback procedure, evaluation policy, troubleshooting step, or recovery procedure changes.

**Last verified milestone (2026-08-08):** EdmCrack600 V0 is trained/evaluated and is restored as the active Crack-to-Label model after a complete threshold-5 integration lifecycle test. The Human Loop has been exercised end-to-end, all four feedback outcomes were observed, a 5-record integration batch was frozen/split/materialized, a 3-epoch V1 integration candidate was trained from the exact active V0 checkpoint, V1 was compared with V0 on the exact frozen 90-image validation split, then a temporary integration-only evaluation gate was persisted, V1 was promoted and loaded live, and rollback restored V0 and reloaded the original V0 `best.pt`. The protected baseline test split was not used for the V1 decision path. A train-only feedback guard is the next safety milestone before real 50-100-record collection.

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
11. fine-tune from the active checkpoint to a V1 candidate;
12. compare V1 with active V0 on frozen validation data;
13. apply explicit pre-agreed evaluation rules;
14. promote only after a passing persisted evaluation plus manual approval;
15. retain previous checkpoints for rollback.

Mandatory rules:

- development stays on `miirag-human-loop` until merge-ready;
- backend state is authoritative;
- model/data artifacts stay local;
- no training after every click;
- feedback must be attributed to the checkpoint that actually produced the proposal;
- only baseline **training-split** images may contribute feedback/adaptation data;
- the frozen 90-image baseline test set is reporting-only and must not influence thresholds, feedback collection, hyperparameters, V1 design, candidate selection, or promotion rules;
- the threshold-5 integration experiment is disposable engineering evidence and must remain separate from the later scientific 50-100-record experiment;
- candidate training never auto-promotes.

Repository/branch:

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

Verified path:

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

Frozen split:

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

The replacement VM exposed Python 3.12 in the user profile and Python 3.11 under `C:\Python311`; global Python 3.11 installs failed with Windows permission errors. Use a project-local Python 3.12 virtual environment.

```powershell
Set-Location "C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy==2.5.1 Pillow==11.3.0 opencv-python==4.14.0.94 "scipy>=1.12,<2"
.\.venv\Scripts\python.exe -m pip install ultralytics==8.4.116
.\.venv\Scripts\python.exe -m pip install fastapi==0.141.1 uvicorn==0.52.1 "uvicorn[standard]" "python-multipart>=0.0.9" "aiofiles>=23.2.1"
```

Verified runtime/components:

```text
Python:               3.12.10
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

Backend:

```powershell
Set-Location "C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT"
.\.venv\Scripts\python.exe gui\web\backend\main.py
```

Frontend:

```powershell
Set-Location "C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT\gui\web\frontend"
npm ci
npm run dev
```

Do not use `npm audit fix --force` during the experiment.

---

## 4. Dataset audit, mask semantics and V0 preparation

Audit:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_audit_dataset.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --verify-files --strict
```

Expected:

```text
Images: 600
Mask images: 600
Paired: 600
Missing masks: 0
Orphan masks: 0
Dimension mismatches: 0
Unreadable files: 0
Ready for split: True
```

Mask semantics:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_inspect_mask_semantics.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600"
```

Prepare V0 YOLO view:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_prepare_yolo_v0_dataset.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --overwrite
```

Verified prepared view:

```text
train images:           420
train segments:        1145
validation images:       90
validation segments:    234
test images:             90
test segments:          252
total segments:        1631
dropped contours:        16
mean polygon raster IoU: 0.994647
```

---

## 5. V0 training and evaluation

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
Validation Mean IoU:         0.335582
Validation Global IoU:       0.397983
Validation Mean Dice:        0.475091
Validation Global Dice:      0.569368
Validation pixel precision:  0.491651
Validation pixel recall:     0.504065
Validation zero predictions: 9

Test Mean IoU:               0.299309
Test Global IoU:             0.361973
Test Mean Dice:              0.428791
Test Global Dice:            0.531542
Test pixel precision:        0.445456
Test pixel recall:           0.443116
Test zero predictions:       14
```

The test metrics are formal reporting only.

---

## 6. Load the exact active V0 into Crack-to-Label

Runtime endpoints:

```text
GET  /api/miirag/models/active/inference
POST /api/miirag/models/active/load
```

Verified configuration:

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

## 7. Human Loop integration configuration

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
accepted  -> final geometry matches proposal
corrected -> final geometry differs but still overlaps proposal
redrawn   -> proposal substantially replaced
rejected  -> no final validated proposal geometry
```

`corrected_records` counts `corrected + redrawn`. Rejected records remain auditable but are not eligible supervised examples. If a model predicts no geometry, the middleware clears the pending proposal; a later manual-only annotation does not create model-feedback data.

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

Literal Corrected test on `495.png`:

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

### Zero-area polygon troubleshooting

Observed UI error:

```text
polygon 23 has zero area
```

Use an image with 1-3 simple predicted polygons. Preserve a clean AI polygon and add a simple non-zero-area polygon for a controlled Corrected case. The feedback materializer independently rejects zero-area final polygons.

---

## 8. First frozen integration batch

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

`98.png / rejected` was excluded automatically. `495.png / corrected` remains outside the first batch.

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

Feedback JSONL uses a sanitized version plus SHA-derived suffix, e.g.:

```text
edmcrack600-yolo11n-seg-v0-40cc40f131.jsonl
```

Frozen batch manifests are immutable; source JSONL stays append-only.

---

## 9. Deterministic feedback split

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

## 10. Materialize frozen feedback as YOLO segmentation data

Feature/fix commits:

```text
4599ec0 feat(miirag): materialize frozen feedback for YOLO training
f90947a fix(miirag): make feedback dataset CLI import repo modules
```

Focused test:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests\miirag -p "test_feedback_dataset.py" -v
```

Verified:

```text
Ran 2 tests in 0.237s
OK
```

Materialize:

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
image size:            1920 x 1080
feedback split digest: 4349e16347082cbd804c53fa92d125a978f228c3e3f979bad6c88282144ad75f
```

Output:

```text
<dataset>\output\miirag\feedback_datasets\edmcrack600-v0-integration-test-001\
  images\train
  images\val
  labels\train
  labels\val
  data.yaml
  preparation_report.json
```

---

## 11. V1 integration candidate training - verified

Training CLI commit:

```text
2200855 feat(miirag): add controlled V1 candidate training CLI
```

Candidate:

```text
edmcrack600-yolo11n-seg-v1-integration-001
```

Command:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_train_candidate.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --split "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600\output\miirag\feedback\splits\edmcrack600-v0-integration-test-001-split.json" --candidate-version "edmcrack600-yolo11n-seg-v1-integration-001" --epochs 3 --imgsz 640 --batch 2 --device cpu
```

Verified plan:

```text
active parent:     edmcrack600-yolo11n-seg-v0
base checkpoint:   exact registered V0 best.pt
feedback batch:    edmcrack600-v0-integration-test-001
feedback train:    4
feedback val:      1
epochs:            3
image size:        640
batch:             2
device:            cpu
workers:           0
seed:              42
promotion:         DISABLED
```

Training completed successfully in approximately 0.003 hours.

Candidate checkpoint:

```text
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v1-integration-001\weights\best.pt
```

Registered entry:

```text
version_id:       edmcrack600-yolo11n-seg-v1-integration-001
model_family:     yolo-segmentation
adapter_id:       ultralytics-yolo-segmentation
parent_version:   edmcrack600-yolo11n-seg-v0
feedback batch:   edmcrack600-v0-integration-test-001
feedback train:   4
feedback val:     1
```

The candidate's one-image feedback-validation metrics (`mAP50=0.995`) are only a smoke signal and must not be interpreted as evidence of improvement.

---

## 12. 90-image V0-vs-V1 validation comparison - verified

Feature commit:

```text
9991617 feat(miirag): compare candidate on frozen V0 validation
```

Command executed:

```powershell
.\.venv\Scripts\python.exe scripts\miirag_evaluate_candidate_validation.py "C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600" --candidate-version "edmcrack600-yolo11n-seg-v1-integration-001" --device cpu
```

Policy inherited from the saved V0 mask-metrics report:

```text
role:               validation only
images:             90
confidence:         0.25
mask threshold:     0.5
image size:         640
protected test:     NOT EVALUATED
promotion decision: NOT EVALUATED
```

Verified results:

```text
Metric             V0        V1        Delta
Mean IoU           0.335582  0.336072  +0.000490
Global IoU         0.397983  0.397625  -0.000358
Mean Dice          0.475091  0.475699  +0.000608
Global Dice        0.569368  0.569001  -0.000367
Pixel precision    0.491651  0.492118  +0.000467
Pixel recall       0.504065  0.504996  +0.000931
Zero predictions   9         9          0
```

Interpretation: the integration V1 is effectively neutral. This proves the V0 -> feedback -> V1 -> fixed-validation-comparison pipeline works; it does not prove a scientific model improvement.

---

## 13. Integration-only evaluation, promotion, live load and rollback - verified

A temporary lifecycle gate was used only to test the machinery:

```text
metric:               mean_iou
direction:            maximize
minimum_improvement:  0.0
required:             true
```

Exact gate values read from the saved 90-image validation report:

```text
V0 mean_iou: 0.3355817737088051
V1 mean_iou: 0.33607203637573263
improvement: +0.0004902626669275323
passed:      true
```

Persisted evaluation report:

```text
<dataset>\output\miirag\evaluations\edmcrack600-yolo11n-seg-v1-integration-001.json
```

This gate is **not** a scientific promotion criterion. It was chosen only to exercise the lifecycle safely.

Promotion succeeded:

```text
V0 -> superseded
V1 -> active
previous_active -> edmcrack600-yolo11n-seg-v0
```

The active resolver then returned V1 and the runtime load succeeded:

```text
version_id:      edmcrack600-yolo11n-seg-v1-integration-001
checkpoint_path: <dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v1-integration-001\weights\best.pt
loaded:          true
loading:         false
progress:        1.0
error_code:      null
custom_path:     exact V1 best.pt
```

Rollback was then executed explicitly to V0 with reason:

```text
Integration lifecycle test completed - restore V0 baseline
```

Verified rollback state/history:

```text
V0 -> active
V1 -> superseded
history promote:  V1, previous_active=V0
history rollback: V0, previous_active=V1
```

The active-model loader was run again after rollback and the live runtime was verified:

```text
version_id:      edmcrack600-yolo11n-seg-v0
checkpoint_path: <dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\weights\best.pt
loaded:          true
loading:         false
progress:        1.0
error_code:      null
custom_path:     exact original V0 best.pt
```

The displayed `Finalisingâ¦` string is only a terminal character-encoding display issue for the ellipsis and did not indicate a loading failure.

---

## 14. Train-only feedback guard

Before genuine Human Loop collection, feedback must be accepted only for the 420 frozen baseline-training images. Validation/test images must never enter adaptation data.

Implementation milestone:

```text
90b9960 feat(miirag): enforce train-only Human Loop feedback
```

The guard:

- derives eligibility from the authoritative frozen baseline split;
- activates when the dataset registry contains the matching `source_split_digest` recorded by V0;
- accepts only IDs in `manifest.train`;
- blocks validation/test/unknown IDs centrally in `HumanLoopService.append_feedback`;
- skips proposal capture for non-training images so stale pending proposals are not created;
- exposes guard status through `HumanLoopService.capabilities()`.

After pulling the guard commit, verify with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests\miirag -p "test_feedback_guard.py" -v
```

Then, with backend running and EdmCrack600 loaded:

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/miirag/capabilities" | ConvertTo-Json -Depth 6
```

Expected guard fields:

```text
feedback_train_split_guard: true
feedback_split_source_digest: 10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57
```

---

## 15. Restore real Human Loop threshold

After the guard is verified, restore the real threshold before genuine collection:

```powershell
$body=@{enabled=$true; threshold=50; eligible_outcomes=@("accepted","corrected","redrawn"); minimum_corrected=1; manual_promotion=$true} | ConvertTo-Json -Depth 5; Invoke-RestMethod -Method Put -Uri "http://127.0.0.1:7878/api/miirag/config" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

The threshold-5 integration records/batch/candidate remain historical engineering evidence. Do not merge them into the real scientific feedback batch.

---

## 16. CI milestones

Verified GitHub Actions milestones:

```text
Run 39 - commit 525d59c - success
Run 45 - commit 4599ec0 - success
Run 46 - commit f90947a - success
Run 47 - commit 8d55384 - success
Run 48 - commit 2200855 - success
Run 49 - commit 9991617 - success
Run 50 - commit cdd01e5 - success
Run 51 - commit 943f8c1 - success
```

Never claim a newer commit passed CI until its workflow result has been checked.

---

## 17. Migration/recovery checklist

When moving to another VM:

1. copy the **entire dataset directory**, including `output\miirag`;
2. preserve the same absolute dataset path when possible because registry/config entries can contain absolute checkpoint paths;
3. fresh-clone the repository and checkout `miirag-human-loop`;
4. create the Python 3.12 `.venv` with the exact commands above;
5. run `npm ci` in the frontend;
6. start backend/frontend;
7. load the dataset;
8. verify V0 registry entry and V0 `best.pt`;
9. verify active resolver/load/config points to the exact V0 checkpoint;
10. verify feedback JSONL, frozen batch, split manifest and feedback dataset;
11. verify V1 integration candidate/checkpoint, validation report and lifecycle history if continuing from this stage;
12. verify the train-only feedback guard reports active before real collection;
13. never recreate frozen artifacts merely because the machine changed.

---

## 18. Current stop point and next work

**Current stop point:** the threshold-5 Human Loop integration pipeline and lifecycle test are complete. V1 was trained, validated, temporarily promoted and genuinely loaded, then rollback restored and genuinely reloaded V0. V0 is active; V1 is superseded. The protected test set was not used for the V1 decision path.

Next sequence:

1. pull and verify the train-only feedback guard commit;
2. confirm `/api/miirag/capabilities` reports the guard active for EdmCrack600;
3. restore Human Loop threshold from 5 to 50;
4. isolate the threshold-5 integration batch/candidate/reports from scientific experiment artifacts;
5. collect 50-100 genuine high-quality **training-split** feedback examples;
6. freeze and split the real feedback batch reproducibly;
7. train the real V1 candidate from the active V0 checkpoint;
8. evaluate on the frozen 90-image validation split using promotion rules fixed in advance;
9. promote manually only if the real candidate passes those rules;
10. use the protected 90-image test split only for final reporting after all choices are frozen.
