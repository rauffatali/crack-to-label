# MIIRAG Rebuild, Recovery and Reproducibility Runbook

**Status:** Living technical source of truth for the MIIRAG capstone implementation.

**Normal teammate documentation:** [`QUICK_START.md`](QUICK_START.md)

**Dataset/profile documentation:** [`DATASETS.md`](DATASETS.md)

This runbook is intentionally more detailed. It is for recovery, reproducibility, debugging and explaining exactly how the capstone experiment was constructed. The normal team workflow should use the MIIRAG browser page and configuration layer rather than the low-level scripts/API commands documented here.

---

## 1. Current verified milestone

As of 2026-08-09:

- the EdmCrack600 V0 baseline is trained and evaluated;
- EdmCrack600 uses an immutable seed-42 420/90/90 train/validation/test split;
- V0 is restored as the active model after a complete threshold-5 integration lifecycle test;
- all four Human Loop outcomes (`accepted`, `corrected`, `redrawn`, `rejected`) have been exercised;
- feedback freeze, deterministic split, YOLO materialization, V1 fine-tuning, fixed-validation comparison, persisted evaluation, promotion, live V1 loading, rollback and live V0 restoration were verified end-to-end;
- the protected baseline test split was not used for the V1 promotion-decision path;
- a code-level train-only feedback guard is verified for EdmCrack600 and generalized to newly prepared datasets through their own frozen split manifest;
- MIIRAG now has a teammate-facing configuration/UI layer, dataset profiles, machine-local overrides, one-command CLI, browser experiment dashboard and one-click operations;
- long operations are exposed as single-slot background jobs;
- candidate experiments freeze the project configuration/promotion rules before V1 evaluation;
- the low-level scripts remain recovery/debugging tools, not the normal teammate interface.

Latest verified code CI before this documentation update:

```text
Run 67
commit 4096f7c27f20bfd5a08f3eea00225823bf4973e9
Python tests: PASS
Python compile: PASS
npm ci: PASS
TypeScript/Vite build: PASS
```

The real 50-100-record scientific adaptation experiment has **not** yet been completed.

---

## 2. Scientific objective and non-negotiable controls

MIIRAG extends Crack-to-Label with a local Human-in-the-Loop learning cycle for road-damage/crack segmentation.

Scientific objective:

```text
Does learning from human-reviewed AI proposals improve segmentation quality
and/or reduce annotation correction effort?
```

Primary model-quality measures:

```text
IoU / Dice
pixel precision / recall
zero-prediction count
```

Human-review measures available in the feedback system:

```text
accepted
corrected
redrawn
rejected
review duration
edit/interaction fields when populated
```

Mandatory controls:

1. Development stays on `miirag-human-loop` until merge-ready.
2. Model/data artifacts remain local below the dataset `output/miirag` workspace.
3. Feedback is attributed to the checkpoint that actually produced the proposal.
4. Only baseline **training-split** images may contribute adaptation feedback.
5. Baseline validation images may be used for candidate comparison, never adaptation training.
6. The protected baseline test split is reporting-only and must not influence feedback selection, hyperparameters, V1 design, promotion rules or model selection.
7. Candidate training never auto-promotes.
8. Promotion requires a persisted passing evaluation plus explicit manual action.
9. The threshold-5 engineering experiment remains separate from the real 50-100-record scientific experiment.
10. Promotion rules for a scientific V1 are frozen before candidate evaluation; current editable settings cannot retroactively change them.

---

## 3. Repository and branch

```text
Repository: NTinkicht/crack-to-label_NTT
Branch:     miirag-human-loop
```

Fresh clone:

```powershell
git clone https://github.com/NTinkicht/crack-to-label_NTT.git
cd crack-to-label_NTT
git checkout miirag-human-loop
git pull
```

Existing clone:

```powershell
git checkout miirag-human-loop
git pull
```

---

## 4. Configuration hierarchy - current default workflow

Experiment parameters are now configuration rather than source-code edits.

Shared Git-tracked defaults:

```text
configs/miirag/project.yaml
```

Machine-local overrides:

```text
.miirag/local.yaml
```

`.miirag/` is gitignored.

Dataset profiles:

```text
configs/miirag/datasets/
  edmcrack600.yaml
  generic-binary-masks.yaml
  _template.yaml
```

Resolution order:

```text
shared project.yaml
        ↓ overridden by
.miirag/local.yaml
        ↓ dataset path optionally overridden by
MIIRAG_DATASET environment variable
```

Common configurable groups:

```yaml
dataset:
  profile: edmcrack600
  path: ""

model:
  family: yolo-segmentation
  pretrained: yolo11n-seg.pt

baseline_split:
  train_fraction: 0.70
  validation_fraction: 0.15
  test_fraction: 0.15
  seed: 42

baseline_training:
  epochs: 50
  image_size: 640
  batch_size: 2
  device: cpu
  workers: 0
  seed: 42

human_loop:
  enabled: true
  threshold: 50
  minimum_corrected: 1
  eligible_outcomes:
    - accepted
    - corrected
    - redrawn
  manual_promotion: true

adaptation:
  epochs: 10
  image_size: 640
  batch_size: 2
  device: cpu
  workers: 0
  seed: 42

promotion:
  manual: true
  rules:
    - metric: mean_iou
      direction: maximize
      minimum_improvement: 0.0
      required: true
```

Important distinction:

- shared project defaults may specify `human_loop.enabled: true`;
- the core `HumanLoopService` itself remains safe/default-disabled when no dataset-scoped Human Loop config exists;
- `miirag prepare` explicitly writes the configured Human Loop settings to a newly prepared dataset workspace.

---

## 5. Teammate CLI

Entry point:

```powershell
.\.venv\Scripts\python.exe -m miirag <command>
```

Available normal/recovery commands:

```text
setup       interactive machine setup
show        print fully resolved project configuration
doctor      check local prerequisites/configuration
set         change a common local override
prepare     audit/freeze/inspect/materialize a dataset
train-v0    train/evaluate/register configured V0
start       start backend + frontend and open MIIRAG
```

Examples:

```powershell
.\.venv\Scripts\python.exe -m miirag setup
.\.venv\Scripts\python.exe -m miirag doctor
.\.venv\Scripts\python.exe -m miirag show
.\.venv\Scripts\python.exe -m miirag set human_loop.threshold 75
.\.venv\Scripts\python.exe -m miirag set dataset.path "D:\Datasets\EdmCrack600"
.\.venv\Scripts\python.exe -m miirag prepare
.\.venv\Scripts\python.exe -m miirag train-v0
.\.venv\Scripts\python.exe -m miirag start
```

The browser is preferred for normal team operation. CLI commands are useful for first setup and recovery.

---

## 6. Browser MIIRAG dashboard

Route:

```text
/miirag
```

The annotation toolbar contains a **MIIRAG** button.

The settings page exposes the main experiment controls:

```text
dataset profile
local dataset path
Human Loop enabled/threshold/minimum corrected
eligible outcomes
model family / pretrained checkpoint
baseline train/validation/test fractions + seed
adaptation epochs/image size/batch/device/workers/seed
```

Status shown in the browser:

```text
loaded dataset
active model
train-only guard state + split digest
Human Loop state
feedback progress / threshold
model registry versions
candidate evaluation status
```

Operations panel:

```text
1. Prepare Dataset
2. Train V0
3. Create V1 Candidate
4. Evaluate V1
Promote + Load
Reject Candidate
Rollback + Load
```

These operations replace the manual REST/PowerShell workflow for normal teammates.

---

## 7. Background job safety

Long operations run in process-local worker threads exposed through:

```text
GET  /api/miirag/jobs
GET  /api/miirag/jobs/{job_id}
POST /api/miirag/jobs/prepare
POST /api/miirag/jobs/train-v0
POST /api/miirag/jobs/create-candidate
POST /api/miirag/jobs/evaluate-candidate
```

Only one long MIIRAG job is allowed at a time.

The slot is reserved **before** the worker thread starts, preventing two concurrent preparation/training/evaluation jobs from mutating the same experiment workspace.

Keep the backend process running until the operation finishes. Job state itself is process-local; scientific/model artifacts are persisted to disk.

---

## 8. Supported dataset profiles

### EdmCrack600

Profile:

```text
edmcrack600
```

Verified source facts:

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

Authoritative profile pins:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
```

### Generic paired binary masks

Profile:

```text
generic-binary-masks
```

Current turnkey contract:

```text
<dataset>/images/<stem>.png|jpg|jpeg
<dataset>/masks/<same-stem>.png
single foreground class
RGB binary mask
background [0,0,0]
foreground [255,255,255]
```

For a different annotation format/layout (COCO, VOC, multiclass semantics, instance-mask scheme, arbitrary pairing rule), add a tested dataset adapter/profile instead of modifying V0/V1 training code.

See [`DATASETS.md`](DATASETS.md).

---

## 9. Dataset preparation workflow

Normal action:

```text
MIIRAG Operations → Prepare Dataset
```

Recovery CLI:

```powershell
.\.venv\Scripts\python.exe -m miirag prepare
```

One preparation operation performs:

```text
configuration/profile validation
        ↓
dataset audit
        ↓
freeze or reuse baseline split
        ↓
mask-semantics inspection
        ↓
prepare/reuse YOLO segmentation view
```

Generated generic-dataset artifacts:

```text
<dataset>/output/miirag/
  dataset_audit.json
  baseline_split.json
  mask_semantics.json
  human_loop_config.json
  v0_yolo_seg/
    data.yaml
    preparation_report.json
    images/...
    labels/...
```

For EdmCrack600 the split is not regenerated; the committed pinned manifest is reused.

Split protection:

- rerun with same settings → reuse;
- different settings after freeze → reject by default;
- explicit replacement is allowed only for a local unpinned split before a model registry exists;
- once a registry exists, replacement is refused and a new experiment/workspace should be created instead.

---

## 10. Frozen EdmCrack600 identities

Dataset inventory digest:

```text
10d8cade50c2c767725f3038a627854a1b2c63ad17dff664af213aa74144ab1b
```

Baseline split source digest:

```text
10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57
```

Mask-semantics digest:

```text
a3c3dd3600896676247c8220f316e0838f256d53256239e2d689dd4fa9ed0f24
```

Frozen split:

```text
seed:        42
train:      420
validation:  90
test:        90
```

Never create a fresh random EdmCrack600 baseline split during a rerun.

---

## 11. Verified replacement VM environment

Repository policy:

```text
Python >=3.12,<3.13
```

Verified 2026-08-08 replacement VM stack:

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

New configuration dependency:

```text
PyYAML >=6.0.2,<7
```

Recommended full project setup uses the repository installation path:

```powershell
uv sync --python 3.12
```

On the already-provisioned replacement VM, installing only the newly introduced YAML dependency after pulling is sufficient:

```powershell
.\.venv\Scripts\python.exe -m pip install "PyYAML>=6.0.2,<7"
```

Frontend first-time install:

```powershell
cd gui\web\frontend
npm ci
cd ..\..\..
```

---

## 12. Legacy verified EdmCrack600 preparation result

Prepared YOLO V0 view:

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

The new `Prepare Dataset` operation reuses a valid existing V0 view when its stored split digest matches the frozen split.

---

## 13. V0 baseline - verified EdmCrack600 result

Version:

```text
edmcrack600-yolo11n-seg-v0
```

Registry:

```text
<dataset>/output/miirag/models/model_registry.json
```

Checkpoint:

```text
<dataset>/output/miirag/training/edmcrack600-yolo11n-seg-v0/weights/best.pt
```

Checkpoint SHA256:

```text
e44ee0358f246c7c3b69c1e06ca53067b0d998f9ff4c1de1ec7dd8f72bb5f403
```

Baseline report SHA256:

```text
4bea289916e42f357bf035a95afd1b81867b5d7e1817ee7e8d4e9ac5ff052da6
```

Original CPU training duration:

```text
~5.53 hours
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

The test metrics above are historical baseline reporting. They are not used to tune V1.

### Current one-click V0 behavior

`Train V0` now:

1. validates the configured prepared dataset;
2. trains/registers V0 if no active family model exists;
3. computes the fixed raster validation/test baseline report;
4. if the same V0 is already active, reuses training and only resumes any missing raster evaluation stage;
5. refuses to overwrite a different active model silently.

---

## 14. Exact active checkpoint loading

Runtime endpoints:

```text
GET  /api/miirag/models/active/inference
POST /api/miirag/models/active/load
```

Verified EdmCrack600 V0 runtime configuration:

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

The active resolver only attributes feedback when the actual loaded custom checkpoint matches the registered active checkpoint.

Browser promotion/rollback actions automatically request active-checkpoint loading after the registry transition.

---

## 15. Train-only feedback guard

Core rule:

```text
train split       → feedback allowed
validation split  → blocked
protected test    → blocked
unknown image ID  → blocked once a frozen split guard is active
```

EdmCrack600 live verification on 2026-08-08:

```text
4 focused tests: PASS
feedback_train_split_guard: true
feedback_split_source_digest:
10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57
```

Guard discovery is now generic:

1. prefer `<dataset>/output/miirag/baseline_split.json` for newly prepared datasets;
2. retain the committed EdmCrack600 split as backward-compatible candidate;
3. activate only when the exact manifest source digest matches a registered model's `source_split_digest`.

Therefore a new compatible dataset gains the same train-only protection after V0 is registered.

---

## 16. Human Loop outcome semantics

```text
accepted
  final geometry matches proposal

corrected
  final geometry differs but retains sufficient proposal overlap

redrawn
  proposal substantially replaced

rejected
  no final validated proposal geometry
```

Default eligible supervised outcomes:

```text
accepted
corrected
redrawn
```

Rejected records remain auditable but are not normally training targets.

`corrected_records` counts:

```text
corrected + redrawn
```

If a model predicts no geometry, the middleware removes any stale pending proposal; a later manual-only annotation is not misattributed as feedback from that model proposal.

---

## 17. Historical threshold-5 integration experiment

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

Observed feedback records:

```text
582.png  accepted
581.png  redrawn
99.png   redrawn
98.png   rejected
484.png  accepted
481.png  accepted
495.png  corrected
```

Controlled literal Corrected test:

```text
495.png
ProposalPolygons: 1
FinalPolygons:    2
Overlap:          1.000
Outcome:          corrected
```

First frozen integration batch:

```text
batch id: edmcrack600-v0-integration-test-001

582.png  accepted
581.png  redrawn
99.png   redrawn
484.png  accepted
481.png  accepted
```

`98.png / rejected` was excluded automatically.

`495.png / corrected` remained outside that first frozen batch and must be isolated as integration-only evidence before the real scientific batch begins.

---

## 18. Historical deterministic integration feedback split

Configuration:

```text
train_fraction:      0.8
validation_fraction: 0.2
seed:                42
source_count:        5
```

Digest:

```text
4349e16347082cbd804c53fa92d125a978f228c3e3f979bad6c88282144ad75f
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

Materialized integration feedback dataset:

```text
train records:         4
validation records:    1
hardlinks:             5
copies:                0
image size:            1920 x 1080
```

---

## 19. Historical integration V1

Candidate:

```text
edmcrack600-yolo11n-seg-v1-integration-001
```

Parent:

```text
edmcrack600-yolo11n-seg-v0
```

Training settings:

```text
feedback train: 4
feedback val:   1
epochs:         3
image size:     640
batch:          2
device:         cpu
workers:        0
seed:           42
promotion:      disabled during training
```

One-image feedback-validation values such as `mAP50=0.995` were only smoke signals and were never treated as scientific improvement evidence.

---

## 20. Integration V0 vs V1 fixed-validation comparison

Both models were compared on the exact frozen 90-image baseline validation split.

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

Interpretation:

```text
effectively neutral
integration mechanics verified
not scientific evidence of Human Loop improvement
```

The protected test split was not evaluated for this decision path.

---

## 21. Integration-only promotion and rollback verification

Temporary lifecycle gate:

```text
metric:               mean_iou
direction:            maximize
minimum_improvement:  0.0
required:             true
```

Exact gate values:

```text
V0 mean_iou: 0.3355817737088051
V1 mean_iou: 0.33607203637573263
improvement: +0.0004902626669275323
passed:      true
```

This rule was **integration-only**, not a scientific promotion criterion.

Verified sequence:

```text
V0 active
   ↓
V1 candidate evaluated
   ↓
V1 promoted
V0 superseded
   ↓
V1 exact best.pt loaded live
loaded=true / loading=false / error_code=null
   ↓
rollback to V0
V0 active / V1 superseded
   ↓
V0 exact original best.pt loaded live
loaded=true / loading=false / error_code=null
```

Registry history recorded both transitions and the previous active versions.

---

## 22. Current configuration-driven V1 creation

Normal action:

```text
MIIRAG Operations → Create V1 Candidate
```

The operation is enabled when the active model's feedback pool is ready.

It performs:

1. use the explicit requested frozen batch, or recover the latest frozen batch not yet attached to a registered model;
2. otherwise freeze the next threshold-sized eligible batch;
3. write an immutable experiment snapshot below `output/miirag/experiments/`;
4. freeze the current project configuration and promotion rules into that snapshot;
5. create/reuse a deterministic 80/20 feedback split using adaptation seed;
6. create/reuse the feedback YOLO dataset;
7. fine-tune from the exact active checkpoint;
8. register the result as `candidate` only.

Default candidate naming:

```text
<parent>-adapt-001
<parent>-adapt-002
...
```

Candidate training never auto-promotes.

---

## 23. Current candidate evaluation policy

Normal action:

```text
MIIRAG Operations → Evaluate V1
```

Candidate evaluation:

1. identifies the candidate and its parent baseline;
2. finds the candidate's `feedback_batch_id`;
3. loads the experiment snapshot frozen before candidate training;
4. reads promotion rules from that snapshot, **not from current editable settings**;
5. evaluates/reuses the candidate report on the exact frozen baseline validation split;
6. computes the generic metric-rule gate;
7. persists the evaluation to:

```text
<dataset>/output/miirag/evaluations/<candidate>.json
```

The existing promotion endpoint accepts promotion only when:

```text
candidate status == candidate
persisted evaluation exists
report belongs to candidate
report passed == true
current active model still matches evaluation baseline
```

The protected test split is not part of candidate selection.

---

## 24. Browser promotion, rejection and rollback

When a candidate has a passing persisted evaluation:

```text
Promote + Load
```

performs the protected registry promotion, then asks Crack-to-Label to load the newly active exact checkpoint.

When a candidate should not be used:

```text
Reject Candidate
```

keeps the active baseline unchanged and records the candidate lifecycle status.

When the active model has a superseded parent:

```text
Rollback to <parent>
```

reactivates the chosen superseded checkpoint and loads it into the live inference runtime.

---

## 25. Legacy low-level scripts - advanced/recovery only

The following scripts remain valuable for debugging, reproducibility checks and targeted recovery, but teammates should not need them for normal experiment operation:

```text
scripts/miirag_audit_dataset.py
scripts/miirag_inspect_mask_semantics.py
scripts/miirag_prepare_yolo_v0_dataset.py
scripts/miirag_train_v0.py
scripts/miirag_prepare_feedback_dataset.py
scripts/miirag_train_candidate.py
scripts/miirag_evaluate_candidate_validation.py
```

Preferred equivalents:

```text
old audit + semantics + YOLO scripts
  → Prepare Dataset

old V0 training + raster evaluation scripts
  → Train V0

freeze + feedback split + materialize + candidate train scripts
  → Create V1 Candidate

candidate validation + evaluation API
  → Evaluate V1

manual promotion/load/rollback API calls
  → dashboard lifecycle buttons
```

Do not delete the legacy scripts; they remain useful recovery entry points and CI/reference implementations.

---

## 26. Key refactor commits

Usability/configuration phase:

```text
caa9f80  feat(miirag): add teammate configuration layer
41ffa11  build(miirag): support YAML config and local overrides
f7961a5  feat(miirag): expose project config and dashboard API
36e33fe  feat(miirag): add browser experiment dashboard
3e743ee  feat(miirag): add config-driven dataset preparation
72b8b7e  feat(miirag): generalize train-only guard to prepared datasets
1a2b55c  feat(miirag): add background prepare and V0 jobs
95fc13a  feat(miirag): add one-click preparation and V0 controls
c39eba5  feat(miirag): add one-click V1 evaluation lifecycle
4096f7c  test(miirag): accept queued or running initial job state
```

Earlier major implementation commits remain visible in Git history; notable stages include foundation/domain/store/adapters/lifecycle/API, frozen split, feedback capture/attribution, V0 training/evaluation, feedback materialization, candidate training and candidate validation.

---

## 27. CI policy and latest verified result

Current MIIRAG CI covers:

```text
Python 3.12
MIIRAG unit/integration tests
Python source compilation
Node.js 24
npm ci
TypeScript + Vite production build
```

Latest verified code run before this docs commit:

```text
Run 67 - commit 4096f7c - success
```

Historical verified milestones include:

```text
Run 39 - commit 525d59c - success
Run 45 - commit 4599ec0 - success
Run 46 - commit f90947a - success
Run 47 - commit 8d55384 - success
Run 48 - commit 2200855 - success
Run 49 - commit 9991617 - success
Run 50 - commit cdd01e5 - success
Run 51 - commit 943f8c1 - success
Run 54 - commit 7a4984b - success
Run 55 - commit daab1a7 - success
Run 67 - commit 4096f7c - success
```

Never claim a newer commit passed until its workflow result is checked.

---

## 28. Migration/recovery checklist

When moving an existing scientific experiment to another machine:

1. copy the **entire dataset directory**, including `output/miirag`;
2. preserve absolute path when practical because older registry entries may contain absolute checkpoint paths;
3. clone/pull `miirag-human-loop`;
4. install Python 3.12 project dependencies and frontend dependencies;
5. run `python -m miirag setup` to save the new machine-local dataset path/device;
6. run `python -m miirag doctor`;
7. start MIIRAG;
8. load the dataset in Crack-to-Label;
9. verify active model/checkpoint and guard status in the browser;
10. verify frozen feedback batches/splits/experiment snapshots if continuing a V1 experiment;
11. never recreate immutable splits/batches merely because the machine changed.

Important older-workspace note:

```text
Registry/config entries may contain absolute paths.
```

If an old registry checkpoint path points to the previous machine, repair/migrate that path deliberately; do not retrain just to make the path valid.

---

## 29. Current EdmCrack600 stop point before the real experiment

Current intended safe model state:

```text
V0 edmcrack600-yolo11n-seg-v0                  active
V1 edmcrack600-yolo11n-seg-v1-integration-001 superseded
```

V0 was verified loaded live after rollback.

Train-only guard was verified live.

The existing dataset-scoped Human Loop configuration may still reflect the temporary threshold-5 integration setting because the team paused before the final scientific cleanup.

Before real collection:

1. isolate the remaining `495.png / corrected` threshold-5 integration record into integration-only history so it cannot enter the scientific batch;
2. restore Human Loop to the real configuration (`enabled=true`, `threshold=50`, minimum corrected/redrawn requirement as agreed);
3. confirm the active V0 feedback pool begins the scientific run with no available integration-only record mixed in;
4. collect 50-100 genuine high-quality reviews from the frozen **420 training images only**;
5. create the real V1 candidate through the configuration-driven operation;
6. evaluate on the unchanged 90-image validation split using promotion rules frozen before training;
7. promote only if the persisted gate and manual review justify it;
8. use the protected 90-image test split only after all model-selection decisions are frozen;
9. analyze final model quality plus acceptance/correction/redraw/rejection and annotation-effort/time evidence for the capstone report.

---

## 30. Operating principle going forward

For normal capstone work:

> **If changing an experiment parameter requires editing Python or manually constructing an API request, treat that as a usability issue.**

Use:

```text
MIIRAG browser settings
+ dataset profiles
+ .miirag/local.yaml
+ python -m miirag setup/doctor/start
```

Use low-level scripts only when debugging/recovering a specific stage.
