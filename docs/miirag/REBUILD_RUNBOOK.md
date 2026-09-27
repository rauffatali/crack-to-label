# MIIRAG Rebuild, Recovery and Reproducibility Runbook

**Status:** Living technical source of truth for the MIIRAG capstone implementation.

**Normal teammate guide:** [`QUICK_START.md`](QUICK_START.md)  
**Dataset/profile guide:** [`DATASETS.md`](DATASETS.md)

This file is intentionally more technical. The normal teammate workflow is now browser/configuration driven; the low-level scripts and REST commands below are recovery/debugging tools.

---

## 1. Current verified milestone - 2026-08-09

The MIIRAG engineering pipeline is complete enough to run the real scientific experiment.

Verified state:

- EdmCrack600 V0 is trained/evaluated and restored active after the complete integration lifecycle test.
- The authoritative baseline split is frozen at seed 42: 420 train / 90 validation / 90 protected test.
- All Human Loop outcomes were exercised: accepted, corrected, redrawn, rejected.
- Feedback freeze → deterministic feedback split → YOLO materialization → V1 fine-tuning → fixed-validation comparison → persisted evaluation → promotion → live V1 load → rollback → live V0 restore was verified end-to-end.
- The protected 90-image test split was not used for the V1 selection/promotion path.
- The train-only feedback guard is verified and generalized to newly prepared compatible datasets.
- The teammate configuration layer, dataset profiles, machine-local overrides and `python -m miirag` CLI are implemented.
- Dataset preparation, V0 training, V1 creation and V1 evaluation are exposed as single-slot background jobs.
- Candidate experiments freeze a configuration/promotion-rule snapshot before evaluation.
- The browser MIIRAG experience is now guided rather than exposing an always-visible operations popup.
- `/setup` is the single owner of the loaded dataset path; `/miirag` follows the loaded dataset and cannot select a competing path.
- The MIIRAG page is explicitly scrollable inside the application's globally fixed viewport.
- V0 and V1 have separate epoch/batch controls.
- Hardware-sensitive image size and worker count are auto-managed; CPU/GPU/MPS devices are detected and exposed as a constrained dropdown.
- Model family and pretrained checkpoint are constrained dropdowns rather than free text.
- Once model history exists, baseline-defining settings are locked in both the UI and backend.
- Persistent registry state and process-local AI runtime state are now reconciled automatically when `/annotate` opens: if an active MIIRAG checkpoint exists but the backend restart cleared the in-memory runner, the exact registered active checkpoint is restored and verified before it is treated as ready.
- MIIRAG CI now watches the Annotator and Setup integration pages in addition to MIIRAG-specific frontend files.
- The canonical team repository was renamed to `NTinkicht/crack-to-label_Team3`; teammate clone instructions and recovery documentation now use the new repository identity.

Latest verified implementation CI before this runbook commit:

```text
Run 79
commit 40f11a9fa45b5c4ebd68a96e81fb79017b481817
Python unit tests: PASS (166)
Python compilation: PASS
npm ci: PASS
TypeScript/Vite production build: PASS
```

The real 50-100-record scientific adaptation experiment has **not** yet been completed.

---

## 2. Scientific objective and mandatory controls

Objective:

```text
Determine whether learning from human-reviewed AI proposals improves
road-crack segmentation quality and/or reduces annotation correction effort.
```

Main model-quality measures:

```text
Mean / Global IoU
Mean / Global Dice
pixel precision / recall
zero-prediction count
```

Human-review evidence:

```text
accepted
corrected
redrawn
rejected
review duration / correction effort fields when populated
```

Non-negotiable controls:

1. Development remains on `miirag-human-loop` until merge-ready.
2. Model/data artifacts remain local below `<dataset>/output/miirag`.
3. Feedback must be attributed to the checkpoint that actually produced the proposal.
4. Only baseline **training-split** images may contribute adaptation feedback.
5. Baseline validation images may be used for V0-vs-V1 comparison but never adaptation training.
6. The protected baseline test split is reporting-only until model-selection decisions are frozen.
7. Candidate training never auto-promotes.
8. Promotion requires a persisted passing evaluation plus explicit manual action.
9. Threshold-5 integration artifacts remain separate from the real 50-100-record scientific experiment.
10. Scientific promotion rules must be frozen before inspecting the candidate result.
11. Once a baseline/model history exists, profile, baseline split, baseline model and V0 training configuration are immutable for that experiment workspace.
12. "Active in the model registry" and "loaded in the current backend process" are distinct states; runtime use must resolve to the exact active checkpoint before predictions can be attributed to that MIIRAG version.

---

## 3. Repository and branch

Canonical repository:

```text
Repository: NTinkicht/crack-to-label_Team3
Branch:     miirag-human-loop
```

Fresh clone:

```powershell
git clone https://github.com/NTinkicht/crack-to-label_Team3.git
cd crack-to-label_Team3
git checkout miirag-human-loop
```

Existing clone created before the repository rename:

```powershell
git remote set-url origin https://github.com/NTinkicht/crack-to-label_Team3.git
git checkout miirag-human-loop
git pull
```

The GitHub repository ID is unchanged by the rename; the new repository name is the authoritative team-facing identity.

---

## 4. Normal browser flow - authoritative page responsibilities

The page order is:

```text
/setup
  ↓
choose + validate + LOAD dataset
  ↓
/annotate
  ↓
review AI proposals / save annotations
  ↓
/miirag
  ↓
configure + supervise MIIRAG experiment lifecycle
```

### `/setup`

This is the **only** dataset-path selector.

It owns:

- dataset path entry/browse;
- source validation;
- class/label setup required by Crack-to-Label;
- loading the dataset into the backend session.

### `/annotate`

This is where the human reviews AI proposals and saves final annotations. MIIRAG captures attributable proposal/review feedback through the backend middleware when Human Loop is enabled.

On Annotator mount, the frontend now reconciles the process-local AI runtime with the persistent MIIRAG model registry. If the dataset has an active MIIRAG model but the backend was restarted and therefore has no matching in-memory runner, the Annotator requests the exact active checkpoint, waits for asynchronous loading to finish, verifies `loading: false`, and confirms that `/api/ai/config` points to the same checkpoint before reporting it ready. Reopening Annotator when the correct checkpoint is already loaded is a no-op.

### `/miirag`

This page follows the dataset already loaded by `/setup`.

It does **not** expose a second editable dataset path. If the machine-local MIIRAG path differs from the actually loaded dataset, the loaded session path wins and is synchronized into the local MIIRAG configuration.

If no dataset is loaded, `/miirag` shows only Step 1 and sends the user to Setup instead of showing premature experiment operations.

---

## 5. Browser guided lifecycle

The old always-visible/fixed MIIRAG Operations popup is no longer the normal interface.

The first card on `/miirag` is a **stage-aware Next Step**:

```text
Step 1  Load dataset in Setup
   ↓
Step 2  Prepare Dataset
   ↓
Step 3  Train V0
   ↓
Step 4  Collect Human Loop feedback in Annotator
   ↓
Step 5  Create V1 Candidate when threshold is ready
   ↓
Step 6  Evaluate V1 on frozen validation
   ↓
Step 7  Promote + Load OR Reject
   ↓
Rollback only when a valid superseded parent exists
```

Only the relevant action is prominent.

While collecting feedback, MIIRAG explicitly tells the user that nothing needs to be clicked in the experiment page; the user returns to the annotator and the feedback counter updates automatically.

Long-running job state auto-refreshes. The old manual **Refresh** button was removed.

The old **Save Settings** label was replaced by **Apply Changes**, with an explicit notice:

```text
Applying settings never starts training.
```

---

## 6. Scroll behavior

Global application CSS intentionally uses:

```css
html,
body,
#root {
  height: 100%;
  overflow: hidden;
}
```

Therefore route pages that need document-like scrolling must own an internal scroller.

The MIIRAG route now uses:

```text
h-full overflow-y-auto
```

with bottom padding, so `/miirag` is scrollable without changing the annotation workspace's global layout behavior.

---

## 7. Configuration hierarchy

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
configs/miirag/project.yaml
        ↓ overridden by
.miirag/local.yaml
        ↓ dataset path optionally overridden by
MIIRAG_DATASET environment variable
```

The browser normally maintains the local override; source-code edits are not required for experiment parameters.

---

## 8. Baseline model configuration

The first trainable family is currently:

```text
yolo-segmentation
adapter: ultralytics-yolo-segmentation
```

The UI model-family control is a dropdown generated from supported MIIRAG training capabilities. Arbitrary text is not accepted as the teammate workflow.

Current known YOLO11 segmentation checkpoint choices:

```text
yolo11n-seg.pt
yolo11s-seg.pt
yolo11m-seg.pt
yolo11l-seg.pt
yolo11x-seg.pt
```

Adding a new model family requires a tested `TrainingAdapter`; it should not be enabled merely by allowing a user to type another family string.

---

## 9. V0 and V1 training controls

V0 baseline and V1 adaptation are separate configuration groups.

Default shared values:

```yaml
baseline_training:
  epochs: 50
  image_size: 640
  batch_size: 2
  device: cpu
  workers: 0
  seed: 42

adaptation:
  epochs: 10
  image_size: 640
  batch_size: 2
  device: cpu
  workers: 0
  seed: 42
```

Normal browser controls expose:

```text
V0 baseline:
  epochs
  batch size

V1 adaptation:
  epochs
  batch size
```

Thus V0 epoch count is configurable before V0 is established.

After any model version exists in the dataset registry, the backend no longer applies incoming changes to:

```text
dataset profile
model family
pretrained checkpoint
baseline split fractions/seed
baseline-training epochs/batch/device/image-size/workers/seed
```

Human Loop and future V1 adaptation configuration remains changeable.

This prevents a teammate-facing settings screen from silently rewriting the historical definition of V0.

---

## 10. Hardware detection and auto-managed fields

The backend lazily probes PyTorch hardware so lightweight tests do not require the ML stack.

Available device choices may include:

```text
CPU (<logical core count>)
GPU 0: <name> (<VRAM> GB)
GPU 1: ...
Apple GPU (MPS)
```

If CUDA is available, GPU 0 is recommended by default. If Apple MPS is available and CUDA is not, MPS is recommended. Otherwise CPU is recommended.

Normal users do not edit `image_size` or `workers` directly.

Current automatic image-size policy:

```text
CPU:             640
CUDA < 4 GB:     512
CUDA 4-<12 GB:   640
CUDA >= 12 GB:   768
MPS:             640
```

Worker policy:

```text
Windows: 0
other platforms: up to 4, based on logical CPU count
```

These values remain persisted with the training run for reproducibility even though they are hidden from ordinary UI controls.

---

## 11. Human Loop configuration

Normal scientific target:

```text
enabled: true
threshold: 50
minimum_corrected: 1
eligible outcomes:
  accepted
  corrected
  redrawn
manual promotion: true
```

Rejected records remain auditable but are not normally supervised adaptation examples.

Integration-only threshold used earlier:

```text
threshold: 5
```

The threshold-5 records/batch/candidate are engineering evidence only and must not contaminate the scientific feedback batch.

---

## 12. Dataset profiles

### EdmCrack600

Profile:

```text
edmcrack600
```

Verified source:

```text
images:             600
masks:              600
paired:             600
image dimensions:   1920 x 1080
mask dimensions:    1920 x 1080
image format:       PNG
mask format:        PNG
background:         RGB [0,0,0]
foreground:         RGB [255,255,255]
```

Pinned authoritative split:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
```

### Generic paired binary masks

Profile:

```text
generic-binary-masks
```

Turnkey contract:

```text
<dataset>/images/<stem>.png|jpg|jpeg
<dataset>/masks/<same-stem>.png
single foreground class
binary RGB masks
black background / white foreground
```

COCO/VOC/multiclass/instance-mask/arbitrary layouts require a dedicated tested dataset adapter; they are not unlocked by editing YAML alone.

---

## 13. Frozen EdmCrack600 identities

Inventory digest:

```text
10d8cade50c2c767725f3038a627854a1b2c63ad17dff664af213aa74144ab1b
```

Split source digest:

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

Protected test is reporting-only.

---

## 14. Dataset preparation

Normal action:

```text
Guided Step 2 → Prepare Dataset
```

Recovery CLI:

```powershell
.\.venv\Scripts\python.exe -m miirag prepare
```

Operation sequence:

```text
validate profile/config
  ↓
audit dataset
  ↓
freeze/reuse baseline split
  ↓
inspect mask semantics
  ↓
prepare/reuse YOLO segmentation view
```

Expected artifacts for an unpinned compatible dataset:

```text
<dataset>/output/miirag/
  dataset_audit.json
  baseline_split.json
  mask_semantics.json
  human_loop_config.json
  v0_yolo_seg/
    data.yaml
    preparation_report.json
```

EdmCrack600 reuses the committed pinned split rather than creating another split.

Verified original EdmCrack600 YOLO view:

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

## 15. EdmCrack600 V0 baseline - verified

Version:

```text
edmcrack600-yolo11n-seg-v0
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

Original CPU duration:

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

The test metrics are formal baseline reporting, not candidate-selection data.

---

## 16. Train-only feedback guard

The guard admits feedback only from the frozen baseline training role.

It blocks:

```text
validation IDs
test IDs
unknown IDs
```

centrally in `HumanLoopService.append_feedback`, and proposal capture is skipped for ineligible images.

Verified VM test:

```text
4 tests
OK
```

Verified live capability:

```text
feedback_train_split_guard: true
feedback_split_source_digest:
10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57
```

Recovery verification:

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/miirag/capabilities" | ConvertTo-Json -Depth 6
```

---

## 17. Integration Human Loop evidence

Recorded outcomes:

```text
582.png  accepted
581.png  redrawn
99.png   redrawn
98.png   rejected
484.png  accepted
481.png  accepted
495.png  corrected
```

First frozen batch:

```text
edmcrack600-v0-integration-test-001
```

Membership:

```text
582 accepted
581 redrawn
99  redrawn
484 accepted
481 accepted
```

`98 rejected` was excluded automatically. `495 corrected` remained outside that first frozen integration batch and must not flow into the real scientific batch.

Feedback split:

```text
train 4
validation 1
seed 42
source digest:
4349e16347082cbd804c53fa92d125a978f228c3e3f979bad6c88282144ad75f
```

---

## 18. Integration V1 - verified, not scientific evidence

Candidate:

```text
edmcrack600-yolo11n-seg-v1-integration-001
```

Training:

```text
parent: exact active V0 checkpoint
feedback train: 4
feedback validation: 1
epochs: 3
imgsz: 640
batch: 2
device: cpu
seed: 42
```

90-image validation comparison:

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

Interpretation: effectively neutral. This proves the engineering loop, not scientific improvement.

---

## 19. Promotion/live-load/rollback lifecycle - verified

Temporary integration-only gate:

```text
metric: mean_iou
direction: maximize
minimum_improvement: 0.0
required: true
```

Values:

```text
V0: 0.3355817737088051
V1: 0.33607203637573263
delta: +0.0004902626669275323
passed: true
```

V1 was promoted and the runtime was verified:

```text
loaded: true
loading: false
model: YOLO11 Segmentation (n)
error_code: null
custom_path: exact V1 best.pt
```

Rollback restored V0 registry state:

```text
V0 active
V1 superseded
history contains promote + rollback
```

V0 was then explicitly reloaded and verified:

```text
loaded: true
loading: false
error_code: null
custom_path: exact original V0 best.pt
```

Final integration state remains V0 active/live.

### 19.1 Registry persistence versus process-local runtime

The model registry persists below the dataset workspace, but the AI runner lives only in backend process memory. Therefore a backend restart can produce this legitimate intermediate state:

```text
registry: V0 active
runtime:  no AI runner loaded
```

Before the automatic restore fix, returning to the Annotator after such a restart could produce `AI Model not loaded` when Detect was pressed even though MIIRAG correctly showed V0 as active.

Current browser behavior:

```text
open /annotate
  ↓
read active MIIRAG registry entry
  ↓
read /api/ai/status + /api/ai/config
  ↓
if exact active checkpoint is already loaded → no-op
  ↓ otherwise
POST /api/miirag/models/active/load
  ↓
wait for asynchronous loader
  ↓
require loaded=true AND loading=false
  ↓
require /api/ai/config custom_path == exact active checkpoint
  ↓
Annotator reports active model ready
```

The check deliberately does not treat `loaded: true, loading: true` as final success because the previous runner can remain available while a replacement checkpoint is still loading.

Verified frontend commits:

```text
a5847bb  restore/verify exact active checkpoint helper
ec3ddcb  invoke automatic restore when Annotator opens
99ddf0e  extend MIIRAG CI coverage to Annotator + Setup integration pages
```

CI Run 78 verified the resulting integrated frontend build. The later runbook documentation update was verified by Run 79.

---

## 20. Background jobs

Endpoints:

```text
GET  /api/miirag/jobs
GET  /api/miirag/jobs/{job_id}
POST /api/miirag/jobs/prepare
POST /api/miirag/jobs/train-v0
POST /api/miirag/jobs/create-candidate
POST /api/miirag/jobs/evaluate-candidate
```

Only one long-running MIIRAG job may reserve the process-local job slot at once.

Keep the backend process alive until a job finishes. Scientific/model artifacts themselves are persisted to the dataset workspace.

---

## 21. Candidate experiment snapshot

When the real feedback threshold is ready, Create V1 Candidate saves an immutable experiment snapshot with the frozen feedback batch.

The later candidate evaluation reads promotion rules from that snapshot rather than the current editable settings.

This prevents changing evaluation criteria after seeing candidate results.

---

## 22. Installation / dependencies

Python policy:

```text
>=3.12,<3.13
```

Recommended fresh installation:

```powershell
uv sync --python 3.12
```

Frontend:

```powershell
cd gui\web\frontend
npm ci
cd ..\..\..
```

New configuration dependency:

```text
PyYAML>=6.0.2,<7
```

It is present in:

```text
pyproject.toml
requirements.txt
gui/web/backend/requirements.txt
```

So fresh supported setup paths install it automatically.

For the older already-created replacement-VM venv only:

```powershell
.\.venv\Scripts\python.exe -m pip install "PyYAML>=6.0.2,<7"
```

Verified replacement VM stack used for the integration experiment:

```text
Python 3.12.10
Torch 2.8.0+cpu
Torchvision 0.23.0+cpu
Torchaudio 2.8.0+cpu
CUDA False
Ultralytics 8.4.116
NumPy 2.5.1
Pillow 11.3.0
OpenCV 4.14.0.94
SciPy 1.18.0
FastAPI 0.141.1
Uvicorn 0.52.1
Node 24.19.0
npm 11.17.0
Vite 5.4.21
```

---

## 23. Start / diagnose

Preferred teammate start:

```powershell
.\.venv\Scripts\python.exe -m miirag start
```

Diagnostics:

```powershell
.\.venv\Scripts\python.exe -m miirag doctor
.\.venv\Scripts\python.exe -m miirag show
```

Manual backend recovery:

```powershell
.\.venv\Scripts\python.exe gui\web\backend\main.py
```

Manual frontend recovery:

```powershell
cd gui\web\frontend
npm run dev
```

After a backend restart, reload the dataset through Setup if the backend session was reset. When the loaded dataset has a registered active MIIRAG model, entering Annotator now restores that active checkpoint automatically. A manual active-load command should only be needed for diagnostics/recovery.

Do not use `npm audit fix --force` during the experiment.

---

## 24. Registry and runtime recovery commands

Registry status:

```powershell
$p="C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600\output\miirag\models\model_registry.json"; $j=Get-Content $p -Raw | ConvertFrom-Json; $j.versions | Select-Object version_id,status,parent_version | Format-Table -AutoSize
```

Active resolver:

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/miirag/models/active/inference" | ConvertTo-Json -Depth 8
```

Load exact registered active checkpoint:

```powershell
$body=@{model_family="yolo-segmentation"} | ConvertTo-Json; Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:7878/api/miirag/models/active/load" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 8
```

Runtime verification:

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/ai/status" | ConvertTo-Json -Depth 8
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/ai/config" | ConvertTo-Json -Depth 8
```

Expected successful runner state:

```text
loaded: true
loading: false
error_code: null
```

Also verify `custom_path` is the exact checkpoint path of the currently active MIIRAG registry entry; `loaded: true` alone is insufficient for runtime attribution.

---

## 25. Legacy scripts - recovery/debug only

The repository still contains `scripts/miirag_*.py` programs for reproducibility, tests and troubleshooting.

Examples include dataset audit, mask inspection, YOLO preparation, V0 training, feedback materialization, candidate training and fixed-validation comparison.

They should not be the normal teammate interface. If a supported normal experiment change requires constructing one of those commands, improve the configuration/UI layer instead.

---

## 26. CI milestones

Selected verified milestones:

```text
Run 45  4599ec0  feedback dataset materialization              PASS
Run 46  f90947a  feedback dataset CLI import fix               PASS
Run 48  2200855  controlled V1 candidate training              PASS
Run 49  9991617  frozen V0-vs-V1 validation comparison         PASS
Run 51  943f8c1  90-image integration comparison docs          PASS
Run 54  7a4984b  train-only Human Loop feedback guard          PASS
Run 55  daab1a7  guard/runbook docs                            PASS
Run 67  4096f7c  background-job + frontend foundation          PASS
Run 68  7dfa8e5  teammate quick-start/config workflow          PASS
Run 73  41c027f  guided MIIRAG page build                      PASS
Run 74  6c5081a  preserve established V0 configuration         PASS
Run 77  a5847bb  exact active-model runtime restore helper      PASS
Run 78  99ddf0e  annotator restore + expanded CI coverage       PASS
Run 79  40f11a9  automatic active-model restore docs            PASS
```

Never claim a newer commit is green until its workflow result is checked.

---

## 27. Current scientific stop point / next work

Engineering/usability state:

```text
V0 active + live verified
integration V1 superseded
train-only guard active
browser teammate workflow implemented
automatic exact-active runtime restore implemented
canonical repository: NTinkicht/crack-to-label_Team3
real scientific collection not yet started
```

Next sequence when the capstone experiment resumes:

1. Isolate the remaining `495.png / corrected` threshold-5 integration-only feedback so it cannot enter the scientific batch.
2. Restore Human Loop threshold to 50.
3. Confirm V0 remains active/live and train-only guard remains active.
4. Collect 50-100 genuine high-quality reviews from the frozen 420-image training split.
5. Let the guided UI expose Create V1 Candidate when the threshold is ready.
6. Freeze the real batch/config snapshot and train scientific V1 from exact active V0.
7. Evaluate V0 vs V1 on the unchanged 90-image validation split using pre-agreed frozen rules.
8. Promote only if justified.
9. Freeze all choices.
10. Run the protected 90-image test evaluation only for final reporting.
11. Analyze IoU/Dice plus acceptance/correction/redraw/rejection and annotation effort/time.
12. Use those results for the final capstone conclusions/report.

---

## 28. Team rule

> **Experiment parameters are configuration, not source-code changes.**

If a normal supported workflow requires editing Python or hand-building REST commands, treat that as a MIIRAG usability bug. Keep the scripts as the reproducibility/recovery layer, not the teammate interface.
