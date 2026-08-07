# MIIRAG reproducible rebuild and recovery runbook

**Status:** Living document - update this file whenever a MIIRAG milestone changes a command, dependency, frozen artifact, evaluation policy, model lifecycle rule, application-integration step, or recovery procedure.

**Last verified milestone:** Crack-to-Label backend + Vite frontend are running on the original CPU VM, EdmCrack600 is loaded, and the MIIRAG active-model resolver has verified the exact registered V0 checkpoint that will be loaded for inference.

**Purpose:** This is the step-by-step source of truth for rebuilding the MIIRAG work completed on the `miirag-human-loop` branch. It records the intended workflow, authoritative artifacts, real commands, observed runtime versions, and recovery steps from the first successful V0 experiment so the work can be repeated without reconstructing it from chat history.

---

## 1. What MIIRAG is implementing

MIIRAG extends the existing Crack-to-Label application with a local human-in-the-loop learning cycle. It does **not** replace the application, and it does not require an LLM/VLM or a new annotation UI.

The agreed MVP architecture is:

1. keep all existing Crack-to-Label models available for inference;
2. register training support only for model families with an explicit MIIRAG training adapter;
3. use standard Ultralytics YOLO segmentation as the first trainable family;
4. train a reproducible baseline V0;
5. run V0 in the normal Crack-to-Label annotation workflow;
6. preserve the initial AI proposal and the final human-validated annotation;
7. accumulate Accepted / Corrected / Rejected / Redrawn outcomes locally;
8. freeze a feedback batch only after the configured threshold is reached;
9. fine-tune from the active checkpoint to create candidate V1;
10. evaluate V1 against V0;
11. promote V1 only after a passing evaluation gate; otherwise keep V0;
12. retain previous checkpoints for rollback.

Important architectural decisions:

- work remains on `miirag-human-loop` until it is ready to merge;
- the backend is the source of truth;
- the Human Loop is optional and dataset-scoped;
- model/data artifacts remain local rather than being sent to a cloud service;
- no training occurs after every click;
- advanced preference learning, reward models, bandits, RL, LLMs and VLMs are outside the MVP;
- the first meaningful adaptation demonstration should be possible from a relatively small high-quality feedback set, initially targeting roughly 50-100 validated annotation sessions;
- the untouched test set is reporting-only and must never influence training or tuning.

---

## 2. Repository and branch setup

Repository:

```text
NTinkicht/crack-to-label_NTT
```

Development branch:

```text
miirag-human-loop
```

On a clean machine:

```cmd
git clone https://github.com/NTinkicht/crack-to-label_NTT.git
cd crack-to-label_NTT
git checkout miirag-human-loop
git pull
```

Original VM repository location:

```text
C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT
```

Do not run the real experiment from `main` unless the MIIRAG branch has already been merged.

---

## 3. Dataset used by the executable V0 baseline

Proposal-stage planning considered multiple road-damage datasets. The **actual frozen V0 experiment implemented in this branch uses EdmCrack600**.

Original local dataset location:

```text
C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600
```

Expected source layout:

```text
<dataset>/
├── images/
│   ├── 1.png
│   ├── 2.png
│   └── ...
└── annotations/
    ├── 1.png
    ├── 2.png
    └── ...
```

The repository was updated so `annotations/` is accepted as a mask directory without renaming the source dataset.

Verified local dataset facts:

- 600 source images;
- 600 matching masks;
- all source images at 1920 x 1080;
- all masks at 1920 x 1080;
- PNG images and PNG masks;
- RGB masks with exactly black background `[0,0,0]` and white crack foreground `[255,255,255]`.

The dataset itself is **not committed to Git**. Keep licensing/redistribution restrictions in mind when copying or publishing it.

### Frozen identity values

```text
Dataset inventory digest:
10d8cade50c2c767725f3038a627854a1b2c63ad17dff664af213aa74144ab1b

Frozen split source digest:
10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57

Verified mask-semantics digest:
a3c3dd3600896676247c8220f316e0838f256d53256239e2d689dd4fa9ed0f24
```

If these values change unexpectedly, stop and investigate before training.

---

## 4. Python, ML, backend and frontend environment

### 4.1 Project-supported Python

The repository declares:

```text
Python >=3.12,<3.13
```

For a clean rebuild, **Python 3.12 is preferred** because that is also what MIIRAG CI uses.

The first successful V0 training/evaluation run on the provided VM happened to use:

```text
Python:      3.13.3
PyTorch:     2.8.0+cpu
Ultralytics: 8.4.116
NumPy:       2.5.1
Platform:    Windows 10 (10.0.19045)
Device:      CPU
```

That historical Python 3.13 run proves the executed MIIRAG scripts worked in that environment, but it does **not** change the repository's declared Python 3.12 target.

Check the interpreter actually being used:

```cmd
python --version
python -m pip --version
```

### 4.2 Determine whether NVIDIA CUDA is available

First try:

```cmd
nvidia-smi
```

If unavailable, inspect Windows adapters:

```cmd
powershell -Command "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"
```

The original VM exposed only:

```text
Microsoft Hyper-V Video
Microsoft Remote Display Adapter
```

Therefore the original V0 was treated as CPU-only.

### 4.3 CPU PyTorch and Ultralytics installation used successfully

```cmd
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install "ultralytics>=8.2.0"
```

Dataset utilities also require Pillow, NumPy and OpenCV. If they are missing:

```cmd
python -m pip install "Pillow>=10,<12" "numpy>=1.24.4" "opencv-python>=4.10,<5"
```

The newer OpenCV range is intentional for modern Python environments. The older project pin can be problematic on newer Python versions.

Verify the ML runtime:

```cmd
python -c "import torch; import ultralytics; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Ultralytics:', ultralytics.__version__)"
```

The original CPU VM reported:

```text
Torch: 2.8.0+cpu
CUDA: False
Ultralytics: 8.4.116
```

### 4.4 CUDA PyTorch alternative

Only if Windows actually exposes a compatible NVIDIA GPU/driver:

```cmd
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```

Do not install CUDA wheels merely because a GPU is expected. Confirm the GPU first.

### 4.5 Web-backend dependencies required on the original CPU VM

The training scripts can work even when the FastAPI web application dependencies are not installed. The first backend start failed with:

```text
ModuleNotFoundError: No module named 'fastapi'
```

Install the minimal web-server layer separately so the already-working CPU PyTorch/Ultralytics setup is not unnecessarily replaced:

```cmd
python -m pip install "fastapi>=0.110,<1" "uvicorn[standard]>=0.27" "python-multipart>=0.0.9" "aiofiles>=23.2.1"
```

Verify:

```cmd
python -c "import fastapi, uvicorn, aiofiles; print('FastAPI:', fastapi.__version__); print('Uvicorn:', uvicorn.__version__); print('Backend dependencies OK')"
```

Verified on the original VM:

```text
FastAPI: 0.141.1
Uvicorn: 0.52.1
Backend dependencies OK
```

The next backend start exposed another missing runtime dependency:

```text
ModuleNotFoundError: No module named 'scipy'
```

Install SciPy separately:

```cmd
python -m pip install "scipy>=1.12,<2"
```

Verify the exact SciPy functionality used by Crack-to-Label:

```cmd
python -c "import scipy; from scipy.ndimage import label, find_objects; print('SciPy:', scipy.__version__); print('SciPy ndimage OK')"
```

After these installations, the backend started successfully and reached:

```text
Uvicorn running on http://127.0.0.1:7878
Application startup complete.
```

### 4.6 Why the original Python 3.13 VM did not use `pip install .`

On the historical VM, avoid blindly running:

```cmd
pip install .
```

because:

- the repository currently declares Python `<3.13`, while that VM happened to be running Python 3.13.3;
- the full dependency graph can replace the already-working CPU PyTorch/Ultralytics environment;
- the project dependency set includes platform/model packages that are not necessary for this specific CPU MIIRAG path.

For a **new supported Python 3.12 environment**, installing the project normally may be appropriate after validating the machine and dependency plan. The incremental installation above documents the exact recovery procedure used on the historical CPU VM.

### 4.7 Frontend runtime verified on the original VM

Verified runtime:

```text
Node.js:  v24.19.0
npm:      11.17.0
Vite:     5.4.21
```

The repository contains `gui/web/frontend/package-lock.json`, so use `npm ci` rather than an unconstrained fresh install:

```cmd
cd C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT\gui\web\frontend
npm ci
npm run dev
```

The successful run reported:

```text
VITE v5.4.21 ready
Local: http://localhost:5173/
```

The historical `npm ci` also reported:

```text
241 packages added
9 vulnerabilities (1 low, 3 moderate, 5 high)
install-script warnings for electron@33.4.11 and esbuild@0.21.5
```

These warnings did **not** block the Vite development server used for the MIIRAG runtime test.

Do **not** run this during the experiment merely to silence the audit output:

```cmd
npm audit fix --force
```

That command can introduce breaking dependency changes and destroy the reproducibility of the locked frontend environment. Dependency-security remediation should be handled separately and tested deliberately.

---

## 5. Protect a long Windows/VM training run

### 5.1 Prevent Windows sleep

Create `StayAwake.ps1` inside the VM:

```powershell
Add-Type @"
using System;
using System.Runtime.InteropServices;

public static class PowerManager
{
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint SetThreadExecutionState(uint esFlags);

    private const uint ES_CONTINUOUS       = 0x80000000;
    private const uint ES_SYSTEM_REQUIRED  = 0x00000001;
    private const uint ES_DISPLAY_REQUIRED = 0x00000002;

    public static bool KeepAwake()
    {
        return SetThreadExecutionState(
            ES_CONTINUOUS |
            ES_SYSTEM_REQUIRED |
            ES_DISPLAY_REQUIRED
        ) != 0;
    }

    public static void Restore()
    {
        SetThreadExecutionState(ES_CONTINUOUS);
    }
}
"@

Write-Host "MIIRAG - VM Keep Awake"

if (-not [PowerManager]::KeepAwake()) {
    Write-Host "Windows did not accept the keep-awake request."
    exit 1
}

Write-Host "Keep-awake mode successfully activated."
Write-Host "Keep this window open. Press CTRL+C after training."

try {
    while ($true) {
        Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] VM kept awake..."
        Start-Sleep -Seconds 60
    }
}
finally {
    [PowerManager]::Restore()
    Write-Host "Normal Windows power behaviour restored."
}
```

Run it **inside the VM**, not on the physical host computer:

```cmd
powershell -ExecutionPolicy Bypass -File C:\path\to\StayAwake.ps1
```

This prevents Windows inactivity sleep. It cannot override a cloud/hypervisor policy that forcibly deallocates a VM.

### 5.2 Disable Command Prompt QuickEdit during long training

The first CPU training run appeared to freeze intermittently. The cause was Windows Command Prompt entering QuickEdit/selection mode after mouse clicks, which pauses the process until selection is cancelled.

Before a long run:

1. right-click the CMD title bar;
2. open **Properties**;
3. under **Options**, disable **QuickEdit Mode**;
4. press **OK**.

If selection mode happens during a run, press **Esc** to resume without restarting training.

---

## 6. Dataset audit - never skip this on a new copy

From the repository root, define the dataset path if convenient:

```cmd
set "DATASET=C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600"
```

Run the strongest audit:

```cmd
python scripts/miirag_audit_dataset.py "%DATASET%" --verify-files --strict
```

The audit is read-only. It does not rename or modify source files.

Expected results for the verified dataset:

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

Expected report:

```text
<dataset>\output\miirag\dataset_audit.json
```

Expected inventory digest:

```text
10d8cade50c2c767725f3038a627854a1b2c63ad17dff664af213aa74144ab1b
```

Do not proceed if `ready_for_split` is false.

---

## 7. Verify mask semantics

Run:

```cmd
python scripts/miirag_inspect_mask_semantics.py "%DATASET%"
```

Expected report:

```text
<dataset>\output\miirag\mask_semantics.json
```

Verified first-run facts:

```text
Masks:                600
Unreadable:             0
High-color masks:       0
Ready for conversion: True
Mode:                 RGB for all 600 masks
Unique colors:        exactly 2 for all 600 masks
Background:           [0,0,0]
Foreground:           [255,255,255]
```

Foreground coverage was very sparse, as expected for thin cracks:

```text
minimum: ~0.000823
median:  ~0.005505
mean:    ~0.007440
maximum: ~0.050515
```

Verified semantics digest:

```text
a3c3dd3600896676247c8220f316e0838f256d53256239e2d689dd4fa9ed0f24
```

---

## 8. Frozen baseline split

Authoritative manifest:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
```

Configuration:

```text
seed:        42
training:   420 images (70%)
validation:  90 images (15%)
test:        90 images (15%)
```

Frozen split source digest:

```text
10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57
```

### Normal rebuild rule

**Reuse the committed split manifest. Do not make a new split merely because the experiment is being rerun.**

If the split itself must be reconstructed for verification, write to a temporary/new path:

```cmd
python scripts/miirag_freeze_baseline_split.py "%DATASET%\output\miirag\dataset_audit.json" "%DATASET%\output\miirag\reconstructed_split.json" --train 0.70 --validation 0.15 --test 0.15 --seed 42
```

Verify membership and digest against the committed manifest before using it.

### Untouched-test rule

The 90 test images must not be used for:

- V0/V1 training;
- hyperparameter selection;
- confidence-threshold tuning;
- mask-threshold tuning;
- image-size tuning;
- feedback collection;
- early stopping decisions;
- model-selection decisions.

They are reporting-only.

---

## 9. Convert the frozen masks to the YOLO segmentation view

Run:

```cmd
python scripts/miirag_prepare_yolo_v0_dataset.py "%DATASET%" --overwrite
```

Prepared view:

```text
<dataset>\output\miirag\v0_yolo_seg\
├── images\train
├── images\val
├── images\test
├── labels\train
├── labels\val
├── labels\test
├── data.yaml
└── preparation_report.json
```

The source images are hard-linked where possible rather than duplicated.

Verified preparation results:

```text
train images:       420
validation images:   90
test images:         90
class:                0 = crack
hardlinks:          600
copies:               0
segments:          1631
dropped contours:    16
mean polygon IoU: 0.994647
min polygon IoU:  0.566231
```

Role-specific QA:

```text
Training:   1145 segments, 9 dropped, mean IoU 0.994095, min 0.566231
Validation:  234 segments, 3 dropped, mean IoU 0.994879, min 0.890796
Test:        252 segments, 4 dropped, mean IoU 0.996990, min 0.849121
```

The 16 dropped tiny contours are a known representation limitation. They did not block V0 because overall reconstruction quality was high and the lowest reconstruction IoU occurred in training rather than the protected validation/test roles.

---

## 10. Run a disposable training smoke test first

Before spending hours on a real baseline, verify the chain with one small CPU epoch.

Use a **separate registry** so the smoke model can never become the authoritative V0:

```cmd
python scripts/miirag_train_v0.py "%DATASET%" --epochs 1 --device cpu --imgsz 320 --batch 2 --version edmcrack600-yolo11n-seg-v0-smoke --registry-dir "%DATASET%\output\miirag\smoke_models"
```

The smoke test validates:

```text
prepared data
  -> training
  -> best.pt
  -> validation
  -> untouched-test reporting
  -> baseline report
  -> isolated registry write
```

Do **not** judge model quality from the smoke experiment.

Smoke registry:

```text
<dataset>\output\miirag\smoke_models\
```

---

## 11. Train the real V0 baseline

Authoritative configuration:

```text
version:             edmcrack600-yolo11n-seg-v0
starting checkpoint: yolo11n-seg.pt
epochs:              50
image size:           640
batch:                  2
device:               cpu
seed:                  42
workers:                0
```

Run:

```cmd
python scripts/miirag_train_v0.py "%DATASET%" --epochs 50 --device cpu --imgsz 640 --batch 2 --version edmcrack600-yolo11n-seg-v0
```

On the original CPU VM, the 50 epochs took about **5.5 hours**. Keep the StayAwake window running and disable QuickEdit first.

Successful output artifacts:

```text
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\weights\best.pt
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\miirag_baseline_report.json
<dataset>\output\miirag\models\model_registry.json
```

The baseline is registered **ACTIVE only after** training, best-checkpoint discovery, validation, untouched-test evaluation and report writing all succeed.

If the command is accidentally run again after V0 is active, this type of failure is expected and desirable:

```text
Model family 'yolo-segmentation' already has an active version;
a baseline run must not overwrite it.
```

### Authoritative V0 Ultralytics metrics

Validation:

```text
mask precision:   0.425087
mask recall:      0.260684
mask mAP@0.50:    0.189053
mask mAP@0.50:95: 0.052134
box mAP@0.50:     0.233527
```

Untouched test - reporting only:

```text
mask precision:   0.310216
mask recall:      0.166667
mask mAP@0.50:    0.113425
mask mAP@0.50:95: 0.027415
box mAP@0.50:     0.163354
```

---

## 12. Run project-native raster IoU/Dice evaluation

Ultralytics mAP is not enough for the project proposal, so V0 is also evaluated directly against the original binary masks.

Run with the frozen prediction policy:

```cmd
python scripts/miirag_evaluate_v0_masks.py "%DATASET%"
```

Fixed policy:

```text
confidence threshold:   0.25
mask threshold:         0.50
image size:             640
retina masks:           true
device in original run: cpu
```

Do not change these values after seeing test results.

Output:

```text
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\miirag_mask_metrics.json
```

### Authoritative V0 raster metrics

Validation - 90 images:

```text
Mean IoU:          0.335582
Global IoU:        0.397983
Mean Dice:         0.475091
Global Dice:       0.569368
Mean precision:    0.491651
Mean recall:       0.504065
Zero predictions:  9
```

Untouched test - 90 images, reporting only:

```text
Mean IoU:          0.299309
Global IoU:        0.361973
Mean Dice:         0.428791
Global Dice:       0.531542
Mean precision:    0.445456
Mean recall:       0.443116
Zero predictions: 14
```

### V0 artifact hashes

```text
Baseline report SHA256:
4bea289916e42f357bf035a95afd1b81867b5d7e1817ee7e8d4e9ac5ff052da6

V0 best.pt SHA256:
e44ee0358f246c7c3b69c1e06ca53067b0d998f9ff4c1de1ec7dd8f72bb5f403
```

These hashes tie the evaluation report to the exact checkpoint and baseline record.

---

## 13. Start Crack-to-Label and load the active registered V0

The backend can load the dataset's active MIIRAG model through the application's normal AI runner without hard-coding the local checkpoint path in source code.

### 13.1 Safety guarantees

The bridge refuses to load when:

- no dataset is loaded;
- no active model exists for the requested family;
- the checkpoint is outside the current dataset's `output/miirag` workspace;
- the checkpoint file is missing;
- the checkpoint extension is not supported;
- model lineage cannot be mapped to a supported Crack-to-Label descriptor.

After loading, MIIRAG feedback attribution also checks that the checkpoint actually loaded by Crack-to-Label is the same checkpoint registered as active. Loading a generic pretrained YOLO model is **not** allowed to masquerade as V0.

### 13.2 Start the backend

Historical VM command:

```cmd
cd C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT
python gui/web/backend/main.py
```

Equivalent Uvicorn command:

```cmd
python -m uvicorn gui.web.backend.main:app --host 127.0.0.1 --port 7878
```

Successful startup was verified with:

```text
Starting Crack-to-Label web server on http://127.0.0.1:7878
Uvicorn running on http://127.0.0.1:7878
Application startup complete.
```

API documentation:

```text
http://127.0.0.1:7878/api/docs
```

### 13.3 `Frontend dist not found` is not a backend failure

When the React frontend has not been built, the backend reports:

```text
Frontend dist not found at '...\gui\web\frontend\dist' - API-only mode active.
```

This is informational. The backend/API is still healthy.

For development, run the frontend separately in a second terminal:

```cmd
cd C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT\gui\web\frontend
npm ci
npm run dev
```

Verified historical development URLs:

```text
Backend:  http://127.0.0.1:7878
Frontend: http://localhost:5173
```

If a single-backend-served frontend is desired instead of the Vite development server:

```cmd
cd gui\web\frontend
npm ci
npm run build
```

This creates `gui/web/frontend/dist`, which the backend can serve on its next start.

### 13.4 Load the dataset first

Use the normal Crack-to-Label dataset workflow and load the same dataset whose MIIRAG workspace contains the V0 registry.

Historical successful dataset load:

```text
C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600
```

Registry location:

```text
<loaded-dataset>\output\miirag\models\model_registry.json
```

Do not load a generic AI model manually before verifying the MIIRAG active-model resolution.

### 13.5 Inspect what MIIRAG will load

In PowerShell:

```powershell
Invoke-RestMethod -Method Get `
  -Uri "http://127.0.0.1:7878/api/miirag/models/active/inference" |
  ConvertTo-Json -Depth 6
```

The first real runtime inspection succeeded and returned:

```json
{
  "version_id": "edmcrack600-yolo11n-seg-v0",
  "model_family": "yolo-segmentation",
  "adapter_id": "ultralytics-yolo-segmentation",
  "checkpoint_path": "C:\\Users\\CISSTUDENT\\Downloads\\dataset-EdmCrack600-final\\dataset-EdmCrack600\\output\\miirag\\training\\edmcrack600-yolo11n-seg-v0\\weights\\best.pt",
  "parent_version": null,
  "category": "Instance Segmentation",
  "model": "YOLO11 Segmentation",
  "size": "n",
  "weights": "custom",
  "pretrained_lineage": "yolo11n-seg.pt"
}
```

This is the required safety checkpoint before loading. It confirms that Crack-to-Label intends to use the exact active V0 artifact rather than generic `yolo11n-seg.pt` weights.

### 13.6 Start loading the active checkpoint

Only after the inspection above matches the expected V0, run:

```powershell
$body = @{ model_family = "yolo-segmentation" } | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:7878/api/miirag/models/active/load" `
  -ContentType "application/json" `
  -Body $body |
  ConvertTo-Json -Depth 6
```

The endpoint delegates to the existing asynchronous Crack-to-Label model loader.

### 13.7 Poll loading status

```powershell
Invoke-RestMethod -Method Get `
  -Uri "http://127.0.0.1:7878/api/ai/status" |
  ConvertTo-Json -Depth 6
```

When `loaded` becomes true, inspect:

```powershell
Invoke-RestMethod -Method Get `
  -Uri "http://127.0.0.1:7878/api/ai/config" |
  ConvertTo-Json -Depth 6
```

Confirm that the configuration is custom YOLO11 segmentation and points to the active registered `best.pt`.

### 13.8 Runtime test before feedback collection

Before enabling the Human Loop, run at least one normal Crack-to-Label prediction on a road image and verify that:

- the model loads without falling back to pretrained weights;
- the predicted crack polygons appear in the normal annotation workflow;
- saving an annotation still works normally;
- the backend remains stable.

---

## 14. Human Loop feedback collection - next phase

**This phase has not yet been executed in the real workflow. Update this section as soon as the first real feedback batch is collected.**

Intended first configuration is approximately:

```json
{
  "enabled": true,
  "threshold": 50,
  "eligible_outcomes": ["accepted", "corrected", "redrawn"],
  "minimum_corrected": 1,
  "manual_promotion": true
}
```

`rejected` records are preserved for audit/possible future negative-learning experiments but are not supervised targets by default.

Configuration endpoint:

```text
PUT /api/miirag/config
```

Feedback status:

```text
GET /api/miirag/feedback/{model_version}/status
```

Do not freeze a batch before the threshold gate is satisfied.

---

## 15. V1 adaptation - planned workflow

**Commands for the real V1 dataset/training run are intentionally not frozen here yet. Add them only after the first real feedback batch has been collected and inspected.**

Implemented lifecycle:

```text
V0 active
  -> collect validated feedback
  -> threshold ready
  -> freeze feedback batch
  -> deterministic feedback train/validation split
  -> fine-tune from V0 + approved replay policy
  -> register V1 as CANDIDATE
  -> evaluate V1 vs active V0
  -> passing gate + manual approval
       -> promote V1
     otherwise
       -> keep V0 / reject candidate
  -> rollback available if needed
```

Never allow candidate training to overwrite the active checkpoint.

---

## 16. Files worth backing up

For a completed V0 experiment, preserve at least:

```text
<dataset>\output\miirag\dataset_audit.json
<dataset>\output\miirag\mask_semantics.json
<dataset>\output\miirag\v0_yolo_seg\preparation_report.json
<dataset>\output\miirag\v0_yolo_seg\data.yaml
<dataset>\output\miirag\models\model_registry.json
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\miirag_baseline_report.json
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\miirag_mask_metrics.json
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\weights\best.pt
```

Repository-frozen artifacts:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
docs/miirag/datasets/EDMCRACK600_VERIFIED_AUDIT.json
docs/miirag/datasets/EDMCRACK600_VERIFIED_MASK_SEMANTICS.json
```

Do not commit heavyweight `.pt` checkpoints unless repository policy explicitly changes to support them.

---

## 17. Common problems encountered and fixes

### `ModuleNotFoundError: No module named 'torch'`

Install the correct CPU or CUDA PyTorch wheel, then verify with `torch.cuda.is_available()`.

### `nvidia-smi` is not recognized

Do not assume CUDA. Inspect `Win32_VideoController`; if only virtual/remote adapters appear, use CPU PyTorch.

### `ModuleNotFoundError: No module named 'cv2'`

```cmd
python -m pip install "opencv-python>=4.10,<5"
```

### Missing Pillow / NumPy

```cmd
python -m pip install "Pillow>=10,<12" "numpy>=1.24.4"
```

### `ModuleNotFoundError: No module named 'fastapi'`

```cmd
python -m pip install "fastapi>=0.110,<1" "uvicorn[standard]>=0.27" "python-multipart>=0.0.9" "aiofiles>=23.2.1"
```

### `ModuleNotFoundError: No module named 'scipy'`

```cmd
python -m pip install "scipy>=1.12,<2"
```

Verify:

```cmd
python -c "from scipy.ndimage import label, find_objects; print('SciPy ndimage OK')"
```

### Backend says `Frontend dist not found ... API-only mode active`

This is **not an error**. Either run the Vite frontend separately with `npm ci` + `npm run dev`, or build the frontend with `npm run build` and restart the backend.

### `npm ci` reports audit vulnerabilities or install-script warnings

If `npm run dev` still starts correctly, do not mutate the dependency tree during the MIIRAG experiment just to silence the warnings. In particular, do not run `npm audit fix --force` without a separate tested dependency-maintenance change.

### Training appears frozen until Enter/Esc is pressed

Disable Windows CMD QuickEdit mode. The Python process can pause while console text is selected.

### V0 training command refuses to run because an active family already exists

Expected after successful registration. Do not overwrite V0. Use the candidate workflow for V1 or an isolated registry for smoke runs.

### Smoke run blocks the real baseline

A smoke run must use an isolated `--registry-dir`. Never register a disposable smoke version in the authoritative `<dataset>/output/miirag/models` registry.

### A generic YOLO model is loaded while V0 is active

MIIRAG must not attribute that model's predictions to V0. Checkpoint-identity gating prevents this contamination.

### Active registry points to a checkpoint on another disk/dataset

The active-model inference bridge rejects it. An active checkpoint must resolve inside the current loaded dataset's `output/miirag` workspace.

---

## 18. Development milestone map

| Commit | Short SHA | Milestone |
| ---: | --- | --- |
| 1 | `7eac8a1` | MIIRAG foundation and CI |
| 2 | `9d9500d` | feedback domain |
| 3 | `1985e94` | feedback store and batch freeze |
| 4 | `d90c880` | training adapters / YOLO segmentation |
| 5 | `574567b` | model lifecycle and rollback |
| 6 | `806343e` | dataset-scoped Human Loop service |
| 7 | `2b76bf5` | MIIRAG backend API |
| 8 | `400d815` | reproducible baseline split manifests |
| 9 | `7e25c16` | reproducible feedback split manifests |
| 10 | `924b495` | candidate evaluation gate |
| 11 | `13a31e6` | candidate training coordinator |
| 12 | `09b1706` | pending proposals and outcome inference |
| 13 | `78ee8d0` | backend prediction/save capture |
| 14 | `36065d2` | clean skip for disabled/unsupported models |
| 15 | `716e118` | evaluation-gated lifecycle API |
| 16 | `a94ef880` | implementation status documentation |
| 17 | `91c16f2` | EdmCrack600 `annotations/` mask-layout support |
| 18 | `a803c09` | local dataset audit report |
| 19 | `097f594` | verified EdmCrack600 baseline split |
| 20 | `0d599e5` | mask-semantics inspection |
| 21 | `acfc5c8` | frozen EdmCrack600 YOLO V0 view |
| 22 | `5c91534` | reproducible V0 baseline runner |
| 23 | `1570ce5` | isolated disposable smoke registry |
| 24 | `b1b8e99` | native V0 raster IoU/Dice evaluation |
| 25 | `ee560c1` | bind feedback attribution to the actual active checkpoint |
| 26 | `ea7be4b` | load active registered checkpoint through normal app inference |
| 27 | `1202387` | add living rebuild runbook and refresh status |
| 28 | `301a983` | restore direct backend development entry point after integration review |
| 29 | `faf00b5` | record backend runtime dependency recovery |
| 30 | `pending current commit` | record verified frontend runtime and V0 resolver output |

The branch history may later be rebased/merged; the functional milestone names are more important than relying forever on short SHAs. After a documentation commit is created, replace any `pending current commit` marker with its actual short SHA during the next maintenance pass.

---

## 19. Maintenance rule for this document

Whenever a new MIIRAG milestone is completed, update this runbook in the same development cycle if it changes any of the following:

- commands required to reproduce the experiment;
- dependency/runtime requirements;
- dataset identity or preprocessing;
- split membership or split policy;
- checkpoint/version identifiers;
- evaluation metrics or evaluation policy;
- Human Loop configuration/outcomes;
- feedback batch rules;
- V1 training or replay policy;
- promotion/rollback rules;
- application integration steps;
- troubleshooting/recovery procedures;
- artifact locations or hashes.

Do not rewrite historical V0 values when V1 arrives. Add versioned sections so the runbook remains an audit trail as well as a rebuild guide.
