# MIIRAG reproducible rebuild and recovery runbook

**Status:** Living document. Update this file whenever a MIIRAG milestone changes a command, dependency, frozen artifact, evaluation policy, model lifecycle rule, application-integration step, feedback procedure, or recovery procedure.

**Last verified milestone:** EdmCrack600 V0 is trained and evaluated, the exact registered V0 checkpoint loads successfully through the live Crack-to-Label backend, V0 inference renders correctly in the React annotator, Human Loop capture has been enabled with a clean zero-record start, and the first controlled `accepted` feedback record has completed successfully.

**Purpose:** This is the operational source of truth for rebuilding the MIIRAG work on the `miirag-human-loop` branch. It records the actual commands, frozen identities, runtime versions, artifacts, metrics, policies, troubleshooting steps, and verified application workflow so the experiment can be repeated without reconstructing it from chat history.

---

## 1. MIIRAG objective and agreed architecture

MIIRAG extends the existing Crack-to-Label application with a local human-in-the-loop learning cycle. It does not replace the application and does not require an LLM, VLM, cloud service, or new annotation UI.

The MVP lifecycle is:

1. keep the existing Crack-to-Label inference application;
2. support training only for explicitly registered MIIRAG model families;
3. use standard Ultralytics YOLO segmentation as the first trainable family;
4. train and evaluate a reproducible V0 baseline;
5. load the active registered V0 into the normal Crack-to-Label AI runner;
6. capture the model proposal before human review;
7. capture the final saved annotation after review;
8. infer `accepted`, `corrected`, `rejected`, or `redrawn`;
9. accumulate versioned feedback locally;
10. freeze a feedback batch only after the threshold gate is satisfied;
11. split feedback deterministically into training/validation roles;
12. fine-tune from the active checkpoint to create V1 candidate;
13. compare V1 with active V0 using fixed evaluation rules;
14. promote only after a passing evaluation and manual approval;
15. retain previous checkpoints for rollback.

Core rules:

- development stays on `miirag-human-loop` until merge-ready;
- backend state is authoritative;
- Human Loop is optional and dataset-scoped;
- no training after every click;
- model/data artifacts remain local;
- the protected 90-image baseline test set is reporting-only;
- do not tune confidence, mask threshold, image size, training settings, V1 settings, or promotion rules using protected-test results;
- do not commit heavyweight `.pt` files unless repository policy changes explicitly;
- feedback must be attributed to the checkpoint that actually produced the proposal.

---

## 2. Repository and branch

Repository:

```text
NTinkicht/crack-to-label_NTT
```

Development branch:

```text
miirag-human-loop
```

Clone/rebuild:

```cmd
git clone https://github.com/NTinkicht/crack-to-label_NTT.git
cd crack-to-label_NTT
git checkout miirag-human-loop
git pull
```

Historical VM repository path:

```text
C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT
```

Do not run the MIIRAG experiment from `main` unless the branch has already been merged.

---

## 3. Dataset used for the real V0 experiment

The executable baseline uses **EdmCrack600**.

Historical dataset path:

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

The MIIRAG branch accepts `annotations/` as the raster-mask directory without renaming the original dataset.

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

The dataset is not committed to Git. Respect its licensing/redistribution restrictions.

### Frozen identities

```text
Dataset inventory digest:
10d8cade50c2c767725f3038a627854a1b2c63ad17dff664af213aa74144ab1b

Frozen split source digest:
10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57

Verified mask-semantics digest:
a3c3dd3600896676247c8220f316e0838f256d53256239e2d689dd4fa9ed0f24
```

If these change unexpectedly, stop before training and investigate the dataset copy.

---

## 4. Environment setup

### 4.1 Preferred project environment

The repository declares:

```text
Python >=3.12,<3.13
```

Use Python 3.12 for a clean supported rebuild when possible.

The historical VM that produced the first real V0 used:

```text
Python:      3.13.3
PyTorch:     2.8.0+cpu
Torchvision: 0.23.0+cpu
Ultralytics: 8.4.116
NumPy:       2.5.1
OpenCV:      4.14.0.94
Pillow:      11.3.0
Device:      CPU
CPU:         Intel Xeon Platinum 8272CL @ 2.60 GHz
```

This proves the executed path worked on that VM; it does not change the repository's declared Python target.

Check the active interpreter:

```cmd
python --version
python -m pip --version
```

### 4.2 Check whether CUDA is actually available

```cmd
nvidia-smi
```

If unavailable:

```cmd
powershell -Command "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"
```

Historical VM result:

```text
Microsoft Hyper-V Video
Microsoft Remote Display Adapter
```

Therefore the real V0 was CPU-only.

### 4.3 CPU ML dependencies used successfully

```cmd
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install "ultralytics>=8.2.0"
python -m pip install "Pillow>=10,<12" "numpy>=1.24.4" "opencv-python>=4.10,<5"
```

Verify:

```cmd
python -c "import torch, ultralytics; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Ultralytics:', ultralytics.__version__)"
```

Historical result:

```text
Torch: 2.8.0+cpu
CUDA: False
Ultralytics: 8.4.116
```

### 4.4 CUDA alternative

Only when a compatible NVIDIA GPU/driver is genuinely visible:

```cmd
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```

Do not install CUDA wheels merely because a GPU was expected.

### 4.5 Backend dependencies discovered during the real app startup

The training environment did not initially contain the web application stack.

First failure:

```text
ModuleNotFoundError: No module named 'fastapi'
```

Install:

```cmd
python -m pip install "fastapi>=0.110,<1" "uvicorn[standard]>=0.27" "python-multipart>=0.0.9" "aiofiles>=23.2.1"
```

Verify:

```cmd
python -c "import fastapi, uvicorn, aiofiles; print('FastAPI:', fastapi.__version__); print('Uvicorn:', uvicorn.__version__); print('Backend dependencies OK')"
```

Verified historical versions:

```text
FastAPI: 0.141.1
Uvicorn: 0.52.1
Backend dependencies OK
```

Second failure:

```text
ModuleNotFoundError: No module named 'scipy'
```

Install:

```cmd
python -m pip install "scipy>=1.12,<2"
```

Verify the exact imported functionality:

```cmd
python -c "import scipy; from scipy.ndimage import label, find_objects; print('SciPy:', scipy.__version__); print('SciPy ndimage OK')"
```

### 4.6 Why `pip install .` was avoided on the historical VM

Do not blindly run this in the historical Python 3.13 VM:

```cmd
pip install .
```

Reasons:

- repository Python policy is `<3.13`;
- the already-working CPU Torch/Ultralytics stack could be replaced;
- the full application dependency graph contains packages unnecessary for the tested MIIRAG CPU path.

For a clean Python 3.12 environment, a normal project install may be appropriate after validating the dependency plan.

### 4.7 Frontend dependencies/runtime

Verified historical runtime:

```text
Node.js: v24.19.0
npm:     11.17.0
Vite:    5.4.21
```

Install exactly from the lockfile:

```cmd
cd C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT\gui\web\frontend
npm ci
npm run dev
```

Verified startup:

```text
VITE v5.4.21 ready
Local: http://localhost:5173/
```

Historical `npm ci` warnings:

```text
241 packages added
9 vulnerabilities (1 low, 3 moderate, 5 high)
install-script warnings for electron@33.4.11 and esbuild@0.21.5
```

These did not block the development server.

Do not run this during the experiment merely to silence the audit:

```cmd
npm audit fix --force
```

It can make breaking dependency changes and destroy reproducibility.

---

## 5. Protect long Windows/VM runs

### 5.1 Keep Windows awake

Use this PowerShell script inside the VM:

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

This prevents Windows inactivity sleep but cannot override a cloud/provider policy that forcibly deallocates the VM.

### 5.2 Disable CMD QuickEdit during long training

The real training run appeared frozen at times because Command Prompt entered text-selection/QuickEdit mode. Python resumes when selection is cancelled.

Before training:

1. right-click the CMD title bar;
2. choose **Properties**;
3. disable **QuickEdit Mode**;
4. press **OK**.

If it happens during training, press **Esc** rather than restarting the job.

---

## 6. Audit the dataset

From the repository root:

```cmd
set "DATASET=C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600"
python scripts/miirag_audit_dataset.py "%DATASET%" --verify-files --strict
```

The audit is read-only.

Expected result:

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

Report:

```text
<dataset>\output\miirag\dataset_audit.json
```

Expected inventory digest:

```text
10d8cade50c2c767725f3038a627854a1b2c63ad17dff664af213aa74144ab1b
```

Do not proceed when `ready_for_split` is false.

---

## 7. Verify mask semantics

```cmd
python scripts/miirag_inspect_mask_semantics.py "%DATASET%"
```

Report:

```text
<dataset>\output\miirag\mask_semantics.json
```

Verified result:

```text
Masks:                600
Unreadable:             0
High-color masks:       0
Ready for conversion: True
Mode:                 RGB for all masks
Unique colors:        exactly 2
Background:           [0,0,0]
Foreground:           [255,255,255]
```

Foreground coverage:

```text
minimum: ~0.000823
median:  ~0.005505
mean:    ~0.007440
maximum: ~0.050515
```

Semantics digest:

```text
a3c3dd3600896676247c8220f316e0838f256d53256239e2d689dd4fa9ed0f24
```

---

## 8. Use the frozen baseline split

Authoritative manifest:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
```

Configuration:

```text
seed:        42
training:   420 (70%)
validation:  90 (15%)
test:        90 (15%)
```

Source digest:

```text
10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57
```

### Rebuild rule

Reuse the committed manifest. Do not create a fresh random split during a rerun.

If reconstruction is needed for verification, use a temporary/new output:

```cmd
python scripts/miirag_freeze_baseline_split.py "%DATASET%\output\miirag\dataset_audit.json" "%DATASET%\output\miirag\reconstructed_split.json" --train 0.70 --validation 0.15 --test 0.15 --seed 42
```

Compare membership and digest with the committed manifest before using it.

### Protected-test rule

The 90 test images must never influence:

- training;
- fine-tuning;
- hyperparameters;
- confidence threshold;
- raster-mask threshold;
- image size;
- feedback collection;
- early stopping;
- candidate selection;
- V1 design.

The test role is formal reporting only.

The V0 formal test evaluation has already been run once. The set therefore is no longer literally unseen, but it remains protected from all tuning/decision-making.

---

## 9. Prepare the frozen YOLO segmentation view

```cmd
python scripts/miirag_prepare_yolo_v0_dataset.py "%DATASET%" --overwrite
```

Output:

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

Verified preparation:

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

Role QA:

```text
Training:   1145 segments, 9 dropped, mean IoU 0.994095, min 0.566231
Validation:  234 segments, 3 dropped, mean IoU 0.994879, min 0.890796
Test:        252 segments, 4 dropped, mean IoU 0.996990, min 0.849121
```

The dropped tiny contours are a known representation limitation and did not block V0.

---

## 10. Run a disposable smoke test

Before a long real run:

```cmd
python scripts/miirag_train_v0.py "%DATASET%" --epochs 1 --device cpu --imgsz 320 --batch 2 --version edmcrack600-yolo11n-seg-v0-smoke --registry-dir "%DATASET%\output\miirag\smoke_models"
```

The isolated smoke registry is essential. A disposable smoke model must never become the authoritative active baseline.

Smoke validates:

```text
prepared data
 -> train
 -> best.pt
 -> validation
 -> test reporting
 -> baseline report
 -> isolated registry
```

Do not interpret smoke metrics as quality results.

---

## 11. Train real V0

Frozen V0 configuration:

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

Historical duration was about 5.5 hours on CPU.

Authoritative outputs:

```text
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\weights\best.pt
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\miirag_baseline_report.json
<dataset>\output\miirag\models\model_registry.json
```

V0 becomes ACTIVE only after training, checkpoint discovery, validation, protected-test reporting, and report writing succeed.

If the same baseline command is accidentally run after V0 is active, this is expected protection:

```text
Model family 'yolo-segmentation' already has an active version;
a baseline run must not overwrite it.
```

### V0 Ultralytics metrics

Validation:

```text
mask precision:   0.425087
mask recall:      0.260684
mask mAP@0.50:    0.189053
mask mAP@0.50:95: 0.052134
box mAP@0.50:     0.233527
```

Protected test - reporting only:

```text
mask precision:   0.310216
mask recall:      0.166667
mask mAP@0.50:    0.113425
mask mAP@0.50:95: 0.027415
box mAP@0.50:     0.163354
```

Ultralytics mask precision/mAP are instance/detection metrics, not pixel-level semantic crack accuracy.

---

## 12. Compute project-native raster IoU/Dice

Run:

```cmd
python scripts/miirag_evaluate_v0_masks.py "%DATASET%"
```

Frozen V0 prediction policy:

```text
confidence threshold: 0.25
mask threshold:       0.50
image size:           640
retina_masks:         true
device:               cpu in historical run
```

Do not modify these using protected-test results.

Report:

```text
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\miirag_mask_metrics.json
```

### V0 raster metrics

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

Protected test - 90 images, reporting only:

```text
Mean IoU:          0.299309
Global IoU:        0.361973
Mean Dice:         0.428791
Global Dice:       0.531542
Mean precision:    0.445456
Mean recall:       0.443116
Zero predictions: 14
```

### V0 hashes

```text
Baseline report SHA256:
4bea289916e42f357bf035a95afd1b81867b5d7e1817ee7e8d4e9ac5ff052da6

V0 best.pt SHA256:
e44ee0358f246c7c3b69c1e06ca53067b0d998f9ff4c1de1ec7dd8f72bb5f403
```

These hashes bind the evaluation to the exact V0 checkpoint/report.

---

## 13. Start Crack-to-Label in development mode

### 13.1 Backend

From repository root:

```cmd
python gui/web/backend/main.py
```

Successful historical startup:

```text
Starting Crack-to-Label web server on http://127.0.0.1:7878
Uvicorn running on http://127.0.0.1:7878
Application startup complete.
```

API docs:

```text
http://127.0.0.1:7878/api/docs
```

If the backend reports:

```text
Frontend dist not found ... API-only mode active
```

this is informational, not an error.

### 13.2 Frontend

In a second terminal:

```cmd
cd C:\Users\CISSTUDENT\Desktop\MIIRAG\crack-to-label_NTT\gui\web\frontend
npm ci
npm run dev
```

Open:

```text
http://localhost:5173
```

Keep backend and frontend terminals open during the experiment.

### 13.3 Load EdmCrack600 normally

In the Setup screen load:

```text
C:\Users\CISSTUDENT\Downloads\dataset-EdmCrack600-final\dataset-EdmCrack600
```

The MIIRAG registry is dataset-scoped:

```text
<dataset>\output\miirag\models\model_registry.json
```

---

## 14. Resolve and load the exact active V0

Do not manually select generic pretrained weights for feedback collection.

### 14.1 Inspect the active checkpoint first

Single-line PowerShell is preferred on this VM because copied multiline backtick commands were observed to paste in the wrong order.

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/miirag/models/active/inference" | ConvertTo-Json -Depth 6
```

Verified response identified:

```text
version_id:          edmcrack600-yolo11n-seg-v0
model_family:        yolo-segmentation
adapter_id:          ultralytics-yolo-segmentation
model:               YOLO11 Segmentation
size:                n
weights:             custom
pretrained_lineage:  yolo11n-seg.pt
checkpoint_path:     ...\edmcrack600-yolo11n-seg-v0\weights\best.pt
```

The bridge refuses missing/unsupported/out-of-workspace checkpoints.

### 14.2 Load active V0

```powershell
$body = @{ model_family = "yolo-segmentation" } | ConvertTo-Json
```

Then:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:7878/api/miirag/models/active/load" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

Verified load response:

```text
success: true
message: Loading 'YOLO11 Segmentation' (n) in background...
```

### 14.3 Confirm loader state

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/ai/status" | ConvertTo-Json -Depth 6
```

Verified state:

```text
loaded:               true
loading:              false
model:                YOLO11 Segmentation (n)
prompt_family:        none
supports_prompt:      false
supports_box_prompt:  false
supports_text_prompt: false
supports_point_prompt:false
supports_mask_prompt: false
```

`Finalisingâ¦` observed in the console/status output is only a text-encoding display glitch.

### 14.4 Confirm live AI config

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/ai/config" | ConvertTo-Json -Depth 6
```

Verified fields:

```text
category:       Instance Segmentation
model:          YOLO11 Segmentation
provider:       Ultralytics
backend:        ultralytics
size:           n
weights:        custom
source_type:    external_local
custom_path:    ...\edmcrack600-yolo11n-seg-v0\weights\best.pt
```

Feedback attribution is allowed only when this loaded `custom_path` resolves to the same checkpoint registered as active.

---

## 15. First live V0 inference - verified

Before Human Loop activation, the first controlled runtime prediction used:

```text
images/582.png
```

This image is in the frozen **training** role, not validation/test.

Procedure:

1. navigate to `582.png`;
2. keep prompt empty;
3. click **Detect**;
4. do not save during the pre-feedback test.

Verified result:

```text
AI model shown in UI: YOLO11 Segmentation (n)
predicted boxes:      1
predicted polygons:   1
visible prediction:   follows the pavement crack
reported confidence:  approximately 38%
UI state:             responsive
annotation state:     unsaved
```

This proved the registered V0 can pass through the normal app inference/rendering path.

---

## 16. Human Loop configuration and first feedback - verified

### 16.1 Verify a clean starting point

Before enabling Human Loop:

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/miirag/config" | ConvertTo-Json -Depth 6
```

Verified initial config:

```json
{
  "enabled": false,
  "threshold": 50,
  "eligible_outcomes": ["accepted", "corrected", "redrawn"],
  "minimum_corrected": 1,
  "manual_promotion": true
}
```

Verify V0 feedback status:

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/miirag/feedback/edmcrack600-yolo11n-seg-v0/status" | ConvertTo-Json -Depth 6
```

Verified pre-enable state:

```text
total_records:     0
available_records: 0
eligible_records:  0
corrected_records: 0
threshold:         50
minimum_corrected: 1
enabled:           false
ready:             false
```

This proves the earlier runtime prediction did not contaminate the feedback pool while Human Loop was disabled.

### 16.2 Enable Human Loop

Use one-line PowerShell commands:

```powershell
$body = @{ enabled=$true; threshold=50; eligible_outcomes=@("accepted","corrected","redrawn"); minimum_corrected=1; manual_promotion=$true } | ConvertTo-Json
```

Then:

```powershell
Invoke-RestMethod -Method Put -Uri "http://127.0.0.1:7878/api/miirag/config" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

Expected/verified configuration:

```text
enabled:           true
threshold:         50
eligible_outcomes: accepted, corrected, redrawn
minimum_corrected: 1
manual_promotion:  true
```

### 16.3 Save requirement

Crack-to-Label requires at least one annotation export format for the transactional save path.

For segmentation Human Loop work, select:

```text
YOLO Seg
```

before Save.

### 16.4 First controlled `accepted` record

The verified sequence was:

1. remove/undo the unsaved pre-feedback prediction on `582.png`;
2. Human Loop enabled;
3. keep `582.png` selected;
4. leave prompt empty;
5. click **Detect** again;
6. do not modify the returned box/polygon;
7. select `YOLO Seg` export;
8. click **Save**.

The backend capture middleware observes the existing routes:

```text
POST /api/ai/predict
PUT  /api/images/{image_id}/annotations
```

No MIIRAG-specific frontend identifiers are required.

An unchanged saved proposal is inferred as:

```text
accepted
```

The first controlled feedback record completed successfully and the feedback status advanced exactly as designed:

```text
total_records:     1
available_records: 1
eligible_records:  1
corrected_records: 0
threshold:         50
minimum_corrected: 1
enabled:           true
ready:             false
```

`ready` must remain false until both conditions are true:

```text
eligible_records >= 50
corrected_records >= 1
```

### 16.5 Outcome meanings

```text
accepted  = saved proposal matches the AI proposal after pre-existing geometry is removed
corrected = saved geometry differs from proposal but still overlaps it sufficiently
rejected  = final annotation contains no proposal-related geometry
redrawn   = proposal was replaced with substantially different geometry
```

Default supervised eligibility is:

```text
accepted
corrected
redrawn
```

`rejected` remains stored for audit/future negative-learning work but is not a supervised positive target by default.

---

## 17. Controlled feedback validation before bulk collection

Do not immediately collect 50 records without first proving the remaining inference paths.

### 17.1 Corrected path - next required controlled test

Use a training-role image. `images/581.png` is confirmed in the frozen training split and is appropriate for the controlled corrected-path test.

Recommended sequence:

1. navigate to `581.png`;
2. click **Detect** with Human Loop enabled;
3. deliberately make a modest geometry correction while preserving overlap with the predicted crack;
4. save with `YOLO Seg` selected;
5. verify backend classification is `corrected`;
6. verify feedback status becomes at least:

```text
total_records:     2
eligible_records:  2
corrected_records: 1
ready:             false
```

Do not use a validation/test image for this test.

### 17.2 Redrawn path

After corrected-path verification, use another training-role image:

1. Detect;
2. remove the proposal;
3. draw a substantially different valid crack annotation manually;
4. Save;
5. verify `redrawn`.

### 17.3 Rejected path

Rejected is useful to verify logging but is not eligible for the supervised threshold by default:

1. Detect;
2. remove the proposal and leave no replacement geometry related to it;
3. Save;
4. verify `rejected` is stored but does not increase `eligible_records`.

Only perform this controlled test on a training-role image.

---

## 18. Bulk feedback collection policy

After all controlled outcome tests pass, collect validated interactions toward the initial threshold:

```text
50 eligible records
minimum 1 corrected record
```

Rules:

- use appropriate operational/training-safe images, never the protected test role;
- do not deliberately bias the real batch toward a desired outcome distribution;
- preserve genuine accepted/corrected/redrawn/rejected outcomes;
- every proposal must come from the exact active registered V0 checkpoint;
- save only human-validated final annotations;
- do not change V0 prediction thresholds during collection;
- if the active model changes, feedback must be attributed to the new version, not V0.

Status command:

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:7878/api/miirag/feedback/edmcrack600-yolo11n-seg-v0/status" | ConvertTo-Json -Depth 6
```

Do not freeze a batch before `ready: true`.

---

## 19. Freeze the first feedback batch - only after threshold readiness

Endpoint:

```text
POST /api/miirag/feedback/{model_version}/freeze
```

The batch becomes immutable/versioned input for candidate training.

Do not freeze merely because total records reached 50; use the status gate. Eligible outcome count and minimum corrected count must both pass.

When this is executed for the first real batch, record in this runbook:

- batch ID;
- record count;
- outcome counts;
- source version;
- timestamp;
- feedback split manifest;
- any excluded/ambiguous records.

---

## 20. V1 adaptation - planned, not yet executed

The implementation supports the lifecycle, but exact real V1 training commands must not be invented before the first feedback batch is frozen and inspected.

Planned lifecycle:

```text
V0 ACTIVE
  -> collect validated Human Loop feedback
  -> threshold ready
  -> freeze immutable feedback batch
  -> deterministic feedback train/validation split
  -> train from V0 checkpoint using approved feedback/replay policy
  -> V1 registered CANDIDATE
  -> evaluate on fixed baseline validation + feedback validation
  -> lock candidate
  -> protected-test reporting only after candidate is locked
  -> evaluation gate
  -> manual approval
       -> promote V1
     or
       -> reject/retain V0
  -> rollback remains available
```

Candidate training must never overwrite the active V0 checkpoint.

Project comparison ultimately needs both segmentation and Human Loop efficacy metrics:

```text
IoU
Dice
acceptance rate
correction time
edit count
redraw rate
```

The current backend automatically records proposal/final geometry and outcome. Exact interaction-time/edit-count instrumentation should be verified before claiming those efficacy metrics in the final report.

---

## 21. Files to back up

At minimum preserve:

```text
<dataset>\output\miirag\dataset_audit.json
<dataset>\output\miirag\mask_semantics.json
<dataset>\output\miirag\v0_yolo_seg\preparation_report.json
<dataset>\output\miirag\v0_yolo_seg\data.yaml
<dataset>\output\miirag\models\model_registry.json
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\miirag_baseline_report.json
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\miirag_mask_metrics.json
<dataset>\output\miirag\training\edmcrack600-yolo11n-seg-v0\weights\best.pt
<dataset>\output\miirag\feedback\...
<dataset>\output\miirag\proposals\...
```

Repository-frozen artifacts:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
docs/miirag/datasets/EDMCRACK600_VERIFIED_AUDIT.json
docs/miirag/datasets/EDMCRACK600_VERIFIED_MASK_SEMANTICS.json
```

Do not commit the heavyweight checkpoint unless policy changes.

---

## 22. Troubleshooting and recovery

### FastAPI missing

```cmd
python -m pip install "fastapi>=0.110,<1" "uvicorn[standard]>=0.27" "python-multipart>=0.0.9" "aiofiles>=23.2.1"
```

### SciPy missing

```cmd
python -m pip install "scipy>=1.12,<2"
python -c "from scipy.ndimage import label, find_objects; print('SciPy ndimage OK')"
```

### OpenCV missing

```cmd
python -m pip install "opencv-python>=4.10,<5"
```

### Pillow/NumPy missing

```cmd
python -m pip install "Pillow>=10,<12" "numpy>=1.24.4"
```

### `nvidia-smi` missing

Do not assume CUDA. Inspect Windows video adapters and use CPU wheels when only virtual/remote devices are visible.

### Backend says `Frontend dist not found`

Not an error. Run Vite separately with `npm ci` and `npm run dev`, or build the frontend using `npm run build`.

### `npm ci` security/install-script warnings

If Vite starts correctly, do not run `npm audit fix --force` during the experiment. Treat dependency-security remediation as a separate tested change.

### PowerShell `ConvertTo-Json` asks for `InputObject`

A multiline command was likely pasted in the wrong order. Press `Ctrl+C`, then use the single-line commands documented in this runbook.

### Training pauses until Enter/Esc

Disable CMD QuickEdit. Press Esc to leave selection mode without restarting training.

### V0 training refuses because active family exists

Expected lifecycle protection. Do not rerun/overwrite V0. Use candidate V1 workflow.

### Smoke model blocks real V0

Smoke runs must use an isolated `--registry-dir`.

### Generic YOLO loaded while V0 is active

Do not collect feedback. Runtime checkpoint identity must match the active registered V0 checkpoint.

### Active registry points outside current dataset

The inference bridge must reject it. Keep model checkpoints under the loaded dataset's `output/miirag` workspace.

### Raster evaluator reports mask shape mismatch

Do not naively resize predicted masks and distort geometry. Debug on validation only. Prefer native-coordinate polygon rasterisation or another geometry-preserving path. Run the protected test only after the evaluator implementation is frozen.

---

## 23. Development milestone map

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
| 17 | `91c16f2` | EdmCrack600 annotations-mask layout support |
| 18 | `a803c09` | local dataset audit report |
| 19 | `097f594` | verified EdmCrack600 baseline split |
| 20 | `0d599e5` | mask-semantics inspection |
| 21 | `acfc5c8` | frozen EdmCrack600 YOLO V0 view |
| 22 | `5c91534` | reproducible V0 baseline runner |
| 23 | `1570ce5` | isolated disposable smoke registry |
| 24 | `b1b8e99` | native V0 raster IoU/Dice evaluation |
| 25 | `ee560c1` | bind feedback attribution to actual active checkpoint |
| 26 | `ea7be4b` | active registered checkpoint loading bridge |
| 27 | `1202387` | living rebuild runbook + status refresh |
| 28 | `301a983` | restore direct backend dev entry point after review |
| 29 | `faf00b5` | backend dependency recovery documentation |
| 30 | `525d59c` | verified frontend runtime and active V0 resolver output |
| 31 | `current documentation commit` | record live V0 inference, Human Loop activation and first accepted feedback |

The branch can later be rebased/merged. Functional milestone descriptions are more durable than short SHAs. Replace the current-commit placeholder with its real SHA during the next guide maintenance pass.

---

## 24. Maintenance rule

Update this runbook in the same development cycle whenever a milestone changes:

- commands required to reproduce the experiment;
- dependencies/runtime versions;
- dataset identity/preprocessing;
- split membership/policy;
- model/checkpoint identifiers;
- evaluation metrics/policy;
- Human Loop configuration/outcome behavior;
- feedback threshold/batch rules;
- V1 training/replay policy;
- promotion/rollback rules;
- application integration;
- troubleshooting/recovery;
- artifact locations/hashes.

Do not overwrite historical V0 values when V1 arrives. Add versioned V1 sections so this remains both a rebuild guide and an audit trail.
