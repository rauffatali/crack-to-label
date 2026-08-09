# MIIRAG Quick Start for the Capstone Team

This is the normal teammate workflow. **Do not edit Python files or construct REST/PowerShell requests for ordinary experiment changes.** The browser guides the lifecycle and only exposes an operation when it makes sense.

---

## 1. The page order

There are three browser areas with different responsibilities:

```text
/setup
  ↓
Choose, validate and LOAD the dataset into Crack-to-Label
  ↓
/annotate
  ↓
Review images / AI proposals and save annotations
  ↓
/miirag
  ↓
Configure and manage the Human-in-the-Loop experiment
```

The important rule is:

> **`/setup` is the only place that chooses the dataset path.**

The MIIRAG page follows the dataset that Crack-to-Label has actually loaded. It does not maintain a second competing dataset path. If MIIRAG detects that the machine-local project path differs from the loaded dataset, it synchronizes the local MIIRAG path to the loaded dataset.

The **dataset profile** shown in MIIRAG is different from the path. It tells MIIRAG how to interpret the loaded dataset, for example `edmcrack600` or `generic-binary-masks`.

---

## 2. Get the branch

Canonical team repository:

```text
https://github.com/NTinkicht/crack-to-label_Team3
```

Fresh clone:

```powershell
git clone https://github.com/NTinkicht/crack-to-label_Team3.git
cd crack-to-label_Team3
git checkout miirag-human-loop
```

For an existing clone created before the repository was renamed, update `origin` once and then pull normally:

```powershell
git remote set-url origin https://github.com/NTinkicht/crack-to-label_Team3.git
git checkout miirag-human-loop
git pull
```

---

## 3. Install once per machine

Python 3.12 is required.

Recommended installation:

```powershell
uv sync --python 3.12
```

Install the frontend once:

```powershell
cd gui\web\frontend
npm ci
cd ..\..\..
```

`PyYAML>=6.0.2,<7` is declared in the normal project dependencies and both fallback requirements files, so a fresh setup installs it automatically.

For an older existing virtual environment created before the configuration layer was added, use once:

```powershell
.\.venv\Scripts\python.exe -m pip install "PyYAML>=6.0.2,<7"
```

---

## 4. Start the application

The easiest MIIRAG launcher is:

```powershell
.\.venv\Scripts\python.exe -m miirag start
```

You can also start Crack-to-Label with the existing web launcher.

For diagnostics:

```powershell
.\.venv\Scripts\python.exe -m miirag doctor
```

For the fully resolved configuration:

```powershell
.\.venv\Scripts\python.exe -m miirag show
```

---

## 5. First browser step: select the dataset

Open `/setup` and use the normal Crack-to-Label dataset validation/loading workflow.

After the dataset is loaded, MIIRAG uses that exact dataset.

If `/miirag` is opened before a dataset is loaded, it shows only **Step 1 - Select and load a dataset first** and sends the user to Setup. The experiment controls are not shown prematurely.

On the MIIRAG page, **Change Dataset** returns to `/setup`. There is no second editable dataset-path field in MIIRAG.

---

## 6. Configure the experiment in MIIRAG

The MIIRAG page is scrollable and has one settings action: **Apply Changes**.

`Apply Changes` means:

- save the experiment settings;
- synchronize Human Loop settings to the loaded dataset;
- **do not start preparation or training**.

There is no manual Refresh button. Dashboard state and long-running job status refresh automatically.

### Dataset profile

Choose the profile that describes the already-loaded dataset.

Examples:

```text
edmcrack600
generic-binary-masks
```

Once model history exists for the dataset, the profile is locked to protect the established experiment identity.

### Human Loop

Configure:

- enabled / disabled;
- feedback threshold;
- minimum corrected/redrawn records;
- eligible outcomes (`accepted`, `corrected`, `redrawn`; rejected normally remains audit-only);
- manual promotion.

### Baseline model

The model family is a dropdown, not free text. It only lists model families with a registered MIIRAG training adapter.

Currently the trainable family is:

```text
YOLO Segmentation
```

The pretrained checkpoint is also selected from a known list:

```text
yolo11n-seg.pt
yolo11s-seg.pt
yolo11m-seg.pt
yolo11l-seg.pt
yolo11x-seg.pt
```

If another family is added later, it should appear only after a tested training adapter is registered. Typing an arbitrary family name is not part of the teammate workflow.

### V0 versus V1 training

V0 and V1 have separate training settings:

```text
V0 baseline training
- epochs
- batch size

V1 adaptation training
- epochs
- batch size
```

So the V0 epoch count is configurable **before V0 is created**.

After any model history exists, V0-defining settings (dataset profile, baseline split, model/checkpoint and baseline-training settings) are locked by both the UI and backend. This protects reproducibility.

V1 adaptation settings remain configurable for a future candidate.

### Hardware

The normal UI does not ask teammates to tune `image_size` or `workers`.

MIIRAG detects available compute and offers a device dropdown such as:

```text
CPU
GPU 0: <GPU name> (<VRAM> GB)
GPU 1: ...
Apple GPU (MPS)
```

when those devices are available.

`image_size` and data-loader worker count are selected automatically from the machine/device policy and are still saved with each run for reproducibility.

---

## 7. The guided Next Step card

There is no always-visible operations popup anymore. The first card on `/miirag` tells the user what stage the experiment is in and exposes the relevant action only.

The lifecycle is:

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
Rollback available when a previous superseded model can be restored
```

### Step 2 - Prepare Dataset

Do this once for a new compatible dataset. It performs:

- dataset audit;
- frozen/reused baseline split;
- mask-semantics inspection;
- YOLO segmentation training-view preparation.

### Step 3 - Train V0

Do this once after preparation. It:

- trains the configured V0 baseline;
- evaluates it;
- registers V0 active;
- produces the fixed raster IoU/Dice baseline report.

### Step 4 - Collect feedback

When V0 exists and the threshold is not ready, the card says **Collect Human Loop feedback** and provides **Open Annotator**.

Nothing else needs to be clicked in MIIRAG while reviewing proposals. The feedback counter updates automatically.

### Step 5 - Create V1 Candidate

This action appears when the configured feedback threshold is ready. It:

- freezes/reuses the next immutable feedback batch;
- freezes an experiment snapshot and promotion rules;
- makes the deterministic feedback split;
- materializes human-validated polygons;
- fine-tunes from the exact active checkpoint;
- registers the result as `candidate`, not active.

### Step 6 - Evaluate V1

The candidate is compared with the active baseline on the frozen baseline **validation** split. The protected test split is not used for candidate selection.

### Step 7 - Promote or reject

A passing persisted gate makes **Promote + Load V1** available. A candidate can also be rejected while keeping the active baseline unchanged.

Rollback is exposed only when there is a valid superseded parent that can be restored.

---

## 8. Current EdmCrack600 capstone experiment

Use profile:

```text
edmcrack600
```

The authoritative scientific split is already frozen:

```text
train:       420
validation:   90
test:         90
seed:          42
```

The existing workspace already contains V0 and the historical threshold-5 integration lifecycle artifacts. Therefore the MIIRAG page should recognize the existing model history and show the relevant current stage rather than inviting the user to train another V0.

The remaining scientific work is:

1. isolate the remaining threshold-5 integration-only feedback;
2. restore the real Human Loop threshold to 50;
3. collect 50-100 genuine high-quality feedback records from the frozen 420-image training split;
4. create the real V1 candidate;
5. evaluate V0 versus V1 on the frozen 90-image validation split using rules fixed in advance;
6. make the final model-selection decision;
7. use the protected 90-image test split only after all decisions are frozen;
8. report segmentation quality plus annotation-effort/time and accepted/corrected/redrawn behavior.

---

## 9. Advanced CLI/recovery only

The browser is the normal teammate workflow. CLI commands remain for diagnostics/recovery:

```powershell
.\.venv\Scripts\python.exe -m miirag setup
.\.venv\Scripts\python.exe -m miirag doctor
.\.venv\Scripts\python.exe -m miirag show
.\.venv\Scripts\python.exe -m miirag prepare
.\.venv\Scripts\python.exe -m miirag train-v0
```

The older `scripts/miirag_*.py` programs remain useful for debugging and reproducibility, but teammates should not need them for ordinary operation.

---

## Team rule

**Experiment parameters are configuration, not source-code changes.**

If a normal experiment change requires editing Python or manually constructing an API request, treat it as a MIIRAG usability issue.

For supported dataset layouts see [`DATASETS.md`](DATASETS.md). For developer/recovery details see [`REBUILD_RUNBOOK.md`](REBUILD_RUNBOOK.md).
