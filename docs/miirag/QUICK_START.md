# MIIRAG Quick Start for the Capstone Team

This is the normal teammate workflow. **Do not edit Python files or construct REST/PowerShell requests for ordinary experiment changes.** Use Crack-to-Label Setup for the dataset and the MIIRAG browser page for the experiment.

## 1. Page order

```text
/setup
  ↓
Choose, validate and LOAD one dataset
  ↓
/annotate
  ↓
Review AI proposals and save annotations
  ↓
/miirag
  ↓
Configure/train/retrain/manage the Human Loop experiment
```

`/setup` is the only place that chooses the dataset path. MIIRAG follows the dataset actually loaded by Crack-to-Label and cannot point to a competing path.

The **dataset profile** is different from the path. It describes how MIIRAG interprets the loaded data.

## 2. Get the branch

```powershell
git clone https://github.com/NTinkicht/crack-to-label_Team3.git
cd crack-to-label_Team3
git checkout miirag-human-loop
```

Existing clones:

```powershell
git remote set-url origin https://github.com/NTinkicht/crack-to-label_Team3.git
git checkout miirag-human-loop
git pull
```

## 3. Install once per Windows machine

The project requires Python 3.12, but **you do not need to install Python separately when using `uv`**. `uv` can download the required Python version automatically.

On a fresh Windows VM, run the following commands **in this order in the same PowerShell window**:

```powershell
# 1. Install/update uv with Astral's official Windows installer.
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Make uv available immediately in THIS PowerShell session.
#    This avoids having to close and reopen PowerShell after the installer.
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"

# 3. Verify uv before using it.
uv --version

# 4. Let uv install/use Python 3.12 and sync the project environment.
uv sync --python 3.12

# 5. Install the locked frontend dependencies.
cd gui\web\frontend
npm ci
cd ..\..\..
```

Expected checks after installation:

```powershell
uv --version
.\.venv\Scripts\python.exe --version
node --version
npm --version
```

The Python command should report Python 3.12.x.

### If `uv` is still not recognized

Do not reinstall the repository or change MIIRAG code. Call the installed executable directly:

```powershell
& "$env:USERPROFILE\.local\bin\uv.exe" --version
& "$env:USERPROFILE\.local\bin\uv.exe" sync --python 3.12
```

The installer command must contain the plain URL exactly as shown:

```text
https://astral.sh/uv/install.ps1
```

Do **not** paste Markdown link syntax such as `[https://...](https://...)` into PowerShell.

`PyYAML>=6.0.2,<7` is included in the project dependencies and fallback requirements files.

## 4. Start

```powershell
.\.venv\Scripts\python.exe -m miirag start
```

Useful diagnostics:

```powershell
.\.venv\Scripts\python.exe -m miirag doctor
.\.venv\Scripts\python.exe -m miirag show
```

## 5. Dataset-neutral first setup

A fresh MIIRAG clone does **not** assume EdmCrack600. The shared default profile is:

```text
generic-binary-masks
```

It is intended as a reusable starting point for single-class paired binary-mask datasets with this shape:

```text
my-dataset/
  images/
    item001.png
    item002.jpg
  masks/
    item001.png
    item002.png
```

The generic profile uses a placeholder class name `target`. Create or select a dedicated profile whenever the class name, folder layout, mask semantics, annotation format, or authoritative split differs.

Dataset-specific profiles such as `edmcrack600` remain available as optional profiles; they are not the fresh-project default.

For unsupported formats (COCO, VOC, multiclass masks, instance-specific layouts, etc.), implement/select a dataset adapter/profile rather than changing training code ad hoc.

## 6. Configure the experiment

After loading the dataset in `/setup`, open `/miirag`.

**Apply Changes** saves configuration only. It does not prepare data or start training.

### Human Loop

Configure:

- enabled/disabled;
- feedback threshold;
- minimum corrected/redrawn records;
- eligible outcomes;
- manual V1 promotion.

### Model family

The model family is a constrained dropdown containing only registered training adapters. Currently the trainable family is:

```text
YOLO Segmentation
```

Known YOLO11 segmentation starting checkpoints are selectable from a dropdown.

### Hardware

Choose CPU or a detected GPU/MPS device from the dropdown. Image size and data-loader worker count are hardware-managed automatically and still recorded with each run for reproducibility.

## 7. Baseline V0 is always visible

The MIIRAG page always contains a **Baseline V0** section.

Before a baseline exists it shows:

```text
Status: Not trained
[ Train V0 ]
```

After a baseline exists it shows the current/latest V0 and:

```text
[ Retrain V0 ]
```

### Train V0

The first run uses the configured:

- trainable model family;
- pretrained checkpoint;
- frozen train/validation/test split;
- V0 epochs;
- V0 batch size;
- selected device;
- hardware-managed image size/workers.

### Retrain V0

Retraining is explicit and versioned. It is **not** an overwrite button.

When you click **Retrain V0**:

1. MIIRAG asks for confirmation.
2. The same frozen dataset split and model family are retained.
3. The currently configured pretrained checkpoint, V0 epochs, batch size and device are used for the new run.
4. A new version identifier is created (`...-v0-r2`, `...-v0-r3`, etc.).
5. The currently active model stays active while training/evaluation runs.
6. If the new run fails, the old active model remains unchanged.
7. Only after the new baseline and baseline evaluation complete successfully is the new V0 promoted active.
8. The previous active model becomes `superseded` and stays available for rollback.
9. Existing Human Loop feedback remains attributed to the model that generated it and does not silently transfer to the new V0.

This means a user may deliberately retrain V0 even after a baseline already exists without deleting experiment history.

### What can change after V0 exists?

Editable for a future **Retrain V0** run:

- pretrained checkpoint within the established trainable family;
- V0 epochs;
- V0 batch size;
- compute device.

Kept locked for the established experiment:

- dataset profile;
- frozen train/validation/test split and split seed;
- model family.

Changing those locked fields means starting a different experiment identity rather than retraining the same baseline.

## 8. Guided lifecycle

The first MIIRAG card still guides the normal Human Loop sequence:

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
Rollback when a previous superseded model is available
```

The permanent Baseline V0 section is independent of this guidance: it remains visible later so the user can inspect or deliberately retrain the baseline without wondering where V0 went.

## 9. Dataset preparation

For a new compatible dataset, **Prepare Dataset** performs:

- dataset audit;
- frozen/reused baseline split;
- mask-semantics inspection;
- YOLO segmentation training-view preparation.

Do not replace an established split after model history exists.

## 10. Human Loop and V1

When V0 is active, work in the Annotator. Eligible feedback is recorded against the exact model version that generated the proposal. The train-only guard excludes frozen validation/test images from adaptation feedback.

When the threshold is ready:

- **Create V1 Candidate** freezes the feedback batch and experiment rules, makes a deterministic feedback split, materializes validated geometry, and fine-tunes from the exact active checkpoint;
- **Evaluate V1** compares against the frozen baseline validation split;
- a passing persisted gate enables **Promote + Load V1**;
- **Reject** leaves the active model unchanged;
- **Rollback** can restore an appropriate superseded version.

## 11. Existing EdmCrack600 capstone workspace

The current Team 3 capstone workspace intentionally uses the dedicated `edmcrack600` profile because that experiment already has a verified/frozen 420/90/90 split and registered model history. Seeing `edmcrack600` when that particular dataset is loaded is therefore correct; it is no longer the default for a fresh project.

For the current scientific experiment, do not retrain V0 merely because the button exists. The existing V0 is the established reference baseline. Retraining is available for deliberate new experiments/debugging, while the planned capstone continuation remains the real 50-100 feedback adaptation experiment.

## 12. Advanced/recovery CLI

The browser is the normal teammate workflow. The CLI remains useful for diagnostics and recovery:

```powershell
.\.venv\Scripts\python.exe -m miirag setup
.\.venv\Scripts\python.exe -m miirag doctor
.\.venv\Scripts\python.exe -m miirag show
.\.venv\Scripts\python.exe -m miirag prepare
.\.venv\Scripts\python.exe -m miirag train-v0
```

Older `scripts/miirag_*.py` programs remain debugging/reproducibility tools, not the normal teammate interface.

## Team rule

**Experiment parameters are configuration, not source-code changes.**

If an ordinary dataset/model/threshold/training change requires editing Python or manually constructing an API request, treat it as a MIIRAG usability issue.

For supported dataset layouts see [`DATASETS.md`](DATASETS.md). For developer/recovery details see [`REBUILD_RUNBOOK.md`](REBUILD_RUNBOOK.md).
