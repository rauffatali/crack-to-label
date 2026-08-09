# MIIRAG Quick Start for the Capstone Team

This is the normal teammate workflow. You should **not** edit Python files or construct REST/PowerShell requests to change experiment settings.

MIIRAG now has:

- shared experiment defaults in `configs/miirag/project.yaml`;
- per-machine overrides in `.miirag/local.yaml` (gitignored);
- dataset profiles in `configs/miirag/datasets/`;
- a browser **MIIRAG** page for common settings and the experiment lifecycle;
- a single `python -m miirag` CLI for setup/recovery.

The old `scripts/miirag_*.py` commands remain available for debugging and recovery, but they are no longer the normal team workflow.

---

## 1. Get the branch

```powershell
git clone https://github.com/NTinkicht/crack-to-label_NTT.git
cd crack-to-label_NTT
git checkout miirag-human-loop
git pull
```

If you already have the repository:

```powershell
git checkout miirag-human-loop
git pull
```

---

## 2. Install once per machine

Python 3.12 is required.

Recommended project installation:

```powershell
uv sync --python 3.12
```

Install the web frontend once:

```powershell
cd gui\web\frontend
npm ci
cd ..\..\..
```

If the machine already has the MIIRAG runtime from an earlier project setup, make sure the new YAML dependency exists:

```powershell
.\.venv\Scripts\python.exe -m pip install "PyYAML>=6.0.2,<7"
```

---

## 3. Configure this machine

Interactive setup:

```powershell
.\.venv\Scripts\python.exe -m miirag setup
```

Choose:

- dataset profile;
- dataset path on **this machine**;
- Human Loop feedback threshold;
- training device (`cpu`, `0`, `mps`, etc.).

The command writes `.miirag/local.yaml`. That file is gitignored, so Ahmed, Yumna and Nassim can keep different dataset paths/devices without changing shared Git configuration.

Check the machine:

```powershell
.\.venv\Scripts\python.exe -m miirag doctor
```

Inspect the fully resolved configuration when needed:

```powershell
.\.venv\Scripts\python.exe -m miirag show
```

---

## 4. Start MIIRAG

```powershell
.\.venv\Scripts\python.exe -m miirag start
```

This starts the backend and frontend and opens the browser MIIRAG page. Keep that terminal open while long training/preparation operations are running.

You can also start Crack-to-Label with the existing project launchers and then open the **MIIRAG** button from the annotation toolbar.

---

## 5. Configure the experiment in the browser

The MIIRAG page is the normal place to change:

- dataset profile and local path;
- Human Loop enabled/disabled;
- feedback threshold and minimum corrected/redrawn count;
- eligible outcomes;
- baseline train/validation/test fractions and seed;
- model family and pretrained checkpoint;
- V1 adaptation epochs, image size, batch size, device, workers and seed.

Press **Save Settings** after a change.

Machine-specific settings go to `.miirag/local.yaml`. The shared defaults remain in `configs/miirag/project.yaml` for version control and reproducibility.

> Once a scientific split/model experiment has started, do not casually change split fractions, seed or promotion rules. MIIRAG refuses unsafe split replacement after a model registry exists.

---

## 6. Use the Operations panel

For a **new compatible dataset**, the normal sequence is:

```text
1. Prepare Dataset
       ↓
2. Train V0
       ↓
Load the dataset in Crack-to-Label and review AI proposals
       ↓
Feedback reaches configured threshold
       ↓
3. Create V1 Candidate
       ↓
4. Evaluate V1
       ↓
Promote + Load   OR   Reject Candidate
       ↓
Rollback when needed
```

### Prepare Dataset

One click performs the previously separate engineering commands:

- dataset audit;
- frozen/reused baseline split;
- mask-semantics inspection;
- YOLO segmentation view generation.

### Train V0

One click:

- trains the configured YOLO segmentation baseline;
- evaluates V0;
- registers it active;
- produces the fixed raster IoU/Dice baseline report needed for later V1 comparison.

The operation is restart-safe. If training was already registered successfully but the later metric stage was interrupted, it reuses V0 instead of retraining it.

### Create V1 Candidate

The button is enabled when Human Loop feedback is ready. It:

- freezes/reuses the next immutable feedback batch;
- saves a snapshot of the experiment configuration and promotion rules **before** candidate evaluation;
- creates a deterministic 80/20 feedback train/validation split;
- materializes final human-validated polygons;
- fine-tunes from the exact active checkpoint;
- registers V1 as `candidate` only.

It never auto-promotes.

### Evaluate V1

MIIRAG compares the candidate on the frozen baseline validation set and uses the promotion rules saved with the experiment snapshot. It does **not** use the protected baseline test set for candidate selection.

If the persisted gate passes, **Promote + Load** becomes available. Otherwise keep V0 active or reject the candidate.

### Rollback

When an active model has a superseded parent, the dashboard offers rollback and reloads the restored active checkpoint.

---

## 7. Current EdmCrack600 capstone experiment

For the current capstone dataset, choose profile:

```text
edmcrack600
```

This profile pins the already-established scientific split:

```text
train:      420
validation:  90
test:        90
seed:         42
```

MIIRAG will reuse that split rather than silently create a new one.

The existing dataset workspace already contains the trained V0 and the historical threshold-5 integration artifacts. Do **not** click `Train V0` to create a different baseline for that existing experiment.

Before the real scientific adaptation run, the remaining capstone work is still:

1. isolate any remaining threshold-5 integration-only feedback;
2. restore the real threshold to 50;
3. collect 50-100 genuine high-quality reviews from the frozen 420-image training split;
4. create/evaluate the real V1 candidate;
5. use the protected 90-image test split only after all model-selection decisions are frozen.

---

## 8. Changing only one setting from the CLI

The browser is preferred, but common settings can also be changed without editing files:

```powershell
.\.venv\Scripts\python.exe -m miirag set human_loop.threshold 75
.\.venv\Scripts\python.exe -m miirag set dataset.path "D:\Datasets\EdmCrack600"
.\.venv\Scripts\python.exe -m miirag set dataset.profile generic-binary-masks
.\.venv\Scripts\python.exe -m miirag set adaptation.epochs 15
.\.venv\Scripts\python.exe -m miirag set adaptation.device 0
```

For recovery/manual operation:

```powershell
.\.venv\Scripts\python.exe -m miirag prepare
.\.venv\Scripts\python.exe -m miirag train-v0
```

---

## 9. The team rule

**Experiment parameters are configuration, not source-code changes.**

If a normal experiment change requires editing Python or manually building an API request, treat that as a MIIRAG usability issue rather than the expected workflow.

For supported dataset layouts, see [`DATASETS.md`](DATASETS.md). For the full developer/recovery history, see [`REBUILD_RUNBOOK.md`](REBUILD_RUNBOOK.md).
