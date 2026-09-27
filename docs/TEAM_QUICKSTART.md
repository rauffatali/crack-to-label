# Crack-to-Label Team 3 - Deployment and Usage Quick Start

This guide is the short path for a teammate setting up the project on a new Windows machine or VM and running the Annotator, Trainer, and MIIRAG workflow without editing Python code.

> Current integration branch: `miirag-trainer-integration`
>
> Dataset paths are machine-specific. Do not commit your local dataset path.

## 1. What you need

Install these once on the machine:

- Git
- Node.js (current LTS) with npm
- PowerShell
- Internet access for the first dependency/checkpoint download

Python 3.12 does not need to be installed separately when using `uv`; `uv` can manage it for the project.

Check Git and Node first:

```powershell
git --version
node --version
npm --version
```

## 2. Clone the project

```powershell
cd $HOME\Documents
git clone https://github.com/NTinkicht/crack-to-label_Team3.git
cd crack-to-label_Team3
git checkout miirag-trainer-integration
```

For an existing clone:

```powershell
git checkout miirag-trainer-integration
git pull origin miirag-trainer-integration
```

## 3. Install `uv` correctly on Windows

On a fresh VM, PowerShell may say that `uv` is not recognized. Install it first:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Make the newly installed command available immediately in the same PowerShell window:

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv --version
```

If `uv` is still not found, call it directly:

```powershell
& "$env:USERPROFILE\.local\bin\uv.exe" --version
```

Do not paste Markdown link syntax such as `[https://...](https://...)` into PowerShell. Use the plain URL shown above.

## 4. Install project dependencies

From the repository root:

```powershell
uv sync --python 3.12
```

Then install the locked frontend dependencies:

```powershell
cd gui\web\frontend
npm ci
cd ..\..\..
```

Verify the environment:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m miirag doctor
```

Expected Python version: `3.12.x`.

## 5. Start the application

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m miirag start
```

Keep that PowerShell window open while using the application.

Useful diagnostics:

```powershell
.\.venv\Scripts\python.exe -m miirag doctor
.\.venv\Scripts\python.exe -m miirag show
```

The web application normally opens on the local frontend. The backend API runs locally as well.

## 6. First-time page order

Use the application in this order:

```text
Setup
  -> load one dataset
Annotator
  -> inspect / create / save annotations
Trainer
  -> train any currently supported model family on compatible data
MIIRAG
  -> run the human-in-the-loop model adaptation lifecycle
```

### Setup is the dataset authority

Choose and load the dataset from **Setup**. Do not configure a second competing dataset path elsewhere.

The dataset *path* is local to your machine. The dataset *profile* tells MIIRAG how to interpret the dataset structure and semantics.

## 7. Using another dataset

The project is not limited to EDMCrack600.

The shared default profile is:

```text
generic-binary-masks
```

A simple single-class paired-mask dataset can look like:

```text
my-dataset\
  images\
    image001.png
    image002.png
  masks\
    image001.png
    image002.png
```

The generic profile uses the placeholder foreground class `target`. For another layout, annotation format, class list, mask meaning, or frozen scientific split, use/create a dedicated profile under:

```text
configs\miirag\datasets\
```

Do not modify training code just to point the application to a different dataset.

## 8. Shared configuration vs local configuration

Shared team defaults live in:

```text
configs\miirag\project.yaml
```

This includes items such as:

- dataset profile
- model family / pretrained starting point
- baseline split fractions and seed
- V0 training defaults
- human-loop feedback threshold
- minimum corrected feedback
- eligible feedback outcomes
- adaptation training defaults
- promotion rules

Example human-loop settings:

```yaml
human_loop:
  enabled: true
  threshold: 50
  minimum_corrected: 1
  eligible_outcomes:
    - accepted
    - corrected
    - redrawn
  manual_promotion: true
```

Machine-specific settings belong in:

```text
.miirag\local.yaml
```

Keep local dataset paths and machine-specific values out of Git.

## 9. Trainer - normal workflow

Open **Trainer -> New Training**.

### A. Choose the model

Select a model card that is marked available/supported. The current fully operational path is YOLO11 Segmentation, including Nano for lightweight CPU tests.

Unsupported cards are visible for capability discovery but cannot be started until an operational adapter exists.

### B. Choose training data

Choose either:

- **App annotations** - annotations saved through Crack-to-Label; or
- **Source dataset** - compatible annotations already present in the loaded dataset.

Select the images you want to use. Trainer checks compatibility with the selected model family.

For a quick smoke test on a slow CPU, use a small subset first. For real model quality, use an appropriate larger training set.

### C. Validate the draft

Trainer checks:

- annotation compatibility
- class map
- model/task compatibility
- training parameters
- hardware-aware recommendations

Warnings are informative unless explicitly marked blocking.

### D. Plan the train/validation split

Choose either:

- respect an existing supported split; or
- generate a deterministic split with the selected validation percentage and seed.

If the dataset carries an authoritative frozen scientific manifest, Trainer preserves that membership and keeps protected test data out of training.

### E. Choose/download the base checkpoint

For pretrained YOLO11 training, select a compatible local checkpoint. If it is missing, use the explicit checkpoint download action. The file is locally hashed before it is accepted for training.

### F. Finalize and create the immutable snapshot

Finalize the snapshot specification, then create the immutable snapshot.

A READY snapshot freezes the important execution context. Later changes in the New Training draft do **not** modify that snapshot.

### G. Validate local execution

Run **Validate local execution** once for the verified snapshot. This is a dry run:

- snapshot and execution bundle are checked
- worker lifecycle is checked
- environment/resources are checked
- annotations are validated
- no training occurs
- no model/checkpoint is loaded for training

A successful dry run is stored in **Training Runs** and restored for the same snapshot.

### H. Start real local training

Click **Start local training**.

The confirmation dialog says **Configuration from immutable snapshot**. Review it carefully before confirming. The displayed image size, epochs, batch, device, checkpoint, workers, and seed are the frozen values that will execute.

During training the UI shows live progress, epoch/batch state, losses and validation metrics. On completion it shows curves and verifies the produced checkpoints.

### I. Training Runs

Use **Training Runs** for durable history of:

- dry runs
- real local runs
- completion/failure state
- attempts
- model family and size
- epoch count
- metrics
- checkpoint verification
- bounded failure logs when relevant

A completed local training run does **not** automatically register or activate the model.

## 10. MIIRAG human-loop workflow

MIIRAG uses the dataset loaded in Setup and the configured dataset profile.

Typical lifecycle:

```text
Train / select baseline V0
  -> annotate with AI assistance
  -> save human feedback
  -> feedback records become eligible
  -> freeze an eligible feedback batch
  -> deterministic train/validation feedback split
  -> materialize feedback training dataset
  -> adaptation training creates candidate V1
  -> compare candidate against baseline
  -> manually promote if policy passes
  -> rollback remains available
```

Feedback outcomes include useful human signals such as:

- accepted
- corrected
- redrawn
- rejected

The configured threshold and eligible outcomes are controlled through configuration/UI rather than ad-hoc scripts.

## 11. Changing thresholds or training defaults

For normal use, prefer the UI where the setting is exposed.

For shared experiment defaults, edit:

```text
configs\miirag\project.yaml
```

Examples:

```yaml
human_loop:
  threshold: 25
  minimum_corrected: 2

baseline_training:
  epochs: 50
  batch_size: 2
  device: cpu

adaptation:
  epochs: 10
  batch_size: 2
```

Commit shared configuration changes only when the whole team should use them.

## 12. Updating your local copy

Before a team test session:

```powershell
git checkout miirag-trainer-integration
git pull origin miirag-trainer-integration
uv sync --python 3.12
```

Run `npm ci` again only when frontend dependencies/lockfile changed or when setting up a fresh clone.

## 13. Troubleshooting

### `uv` is not recognized

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv --version
```

or:

```powershell
& "$env:USERPROFILE\.local\bin\uv.exe" --version
```

### Backend is not reachable

Check the terminal running MIIRAG first. Then:

```powershell
Test-NetConnection 127.0.0.1 -Port 7878
```

### Diagnose configuration

```powershell
.\.venv\Scripts\python.exe -m miirag doctor
```

### PowerShell displays characters such as `â`

The browser UI is UTF-8; this is commonly a PowerShell console-encoding display issue. In the current terminal you can use:

```powershell
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$OutputEncoding = [Console]::OutputEncoding
```

### Slow CPU

For a functional smoke test, deliberately select a small image subset, YOLO11 Nano, a small image size, and very few epochs. Do not use the smoke-test results as a model-quality evaluation.

## 14. Team rule of thumb

For ordinary experiments, teammates should not need to write PowerShell REST calls or edit Python source.

Use:

```text
Setup -> dataset
Annotator -> annotations
Trainer -> standalone training
MIIRAG -> human-loop lifecycle
Training Runs -> durable execution history
configs/miirag/project.yaml -> shared defaults
.miirag/local.yaml -> machine-specific values
```

If a normal user action requires a custom script, treat that as a product/workflow issue rather than the expected workflow.
