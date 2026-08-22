# MIIRAG Human Loop v2 - Deployment and End-to-End Test Guide

This guide is the supported team workflow for the integrated branch. It is written for ordinary users: dataset selection happens in **Setup**, all model training happens in **Trainer**, and **MIIRAG Human Loop** manages feedback, V0/V1 lineage, evaluation and promotion.

## 1. Product map

| Area | What it owns |
|---|---|
| Setup | Select and load the local dataset |
| Annotator | Run predictions, review, correct, redraw, reject and save annotations |
| Trainer | Model family, training data, split, checkpoint, hardware recommendation, epochs, batch size, image size, device, workers, AMP, snapshots, dry run, real training, curves and checkpoints |
| MIIRAG Human Loop | Feedback policy, feedback analytics, frozen feedback batches, V0/V1 lineage, evaluation, candidate preview, promotion/rejection and rollback |

**Rule:** if a training parameter exists in Human Loop, that is a bug. Training has one owner: Trainer.

## 2. Fresh Windows deployment

### Prerequisites

Install:
- Git
- Node.js LTS and npm
- PowerShell

Python 3.12 can be managed by `uv`.

### Clone the repository

```powershell
cd $HOME\Documents
git clone https://github.com/NTinkicht/crack-to-label_Team3.git
cd crack-to-label_Team3
git checkout miirag-trainer-integration
git pull origin miirag-trainer-integration
```

### Install uv

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv --version
```

If PowerShell still cannot find `uv`:

```powershell
& "$env:USERPROFILE\.local\bin\uv.exe" --version
```

### Install Python dependencies

```powershell
uv sync --python 3.12
```

### Install frontend dependencies

```powershell
cd gui\web\frontend
npm ci
cd ..\..\..
```

### Verify the environment

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m miirag doctor
```

Expected Python version: `3.12.x`.

### Start the application

```powershell
.\.venv\Scripts\python.exe -m miirag start
```

Keep this PowerShell window open. Stop the application with `Ctrl+C`.

## 3. Load a dataset

1. Open **Setup**.
2. Choose a dataset folder supported by the active dataset profile.
3. Validate it.
4. Load it.

Setup is the only dataset selector. Trainer and Human Loop follow the dataset loaded in the current Crack-to-Label session.

The project is not restricted to EDMCrack600. Use a dedicated dataset profile when layout, class names, mask semantics or a scientific split differ from the generic profile.

## 4. Train the baseline V0

1. Open **Trainer**.
2. Choose **YOLO11 Segmentation** for the currently proven MIIRAG path.
3. Choose the training source:
   - **Source dataset** for existing compatible source annotations, or
   - **App annotations** for annotations saved through Crack-to-Label.
4. Select the images.
5. Validate the training draft.
6. Review the machine-aware recommendation.
7. Choose training parameters in Trainer only.
8. Plan the train/validation split.
9. Select or download the compatible base checkpoint.
10. Finalize the snapshot specification.
11. Create the immutable snapshot.
12. Validate local execution with the dry run.
13. Start real training.
14. Wait for completion and verify the curves and checkpoints.

For a quick CPU smoke test, use a small subset, YOLO11 Nano, a small image size and 1-2 epochs. A smoke test proves the pipeline, not model quality.

## 5. Register the Trainer run as MIIRAG V0

1. Open **MIIRAG Human Loop**.
2. The **Overview** tab will show **Train a baseline in Trainer** when no baseline is registered.
3. Completed verified YOLO11 Segmentation runs appear in **Choose a baseline from Trainer**.
4. Click **Use as V0** on the desired run.
5. Confirm the choice.

MIIRAG materializes the verified Trainer checkpoint inside the dataset-scoped MIIRAG workspace, registers it as the active baseline, and loads it through the original Crack-to-Label inference runner.

## 6. Configure Human Loop policy

Open **Human Loop > Settings**.

Configure only feedback policy:
- Enable/disable Human Loop
- Eligible feedback threshold
- Minimum corrected/redrawn reviews
- Supervised outcomes: Accepted, Corrected, Redrawn
- Human promotion requirement

Rejected proposals are still preserved as negative/error evidence. They are not used as positive supervised segmentation targets because they do not contain replacement geometry.

There are intentionally no model, checkpoint, split, epoch, batch, image-size, device, workers or AMP controls here.

## 7. Collect feedback in Annotator

1. Open **Annotator**.
2. Click **Detect** using the active V0 model.
3. Review the proposal.
4. Save the final annotation.

MIIRAG classifies the result automatically:
- **Accepted** - proposal kept
- **Corrected** - proposal edited
- **Redrawn** - proposal substantially replaced
- **Rejected** - proposal unacceptable with no replacement geometry

Return to **Human Loop > Feedback** to review:
- feedback counts by outcome
- acceptance/correction/redraw/rejection rates
- median review time
- edit and interaction-round statistics when available
- recent review records

Only feedback that passes the configured eligibility and data guard can enter a supervised adaptation batch.

## 8. Prepare V1 adaptation

When the feedback threshold is reached, the Overview tab changes the recommended action to **Prepare V1 in Trainer**.

Click it once.

MIIRAG then:
1. freezes the eligible feedback batch;
2. freezes the feedback train/validation membership;
3. freezes the exact active V0 parent lineage;
4. registers an integrity-checked copy of the parent checkpoint for Trainer;
5. opens Trainer with the Human Loop handoff.

No model training occurs in MIIRAG.

## 9. Train V1 in Trainer

The Human Loop handoff panel in Trainer explains the next steps.

1. Select **YOLO11 Segmentation**.
2. Use **Source dataset**.
3. Select all prepared feedback images.
4. Choose the checkpoint labelled **MIIRAG parent**.
5. Review Trainer's hardware recommendation.
6. Choose the V1 epochs and other training parameters in Trainer.
7. Continue through snapshot, dry run and real training normally.

The feedback membership and parent checkpoint are fixed by MIIRAG; execution parameters remain Trainer-owned.

## 10. Attach the completed V1 run

After V1 training finishes:
1. Return to **MIIRAG Human Loop**.
2. In the pending V1 handoff section, select the completed Trainer run.
3. Click **Use as V1**.

MIIRAG rejects a run if it was not initialized from the exact parent checkpoint frozen in the handoff.

## 11. Evaluate V1 against V0

The next recommended action becomes **Evaluate V1**.

Run the evaluation and wait for completion. Human Loop persists the V0/V1 comparison and shows each evaluation rule with:
- V0 value
- V1 value
- improvement
- pass/fail result

A training run never activates V1 automatically.

## 12. Preview V1 before promotion

If V1 passes the evaluation gate, click **Preview V1 in Annotator**.

This temporarily loads the candidate checkpoint for human inspection without changing the model registry. Human Loop feedback capture is not attributed to the preview because the runtime checkpoint is not the active registry checkpoint.

Inspect predictions in Annotator. When you return to Human Loop, the active V0 checkpoint is restored automatically unless V1 has been promoted.

## 13. Promote, keep V0, or roll back

After evaluation and optional preview:
- **Promote V1** makes V1 active and loads it for annotation.
- **Keep V0 / Reject V1** leaves the current active model unchanged.
- **Rollback** in the Models tab restores a previous superseded model.

Previous checkpoints are not overwritten.

## 14. Models tab

Use **Human Loop > Models** to inspect:
- baseline and candidate versions
- parent lineage
- active/candidate/superseded/rejected state
- Trainer-run provenance
- feedback batch provenance
- rollback actions

Detailed training curves and execution parameters remain in Trainer.

## 15. What to test on a clean VM

Use this exact acceptance checklist:

1. Fresh clone and dependency installation succeeds.
2. `miirag doctor` reports Python/config/npm correctly.
3. Application starts and Setup loads without a configured dataset.
4. Load a compatible dataset in Setup.
5. Train a tiny baseline in Trainer.
6. Training completes and best/last checkpoints verify.
7. Register the completed run as V0 in Human Loop.
8. Detect in Annotator using V0.
9. Save at least one Accepted/Corrected/Redrawn/Rejected example.
10. Feedback tab updates correctly.
11. Lower the feedback threshold for the smoke test if needed.
12. Prepare V1 and confirm Trainer opens with the Human Loop handoff.
13. Train a tiny V1 using the MIIRAG parent checkpoint.
14. Attach the completed V1 run.
15. Evaluate V1.
16. If the gate passes, preview V1 in Annotator and return to Human Loop.
17. Confirm V0 is restored before promotion.
18. Promote V1 or reject it.
19. Confirm model history and rollback remain available.
20. Restart the app and confirm durable Trainer runs and MIIRAG model history remain visible.

## 16. Troubleshooting

### `uv` is not recognized

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv --version
```

### Frontend dependencies are missing

Run `npm ci` from `gui\web\frontend`.

### Dataset is not visible in Trainer or Human Loop

Return to Setup and load the dataset there. Do not configure a second dataset path elsewhere.

### Training is slow

Use a small smoke-test subset first. CPU training can be slow; Trainer's system-aware recommendation is the supported starting point.

### Human Loop says no baseline exists

Finish a real YOLO11 Segmentation run in Trainer, then register that completed run as V0 from Human Loop Overview.

### V1 run cannot be attached

Verify that the adaptation run used the checkpoint labelled **MIIRAG parent** from the active handoff. MIIRAG intentionally rejects candidates trained from a different parent.

### Previewing V1 does not promote it

Correct. Preview is temporary. Promotion remains a separate explicit human decision.

## 17. Team development rule

If an ordinary experiment requires a teammate to write a custom REST request, use an ad-hoc PowerShell script, or edit Python training code, treat that as a missing product workflow. Add the capability to Setup, Trainer or Human Loop according to ownership instead of creating another parallel path.
