# Crack-to-Label + Human Loop
## Fresh User Deployment and End-to-End Training Guide

This guide is for a new Windows user and covers the supported workflow:

**Install -> Load dataset -> Train V0 -> Use V0 in Annotator -> Collect feedback -> Train V1 from feedback -> Evaluate -> Preview -> Promote or keep V0.**

The recommended interface is the **web UI**.

> **Repository and review model**
>
> `NTinkicht/crack-to-label_Team3` remains the active development and deployment source of truth. Fresh users should clone this repository and use the tested integration branch below. Pull requests opened against the upstream `rauffatali/crack-to-label` repository are review/testing snapshots so Rauf can run the same code and leave feedback; they are not intended to replace this working repository or to change where ongoing development happens.

---

## 1. Before you start

You need:

- Windows 10 or 11, 64-bit
- Git for Windows
- Node.js LTS, which includes npm
- Internet access for first installation and model/checkpoint downloads
- Enough disk space for the environment, dataset and model checkpoints
- Optional but recommended for real training: NVIDIA GPU

The deployment uses `uv` to create the required Python 3.12 environment, so Python does not need to be installed manually first.

---

## 2. Download the current tested solution

Open PowerShell and run:

```powershell
cd $HOME\Documents
git clone https://github.com/NTinkicht/crack-to-label_Team3.git
cd crack-to-label_Team3
git checkout miirag-trainer-integration
git pull origin miirag-trainer-integration
```

The `miirag-trainer-integration` branch is the current tested integration branch used for deployment and review. It may continue to evolve as development proceeds.

---

## 3. One-time deployment

You can double-click:

```text
bootstrap-windows.bat
```

or run:

```powershell
powershell -ExecutionPolicy Bypass -File .\bootstrap-windows.ps1
```

The bootstrap:

- checks Git, Node.js and npm;
- installs `uv` if necessary;
- creates the Python 3.12 `.venv`;
- installs Python dependencies with `uv`;
- installs frontend dependencies with `npm ci`;
- builds the frontend as a smoke test;
- verifies important Python/ML imports;
- runs Human Loop/MIIRAG diagnostics.

Start the application with either:

```powershell
.\.venv\Scripts\python.exe -m miirag start
```

or:

```powershell
run.bat --web
```

On a fresh installation with no dataset configured, Setup opens automatically.

---

## 4. Product map

| Area | Responsibility |
|---|---|
| **Setup** | Select, validate and load the current local dataset. |
| **Trainer** | Own model-training configuration, data selection, split, checkpoint, snapshot, dry run and real training. |
| **Annotator** | Run the active model, inspect predictions, edit/redraw/reject and save human review decisions. |
| **Human Loop** | Own feedback policy, feedback analytics, V0/V1 lineage, frozen feedback batches, evaluation, promotion/rejection and rollback. |

**Key rule:** training settings belong in Trainer; feedback policy belongs in Human Loop.

---

## 5. Load a dataset

Open Setup before using Trainer or Human Loop.

Example layout:

```text
my_dataset/
  images/
  masks/          optional
  labels/         optional YOLO labels
  annotations/    optional VOC/COCO annotations
```

Split-aware `train/val/test` layouts are also supported.

1. Open **Setup**.
2. Select the dataset folder.
3. Run validation and fix blocking structure errors.
4. Click **Load** and wait for indexing.
5. Confirm images and the expected classes/annotations/masks are visible.

Setup is the single dataset selector. Trainer and Human Loop follow the currently loaded dataset automatically.

---

## 6. Train the first model (V0)

Go to **Trainer -> New Training**. For the currently proven Human Loop adaptation path, use **YOLO11 Segmentation**.

Recommended smoke test:

- YOLO11 Nano Segmentation
- small image subset
- 1-2 epochs
- conservative image size and batch size
- CPU acceptable for smoke testing; GPU preferred for real training

Training sequence:

1. Choose segmentation and the YOLO11 Segmentation family.
2. Choose **Source dataset** if compatible source labels/masks are authoritative, or **App annotations** if Crack-to-Label annotations are authoritative.
3. Select the images to include.
4. Validate the training draft and resolve blocking errors.
5. Review the hardware-aware recommendation.
6. Plan the train/validation split.
7. Choose or download a compatible base checkpoint.
8. Finalize the immutable snapshot specification.
9. Create and verify the snapshot.
10. Run the dry run.
11. Start real training only after the dry run succeeds.
12. Inspect curves, metrics, best checkpoint and last checkpoint in **Training Runs**.

---

## 7. Register the trained run as V0

1. Open **Human Loop -> Overview**.
2. Locate an eligible completed YOLO11 Segmentation Trainer run.
3. Click **Use as V0**.
4. Confirm the operation.
5. Open **Human Loop -> Models** and verify V0 is active and its Trainer provenance is preserved.

---

## 8. Configure Human Loop feedback

Open **Human Loop -> Settings**.

- Enable Human Loop.
- Configure the feedback threshold; use a small value such as 5 for a smoke test.
- Configure the minimum corrected/redrawn evidence required by the experiment.
- Keep explicit human promotion enabled for the normal supervised workflow.

Current review outcomes:

| Outcome | Meaning | Role |
|---|---|---|
| **Accepted** | Proposal kept. | Validated geometry |
| **Corrected** | Proposal edited and saved. | Correction evidence |
| **Redrawn** | Proposal substantially replaced. | Strong correction evidence |
| **Rejected** | Proposal unacceptable without replacement geometry. | Negative/error evidence |

Rejected feedback is included in adaptation as negative evidence when appropriate. If valid pre-existing human geometry remains on a rejected image, that retained human annotation is preserved rather than erased.

---

## 9. Use V0 in Annotator and collect feedback

1. Open **Annotator**.
2. Confirm the active V0 is loaded.
3. Click **Detect** on a review image.
4. Inspect the model prediction carefully.
5. Keep it if correct, edit it if partly wrong, redraw it if needed, or reject an unusable proposal according to the supported workflow.
6. Save the final review/annotation.
7. Repeat until the current Human Loop threshold is reached.

Do not game the threshold. The enhanced model only benefits from trustworthy human decisions.

### Feedback analytics vs threshold counter

The **Feedback** page shows lifetime analytics for the active model. The **Overview** threshold counter shows feedback eligible for the current active campaign/adaptation cycle. These are intentionally different scopes, and the dashboard now uses the same active-campaign-scoped count as the workflow state so the counters stay consistent.

---

## 10. Prepare and train the enhanced model (V1)

When the current-cycle threshold is ready, **Human Loop -> Overview** exposes **Prepare V1 in Trainer**.

1. Click **Prepare V1 in Trainer** once.
2. Human Loop freezes the eligible feedback batch.
3. It freezes train/validation membership for that batch.
4. It records the exact active V0 parent.
5. It creates and verifies the parent checkpoint reference for Trainer.
6. Trainer opens with the Human Loop handoff context.

In Trainer:

1. Select YOLO11 Segmentation.
2. Use the prepared Human Loop feedback data.
3. Select all handoff images.
4. Select the checkpoint explicitly labelled **MIIRAG parent**.
5. Choose epochs, image size, batch size, device, workers and other supported execution settings.
6. Validate the draft.
7. Create and verify the snapshot.
8. Run the dry run.
9. Start real V1 training and wait for completion.
10. Inspect curves, metrics and checkpoints.

**Lineage rule:** do not replace the `MIIRAG parent` checkpoint with a generic pretrained checkpoint. V1 must descend from the exact frozen V0 parent.

The feedback materializer supports multiple foreground classes. Blank polygon labels from older feedback can be recovered only when the saved evidence makes the class deterministic; ambiguous multi-class cases still fail instead of guessing.

---

## 11. Attach, evaluate and decide

1. Return to **Human Loop -> Overview**.
2. Select the completed adaptation run and click **Use as V1**.
3. Run **Evaluate V1** and wait for the V0/V1 comparison.
4. Review V0 value, V1 value, improvement and pass/fail for each evaluation rule.
5. If the candidate passes, click **Preview V1 in Annotator**.
6. Inspect representative predictions and check for both improvements and new failure modes.
7. Return to Human Loop.
8. Explicitly choose **Promote V1** or **Keep V0 / Reject V1**.

Preview is temporary and does not silently promote the model. Previous checkpoints remain in model history and superseded models can be restored with rollback.

---

## 12. End-to-end acceptance checklist

- [ ] Fresh clone and bootstrap succeed.
- [ ] Application starts and Setup opens.
- [ ] Dataset loads and indexes.
- [ ] Trainer validates the V0 data.
- [ ] V0 snapshot, dry run and real training succeed.
- [ ] Completed run can be registered with **Use as V0**.
- [ ] V0 produces predictions in Annotator.
- [ ] Saved human reviews appear in Feedback analytics.
- [ ] Current-cycle threshold progress increases correctly and matches the active campaign scope.
- [ ] **Prepare V1 in Trainer** creates a Human Loop handoff.
- [ ] V1 uses the exact **MIIRAG parent** checkpoint.
- [ ] Multi-class feedback can be materialized without the old single-class restriction.
- [ ] Rejected feedback is handled as negative evidence while retained human geometry is preserved.
- [ ] V1 training completes and can be attached with **Use as V1**.
- [ ] V1 evaluation completes.
- [ ] Candidate preview does not silently promote V1.
- [ ] Promotion/rejection remains an explicit human decision.
- [ ] Model history and rollback remain available after restart.

---

## 13. Common troubleshooting

### `uv` is not recognized

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv --version
```

### Node/npm is missing

Install Node.js LTS, reopen PowerShell, verify `node` and `npm`, then rerun the bootstrap.

### Trainer or Human Loop has no dataset

Return to Setup and load the dataset there.

### V0 does not appear in Human Loop

Confirm the Trainer run completed successfully, is YOLO11 Segmentation, has valid checkpoints/results and belongs to the currently loaded dataset.

### V1 cannot be attached

Verify the adaptation run used the exact checkpoint labelled **MIIRAG parent** from the pending handoff.

### Training is too slow

Use a small subset, YOLO11 Nano Segmentation and 1-2 epochs to validate the complete workflow first, then scale training for model quality.

---

## Workflow in one line

**Setup loads data -> Trainer trains V0 -> Human Loop registers V0 -> Annotator captures human feedback -> Human Loop freezes a feedback batch -> Trainer fine-tunes V1 from the exact V0 parent -> Human Loop evaluates and previews V1 -> a human promotes V1 or keeps V0.**
