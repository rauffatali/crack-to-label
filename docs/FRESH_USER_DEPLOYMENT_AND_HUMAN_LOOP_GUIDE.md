# Crack-to-Label + MIIRAG Human Loop
## Fresh User Deployment and End-to-End Training Guide

This guide is written for a new Windows user who has never used the project before. It covers the full supported workflow:

**Install -> Load dataset -> Train V0 -> Use V0 in Annotator -> Collect feedback -> Train V1 from feedback -> Evaluate -> Preview -> Promote or keep V0.**

The recommended interface is the **web UI**. The older CustomTkinter interface does not expose the complete current Trainer + MIIRAG workflow.

---

## 1. Before you start

You need:

- Windows 10 or 11, 64-bit
- Git for Windows
- Node.js LTS, which includes npm
- Internet access for the first installation and for downloading model dependencies/checkpoints
- Enough free disk space for Python packages, model checkpoints, datasets and training outputs
- A dataset stored locally on the same computer that runs Crack-to-Label

You do **not** need to install Python manually. The recommended deployment uses `uv` to create the required Python 3.12 environment.

For faster real training, an NVIDIA GPU is recommended. CPU training also works and is suitable for a small smoke test.

---

## 2. Download the project

Open **PowerShell** and run:

```powershell
cd $HOME\Documents
git clone https://github.com/NTinkicht/crack-to-label_Team3.git
cd crack-to-label_Team3
git checkout miirag-trainer-integration
git pull origin miirag-trainer-integration
```

Keep this folder. Your datasets should normally live outside the repository.

---

## 3. One-time deployment

From the repository root, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\bootstrap-windows.ps1
```

The bootstrap script is additive: it does not edit project source code or dataset files. It checks Git/Node/npm, installs `uv` for the current user when necessary, creates the Python 3.12 virtual environment, installs Python dependencies, installs the React frontend dependencies, builds the frontend as a smoke test, and performs basic environment checks.

If PowerShell says script execution is blocked, use the exact command above with `-ExecutionPolicy Bypass`.

When setup succeeds, start the application with:

```powershell
.\.venv\Scripts\python.exe -m miirag start
```

Alternative launcher:

```powershell
run.bat --web
```

Keep the PowerShell window open while using the application. Press `Ctrl+C` in that window when you want to stop it.

The browser normally opens automatically. On a fresh installation with no dataset loaded, it opens **Setup**.

---

## 4. Understand the four areas

The workflow is deliberately split into four areas. Each has one responsibility.

| Area | Purpose |
|---|---|
| **Setup** | Select and load the dataset used by the current session |
| **Trainer** | Configure, prepare and run model training |
| **Annotator** | Run the active model, review its predictions, edit annotations and save human feedback |
| **MIIRAG Human Loop** | Manage V0/V1 lineage, feedback thresholds, analytics, adaptation handoff, evaluation, promotion/rejection and rollback |

A useful rule is: **training parameters belong in Trainer; feedback policy belongs in Human Loop.**

---

# PART A - LOAD A DATASET

## 5. Dataset structure

Crack-to-Label supports flat and split-aware datasets.

### Simple flat layout

```text
my_dataset/
  images/
    image001.jpg
    image002.jpg
  masks/              optional
  labels/             optional YOLO labels
  annotations/        optional VOC/COCO annotations
```

### Split-aware layout

```text
my_dataset/
  train/
    images/
    masks/
    labels/
    annotations/
  val/
    images/
    masks/
    labels/
    annotations/
  test/
    images/
    masks/
```

The currently proven MIIRAG adaptation path is **YOLO11 Segmentation**. For training, the dataset therefore needs compatible segmentation information, either already available in the source data or created/saved through Crack-to-Label.

---

## 6. Load the dataset in Setup

1. Open **Setup** from the application navigation.
2. Select the dataset folder.
3. Let the application validate the dataset.
4. Correct any reported structural errors before proceeding.
5. Click **Load**.
6. Wait for the dataset to finish indexing.

Once loaded, Trainer and MIIRAG Human Loop follow this same dataset automatically. Do not configure a separate dataset path inside Trainer or Human Loop.

### Confirmation

Before continuing, verify that:

- images are visible in the application;
- the correct classes/labels were detected or configured;
- annotations or masks are available for the images you plan to train on.

---

# PART B - TRAIN THE FIRST MODEL (V0)

## 7. Open Trainer

Go to **Trainer -> New Training**.

For the first end-to-end MIIRAG run, use:

- **Task:** segmentation
- **Family:** Ultralytics / YOLO11 Segmentation
- **Model size:** start with Nano for a smoke test; choose a larger size later if your hardware and quality target justify it

Trainer is the authoritative place for:

- model family/size;
- training data source;
- split planning;
- parent/base checkpoint;
- epochs;
- image size;
- batch size;
- device;
- workers;
- AMP and other supported execution parameters.

---

## 8. Choose the training data

Trainer offers two important source concepts:

### Source dataset

Use this when the loaded dataset already contains compatible annotations/masks that should be used for training.

### App annotations

Use this when the authoritative training annotations are the annotations saved through Crack-to-Label.

For V0, select the source that actually contains your ground truth. Then select the images to include.

Do not train on images that have no valid target annotation for the selected task.

---

## 9. Validate the training draft

Use Trainer's validation step before creating a split or snapshot.

Do not continue until blocking validation errors are resolved.

Review:

- selected task and model family;
- number of training images;
- annotation compatibility;
- class mapping;
- image/label pairing;
- any warnings about the selected data source.

---

## 10. Review the hardware recommendation

Trainer inspects the machine and proposes reasonable settings.

For a **quick pipeline smoke test** on CPU, a safe starting point is:

- YOLO11 Nano Segmentation
- a small image subset
- 1-2 epochs
- a modest image size
- a conservative batch size

This only verifies that the complete pipeline works. It does **not** prove model quality.

For a real model, increase training effort according to dataset size, GPU memory and validation results.

---

## 11. Plan the train/validation split

Create the split from Trainer.

The validation set is important because it will be used to assess training quality. Avoid manually moving files after the split has been finalized.

Once MIIRAG creates an adaptation handoff later, its feedback membership is intentionally frozen for provenance and reproducibility.

---

## 12. Choose the initial checkpoint

For V0, choose or download a compatible YOLO11 Segmentation base checkpoint offered by Trainer.

For a smoke test, the Nano checkpoint is the easiest starting point.

Do not use a detection-only checkpoint for a segmentation training run.

---

## 13. Create the immutable training snapshot

Continue through Trainer's preparation stages:

1. Finalize the snapshot specification.
2. Materialize/create the snapshot.
3. Verify the snapshot.
4. Run the local dry run.

The dry run should succeed before real training starts. It catches dataset, checkpoint and execution problems without committing to a full training run.

---

## 14. Start real V0 training

Start training from Trainer and wait for it to complete.

Do not close the application or terminate the training process while the run is active.

When complete, open **Trainer -> Training Runs** and inspect:

- completed status;
- training curves;
- final metrics;
- best checkpoint;
- last checkpoint;
- model/task information;
- run provenance.

Choose a completed, healthy run for V0.

---

# PART C - REGISTER V0 IN MIIRAG

## 15. Register the baseline

Open **MIIRAG Human Loop -> Overview**.

If no baseline is registered, the page will direct you to train a baseline in Trainer and will show eligible completed Trainer runs.

1. Find the completed YOLO11 Segmentation run you want to use.
2. Click **Use as V0**.
3. Confirm the operation.

MIIRAG registers this model as the active baseline for the model family and preserves its Trainer provenance.

### Confirmation

After registration, verify that:

- the Overview lifecycle shows the baseline step as complete;
- V0 appears in **Human Loop -> Models**;
- V0 is marked active;
- the active model can be loaded for annotation.

---

# PART D - CONFIGURE THE HUMAN LOOP

## 16. Configure feedback policy

Open **MIIRAG Human Loop -> Settings**.

For the first test, configure:

- **Human Loop:** enabled
- **Eligible outcomes:** Accepted, Corrected, Redrawn as appropriate for your protocol
- **Feedback threshold:** use a small number such as 5 for a smoke test; use a scientifically justified larger threshold for real experiments
- **Minimum corrected/redrawn evidence:** set according to your experiment
- **Human promotion requirement:** keep enabled for the normal supervised workflow

### Outcome meanings

- **Accepted:** the model proposal was kept as the final annotation.
- **Corrected:** the proposal was edited and then saved.
- **Redrawn:** the proposal was substantially replaced by the human annotation.
- **Rejected:** the proposal was unacceptable and no replacement geometry was supplied.

Rejected cases are retained as negative/error evidence. They are not positive segmentation targets unless replacement geometry exists through the supported workflow.

Save the settings.

---

# PART E - USE V0 AND COLLECT FEEDBACK

## 17. Open Annotator and use V0

Go to **Annotator**.

For each image that you want to review:

1. Make sure the active MIIRAG V0 is loaded.
2. Click **Detect**.
3. Wait for V0 to generate its prediction.
4. Inspect the prediction carefully.
5. If correct, keep it.
6. If partly wrong, edit it.
7. If necessary, redraw the annotation.
8. If the proposal is unusable and should not become a positive target, reject it according to the Human Loop workflow.
9. Save the final annotation/review.
10. Move to the next image and repeat.

Do not simply click Accept to reach the threshold faster. The feedback dataset is only useful when the human decisions are trustworthy.

---

## 18. Monitor feedback

Return to **MIIRAG Human Loop -> Feedback**.

You should see lifetime feedback analytics for the active model, including:

- total reviews;
- Accepted count/rate;
- Corrected count/rate;
- Redrawn count/rate;
- Rejected count/rate;
- median review time when available;
- recent review records.

The Overview page also shows progress toward the **current feedback threshold**, for example `3 / 5`.

These are two different concepts:

- **Feedback analytics** = history for the active model.
- **Threshold progress** = feedback eligible for the current adaptation cycle.

Continue reviewing until the current cycle reports that the feedback threshold is ready.

---

# PART F - PREPARE THE ENHANCED MODEL (V1)

## 19. Prepare V1 in Trainer

Once the threshold is reached, **MIIRAG Human Loop -> Overview** changes its recommended action.

Click **Prepare V1 in Trainer** once.

MIIRAG will automatically:

1. freeze the eligible feedback batch;
2. freeze its train/validation membership;
3. record the exact active V0 parent version;
4. create/verify the parent checkpoint reference for Trainer;
5. create the Human Loop handoff;
6. open Trainer with that handoff context.

This is important: MIIRAG prepares the adaptation evidence and lineage, but **Trainer performs the actual training**.

---

## 20. Train V1 from the feedback

In Trainer, follow the Human Loop handoff.

Use:

- **YOLO11 Segmentation**;
- the prepared Human Loop feedback dataset/source;
- all images belonging to the prepared handoff;
- the checkpoint explicitly labelled **MIIRAG parent**.

Do not substitute another pretrained checkpoint. V1 must be fine-tuned from the exact V0 parent frozen by the handoff, otherwise MIIRAG will reject the candidate attachment.

Choose the V1 execution parameters in Trainer:

- epochs;
- image size;
- batch size;
- device;
- workers;
- AMP and other supported parameters.

Then repeat the normal Trainer stages:

1. validate the draft;
2. confirm the frozen split/data context;
3. finalize the snapshot;
4. create the snapshot;
5. verify it;
6. run the dry run;
7. start real training;
8. wait for completion;
9. inspect curves, metrics and checkpoints.

---

# PART G - ATTACH AND EVALUATE V1

## 21. Attach the completed V1 run

Return to **MIIRAG Human Loop -> Overview**.

In the pending adaptation/handoff section:

1. choose the completed Trainer run created from the Human Loop handoff;
2. click **Use as V1**;
3. confirm.

MIIRAG validates the parent lineage. A run that was trained from a different checkpoint should not be accepted as the candidate for this cycle.

V1 is now a **candidate**, not yet the active model.

---

## 22. Evaluate V1 against V0

Click **Evaluate V1** when it becomes available.

Wait for the evaluation job to finish.

The evaluation compares V1 with its V0 parent under the configured rules and records, for each rule:

- V0 value;
- V1 value;
- improvement/difference;
- pass/fail.

Training completion alone must never activate V1 automatically.

---

# PART H - HUMAN PREVIEW AND PROMOTION

## 23. Preview V1 in Annotator

If V1 passes the evaluation gate, click **Preview V1 in Annotator**.

This is a temporary inspection mode.

1. Test V1 on representative images.
2. Inspect whether its predictions are genuinely improved.
3. Check for new failure modes, not only average quality.
4. Return to MIIRAG Human Loop when finished.

Preview does **not** promote V1. Before explicit promotion, V0 remains the registered active model and is restored when leaving preview as designed.

---

## 24. Make the decision

After evaluation and preview, choose one of the supported actions.

### Promote V1

Use **Promote V1** when the candidate passed the gate and human inspection is satisfactory.

V1 becomes active. V0 is preserved in model history rather than overwritten.

### Keep V0 / Reject V1

Use this when V1 is not good enough. V0 remains active and the candidate history is preserved.

### Rollback later

If a promoted model later proves undesirable, use **Human Loop -> Models -> Rollback** to reactivate a previous superseded model.

---

# PART I - VERIFY THE COMPLETE LOOP

## 25. Final acceptance checklist

A fresh-user end-to-end run is successful when all of the following are true:

- [ ] Repository cloned on the correct branch.
- [ ] `bootstrap-windows.ps1` completes successfully.
- [ ] Application starts with `python -m miirag start` or `run.bat --web`.
- [ ] Dataset loads in Setup.
- [ ] Trainer can validate the selected training data.
- [ ] A V0 snapshot and dry run succeed.
- [ ] V0 real training completes.
- [ ] V0 can be registered with **Use as V0**.
- [ ] V0 predictions run in Annotator.
- [ ] Human feedback is persisted and appears in Feedback analytics.
- [ ] Current-cycle threshold progress increases correctly.
- [ ] Threshold becomes ready after enough eligible reviews.
- [ ] **Prepare V1 in Trainer** creates a Human Loop handoff.
- [ ] V1 uses the exact **MIIRAG parent** checkpoint.
- [ ] V1 real training completes.
- [ ] The completed run can be attached with **Use as V1**.
- [ ] V1 evaluation completes.
- [ ] Candidate preview works without silently promoting V1.
- [ ] Promotion or rejection is an explicit human decision.
- [ ] Models tab preserves V0/V1 history and provenance.
- [ ] Restarting the application preserves Trainer runs and MIIRAG model history.

---

# PART J - TROUBLESHOOTING

## 26. `uv` is not recognized

Close PowerShell, reopen it, return to the repository folder and run the bootstrap again.

If needed in the current session:

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv --version
```

---

## 27. Node/npm is missing

Install the current **Node.js LTS** release, then close and reopen PowerShell.

Check:

```powershell
node --version
npm --version
```

Then rerun:

```powershell
powershell -ExecutionPolicy Bypass -File .\bootstrap-windows.ps1
```

---

## 28. The app opens but Trainer/Human Loop has no dataset

Return to **Setup**, select the dataset folder and click **Load**.

Setup is the single source of truth for the dataset used by the UI.

---

## 29. V0 does not appear in Human Loop

Make sure the Trainer run:

- completed successfully;
- is YOLO11 Segmentation for the supported MIIRAG path;
- has verified checkpoints/results;
- belongs to the currently loaded dataset context.

Then reopen Human Loop Overview.

---

## 30. Feedback counter does not increase

Check that:

- Human Loop is enabled;
- V0 is the active registered MIIRAG model;
- predictions are generated from the active V0, not an unrelated model;
- the review is actually saved;
- the outcome is eligible under the current policy when you expect it to count toward the threshold.

Remember that lifetime Feedback analytics and current-cycle threshold progress are intentionally different values.

---

## 31. V1 cannot be attached

The most important check is the parent checkpoint.

V1 must have been trained from the checkpoint labelled **MIIRAG parent** for the exact pending handoff. If a generic pretrained YOLO checkpoint or a different V0 checkpoint was used, the run should be rejected by lineage validation.

---

## 32. Training is too slow

First prove the workflow with:

- a small image subset;
- YOLO11 Nano Segmentation;
- 1-2 epochs;
- conservative image size and batch size.

Then scale up once the complete loop is proven.

A smoke test validates integration, not scientific model quality.

---

# Short version to remember

**Setup** loads the dataset.  
**Trainer** trains V0.  
**Human Loop** registers V0 and defines feedback policy.  
**Annotator** uses V0 and captures human corrections.  
**Human Loop** freezes an eligible feedback batch.  
**Trainer** fine-tunes the exact V0 parent into V1.  
**Human Loop** attaches, evaluates and previews V1.  
**A human explicitly decides whether to promote V1.**
