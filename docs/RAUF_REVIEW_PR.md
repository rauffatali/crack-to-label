# Human Loop + Trainer integration — Rauf review/testing package

## Purpose — review/testing snapshot only

This package is provided so Rauf can test the current Human Loop + Trainer work and leave feedback directly in an upstream pull request.

**It is not intended as a request to merge the branch into the upstream working branch at this stage.** Ongoing development remains in `NTinkicht/crack-to-label_Team3`. The upstream PR is a review/testing channel.

### Source / target

- Source of current development: `NTinkicht/crack-to-label_Team3:miirag-trainer-integration`
- Intended review target: `rauffatali/crack-to-label:feature/feedback-driven-annotation`

## Included features

1. **End-to-end Trainer + Human Loop workflow** — Setup -> Trainer V0 -> V0 registration -> Annotator feedback -> frozen feedback batch -> Trainer V1 -> evaluation -> preview -> promotion/rejection -> rollback.
2. **Full Trainer execution path** — task/model selection, data source, image selection, validation, hardware recommendations, split planning, checkpoint selection/download, immutable snapshots, dry run, real training, persistent runs/metrics/checkpoints.
3. **V0 registration from completed Trainer runs** with Trainer provenance and lineage preservation.
4. **Human Loop campaigns and threshold tracking** with active-campaign-scoped workflow counts.
5. **Annotator review outcomes** — Accepted, Corrected, Redrawn and Rejected.
6. **Rejected feedback as negative training evidence**, while valid retained human geometry is preserved rather than erased.
7. **Multi-class Human Loop adaptation**, removing the former single-foreground-class restriction and preserving YOLO class mappings.
8. **Safe recovery of blank polygon labels** only when the class is deterministic from existing evidence; ambiguous multi-class cases fail rather than guess.
9. **Frozen feedback batches and reproducible lineage** — feedback membership, train/validation membership and exact V0 parent are frozen before adaptation.
10. **Exact-parent V1 fine-tuning** through the checkpoint labelled `MIIRAG parent`.
11. **V1 candidate lifecycle** — attach, lineage validation, V0/V1 evaluation, Annotator preview, explicit promotion/rejection and rollback.
12. **Consistent Human Loop feedback counters** between Overview and the authoritative active campaign state.
13. **Human Loop UI naming/navigation** — top navigation renamed from MIIRAG to Human Loop and routed to `/human-loop`.
14. **Fresh Windows deployment** — `bootstrap-windows.ps1` and `bootstrap-windows.bat`.
15. **Fresh-user end-to-end guide** — `docs/FRESH_USER_DEPLOYMENT_AND_HUMAN_LOOP_GUIDE.md`.

The currently proven Human Loop adaptation path is **YOLO11 Segmentation**.

## How to test

```powershell
cd $HOME\Documents
git clone https://github.com/NTinkicht/crack-to-label_Team3.git
cd crack-to-label_Team3
git checkout miirag-trainer-integration
git pull origin miirag-trainer-integration
```

Then double-click `bootstrap-windows.bat`, or run:

```powershell
powershell -ExecutionPolicy Bypass -File .\bootstrap-windows.ps1
```

Launch with:

```powershell
run.bat --web
```

or:

```powershell
.\.venv\Scripts\python.exe -m miirag start
```

### Suggested functional test

1. Open Setup and load a segmentation dataset.
2. Train a small YOLO11 Segmentation V0 in Trainer, including validation, snapshot verification and dry run.
3. In Human Loop -> Overview, register the completed run with **Use as V0**.
4. Configure a small test feedback threshold, e.g. 5.
5. In Annotator, run V0 and save a mixture of Accepted/Corrected/Redrawn/Rejected reviews.
6. Confirm current-cycle threshold progress is consistent across the workflow.
7. Click **Prepare V1 in Trainer**.
8. Train from the prepared feedback using the exact **MIIRAG parent** checkpoint.
9. Return to Human Loop and attach the completed run with **Use as V1**.
10. Run **Evaluate V1**.
11. Preview V1 in Annotator.
12. Explicitly choose **Promote V1** or **Keep V0 / Reject V1**.
13. Verify model history and rollback.

## Review focus

Feedback would be especially useful on:

- correctness of the complete V0 -> feedback -> V1 lifecycle;
- separation of Trainer vs Human Loop responsibilities;
- feedback outcome semantics;
- active-campaign threshold counting;
- V0/V1 lineage and exact-parent enforcement;
- multi-class feedback adaptation;
- Human Loop/Annotator usability;
- fresh Windows deployment;
- edge cases encountered during testing.

## About `feature/trainer-unlock-execution`

`feature/trainer-unlock-execution` was an internal implementation branch used while enabling and integrating Trainer execution. It is no longer the branch Rauf needs to test. The relevant Trainer/Human Loop work is consolidated in `miirag-trainer-integration`, which is the source branch intended for the upstream review PR.
