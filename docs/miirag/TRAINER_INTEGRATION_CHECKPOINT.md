# Trainer structural integration checkpoint

Status: **Step 2 complete — task-extensible Trainer + YOLO11 Segmentation gate green.**

The standalone Trainer framework is integrated on `miirag-trainer-integration` while `miirag-human-loop` remains the known-good MIIRAG reference branch. Step 2 extends the same Trainer workspace from YOLO11 Detection to YOLO11 Segmentation without redirecting MIIRAG V0/V1 training yet.

## Preserved integration boundaries

- Trainer and MIIRAG routes are both mounted.
- Trainer and MIIRAG toolbar entries are both retained.
- MIIRAG feedback capture middleware is retained.
- Trainer startup/shutdown execution reconciliation is retained.
- MIIRAG PyYAML and Trainer psutil dependencies are both retained.
- `.miirag/` and `.crack_to_label_training/` remain machine-local/ignored.
- Existing MIIRAG direct V0/V1 training paths remain the reference/rollback implementation.
- YOLO11 Detection remains a distinct operational Trainer family.
- `miirag-human-loop` remains the known-good pre-Trainer-routing branch.

## Step 2 operational families

The Trainer now exposes two local Ultralytics training families:

- `yolo11-detection` with `ultralytics-yolo-detection`;
- `yolo11-segmentation` with `ultralytics-yolo-segmentation`.

Family/task dispatch is selected from the frozen training family rather than by creating a second Segmentation application. The historical real-execution mode identifier `ultralytics-detection-training-v1` is intentionally retained for backward compatibility and must not be used to infer the actual task.

## Segmentation geometry contract

Step 2 preserves segmentation geometry end to end:

- explicit polygons remain polygons;
- strict single-class binary masks are deterministically converted to contours;
- disconnected foreground regions may become multiple deterministic segmentation instances;
- box-only inputs are rejected for the segmentation family;
- ambiguous multi-value or multi-color masks are rejected rather than silently thresholded;
- segmentation snapshot objects use `polygon_xy_pixels` and never `bbox_xyxy_pixels`.

EdmCrack600-style single-class binary masks therefore remain suitable for the later standalone Trainer validation without being reduced to bounding boxes.

## Immutable segmentation snapshot and execution

The segmentation snapshot specification freezes the selected source identities and hashes, deterministic split membership, class-map identity, segmentation instance counts, conversion policy and base-checkpoint identity. The physical snapshot is exported to Ultralytics segmentation rows only after this immutable boundary.

Segmentation local training reuses the existing durable Trainer safety model:

- authenticated isolated worker;
- exclusive training lease;
- inference-unload coordination;
- CPU/CUDA/MPS preflight;
- cancellation and restart reconciliation;
- structured events and bounded logs;
- artifact verification before successful completion;
- no automatic Model Lake registration or activation.

The Ultralytics worker loads with `task="segment"`. For segmentation, the Trainer's generic quality keys represent mask precision, mask recall, mask mAP50 and mask mAP50-95; `seg_loss` is also surfaced in the task-aware training UI.

## Checkpoint workflow

Segmentation has its own checkpoint catalog:

- `yolo11n-seg.pt`
- `yolo11s-seg.pt`
- `yolo11m-seg.pt`

Nano and Small support explicit app-owned acquisition with HTTPS host allowlisting, bounded download size, `.part` staging, cancellation, local SHA-256 calculation and atomic no-overwrite promotion. The training worker itself remains offline.

The shared browser flow now supports Segmentation checkpoint discovery and acquisition. Cancellation is family-aware. Older one-argument clients are supported only when the backend can uniquely identify the matching active family; if Detection and Segmentation both have an active matching transfer, cancellation fails closed with `CHECKPOINT_ACQUISITION_FAMILY_REQUIRED` rather than guessing.

## Step 2 CI acceptance

GitHub Actions Run **235** passed the complete portable integration gate on the latest Step 2 code head:

- MIIRAG unit tests: passed (171 tests).
- Step 2A Segmentation planning: passed.
- Step 2B Segmentation geometry: passed.
- Step 2B immutable Segmentation snapshot specification: passed.
- Step 2B Segmentation snapshot materialization: passed.
- Step 2C durable local Segmentation training: passed.
- Step 2D Segmentation checkpoint acquisition/cancellation: passed.
- Legacy Trainer foundation/readiness regressions: passed.
- Legacy execution/worker regressions: passed.
- Legacy snapshot regressions: passed.
- Legacy Ultralytics Detection regressions: passed.
- Full hermetic Trainer unit/checkpoint/contract suite: passed.
- MIIRAG + Trainer Python compilation: passed.
- Combined frontend `npm ci` and TypeScript/Vite production build: passed.
- Trainer launcher lifecycle tests: passed.

Trainer test modules run in fresh Python processes in portable CI so backend singleton state from one API test cannot contaminate unrelated modules. The original tests remain available for platform-specific acceptance.

The Step 2 execution regression also proves a controlled failure path: an invalid local segmentation checkpoint fails inside the authenticated worker, reaches a safe terminal run state, releases the training lease and does not register or activate a model.

## Platform-specific acceptance boundary

The repository's broader checkpoint-trust policy tests remain unchanged. They are full-workstation audits that inspect the Windows `.venv`, CUDA PyTorch and optional CTK/SAM/RF-DETR/Transformers installations, so they are not part of the portable Linux gate.

The original Windows-specific Trainer process/diagnostic regressions also remain unchanged. Real Windows validation is still required before claiming full Windows/CUDA platform acceptance.

## What Step 2 does not claim

Step 2 proves the Trainer architecture and execution plumbing. It does not yet claim:

- a completed real EdmCrack600 training run through standalone Trainer;
- metric equivalence with the existing MIIRAG V0 baseline;
- MIIRAG V0/V1 routing through Trainer;
- final Windows/CUDA workstation acceptance;
- scientific improvement from Human-in-the-Loop feedback.

## Next implementation phase

**Step 3:** use the standalone Trainer with the controlled EdmCrack600 workflow for the first real YOLO11 Segmentation end-to-end training validation. MIIRAG V0/V1 stays on its existing direct path during this validation. Only after standalone Trainer parity is demonstrated should MIIRAG training be redirected.

Do not merge `miirag-trainer-integration` back into `miirag-human-loop` yet. The integration branch remains the controlled development branch for the Step 3 validation and later MIIRAG routing work.
