# Trainer structural integration checkpoint

Status: **Step 1 complete — structural integration gate green.**

The standalone Trainer framework from `feature/trainer-device-recommendation-ahmad` has been merged into `miirag-trainer-integration` without changing the known-good `miirag-human-loop` branch.

## Preserved integration boundaries

- Trainer and MIIRAG routes are both mounted.
- Trainer and MIIRAG toolbar entries are both retained.
- MIIRAG feedback capture middleware is retained.
- Trainer startup/shutdown execution reconciliation is retained.
- MIIRAG PyYAML and Trainer psutil dependencies are both retained.
- `.miirag/` and `.crack_to_label_training/` remain machine-local/ignored.
- Existing MIIRAG direct V0/V1 training paths are intentionally still present as the reference/rollback implementation.
- Existing Trainer operational training remains YOLO11 detection only.
- `miirag-human-loop` remains the known-good pre-Trainer integration branch.

## Combined CI gate

GitHub Actions Run 135 passed the complete portable integration gate on Linux/Python 3.12/Node 24:

- MIIRAG unit tests: 171 passed.
- Trainer portable unit/checkpoint/contract suite: 140 passed; platform-specific Windows cases remain outside the Linux gate.
- MIIRAG + Trainer Python source compilation: passed.
- Combined frontend `npm ci`: passed.
- Combined TypeScript/Vite production build: passed.
- Trainer launcher lifecycle tests: passed.

The Trainer CI environment uses the validated runtime line used by the Trainer feature work (Torch 2.8.0 / Torchvision 0.23.0 and Ultralytics 8.4.2) with an OpenCV-compatible NumPy 1.x environment.

A previously non-hermetic Trainer checkpoint metadata test was made self-contained so a clean clone no longer requires a gitignored local `weights/yolo11n.pt` merely to validate metadata/hash behavior.

## Platform-specific acceptance boundary

The repository's broader checkpoint-trust policy tests are intentionally retained unchanged. They are full-workstation audits that inspect the Windows `.venv`, CUDA PyTorch and optional CTK/SAM/RF-DETR/Transformers installations; they are therefore not part of the portable Linux integration gate.

The original Windows-specific Trainer process/diagnostic regression tests are also retained unchanged. Real Windows validation remains required before claiming full Windows platform acceptance.

## Next implementation phase

Step 2 is to make the standalone Trainer genuinely task/model extensible and add **YOLO11 Segmentation** as the second operational training adapter while preserving YOLO11 Detection.

The Step 2 acceptance target is:

1. Trainer remains usable independently of MIIRAG.
2. A segmentation-compatible dataset is recognized without reducing masks/polygons to boxes.
3. `yolo11-segmentation` becomes an operational Trainer family with a dedicated segmentation adapter.
4. The Trainer can prepare an immutable segmentation snapshot/dataset, dry-run it, and execute Ultralytics segmentation training.
5. Hardware recommendation, progress events, metrics/graphs and checkpoint verification work for the segmentation task.
6. MIIRAG still uses its existing direct V0/V1 training path until standalone Trainer segmentation reaches parity.

Do not merge `miirag-trainer-integration` back into `miirag-human-loop` yet. The integration branch remains the controlled development branch for Step 2 and later routing work.
