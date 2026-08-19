# Trainer structural integration checkpoint

The standalone Trainer framework from `feature/trainer-device-recommendation-ahmad` has been merged into `miirag-trainer-integration` without changing the known-good `miirag-human-loop` branch.

Current gate:

- Trainer and MIIRAG routes are both mounted.
- Trainer and MIIRAG toolbar entries are both retained.
- MIIRAG feedback capture middleware is retained.
- Trainer startup/shutdown execution reconciliation is retained.
- MIIRAG PyYAML and Trainer psutil dependencies are both retained.
- `.miirag/` and `.crack_to_label_training/` remain machine-local/ignored.
- Existing MIIRAG direct V0/V1 training paths are intentionally still present.
- Existing Trainer operational training remains YOLO11 detection only.
- YOLO11 segmentation Trainer support is the next implementation phase after the combined CI gate passes.

Do not merge this integration branch back into `miirag-human-loop` until standalone Trainer and existing MIIRAG behavior are both green under the combined test/build gate.
