#!/usr/bin/env python
"""Train, evaluate and register the first MIIRAG YOLO segmentation baseline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.miirag.baseline_training import (  # noqa: E402
    BaselineTrainingSpec,
    train_and_register_baseline,
)
from core.miirag.lifecycle import ModelVersionRegistry  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train V0 on the prepared YOLO dataset, evaluate best.pt on validation and "
            "the untouched test split, then register the successful checkpoint as active."
        )
    )
    parser.add_argument("dataset", type=Path, help="Extracted EdmCrack600 dataset root")
    parser.add_argument(
        "--version",
        default="edmcrack600-yolo11n-seg-v0",
        help="MIIRAG model version identifier",
    )
    parser.add_argument(
        "--model",
        default="yolo11n-seg.pt",
        help="Ultralytics pretrained segmentation checkpoint (default: yolo11n-seg.pt)",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Training/evaluation image size")
    parser.add_argument("--batch", type=int, default=None, help="Optional batch size")
    parser.add_argument(
        "--device",
        default=None,
        help="Ultralytics device, e.g. 0, cpu, mps. Omit for automatic selection.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Data-loader workers. Default 0 is conservative on Windows.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Training random seed")
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=None,
        help="Prepared YOLO directory (default: <dataset>/output/miirag/v0_yolo_seg)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Training project directory (default: <dataset>/output/miirag/training)",
    )
    parser.add_argument(
        "--registry-dir",
        type=Path,
        default=None,
        help=(
            "Model registry directory. Default: <dataset>/output/miirag/models. "
            "Use an isolated directory for disposable smoke tests."
        ),
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    dataset = args.dataset.expanduser().resolve()
    prepared = (
        args.prepared_dir.expanduser().resolve()
        if args.prepared_dir is not None
        else dataset / "output" / "miirag" / "v0_yolo_seg"
    )
    output = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else dataset / "output" / "miirag" / "training"
    )
    registry_dir = (
        args.registry_dir.expanduser().resolve()
        if args.registry_dir is not None
        else dataset / "output" / "miirag" / "models"
    )

    spec = BaselineTrainingSpec(
        version_id=args.version,
        pretrained_checkpoint=args.model,
        data_config=prepared / "data.yaml",
        preparation_report=prepared / "preparation_report.json",
        output_dir=output,
        epochs=args.epochs,
        image_size=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        seed=args.seed,
        workers=args.workers,
    )
    registry = ModelVersionRegistry(registry_dir)
    outcome = train_and_register_baseline(spec, registry)

    print(f"V0 registered:       {outcome.registry_entry.version_id}")
    print(f"Registry:            {registry_dir / 'model_registry.json'}")
    print(f"Checkpoint:          {outcome.checkpoint_path}")
    print(f"Baseline report:     {outcome.report_path}")
    print("Validation metrics:")
    for key, value in sorted(outcome.validation_metrics.items()):
        print(f"  {key}: {value:.6f}")
    print("Untouched-test metrics:")
    for key, value in sorted(outcome.test_metrics.items()):
        print(f"  {key}: {value:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
