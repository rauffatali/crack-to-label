#!/usr/bin/env python
"""Evaluate the registered MIIRAG V0 checkpoint with pixel-level IoU/Dice."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.miirag.mask_metrics import (  # noqa: E402
    BaselineMaskEvaluationSpec,
    evaluate_baseline_masks,
)


DEFAULT_VERSION = "edmcrack600-yolo11n-seg-v0"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the MIIRAG V0 segmentation checkpoint against the original "
            "binary masks using fixed-threshold raster IoU/Dice metrics."
        )
    )
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--baseline-report", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--mask-semantics", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help=(
            "Evaluate only the validation role. Use this for development checks. "
            "The default evaluates validation and the untouched test once for reporting."
        ),
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    dataset = args.dataset_root.expanduser().resolve()
    training_dir = dataset / "output" / "miirag" / "training" / args.version

    baseline_report = args.baseline_report or training_dir / "miirag_baseline_report.json"
    split_manifest = args.split_manifest or (
        REPO_ROOT / "docs" / "miirag" / "datasets" / "edmcrack600_baseline_split_v1.json"
    )
    mask_semantics = args.mask_semantics or dataset / "output" / "miirag" / "mask_semantics.json"
    output = args.output or training_dir / "miirag_mask_metrics.json"
    roles = ("validation",) if args.validation_only else ("validation", "test")

    spec = BaselineMaskEvaluationSpec(
        dataset_root=dataset,
        baseline_report=baseline_report,
        split_manifest=split_manifest,
        mask_semantics_report=mask_semantics,
        output_path=output,
        confidence_threshold=args.conf,
        mask_threshold=args.mask_threshold,
        image_size=args.imgsz,
        device=args.device,
        roles=roles,
    )
    report = evaluate_baseline_masks(spec)

    print(f"MIIRAG mask metrics report: {output}")
    print(f"Version: {report['version_id']}")
    print(
        "Policy: conf={confidence_threshold}, mask={mask_threshold}, imgsz={image_size}, device={device}".format(
            **report["prediction_policy"]
        )
    )
    for role in report["roles_evaluated"]:
        metrics = report["roles"][role]
        print(f"{role.title()} ({metrics['image_count']} images):")
        print(f"  Mean IoU:       {metrics['mean_iou']:.6f}")
        print(f"  Global IoU:     {metrics['global_iou']:.6f}")
        print(f"  Mean Dice:      {metrics['mean_dice']:.6f}")
        print(f"  Global Dice:    {metrics['global_dice']:.6f}")
        print(f"  Zero predicts:  {metrics['zero_prediction_count']}")

    if "test" in report["roles_evaluated"]:
        print(
            "Untouched-test policy: reporting only. Do not use these results to tune "
            "confidence, mask thresholds, image size, training settings, or V1."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
