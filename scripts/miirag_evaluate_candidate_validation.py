#!/usr/bin/env python
"""Compare one MIIRAG candidate with active V0 on frozen baseline validation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.miirag.candidate_validation import (  # noqa: E402
    CandidateValidationSpec,
    evaluate_candidate_validation,
)
from core.miirag.service import HumanLoopService  # noqa: E402


DEFAULT_BASELINE_VERSION = "edmcrack600-yolo11n-seg-v0"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a registered MIIRAG candidate on the exact frozen baseline "
            "validation split and compare it with V0 raster IoU/Dice metrics. "
            "This command never evaluates the protected test split and never "
            "promotes or rejects a model."
        )
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--candidate-version", required=True)
    parser.add_argument("--baseline-version", default=DEFAULT_BASELINE_VERSION)
    parser.add_argument("--baseline-mask-report", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--mask-semantics", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> int:
    args = _parser().parse_args()
    dataset = args.dataset.expanduser().resolve()
    miirag_root = dataset / "output" / "miirag"
    service = HumanLoopService(miirag_root)

    baseline_mask_report = (
        args.baseline_mask_report.expanduser().resolve()
        if args.baseline_mask_report is not None
        else miirag_root
        / "training"
        / args.baseline_version
        / "miirag_mask_metrics.json"
    )
    split_manifest = (
        args.split_manifest.expanduser().resolve()
        if args.split_manifest is not None
        else REPO_ROOT
        / "docs"
        / "miirag"
        / "datasets"
        / "edmcrack600_baseline_split_v1.json"
    )
    mask_semantics = (
        args.mask_semantics.expanduser().resolve()
        if args.mask_semantics is not None
        else miirag_root / "mask_semantics.json"
    )
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else miirag_root
        / "training"
        / args.candidate_version
        / "miirag_candidate_validation.json"
    )

    print("MIIRAG candidate validation plan")
    print(f"  baseline report:   {baseline_mask_report}")
    print(f"  candidate version: {args.candidate_version}")
    print(f"  split:             {split_manifest}")
    print("  role:              validation only")
    print("  policy:            inherited from V0 mask metrics report")
    print(f"  device:            {args.device}")
    print("  protected test:    NOT EVALUATED")
    print("  promotion:         NOT EVALUATED")

    report = evaluate_candidate_validation(
        CandidateValidationSpec(
            dataset_root=dataset,
            candidate_version=args.candidate_version,
            baseline_mask_report=baseline_mask_report,
            split_manifest=split_manifest,
            mask_semantics_report=mask_semantics,
            output_path=output,
            device=args.device,
        ),
        service.model_registry,
    )

    baseline = report["baseline_validation"]
    candidate = report["candidate_validation"]
    delta = report["candidate_minus_baseline"]

    print("\nCandidate validation completed")
    print(f"Report: {output}")
    print(f"Baseline:  {report['baseline_version']}")
    print(f"Candidate: {report['candidate_version']}")
    print(f"Images:    {report['validation_image_count']}")
    for key, label in (
        ("mean_iou", "Mean IoU"),
        ("global_iou", "Global IoU"),
        ("mean_dice", "Mean Dice"),
        ("global_dice", "Global Dice"),
        ("mean_pixel_precision", "Pixel precision"),
        ("mean_pixel_recall", "Pixel recall"),
    ):
        if key in baseline and key in candidate:
            print(
                f"{label:16} V0={float(baseline[key]):.6f} "
                f"V1={float(candidate[key]):.6f} "
                f"delta={float(delta[key]):+.6f}"
            )
    if "zero_prediction_count" in delta:
        print(
            "Zero predicts    "
            f"V0={int(baseline['zero_prediction_count'])} "
            f"V1={int(candidate['zero_prediction_count'])} "
            f"delta={int(delta['zero_prediction_count']):+d}"
        )
    print("\nDecision: NOT EVALUATED - integration validation comparison only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
