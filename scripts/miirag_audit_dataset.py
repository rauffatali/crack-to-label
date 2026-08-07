#!/usr/bin/env python3
"""Audit an extracted MIIRAG image-mask dataset and write a JSON report.

Example:
    python scripts/miirag_audit_dataset.py D:/datasets/EdmCrack600 \
        --output D:/datasets/EdmCrack600/miirag_audit.json

The command never modifies or renames source data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow direct execution from the repository root without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.miirag.dataset_audit import audit_dataset, write_audit_report  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for the dataset audit utility."""

    parser = argparse.ArgumentParser(
        description=(
            "Audit a Crack-to-Label image-mask dataset without modifying it. "
            "The generated JSON report is small enough to share or version."
        )
    )
    parser.add_argument("dataset", help="Path to the extracted dataset root.")
    parser.add_argument(
        "--output",
        help=(
            "JSON report path. Defaults to <dataset>/output/miirag/"
            "dataset_audit.json."
        ),
    )
    parser.add_argument(
        "--skip-dimensions",
        action="store_true",
        help="Skip Pillow dimension checks for a faster inventory-only audit.",
    )
    parser.add_argument(
        "--verify-files",
        action="store_true",
        help="Ask Pillow to verify each paired image and mask; slower on large datasets.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 2 when the report is not ready for a frozen split.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the audit and print the meeting-relevant summary to stdout."""

    args = build_parser().parse_args(argv)
    dataset_root = Path(args.dataset).expanduser().resolve()
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else dataset_root / "output" / "miirag" / "dataset_audit.json"
    )

    try:
        report = audit_dataset(
            dataset_root,
            inspect_dimensions=not args.skip_dimensions,
            verify_files=args.verify_files,
        )
        destination = write_audit_report(report, output)
    except Exception as exc:
        print(f"MIIRAG dataset audit failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    print("MIIRAG dataset audit complete")
    print(f"  Dataset: {report['dataset_root']}")
    print(f"  Images: {summary['image_count']}")
    print(f"  Mask images: {summary['mask_image_count']}")
    print(f"  Paired: {summary['paired_count']}")
    print(f"  Missing masks: {summary['missing_mask_count']}")
    print(f"  Orphan masks: {summary['orphan_mask_count']}")
    print(f"  Dimension mismatches: {summary['dimension_mismatch_count']}")
    print(f"  Unreadable files: {summary['unreadable_file_count']}")
    print(f"  Ready for split: {summary['ready_for_split']}")
    print(f"  Inventory digest: {report['inventory_digest']}")
    print(f"  Report: {destination}")

    if args.strict and not summary["ready_for_split"]:
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
