#!/usr/bin/env python
"""Inspect EdmCrack600 mask pixel semantics before training conversion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.miirag.mask_semantics import (  # noqa: E402
    inspect_mask_semantics,
    write_mask_semantics_report,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile mask colors/background/foreground coverage for MIIRAG conversion."
    )
    parser.add_argument("dataset", type=Path, help="Extracted dataset root")
    parser.add_argument(
        "--audit-report",
        type=Path,
        default=None,
        help="Path to dataset_audit.json (default: <dataset>/output/miirag/dataset_audit.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: <dataset>/output/miirag/mask_semantics.json)",
    )
    parser.add_argument(
        "--max-colors",
        type=int,
        default=256,
        help="Maximum discrete colors accepted per mask before flagging it (default: 256)",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    dataset = args.dataset.expanduser().resolve()
    audit_path = (
        args.audit_report.expanduser().resolve()
        if args.audit_report is not None
        else dataset / "output" / "miirag" / "dataset_audit.json"
    )
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else dataset / "output" / "miirag" / "mask_semantics.json"
    )

    with audit_path.open("r", encoding="utf-8") as handle:
        audit = json.load(handle)

    report = inspect_mask_semantics(dataset, audit, max_colors=args.max_colors)
    destination = write_mask_semantics_report(report, output)
    summary = report["summary"]

    print(f"Mask semantics report: {destination}")
    print(f"Masks:               {summary['mask_count']}")
    print(f"Unreadable:           {summary['unreadable_count']}")
    print(f"High-color masks:     {summary['high_color_mask_count']}")
    print(f"Ready for conversion: {summary['ready_for_conversion']}")
    print(f"Modes:                {report['mode_counts']}")
    print(f"Unique colors:        {report['unique_color_count_histogram']}")
    print(f"Foreground ratio:     {report['foreground_ratio']}")
    return 0 if summary["ready_for_conversion"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
