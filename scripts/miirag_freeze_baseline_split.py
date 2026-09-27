#!/usr/bin/env python
"""Freeze a reproducible MIIRAG baseline split from a dataset audit JSON."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.miirag.baseline_split import build_baseline_manifest_from_audit  # noqa: E402
from core.miirag.splits import DatasetSplitConfig, save_split_manifest  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create an immutable MIIRAG train/validation/untouched-test split "
            "from a clean dataset_audit.json report."
        )
    )
    parser.add_argument("audit_report", type=Path, help="Path to dataset_audit.json")
    parser.add_argument("output", type=Path, help="Destination split manifest JSON")
    parser.add_argument("--train", type=float, default=0.70, help="Training fraction (default: 0.70)")
    parser.add_argument("--validation", type=float, default=0.15, help="Validation fraction (default: 0.15)")
    parser.add_argument("--test", type=float, default=0.15, help="Untouched-test fraction (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed (default: 42)")
    return parser


def main() -> int:
    args = _parser().parse_args()
    with args.audit_report.expanduser().open("r", encoding="utf-8") as handle:
        report = json.load(handle)

    config = DatasetSplitConfig(
        train_fraction=args.train,
        validation_fraction=args.validation,
        test_fraction=args.test,
        seed=args.seed,
    )
    manifest = build_baseline_manifest_from_audit(
        report,
        config,
        created_at=datetime.now(timezone.utc),
    )
    destination = save_split_manifest(args.output, manifest)

    print(f"Split manifest: {destination.resolve()}")
    print(f"Source images: {manifest.source_count}")
    print(f"Training:      {len(manifest.train)}")
    print(f"Validation:    {len(manifest.validation)}")
    print(f"Untouched test:{len(manifest.test)}")
    print(f"Seed:          {manifest.config.seed}")
    print(f"Source digest: {manifest.source_digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
