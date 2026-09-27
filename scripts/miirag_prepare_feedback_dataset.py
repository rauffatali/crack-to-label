"""CLI for materializing a frozen MIIRAG feedback batch as YOLO segmentation data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.miirag.feedback_dataset import prepare_feedback_yolo_dataset  # noqa: E402
from core.miirag.feedback_split import load_feedback_split_manifest  # noqa: E402
from core.miirag.store import FeedbackStore  # noqa: E402


def _find_batch(store: FeedbackStore, model_version: str, batch_id: str):
    matches = [
        batch
        for batch in store.frozen_batches(model_version)
        if batch.batch_id == batch_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one frozen batch '{batch_id}' for '{model_version}', "
            f"found {len(matches)}."
        )
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare YOLO segmentation data from frozen MIIRAG feedback."
    )
    parser.add_argument("dataset", help="Loaded Crack-to-Label dataset root.")
    parser.add_argument(
        "--split",
        required=True,
        help="Persisted MIIRAG feedback train/validation split manifest.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory. Defaults below output/miirag/feedback_datasets/<batch_id>.",
    )
    parser.add_argument("--class-name", default="crack")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    dataset = Path(args.dataset).expanduser().resolve()
    miirag_root = dataset / "output" / "miirag"
    split = load_feedback_split_manifest(args.split)
    store = FeedbackStore(miirag_root / "feedback")
    batch = _find_batch(store, split.model_version, split.batch_id)
    split.verify_batch(batch)

    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else miirag_root / "feedback_datasets" / split.batch_id
    )
    report = prepare_feedback_yolo_dataset(
        dataset,
        store,
        batch,
        split,
        output,
        class_names=(args.class_name,),
        overwrite=args.overwrite,
    )
    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")
    print(f"YOLO data config: {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
