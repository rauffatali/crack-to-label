#!/usr/bin/env python
"""Fine-tune one MIIRAG candidate from a frozen feedback batch.

The command is intentionally conservative: it resolves the currently active
registered YOLO segmentation checkpoint, verifies the immutable feedback batch
and split, consumes a prepared feedback ``data.yaml``, trains through the
registered MIIRAG adapter, and registers the result as ``candidate`` only.
Promotion remains a separate evaluation/manual-approval action.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.miirag.feedback_split import load_feedback_split_manifest  # noqa: E402
from core.miirag.service import HumanLoopService  # noqa: E402
from core.miirag.training import (  # noqa: E402
    CandidateTrainingCoordinator,
    CandidateTrainingSpec,
)


MODEL_FAMILY = "yolo-segmentation"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a MIIRAG YOLO segmentation candidate from one frozen "
            "feedback batch. The resulting model is registered as candidate only."
        )
    )
    parser.add_argument("dataset", type=Path, help="Loaded Crack-to-Label dataset root")
    parser.add_argument(
        "--split",
        type=Path,
        required=True,
        help="Persisted feedback train/validation split manifest",
    )
    parser.add_argument(
        "--candidate-version",
        required=True,
        help="New unique candidate version identifier",
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        default=None,
        help=(
            "Prepared feedback YOLO data.yaml. Default: "
            "<dataset>/output/miirag/feedback_datasets/<batch_id>/data.yaml"
        ),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Ultralytics data-loader workers; 0 is conservative on Windows",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Training project directory; default <dataset>/output/miirag/training",
    )
    return parser


def _find_batch(service: HumanLoopService, model_version: str, batch_id: str):
    matches = [
        batch
        for batch in service.feedback_store.frozen_batches(model_version)
        if batch.batch_id == batch_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one frozen batch '{batch_id}' for '{model_version}', "
            f"found {len(matches)}."
        )
    return matches[0]


def main() -> int:
    args = _parser().parse_args()
    dataset = args.dataset.expanduser().resolve()
    if not dataset.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset}")

    miirag_root = dataset / "output" / "miirag"
    service = HumanLoopService(miirag_root)
    active = service.model_registry.active(MODEL_FAMILY)
    if active is None:
        raise ValueError(f"No active '{MODEL_FAMILY}' model is registered.")

    split = load_feedback_split_manifest(args.split.expanduser().resolve())
    if split.model_version != active.version_id:
        raise ValueError(
            "Feedback split model version does not match the active model: "
            f"split={split.model_version}, active={active.version_id}."
        )

    batch = _find_batch(service, active.version_id, split.batch_id)
    split.verify_batch(batch)

    base_checkpoint = Path(active.checkpoint_path).expanduser().resolve()
    if not base_checkpoint.is_file():
        raise FileNotFoundError(f"Active checkpoint is missing: {base_checkpoint}")

    data_config = (
        args.data_config.expanduser().resolve()
        if args.data_config is not None
        else miirag_root / "feedback_datasets" / split.batch_id / "data.yaml"
    )
    if not data_config.is_file():
        raise FileNotFoundError(f"Prepared feedback data.yaml is missing: {data_config}")

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else miirag_root / "training"
    )

    spec = CandidateTrainingSpec(
        model_family=MODEL_FAMILY,
        candidate_version=args.candidate_version,
        parent_version=active.version_id,
        base_checkpoint=base_checkpoint,
        data_config=data_config,
        output_dir=output_dir,
        epochs=args.epochs,
        image_size=args.imgsz,
        batch_size=args.batch,
        learning_rate=args.lr0,
        device=args.device,
        extra_args={"workers": args.workers, "seed": args.seed},
    )

    coordinator = CandidateTrainingCoordinator(
        service.adapter_registry,
        service.model_registry,
    )

    print("MIIRAG candidate training plan")
    print(f"  active parent:     {active.version_id}")
    print(f"  base checkpoint:   {base_checkpoint}")
    print(f"  feedback batch:    {batch.batch_id}")
    print(f"  feedback train:    {len(split.train_session_ids)}")
    print(f"  feedback val:      {len(split.validation_session_ids)}")
    print(f"  data config:       {data_config}")
    print(f"  candidate version: {args.candidate_version}")
    print(f"  epochs:            {args.epochs}")
    print(f"  image size:        {args.imgsz}")
    print(f"  batch:             {args.batch}")
    print(f"  device:            {args.device}")
    print(f"  workers:           {args.workers}")
    print(f"  seed:              {args.seed}")
    print("  promotion:         DISABLED - candidate registration only")

    outcome = coordinator.train_candidate(spec, batch, split)

    print("\nCandidate training completed")
    print(f"Checkpoint: {outcome.training_result.candidate_checkpoint}")
    print("Registered model entry:")
    print(json.dumps(outcome.model_entry.to_dict(), indent=2, sort_keys=True))
    print("\nActive model remains unchanged until explicit evaluation/promotion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
