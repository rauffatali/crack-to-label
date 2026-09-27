"""Snapshot-bound configuration for reproducible real Trainer execution.

READY snapshots already contain verified ``parameters.json`` and
``checkpoint_reference.json`` documents.  Real-training callers must use those
sealed values instead of mutable browser/draft state.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .local_execution import LocalExecutionError
from .snapshot_materialization import SnapshotMaterializationError, contained_path


def load_snapshot_execution_configuration(
    *,
    snapshot_dir: Path,
    snapshot_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the bounded execution configuration sealed into a READY snapshot."""
    try:
        parameters_doc = json.loads(
            contained_path(snapshot_dir, "parameters.json", must_exist=True).read_text(
                encoding="utf-8"
            )
        )
        checkpoint_doc = json.loads(
            contained_path(
                snapshot_dir, "checkpoint_reference.json", must_exist=True
            ).read_text(encoding="utf-8")
        )
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        SnapshotMaterializationError,
    ) as exc:
        raise LocalExecutionError(
            "SNAPSHOT_EXECUTION_CONFIG_UNAVAILABLE",
            "The immutable snapshot execution configuration is unavailable.",
        ) from exc

    parameters = parameters_doc.get("parameters")
    checkpoint_reference_id = checkpoint_doc.get("registry_id")
    if not isinstance(parameters, Mapping) or not parameters:
        raise LocalExecutionError(
            "SNAPSHOT_EXECUTION_CONFIG_UNAVAILABLE",
            "The immutable snapshot does not contain frozen training parameters.",
        )
    if not isinstance(checkpoint_reference_id, str) or not checkpoint_reference_id:
        raise LocalExecutionError(
            "SNAPSHOT_EXECUTION_CONFIG_UNAVAILABLE",
            "The immutable snapshot does not contain a frozen base checkpoint reference.",
        )

    return {
        "schema_version": 1,
        "snapshot_id": str(snapshot_record.get("snapshot_id") or ""),
        "specification_digest": str(
            snapshot_record.get("specification_digest") or ""
        ),
        "model_family_id": str(snapshot_record.get("model_family_id") or ""),
        "training_adapter_id": str(
            snapshot_record.get("training_adapter_id") or ""
        ),
        "parameters": dict(parameters),
        "checkpoint_reference_id": checkpoint_reference_id,
        "checkpoint": {
            key: checkpoint_doc.get(key)
            for key in (
                "display_name",
                "family_id",
                "model_size",
                "sha256",
                "trust_category",
                "availability_status",
                "compatibility_status",
                "checksum_status",
            )
            if checkpoint_doc.get(key) is not None
        },
    }
