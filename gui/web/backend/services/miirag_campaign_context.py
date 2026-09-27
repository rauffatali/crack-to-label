"""Resolve model/campaign workspace independently from the loaded Annotator dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.project_config import resolve_project_config
from core.miirag.service import HumanLoopService
from ..session import get_session


def loaded_dataset_path() -> Path | None:
    value = getattr(get_session(), "dataset_path", None)
    if value is None:
        return None
    path = Path(value).expanduser().resolve(strict=False)
    return path if path.is_dir() else None


def experiment_dataset_path() -> Path | None:
    """Return the dataset that owns model lineage/campaign persistence.

    Project configuration remains the durable experiment anchor.  The dataset
    currently open in Annotator may change during a multi-dataset campaign.
    """
    try:
        config = resolve_project_config()
        raw = str(dict(config.get("dataset") or {}).get("path", "") or "").strip()
    except Exception:
        raw = ""
    if raw:
        path = Path(raw).expanduser().resolve(strict=False)
        if path.is_dir():
            return path
    return loaded_dataset_path()


def experiment_service() -> HumanLoopService | None:
    path = experiment_dataset_path()
    if path is None:
        return None
    return HumanLoopService(path / "output" / "miirag")


def campaign_store() -> ReviewCampaignStore | None:
    service = experiment_service()
    return None if service is None else ReviewCampaignStore(service.root)


def loaded_class_names() -> tuple[str, ...]:
    session = get_session()
    source = list(getattr(session, "source_labels", []) or [])
    labels = source if source else list(getattr(session, "labels", []) or [])
    output: list[str] = []
    seen: set[str] = set()
    for raw in labels:
        value = str(raw or "").strip()
        key = value.casefold()
        if value and key not in seen:
            output.append(value)
            seen.add(key)
    return tuple(output)


def context_payload() -> dict[str, Any]:
    loaded = loaded_dataset_path()
    experiment = experiment_dataset_path()
    store = campaign_store()
    campaign = None if store is None else store.active()
    return {
        "loaded_dataset_path": None if loaded is None else str(loaded),
        "experiment_dataset_path": None if experiment is None else str(experiment),
        "loaded_class_names": list(loaded_class_names()),
        "active_campaign": None if campaign is None else campaign.to_dict(),
    }
