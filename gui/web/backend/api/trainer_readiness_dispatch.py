"""Fast, task-aware Trainer readiness routes for source datasets.

Source-dataset readiness is comparatively expensive because masks and source
annotations are inspected for every image. The legacy selection endpoint
repeated the complete scan even immediately after the readiness page had just
computed the same information. On CPU-only Windows VMs this made selecting a
small smoke subset feel hung.

This router is mounted before the legacy Trainer router. It keeps app-output
behaviour unchanged and caches immutable source-dataset readiness for the full
interactive setup window. Snapshot materialization still verifies source bytes
against frozen digests, so this cache removes repeated UI planning scans without
weakening the snapshot integrity boundary.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import math
from pathlib import Path
import threading
import time
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from core.trainer.readiness import (
    SOURCE_DATASET,
    TrainingReadinessError,
    build_readiness_report,
)
from ..schemas import TrainingReadinessResponse, TrainingSelectionResponse
from . import trainer as legacy
from . import trainer_task_dispatch as task_dispatch

router = APIRouter(prefix="/api/trainer", tags=["trainer"])

# A 60-second cache expired long before a 300-image segmentation preparation
# completed, causing the same source readiness report to be rebuilt again during
# split planning. Source-dataset readiness is immutable within the loaded Trainer
# session; live bytes are still hashed/verified when the frozen snapshot is made.
_CACHE_TTL_SECONDS = 60.0 * 60.0
_CACHE_LOCK = threading.RLock()
_CACHE: dict[tuple[str, tuple[str, ...], tuple[str, ...]], tuple[float, object]] = {}


def _source_context() -> tuple[Path, list[str], list[str]]:
    return task_dispatch._planning_session(SOURCE_DATASET)


def _cache_key(root: Path, images: list[str], labels: list[str]) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    return (str(root.resolve()), tuple(images), tuple(labels))


def _full_source_report():
    root, images, labels = _source_context()
    key = _cache_key(root, images, labels)
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached and now - cached[0] <= _CACHE_TTL_SECONDS:
            return cached[1]
    report = build_readiness_report(
        root,
        images,
        labels,
        annotation_source=SOURCE_DATASET,
        page=1,
        page_size=max(1, len(images)),
    )
    with _CACHE_LOCK:
        _CACHE.clear()
        _CACHE[key] = (time.monotonic(), report)
    return report


def _paged_source_response(page: int, page_size: int) -> TrainingReadinessResponse:
    report = _full_source_report()
    items = tuple(report.items)
    total_pages = math.ceil(len(items) / page_size) if items else 0
    start = (page - 1) * page_size
    paged = replace(
        report,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        items=items[start : start + page_size],
    )
    return TrainingReadinessResponse.model_validate(asdict(paged))


@router.get("/readiness", response_model=TrainingReadinessResponse)
def trainer_readiness(
    annotation_source: Annotated[
        str, Query(pattern="^(app_output|source_dataset)$")
    ] = "app_output",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> TrainingReadinessResponse:
    try:
        if annotation_source == SOURCE_DATASET:
            return _paged_source_response(page, page_size)
        return legacy._readiness_response(
            annotation_source=annotation_source,
            page=page,
            page_size=page_size,
        )
    except TrainingReadinessError as exc:
        raise HTTPException(
            status_code=409,
            detail="Trainer readiness metadata is invalid.",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        legacy.logger.exception("Trainer readiness calculation failed")
        raise HTTPException(
            status_code=500,
            detail="Trainer readiness could not be calculated.",
        ) from exc


@router.get("/readiness/selection", response_model=TrainingSelectionResponse)
def trainer_readiness_selection(
    annotation_source: Annotated[
        str, Query(pattern="^(app_output|source_dataset)$")
    ] = "app_output",
    mode: Annotated[str, Query(pattern="^(all|first_n)$")] = "all",
    count: Annotated[int | None, Query(ge=1)] = None,
) -> TrainingSelectionResponse:
    if mode == "first_n" and count is None:
        raise HTTPException(status_code=422, detail="Select first N requires a positive integer.")
    if annotation_source != SOURCE_DATASET:
        return legacy.trainer_readiness_selection(
            annotation_source=annotation_source,
            mode=mode,
            count=count,
        )

    try:
        report = _full_source_report()
        selectable = [item.stable_id for item in report.items if item.selectable]
        requested = count if mode == "first_n" else None
        selected = selectable if mode == "all" else selectable[: int(count or 0)]
        message = None
        if requested is not None and requested > len(selectable):
            message = f"Only {len(selectable)} selectable source images are available."
        return TrainingSelectionResponse(
            annotation_source=annotation_source,
            mode=mode,
            requested_count=requested,
            available_selectable=len(selectable),
            skipped_ineligible=report.ineligible_images,
            stable_ids=selected,
            ordering=dict(report.ordering),
            message=message,
        )
    except TrainingReadinessError as exc:
        raise HTTPException(
            status_code=409,
            detail="Trainer readiness metadata is invalid.",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        legacy.logger.exception("Trainer source selection calculation failed")
        raise HTTPException(
            status_code=500,
            detail="Training candidates could not be selected.",
        ) from exc
