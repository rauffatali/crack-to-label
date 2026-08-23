"""Transparent backend capture of MIIRAG prediction/save feedback sessions.

This ASGI middleware integrates the Human Loop without requiring the current
React frontend to send MIIRAG-specific identifiers. It observes only two
existing routes:

* POST /api/ai/predict - records the latest trainable segmentation proposal.
* PUT  /api/images/{id}/annotations - finalises that proposal after a successful
  transactional annotation save.

Capture is best-effort by design: MIIRAG logging must never make normal
annotation prediction or saving fail. Errors are logged and the original HTTP
response is preserved unchanged.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any, Awaitable, Callable

from core.miirag import FeedbackRecord, HumanLoopService
from core.miirag.proposals import PendingProposal, PendingProposalStore, infer_feedback_outcome
from core.miirag.review_session import load_active_review_session
from core.miirag.runtime import (
    annotation_snapshot_from_payload,
    annotation_snapshot_from_state,
    resolve_runtime_model_context,
)
from .session import get_session


logger = logging.getLogger(__name__)

_IMAGE_ANNOTATION_PATH = re.compile(r"^/api/images/(?P<image_id>\d+)/annotations$")


class MIIRAGCaptureMiddleware:
    """Observe existing prediction/save requests and persist Human Loop feedback."""

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "")).upper()
        path = str(scope.get("path", ""))
        is_prediction = method == "POST" and path == "/api/ai/predict"
        annotation_match = _IMAGE_ANNOTATION_PATH.match(path) if method == "PUT" else None
        is_annotation_save = annotation_match is not None
        if not (is_prediction or is_annotation_save):
            await self.app(scope, receive, send)
            return

        request_body, replay_receive = await _buffer_request_body(receive)
        request_json = _decode_json(request_body)

        before_snapshot = None
        prediction_context: dict[str, Any] | None = None
        if is_prediction and isinstance(request_json, dict):
            try:
                prepared = _prepare_prediction_context(request_json)
                if prepared is not None:
                    before_snapshot = prepared["before_snapshot"]
                    prediction_context = {
                        key: value
                        for key, value in prepared.items()
                        if key != "before_snapshot"
                    }
            except Exception as exc:
                logger.warning("MIIRAG prediction pre-capture skipped: %s", exc)
                prediction_context = None

        response_status: int | None = None
        response_chunks: list[bytes] = []

        async def capture_send(message: dict) -> None:
            nonlocal response_status
            if message.get("type") == "http.response.start":
                response_status = int(message.get("status", 0) or 0)
            elif message.get("type") == "http.response.body":
                response_chunks.append(bytes(message.get("body", b"")))
            await send(message)

        await self.app(scope, replay_receive, capture_send)

        if response_status is None or not 200 <= response_status < 300:
            return

        try:
            if is_prediction and prediction_context is not None and before_snapshot is not None:
                response_json = _decode_json(b"".join(response_chunks))
                if isinstance(response_json, dict):
                    _capture_prediction(
                        response_json,
                        before_snapshot=before_snapshot,
                        **prediction_context,
                    )
            elif is_annotation_save and isinstance(request_json, dict) and annotation_match is not None:
                _finalise_annotation_save(
                    int(annotation_match.group("image_id")),
                    request_json,
                )
        except Exception:
            # Never turn successful annotation work into an HTTP failure because
            # optional feedback capture failed.
            logger.exception("MIIRAG automatic Human Loop capture failed for %s %s", method, path)


def _service_for_session(session: Any) -> HumanLoopService | None:
    dataset_path = getattr(session, "dataset_path", None)
    if dataset_path is None:
        return None
    return HumanLoopService(Path(dataset_path) / "output" / "miirag")


def _proposal_store(service: HumanLoopService) -> PendingProposalStore:
    return PendingProposalStore(service.root / "proposals")


def _prepare_prediction_context(request_json: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve whether the current prediction is eligible for Human Loop capture."""

    session = get_session()
    service = _service_for_session(session)
    if service is None:
        return None
    config = service.load_config()
    if not config.enabled:
        return None

    with session._lock:
        ai_config = dict(getattr(session, "ai_config", {}) or {})
    model_context = resolve_runtime_model_context(
        ai_config,
        service.adapter_registry,
        service.model_registry,
    )
    if model_context is None:
        return None

    image_index = int(request_json.get("image_id", -1))
    images = list(getattr(session, "images", []) or [])
    if image_index < 0 or image_index >= len(images):
        return None
    image_id = str(images[image_index]).replace("\\", "/")
    if not service.feedback_image_eligible(image_id):
        _proposal_store(service).pop(image_id)
        logger.info(
            "MIIRAG feedback capture skipped for non-training-split image %s",
            image_id,
        )
        return None

    dataset_path = Path(session.dataset_path)
    abs_path = str(dataset_path / images[image_index])
    app_state = getattr(session, "app_state", None)
    existing = None if app_state is None else app_state.annotations.get(abs_path)
    review_session = load_active_review_session(service.root)
    review_session_id = None
    if review_session is not None and str(review_session.get("model_version") or "") == model_context.model_version:
        review_session_id = str(review_session.get("review_session_id") or "") or None

    return {
        "service": service,
        "image_id": image_id,
        "model_context": model_context,
        "before_snapshot": annotation_snapshot_from_state(existing),
        "prompted": bool(request_json.get("prompt")),
        "review_session_id": review_session_id,
    }


def _capture_prediction(
    response_json: dict[str, Any],
    *,
    service: HumanLoopService,
    image_id: str,
    model_context: Any,
    before_snapshot: Any,
    prompted: bool,
    review_session_id: str | None,
) -> None:
    """Persist the latest non-empty trainable segmentation proposal for an image."""

    proposal_snapshot = annotation_snapshot_from_payload(response_json)
    if proposal_snapshot.is_empty:
        # Empty predictions cannot produce Accepted/Corrected/Redrawn supervised
        # targets. Leave no stale proposal behind for a later Save action.
        _proposal_store(service).pop(image_id)
        return

    proposal = PendingProposal.create(
        image_id=image_id,
        model_version=model_context.model_version,
        created_at=datetime.now(timezone.utc),
        before_annotation=before_snapshot,
        initial_proposal=proposal_snapshot,
        metadata={
            "model_family": model_context.model_family,
            "model_name": model_context.model_name,
            "model_size": model_context.size,
            "weights": model_context.weights,
            "prompted": prompted,
            "capture_mode": "backend-route-observer",
            "review_session_id": review_session_id,
        },
    )
    replaced = _proposal_store(service).put(proposal)
    if replaced is not None:
        logger.info(
            "MIIRAG replaced unresolved proposal %s with %s for %s",
            replaced.proposal_id,
            proposal.proposal_id,
            image_id,
        )
    else:
        logger.info("MIIRAG captured proposal %s for %s", proposal.proposal_id, image_id)


def _finalise_annotation_save(image_index: int, request_json: dict[str, Any]) -> None:
    """Convert the latest pending proposal into one completed feedback record."""

    session = get_session()
    service = _service_for_session(session)
    if service is None:
        return
    images = list(getattr(session, "images", []) or [])
    if image_index < 0 or image_index >= len(images):
        return
    image_id = str(images[image_index]).replace("\\", "/")
    store = _proposal_store(service)
    if not service.feedback_image_eligible(image_id):
        store.pop(image_id)
        return
    pending = store.get(image_id)
    if pending is None:
        return

    final_snapshot = annotation_snapshot_from_payload(request_json)
    inference = infer_feedback_outcome(pending, final_snapshot)
    if inference.outcome is None:
        logger.warning(
            "MIIRAG could not classify proposal %s for %s: %s",
            pending.proposal_id,
            image_id,
            inference.reason,
        )
        store.pop(image_id)
        return

    completed_at = datetime.now(timezone.utc)
    record = FeedbackRecord(
        feedback_session_id=pending.feedback_session_id,
        proposal_id=pending.proposal_id,
        image_id=image_id,
        model_version=pending.model_version,
        outcome=inference.outcome,
        initial_proposal=pending.initial_proposal.to_dict(),
        final_annotation=(
            None if inference.outcome.value == "rejected" else final_snapshot.to_dict()
        ),
        started_at=pending.created_at,
        completed_at=completed_at,
        edit_count=None,
        interaction_rounds=None,
        metadata={
            **dict(pending.metadata),
            "inference_reason": inference.reason,
            "before_annotation": pending.before_annotation.to_dict(),
        },
    )
    status = service.append_feedback(record)
    store.pop(image_id)
    logger.info(
        "MIIRAG finalised %s feedback for %s (%d/%d eligible, ready=%s)",
        inference.outcome.value,
        image_id,
        status.eligible_records,
        status.threshold,
        status.ready,
    )


async def _buffer_request_body(receive: Callable) -> tuple[bytes, Callable]:
    """Read the ASGI request body and return a receive callable that replays it."""

    messages: list[dict] = []
    chunks: list[bytes] = []
    while True:
        message = await receive()
        messages.append(message)
        if message.get("type") != "http.request":
            if message.get("type") == "http.disconnect":
                break
            continue
        chunks.append(bytes(message.get("body", b"")))
        if not message.get("more_body", False):
            break

    replay = list(messages)

    async def replay_receive() -> dict:
        if replay:
            return replay.pop(0)
        return {"type": "http.request", "body": b"", "more_body": False}

    return b"".join(chunks), replay_receive


def _decode_json(raw: bytes) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
