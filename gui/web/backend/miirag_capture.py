"""Transparent backend capture of MIIRAG prediction/save feedback sessions.

Task Barbosa keeps Annotator contracts unchanged while making feedback provenance
campaign-aware. When a review campaign is active, proposals are keyed by the
canonical dataset+image identity and records are written to the model experiment
workspace with campaign, dataset and source-path provenance. Legacy dataset-
scoped capture remains supported when no campaign exists.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any, Awaitable, Callable

from core.miirag import FeedbackOutcome, FeedbackRecord, HumanLoopConfig, HumanLoopService
from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.dataset_roles import canonical_dataset_id, canonical_item_id
from core.miirag.proposals import PendingProposal, PendingProposalStore, infer_feedback_outcome
from core.miirag.review_session import complete_review_session, load_active_review_session
from core.miirag.runtime import (
    annotation_snapshot_from_payload,
    annotation_snapshot_from_state,
    resolve_runtime_model_context,
)
from core.miirag.workspace_lock import shared_workspace_lock
from .services.miirag_campaign_context import experiment_service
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
                        key: value for key, value in prepared.items() if key != "before_snapshot"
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
                _finalise_annotation_save(int(annotation_match.group("image_id")), request_json)
        except Exception:
            logger.exception("MIIRAG automatic Human Loop capture failed for %s %s", method, path)


def _legacy_service_for_session(session: Any) -> HumanLoopService | None:
    dataset_path = getattr(session, "dataset_path", None)
    if dataset_path is None:
        return None
    return HumanLoopService(Path(dataset_path) / "output" / "miirag")


def _capture_context(session: Any) -> tuple[HumanLoopService | None, Any | None]:
    """Return experiment service + active campaign, or legacy dataset service."""
    service = experiment_service()
    if service is not None:
        campaign = ReviewCampaignStore(service.root).active()
        if campaign is not None:
            return service, campaign
    return _legacy_service_for_session(session), None


def _proposal_store(service: HumanLoopService) -> PendingProposalStore:
    """Create the pending-proposal store for a human-loop service.
    
    Parameters:
    	service (HumanLoopService): Service whose root directory contains the proposal store.
    
    Returns:
    	PendingProposalStore: Store backed by the service's proposals directory.
    """
    return PendingProposalStore(service.root / "proposals")


def _campaign_config(campaign: Any, service: HumanLoopService) -> HumanLoopConfig:
    """
    Reconstruct the human-loop configuration frozen when a campaign started.
    
    Parameters:
    	campaign (Any): Active campaign containing the feedback policy.
    	service (HumanLoopService): Service providing the current manual-promotion setting.
    
    Returns:
    	HumanLoopConfig: Configuration with the campaign's feedback policy and current manual-promotion setting.
    """

    current = service.load_config()
    return HumanLoopConfig(
        enabled=True,
        threshold=int(campaign.feedback_target),
        minimum_corrected=int(campaign.minimum_corrected),
        eligible_outcomes=frozenset(FeedbackOutcome(value) for value in campaign.eligible_outcomes),
        manual_promotion=current.manual_promotion,
    )


def _close_ready_review(service: HumanLoopService) -> None:
    """Complete the active review session and clear pending proposals."""

    complete_review_session(service.root, reason="feedback-target-reached")
    _proposal_store(service).clear()


def _prepare_prediction_context(request_json: dict[str, Any]) -> dict[str, Any] | None:
    """
    Prepare the context required to capture an AI prediction for feedback.
    
    Parameters:
        request_json (dict[str, Any]): Prediction request data containing the image index and prompt state.
    
    Returns:
        dict[str, Any] | None: Prediction context for an eligible image, or `None` when capture prerequisites are not met.
    """
    session = get_session()
    service, campaign = _capture_context(session)
    if service is None:
        return None
    config = service.load_config()
    if not config.enabled:
        return None

    with session._lock:
        ai_config = dict(getattr(session, "ai_config", {}) or {})
        dataset_generation = str(getattr(session, "dataset_generation", "") or "")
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
    dataset_path = Path(session.dataset_path).expanduser().resolve(strict=False)
    dataset_id = canonical_dataset_id(dataset_path)
    proposal_key = image_id
    campaign_id = None

    review_session = load_active_review_session(service.root)
    review_session_id = None
    if campaign is not None:
        if campaign.model_version != model_context.model_version:
            logger.warning(
                "MIIRAG capture blocked because active runtime model %s differs from campaign model %s",
                model_context.model_version,
                campaign.model_version,
            )
            return None
        feedback = service.feedback_store.status(
            campaign.model_version,
            _campaign_config(campaign, service),
            campaign_id=campaign.campaign_id,
        )
        if feedback.ready:
            _close_ready_review(service)
            return None
        enrolled = next((item for item in campaign.datasets if item.dataset_id == dataset_id), None)
        if enrolled is None:
            logger.info("MIIRAG campaign capture skipped because dataset %s is not enrolled", dataset_id)
            return None
        if review_session is None:
            return None
        if (
            str(review_session.get("campaign_id") or "") != campaign.campaign_id
            or str(review_session.get("dataset_id") or "") != dataset_id
            or str(review_session.get("model_version") or "") != model_context.model_version
        ):
            return None
        campaign_id = campaign.campaign_id
        review_session_id = str(review_session.get("review_session_id") or "") or None
        proposal_key = canonical_item_id(dataset_id, image_id)
    elif review_session is not None and str(review_session.get("model_version") or "") == model_context.model_version:
        review_session_id = str(review_session.get("review_session_id") or "") or None

    if not service.feedback_image_eligible(image_id, dataset_id=dataset_id if campaign else None):
        _proposal_store(service).pop(proposal_key)
        logger.info("MIIRAG feedback capture skipped for protected image %s", image_id)
        return None

    abs_path = str(dataset_path / images[image_index])
    app_state = getattr(session, "app_state", None)
    existing = None if app_state is None else app_state.annotations.get(abs_path)

    return {
        "service": service,
        "image_id": image_id,
        "proposal_key": proposal_key,
        "dataset_id": dataset_id if campaign is not None else None,
        "campaign_id": campaign_id,
        "source_dataset_path": str(dataset_path),
        "dataset_generation": dataset_generation,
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
    proposal_key: str,
    dataset_id: str | None,
    campaign_id: str | None,
    source_dataset_path: str,
    dataset_generation: str,
    model_context: Any,
    before_snapshot: Any,
    prompted: bool,
    review_session_id: str | None,
) -> None:
    proposal_snapshot = annotation_snapshot_from_payload(response_json)
    proposal = PendingProposal.create(
        image_id=proposal_key,
        model_version=model_context.model_version,
        created_at=datetime.now(timezone.utc),
        before_annotation=before_snapshot,
        initial_proposal=proposal_snapshot,
        metadata={
            "source_image_id": image_id,
            "source_dataset_path": source_dataset_path,
            "dataset_id": dataset_id,
            "campaign_id": campaign_id,
            "model_family": model_context.model_family,
            "model_name": model_context.model_name,
            "model_size": model_context.size,
            "weights": model_context.weights,
            "prompted": prompted,
            "empty_prediction": proposal_snapshot.is_empty,
            "capture_mode": "backend-route-observer",
            "review_session_id": review_session_id,
        },
    )
    with shared_workspace_lock(service.root):
        # Inference runs outside the workspace lock. Revalidate the campaign and
        # review generation immediately before persisting so cancellation cannot
        # be followed by a stale in-flight prediction repopulating the store.
        current_session = get_session()
        with current_session._lock:
            current_generation = str(getattr(current_session, "dataset_generation", "") or "")
            current_dataset = getattr(current_session, "dataset_path", None)
        session_is_current = (
            current_generation == dataset_generation
            and current_dataset is not None
            and Path(current_dataset).expanduser().resolve(strict=False)
            == Path(source_dataset_path).expanduser().resolve(strict=False)
        )

        active_campaign = ReviewCampaignStore(service.root).active()
        active_review = load_active_review_session(service.root)
        if campaign_id is not None:
            context_is_current = (
                session_is_current
                and active_campaign is not None
                and active_campaign.campaign_id == campaign_id
                and active_campaign.model_version == model_context.model_version
                and active_review is not None
                and str(active_review.get("campaign_id") or "") == campaign_id
                and str(active_review.get("review_session_id") or "") == str(review_session_id or "")
            )
        elif review_session_id is not None:
            context_is_current = (
                session_is_current
                and active_review is not None
                and str(active_review.get("review_session_id") or "") == review_session_id
                and str(active_review.get("model_version") or "") == model_context.model_version
            )
        else:
            context_is_current = session_is_current and active_campaign is None

        if not context_is_current:
            logger.info(
                "MIIRAG discarded stale in-flight prediction for %s because its review context changed.",
                image_id,
            )
            return

        replaced = _proposal_store(service).put(proposal)
        if replaced is not None:
            logger.info(
                "MIIRAG replaced unresolved proposal %s with %s for %s",
                replaced.proposal_id,
                proposal.proposal_id,
                image_id,
            )
        else:
            logger.info(
                "MIIRAG captured %sproposal %s for %s",
                "empty " if proposal_snapshot.is_empty else "",
                proposal.proposal_id,
                image_id,
            )


def _finalise_annotation_save(image_index: int, request_json: dict[str, Any]) -> None:
    """
    Finalize feedback for an image annotation save using its pending proposal.
    
    Parameters:
    	image_index (int): Index of the image whose annotation was saved.
    	request_json (dict[str, Any]): JSON payload containing the final annotation.
    """
    session = get_session()
    service, campaign = _capture_context(session)
    if service is None:
        return
    images = list(getattr(session, "images", []) or [])
    if image_index < 0 or image_index >= len(images):
        return
    image_id = str(images[image_index]).replace("\\", "/")
    dataset_path = Path(session.dataset_path).expanduser().resolve(strict=False)
    dataset_id = canonical_dataset_id(dataset_path)
    proposal_key = canonical_item_id(dataset_id, image_id) if campaign is not None else image_id
    store = _proposal_store(service)

    if campaign is not None:
        review_session = load_active_review_session(service.root)
        if review_session is None or (
            str(review_session.get("campaign_id") or "") != campaign.campaign_id
            or str(review_session.get("dataset_id") or "") != dataset_id
        ):
            store.pop(proposal_key)
            return

    if not service.feedback_image_eligible(image_id, dataset_id=dataset_id if campaign else None):
        store.pop(proposal_key)
        return
    pending = store.get(proposal_key)
    if pending is None:
        return

    if campaign is not None:
        pending_campaign = str(dict(pending.metadata).get("campaign_id") or "")
        if pending.model_version != campaign.model_version or pending_campaign != campaign.campaign_id:
            logger.warning(
                "MIIRAG discarded stale proposal %s because it belongs to model/campaign %s/%s rather than %s/%s",
                pending.proposal_id,
                pending.model_version,
                pending_campaign or "none",
                campaign.model_version,
                campaign.campaign_id,
            )
            store.pop(proposal_key)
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
        store.pop(proposal_key)
        return

    completed_at = datetime.now(timezone.utc)
    metadata = dict(pending.metadata)
    record_dataset_id = metadata.get("dataset_id")
    record_campaign_id = metadata.get("campaign_id")
    record = FeedbackRecord(
        feedback_session_id=pending.feedback_session_id,
        proposal_id=pending.proposal_id,
        image_id=str(metadata.get("source_image_id") or image_id),
        model_version=pending.model_version,
        campaign_id=None if not record_campaign_id else str(record_campaign_id),
        dataset_id=None if not record_dataset_id else str(record_dataset_id),
        outcome=inference.outcome,
        initial_proposal=pending.initial_proposal.to_dict(),
        # Keep the complete human-saved state even for rejection. Rejection
        # removes the AI proposal, not necessarily annotations that existed
        # before inference; materialisation must preserve those valid targets.
        final_annotation=final_snapshot.to_dict(),
        started_at=pending.created_at,
        completed_at=completed_at,
        edit_count=None,
        interaction_rounds=None,
        metadata={
            **metadata,
            "inference_reason": inference.reason,
            "before_annotation": pending.before_annotation.to_dict(),
        },
    )
    capture_config = _campaign_config(campaign, service) if campaign is not None else None
    status, appended = service.append_feedback_if_open(record, config=capture_config)
    store.pop(proposal_key)

    if not appended:
        if campaign is not None:
            _close_ready_review(service)
        logger.info(
            "MIIRAG skipped feedback for %s because the target is already ready (%d/%d).",
            image_id,
            status.eligible_records,
            status.threshold,
        )
        return

    if campaign is not None and status.ready:
        _close_ready_review(service)

    logger.info(
        "MIIRAG finalised %s feedback for %s (%d/%d eligible, ready=%s, campaign=%s)",
        inference.outcome.value,
        image_id,
        status.eligible_records,
        status.threshold,
        status.ready,
        record.campaign_id or "legacy",
    )


async def _buffer_request_body(receive: Callable) -> tuple[bytes, Callable]:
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
    """Decode UTF-8 encoded JSON data.
    
    Parameters:
    	raw (bytes): The encoded JSON payload.
    
    Returns:
    	The decoded JSON value, or `None` when the payload is empty, invalid, or not valid UTF-8.
    """
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
