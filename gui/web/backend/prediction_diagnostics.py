"""Low-overhead diagnostics for AI prediction responses.

This middleware does not change Annotator request/response contracts. It records
which model/checkpoint, source image and runtime thresholds produced an empty or
non-empty prediction so Human Loop review failures can be distinguished from
model-loading, confidence and post-processing issues.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Awaitable, Callable

from .session import get_session


logger = logging.getLogger(__name__)


class PredictionDiagnosticsMiddleware:
    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if not (
            scope.get("type") == "http"
            and str(scope.get("method", "")).upper() == "POST"
            and str(scope.get("path", "")) == "/api/ai/predict"
        ):
            await self.app(scope, receive, send)
            return

        request_chunks: list[bytes] = []
        messages: list[dict] = []
        while True:
            message = await receive()
            messages.append(message)
            if message.get("type") == "http.request":
                request_chunks.append(bytes(message.get("body", b"")))
                if not message.get("more_body", False):
                    break
            elif message.get("type") == "http.disconnect":
                break

        replay = list(messages)

        async def replay_receive() -> dict:
            if replay:
                return replay.pop(0)
            return {"type": "http.request", "body": b"", "more_body": False}

        status: int | None = None
        response_chunks: list[bytes] = []

        async def capture_send(message: dict) -> None:
            nonlocal status
            if message.get("type") == "http.response.start":
                status = int(message.get("status", 0) or 0)
            elif message.get("type") == "http.response.body":
                response_chunks.append(bytes(message.get("body", b"")))
            await send(message)

        await self.app(scope, replay_receive, capture_send)

        try:
            request = json.loads(b"".join(request_chunks).decode("utf-8")) if request_chunks else {}
            response = json.loads(b"".join(response_chunks).decode("utf-8")) if response_chunks else {}
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            return
        if not isinstance(request, dict) or not isinstance(response, dict):
            return

        session = get_session()
        with session._lock:
            config = dict(getattr(session, "ai_config", {}) or {})
            images = list(getattr(session, "images", []) or [])
            dataset = getattr(session, "dataset_path", None)
        settings = session.get_ai_settings()

        try:
            image_index = int(request.get("image_id", -1))
        except (TypeError, ValueError):
            image_index = -1
        rel_path = images[image_index] if 0 <= image_index < len(images) else None
        source = None
        if rel_path is not None and dataset is not None:
            source = str(Path(dataset) / rel_path)

        boxes = response.get("boxes") if isinstance(response.get("boxes"), list) else []
        polygons = response.get("polygons") if isinstance(response.get("polygons"), list) else []
        scores = response.get("scores") if isinstance(response.get("scores"), list) else []
        finite_scores: list[float] = []
        for value in scores:
            try:
                score = float(value)
            except (TypeError, ValueError):
                continue
            if score == score and score not in (float("inf"), float("-inf")):
                finite_scores.append(score)

        fields = {
            "status": status,
            "model": config.get("model"),
            "size": config.get("size"),
            "weights": config.get("weights"),
            "checkpoint": config.get("custom_path"),
            "image_id": image_index,
            "image": rel_path,
            "source": source,
            "confidence": settings.get("confidence", 0.25),
            "iou_threshold": settings.get("iou_threshold", 0.45),
            "min_area": settings.get("min_area", 500),
            "box_count": len(boxes),
            "polygon_count": len(polygons),
            "score_min": min(finite_scores) if finite_scores else None,
            "score_max": max(finite_scores) if finite_scores else None,
        }
        if status is not None and 200 <= status < 300 and not boxes and not polygons:
            logger.warning("AI prediction produced no detections: %s", fields)
        else:
            logger.info("AI prediction diagnostics: %s", fields)
