from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from models.base import ModelPrediction
from .base import HuggingFaceModelRunner, require_transformers


class HFObjectDetectionModelRunner(HuggingFaceModelRunner):
    """Transformers-backed object-detection runner for standard HF detectors."""

    task_name = "object-detection"

    def load_weights(self, weights_source: str, custom_path: str):
        self._checkpoint_id = self._checkpoint_for_source(weights_source, custom_path)

        transformers = require_transformers()
        pretrained_kwargs = self._from_pretrained_kwargs()
        processor_kwargs = {
            key: value
            for key, value in pretrained_kwargs.items()
            if key != "torch_dtype"
        }

        self._processor = transformers.AutoImageProcessor.from_pretrained(
            self._checkpoint_id,
            **processor_kwargs,
        )
        self._model = transformers.AutoModelForObjectDetection.from_pretrained(
            self._checkpoint_id,
            **pretrained_kwargs,
        )
        self._model = self._model.to(self.device).eval()

    def predict(self, image: Image.Image) -> ModelPrediction:
        if self._model is None or self._processor is None:
            raise RuntimeError("Hugging Face object-detection runner was not loaded.")

        rgb = image.convert("RGB")
        inputs = self._processor(images=rgb, return_tensors="pt")
        inputs = self._move_batch_to_device(inputs)

        with torch.inference_mode():
            outputs = self._model(**inputs)

        result = self._post_process(outputs, rgb.size)
        return self._prediction_from_result(result, rgb.size)

    def _post_process(
        self,
        outputs: Any,
        image_size: tuple[int, int],
    ) -> dict[str, Any]:
        post_process = getattr(self._processor, "post_process_object_detection", None)
        if not callable(post_process):
            raise RuntimeError(
                f"Processor for '{self._checkpoint_id}' does not expose "
                "post_process_object_detection."
            )

        width, height = image_size
        results = post_process(
            outputs,
            threshold=self._score_threshold(),
            target_sizes=[(height, width)],
        )
        return results[0] if results else {}

    def _score_threshold(self) -> float:
        for key in ("threshold", "confidence", "confidence_threshold", "conf"):
            value = self.model_params.get(key)
            if value in (None, ""):
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return 0.25

    def _prediction_from_result(
        self,
        result: dict[str, Any],
        image_size: tuple[int, int],
    ) -> ModelPrediction:
        boxes = result.get("boxes")
        scores = result.get("scores")
        labels = result.get("labels")
        if boxes is None or scores is None or labels is None:
            return ModelPrediction(boxes=[], labels=[])

        try:
            if boxes.numel() == 0:
                return ModelPrediction(boxes=[], labels=[])
        except Exception:
            return ModelPrediction(boxes=[], labels=[])

        boxes_cpu = boxes.detach().cpu()
        scores_cpu = scores.detach().cpu()
        labels_cpu = labels.detach().cpu().to(torch.int64)

        max_detections = self._max_detections()
        if max_detections is not None and len(scores_cpu) > max_detections:
            keep = torch.topk(scores_cpu, k=max_detections).indices
            boxes_cpu = boxes_cpu[keep]
            scores_cpu = scores_cpu[keep]
            labels_cpu = labels_cpu[keep]

        width, height = image_size
        boxes_list = [
            self._coerce_box(box.tolist(), width, height)
            for box in boxes_cpu
        ]
        label_names = [self._id_to_label(int(label)) for label in labels_cpu.tolist()]

        return ModelPrediction(
            boxes=boxes_list,
            labels=label_names,
            scores=[float(score) for score in scores_cpu.tolist()],
        )

    @staticmethod
    def _coerce_box(box: list[float], width: int, height: int) -> list[int]:
        x1, y1, x2, y2 = [float(coord) for coord in box[:4]]
        left = max(0, min(width, int(round(x1))))
        top = max(0, min(height, int(round(y1))))
        right = max(0, min(width, int(round(x2))))
        bottom = max(0, min(height, int(round(y2))))
        return [left, top, right, bottom]

    def _max_detections(self) -> int | None:
        for key in ("max_detections", "max_det", "top_k"):
            value = self.model_params.get(key)
            if value in (None, ""):
                continue
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                continue
            return parsed if parsed > 0 else None
        return None
