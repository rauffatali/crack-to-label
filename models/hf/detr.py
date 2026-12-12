from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import torch
from PIL import Image

from core.models.labels import resolve_coco_panoptic_label
from core.models.config import get_model_task
from models.base import ModelPrediction
from .base import HuggingFaceModelRunner, require_transformers


class HFDETRModelRunner(HuggingFaceModelRunner):
    """Transformers-backed DETR-family object detection runner."""

    task_name = "detr"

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
        model_cls = self._model_class(transformers)
        self._model = model_cls.from_pretrained(
            self._checkpoint_id,
            **pretrained_kwargs,
        )
        self._model = self._model.to(self.device).eval()

    def _model_class(self, transformers: Any) -> Any:
        if self._is_segmentation_model():
            checkpoint_lc = self._checkpoint_id.lower()
            if "rf-detr" in checkpoint_lc:
                return transformers.AutoModelForInstanceSegmentation
            return transformers.AutoModelForImageSegmentation
        return transformers.AutoModelForObjectDetection

    def predict(self, image: Image.Image) -> ModelPrediction:
        if self._model is None or self._processor is None:
            raise RuntimeError("Hugging Face DETR-family runner was not loaded.")

        rgb = image.convert("RGB")
        try:
            outputs = self._forward(rgb)
        except torch.OutOfMemoryError as exc:
            if self.device.type != "cuda" or self.strict_device or not self._fallback_to_cpu_on_oom():
                raise RuntimeError(
                    "CUDA ran out of memory during Hugging Face DETR inference. "
                    "Reduce Max Input Size in AI Settings, select a smaller model, "
                    "or run this model on CPU."
                ) from exc
            outputs = self._retry_on_cpu(rgb)

        if self._is_segmentation_model():
            result = self._post_process_instance_segmentation(outputs, rgb.size)
            return self._prediction_from_segmentation_result(result, rgb.size)

        result = self._post_process(outputs, rgb.size)
        return self._prediction_from_result(result, rgb.size)

    def _forward(self, image: Image.Image) -> Any:
        processor_kwargs = self._processor_call_kwargs()
        inputs = self._processor(
            images=image,
            return_tensors="pt",
            **processor_kwargs,
        )
        inputs = self._move_batch_to_device(inputs)

        with torch.inference_mode():
            return self._model(**inputs)

    def _retry_on_cpu(self, image: Image.Image) -> Any:
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        self.device = torch.device("cpu")
        self._model = self._model.to(self.device).eval()
        return self._forward(image)

    def _processor_call_kwargs(self) -> dict[str, Any]:
        max_input_size = self._max_input_size()
        if max_input_size is None:
            return {}

        size = getattr(self._processor, "size", None)
        size_dict = dict(size or {}) if size is not None else {}

        height = self._positive_int(size_dict.get("height"))
        width = self._positive_int(size_dict.get("width"))
        if height and width:
            side = min(max_input_size, max(height, width))
            return {"size": {"height": side, "width": side}}

        shortest_edge = self._positive_int(size_dict.get("shortest_edge"))
        longest_edge = self._positive_int(size_dict.get("longest_edge"))
        if shortest_edge or longest_edge:
            longest = min(max_input_size, longest_edge or max_input_size)
            shortest = min(max_input_size, shortest_edge or longest)
            if shortest > longest:
                shortest = longest
            return {
                "size": {
                    "shortest_edge": shortest,
                    "longest_edge": longest,
                }
            }

        return {"size": {"shortest_edge": max_input_size, "longest_edge": max_input_size}}

    def _is_segmentation_model(self) -> bool:
        return get_model_task(self.descriptor) in {
            "instance_segmentation",
            "semantic_segmentation",
        }

    def _id_to_label(self, class_id: int) -> str:
        label = super()._id_to_label(class_id)
        if not self._uses_coco_panoptic_fallback():
            return label
        return resolve_coco_panoptic_label(class_id, label)

    def _uses_coco_panoptic_fallback(self) -> bool:
        return (
            self._is_segmentation_model()
            and "rf-detr" not in self._checkpoint_id.lower()
            and "panoptic" in self._checkpoint_id.lower()
        )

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
        kwargs: dict[str, Any] = {
            "threshold": self._score_threshold(),
            "target_sizes": torch.tensor([(height, width)], device=self.device),
        }
        accepted = self._accepted_postprocess_kwargs(post_process)

        max_detections = self._max_detections()
        if max_detections is not None and "top_k" in accepted:
            kwargs["top_k"] = max_detections

        if "use_focal_loss" in accepted:
            use_focal_loss = self._bool_param("use_focal_loss")
            if use_focal_loss is not None:
                kwargs["use_focal_loss"] = use_focal_loss

        results = post_process(outputs, **kwargs)
        return results[0] if results else {}

    def _post_process_instance_segmentation(
        self,
        outputs: Any,
        image_size: tuple[int, int],
    ) -> dict[str, Any]:
        post_process = getattr(self._processor, "post_process_instance_segmentation", None)
        if not callable(post_process):
            raise RuntimeError(
                f"Processor for '{self._checkpoint_id}' does not expose "
                "post_process_instance_segmentation."
            )

        width, height = image_size
        kwargs: dict[str, Any] = {
            "threshold": self._score_threshold(),
            "target_sizes": [(height, width)],
        }
        accepted = self._accepted_postprocess_kwargs(post_process)

        mask_threshold = self._float_param("mask_threshold")
        if mask_threshold is not None and "mask_threshold" in accepted:
            kwargs["mask_threshold"] = mask_threshold

        overlap_threshold = self._float_param("overlap_mask_area_threshold")
        if overlap_threshold is not None and "overlap_mask_area_threshold" in accepted:
            kwargs["overlap_mask_area_threshold"] = overlap_threshold

        max_detections = self._max_detections()
        if max_detections is not None and "top_k" in accepted:
            kwargs["top_k"] = max_detections

        if "return_coco_annotation" in accepted:
            kwargs["return_coco_annotation"] = False
        if "return_binary_maps" in accepted:
            kwargs["return_binary_maps"] = False

        results = post_process(outputs, **kwargs)
        return results[0] if results else {}

    @staticmethod
    def _accepted_postprocess_kwargs(post_process: Any) -> set[str]:
        try:
            signature = inspect.signature(post_process)
        except (TypeError, ValueError):
            return set()
        return set(signature.parameters)

    def _score_threshold(self) -> float:
        for key in ("threshold", "confidence", "confidence_threshold", "conf"):
            value = self.model_params.get(key)
            if value in (None, ""):
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return 0.5

    def _float_param(self, key: str) -> float | None:
        value = self.model_params.get(key)
        if value in (None, ""):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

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

    def _prediction_from_segmentation_result(
        self,
        result: dict[str, Any],
        image_size: tuple[int, int],
    ) -> ModelPrediction:
        segmentation = result.get("segmentation")
        segments_info = list(result.get("segments_info") or [])
        if segmentation is None or not segments_info:
            return ModelPrediction(boxes=[], labels=[])

        mask_array = self._segmentation_to_numpy(segmentation)
        if mask_array is None or mask_array.size == 0:
            return ModelPrediction(boxes=[], labels=[])

        labels: list[str] = []
        scores: list[float] = []
        boxes: list[list[int]] = []
        instance_mask = np.zeros(mask_array.shape[-2:], dtype=np.uint16)

        segments_info = sorted(
            segments_info,
            key=self._segment_score,
            reverse=True,
        )
        max_detections = self._max_detections()
        kept = 0
        for info in segments_info:
            if max_detections is not None and kept >= max_detections:
                break

            raw_id = info.get("id")
            if raw_id is None:
                continue
            try:
                segment_id = int(raw_id)
            except (TypeError, ValueError):
                continue

            segment_mask = mask_array == segment_id
            if not np.any(segment_mask):
                continue

            kept += 1
            instance_mask[segment_mask] = kept
            label_id = info.get("label_id", info.get("label"))
            labels.append(self._id_to_label(int(label_id)) if label_id is not None else "")
            scores.append(self._segment_score(info))
            boxes.append(self._box_from_mask(segment_mask, image_size))

        if kept == 0:
            return ModelPrediction(boxes=[], labels=[])

        return ModelPrediction(
            boxes=boxes,
            labels=labels,
            scores=scores,
            mask=instance_mask,
        )

    @staticmethod
    def _segmentation_to_numpy(segmentation: Any) -> np.ndarray | None:
        if isinstance(segmentation, torch.Tensor):
            segmentation = segmentation.detach().cpu()
        array = np.asarray(segmentation)
        if array.ndim == 3:
            if array.shape[0] == 1:
                array = array[0]
            else:
                canvas = np.zeros(array.shape[1:], dtype=np.uint16)
                for idx, channel in enumerate(array, start=1):
                    canvas[np.asarray(channel) > 0] = idx
                return canvas
        if array.ndim != 2:
            return None
        return array

    @staticmethod
    def _segment_score(info: dict[str, Any]) -> float:
        value = info.get("score", 1.0)
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return 1.0
        return parsed if np.isfinite(parsed) else 1.0

    @staticmethod
    def _box_from_mask(mask: np.ndarray, image_size: tuple[int, int]) -> list[int]:
        width, height = image_size
        ys, xs = np.where(mask)
        if xs.size == 0 or ys.size == 0:
            return [0, 0, 0, 0]
        left = max(0, min(width, int(xs.min())))
        top = max(0, min(height, int(ys.min())))
        right = max(0, min(width, int(xs.max()) + 1))
        bottom = max(0, min(height, int(ys.max()) + 1))
        return [left, top, right, bottom]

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

    def _max_input_size(self) -> int | None:
        if "max_input_size" not in self.model_params:
            return None
        value = self.model_params.get("max_input_size")
        if value in (None, ""):
            return None
        parsed = self._positive_int(value)
        return parsed if parsed and parsed > 0 else None

    @staticmethod
    def _positive_int(value: Any) -> int | None:
        if value in (None, ""):
            return None
        try:
            parsed = int(float(value))
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    def _fallback_to_cpu_on_oom(self) -> bool:
        value = self._bool_param("fallback_to_cpu_on_oom")
        return True if value is None else value

    def _bool_param(self, key: str) -> bool | None:
        value = self.model_params.get(key)
        if value in (None, ""):
            return None
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        return None
