from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from core.models.config import get_model_task
from models.base import ModelPrediction
from .base import HuggingFaceModelRunner, require_transformers


class HFSegmentationModelRunner(HuggingFaceModelRunner):
    """Transformers-backed non-SAM segmentation families."""

    task_name = "segmentation"

    def load_weights(self, weights_source: str, custom_path: str):
        self._checkpoint_id = self._checkpoint_for_source(weights_source, custom_path)

        transformers = require_transformers()
        pretrained_kwargs = self._from_pretrained_kwargs()
        processor_kwargs = {
            key: value
            for key, value in pretrained_kwargs.items()
            if key != "torch_dtype"
        }

        processor_cls = (
            transformers.OneFormerProcessor
            if self._is_oneformer_model()
            else transformers.SegGptImageProcessor
            if self._is_seggpt_model()
            else transformers.CLIPSegProcessor
            if self._is_clipseg_model()
            else transformers.AutoImageProcessor
        )
        self._processor = processor_cls.from_pretrained(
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
        if self._is_seggpt_model():
            return transformers.SegGptForImageSegmentation
        if self._is_clipseg_model():
            return transformers.CLIPSegForImageSegmentation
        if self._is_oneformer_model():
            return transformers.OneFormerForUniversalSegmentation
        if self._is_mask2former_model():
            return transformers.Mask2FormerForUniversalSegmentation
        return transformers.AutoModelForSemanticSegmentation

    def predict(self, image: Image.Image) -> ModelPrediction:
        if self._model is None or self._processor is None:
            raise RuntimeError("Hugging Face segmentation runner was not loaded.")

        if self._is_clipseg_model():
            raise RuntimeError("CLIPSeg requires a text prompt. Enter a prompt and run prediction again.")
        if self._is_seggpt_model():
            raise RuntimeError("SegGPT requires a mask prompt. Select a polygon and enable mask prompt.")

        rgb = image.convert("RGB")
        inputs = self._processor_inputs(rgb)
        inputs = self._move_batch_to_device(inputs)

        with torch.inference_mode():
            outputs = self._model(**inputs)

        if self._is_universal_segmentation_model():
            if self._is_instance_segmentation_model():
                result = self._post_process_instance_segmentation(outputs, rgb.size)
                return self._prediction_from_segments_result(result, rgb.size)
            class_mask = self._post_process_semantic_segmentation(outputs, rgb.size)
            return self._prediction_from_class_mask(class_mask, rgb.size)

        logits = getattr(outputs, "logits", None)
        if logits is None:
            return ModelPrediction(boxes=[], labels=[])

        width, height = rgb.size
        upsampled_logits = F.interpolate(
            logits,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        class_mask = upsampled_logits.argmax(dim=1)[0].detach().cpu().numpy()
        return self._prediction_from_class_mask(class_mask, rgb.size)

    def prompt_predict(self, image: Image.Image, prompt: Any) -> ModelPrediction:
        if self._model is None or self._processor is None:
            raise RuntimeError("Hugging Face segmentation runner was not loaded.")
        if self._is_seggpt_model():
            return self._seggpt_prompt_predict(image, prompt)
        if not self._is_clipseg_model():
            return super().prompt_predict(image, prompt)

        prompts = self._split_text_prompts(getattr(prompt, "text_prompt", None))
        if not prompts:
            raise ValueError("CLIPSeg requires a non-empty text prompt.")

        rgb = image.convert("RGB")
        inputs = self._processor(
            text=prompts,
            images=[rgb] * len(prompts),
            padding=True,
            return_tensors="pt",
            **self._processor_call_kwargs(),
        )
        inputs = self._move_batch_to_device(inputs)

        with torch.inference_mode():
            outputs = self._model(**inputs)

        logits = getattr(outputs, "logits", None)
        if logits is None:
            return ModelPrediction(boxes=[], labels=[])

        return self._prediction_from_clipseg_logits(logits, prompts, rgb.size)

    def _processor_inputs(self, image: Image.Image) -> Any:
        kwargs = {
            "images": image,
            "return_tensors": "pt",
            **self._processor_call_kwargs(),
        }
        if self._is_oneformer_model():
            kwargs["task_inputs"] = [self._oneformer_task()]
        return self._processor(**kwargs)

    def _is_universal_segmentation_model(self) -> bool:
        return self._is_mask2former_model() or self._is_oneformer_model()

    def _is_clipseg_model(self) -> bool:
        name = str(getattr(self.descriptor, "name", "") or "").lower()
        checkpoint = str(self._checkpoint_id or "").lower()
        return "clipseg" in name or "clipseg" in checkpoint

    def _is_seggpt_model(self) -> bool:
        name = str(getattr(self.descriptor, "name", "") or "").lower()
        checkpoint = str(self._checkpoint_id or "").lower()
        return "seggpt" in name or "seggpt" in checkpoint

    def _is_mask2former_model(self) -> bool:
        name = str(getattr(self.descriptor, "name", "") or "").lower()
        checkpoint = str(self._checkpoint_id or "").lower()
        return "mask2former" in name or "mask2former" in checkpoint

    def _is_oneformer_model(self) -> bool:
        name = str(getattr(self.descriptor, "name", "") or "").lower()
        checkpoint = str(self._checkpoint_id or "").lower()
        return "oneformer" in name or "oneformer" in checkpoint

    def _is_instance_segmentation_model(self) -> bool:
        return get_model_task(self.descriptor) == "instance_segmentation"

    def _oneformer_task(self) -> str:
        if self._is_instance_segmentation_model():
            return "instance"
        return "semantic"

    def _prediction_from_clipseg_logits(
        self,
        logits: torch.Tensor,
        prompts: list[str],
        image_size: tuple[int, int],
    ) -> ModelPrediction:
        if logits.ndim == 2:
            logits = logits.unsqueeze(0)
        if logits.ndim != 3:
            return ModelPrediction(boxes=[], labels=[])

        width, height = image_size
        probs = torch.sigmoid(logits.unsqueeze(1))
        probs = F.interpolate(
            probs,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        probs_np = probs.detach().cpu().numpy()

        threshold = self._mask_threshold()
        instance_mask = np.zeros((height, width), dtype=np.uint16)
        labels: list[str] = []
        scores: list[float] = []
        boxes: list[list[int]] = []

        max_detections = self._max_detections()
        kept = 0
        for idx, prompt in enumerate(prompts):
            if idx >= probs_np.shape[0]:
                break
            if max_detections is not None and kept >= max_detections:
                break

            score_map = probs_np[idx]
            segment_mask = score_map >= threshold
            if not np.any(segment_mask):
                continue

            kept += 1
            instance_mask[segment_mask] = kept
            labels.append(prompt)
            scores.append(float(score_map[segment_mask].mean()))
            boxes.append(self._box_from_mask(segment_mask, image_size))

        if kept == 0:
            return ModelPrediction(boxes=[], labels=[])

        return ModelPrediction(
            boxes=boxes,
            labels=labels,
            scores=scores,
            mask=instance_mask,
        )

    def _seggpt_prompt_predict(self, image: Image.Image, prompt: Any) -> ModelPrediction:
        prompt_mask = getattr(prompt, "mask", None)
        if prompt_mask is None or not np.asarray(prompt_mask).any():
            raise ValueError("SegGPT requires a non-empty mask prompt.")

        rgb = image.convert("RGB")
        mask_array = (np.asarray(prompt_mask) > 0).astype(np.uint8)
        inputs = self._processor(
            images=rgb,
            prompt_images=rgb,
            prompt_masks=mask_array,
            num_labels=self._seg_gpt_num_labels(),
            return_tensors="pt",
            **self._processor_call_kwargs(),
        )
        inputs = self._move_batch_to_device(inputs)

        with torch.inference_mode():
            outputs = self._model(**inputs)

        width, height = rgb.size
        results = self._processor.post_process_semantic_segmentation(
            outputs,
            target_sizes=[(height, width)],
            num_labels=self._seg_gpt_num_labels(),
        )
        if not results:
            return ModelPrediction(boxes=[], labels=[])

        class_mask = self._to_numpy_2d(results[0])
        foreground = class_mask > 0
        if not np.any(foreground):
            return ModelPrediction(boxes=[], labels=[])

        label = str(getattr(prompt, "text_prompt", "") or "object")
        instance_mask = foreground.astype(np.uint16)
        return ModelPrediction(
            boxes=[self._box_from_mask(foreground, rgb.size)],
            labels=[label],
            scores=[1.0],
            mask=instance_mask,
        )

    def _post_process_semantic_segmentation(
        self,
        outputs: Any,
        image_size: tuple[int, int],
    ) -> np.ndarray:
        post_process = getattr(self._processor, "post_process_semantic_segmentation", None)
        if not callable(post_process):
            raise RuntimeError(
                f"Processor for '{self._checkpoint_id}' does not expose "
                "post_process_semantic_segmentation."
            )

        width, height = image_size
        results = post_process(outputs, target_sizes=[(height, width)])
        if not results:
            return np.zeros((height, width), dtype=np.uint16)
        return self._to_numpy_2d(results[0])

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

    def _prediction_from_class_mask(
        self,
        class_mask: np.ndarray,
        image_size: tuple[int, int],
    ) -> ModelPrediction:
        if class_mask.ndim != 2 or class_mask.size == 0:
            return ModelPrediction(boxes=[], labels=[])

        unique_ids, counts = np.unique(class_mask, return_counts=True)
        class_ids = [
            int(class_id)
            for class_id, _ in sorted(
                zip(unique_ids, counts),
                key=lambda item: int(item[1]),
                reverse=True,
            )
            if self._valid_class_id(class_id)
        ]
        if not class_ids:
            return ModelPrediction(boxes=[], labels=[])

        labels: list[str] = []
        scores: list[float] = []
        boxes: list[list[int]] = []
        instance_mask = np.zeros(class_mask.shape, dtype=np.uint16)

        max_detections = self._max_detections()
        for mask_id, class_id in enumerate(class_ids, start=1):
            if max_detections is not None and mask_id > max_detections:
                break

            segment_mask = class_mask == class_id
            if not np.any(segment_mask):
                continue

            instance_mask[segment_mask] = mask_id
            labels.append(self._id_to_label(class_id))
            scores.append(1.0)
            boxes.append(self._box_from_mask(segment_mask, image_size))

        if not labels:
            return ModelPrediction(boxes=[], labels=[])

        return ModelPrediction(
            boxes=boxes,
            labels=labels,
            scores=scores,
            mask=instance_mask,
        )

    def _prediction_from_segments_result(
        self,
        result: dict[str, Any],
        image_size: tuple[int, int],
    ) -> ModelPrediction:
        segmentation = result.get("segmentation")
        segments_info = list(result.get("segments_info") or [])
        if segmentation is None or not segments_info:
            return ModelPrediction(boxes=[], labels=[])

        mask_array = self._to_numpy_2d(segmentation)
        if mask_array.size == 0:
            return ModelPrediction(boxes=[], labels=[])

        labels: list[str] = []
        scores: list[float] = []
        boxes: list[list[int]] = []
        instance_mask = np.zeros(mask_array.shape, dtype=np.uint16)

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

            segment_id = self._optional_int(info.get("id"))
            if segment_id is None:
                continue

            segment_mask = mask_array == segment_id
            if not np.any(segment_mask):
                continue

            kept += 1
            instance_mask[segment_mask] = kept
            label_id = self._optional_int(info.get("label_id", info.get("label")))
            labels.append(self._id_to_label(label_id) if label_id is not None else "")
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
    def _to_numpy_2d(value: Any) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
        array = np.asarray(value)
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 2:
            return np.zeros((0, 0), dtype=np.uint16)
        return array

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
        if shortest_edge:
            return {"size": {"shortest_edge": min(max_input_size, shortest_edge)}}

        return {"size": {"height": max_input_size, "width": max_input_size}}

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

    def _mask_threshold(self) -> float:
        value = self._float_param("mask_threshold")
        if value is None:
            value = self._float_param("threshold")
        if value is None:
            return 0.5
        return max(0.0, min(1.0, value))

    def _seg_gpt_num_labels(self) -> int:
        value = self.model_params.get("num_labels", 1)
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return 1
        return max(1, parsed)

    def _max_detections(self) -> int | None:
        for key in ("max_detections", "max_classes"):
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

    @staticmethod
    def _valid_class_id(value: Any) -> bool:
        try:
            class_id = int(value)
        except (TypeError, ValueError):
            return False
        return class_id >= 0

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if value in (None, ""):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _split_text_prompts(text_prompt: Any) -> list[str]:
        if not isinstance(text_prompt, str):
            return []
        prompts = [
            chunk.strip()
            for chunk in text_prompt.replace(";", ",").split(",")
            if chunk.strip()
        ]
        return list(dict.fromkeys(prompts))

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
