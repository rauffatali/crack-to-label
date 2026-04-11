from __future__ import annotations

from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch
import numpy as np
from PIL import Image

try:
    from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry
except ImportError:
    SamAutomaticMaskGenerator = None
    SamPredictor = None
    sam_model_registry = None

try:
    import sam2  # type: ignore[import]
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # type: ignore[import]
    from sam2.build_sam import build_sam2  # type: ignore[import]
    from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore[import]
except ImportError:  # pragma: no cover - handled at runtime
    sam2 = None
    SAM2AutomaticMaskGenerator = None
    build_sam2 = None
    SAM2ImagePredictor = None

try:
    import sam3  # type: ignore[import]
    from sam3.model_builder import build_sam3_image_model  # type: ignore[import]
    from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore[import]
except ImportError:  # pragma: no cover - handled at runtime
    sam3 = None
    build_sam3_image_model = None
    Sam3Processor = None

if TYPE_CHECKING:
    from segment_anything import (
        SamAutomaticMaskGenerator as SamAutomaticMaskGeneratorType,
        SamPredictor as SamPredictorType,
    )
    from sam2.automatic_mask_generator import (
        SAM2AutomaticMaskGenerator as SAM2AutomaticMaskGeneratorType,
    )
    from sam2.sam2_image_predictor import (
        SAM2ImagePredictor as SAM2ImagePredictorType,
    )
    from sam3.model.sam3_image_processor import (
        Sam3Processor as Sam3ProcessorType,
    )
else:
    SamAutomaticMaskGeneratorType = Any
    SamPredictorType = Any
    SAM2AutomaticMaskGeneratorType = Any
    SAM2ImagePredictorType = Any
    Sam3ProcessorType = Any

from core.services.mask import mask_to_list
from core.services.box import xywh_to_xyxy, normalize_box_cxcywh
from core.models.sam import (
    CHECKPOINTS,
    SAMPrompt, 
    resolve_sam_version,
    checkpoint_info, 
    resolve_sam3_bpe_path,
    resolve_sam2_config_path, 
    ensure_sam3_checkpoint,
    prepare_prompt_points, 
    prepare_prompt_mask,
    prepare_prompt_box,
    normalize_box_prompt_labels,
    filtered_params
)
from core.models.utils import scores_to_list, low_res_to_list, ensure_checkpoint
from models.base import BaseModelRunner, ModelPrediction


class SegmentAnythingModelRunner(BaseModelRunner):
    """Runner that switches between SAM, SAM 2.1, SAM 3, and future Segment Anything releases."""

    SAM1_KEY = "SAM"
    SAM2_KEY = "SAM2"
    SAM3_KEY = "SAM3"

    def __init__(
        self, 
        descriptor, 
        *, 
        device: str | None = None,
        model_params: dict | None = None,
    ):
        super().__init__(descriptor, device=device)
        self.model_params = model_params or {}
        self._last_low_res_logits = []
        self._sam_version = resolve_sam_version(descriptor)
        self._sam1_mask_generator: SamAutomaticMaskGeneratorType | None = None
        self._sam1_predictor: SamPredictorType | None = None
        self._sam2_mask_generator: SAM2AutomaticMaskGeneratorType | None = None
        self._sam2_predictor: SAM2ImagePredictorType | None = None
        self._sam3_processor: Sam3ProcessorType | None = None
        self._sam2_root = Path(sam2.__file__).resolve().parent if sam2 else None
        self._sam3_root = (
            Path(sam3.__file__).resolve().parent.parent if sam3 else None
        )
        self._sam3_state = None
        self._sam3_state_image_id = None
    
    @property
    def sam_version(self) -> int:
        return self._sam_version
    
    def ensure_model_device(self) -> bool:
        changed = super().ensure_model_device()
        if changed and self._sam3_processor is not None and Sam3Processor is not None:
            self._sam3_processor = Sam3Processor(
                self._model,
                device=self.device,
                **self.model_params
            )
            self._sam3_state = None
            self._sam3_state_image_id = None
        return changed

    def low_res_logits_for_instance(self, instance_id: int):
        idx = instance_id - 1
        if 0 <= idx < len(self._last_low_res_logits):
            return self._last_low_res_logits[idx]
        return None

    def _resolve_size_key(self, family_key: str, weights_source: str, fallback: str) -> str:
        family = CHECKPOINTS.get(family_key, {})
        candidate = (weights_source or "").strip()
        if candidate in family:
            return candidate
        return fallback

    def load_weights(self, weights_source: str, custom_path: str):
        if self._sam_version == 3:
            self._load_sam3(weights_source, custom_path)
        elif self._sam_version == 2:
            self._load_sam2(weights_source, custom_path)
        else:
            self._load_sam1(weights_source, custom_path)

    def predict(self, image: Image.Image) -> ModelPrediction:
        if self._sam_version == 3:
            return self._predict_with_sam3(image)
        if self._sam_version == 2:
            return self._predict_with_sam2(image)
        return self._predict_with_sam1(image)

    def prompt_predict(self, image: Image.Image, prompt: SAMPrompt | None) -> ModelPrediction:
        """Run inference with user-provided prompts when available."""
        if prompt is None or not prompt.has_inputs():
            return self.predict(image)
        if self._sam_version == 3:
            return self._predict_with_sam3_prompt(image, prompt)
        if self._sam_version == 2:
            return self._predict_with_sam2_prompt(image, prompt)
        return self._predict_with_sam1_prompt(image, prompt)

    def _load_sam1(self, weights_source: str, custom_path: str):
        if SamAutomaticMaskGenerator is None or sam_model_registry is None:
            raise ImportError("SAM 1 support requires the segment_anything package.")

        model_size = self._resolve_size_key(
            self.SAM1_KEY,
            weights_source,
            self.descriptor.default_size,
        )
        info = checkpoint_info(self.SAM1_KEY, model_size)

        if weights_source == "custom":
            if not custom_path:
                raise ValueError("Custom weights path is required for SAM.")
            checkpoint_path = custom_path
        else:
            checkpoint_path = ensure_checkpoint(info["checkpoint_url"])

        sam = sam_model_registry[model_size](checkpoint=checkpoint_path)
        self._model = sam.to(self.device).eval()
        if SamPredictor is None:
            raise ImportError("SAM 1 prompt support requires the segment_anything SamPredictor.")
        self._sam1_predictor = SamPredictor(self._model)
        self._sam1_mask_generator = SamAutomaticMaskGenerator(self._model, **self.model_params)

    def _load_sam2(self, weights_source: str, custom_path: str):
        if build_sam2 is None or SAM2AutomaticMaskGenerator is None:
            raise ImportError("SAM 2 support requires the sam2 package.")

        model_size = self._resolve_size_key(
            self.SAM2_KEY,
            weights_source,
            self.descriptor.default_size,
        )
        info = checkpoint_info(self.SAM2_KEY, model_size)

        model_params = self.model_params or {}
        predictor_keys = {"mask_threshold", "max_hole_area", "max_sprinkle_area"}
        generator_keys = set(model_params.keys()) - {"max_hole_area", "max_sprinkle_area"}
        predictor_params = filtered_params(model_params, predictor_keys)
        generator_params = filtered_params(model_params, generator_keys)

        if weights_source == "custom":
            if not custom_path:
                raise ValueError("Custom weights path is required for SAM 2.1.")
            checkpoint_path = custom_path
        else:
            checkpoint_path = ensure_checkpoint(info["checkpoint_url"])

        config_path = resolve_sam2_config_path(self._sam2_root, info["config_path"])
        sam2_model = build_sam2(
            config_path, checkpoint_path, device=self.device
        )
        self._model = sam2_model
        self._sam2_predictor = None
        if SAM2ImagePredictor is not None:
            try:
                self._sam2_predictor = SAM2ImagePredictor(sam2_model, **predictor_params)
            except TypeError:
                try:
                    self._sam2_predictor = SAM2ImagePredictor(model=sam2_model, **predictor_params)
                except Exception:
                    self._sam2_predictor = None
            except Exception:
                self._sam2_predictor = None
        self._sam2_mask_generator = SAM2AutomaticMaskGenerator(sam2_model, **generator_params)

    def _load_sam3(self, weights_source: str, custom_path: str):
        if build_sam3_image_model is None or Sam3Processor is None:
            raise ImportError("SAM 3 support requires the sam3 package.")

        size_key = self._resolve_size_key(
            self.SAM3_KEY,
            weights_source,
            self.descriptor.default_size or "default",
        )
        info = checkpoint_info(self.SAM3_KEY, size_key)

        if weights_source == "custom":
            if not custom_path:
                raise ValueError("Custom weights path is required for SAM 3.")
            checkpoint_path = custom_path
        else:
            checkpoint_path = ensure_sam3_checkpoint(info)

        bpe_path = resolve_sam3_bpe_path(self._sam3_root)
        sam3_model = build_sam3_image_model(
            checkpoint_path=checkpoint_path,
            bpe_path=bpe_path,
            device=self.device,
            eval_mode=True,
            load_from_HF=False,
        )

        to_fn = getattr(sam3_model, "to", None)
        if callable(to_fn):
            moved = to_fn(self.device)
            if moved is not None:
                sam3_model = moved
        eval_fn = getattr(sam3_model, "eval", None)
        if callable(eval_fn):
            eval_fn()

        self._model = sam3_model
        self._sam3_processor = Sam3Processor(
            sam3_model,
            device=self.device,
            **self.model_params,
        )

        self._sam3_state = None
        self._sam3_state_image_id = None

    def _predict_with_sam1(self, image: Image.Image) -> ModelPrediction:
        if self._sam1_mask_generator is None:
            raise RuntimeError("SAM runner was not loaded.")

        rgb = np.array(image.convert("RGB"))
        mask_entries = self._sam1_mask_generator.generate(rgb)
        return self._build_prediction(mask_entries, rgb.shape[:2])

    def _predict_with_sam2(self, image: Image.Image) -> ModelPrediction:
        if self._sam2_mask_generator is None:
            raise RuntimeError("SAM 2 runner was not loaded.")

        rgb = np.array(image.convert("RGB"))
        mask_entries = self._sam2_mask_generator.generate(rgb)
        return self._build_prediction(mask_entries, rgb.shape[:2])

    def _predict_with_sam1_prompt(self, image: Image.Image, prompt: SAMPrompt) -> ModelPrediction:
        if self._sam1_predictor is None:
            raise RuntimeError("SAM 1 prompt predictor is unavailable.")

        rgb = np.array(image.convert("RGB"))
        self._sam1_predictor.set_image(rgb)

        point_coords, point_labels = prepare_prompt_points(prompt)
        mask_input = prepare_prompt_mask(self._sam1_predictor, prompt.mask)
        box = prepare_prompt_box(prompt)

        return self._predict_with_prompt_batch(
            self._sam1_predictor,
            rgb.shape[:2],
            box=box,
            point_coords=point_coords,
            point_labels=point_labels,
            mask_input=mask_input,
        )

    def _predict_with_sam2_prompt(self, image: Image.Image, prompt: SAMPrompt) -> ModelPrediction:
        if self._sam2_predictor is None:
            raise RuntimeError("SAM 2 prompt predictor is unavailable.")

        rgb = np.array(image.convert("RGB"))
        self._sam2_predictor.set_image(rgb)

        point_coords, point_labels = prepare_prompt_points(prompt)
        mask_input = prepare_prompt_mask(self._sam2_predictor, prompt.mask)
        box = prepare_prompt_box(prompt)

        return self._predict_with_prompt_batch(
            self._sam2_predictor,
            rgb.shape[:2],
            box=box,
            point_coords=point_coords,
            point_labels=point_labels,
            mask_input=mask_input,
        )

    def _predict_with_sam3_prompt(self, image: Image.Image, prompt: SAMPrompt) -> ModelPrediction:
        if self._sam3_processor is None:
            raise RuntimeError("SAM 3 processor is unavailable.")

        with torch.inference_mode():
            if self._sam3_state is None or self._sam3_state_image_id != id(image):
                base_state = self._sam3_processor.set_image(image)
                self._sam3_state = base_state
                self._sam3_state_image_id = id(image)
            else:
                base_state = self._sam3_state

            state = base_state
            if hasattr(self._sam3_processor, "reset_all_prompts"):
                try:
                    self._sam3_processor.reset_all_prompts(state)
                except Exception:
                    pass

            if prompt.text_prompt:
                state = self._sam3_processor.set_text_prompt(state=state, prompt=prompt.text_prompt)

        img_w, img_h = image.size
        box_labels = normalize_box_prompt_labels(prompt)
        for box, label in zip(prompt.boxes, box_labels):
            normalized = normalize_box_cxcywh(box, img_w, img_h)
            if normalized is None:
                continue
            state = self._sam3_processor.add_geometric_prompt(
                box=normalized,
                label=bool(label),
                state=state,
            )

        masks_tensor = state.get("masks")
        if masks_tensor is None or masks_tensor.numel() == 0:
            return ModelPrediction(boxes=[], labels=[])

        masks_tensor = masks_tensor.squeeze(1).cpu()
        mask_list = [mask.numpy() for mask in masks_tensor]
        scores = state.get("scores")
        score_list = scores_to_list(scores)
        mask_list, score_list = self._filter_sam3_masks_by_prompt_boxes(
            mask_list,
            score_list,
            prompt.boxes,
            box_labels,
        )
        return self._prediction_from_masks(mask_list, (img_h, img_w), score_list)

    @staticmethod
    def _point_in_xyxy_box(x: float, y: float, box: list[int] | tuple[int, ...]) -> bool:
        try:
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
        except Exception:
            return False
        left, right = (x1, x2) if x1 <= x2 else (x2, x1)
        top, bottom = (y1, y2) if y1 <= y2 else (y2, y1)
        return left <= x <= right and top <= y <= bottom

    def _filter_sam3_masks_by_prompt_boxes(
        self,
        mask_list: list[np.ndarray],
        score_list: list[float],
        prompt_boxes: list[list[int]],
        prompt_labels: list[int],
    ) -> tuple[list[np.ndarray], list[float]]:
        if not prompt_boxes:
            return mask_list, score_list

        positive_boxes = [box for box, label in zip(prompt_boxes, prompt_labels) if int(label) == 1]
        negative_boxes = [box for box, label in zip(prompt_boxes, prompt_labels) if int(label) == 0]
        if not positive_boxes and not negative_boxes:
            return mask_list, score_list

        kept_masks: list[np.ndarray] = []
        kept_scores: list[float] = []
        for idx, mask in enumerate(mask_list):
            mask_bool = np.asarray(mask, dtype=bool)
            if not mask_bool.any():
                continue

            ys, xs = np.nonzero(mask_bool)
            if not ys.size or not xs.size:
                continue

            # Use predicted mask centroid as a stable assignment to prompt boxes.
            cx = float(xs.mean())
            cy = float(ys.mean())

            if positive_boxes and not any(self._point_in_xyxy_box(cx, cy, box) for box in positive_boxes):
                continue
            if negative_boxes and any(self._point_in_xyxy_box(cx, cy, box) for box in negative_boxes):
                continue

            kept_masks.append(mask)
            if idx < len(score_list):
                kept_scores.append(score_list[idx])

        return kept_masks, kept_scores
    
    def _build_prediction(self, mask_entries, image_shape):
        if not mask_entries:
            return ModelPrediction(boxes=[], labels=[])

        canvas = np.zeros(image_shape, dtype=np.uint16)
        boxes = []
        labels = []
        scores = []
        for entry in mask_entries:
            mask = entry.get("segmentation")
            if mask is None:
                continue
            mask_bool = np.asarray(mask, dtype=bool)
            if not mask_bool.any():
                continue

            score = (
                entry.get("predicted_iou")
                or entry.get("stability_score")
            )

            bbox = xywh_to_xyxy(entry.get("bbox"))
            if bbox:
                x1, y1, x2, y2 = bbox
            else:
                ys, xs = np.nonzero(mask_bool)
                if not ys.size or not xs.size:
                    continue
                x1, y1 = int(xs.min()), int(ys.min())
                x2, y2 = int(xs.max()), int(ys.max())

            mask_id = len(boxes) + 1
            canvas[mask_bool] = mask_id
            boxes.append([x1, y1, x2, y2])
            labels.append("")
            scores.append(score)

        if not boxes:
            return ModelPrediction(boxes=[], labels=[])
        
        return ModelPrediction(boxes=boxes, labels=labels, scores=scores, mask=canvas)

    def _predict_with_prompt_batch(
        self,
        predictor,
        image_shape,
        *,
        box,
        point_coords,
        point_labels,
        mask_input,
    ) -> ModelPrediction:
        if isinstance(box, np.ndarray) and box.ndim == 2 and box.shape[0] > 1:
            import torch
            can_batch = (
                hasattr(predictor, "predict_torch")
                and hasattr(predictor, "transform")
                and point_coords is None
                and point_labels is None
                and mask_input is None
            )
            if can_batch:
                boxes_t = torch.as_tensor(box, dtype=torch.float32, device=predictor.device)
                transformed = predictor.transform.apply_boxes_torch(boxes_t, image_shape)
                masks, scores, _ = predictor.predict_torch(
                    point_coords=None,
                    point_labels=None,
                    boxes=transformed,
                    multimask_output=False,
                )
                masks_np = masks.detach().cpu().numpy()
                mask_list = mask_to_list(masks_np)
                return self._prediction_from_masks(
                    mask_list,
                    image_shape,
                    scores_to_list(scores),
                )

            # Fallback: process each box separately
            mask_list = []
            score_list = []
            low_res_list = []
            for single_box in box:
                masks, scores, low_res = predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=single_box,
                    mask_input=mask_input,
                    multimask_output=False,
                )
                mask_list.extend(mask_to_list(masks))
                score_list.extend(scores_to_list(scores))
                low_res_list.extend(low_res_to_list(low_res))

            filtered_masks = []
            filtered_scores = []
            filtered_low_res = []
            for i, mask in enumerate(mask_list):
                if not np.asarray(mask, dtype=bool).any():
                    continue
                filtered_masks.append(mask)
                if i < len(score_list):
                    filtered_scores.append(score_list[i])
                if i < len(low_res_list):
                    filtered_low_res.append(low_res_list[i])

            self._last_low_res_logits = filtered_low_res
            return self._prediction_from_masks(filtered_masks, image_shape, filtered_scores)

        masks, scores, low_res = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
            mask_input=mask_input,
            multimask_output=False,
        )
        mask_list = mask_to_list(masks)
        score_list = scores_to_list(scores)
        low_res_list = low_res_to_list(low_res)

        filtered_masks = []
        filtered_scores = []
        filtered_low_res = []
        for i, mask in enumerate(mask_list):
            if not np.asarray(mask, dtype=bool).any():
                continue
            filtered_masks.append(mask)
            if i < len(score_list):
                filtered_scores.append(score_list[i])
            if i < len(low_res_list):
                filtered_low_res.append(low_res_list[i])

        self._last_low_res_logits = filtered_low_res
        return self._prediction_from_masks(filtered_masks, image_shape, filtered_scores)

    def _prediction_from_masks(self, mask_arrays, image_shape, scores=None):
        mask_canvas = np.zeros(image_shape, dtype=np.uint16)
        boxes = []
        labels = []
        kept_scores = []
        mask_id = 1

        threshold = None
        raw = self.model_params.get("pred_iou_thresh")
        try:
            threshold = float(raw)
        except (TypeError, ValueError):
            threshold = None

        scores = scores or []
        for idx, mask in enumerate(mask_arrays):
            mask_bool = np.asarray(mask, dtype=bool)
            if not mask_bool.any():
                continue

            score = float(scores[idx]) if idx < len(scores) else None
            if threshold is not None and score is not None and score < threshold:
                continue

            mask_canvas[mask_bool] = mask_id
            mask_id += 1

            ys, xs = np.nonzero(mask_bool)
            if not ys.size or not xs.size:
                continue
            x1, y1 = int(xs.min()), int(ys.min())
            x2, y2 = int(xs.max()), int(ys.max())

            boxes.append([x1, y1, x2, y2])
            labels.append("")
            kept_scores.append(score)

        final_scores = kept_scores if kept_scores else None
        mask_out = mask_canvas if mask_id > 1 else None
        return ModelPrediction(boxes=boxes, labels=labels, scores=final_scores, mask=mask_out)