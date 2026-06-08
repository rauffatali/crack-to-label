
from __future__ import annotations

import os
from PIL import Image

from models.base import BaseModelRunner, ModelPrediction
from core.models.weights import ensure_weights_dir
from core.models.detr import coerce_size, to_numpy, label_from_index, build_mask_canvas

try:
    from rfdetr import (
        RFDETRNano,
        RFDETRSmall,
        RFDETRMedium,
        RFDETRLarge,
        RFDETRSegNano,
        RFDETRSegSmall,
        RFDETRSegMedium,
        RFDETRSegLarge,
        RFDETRSegXLarge,
        RFDETRSeg2XLarge,
    )
except ImportError:
    RFDETRNano = None
    RFDETRSmall = None
    RFDETRMedium = None
    RFDETRLarge = None
    RFDETRXLarge = None
    RFDETR2XLarge = None
    RFDETRSegNano = None
    RFDETRSegSmall = None
    RFDETRSegMedium = None
    RFDETRSegLarge = None
    RFDETRSegXLarge = None
    RFDETRSeg2XLarge = None

try:
    from rfdetr_plus import RFDETRXLarge, RFDETR2XLarge
except ImportError:
    RFDETRXLarge = None
    RFDETR2XLarge = None

_DETR_CLASS_MAP = {
    "n": RFDETRNano,
    "s": RFDETRSmall,
    "m": RFDETRMedium,
    "l": RFDETRLarge,
    "xl": RFDETRXLarge,
    "2xl": RFDETR2XLarge,
}

_SEG_CLASS_MAP = {
    "n": RFDETRSegNano,
    "s": RFDETRSegSmall,
    "m": RFDETRSegMedium,
    "l": RFDETRSegLarge,
    "xl": RFDETRSegXLarge,
    "2xl": RFDETRSeg2XLarge,
}


class RFDETRModelRunner(BaseModelRunner):
    """Roboflow RF-DETR detection/segmentation runner."""

    def __init__(
        self,
        descriptor,
        *,
        device: str | None = None,
        model_params: dict | None = None,
    ):
        super().__init__(descriptor, device=device)
        self.model_params = model_params or {}
        self._class_names = None

    def _move_model_to_device(self) -> bool:
        moved = False
        for candidate in (
            self._model,
            getattr(self._model, "model", None),
            getattr(getattr(self._model, "model", None), "model", None),
        ):
            to_fn = getattr(candidate, "to", None)
            if callable(to_fn):
                try:
                    to_fn(self.device)
                    moved = True
                except Exception:
                    pass
        inner = getattr(self._model, "model", None)
        if inner is not None and hasattr(inner, "device"):
            try:
                inner.device = self.device
                moved = True
            except Exception:
                pass
        return moved

    def ensure_model_device(self) -> bool:
        if self._model is None:
            return False
        return self._move_model_to_device()

    def load_weights(self, weights_source: str, custom_path: str):
        if RFDETRNano is None:
            raise ImportError("RF-DETR is required for these models. Install rfdetr.")

        is_seg = "seg" in self.descriptor.name.lower()
        size_code = coerce_size(self.descriptor.default_size or "n")
        class_map = _SEG_CLASS_MAP if is_seg else _DETR_CLASS_MAP
        model_cls = class_map.get(size_code)

        if model_cls is None:
            raise ValueError(f"Unsupported RF-DETR size '{size_code}'.")

        if weights_source == "custom":
            if not custom_path:
                raise ValueError("Provide a path to the custom RF-DETR weights file.")
            self._model = model_cls(pretrain_weights=custom_path)
        else:
            weights_dir = ensure_weights_dir()
            prev_cwd = os.getcwd()
            try:
                os.chdir(weights_dir)
                self._model = model_cls()
            finally:
                os.chdir(prev_cwd)

        self._class_names = getattr(self._model, "class_names", None)
        self._move_model_to_device()

    def predict(self, image: Image.Image) -> ModelPrediction:
        if self._model is None:
            raise RuntimeError("RF-DETR runner was not loaded.")

        predict_kwargs = {}
        raw_threshold = self.model_params.get("threshold")
        if raw_threshold not in (None, ""):
            try:
                predict_kwargs["threshold"] = float(raw_threshold)
            except (TypeError, ValueError):
                pass

        try:
            detections = self._model.predict(image, **predict_kwargs)
        except TypeError as exc:
            if "threshold" in predict_kwargs:
                try:
                    detections = self._model.predict(image, confidence=predict_kwargs["threshold"])
                except Exception:
                    raise exc
            else:
                raise

        if isinstance(detections, list):
            detections = detections[0] if detections else None
        if detections is None:
            return ModelPrediction(boxes=[], labels=[])

        boxes = to_numpy(getattr(detections, "xyxy", None))
        if boxes is None or boxes.size == 0:
            return ModelPrediction(boxes=[], labels=[])
        if boxes.ndim == 1 and boxes.size == 4:
            boxes = boxes.reshape(1, 4)
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            return ModelPrediction(boxes=[], labels=[])

        boxes_list = [[int(round(coord)) for coord in box] for box in boxes]

        scores = to_numpy(getattr(detections, "confidence", None))
        scores_list = None
        if scores is not None:
            if scores.ndim > 1:
                scores = scores.squeeze()
            try:
                scores_list = [float(score) for score in scores.tolist()]
            except Exception:
                scores_list = None

        class_ids = to_numpy(getattr(detections, "class_id", None))
        names = self._class_names or {}
        if class_ids is None:
            labels = ["" for _ in boxes_list]
        else:
            if class_ids.ndim > 1:
                class_ids = class_ids.squeeze()
            try:
                ids_list = [int(v) for v in class_ids.tolist()]
            except Exception:
                ids_list = []
            labels = [label_from_index(idx, names) for idx in ids_list]
            if len(labels) < len(boxes_list):
                labels.extend([""] * (len(boxes_list) - len(labels)))
            elif len(labels) > len(boxes_list):
                labels = labels[: len(boxes_list)]

        mask_data = getattr(detections, "mask", None)
        if mask_data is None:
            mask_data = getattr(detections, "masks", None)
        mask_canvas = build_mask_canvas(mask_data)

        return ModelPrediction(
            boxes=boxes_list,
            labels=labels,
            scores=scores_list,
            mask=mask_canvas,
        )
