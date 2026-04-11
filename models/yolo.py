from __future__ import annotations

import shutil
import tempfile
from PIL import Image
import torch

from models.base import BaseModelRunner, ModelPrediction
from core.models.yolo import default_weights_path, label_from_index, build_mask_canvas

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class YOLOModelRunner(BaseModelRunner):
    """Ultralytics YOLO detection/segmentation runner."""

    def __init__(
        self,
        descriptor,
        *,
        device: str | None = None,
        model_params: dict | None = None,
    ):
        super().__init__(descriptor, device=device)
        self.model_params = model_params or {}
        self._model = None
        self._names = None

    def load_weights(self, weights_source: str, custom_path: str):
        if YOLO is None:
            raise ImportError("Ultralytics is required for YOLO models. Install ultralytics>=8.2.0.")
        if weights_source == "custom":
            if not custom_path:
                raise ValueError("Provide a path to the custom YOLO weights file.")
            weight_path = custom_path
        else:
            size_override = None
            candidate_size = (weights_source or "").strip().lower()
            if candidate_size in {"n", "s", "m", "l", "x"}:
                size_override = candidate_size
            weight_path = default_weights_path(self.descriptor, size_override=size_override)

        self._model = YOLO(weight_path)
        self._names = getattr(self._model, "names", None)

    def predict(self, image: Image.Image) -> ModelPrediction:
        if self._model is None:
            raise RuntimeError("YOLO runner was not loaded.")

        model_kwargs = dict(self.model_params or {})
        if "threshold" in model_kwargs and "conf" not in model_kwargs:
            try:
                model_kwargs["conf"] = float(model_kwargs.get("threshold"))
            except Exception:
                pass
        model_kwargs.pop("threshold", None)
        if "confidence_threshold" in model_kwargs and "conf" not in model_kwargs:
            try:
                model_kwargs["conf"] = float(model_kwargs.get("confidence_threshold"))
            except Exception:
                pass
        model_kwargs.pop("confidence_threshold", None)

        tmp_project = tempfile.mkdtemp(prefix="ultralytics-")
        try: 
            results = self._model.predict(
                source=image,
                device=str(self.device),
                **model_kwargs,
                project=tmp_project,
                verbose=False,
                save=False,
            )
        finally:
           shutil.rmtree(tmp_project, ignore_errors=True) 

        if not results:
            return ModelPrediction(boxes=[], labels=[])

        result = results[0]
        boxes_obj = getattr(result, "boxes", None)
        if boxes_obj is None or boxes_obj.xyxy is None or boxes_obj.xyxy.numel() == 0:
            return ModelPrediction(boxes=[], labels=[])

        boxes = boxes_obj.xyxy.detach().cpu()
        scores = boxes_obj.conf.detach().cpu()
        classes = boxes_obj.cls.detach().cpu().to(torch.int64)

        boxes_list = [[int(round(coord.item())) for coord in box] for box in boxes]
        names = getattr(result, "names", None) or self._names or {}
        labels = [label_from_index(int(idx), names) for idx in classes.tolist()]

        mask_canvas = build_mask_canvas(result)

        return ModelPrediction(
            boxes=boxes_list,
            labels=labels,
            scores=[float(score.item()) for score in scores],
            mask=mask_canvas,
        )
