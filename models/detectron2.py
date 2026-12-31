from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from models.base import BaseModelRunner, ModelPrediction
from core.models.weights import ensure_download

try:
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.data import MetadataCatalog
    from detectron2.engine import DefaultPredictor
except ImportError:
    model_zoo = None
    get_cfg = None
    MetadataCatalog = None
    DefaultPredictor = None

_CONFIGS = {
    ("faster", "R50-FPN"): "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml",
    ("faster", "R101-FPN"): "COCO-Detection/faster_rcnn_R_101_FPN_3x.yaml",
    ("mask", "R50-FPN"): "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
    ("mask", "R101-FPN"): "COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml",
}


class Detectron2RCNNRunner(BaseModelRunner):
    """Detectron2 Faster/Mask R-CNN runner."""

    def __init__(
        self,
        descriptor,
        *,
        device: str | None = None,
        score_threshold: float = 0.35,
        max_detections: int = 100,
    ):
        super().__init__(descriptor, device=device)
        self.score_threshold = float(score_threshold)
        self.max_detections = int(max_detections)
        self._predictor = None
        self._class_names = None

    def load_weights(self, weights_source: str, custom_path: str):
        if get_cfg is None or model_zoo is None or DefaultPredictor is None:
            raise ImportError("Detectron2 is required for this model. Install Detectron2 first.")

        is_mask = "mask" in self.descriptor.name.lower()
        size_code = self.descriptor.default_size or "R50-FPN"
        key = ("mask" if is_mask else "faster", size_code)
        config_name = _CONFIGS.get(key)

        if config_name is None:
            raise ValueError(f"Unsupported Detectron2 model size '{size_code}'.")

        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file(config_name))
        if weights_source == "custom":
            if not custom_path:
                raise ValueError("Provide a path to the custom Detectron2 weights file.")
            cfg.MODEL.WEIGHTS = custom_path
        else:
            url = model_zoo.get_checkpoint_url(config_name)
            weights_path = ensure_download(url)
            cfg.MODEL.WEIGHTS = str(weights_path)

        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.score_threshold
        cfg.MODEL.DEVICE = str(self.device)

        self._predictor = DefaultPredictor(cfg)

        self._class_names = None
        if MetadataCatalog is not None and cfg.DATASETS.TRAIN:
            meta = MetadataCatalog.get(cfg.DATASETS.TRAIN[0])
            self._class_names = getattr(meta, "thing_classes", None)

    def predict(self, image: Image.Image) -> ModelPrediction:
        if self._predictor is None:
            raise RuntimeError("Detectron2 runner was not loaded.")

        rgb = np.array(image.convert("RGB"))
        bgr = rgb[:, :, ::-1]

        outputs = self._predictor(bgr)
        instances = outputs["instances"].to("cpu")
        if len(instances) == 0:
            return ModelPrediction(boxes=[], labels=[])

        keep = instances.scores >= self.score_threshold
        instances = instances[keep]
        if len(instances) == 0:
            return ModelPrediction(boxes=[], labels=[])

        if len(instances) > self.max_detections:
            topk = torch.topk(instances.scores, k=self.max_detections)
            instances = instances[topk.indices]

        boxes = instances.pred_boxes.tensor.numpy()
        scores = instances.scores.numpy()
        classes = instances.pred_classes.numpy().astype(int)

        boxes_list = [[int(round(coord)) for coord in box] for box in boxes]
        labels = [
            self._class_names[idx] if self._class_names and 0 <= idx < len(self._class_names) else f"class_{idx}"
            for idx in classes.tolist()
        ]

        mask_canvas = None
        if instances.has("pred_masks"):
            masks = instances.pred_masks.numpy()
            if masks.ndim == 3 and masks.shape[0] > 0:
                height, width = masks.shape[1], masks.shape[2]
                canvas = np.zeros((height, width), dtype=np.uint16)
                populated = False
                for mask_id, mask in enumerate(masks, start=1):
                    if not mask.any():
                        continue
                    canvas[mask] = mask_id
                    populated = True
                if populated:
                    mask_canvas = canvas

        return ModelPrediction(
            boxes=boxes_list,
            labels=labels,
            scores=[float(score) for score in scores],
            mask=mask_canvas,
        )
