from __future__ import annotations

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    MaskRCNN_ResNet50_FPN_V2_Weights,
    MaskRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_mobilenet_v3_large_320_fpn,
    maskrcnn_resnet50_fpn,
    maskrcnn_resnet50_fpn_v2,
)

from core.models.weights import ensure_download
from core.models.torchvision import build_mask_canvas
from core.services.restricted_checkpoint import (
    install_state_dict,
    load_restricted_state_dict,
)
from models.base import BaseModelRunner, ModelPrediction

_MODEL_MAP = {
    ("faster", "R50-FPN"): (fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights.DEFAULT),
    ("faster", "R50-FPN-V2"): (fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT),
    ("faster", "MOBILENETV3-Large"): (fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT),
    ("faster", "MOBILENETV3-Large-320"): (fasterrcnn_mobilenet_v3_large_320_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT),
    ("mask", "R50-FPN"): (maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights.DEFAULT),
    ("mask", "R50-FPN-V2"): (maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT),
}


class TorchvisionRCNNRunner(BaseModelRunner):
    """Torchvision Faster/Mask R-CNN runner."""

    def __init__(
        self,
        descriptor,
        *,
        device: str | None = None,
        model_params: dict | None = None,
    ):
        super().__init__(descriptor, device=device)
        self.model_params = model_params or {}
        self._mask_threshold = None
        self._weights = None
        self._categories = []
        self._preprocess = transforms.Compose([transforms.ToTensor()])

    def load_weights(self, weights_source: str, custom_path: str):
        is_mask = "mask" in self.descriptor.name.lower()
        size_code = self.descriptor.default_size or "R50-FPN"
        key = ("mask" if is_mask else "faster", size_code)

        if key not in _MODEL_MAP:
            raise ValueError(f"Unsupported Torchvision model size '{size_code}'.")

        model_fn, weights = _MODEL_MAP[key]
        model_kwargs = dict(self.model_params or {})
        mask_threshold = model_kwargs.pop("mask_threshold", None)
        self._mask_threshold = mask_threshold if is_mask else None

        if weights_source == "custom":
            if not custom_path:
                raise ValueError("Provide a path to the custom Torchvision weights file.")
            self._model = model_fn(weights=None, **model_kwargs)
            checkpoint = load_restricted_state_dict(
                custom_path, map_location=self.device
            )
            install_state_dict(self._model, checkpoint)
            self._preprocess = transforms.Compose([transforms.ToTensor()])
            self._weights = None
            self._categories = []
        else:
            weights_path = ensure_download(weights.url)
            self._model = model_fn(weights=None, **model_kwargs)
            checkpoint = load_restricted_state_dict(
                weights_path, map_location=self.device
            )
            install_state_dict(self._model, checkpoint)
            self._preprocess = weights.transforms()
            self._weights = weights
            self._categories = list(weights.meta.get("categories", []))

        self._model = self._model.to(self.device).eval()

    def predict(self, image: Image.Image) -> ModelPrediction:
        if self._model is None:
            raise RuntimeError("Torchvision runner was not loaded.")

        tensor = self._preprocess(image).to(self.device)
        with torch.no_grad():
            output = self._model([tensor])[0]

        boxes = output.get("boxes")
        scores = output.get("scores")
        labels = output.get("labels")

        if boxes is None or scores is None or labels is None or boxes.numel() == 0:
            return ModelPrediction(boxes=[], labels=[])

        boxes_list = [[int(round(coord.item())) for coord in box] for box in boxes]
        label_names = [
            self._categories[idx] if 0 <= idx < len(self._categories) else f"class_{idx}"
            for idx in labels.tolist()
        ]

        mask_canvas = build_mask_canvas(output, self._mask_threshold)

        return ModelPrediction(
            boxes=boxes_list,
            labels=label_names,
            scores=[float(score.item()) for score in scores],
            mask=mask_canvas,
        )
