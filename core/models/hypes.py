from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def load_hypes(path: Path | None = None) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyYAML is required to read hypes.yaml") from exc

    hypes_path = path or (Path(__file__).resolve().parent / "hypes.yaml")
    if not hypes_path.exists():
        return {}
    data = yaml.safe_load(hypes_path.read_text(encoding="utf-8")) or {}
    return data.get("models", {})


def resolve_hypes_key(model_name: str, models: Dict[str, Any]) -> str:
    if model_name in models:
        return model_name
    if model_name.startswith("SAM 3") and "SAM 3" in models:
        return "SAM 3"
    if model_name.startswith("YOLO") and "YOLO" in models:
        return "YOLO"
    if model_name == "Mask2Former (Transformers)" and "Mask2Former Semantic (Transformers)" in models:
        return "Mask2Former Semantic (Transformers)"
    if model_name == "OneFormer (Transformers)" and "OneFormer Semantic (Transformers)" in models:
        return "OneFormer Semantic (Transformers)"
    if (
        model_name.endswith("(Transformers)")
        and "detr" in model_name.lower()
        and "segmentation" in model_name.lower()
        and model_name.startswith("RF-DETR")
        and "RF-DETR Segmentation (Transformers)" in models
    ):
        return "RF-DETR Segmentation (Transformers)"
    if (
        model_name.endswith("(Transformers)")
        and "detr" in model_name.lower()
        and "segmentation" in model_name.lower()
        and "DETR Segmentation (Transformers)" in models
    ):
        return "DETR Segmentation (Transformers)"
    if (
        model_name.endswith("(Transformers)")
        and "detr" in model_name.lower()
        and "DETR (Transformers)" in models
    ):
        return "DETR (Transformers)"
    if model_name.startswith("RF-DETR") and "RF-DETR" in models:
        return "RF-DETR"
    if model_name in (
        "Faster R-CNN (Torchvision)",
        "Mask R-CNN (Torchvision)",
    ) and "R-CNN (Torchvision)" in models:
        return "R-CNN (Torchvision)"
    return ""


def default_model_params(model_name: str, models: Dict[str, Any] | None = None) -> Dict[str, Any]:
    models = models or load_hypes()
    model_key = resolve_hypes_key(model_name, models) or model_name
    params = {}
    for param in models.get(model_key, {}).get("params", []):
        key = str(param.get("key", "")).strip()
        if not key:
            continue
        if param.get("mask_only") and "mask" not in model_name.lower():
            continue
        params[key] = param.get("default")
    return params
