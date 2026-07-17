from __future__ import annotations

from typing import Any, Dict


def _model_name(ai_config: Dict[str, Any] | None) -> str:
    if not isinstance(ai_config, dict):
        return ""
    return str(ai_config.get("model", "") or "").strip().lower()


def prompt_model_kind(ai_config: Dict[str, Any] | None) -> str:
    """Return prompt model kind: ``sam``, ``yoloe``, ``clipseg``, ``seggpt``, or ``none``."""
    model_name = _model_name(ai_config)
    if not model_name:
        return "none"
    if "sam" in model_name:
        return "sam"
    if "yolo26-e" in model_name or "yoloe" in model_name:
        return "yoloe"
    if "clipseg" in model_name:
        return "clipseg"
    if "seggpt" in model_name:
        return "seggpt"
    return "none"


def is_promptable_model_selected(ai_config: Dict[str, Any] | None) -> bool:
    return prompt_model_kind(ai_config) != "none"


def is_sam_prompt_model_selected(ai_config: Dict[str, Any] | None) -> bool:
    return prompt_model_kind(ai_config) == "sam"


def is_yoloe_prompt_model_selected(ai_config: Dict[str, Any] | None) -> bool:
    return prompt_model_kind(ai_config) == "yoloe"


def prompt_capabilities(ai_config: Dict[str, Any] | None) -> Dict[str, Any]:
    """Return prompt capability flags for the active model config."""
    kind = prompt_model_kind(ai_config)
    if kind == "sam":
        model_name = _model_name(ai_config)
        is_sam3 = ("sam 3" in model_name) or ("sam3" in model_name)
        return {
            "prompt_family": "sam",
            "supports_prompt": True,
            "supports_box_prompt": True,
            "supports_text_prompt": is_sam3,
            "supports_point_prompt": True,
            "supports_mask_prompt": not is_sam3,
            "supports_interactive_prompt": True,
        }

    if kind == "yoloe":
        return {
            "prompt_family": "yoloe",
            "supports_prompt": True,
            "supports_box_prompt": True,
            "supports_text_prompt": True,
            "supports_point_prompt": False,
            "supports_mask_prompt": False,
            "supports_interactive_prompt": False,
        }

    if kind == "clipseg":
        return {
            "prompt_family": "clipseg",
            "supports_prompt": True,
            "supports_box_prompt": False,
            "supports_text_prompt": True,
            "supports_point_prompt": False,
            "supports_mask_prompt": False,
            "supports_interactive_prompt": False,
        }

    if kind == "seggpt":
        return {
            "prompt_family": "seggpt",
            "supports_prompt": True,
            "supports_box_prompt": False,
            "supports_text_prompt": False,
            "supports_point_prompt": False,
            "supports_mask_prompt": True,
            "supports_interactive_prompt": False,
        }

    return {
        "prompt_family": "none",
        "supports_prompt": False,
        "supports_box_prompt": False,
        "supports_text_prompt": False,
        "supports_point_prompt": False,
        "supports_mask_prompt": False,
        "supports_interactive_prompt": False,
    }
