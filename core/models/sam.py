from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import importlib.util
from typing import List, Optional, Tuple

import os
import numpy as np
from PIL import Image

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency is optional at runtime
    load_dotenv = None

try:
    from huggingface_hub import hf_hub_download  # type: ignore[import]
except ImportError:  # pragma: no cover - handled at runtime
    hf_hub_download = None

if os.environ.get("HF_HUB_DISABLE_XET") is None and importlib.util.find_spec("hf_xet") is None:
    os.environ["HF_HUB_DISABLE_XET"] = "1"

from core.models.weights import ensure_weights_dir, get_repo_root

if load_dotenv is not None:
    load_dotenv(dotenv_path=get_repo_root() / ".env", override=False)

CHECKPOINTS = {
    "SAM": {
        "vit_b": {
            "checkpoint_url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        },
        "vit_l": {
            "checkpoint_url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        },
        "vit_h": {
            "checkpoint_url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        },
    },
    "SAM2": {
        "hiera_t": {
            "checkpoint_url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
            "config_path": Path("configs/sam2.1/sam2.1_hiera_t.yaml"),
        },
        "hiera_s": {
            "checkpoint_url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
            "config_path": Path("configs/sam2.1/sam2.1_hiera_s.yaml"),
        },
        "hiera_bplus": {
            "checkpoint_url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
            "config_path": Path("configs/sam2.1/sam2.1_hiera_b+.yaml"),
        },
        "hiera_l": {
            "checkpoint_url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
            "config_path": Path("configs/sam2.1/sam2.1_hiera_l.yaml"),
        },
    },
    "SAM3": {
        "default": {
            "checkpoint_url": "https://huggingface.co/facebook/sam3/resolve/main/sam3.pt",
            "repo_id": "facebook/sam3",
            "filename": "sam3.pt",
        },
        "3.1": {
            "checkpoint_url": "https://huggingface.co/facebook/sam3.1/resolve/main/sam3.1_multiplex.pt",
            "repo_id": "facebook/sam3.1",
            "filename": "sam3.1_multiplex.pt",
        },
    },
}


@dataclass
class SAMPrompt:
    """Hint data that can be fed into Segment Anything for prompt-guided inference."""

    boxes: List[List[int]] = field(default_factory=list)
    box_labels: List[Optional[str]] = field(default_factory=list)
    box_prompt_labels: List[int] = field(default_factory=list)
    positive_points: List[Tuple[int, int]] = field(default_factory=list)
    negative_points: List[Tuple[int, int]] = field(default_factory=list)
    mask: Optional[np.ndarray] = None
    text_prompt: Optional[str] = None

    def has_inputs(self) -> bool:
        if self.boxes:
            return True
        if self.positive_points or self.negative_points:
            return True
        if self.mask is not None and np.asarray(self.mask).any():
            return True
        if self.text_prompt:
            return True
        return False


def resolve_sam_version(descriptor) -> int:
    name = descriptor.name.lower()
    if "sam 3" in name or "sam3" in name:
        return 3
    if "sam 2" in name or "sam2" in name:
        return 2
    return 1


def prepare_prompt_points(prompt: SAMPrompt):
    point_coords = []
    point_labels = []
    for point in prompt.positive_points:
        point_coords.append([float(point[0]), float(point[1])])
        point_labels.append(1)
    for point in prompt.negative_points:
        point_coords.append([float(point[0]), float(point[1])])
        point_labels.append(0)
    if not point_coords:
        return None, None
    return np.array(point_coords, dtype=np.float32), np.array(point_labels, dtype=np.int32)


def prepare_prompt_box(prompt: SAMPrompt):
    if not prompt.boxes:
        return None
    box_array = np.asarray(prompt.boxes, dtype=np.float32)
    return box_array[0] if len(prompt.boxes) == 1 else box_array


def prepare_prompt_mask(predictor, mask):
    if mask is None or predictor is None:
        return None

    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        return None

    # Binarize the mask and resize to the low-res SAM mask input size.
    target = 256
    model = getattr(predictor, "model", None)
    img_size = getattr(getattr(model, "image_encoder", None), "img_size", None)
    if isinstance(img_size, int) and img_size > 0:
        target = max(1, img_size // 4)

    if np.issubdtype(arr.dtype, np.floating) and arr.shape == (target, target):
        return arr.astype(np.float32)[None, :, :]

    arr = (arr > 0).astype(np.uint8)

    if arr.shape != (target, target):
        arr = np.array(
            Image.fromarray(arr).resize((target, target), resample=Image.NEAREST)
        )

    return arr.astype(np.float32)[None, :, :]


def normalize_box_prompt_labels(prompt: SAMPrompt) -> List[int]:
    if not prompt.boxes:
        return []
    labels = [1 if int(v) else 0 for v in (prompt.box_prompt_labels or [])]
    if len(labels) < len(prompt.boxes):
        labels.extend([1] * (len(prompt.boxes) - len(labels)))
    return labels[: len(prompt.boxes)]


def normalize_point_xy(point, width: float, height: float):
    """Convert a pixel-space (x, y) into SAM 3's expected [0, 1] range.

    SAM 3's geometric prompt encoder consumes normalized coordinates. Returns
    ``None`` when the point can't be normalized (invalid image size or input).
    """
    if width <= 0 or height <= 0:
        return None
    try:
        x = float(point[0]) / float(width)
        y = float(point[1]) / float(height)
    except (TypeError, ValueError, IndexError):
        return None
    # Clamp to the valid range so slightly out-of-image clicks still encode.
    x = min(max(x, 0.0), 1.0)
    y = min(max(y, 0.0), 1.0)
    return (x, y)


def prepare_sam3_points(prompt: SAMPrompt, width: int, height: int) -> List[Tuple[Tuple[float, float], bool]]:
    """Flatten a ``SAMPrompt`` into a list of (normalized_xy, is_positive)."""
    out: List[Tuple[Tuple[float, float], bool]] = []
    for pt in prompt.positive_points or []:
        normalized = normalize_point_xy(pt, width, height)
        if normalized is not None:
            out.append((normalized, True))
    for pt in prompt.negative_points or []:
        normalized = normalize_point_xy(pt, width, height)
        if normalized is not None:
            out.append((normalized, False))
    return out


def checkpoint_info(category: str, size_code: str) -> dict:
    category_map = CHECKPOINTS.get(category, {})
    if size_code not in category_map:
        raise ValueError(f"Unsupported {category} size '{size_code}'.")
    return category_map[size_code]


def resolve_sam3_bpe_path(_sam3_root: Path) -> str:
    if _sam3_root is None:
        raise ImportError("SAM 3 dependencies are missing.")
    bpe_path = _sam3_root / "sam3"/ "assets" / "bpe_simple_vocab_16e6.txt.gz"
    if not bpe_path.exists():
        raise FileNotFoundError(
            f"SAM 3 BPE vocabulary missing at {bpe_path}. Reinstall the sam3 package."
        )
    return str(bpe_path)


def resolve_sam2_config_path(_sam2_root: Path, relative_path: Path) -> str:
    if _sam2_root is None:
        raise ImportError("SAM 2 dependencies are missing.")
    return str((_sam2_root / relative_path).resolve())


def ensure_sam3_checkpoint(info: dict, token: str | None = None) -> str:
    filename = info.get("filename", Path(info["checkpoint_url"]).name)
    weights_dir = ensure_weights_dir()
    destination = weights_dir / filename
    if destination.exists():
        return str(destination)

    if hf_hub_download is None:
        raise ImportError(
            "SAM 3 support requires either a local checkpoint at "
            f"'{destination}' or the huggingface-hub package."
        )

    repo_id = info["repo_id"]
    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    repo_candidates = [repo_id]
    if repo_id == "facebook/sam3.1":
        repo_candidates.append("facebook/sam3")

    last_error: Exception | None = None
    for candidate_repo in repo_candidates:
        # Omit the token when none is configured so huggingface_hub can use its
        # own credential cache for public or already-authorized repositories.
        auth_modes = [token] if token else [None]

        for auth_token in auth_modes:
            try:
                downloaded_path = hf_hub_download(
                    repo_id=candidate_repo,
                    filename=filename,
                    local_dir=str(weights_dir),
                    token=auth_token,
                )

                if destination.exists():
                    return str(destination)

                candidate_path = Path(downloaded_path)
                if candidate_path.exists():
                    return str(candidate_path)
            except Exception as exc:
                last_error = exc

    if destination.exists():
        return str(destination)

    if last_error is not None:
        raise RuntimeError(
            f"Failed to download SAM checkpoint '{filename}' from '{repo_id}'. "
            "The repository may be private/gated or temporarily unavailable."
        ) from last_error

    raise FileNotFoundError("SAM checkpoint download did not produce the expected file.")


def filtered_params(model_params: dict, allowed: set[str]) -> dict:
    params = {}
    for key in allowed:
        if key not in model_params:
            continue
        value = model_params.get(key)
        if value is None or value == "":
            continue
        params[key] = value
    return params


def is_sam_model_selected(ai_config):
    model = ai_config.get("model", "")
    return "sam" in model.lower()
