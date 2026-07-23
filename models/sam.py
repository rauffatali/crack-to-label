from __future__ import annotations

import logging
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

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

sam3 = None
build_sam3_image_model = None
Sam3Processor = None
sam3_mac = None
_sam3_backend_attempted = False


def _ensure_sam3_backend(device: str | torch.device | None = None):
    """Load SAM 3 lazily so sam3-mac does not patch PyTorch during startup."""
    global sam3, build_sam3_image_model, Sam3Processor, sam3_mac
    global _sam3_backend_attempted

    if _sam3_backend_attempted:
        return sam3, build_sam3_image_model, Sam3Processor, sam3_mac

    _sam3_backend_attempted = True
    if sys.platform == "darwin":
        try:
            import sam3_mac as sam3_mac_module  # type: ignore[import]

            sam3_mac_module.install(device=str(device) if device is not None else None)
            sam3_mac = sam3_mac_module
        except ImportError:  # pragma: no cover - handled at runtime
            return sam3, build_sam3_image_model, Sam3Processor, sam3_mac
        except Exception as exc:  # pragma: no cover - handled at runtime
            logger.warning("SAM 3 macOS shim failed to initialize: %s", exc)
            return sam3, build_sam3_image_model, Sam3Processor, sam3_mac

    try:
        import sam3 as sam3_module  # type: ignore[import]
        from sam3.model_builder import build_sam3_image_model as build_image_model  # type: ignore[import]
        from sam3.model.sam3_image_processor import Sam3Processor as Processor  # type: ignore[import]
    except ImportError:  # pragma: no cover - handled at runtime
        return sam3, build_sam3_image_model, Sam3Processor, sam3_mac

    sam3 = sam3_module
    build_sam3_image_model = build_image_model
    Sam3Processor = Processor
    return sam3, build_sam3_image_model, Sam3Processor, sam3_mac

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
from core.services.restricted_checkpoint import (
    install_state_dict,
    load_restricted_state_dict,
)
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
    prepare_sam3_points,
    filtered_params
)
from core.models.utils import scores_to_list, low_res_to_list, ensure_checkpoint
from models.base import BaseModelRunner, ModelPrediction


class SAM3PhaseOutOfMemoryError(RuntimeError):
    """Safe phase-specific SAM 3 CUDA OOM surfaced to API callers."""

    def __init__(self, phase: str):
        self.phase = phase
        codes = {
            "image_encoding": "SAM_IMAGE_ENCODING_OOM",
            "forward_grounding": "SAM_FORWARD_GROUNDING_OOM",
            "mask_resize": "SAM_MASK_RESIZE_OOM",
            "result_transfer": "SAM_RESULT_TRANSFER_OOM",
            # Retained for compatibility with callers/tests that characterize
            # an OOM outside the narrower adapter-owned phases.
            "prompt_grounding": "SAM_PROMPT_GROUNDING_OOM",
        }
        self.code = codes.get(phase, "SAM_PROMPT_GROUNDING_OOM")
        action = {
            "image_encoding": "The image could not be encoded within available GPU memory.",
            "forward_grounding": "The prompt could not be evaluated within available GPU memory.",
            "mask_resize": "The prompt masks could not be resized within available GPU memory.",
            "result_transfer": "The prompt result could not be transferred within available GPU memory.",
        }.get(phase, "The prompt could not be evaluated within available GPU memory.")
        super().__init__(f"{action} No incomplete SAM 3 result was published.")


class _SAM3RetryPromptAfterEncode(RuntimeError):
    """Internal signal: retry only after the failed prompt frame has unwound."""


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
        self._sam_version = resolve_sam_version(descriptor)
        if (
            self._sam_version == 3
            and sys.platform == "darwin"
            and self.device.type == "mps"
        ):
            logger.warning(
                "SAM 3 is falling back from MPS to CPU on macOS because "
                "PyTorch MPS cannot reliably process its empty prompt tensors."
            )
            self.device = torch.device("cpu")
        self.model_params = model_params or {}
        self._last_low_res_logits = []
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
        # Predictor image-cache key (skip re-encoding when unchanged).
        self._last_set_image_key: str | None = None
        self._pending_prompt_image_key: str | None = None
        # Low-res logits for interactive refinement (fed back as mask_input).
        self._last_interactive_logit: np.ndarray | None = None
        self._interactive_prompt: bool = False

    @property
    def sam_version(self) -> int:
        return self._sam_version

    def mark_prompt_image(self, image_key: str | None, *, interactive: bool = False) -> None:
        """Set prompt image cache key (interactive reuses prior mask logits)."""
        self._pending_prompt_image_key = image_key
        self._interactive_prompt = bool(interactive)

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
        if changed:
            # Any device change invalidates the predictor-level image cache.
            self._last_set_image_key = None
            self._last_interactive_logit = None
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
        # Fresh weights ⇒ discard any cached image embeddings.
        self._last_set_image_key = None
        self._last_interactive_logit = None
        # Clear cached logits so we never return stale instance data.
        self._last_low_res_logits = []
        self._sam3_state = None
        self._sam3_state_image_id = None
        if self._sam_version == 3:
            self._load_sam3(weights_source, custom_path)
        elif self._sam_version == 2:
            self._load_sam2(weights_source, custom_path)
        else:
            self._load_sam1(weights_source, custom_path)

    def dispose(self) -> None:
        """Release model, predictor, processor, and prompt-cache references."""
        self._sam1_mask_generator = None
        self._sam1_predictor = None
        self._sam2_mask_generator = None
        self._sam2_predictor = None
        self._sam3_processor = None
        self._sam3_state = None
        self._sam3_state_image_id = None
        self._last_set_image_key = None
        self._pending_prompt_image_key = None
        self._last_interactive_logit = None
        self._last_low_res_logits = []
        super().dispose()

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
            prediction, retry_prompt = self._attempt_sam3_prompt(image, prompt)
            if retry_prompt:
                logger.warning(
                    "SAM 3 prompt grounding exhausted CUDA memory after a "
                    "successful image encode; retrying grounding once with the "
                    "committed image state."
                )
                # _attempt_sam3_prompt has returned, so the failed forward
                # frame and its prompt-only tensors are no longer live.
                return self._predict_with_sam3_prompt(image, prompt)
            return prediction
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

        # Construct architecture in application-controlled code, then load the
        # official tensor state dictionary explicitly through restricted mode.
        sam = sam_model_registry[model_size](checkpoint=None)
        state_dict = load_restricted_state_dict(
            checkpoint_path, map_location="cpu"
        )
        install_state_dict(sam, state_dict)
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
        if sys.platform == "darwin" and self.device.type != "cpu":
            logger.warning(
                "Forcing SAM 3 from %s to CPU before loading on macOS.",
                self.device,
            )
            self.device = torch.device("cpu")

        _ensure_sam3_backend(self.device)
        self._sam3_root = (
            Path(sam3.__file__).resolve().parent.parent if sam3 else None
        )
        if build_sam3_image_model is None or Sam3Processor is None:
            raise ImportError("SAM 3 support requires the sam3 package.")

        size_key = self._resolve_size_key(
            self.SAM3_KEY,
            weights_source,
            self.descriptor.default_size or "default",
        )
        info = checkpoint_info(self.SAM3_KEY, size_key)

        if sys.platform == "darwin" and sam3_mac is not None:
            if weights_source == "custom":
                raise NotImplementedError(
                    "Custom SAM 3 weights are not supported on macOS with sam3-mac."
                )

            checkpoint_path = ensure_sam3_checkpoint(info, getattr(self, "hf_token", None))
            bpe_path = resolve_sam3_bpe_path(self._sam3_root)
            builder_device = "cpu" if str(self.device) == "cpu" else "cuda"
            confidence_threshold = self.model_params.get("confidence_threshold", 0.5)
            sam3_model = build_sam3_image_model(
                checkpoint_path=checkpoint_path,
                bpe_path=bpe_path,
                device=builder_device,
                eval_mode=True,
                load_from_HF=False,
            )
            sam3_model = sam3_model.float().to(self.device).eval()
            self._model = sam3_model
            self._sam3_processor = Sam3Processor(
                sam3_model,
                device=self.device,
                confidence_threshold=float(confidence_threshold),
            )
            self._sam3_state = None
            self._sam3_state_image_id = None
            logger.info("SAM 3 loaded on device=%s", self.device)
            return

        if weights_source == "custom":
            if not custom_path:
                raise ValueError("Custom weights path is required for SAM 3.")
            checkpoint_path = custom_path
        else:
            checkpoint_path = ensure_sam3_checkpoint(info, getattr(self, "hf_token", None))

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

    def _predict_with_sam3(self, image: Image.Image) -> ModelPrediction:
        """SAM 3 requires a prompt; automatic mask generation is unsupported."""
        if self._sam3_processor is None:
            raise RuntimeError("SAM 3 runner was not loaded.")
        raise NotImplementedError(
            "SAM 3 does not support automatic mask generation. Provide a text, "
            "box, or point prompt instead."
        )

    def _ensure_prompt_image_set(self, predictor, image: Image.Image) -> tuple[tuple[int, int], bool]:
        """Install image onto predictor and return ((H,W), cache_hit)."""
        pending = self._pending_prompt_image_key
        if pending is not None and pending == self._last_set_image_key:
            return (image.height, image.width), True

        rgb = np.array(image.convert("RGB"))
        predictor.set_image(rgb)
        self._last_set_image_key = pending  # None forces re-encode next call
        # Fresh encode invalidates cached interactive mask.
        self._last_interactive_logit = None
        return rgb.shape[:2], False

    def _resolve_interactive_mask_input(
        self,
        user_mask_input,
        *,
        cache_hit: bool,
        has_points: bool,
    ):
        """Decide whether to reuse cached low-res logits as mask_input."""
        if user_mask_input is not None:
            return user_mask_input, False
        if not (self._interactive_prompt and cache_hit and has_points):
            return None, False
        if self._last_interactive_logit is None:
            return None, False
        return self._last_interactive_logit, True

    def _predict_with_sam1_prompt(self, image: Image.Image, prompt: SAMPrompt) -> ModelPrediction:
        if self._sam1_predictor is None:
            raise RuntimeError("SAM 1 prompt predictor is unavailable.")

        image_shape, cache_hit = self._ensure_prompt_image_set(self._sam1_predictor, image)

        point_coords, point_labels = prepare_prompt_points(prompt)
        user_mask_input = prepare_prompt_mask(self._sam1_predictor, prompt.mask)
        mask_input, used_prev_logit = self._resolve_interactive_mask_input(
            user_mask_input,
            cache_hit=cache_hit,
            has_points=point_coords is not None,
        )
        box = prepare_prompt_box(prompt)

        return self._predict_with_prompt_batch(
            self._sam1_predictor,
            image_shape,
            box=box,
            point_coords=point_coords,
            point_labels=point_labels,
            mask_input=mask_input,
            track_interactive=(self._interactive_prompt and point_coords is not None),
            interactive_refine=used_prev_logit,
        )

    def _predict_with_sam2_prompt(self, image: Image.Image, prompt: SAMPrompt) -> ModelPrediction:
        if self._sam2_predictor is None:
            raise RuntimeError("SAM 2 prompt predictor is unavailable.")

        image_shape, cache_hit = self._ensure_prompt_image_set(self._sam2_predictor, image)

        point_coords, point_labels = prepare_prompt_points(prompt)
        user_mask_input = prepare_prompt_mask(self._sam2_predictor, prompt.mask)
        mask_input, used_prev_logit = self._resolve_interactive_mask_input(
            user_mask_input,
            cache_hit=cache_hit,
            has_points=point_coords is not None,
        )
        box = prepare_prompt_box(prompt)

        return self._predict_with_prompt_batch(
            self._sam2_predictor,
            image_shape,
            box=box,
            point_coords=point_coords,
            point_labels=point_labels,
            mask_input=mask_input,
            track_interactive=(self._interactive_prompt and point_coords is not None),
            interactive_refine=used_prev_logit,
        )

    def _predict_with_sam3_prompt(self, image: Image.Image, prompt: SAMPrompt) -> ModelPrediction:
        if self._sam3_processor is None:
            raise RuntimeError("SAM 3 processor is unavailable.")

        # Prefer caller-supplied cache key to reuse encoding across identical images.
        cache_key = self._pending_prompt_image_key if self._pending_prompt_image_key is not None else id(image)
        img_w, img_h = image.size
        box_labels = normalize_box_prompt_labels(prompt)

        with torch.inference_mode(), self._sam3_autocast_context():
            encode_image = (
                self._sam3_state is None or self._sam3_state_image_id != cache_key
            )
            if encode_image:
                try:
                    base_state = self._sam3_processor.set_image(image)
                except torch.OutOfMemoryError:
                    # set_image did not return, so no complete reusable state
                    # exists and nothing may be published.
                    raise SAM3PhaseOutOfMemoryError("image_encoding") from None

                # set_image is the image-encoding transaction boundary in the
                # SAM 3 API: after it returns, dimensions and backbone_out are
                # complete and can be reused independently of prompt success.
                self._sam3_state = base_state
                self._sam3_state_image_id = cache_key
            else:
                base_state = self._sam3_state

            try:
                state = self._ground_sam3_prompt(
                    base_state, prompt, box_labels, img_w, img_h
                )
            except SAM3PhaseOutOfMemoryError:
                if encode_image:
                    # Preserve the completed image encoding and allow exactly
                    # one continuation after this failed frame unwinds.
                    raise _SAM3RetryPromptAfterEncode() from None
                raise
            except torch.OutOfMemoryError:
                if encode_image:
                    # The encoded state is valid. Signal the public prompt path
                    # to retry only after this entire failed frame unwinds.
                    raise _SAM3RetryPromptAfterEncode() from None
                else:
                    raise SAM3PhaseOutOfMemoryError("prompt_grounding") from None

        # SAM 3 does not support mask prompts; warn if a caller provides one.
        if prompt.mask is not None and np.asarray(prompt.mask).any():
            logger.warning(
                "SAM 3 does not support mask prompts; ignoring SAMPrompt.mask. "
                "Use boxes, points, or text prompts instead."
            )

        masks_tensor = state.get("masks")
        if masks_tensor is None or masks_tensor.numel() == 0:
            return ModelPrediction(boxes=[], labels=[])

        # Adapter-owned grounding returns CPU boolean masks.  Keep this
        # defensive conversion for framework compatibility without retaining
        # prompt-local CUDA outputs.
        masks_tensor = masks_tensor.squeeze(1).to(device="cpu", dtype=torch.bool)
        mask_list = [mask.numpy() for mask in masks_tensor]
        scores = state.get("scores")
        score_list = scores_to_list(scores)
        mask_list, score_list = self._filter_sam3_masks_by_prompts(
            mask_list,
            score_list,
            prompt.boxes,
            box_labels,
            prompt.positive_points or [],
            prompt.negative_points or [],
        )

        # SAM3 often returns an object as several grounded mask fragments. In
        # the Smart flow, later clicks include the previous preview as a
        # positive box anchor, so compatible fragments inside that anchor should
        # be merged into one preview instead of collapsing to the top fragment.
        if (prompt.positive_points or prompt.negative_points) and len(mask_list) > 1:
            has_positive_box = any(int(label) == 1 for label in box_labels)
            if has_positive_box and prompt.positive_points:
                merged_mask = np.zeros_like(np.asarray(mask_list[0], dtype=bool), dtype=bool)
                for mask in mask_list:
                    merged_mask |= np.asarray(mask, dtype=bool)
                mask_list = [merged_mask]
                valid_scores = []
                for score in score_list:
                    try:
                        score_value = float(score)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(score_value):
                        valid_scores.append(score_value)
                score_list = [max(valid_scores)] if valid_scores else []
            else:
                best_idx = 0
                if score_list:
                    try:
                        best_idx = int(np.argmax(np.asarray(score_list, dtype=float)))
                    except Exception:
                        best_idx = 0
                mask_list = [mask_list[best_idx]]
                score_list = [score_list[best_idx]] if best_idx < len(score_list) else score_list

        return self._prediction_from_masks(mask_list, (img_h, img_w), score_list)

    def _attempt_sam3_prompt(self, image: Image.Image, prompt: SAMPrompt):
        """Contain the failed first grounding frame before bounded continuation."""
        try:
            return self._predict_with_sam3_prompt(image, prompt), False
        except _SAM3RetryPromptAfterEncode:
            return None, True

    def _ground_sam3_prompt(
        self,
        base_state,
        prompt: SAMPrompt,
        box_labels,
        img_w: int,
        img_h: int,
    ):
        """Ground one prompt against a complete, reusable image state."""
        box_prompts = []
        for box, label in zip(prompt.boxes, box_labels):
            normalized = normalize_box_cxcywh(box, img_w, img_h)
            if normalized is not None:
                box_prompts.append((normalized, bool(label)))

        point_prompts = prepare_sam3_points(prompt, img_w, img_h)

        # Geometric-only grounding uses the same synthetic language condition
        # for every click.  Cache that complete, model-owned feature set with
        # the encoded image instead of rebuilding a large transient text
        # forward on every prompt.  User text remains prompt-local.
        if (box_prompts or point_prompts) and not prompt.text_prompt:
            self._ensure_sam3_visual_features(base_state)

        state = dict(base_state)
        if isinstance(base_state.get("backbone_out"), dict):
            state["backbone_out"] = dict(base_state["backbone_out"])

        if prompt.text_prompt:
            processor = self._sam3_processor
            text_outputs = processor.model.backbone.forward_text(
                [prompt.text_prompt], device=processor.device
            )
            state["backbone_out"].update(text_outputs)

        if box_prompts or point_prompts:
            state = self._append_sam3_geometric_prompts(
                state, box_prompts, point_prompts
            )
        elif prompt.text_prompt:
            if "geometric_prompt" not in state:
                state["geometric_prompt"] = processor.model._get_dummy_prompt()
            state = self._forward_sam3_grounding_streamed(state)
        return state

    @torch.inference_mode()
    def _ensure_sam3_visual_features(self, base_state) -> None:
        """Publish the reusable geometric-only language condition once."""
        backbone_out = base_state.get("backbone_out")
        if not isinstance(backbone_out, dict) or "language_features" in backbone_out:
            return

        processor = self._sam3_processor
        model = processor.model
        dummy_text = model.backbone.forward_text(
            ["visual"], device=processor.device
        )
        # ``forward_text`` completed successfully, so all referenced tensors
        # are valid and may be reused with this image/model generation.
        backbone_out.update(dummy_text)

    def _sam3_autocast_context(self):
        processor = self._sam3_processor
        device = getattr(processor, "device", self.device) if processor is not None else self.device
        try:
            device_type = torch.device(device).type
        except (TypeError, RuntimeError):
            device_type = str(device).split(":", 1)[0]
        if device_type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    @torch.inference_mode()
    def _append_sam3_geometric_prompts(self, state, box_prompts, point_prompts):
        """Append SAM3 box/point prompts to fresh state and run grounding once."""
        processor = self._sam3_processor
        model = processor.model
        device = processor.device

        backbone_out = state.get("backbone_out")
        if backbone_out is None:
            raise RuntimeError("SAM 3 state missing backbone features — call set_image first.")

        # If missing language features, inject a dummy "visual" prompt.
        if "language_features" not in backbone_out:
            dummy_text = model.backbone.forward_text(["visual"], device=device)
            backbone_out.update(dummy_text)

        if "geometric_prompt" not in state:
            state["geometric_prompt"] = model._get_dummy_prompt()

        if box_prompts:
            boxes = [list(box) for box, _ in box_prompts]
            labels = [bool(label) for _, label in box_prompts]
            boxes_tensor = torch.tensor(boxes, device=device, dtype=torch.float32).view(len(boxes), 1, 4)
            labels_tensor = torch.tensor(labels, device=device, dtype=torch.bool).view(len(labels), 1)
            state["geometric_prompt"].append_boxes(boxes_tensor, labels_tensor)

        if point_prompts:
            coords = [list(p) for p, _ in point_prompts]
            labels = [1 if pos else 0 for _, pos in point_prompts]
            # append_points expects (seq_len,batch,2) coords and (seq_len,batch) labels.
            pts_tensor = torch.tensor(coords, device=device, dtype=torch.float32).view(len(coords), 1, 2)
            labels_tensor = torch.tensor(labels, device=device, dtype=torch.long).view(len(labels), 1)
            state["geometric_prompt"].append_points(pts_tensor, labels_tensor)

        return self._forward_sam3_grounding_streamed(state)

    @torch.inference_mode()
    def _forward_sam3_grounding_streamed(self, state):
        """Ground once and resize retained masks one-at-a-time on CUDA.

        The upstream processor resizes every confidence-retained mask to the
        source image at once and retains both float logits and boolean masks.
        For large images that creates roughly 46.5 MiB of extra CUDA storage
        per 4032x3024 float mask.  This adapter preserves candidate ordering,
        scores, boxes, thresholds, and interpolation while ensuring only one
        full-resolution float mask is live at a time.  Returned state owns
        CPU-canonical masks only; raw model outputs never enter reusable image
        state.
        """
        processor = self._sam3_processor
        model = processor.model

        try:
            outputs = model.forward_grounding(
                backbone_out=state["backbone_out"],
                find_input=processor.find_stage,
                geometric_prompt=state["geometric_prompt"],
                find_target=None,
            )
            out_bbox = outputs["pred_boxes"]
            out_logits = outputs["pred_logits"]
            out_masks = outputs["pred_masks"]
            out_probs = out_logits.sigmoid()
            presence_score = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
            out_probs = (out_probs * presence_score).squeeze(-1)

            keep = out_probs > processor.confidence_threshold
            out_probs = out_probs[keep]
            out_masks = out_masks[keep]
            out_bbox = out_bbox[keep]
        except torch.OutOfMemoryError:
            self._log_sam3_oom_phase("forward_grounding")
            raise SAM3PhaseOutOfMemoryError("forward_grounding") from None

        cx, cy, width, height = out_bbox.unbind(-1)
        boxes = torch.stack(
            (
                cx - 0.5 * width,
                cy - 0.5 * height,
                cx + 0.5 * width,
                cy + 0.5 * height,
            ),
            dim=-1,
        )
        img_h = int(state["original_height"])
        img_w = int(state["original_width"])
        scale = boxes.new_tensor([img_w, img_h, img_w, img_h])
        boxes = boxes * scale

        cpu_masks: list[torch.Tensor] = []
        candidate_count = int(out_masks.shape[0])
        for candidate in out_masks:
            try:
                full_res = F.interpolate(
                    candidate.unsqueeze(0).unsqueeze(0),
                    (img_h, img_w),
                    mode="bilinear",
                    align_corners=False,
                ).sigmoid()
            except torch.OutOfMemoryError:
                self._log_sam3_oom_phase(
                    "mask_resize",
                    candidate_count=candidate_count,
                    image_size=(img_w, img_h),
                )
                raise SAM3PhaseOutOfMemoryError("mask_resize") from None
            try:
                cpu_masks.append(
                    self._sam3_result_to_cpu(full_res > 0.5).squeeze(0)
                )
            except torch.OutOfMemoryError:
                self._log_sam3_oom_phase(
                    "result_transfer",
                    candidate_count=candidate_count,
                    image_size=(img_w, img_h),
                )
                raise SAM3PhaseOutOfMemoryError("result_transfer") from None
            finally:
                del full_res

        try:
            cpu_boxes = self._sam3_result_to_cpu(boxes)
            cpu_scores = self._sam3_result_to_cpu(out_probs)
        except torch.OutOfMemoryError:
            self._log_sam3_oom_phase(
                "result_transfer",
                candidate_count=candidate_count,
                image_size=(img_w, img_h),
            )
            raise SAM3PhaseOutOfMemoryError("result_transfer") from None

        if cpu_masks:
            masks = torch.stack(cpu_masks, dim=0)
        else:
            masks = torch.empty((0, 1, img_h, img_w), dtype=torch.bool)

        # Publish only compact CPU-canonical prompt results into the temporary
        # state copy.  In particular, do not retain ``outputs``, CUDA logits,
        # or the upstream ``masks_logits`` field.
        state["masks"] = masks
        state["boxes"] = cpu_boxes
        state["scores"] = cpu_scores
        state.pop("masks_logits", None)
        return state

    @staticmethod
    def _sam3_result_to_cpu(value: torch.Tensor) -> torch.Tensor:
        return value.to(device="cpu")

    def _log_sam3_oom_phase(
        self,
        phase: str,
        *,
        candidate_count: int | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> None:
        """Log bounded path-free CUDA diagnostics for a genuine OOM."""
        details: dict[str, object] = {"phase": phase}
        if candidate_count is not None:
            details["candidates"] = candidate_count
        if image_size is not None:
            details["image_size"] = f"{image_size[0]}x{image_size[1]}"
        try:
            device_type = torch.device(self.device).type
        except (TypeError, RuntimeError):
            device_type = str(self.device).split(":", 1)[0]
        if torch.cuda.is_available() and device_type == "cuda":
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
                details.update(
                    allocated_bytes=int(torch.cuda.memory_allocated(self.device)),
                    reserved_bytes=int(torch.cuda.memory_reserved(self.device)),
                    free_bytes=int(free_bytes),
                    total_bytes=int(total_bytes),
                )
            except (RuntimeError, TypeError):
                pass
        logger.warning("SAM 3 CUDA OOM diagnostics: %s", details)

    @staticmethod
    def _point_in_xyxy_box(x: float, y: float, box: list[int] | tuple[int, ...]) -> bool:
        try:
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
        except Exception:
            return False
        left, right = (x1, x2) if x1 <= x2 else (x2, x1)
        top, bottom = (y1, y2) if y1 <= y2 else (y2, y1)
        return left <= x <= right and top <= y <= bottom

    @staticmethod
    def _mask_covers_point(mask_bool: np.ndarray, point) -> bool:
        """True when pixel ``point`` falls inside the boolean mask."""
        try:
            x = int(round(float(point[0])))
            y = int(round(float(point[1])))
        except (TypeError, ValueError, IndexError):
            return False
        h, w = mask_bool.shape[:2]
        if x < 0 or y < 0 or x >= w or y >= h:
            return False
        return bool(mask_bool[y, x])

    def _filter_sam3_masks_by_prompts(
        self,
        mask_list: list[np.ndarray],
        score_list: list[float],
        prompt_boxes: list[list[int]],
        prompt_labels: list[int],
        positive_points: list,
        negative_points: list,
    ) -> tuple[list[np.ndarray], list[float]]:
        """Narrow SAM 3's multi-instance output to masks that agree with the user prompt.

        * Box prompts: a mask must have its centroid inside at least one
          positive box and outside every negative box.
        * Point prompts: negative clicks are a hard veto. Positive clicks are
          ranked by agreement instead of being treated as a strict AND
          constraint, because SAM 3 can split one object into multiple masks as
          point count grows. Keeping the best-agreeing candidates avoids the
          preview going empty after several corrective clicks.
        """
        has_box_prompts = bool(prompt_boxes)
        has_point_prompts = bool(positive_points or negative_points)
        if not has_box_prompts and not has_point_prompts:
            return mask_list, score_list

        positive_boxes = [box for box, label in zip(prompt_boxes, prompt_labels) if int(label) == 1]
        negative_boxes = [box for box, label in zip(prompt_boxes, prompt_labels) if int(label) == 0]

        kept_masks: list[np.ndarray] = []
        kept_scores: list[float] = []
        ranked_point_matches: list[int] = []
        for idx, mask in enumerate(mask_list):
            mask_bool = np.asarray(mask, dtype=bool)
            if not mask_bool.any():
                continue

            ys, xs = np.nonzero(mask_bool)
            if not ys.size or not xs.size:
                continue

            if has_box_prompts:
                cx = float(xs.mean())
                cy = float(ys.mean())
                if positive_boxes and not any(self._point_in_xyxy_box(cx, cy, box) for box in positive_boxes):
                    continue
                if negative_boxes and any(self._point_in_xyxy_box(cx, cy, box) for box in negative_boxes):
                    continue

            if negative_points and any(self._mask_covers_point(mask_bool, pt) for pt in negative_points):
                continue

            positive_matches = 0
            if positive_points:
                positive_matches = sum(
                    1 for pt in positive_points if self._mask_covers_point(mask_bool, pt)
                )
                if positive_matches == 0:
                    continue

            kept_masks.append(mask)
            if idx < len(score_list):
                kept_scores.append(score_list[idx])
            ranked_point_matches.append(positive_matches)

        if positive_points and kept_masks and not positive_boxes:
            best_match_count = max(ranked_point_matches or [0])
            filtered_masks: list[np.ndarray] = []
            filtered_scores: list[float] = []
            for idx, match_count in enumerate(ranked_point_matches):
                if match_count != best_match_count:
                    continue
                filtered_masks.append(kept_masks[idx])
                if idx < len(kept_scores):
                    filtered_scores.append(kept_scores[idx])
            kept_masks = filtered_masks
            kept_scores = filtered_scores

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
        track_interactive: bool = False,
        interactive_refine: bool = False,
    ) -> ModelPrediction:
        if isinstance(box, np.ndarray) and box.ndim == 2 and box.shape[0] > 1:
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

        # Interactive magic-wand: multimask on first click; single-mask on refinements.
        use_multimask = bool(track_interactive and not interactive_refine)

        masks, scores, low_res = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
            mask_input=mask_input,
            multimask_output=use_multimask,
        )
        mask_list = mask_to_list(masks)
        score_list = scores_to_list(scores)
        low_res_list = low_res_to_list(low_res)

        if use_multimask and mask_list:
            # Keep best mask so we can feed its logits back on the next click.
            best_idx = 0
            if score_list:
                try:
                    best_idx = int(np.argmax(np.asarray(score_list, dtype=float)))
                except Exception:
                    best_idx = 0
            mask_list = [mask_list[best_idx]]
            score_list = [score_list[best_idx]] if best_idx < len(score_list) else score_list
            low_res_list = [low_res_list[best_idx]] if best_idx < len(low_res_list) else low_res_list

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
        if track_interactive and filtered_low_res:
            # Cache logits in (1,H',W') shape for next interactive refinement.
            logit = np.asarray(filtered_low_res[0], dtype=np.float32)
            if logit.ndim == 2:
                logit = logit[None, :, :]
            self._last_interactive_logit = logit
        elif track_interactive:
            # No mask produced: clear interactive cache so next click starts fresh.
            self._last_interactive_logit = None
        return self._prediction_from_masks(filtered_masks, image_shape, filtered_scores)

    def _prediction_from_masks(
        self,
        mask_arrays,
        image_shape,
        scores=None,
        *,
        score_threshold: float | None = None,
    ):
        mask_canvas = np.zeros(image_shape, dtype=np.uint16)
        boxes = []
        labels = []
        kept_scores = []
        mask_id = 1

        scores = scores or []
        for idx, mask in enumerate(mask_arrays):
            mask_bool = np.asarray(mask, dtype=bool)
            if not mask_bool.any():
                continue

            score = float(scores[idx]) if idx < len(scores) else None
            if score_threshold is not None and score is not None and score < score_threshold:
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
            if score is not None:
                kept_scores.append(score)

        final_scores = kept_scores if kept_scores else None
        mask_out = mask_canvas if mask_id > 1 else None
        return ModelPrediction(boxes=boxes, labels=labels, scores=final_scores, mask=mask_out)
