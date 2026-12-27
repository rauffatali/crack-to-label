from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any

import numpy as np
from PIL import Image
import torch

from models.base import BaseModelRunner, ModelPrediction
from core.models.yolo import (
    bind_ultralytics_weights, configure_ultralytics, default_weights_path,
    label_from_index, build_mask_canvas,
)
from core.models.weights import ensure_weights_dir, get_repo_root
from core.storage import StorageError

_ULTRALYTICS_STORAGE_ERROR = None
try:
    _config = configure_ultralytics()
    from ultralytics import YOLO
    bind_ultralytics_weights(_config)
except ImportError:
    YOLO = None
except (StorageError, OSError) as exc:
    # An unavailable optional model cache must not disable the Annotator.
    _ULTRALYTICS_STORAGE_ERROR = exc
    YOLO = None

YOLOEVPSegPredictor = None
if YOLO is not None:
    try:
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
    except Exception:
        pass


class YOLOModelRunner(BaseModelRunner):
    """Ultralytics YOLO detection/segmentation runner."""
    _cwd_lock = threading.Lock()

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
        model_name = str(getattr(descriptor, "name", "") or "").lower()
        self._is_yoloe_prompt_model = ("yolo26-e" in model_name) or ("yoloe" in model_name)

    @contextmanager
    def _weights_cwd(self):
        """Run Ultralytics calls from `weights/` so runtime assets land there."""
        weights_dir = ensure_weights_dir()
        with self._cwd_lock:
            prev_cwd = os.getcwd()
            try:
                os.chdir(weights_dir)
                yield
            finally:
                os.chdir(prev_cwd)

    def _relocate_mobileclip_artifacts(self):
        """Move already-downloaded mobileclip TorchScript blobs from repo root to weights/."""
        weights_dir = ensure_weights_dir()
        repo_root = get_repo_root()
        for src in repo_root.glob("mobileclip*.ts"):
            dst = weights_dir / src.name
            if src.resolve() == dst.resolve():
                continue
            try:
                if not dst.exists():
                    shutil.move(str(src), str(dst))
                # A pre-existing shared cache entry may differ. Do not
                # delete or replace either copy on that basis alone.
            except Exception:
                # Best-effort cleanup only.
                pass

    def load_weights(self, weights_source: str, custom_path: str):
        if _ULTRALYTICS_STORAGE_ERROR is not None:
            raise RuntimeError("Ultralytics configuration storage is unavailable. Check the application root and restart.") from _ULTRALYTICS_STORAGE_ERROR
        if YOLO is None:
            raise ImportError("Ultralytics is required for YOLO models. Install ultralytics==8.4.2.")
        if weights_source == "custom":
            if not custom_path:
                raise ValueError("Provide a path to the custom YOLO weights file.")
            weight_path = custom_path
        else:
            candidate_size = (weights_source or "").strip().lower()
            valid_sizes = {
                "n",
                "s",
                "m",
                "l",
                "x",
                "n-pf",
                "s-pf",
                "m-pf",
                "l-pf",
                "x-pf",
            }
            size_override = candidate_size if candidate_size in valid_sizes else None
            weight_path = default_weights_path(self.descriptor, size_override=size_override)

        self._relocate_mobileclip_artifacts()
        with self._weights_cwd():
            self._model = YOLO(weight_path)
        self._names = getattr(self._model, "names", None)

    def load_registered_weights(self, checkpoint, target, classes):
        """Install an explicitly trusted Trainer checkpoint from an admitted stream."""
        if _ULTRALYTICS_STORAGE_ERROR is not None:
            raise RuntimeError("Ultralytics configuration storage is unavailable. Check the application root and restart.") from _ULTRALYTICS_STORAGE_ERROR
        if YOLO is None:
            raise ImportError("Ultralytics is required for YOLO models. Install ultralytics==8.4.2.")
        from ultralytics.nn.tasks import DetectionModel, SegmentationModel
        from ultralytics.utils import ROOT, YAML
        from core.trainer.model_lake import ModelLakeError

        identity = target.model_identity
        directory = {"yolov8": "v8", "yolo11": "11", "yolo26": "26"}[identity.model_family]
        suffix = "-seg" if target.task == "segment" else ""
        template = YAML.load(ROOT / "cfg" / "models" / directory / (identity.model_family + suffix + ".yaml"))
        expected_type = SegmentationModel if target.task == "segment" else DetectionModel

        class RegisteredYOLO(YOLO):
            def _load(self, weights, task=None):
                raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
                if type(raw) is not dict:
                    raise ModelLakeError("annotation_checkpoint_incompatible")
                model = raw.get("ema") or raw.get("model")
                if type(model) is not expected_type:
                    raise ModelLakeError("annotation_checkpoint_incompatible")
                names = getattr(model, "names", None)
                if type(names) is dict and set(names) == set(range(len(classes))):
                    names = [names[index] for index in range(len(classes))]
                if (names != classes or model.model[-1].nc != len(classes)
                        or model.yaml.get("scale") != identity.model_scale
                        or any(model.yaml.get(key) != template.get(key) for key in
                               ("backbone", "head", "scales", "end2end", "reg_max"))):
                    raise ModelLakeError("annotation_checkpoint_incompatible")
                self.model = model.float().eval()
                self.task = task
                self.ckpt = None
                self.ckpt_path = None
                self.model_name = weights
                self.overrides = {"task": self.task, "model": weights}
                self.model.args = self.overrides.copy()
                self.model.names = dict(enumerate(classes))

        self._model = RegisteredYOLO(target.resource_name, task=target.task)
        self._names = self._model.names

    def load_intake_weights(self, data, initialization, target, classes):
        """Install the selected immutable original from numeric tensors only."""
        if _ULTRALYTICS_STORAGE_ERROR is not None or YOLO is None:
            raise RuntimeError("Ultralytics configuration storage is unavailable.")
        import ultralytics
        from models.ultralytics.train.tensor_weights import annotation_model

        class TensorYOLO(YOLO):
            def _load(self, weights, task=None):
                self.model = annotation_model(data, classes, initialization, ultralytics, torch)
                self.task = task
                self.ckpt = None
                self.ckpt_path = None
                self.model_name = weights
                self.overrides = {"task": self.task, "model": weights}
                self.model.args = self.overrides.copy()

        self._model = TensorYOLO(target.resource_name, task=target.task)
        self._names = self._model.names

    def bind_operational_settings(self, settings):
        from core.trainer.operational_campaign import inference_parameters
        # The selected model's exact prospective parameters cannot be replaced
        # by later annotation settings or extra prediction arguments.
        self._operational_params=inference_parameters(settings)

    def _predict_kwargs(self) -> dict:
        if getattr(self,"_operational_params",None) is not None:
            return dict(self._operational_params)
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
        return model_kwargs

    def _run_predict(self, image: Image.Image, extra_kwargs: dict | None = None):
        if self._model is None:
            raise RuntimeError("YOLO runner was not loaded.")

        model_kwargs = self._predict_kwargs()
        if extra_kwargs and getattr(self,"_operational_params",None) is None:
            model_kwargs.update(extra_kwargs)

        tmp_project = tempfile.mkdtemp(prefix="ultralytics-")
        try:
            with self._weights_cwd():
                return self._model.predict(
                    source=image,
                    device=str(self.device),
                    **model_kwargs,
                    project=tmp_project,
                    verbose=False,
                    save=False,
                )
        finally:
            shutil.rmtree(tmp_project, ignore_errors=True)

    def _prediction_from_results(self, results) -> ModelPrediction:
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

    @staticmethod
    def _split_text_classes(text_prompt: str | None) -> list[str]:
        if not text_prompt:
            return []
        chunks = [chunk.strip() for chunk in str(text_prompt).replace(";", ",").split(",")]
        return [chunk for chunk in chunks if chunk]

    @staticmethod
    def _box_from_any(box: Any) -> list[float] | None:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            return None
        try:
            x1 = float(box[0])
            y1 = float(box[1])
            x2 = float(box[2])
            y2 = float(box[3])
        except (TypeError, ValueError):
            return None
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]

    def _build_yoloe_visual_prompts(self, prompt: Any, class_to_idx: dict[str, int]) -> dict | None:
        boxes_raw = list(getattr(prompt, "boxes", None) or [])
        labels_raw = list(getattr(prompt, "box_labels", None) or [])
        if not boxes_raw:
            return None

        bboxes: list[list[float]] = []
        cls_ids: list[int] = []
        fallback_idx = len(class_to_idx)

        for idx, box in enumerate(boxes_raw):
            parsed = self._box_from_any(box)
            if parsed is None:
                continue

            label = ""
            if idx < len(labels_raw):
                label = str(labels_raw[idx] or "").strip()

            if label:
                class_id = class_to_idx.get(label)
                if class_id is None:
                    class_id = fallback_idx
                    class_to_idx[label] = class_id
                    fallback_idx += 1
            else:
                class_id = fallback_idx
                fallback_idx += 1

            bboxes.append(parsed)
            cls_ids.append(class_id)

        if not bboxes:
            return None

        return {
            "bboxes": np.asarray(bboxes, dtype=np.float32),
            "cls": np.asarray(cls_ids, dtype=np.int32),
        }

    def predict(self, image: Image.Image) -> ModelPrediction:
        results = self._run_predict(image)
        return self._prediction_from_results(results)

    def prompt_predict(self, image: Image.Image, prompt: Any) -> ModelPrediction:
        if self._model is None:
            raise RuntimeError("YOLO runner was not loaded.")
        if not self._is_yoloe_prompt_model:
            raise NotImplementedError("Prompt-based inference is not available for this YOLO model.")

        extra_kwargs: dict[str, Any] = {}
        class_names = self._split_text_classes(getattr(prompt, "text_prompt", None))

        if not class_names:
            class_names = [
                str(lbl).strip()
                for lbl in (getattr(prompt, "box_labels", None) or [])
                if str(lbl or "").strip()
            ]
            seen: set[str] = set()
            class_names = [name for name in class_names if not (name in seen or seen.add(name))]

        class_to_idx: dict[str, int] = {name: idx for idx, name in enumerate(class_names)}
        visual_prompts = self._build_yoloe_visual_prompts(prompt, class_to_idx)

        if visual_prompts is not None and not class_names:
            try:
                n_classes = int(np.max(visual_prompts["cls"])) + 1
            except Exception:
                n_classes = 0
            if n_classes > 0:
                class_names = [f"prompt_{idx}" for idx in range(n_classes)]

        if class_names:
            set_classes = getattr(self._model, "set_classes", None)
            if callable(set_classes):
                with self._weights_cwd():
                    set_classes(class_names)

        if visual_prompts is not None:
            extra_kwargs["visual_prompts"] = visual_prompts
            if YOLOEVPSegPredictor is not None:
                extra_kwargs["predictor"] = YOLOEVPSegPredictor

        results = self._run_predict(image, extra_kwargs=extra_kwargs)
        return self._prediction_from_results(results)
