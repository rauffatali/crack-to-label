"""Training-adapter contracts and capability registry for MIIRAG.

Inference and training intentionally use separate interfaces.  Existing
Crack-to-Label model runners continue to load and predict for every supported
model.  A model family becomes trainable only when it is explicitly registered
with this module.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping


SUPERVISED_SEGMENTATION_TARGET = "supervised_segmentation_target"
WHOLE_IMAGE_HARD_NEGATIVE = "whole_image_hard_negative"
REGION_HARD_NEGATIVE = "region_hard_negative"
CORRECTION_DELTA = "correction_delta"


@dataclass(frozen=True)
class FeedbackSignalCapabilities:
    """Model-neutral declaration of Human Loop feedback signals an adapter consumes."""

    supported_signals: frozenset[str] = field(default_factory=frozenset)

    def report(self, observed_signals: Iterable[str]) -> dict[str, list[str]]:
        observed = frozenset(
            str(value).strip()
            for value in observed_signals
            if str(value).strip()
        )
        return {
            "observed": sorted(observed),
            "supported": sorted(self.supported_signals),
            "usable": sorted(observed & self.supported_signals),
            "unsupported": sorted(observed - self.supported_signals),
        }


@dataclass(frozen=True)
class TrainingRequest:
    """Inputs required to produce one candidate model checkpoint."""

    run_id: str
    base_model_version: str
    base_checkpoint: Path
    data_config: Path
    output_dir: Path
    epochs: int = 20
    image_size: int = 640
    batch_size: int | None = None
    learning_rate: float | None = None
    device: str | None = None
    extra_args: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must not be empty.")
        if not self.base_model_version.strip():
            raise ValueError("base_model_version must not be empty.")
        if self.epochs <= 0:
            raise ValueError("epochs must be greater than zero.")
        if self.image_size <= 0:
            raise ValueError("image_size must be greater than zero.")
        if self.batch_size is not None and self.batch_size <= 0:
            raise ValueError("batch_size must be greater than zero when provided.")
        if self.learning_rate is not None and self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero when provided.")


@dataclass(frozen=True)
class TrainingResult:
    """Result produced by a successful candidate-training run."""

    adapter_id: str
    run_id: str
    base_model_version: str
    candidate_checkpoint: Path
    metrics: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


class TrainingAdapter(ABC):
    """Backend-only interface implemented by trainable model families."""

    adapter_id: str

    def feedback_signal_capabilities(self) -> FeedbackSignalCapabilities:
        """Declare Human Loop signal types this adapter can consume directly."""

        return FeedbackSignalCapabilities()

    @abstractmethod
    def train(self, request: TrainingRequest) -> TrainingResult:
        """Train/fine-tune a model and return the produced candidate checkpoint."""

        raise NotImplementedError


class TrainingAdapterRegistry:
    """Map logical model families to explicit MIIRAG training adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, TrainingAdapter] = {}

    @staticmethod
    def _normalise_family(model_family: str) -> str:
        family = str(model_family or "").strip().lower().replace("_", "-")
        if not family:
            raise ValueError("model_family must not be empty.")
        return family

    def register(self, model_family: str, adapter: TrainingAdapter) -> None:
        """Register one adapter; accidental replacement is rejected."""

        family = self._normalise_family(model_family)
        if family in self._adapters:
            raise ValueError(f"A training adapter is already registered for '{family}'.")
        if not str(getattr(adapter, "adapter_id", "") or "").strip():
            raise ValueError("Training adapter must define a non-empty adapter_id.")
        self._adapters[family] = adapter

    def is_supported(self, model_family: str) -> bool:
        """Return whether Human Loop training is available for a model family."""

        return self._normalise_family(model_family) in self._adapters

    def adapter_for(self, model_family: str) -> TrainingAdapter:
        """Return the registered adapter or raise a descriptive error."""

        family = self._normalise_family(model_family)
        try:
            return self._adapters[family]
        except KeyError as exc:
            raise KeyError(f"No MIIRAG training adapter is registered for '{family}'.") from exc

    def supported_families(self) -> tuple[str, ...]:
        """Return registered families in stable alphabetical order."""

        return tuple(sorted(self._adapters))


class YOLOSegmentationAdapter(TrainingAdapter):
    """Ultralytics YOLO segmentation fine-tuning adapter.

    Ultralytics is imported lazily so the MIIRAG foundation remains importable
    in lightweight environments.  Tests can inject `model_factory` to exercise
    the complete adapter flow without importing the ML stack.
    """

    adapter_id = "ultralytics-yolo-segmentation"
    _RESERVED_EXTRA_ARGS = {"data", "epochs", "imgsz", "project", "name", "exist_ok"}

    def __init__(self, model_factory: Callable[[str], Any] | None = None) -> None:
        self._model_factory = model_factory or self._default_model_factory

    def feedback_signal_capabilities(self) -> FeedbackSignalCapabilities:
        # The current YOLO baseline consumes final segmentation targets and
        # certified whole-image empty targets. Region-specific rejection and
        # correction-delta signals are retained for feedback-aware adapters.
        return FeedbackSignalCapabilities(
            frozenset(
                {
                    SUPERVISED_SEGMENTATION_TARGET,
                    WHOLE_IMAGE_HARD_NEGATIVE,
                }
            )
        )

    @staticmethod
    def _default_model_factory(checkpoint: str) -> Any:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on optional ML environment
            raise ImportError(
                "Ultralytics is required for the YOLO segmentation training adapter."
            ) from exc
        return YOLO(checkpoint)

    def train(self, request: TrainingRequest) -> TrainingResult:
        """Fine-tune from a base checkpoint and return the best candidate weights."""

        conflicts = self._RESERVED_EXTRA_ARGS.intersection(request.extra_args)
        if conflicts:
            joined = ", ".join(sorted(conflicts))
            raise ValueError(f"extra_args cannot override reserved training arguments: {joined}.")

        request.output_dir.mkdir(parents=True, exist_ok=True)
        model = self._model_factory(str(request.base_checkpoint))
        train_kwargs: dict[str, Any] = {
            "data": str(request.data_config),
            "epochs": request.epochs,
            "imgsz": request.image_size,
            "project": str(request.output_dir),
            "name": request.run_id,
            "exist_ok": False,
        }
        if request.batch_size is not None:
            train_kwargs["batch"] = request.batch_size
        if request.learning_rate is not None:
            train_kwargs["lr0"] = request.learning_rate
        if request.device:
            train_kwargs["device"] = request.device
        train_kwargs.update(dict(request.extra_args))

        train_result = model.train(**train_kwargs)
        save_dir = Path(getattr(train_result, "save_dir", request.output_dir / request.run_id))
        best_checkpoint = save_dir / "weights" / "best.pt"
        if not best_checkpoint.is_file():
            raise RuntimeError(
                "YOLO training completed without producing the expected weights/best.pt checkpoint."
            )

        raw_metrics = getattr(train_result, "results_dict", None)
        metrics: dict[str, float] = {}
        if isinstance(raw_metrics, Mapping):
            for key, value in raw_metrics.items():
                try:
                    metrics[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue

        return TrainingResult(
            adapter_id=self.adapter_id,
            run_id=request.run_id,
            base_model_version=request.base_model_version,
            candidate_checkpoint=best_checkpoint,
            metrics=metrics,
            metadata={
                "data_config": str(request.data_config),
                "epochs": request.epochs,
                "image_size": request.image_size,
                "batch_size": request.batch_size,
                "learning_rate": request.learning_rate,
                "device": request.device,
            },
        )
