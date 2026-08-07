"""MIIRAG human-feedback learning components.

The package exposes framework-independent domain objects, local persistence,
training-adapter contracts, model lifecycle primitives, reproducible dataset and
feedback splits, and a dataset-scoped orchestration service.
"""

from .adapters import (
    TrainingAdapter,
    TrainingAdapterRegistry,
    TrainingRequest,
    TrainingResult,
    YOLOSegmentationAdapter,
)
from .domain import FeedbackOutcome, FeedbackRecord, HumanLoopConfig
from .feedback_split import (
    FeedbackSplitConfig,
    FeedbackSplitManifest,
    build_feedback_split_manifest,
    load_feedback_split_manifest,
    save_feedback_split_manifest,
)
from .lifecycle import (
    ModelLifecycleEvent,
    ModelVersionEntry,
    ModelVersionRegistry,
    ModelVersionStatus,
)
from .service import DEFAULT_TRAINING_MODEL_FAMILY, HumanLoopService
from .splits import (
    DatasetSplitConfig,
    DatasetSplitManifest,
    build_split_manifest,
    load_split_manifest,
    save_split_manifest,
)
from .store import FeedbackPoolStatus, FeedbackStore, FrozenFeedbackBatch

__all__ = [
    "DEFAULT_TRAINING_MODEL_FAMILY",
    "DatasetSplitConfig",
    "DatasetSplitManifest",
    "FeedbackOutcome",
    "FeedbackPoolStatus",
    "FeedbackRecord",
    "FeedbackSplitConfig",
    "FeedbackSplitManifest",
    "FeedbackStore",
    "FrozenFeedbackBatch",
    "HumanLoopConfig",
    "HumanLoopService",
    "ModelLifecycleEvent",
    "ModelVersionEntry",
    "ModelVersionRegistry",
    "ModelVersionStatus",
    "TrainingAdapter",
    "TrainingAdapterRegistry",
    "TrainingRequest",
    "TrainingResult",
    "YOLOSegmentationAdapter",
    "build_feedback_split_manifest",
    "build_split_manifest",
    "load_feedback_split_manifest",
    "load_split_manifest",
    "save_feedback_split_manifest",
    "save_split_manifest",
]
