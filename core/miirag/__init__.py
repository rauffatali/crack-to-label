"""MIIRAG human-feedback learning components.

The package exposes framework-independent domain objects, local persistence,
training-adapter contracts, model lifecycle primitives, and a dataset-scoped
orchestration service. API integration and application jobs build on these
contracts in later commits.
"""

from .adapters import (
    TrainingAdapter,
    TrainingAdapterRegistry,
    TrainingRequest,
    TrainingResult,
    YOLOSegmentationAdapter,
)
from .domain import FeedbackOutcome, FeedbackRecord, HumanLoopConfig
from .lifecycle import (
    ModelLifecycleEvent,
    ModelVersionEntry,
    ModelVersionRegistry,
    ModelVersionStatus,
)
from .service import DEFAULT_TRAINING_MODEL_FAMILY, HumanLoopService
from .store import FeedbackPoolStatus, FeedbackStore, FrozenFeedbackBatch

__all__ = [
    "DEFAULT_TRAINING_MODEL_FAMILY",
    "FeedbackOutcome",
    "FeedbackPoolStatus",
    "FeedbackRecord",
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
]
