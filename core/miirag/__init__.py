"""MIIRAG human-feedback learning components.

The package exposes framework-independent domain objects, local persistence,
training-adapter contracts, and model lifecycle primitives. API integration and
application orchestration build on these contracts in later commits.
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
from .store import FeedbackPoolStatus, FeedbackStore, FrozenFeedbackBatch

__all__ = [
    "FeedbackOutcome",
    "FeedbackPoolStatus",
    "FeedbackRecord",
    "FeedbackStore",
    "FrozenFeedbackBatch",
    "HumanLoopConfig",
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
