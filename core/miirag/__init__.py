"""MIIRAG human-feedback learning components.

The package exposes framework-independent domain objects, local persistence,
and explicit training-adapter contracts.  API integration and model lifecycle
services build on these contracts in later commits.
"""

from .adapters import (
    TrainingAdapter,
    TrainingAdapterRegistry,
    TrainingRequest,
    TrainingResult,
    YOLOSegmentationAdapter,
)
from .domain import FeedbackOutcome, FeedbackRecord, HumanLoopConfig
from .store import FeedbackPoolStatus, FeedbackStore, FrozenFeedbackBatch

__all__ = [
    "FeedbackOutcome",
    "FeedbackPoolStatus",
    "FeedbackRecord",
    "FeedbackStore",
    "FrozenFeedbackBatch",
    "HumanLoopConfig",
    "TrainingAdapter",
    "TrainingAdapterRegistry",
    "TrainingRequest",
    "TrainingResult",
    "YOLOSegmentationAdapter",
]
