"""MIIRAG human-feedback learning components.

The package exposes framework-independent domain objects, local persistence,
training-adapter contracts, model lifecycle primitives, reproducible data
splits, backend proposal tracking/runtime gating, candidate training/evaluation,
and a dataset-scoped orchestration service.
"""

from .adapters import (
    TrainingAdapter,
    TrainingAdapterRegistry,
    TrainingRequest,
    TrainingResult,
    YOLOSegmentationAdapter,
)
from .domain import FeedbackOutcome, FeedbackRecord, HumanLoopConfig
from .evaluation import (
    CandidateEvaluationReport,
    MetricDirection,
    MetricEvaluation,
    MetricRule,
    evaluate_candidate,
    load_evaluation_report,
    save_evaluation_report,
)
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
from .proposals import (
    AnnotationSnapshot,
    OutcomeInference,
    PendingProposal,
    PendingProposalStore,
    infer_feedback_outcome,
)
from .runtime import (
    RuntimeModelContext,
    annotation_snapshot_from_payload,
    annotation_snapshot_from_state,
    resolve_runtime_model_context,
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
from .training import CandidateTrainingCoordinator, CandidateTrainingOutcome, CandidateTrainingSpec

__all__ = [
    "AnnotationSnapshot",
    "CandidateEvaluationReport",
    "CandidateTrainingCoordinator",
    "CandidateTrainingOutcome",
    "CandidateTrainingSpec",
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
    "MetricDirection",
    "MetricEvaluation",
    "MetricRule",
    "ModelLifecycleEvent",
    "ModelVersionEntry",
    "ModelVersionRegistry",
    "ModelVersionStatus",
    "OutcomeInference",
    "PendingProposal",
    "PendingProposalStore",
    "RuntimeModelContext",
    "TrainingAdapter",
    "TrainingAdapterRegistry",
    "TrainingRequest",
    "TrainingResult",
    "YOLOSegmentationAdapter",
    "annotation_snapshot_from_payload",
    "annotation_snapshot_from_state",
    "build_feedback_split_manifest",
    "build_split_manifest",
    "evaluate_candidate",
    "infer_feedback_outcome",
    "load_evaluation_report",
    "load_feedback_split_manifest",
    "load_split_manifest",
    "resolve_runtime_model_context",
    "save_evaluation_report",
    "save_feedback_split_manifest",
    "save_split_manifest",
]
