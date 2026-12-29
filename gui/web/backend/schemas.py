"""
Pydantic v2 models for all API request / response shapes.
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field
from pydantic import field_validator, model_serializer, model_validator
import math

from .services.inference_devices import Device, DevicePolicy

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class DatasetLoadRequest(BaseModel):
    path: str
    # When true, skip expensive structure validation in /dataset/load.
    skip_validation: bool = False
    # Optional class-label override selected by user during setup/restore.
    labels: Optional[List[str]] = None
    # When true, clear in-memory per-image annotation cache for same-path fast loads.
    reset_annotations: bool = False


class AppProgressStats(BaseModel):
    """Statistics derived only from recognized Crack to Label output roots."""

    processed_images: int = 0
    remaining_images: int = 0
    progress_percent: float = 0.0
    formats: List[str] = Field(default_factory=list)
    bbox_files: int = 0
    polygon_files: int = 0
    mask_files: int = 0
    total_boxes: int = 0
    total_polygons: int = 0
    formats_breakdown: Dict[str, Dict[str, int]] = Field(default_factory=dict)


class DatasetStats(BaseModel):
    total_images: int
    # Unique images represented by dataset-native source/reference annotations.
    annotated_images: int
    # Unique images with meaningful Crack to Label output (review progress).
    app_annotated_images: int = 0
    # Whether a recognized canonical or legacy app-output root exists.
    has_app_output: bool = False
    # Output-only statistics. Root fields above remain source-only.
    app_progress: AppProgressStats = Field(default_factory=AppProgressStats)
    formats: List[str]
    # Optional richer stats for Setup preview (CTk parity)
    bbox_files: int = 0
    polygon_files: int = 0
    mask_files: int = 0
    total_boxes: int = 0
    total_polygons: int = 0
    formats_breakdown: Dict[str, Dict[str, int]] = Field(default_factory=dict)


class ImageInfo(BaseModel):
    id: int
    filename: str
    rel_path: str


class DatasetLoadResponse(BaseModel):
    review_generation: Optional[str] = None
    success: bool
    message: str
    images: List[ImageInfo]
    labels: List[str]
    source_labels: List[str] = Field(default_factory=list)
    stats: Optional[DatasetStats] = None


class DatasetValidateResponse(BaseModel):
    valid: bool
    message: str
    stats: Optional[DatasetStats] = None


# ---------------------------------------------------------------------------
# Annotations
# ---------------------------------------------------------------------------


class AnnotationProvenanceData(BaseModel):
    origin: str = "unknown"
    ai_assisted: bool = False
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    initial_score: Optional[float] = None
    human_modified: bool = False
    human_confirmed: Optional[bool] = None

    @field_validator("origin")
    @classmethod
    def _origin(cls, value: str) -> str:
        value = str(value or "unknown").strip().lower()
        if value not in {"manual", "ai", "imported", "derived", "unknown"}:
            raise ValueError("invalid provenance origin")
        return value

    @field_validator("initial_score")
    @classmethod
    def _score(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(float(value)):
            raise ValueError("initial_score must be finite")
        return value

    @field_validator("model_id", "model_version")
    @classmethod
    def _identifier(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value = str(value).strip()
        if len(value) > 160:
            raise ValueError("provenance identifier is too long")
        return value or None


class AnnotationData(BaseModel):
    boxes: List[List[float]] = Field(
        default_factory=list,
        description="Bounding boxes in [[x1, y1, x2, y2], ...] image-pixel coords",
    )
    box_labels: List[str] = Field(default_factory=list)
    box_instance_ids: List[int] = Field(default_factory=list)
    box_severity: List[str] = Field(default_factory=list)
    box_visibility: List[str] = Field(default_factory=list)
    box_confidence: List[str] = Field(default_factory=list)
    box_repair_condition: List[str] = Field(default_factory=list)
    box_crack_type: List[str] = Field(default_factory=list)
    box_needs_review: List[bool] = Field(default_factory=list)
    box_candidate_classes: List[List[str]] = Field(default_factory=list)
    box_review_status: List[str] = Field(default_factory=list)
    box_provenance: List[Optional[AnnotationProvenanceData]] = Field(default_factory=list)
    polygons: List[List[List[float]]] = Field(
        default_factory=list,
        description="Polygons as [[[x, y], ...], ...] image-pixel coords",
    )
    polygon_labels: List[str] = Field(default_factory=list)
    polygon_instance_ids: List[int] = Field(default_factory=list)
    polygon_severity: List[str] = Field(default_factory=list)
    polygon_visibility: List[str] = Field(default_factory=list)
    polygon_confidence: List[str] = Field(default_factory=list)
    polygon_repair_condition: List[str] = Field(default_factory=list)
    polygon_crack_type: List[str] = Field(default_factory=list)
    polygon_needs_review: List[bool] = Field(default_factory=list)
    polygon_candidate_classes: List[List[str]] = Field(default_factory=list)
    polygon_review_status: List[str] = Field(default_factory=list)
    polygon_provenance: List[Optional[AnnotationProvenanceData]] = Field(default_factory=list)


from core.trainer.annotation_feedback import AutomaticFeedbackSave, DetectContext, FeedbackSave


class SaveAnnotationRequest(AnnotationData):
    """Annotation save payload (frontend may send fractional polygon coords)."""
    polygons: List[List[List[float]]] = Field(default_factory=list)

    export_formats: List[str] = Field(default_factory=list)
    save_severity_annotations: bool = False
    feedback: FeedbackSave | None = None
    automatic_feedback: AutomaticFeedbackSave | None = None


class TrainerAdoptionRequest(BaseModel):
    expected_raw_identity: str = Field(pattern=r"^[0-9a-f]{64}$")


class TrainerApprovalRequest(BaseModel):
    expected_raw_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    state: Literal["approved_for_training", "confirmed_empty"]
    reviewer: Optional[str] = Field(default=None, max_length=120)
    note: Optional[str] = Field(default=None, max_length=500)


class TrainerApprovalRevocationRequest(BaseModel):
    expected_raw_identity: str = Field(pattern=r"^[0-9a-f]{64}$")


class TrainerCompositionSource(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    scope: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    partition_id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    member_ids: list[Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]] | None = Field(default=None, min_length=1, max_length=3000)
    require_feedback: bool = False


class TrainerCompositionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version_id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    role: Literal["best", "last"]
    sources: list[TrainerCompositionSource] = Field(min_length=1, max_length=12)
    replay_count: int = Field(ge=0, le=2998)
    replay_seed: int = Field(ge=0, le=2**32 - 1)
    use_corrected_replay: bool = False


class TrainerPartitionAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    snapshot_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    settings: Dict[str, Any]
    merges: List[List[str]] = Field(default_factory=list, max_length=2000)
    dismissed: List[List[str]] = Field(default_factory=list, max_length=2000)
    manual_roles: Dict[str, Literal["train", "validation", "test", "excluded"]] = Field(default_factory=dict)
    manual_groups: Dict[str, str] = Field(default_factory=dict)


class TrainerPartitionFreezeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    analysis_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    review_confirmed: Literal[True]


class TrainerReviewedApprovalMember(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stable_image_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_raw_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    state: Literal["approved_for_training", "confirmed_empty"]


class TrainerReviewedApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_scope: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_binding: str = Field(pattern=r"^[0-9a-f]{64}$")
    members: List[TrainerReviewedApprovalMember] = Field(min_length=1, max_length=95)
    purpose: Literal["training", "held_out_evaluation"] = "training"

    @model_validator(mode="after")
    def approval_batch_limit(self):
        if self.purpose == "training" and len(self.members) > 20:
            raise ValueError("Training approval accepts at most 20 members.")
        return self


class TrainerLifecycleResponse(BaseModel):
    stable_image_id: str
    current_raw_identity: Optional[str] = None
    adopted_identity: Optional[str] = None
    approved_identity: Optional[str] = None
    state: str
    reason_code: Optional[str] = None
    eligible: bool
    annotation_count: Optional[int] = None
    class_map_digest: Optional[str] = None
    approval_state: Optional[str] = None


class TrainerInventoryItem(BaseModel):
    image_id: int
    stable_image_id: str
    normalized_rel_path: str
    current_raw_identity: Optional[str] = None
    adopted_identity: Optional[str] = None
    approved_identity: Optional[str] = None
    state: Literal["invalid", "requires_adoption", "awaiting_approval", "stale", "approved"]
    eligible: bool
    reason_code: Optional[str] = None
    annotation_count: Optional[int] = None
    class_map_digest: Optional[str] = None
    approval_state: Optional[str] = None
    annotation_mode: Literal["empty", "nonempty", "unknown"]


class TrainerInventorySummary(BaseModel):
    total_images: int
    candidate_images: int
    invalid: int
    requires_adoption: int
    awaiting_approval: int
    stale: int
    approved: int
    eligible: int
    ineligible: int
    confirmed_empty: int
    nonempty_approved: int
    matched_count: int


class TrainerInventoryResponse(BaseModel):
    schema_version: int
    dataset_binding: str
    inventory_token: str
    ordering_version: str
    summary: TrainerInventorySummary
    matched_count: int
    page: int
    page_size: int
    total_pages: int
    items: List[TrainerInventoryItem]


StableImageId = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class TrainerSelectionRequest(BaseModel):
    inventory_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    mode: Literal["all_eligible", "first_n_eligible", "explicit_ids"]
    count: Optional[int] = Field(default=None, ge=1)
    stable_image_ids: Optional[List[StableImageId]] = None


class TrainerSelectionItem(BaseModel):
    stable_image_id: str
    normalized_rel_path: str
    current_raw_identity: Optional[str] = None
    state: str
    eligible: bool
    annotation_count: Optional[int] = None
    approval_state: Optional[str] = None


class TrainerSelectionRejection(BaseModel):
    stable_image_id: str
    reason_code: str
    state: Optional[str] = None


class TrainerSelectionResponse(BaseModel):
    fresh_inventory_token: str
    selected: List[TrainerSelectionItem]
    rejected: List[TrainerSelectionRejection]
    available_eligible_count: int
    selected_count: int
    rejected_count: int
    shortfall: Optional[int] = None


class TrainerSnapshotSpecRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    inventory_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    stable_image_ids: List[StableImageId] = Field(min_length=1)


class TrainerSelectedMember(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    stable_image_id: StableImageId
    current_raw_identity: StableImageId
    approval_state: Literal["approved_for_training", "confirmed_empty"]


class TrainerSelectedSnapshotRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    project_scope: StableImageId
    dataset_binding: StableImageId
    members: List[TrainerSelectedMember] = Field(min_length=1)


class TrainerHeldOutSnapshotRequest(TrainerSelectedSnapshotRequest):
    members: List[TrainerSelectedMember] = Field(min_length=1, max_length=95)


class TrainerSnapshotClass(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    class_id: int = Field(ge=0)
    label: str


class TrainerSnapshotMember(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    stable_image_id: StableImageId
    normalized_rel_path: str
    current_raw_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    adopted_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    approved_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    lifecycle_state: Literal["approved"]
    approval_state: Literal["approved_for_training", "confirmed_empty"]
    annotation_count: int = Field(ge=0)
    class_map_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class TrainerSnapshotSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    member_count: int = Field(ge=1)
    annotation_count_total: int = Field(ge=0)
    confirmed_empty_count: int = Field(ge=0)
    class_count: int = Field(ge=0)


class TrainerSnapshotSpecResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: int
    raw_identity_schema_version: int
    spec_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    spec_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    class_map_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    class_map: List[TrainerSnapshotClass]
    members: List[TrainerSnapshotMember]
    summary: TrainerSnapshotSummary
    created_at: str
    app_version: Optional[str] = None


class TrainerMaterializationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    spec: TrainerSnapshotSpecResponse


class TrainerMaterializedSnapshotResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    snapshot_id: StableImageId
    snapshot_digest: StableImageId
    spec_digest: StableImageId
    summary: TrainerSnapshotSummary
    materialized: Literal[True]
    verified: Literal[True]
    reused: bool


class TrainerAutomaticSplitPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["automatic"]
    algorithm_version: int = Field(ge=1, le=1)
    seed: int = Field(ge=0, le=2147483647)
    validation_percent: int = Field(ge=1, le=50)


class TrainerExplicitSplitPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["explicit"]
    policy_version: int = Field(ge=1, le=1)


class TrainerExplicitSplitRequest(TrainerExplicitSplitPolicy):
    train_member_ids: List[StableImageId] = Field(min_length=1)
    validation_member_ids: List[StableImageId] = Field(min_length=1)


class TrainerCheckpointIdentityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    managed_reference: str


class TrainerCheckpointContentIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1]
    artifact_kind: Literal["opaque_checkpoint_file"]
    byte_count: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_content_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_content_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class TrainerCheckpointIdentityResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    managed_reference: str
    content_identity: TrainerCheckpointContentIdentity


class TrainerDatasetSplitPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    snapshot_id: str
    split: Annotated[TrainerAutomaticSplitPolicy | TrainerExplicitSplitRequest, Field(discriminator="kind")]


class TrainerDatasetSplitPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: int = Field(ge=1, le=1)
    split_plan_id: StableImageId
    split_plan_digest: StableImageId
    snapshot_id: StableImageId
    spec_digest: StableImageId
    class_map_digest: StableImageId
    split_policy: Annotated[TrainerAutomaticSplitPolicy | TrainerExplicitSplitPolicy, Field(discriminator="kind")]
    train_member_ids: List[StableImageId] = Field(min_length=1)
    validation_member_ids: List[StableImageId] = Field(min_length=1)


class TrainerSplitSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    member_count: int = Field(ge=1)
    positive_member_count: int = Field(ge=0)
    confirmed_empty_member_count: int = Field(ge=0)
    annotation_primitive_count: int = Field(ge=0)


class TrainerSplitSummaries(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    train: TrainerSplitSummary
    validation: TrainerSplitSummary


class TrainerSplitDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    code: Literal["zero_positive_members", "empty_class_map", "tiny_validation_split",
                  "high_confirmed_empty_fraction", "split_allocation_adjusted"]
    split: Optional[Literal["train", "validation"]] = None


class TrainerDatasetSplitPlanResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    split_plan: TrainerDatasetSplitPlan
    class_map: List[TrainerSnapshotClass]
    summaries: TrainerSplitSummaries
    diagnostics: List[TrainerSplitDiagnostic]


# ---------------------------------------------------------------------------
# AI
# ---------------------------------------------------------------------------


class AICategory(BaseModel):
    name: str
    available: bool


class AIModelInfo(BaseModel):
    name: str
    provider: str = ""
    description: str
    source: Optional[str] = None
    source_label: str = ""
    backend: str = "native"
    runner_key: str = ""
    sizes: List[str]
    default_size: str
    size_labels: Dict[str, str]
    checkpoint_ids: Dict[str, str] = Field(default_factory=dict)
    supported_devices: List[str] = Field(default_factory=list)
    explicit_devices: list[Device] = Field(default_factory=list)
    gated: bool = False
    auth_provider: Optional[str] = None
    repository_id: Optional[str] = None
    repository_revision: Optional[str] = None
    repository_filename: Optional[str] = None
    repository_access_url: Optional[str] = None
    repository_ids: Dict[str, str] = Field(default_factory=dict)
    repository_filenames: Dict[str, str] = Field(default_factory=dict)


class InferenceDevices(BaseModel):
    available: list[Device]
    cuda_name: str | None = None


class AIConfigRequest(BaseModel):
    device: DevicePolicy = "auto"
    category: str
    model: str
    size: str
    weights: str = "pretrained"
    custom_path: Optional[str] = None
    source_type: Optional[str] = None
    trust_acknowledged: bool = False
    load_attempt_id: Optional[str] = None


class HFAuthValidateRequest(BaseModel):
    model_id: str
    category: Optional[str] = None
    size: Optional[str] = None
    token: str
    load_attempt_id: Optional[str] = None


class HFAuthStatusResponse(BaseModel):
    configured: bool = False
    source: str = "none"
    validation: str = "unknown"
    account: Optional[str] = None
    persistence_confirmed: bool = False


class HFAuthValidateResponse(BaseModel):
    valid: bool
    code: str
    message: str
    account: Optional[str] = None
    repository_id: Optional[str] = None
    repository_access: bool = False
    persistence_confirmed: bool = False
    load_attempt_id: Optional[str] = None


class SAMPromptData(BaseModel):
    boxes: List[List[int]] = Field(default_factory=list)
    box_labels: Optional[List[Optional[str]]] = None
    # Optional per-box prompt signs for SAM 3: 1=positive, 0=negative
    box_prompt_labels: Optional[List[int]] = None
    positive_points: List[List[int]] = Field(default_factory=list)
    negative_points: List[List[int]] = Field(default_factory=list)
    # Optional text prompt (CTk parity where supported)
    text_prompt: Optional[str] = None
    # Optional mask prompt polygon (SAM v1/v2 only; SAM 3 does not support masks)
    mask_polygon: Optional[List[List[int]]] = None
    # Optional batch mask prompts (multiple polygons, image-pixel coords)
    mask_polygons: Optional[List[List[List[int]]]] = None


class PredictRequest(BaseModel):
    image_id: int
    prompt: Optional[SAMPromptData] = None
    # Interactive refinement (magic-wand): feed previous mask back when supported
    interactive: bool = False
    capture_proposals: bool = False
    proposal_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    detect_context: DetectContext | None = None


class AIRuntimeIdentity(BaseModel):
    requested_device: DevicePolicy | None = None
    display_name: str | None = None
    source_type: str | None = None
    source_label: str | None = None
    role: str | None = None
    destination_scope: str | None = None
    dataset_generation: int | None = None
    selection_mode: Literal["active", "session", "preview"] | None = None
    model: str
    scale: str | None = None
    family: str | None = None
    task: str | None = None
    version_id: str | None = None
    checkpoint_sha256: str | None = None
    project_scope: str | None = None
    preview: bool = False
    generation: str | None = None
    device: str | None = None


class PredictResponse(BaseModel):
    proposal_ids: List[str] = Field(default_factory=list)
    feedback_batch_id: str | None = None
    feedback_warning: str | None = None
    provenance: AIRuntimeIdentity | None = None
    boxes: List[List[float]]
    labels: List[str]
    scores: List[float]
    polygons: List[List[List[int]]]


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class MaskSettings(BaseModel):
    polygon_detail: float = 0.1
    polygon_min_area: int = 10
    use_connected_components: bool = False
    connectivity: int = 8
    min_area_px: int = 100
    gap_closing: int = 2


class AISettings(BaseModel):
    min_area: int = 0
    confidence: float = 0.25
    iou_threshold: float = 0.45
    # Per-model extra params (stored as JSON for heterogeneous models)
    model_params: Dict[str, Any] = Field(default_factory=dict)


class SettingsData(BaseModel):
    mask: MaskSettings = Field(default_factory=MaskSettings)
    ai: AISettings = Field(default_factory=AISettings)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


class ExportRequest(BaseModel):
    formats: List[str] = Field(
        description=(
            "Subset of: yolo_bbox, yolo_seg, coco, voc, "
            "mask_binary, mask_multiclass, mask_instance, mask_rgb, metadata_json"
            " (compatibility: voc_bbox and voc_seg are also accepted)"
        )
    )
    save_severity_annotations: bool = False
    project_scope: Optional[str] = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    source_dataset_id: Optional[str] = None
    mapping_version: str = "1.0.0"
    taxonomy_version: str = "1.0.0"
    protocol_version: str = "1.0.0"
    annotation_release_version: str = "1.0.0"


class JobResponse(BaseModel):
    job_id: str


class JobStatus(BaseModel):
    progress: float
    message: str
    done: bool
    error: Optional[str] = None
    # True while the job can still be stopped without having written anything.
    cancellable: bool = False


class DatasetValidateJobStatus(JobStatus):
    stats: Optional[DatasetStats] = None


# ---------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------


CollectorProvider = Literal["google", "mapillary", "kartaview"]


class CollectorApiKeyStatus(BaseModel):
    """Legacy single-provider status (retained for backward compat)."""

    present: bool


class CollectorProvidersStatus(BaseModel):
    """Per-provider API credential presence."""

    google: bool = False
    mapillary: bool = False
    kartaview: bool = False


class CollectorApiKeyRequest(BaseModel):
    api_key: str
    provider: CollectorProvider = "google"


class CollectorGeocodeRequest(BaseModel):
    country: str = ""
    city: str = ""
    start_street: str = ""
    end_street: str = ""
    start_address: Optional[str] = None
    end_address: Optional[str] = None


class CollectorGeocodeResponse(BaseModel):
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float


class CollectorFocusRequest(BaseModel):
    country: str = ""
    city: str = ""
    street: str = ""
    address: Optional[str] = None


class CollectorFocusResponse(BaseModel):
    lat: float
    lon: float


# Provider-specific capture settings

class GoogleCaptureSettings(BaseModel):
    pitch_min: float = -50.0
    pitch_max: float = -50.0
    fov_min: float = 85.0
    fov_max: float = 85.0
    heading_min: float = 90.0
    heading_max: float = 90.0
    image_width: int = Field(default=640, ge=1, le=640)
    image_height: int = Field(default=640, ge=1, le=640)
    scale: Literal[1, 2] = 1


class MapillaryCaptureSettings(BaseModel):
    radius: float = Field(default=10.0, ge=1.0, le=25.0)
    resolution: Literal["256", "1024", "2048", "original"] = "1024"
    is_pano: Optional[bool] = None
    start_captured_at: Optional[str] = None
    end_captured_at: Optional[str] = None
    max_images: int = Field(default=0, ge=0)


class KartaViewCaptureSettings(BaseModel):
    radius: float = Field(default=25.0, ge=1.0, le=5000.0)
    resolution: Literal["thumbnail", "large", "original"] = "large"
    date: Optional[str] = None
    max_images: int = Field(default=0, ge=0)


# Test/start payloads

class CollectorTestRequest(BaseModel):
    """Single-image preview (provider-specific fields apply)."""

    provider: CollectorProvider = "google"
    lat: float
    lon: float
    # Google-only angles (kept optional for BC with existing clients)
    pitch_min: float = -50.0
    pitch_max: float = -50.0
    fov_min: float = 85.0
    fov_max: float = 85.0
    heading_min: float = 90.0
    heading_max: float = 90.0
    image_width: int = Field(default=640, ge=1, le=640)
    image_height: int = Field(default=640, ge=1, le=640)
    scale: Literal[1, 2] = 1
    # Provider-specific extras
    mapillary: Optional[MapillaryCaptureSettings] = None
    kartaview: Optional[KartaViewCaptureSettings] = None


class CollectorStartRequest(BaseModel):
    provider: CollectorProvider = "google"
    dataset_path: Optional[str] = None
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float
    interval: float = 10.0

    # Google settings (kept top-level for BC with existing clients)
    pitch_min: float = -50.0
    pitch_max: float = -50.0
    fov_min: float = 85.0
    fov_max: float = 85.0
    heading_min: float = 90.0
    heading_max: float = 90.0
    image_width: int = Field(default=640, ge=1, le=640)
    image_height: int = Field(default=640, ge=1, le=640)
    scale: Literal[1, 2] = 1

    # Provider-specific settings
    mapillary: Optional[MapillaryCaptureSettings] = None
    kartaview: Optional[KartaViewCaptureSettings] = None


class CollectorJobStatus(JobStatus):
    images_added: int = 0
    stopped: bool = False
    collected_rel_paths: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Image metadata (extended)
# ---------------------------------------------------------------------------


class ImageMetadata(BaseModel):
    id: int
    filename: str
    rel_path: str
    width: int
    height: int
    has_mask: bool
    has_box_source: bool = False
    has_polygon_source: bool = False


# ---------------------------------------------------------------------------
# AI status
# ---------------------------------------------------------------------------


class AIStatusResponse(BaseModel):
    loaded_model: AIRuntimeIdentity | None = None
    requested_model: AIRuntimeIdentity | None = None
    loaded: bool
    loading: bool
    model: Optional[str] = None
    progress: float
    message: str
    prompt_family: str = Field(
        default="none",
        description="Prompt model family: one of 'none', 'sam', or 'yoloe'.",
    )
    supports_prompt: bool = Field(
        default=False,
        description="True when the loaded model accepts prompt-guided inference.",
    )
    supports_box_prompt: bool = False
    supports_text_prompt: bool = False
    supports_point_prompt: bool = False
    supports_mask_prompt: bool = False
    supports_interactive_prompt: bool = False
    error_code: Optional[str] = None
    load_attempt_id: Optional[str] = None
    auth_required: bool = False


# ---------------------------------------------------------------------------
# Generic success response
# ---------------------------------------------------------------------------


class SuccessResponse(BaseModel):
    success: bool = True
    message: Optional[str] = None
    load_attempt_id: Optional[str] = None


class AnnotationSaveResponse(SuccessResponse):
    feedback_warning: str | None = None
    confirmed_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Settings schema (static description of all setting fields)
# ---------------------------------------------------------------------------


class SettingFieldSchema(BaseModel):
    key: str
    label: str
    type: str  # "float" | "int" | "bool" | "enum"
    default: Any
    min: Optional[float] = None
    max: Optional[float] = None
    options: Optional[List[Any]] = None
    description: Optional[str] = None


class SettingsGroupSchema(BaseModel):
    group: str
    fields: List[SettingFieldSchema]


class SettingsSchemaResponse(BaseModel):
    groups: List[SettingsGroupSchema]

# Passive persisted-run projections. These values do not attest process liveness.
from pydantic import AfterValidator


def _run_uuid(value):
    from core.trainer.training_run import _uuid
    _uuid(value)
    return value


def _run_scope(value):
    from core.trainer.training_run import _sha
    _sha(value)
    return value


def _run_time(value):
    from core.trainer.training_run import _timestamp
    _timestamp(value)
    return value


RunId = Annotated[str, AfterValidator(_run_uuid)]
RunScope = Annotated[str, AfterValidator(_run_scope)]
RunTime = Annotated[str, AfterValidator(_run_time)]


class _RunReadModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TrainerRunProgress(_RunReadModel):
    phase: Literal["contract_probe"]
    completed: Annotated[int, Field(ge=0, le=1)]
    total: Literal[1]


class TrainerRunResult(_RunReadModel):
    kind: Literal["contract_probe"]
    passed: Literal[True]
    worker_protocol_version: Literal[1]


class TrainerProviderProgress(_RunReadModel):
    phase: Literal["ultralytics_train_v1"]
    completed: Annotated[int, Field(ge=0, le=500)]
    total: Annotated[int, Field(ge=1, le=500)]

    @model_validator(mode="after")
    def bounded_epochs(self):
        from core.trainer.training_run import _provider_progress
        _provider_progress(self.model_dump())
        return self


class TrainerProviderResult(_RunReadModel):
    kind: Literal["ultralytics_train_v1"]
    worker_protocol_version: Annotated[int, Field(ge=2, le=2)]
    completed_epochs: Annotated[int, Field(ge=1, le=500)]
    request_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    output_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class TrainerRunError(_RunReadModel):
    code: Literal["plan_revalidation_failed", "executor_unavailable", "runtime_missing",
                  "runtime_conflict", "worker_start_failed", "worker_start_timeout",
                  "worker_protocol_mismatch", "worker_exit_nonzero", "worker_terminal_missing",
                  "worker_lost", "ownership_unverified", "cancellation_requires_intervention"]


class TrainerProviderError(_RunReadModel):
    code: Literal["provider_preflight_failed", "provider_execution_failed",
                  "provider_output_invalid", "provider_quota_exceeded", "cuda_out_of_memory", "cuda_amp_incompatible",
                  "provider_training_timeout", "provider_heartbeat_timeout",
                  "provider_native_exit_timeout", "provider_staging_verification_timeout"]


RunProgress = Annotated[TrainerRunProgress | TrainerProviderProgress, Field(discriminator="phase")]
RunResult = Annotated[TrainerRunResult | TrainerProviderResult, Field(discriminator="kind")]
RunError = TrainerRunError | TrainerProviderError


class TrainerRunExit(_RunReadModel):
    observed_at: RunTime
    exit_code: Annotated[int, Field(ge=-(2 ** 31), le=2 ** 32 - 1)]


class TrainerRecoveryCheckpoint(_RunReadModel):
    phase_epoch: Annotated[int, Field(ge=1, le=499)]
    bytes: Annotated[int, Field(ge=1, le=288 << 20)]
    sha256: StableImageId
    cumulative_epoch: Annotated[int, Field(ge=1, le=499)]
    target_epoch: Annotated[int, Field(ge=2, le=500)]
    source_recovery_sha256: StableImageId
    cessation_recorded: bool


class TrainerContinuationProgress(_RunReadModel):
    source_run_id: RunId
    source_epoch: Annotated[int, Field(ge=1, le=499)]
    target_epoch: Annotated[int, Field(ge=2, le=500)]
    mode: Literal["same_dataset", "expanded", "recovery"]


class TrainerRunRecord(_RunReadModel):
    run_id: RunId
    plan_id: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    submission_id: RunId | None = None
    retry_of: RunId | None = None
    execution_kind: Literal["contract_probe", "ultralytics_train_v1"]
    state: Literal["CREATED", "STARTING", "RUNNING", "CANCEL_REQUESTED",
                   "SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"]
    revision: Annotated[int, Field(ge=1, le=65535)]
    last_event_sequence: Annotated[int, Field(ge=1, le=65535)]
    created_at: RunTime
    updated_at: RunTime
    started_at: RunTime | None
    finished_at: RunTime | None
    cancel_requested_at: RunTime | None
    progress: RunProgress
    result: RunResult | None
    error: RunError | None
    process_exit: TrainerRunExit | None
    archive_eligible: bool | None = None
    recovery_checkpoint: TrainerRecoveryCheckpoint | None = None
    continuation: TrainerContinuationProgress | None = None
    resume_candidate: bool | None = None
    evaluation_intake_id: StableImageId | None = None
    evaluation_source_run_id: RunId | None = None
    evaluation_dataset: Literal["training_validation", "independent_test"] | None = None
    evaluation_checkpoint_role: Literal["best", "last"] | None = None

    @model_validator(mode="after")
    def coherent_execution(self):
        from core.trainer import training_run as domain
        domain._outcome(self.state, self.result.model_dump() if self.result else None,
                        self.error.model_dump() if self.error else None)
        if self.progress.phase != self.execution_kind:
            raise ValueError("Progress kind differs from execution kind.")
        if self.execution_kind == "contract_probe" and type(self.error) is TrainerProviderError:
            raise ValueError("Provider failure cannot describe a probe.")
        if self.state == "SUCCEEDED":
            if (self.result.kind != self.execution_kind
                    or self.progress.completed != self.progress.total
                    or (type(self.result) is TrainerProviderResult
                        and self.result.completed_epochs != self.progress.total)):
                raise ValueError("Success requires complete matching execution evidence.")
        return self


class TrainerProjectScopeResponse(_RunReadModel):
    project_scope: RunScope


class TrainerRunCancelRequest(_RunReadModel):
    project_scope: RunScope
    expected_revision: Annotated[int, Field(ge=1, le=65535)]


class TrainerRetryRequest(TrainerRunCancelRequest):
    submission_id: RunId
    source_run_id: RunId


class TrainerSubmissionRecoveryRequest(TrainerRunCancelRequest):
    expected_run_revision: Annotated[int, Field(ge=1, le=65535)] | None = None


class TrainerHistoryArchiveEntry(_RunReadModel):
    kind: Literal["run", "submission"]
    id: RunId
    revision: Annotated[int, Field(ge=1, le=65535)]
    run_id: RunId | None = None
    run_revision: Annotated[int, Field(ge=1, le=65535)] | None = None


class TrainerHistoryArchiveRequest(_RunReadModel):
    project_scope: RunScope
    expected_revision: Annotated[int, Field(ge=0, le=2147483646)]
    operation: Literal["archive", "restore"]
    entries: List[TrainerHistoryArchiveEntry] = Field(min_length=1, max_length=50)


class TrainerHistoryDeletionRequest(_RunReadModel):
    project_scope: RunScope
    expected_revision: Annotated[int, Field(ge=0, le=2147483645)]
    entries: List[TrainerHistoryArchiveEntry] = Field(min_length=1, max_length=50)


class TrainerHistoryDeletionConfirmRequest(TrainerHistoryDeletionRequest):
    preview_token: StableImageId


class TrainerDiscardPreparationRequest(TrainerRunCancelRequest):
    expected_updated_at: RunTime
    expected_status: Literal["preparation_ready", "preparation_unverified"]


class TrainerReclamationRequest(_RunReadModel):
    project_scope: RunScope
    preview_token: StableImageId


class TrainerRunRecoveryResponse(_RunReadModel):
    project_scope: RunScope
    run_id: RunId
    revision: Annotated[int, Field(ge=1, le=65535)]
    status: Literal["not_started", "terminal", "busy", "unverified",
                    "alive_unowned", "cessation_observed", "requires_intervention"]
    code: Literal["run_store_busy", "runtime_missing", "runtime_conflict",
                  "ownership_unverified", "cancellation_requires_intervention"] | None
    requires_intervention: bool


class TrainerStartSplitRequest(TrainerExplicitSplitPolicy):
    train_member_ids: List[StableImageId] = Field(min_length=1, max_length=9999)
    validation_member_ids: List[StableImageId] = Field(min_length=1, max_length=9999)


class TrainerTensorParent(_RunReadModel):
    version_id: StableImageId
    sha256: StableImageId
    trust_acknowledged: Literal[True]

    @field_validator("trust_acknowledged", mode="before")
    @classmethod
    def require_explicit_trust(cls, value):
        if value is not True:
            raise ValueError("explicit_trust_required")
        return value


class TrainerRegisteredParent(_RunReadModel):
    version_id: StableImageId
    role: Literal["best", "last"]


class TrainerResumeSource(_RunReadModel):
    source_run_id: RunId
    source_output_sha256: StableImageId


class TrainerExpandedResumeSource(TrainerResumeSource):
    source_partition_id: StableImageId
    target_partition_id: StableImageId


class TrainerInterruptedSource(_RunReadModel):
    source_run_id: RunId
    source_recovery_sha256: StableImageId


class TrainerResearchSettings(_RunReadModel):
    schema_version: Literal[1] = 1
    image_size: int = Field(ge=96, le=160, multiple_of=32)
    optimizer: Literal["SGD", "AdamW"]
    learning_rate_ppm: int = Field(ge=100, le=20000)
    horizontal_flip_ppm: int = Field(ge=0, le=1000000)


class TrainerResearchSettingsV2(_RunReadModel):
    schema_version: Literal[2]
    image_size: Literal[96, 128, 160, 320, 640, 720, 960, 1080, 1280]
    optimizer: Literal["SGD", "AdamW"]
    learning_rate_ppm: int = Field(ge=100, le=20000)
    horizontal_flip_ppm: int = Field(ge=0, le=1000000)
    vertical_flip_ppm: int = Field(ge=0, le=1000000)
    degrees_ppm: int = Field(ge=0, le=180000000)
    translate_ppm: int = Field(ge=0, le=1000000)
    scale_ppm: int = Field(ge=0, le=1000000)
    mosaic_ppm: int = Field(ge=0, le=1000000)
    mixup_ppm: int = Field(ge=0, le=1000000)
    hsv_h_ppm: int = Field(ge=0, le=1000000)
    hsv_s_ppm: int = Field(ge=0, le=1000000)
    hsv_v_ppm: int = Field(ge=0, le=1000000)
    momentum_ppm: int = Field(ge=0, le=999000)
    weight_decay_ppm: int = Field(ge=0, le=100000)


class TrainerResearchSettingsV3(TrainerResearchSettingsV2):
    schema_version: Literal[3]
    amp: bool


class TrainerStartRequest(_RunReadModel):
    project_scope: RunScope
    submission_id: RunId
    snapshot_id: StableImageId
    split: TrainerStartSplitRequest
    model: str = Field(max_length=64, pattern=r"^[a-z0-9-]+\.pt$")
    profile: Literal["strict-linux-cpu-v1", "trusted-local-v1"]
    workload: Literal["smoke", "research", "extended_research","local_research"]
    device: str = Field(pattern=r"^(cpu|GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})$")
    checkpoint_reference: str | None = Field(default=None, pattern=r"^managed:[0-9a-f]{32}\.(pt|pth)$")
    registered_parent: TrainerRegisteredParent | None = None
    tensor_parent: TrainerTensorParent | None = None
    resume_source: TrainerResumeSource | TrainerExpandedResumeSource | TrainerInterruptedSource | None = None
    research_settings: TrainerResearchSettings | TrainerResearchSettingsV2 | TrainerResearchSettingsV3 | None = None
    experiment_name: str | None = Field(default=None, min_length=1, max_length=80)
    experiment_description: str | None = Field(default=None, min_length=1, max_length=500)
    prepare_only: Literal[True] | None = None
    epochs: int = Field(ge=1, le=500)
    batch_size: int = Field(ge=1, le=64)
    training_seed: int = Field(ge=0, le=2147483647)

    @model_validator(mode="after")
    def initialization(self):
        if sum(value is not None for value in (self.checkpoint_reference, self.registered_parent, self.resume_source, self.tensor_parent)) != 1:
            raise ValueError("Select exactly one initialization source")
        if self.tensor_parent is not None:
            from models.ultralytics.train.tensor_weights import admits_training
            settings = self.research_settings.model_dump() if self.research_settings else None
            if (self.prepare_only is not True or (self.device, self.profile) != ("cpu", "trusted-local-v1")
                    or not admits_training(self.model, self.workload, settings, self.epochs, self.batch_size)):
                raise ValueError("Use the supported prepared CPU adaptation settings")
        if self.resume_source is not None and (self.workload != "local_research" or self.profile != "trusted-local-v1"):
            raise ValueError("Stateful continuation requires trusted local research")
        local=self.workload=="local_research"
        if self.research_settings is not None and self.research_settings.schema_version==3 and not (local and self.profile=="trusted-local-v1" and self.device!="cpu"):
            raise ValueError("CUDA precision settings require local CUDA research")
        if local:
            if self.profile!="trusted-local-v1" or len(self.split.train_member_ids)+len(self.split.validation_member_ids)>10000:
                raise ValueError("Invalid local research population or profile")
            return self
        extended = self.workload == "extended_research"
        if self.batch_size>4 or self.epochs>24:
            raise ValueError("Requested workload exceeds its limits")
        if extended and (self.profile, self.device) != ("trusted-local-v1", "cpu"):
            raise ValueError("Extended research requires trusted local CPU")
        if not extended and (self.epochs > 20 or
                max(len(self.split.train_member_ids), len(self.split.validation_member_ids)) > 95):
            raise ValueError("Requested workload exceeds its limits")
        if extended and len(self.split.train_member_ids) + len(self.split.validation_member_ids) > 112:
            raise ValueError("Extended research supports at most 112 images")
        if self.workload == "smoke" and self.research_settings is not None:
            raise ValueError("Smoke uses a fixed scientific recipe")
        return self

    @model_serializer(mode="wrap")
    def serialize_intent(self, handler):
        value = handler(self)
        for key in ("registered_parent", "checkpoint_reference", "resume_source", "tensor_parent"):
            if value[key] is None:
                value.pop(key)
        if self.research_settings is None:
            value.pop("research_settings")
        for key in ("experiment_name", "experiment_description", "prepare_only"):
            if value[key] is None:
                value.pop(key)
        return value


class TrainerShapeSettings(_RunReadModel):
    schema_version: Literal[1] = 1
    boundary_tolerance_pixels: int = Field(default=1, ge=1, le=10)
    cldice_labels: List[str] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def check_profile(self):
        from core.trainer.evaluation import validate_shape_profile
        try:
            validate_shape_profile(self.model_dump())
        except ValueError as exc:
            raise ValueError("Invalid shape metric profile.") from exc
        return self


class TrainerEvaluationSettings(_RunReadModel):
    image_size: int = Field(default=160, ge=96, le=320, multiple_of=32)
    batch_size: int = Field(default=2, ge=1, le=2)
    confidence_ppm: int = Field(default=1000, ge=1, le=1000000)
    iou_ppm: int = Field(default=700000, ge=1, le=1000000)
    max_detections: int = Field(default=300, ge=1, le=300)
    seed: int = Field(default=0, ge=0, le=4294967295)
    precision: Literal["fp32"] = "fp32"
    inference_profile: Literal["square_letterbox_v1"] | None = None
    shape_metrics: TrainerShapeSettings | None = None
    pixel_confidence_ppm: int | None = Field(default=None, ge=1, le=1000000)

    @model_serializer(mode="wrap")
    def serialize_settings(self, handler):
        value = handler(self)
        # Preserve historical durable submission hashes and equality.
        if self.inference_profile is None:
            value.pop("inference_profile", None)
        if self.pixel_confidence_ppm is None:
            value.pop("pixel_confidence_ppm", None)
        if self.shape_metrics is None:
            value.pop("shape_metrics", None)
        return value


class TrainerTensorEvaluationRequest(_RunReadModel):
    project_scope: RunScope
    submission_id: RunId
    preparation: TrainerStartRequest
    dataset: Literal["training_validation", "independent_test"]
    snapshot_id: StableImageId | None = None
    profile: Literal["trusted-local-v1"]
    device: Literal["cpu"]
    settings: TrainerEvaluationSettings

    @model_serializer(mode="wrap")
    def serialize_source(self, handler):
        value = handler(self)
        if self.snapshot_id is None:
            value.pop("snapshot_id", None)
        return value

    @model_validator(mode="after")
    def check_source(self):
        from core.trainer.training_submission_intent import validate_recorded_intent
        from core.trainer.training_run import TrainingRunError
        try:
            validate_recorded_intent("evaluation", self.model_dump(mode="json"))
        except (TrainingRunError, ValueError) as error:
            raise ValueError("Invalid prepared evaluation source") from error
        return self


class TrainerEvaluationRequest(_RunReadModel):
    project_scope: RunScope
    submission_id: RunId
    source_run_id: RunId
    checkpoint_role: Literal["best", "last"]
    model_version_id: StableImageId | None = None
    dataset: Literal["training_validation", "independent_test"]
    snapshot_id: StableImageId | None = None
    profile: Literal["strict-linux-cpu-v1", "trusted-local-v1"]
    device: str = Field(pattern=r"^(cpu|GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})$")
    settings: TrainerEvaluationSettings = Field(default_factory=TrainerEvaluationSettings)


class TrainerRunListResponse(_RunReadModel):
    schema_version: Literal[1] = 1
    project_scope: RunScope
    items: list[TrainerRunRecord]
    has_more: bool
    next_after_run_id: RunId | None


class TrainerRunDetailResponse(_RunReadModel):
    schema_version: Literal[1] = 1
    project_scope: RunScope
    run: TrainerRunRecord


class TrainerLiveSample(_RunReadModel):
    phase: Literal["initializing", "training", "validation", "saving", "epoch_complete", "finalizing", "verifying"]
    epoch: Annotated[int, Field(ge=0, le=500)]
    batch: Annotated[int, Field(ge=0, le=10000)]
    batches: Annotated[int, Field(ge=0, le=10000)]
    elapsed_ms: Annotated[int, Field(ge=0)]
    metrics: dict[str, int]


class TrainerLiveEpoch(_RunReadModel):
    epoch: Annotated[int, Field(ge=1, le=500)]
    elapsed_ms: Annotated[int, Field(ge=0)]
    metrics: dict[str, int]


class TrainerLiveActivity(_RunReadModel):
    phase: Literal["initializing", "training", "validation", "saving", "epoch_complete", "finalizing", "verifying"]
    epoch: Annotated[int, Field(ge=0, le=500)]
    elapsed_ms: Annotated[int, Field(ge=0)]


class TrainerLiveSnapshot(_RunReadModel):
    latest: TrainerLiveSample | None
    epochs: Annotated[list[TrainerLiveEpoch], Field(max_length=500)]
    activity: Annotated[list[TrainerLiveActivity], Field(max_length=60)]
    age_ms: Annotated[int, Field(ge=0)]


class TrainerLiveMonitorResponse(TrainerRunDetailResponse):
    live: TrainerLiveSnapshot | None


class _RunEmptyPayload(_RunReadModel):
    pass


class _RunProgressPayload(_RunReadModel):
    progress: RunProgress


class _RunTerminalPayload(_RunReadModel):
    state: Literal["SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"]
    result: RunResult | None
    error: RunError | None

    @model_validator(mode="after")
    def coherent_outcome(self):
        from core.trainer.training_run import _outcome
        _outcome(self.state, self.result.model_dump() if self.result else None,
                 self.error.model_dump() if self.error else None)
        return self


class _RunExitPayload(_RunReadModel):
    process_exit: TrainerRunExit


class TrainerRunEvent(_RunReadModel):
    run_id: RunId
    sequence: Annotated[int, Field(ge=1, le=65535)]
    timestamp: RunTime
    kind: Literal["created", "launch_claimed", "runtime_registered", "worker_ready",
                  "worker_admitted", "cancel_requested", "progress_updated",
                  "execution_terminal", "process_exit_observed", "recovery_checkpoint_committed",
                  "recovery_watch_registered", "recovery_cessation_observed"]
    payload: _RunEmptyPayload | _RunProgressPayload | _RunTerminalPayload | _RunExitPayload

    @field_validator("payload")
    @classmethod
    def payload_matches_kind(cls, payload, info):
        expected = {"progress_updated": _RunProgressPayload,
                    "execution_terminal": _RunTerminalPayload,
                    "process_exit_observed": _RunExitPayload}.get(info.data.get("kind"), _RunEmptyPayload)
        if type(payload) is not expected:
            raise ValueError("Invalid public event payload.")
        return payload


class TrainerRunEventsResponse(_RunReadModel):
    schema_version: Literal[1] = 1
    project_scope: RunScope
    run_id: RunId
    items: list[TrainerRunEvent]
    has_more: bool
    next_after_sequence: Annotated[int, Field(ge=1, le=65535)] | None
