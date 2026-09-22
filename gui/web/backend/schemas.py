"""
Pydantic v2 models for all API request / response shapes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field
from pydantic import field_validator
import math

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
# Trainer capabilities
# ---------------------------------------------------------------------------


class TrainerFamilyCapability(BaseModel):
    capability_schema_version: int
    family_id: str
    display_name: str
    framework_id: str
    inference_supported: bool
    training_status: Literal[
        "unsupported", "planned", "planning_available", "experimental", "available"
    ]
    training_adapter_id: Optional[str] = None
    supported_inference_tasks: List[str] = Field(default_factory=list)
    supported_training_tasks: List[str] = Field(default_factory=list)
    required_annotation_representations: List[str] = Field(default_factory=list)
    supported_base_checkpoint_kinds: List[str] = Field(default_factory=list)
    local_training_supported: bool
    remote_training_supported: bool
    experimental: bool
    unavailable_reason_code: Optional[str] = None
    unavailable_reason: Optional[str] = None


class TrainerCapabilitiesResponse(BaseModel):
    schema_version: int
    trainer_status: Literal["foundation_only", "planning_available"]
    model_families: List[TrainerFamilyCapability] = Field(default_factory=list)
    registered_training_adapters: List[str] = Field(default_factory=list)
    registered_executors: List[str] = Field(default_factory=list)
    dry_run_available: bool = False
    can_start_training: bool
    unavailable_reasons: List[str] = Field(default_factory=list)


class TrainingReadinessItem(BaseModel):
    image_id: int
    stable_id: str
    rel_path: str
    source_domain: Literal["app_output", "source_dataset"]
    state: Literal[
        "eligible",
        "ineligible",
        "invalidated",
        "selectable",
        "selectable_with_warning",
    ]
    eligible: bool
    selectable: bool
    approval_state: Optional[Literal["approved_for_training", "confirmed_empty"]] = None
    annotation_count: int
    class_count: int
    representations: List[
        Literal["boxes", "polygons", "masks", "confirmed_empty"]
    ] = Field(default_factory=list)
    confirmed_empty: bool
    can_approve: bool
    can_confirm_empty: bool
    reason_codes: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)


class TrainingReadinessResponse(BaseModel):
    schema_version: int
    dataset_loaded: bool
    annotation_source: Literal["app_output", "source_dataset"]
    class_map_digest: Optional[str] = None
    total_images: int
    candidate_images: int
    annotated_images: int
    approved_images: int
    approvable_images: int
    revokable_images: int
    eligible_images: int
    warning_images: int
    stale_approval_images: int
    confirmed_empty_images: int
    ineligible_images: int
    representation_counts: Dict[str, int] = Field(default_factory=dict)
    ordering: Dict[str, Any] = Field(default_factory=dict)
    page: int
    page_size: int
    total_pages: int
    items: List[TrainingReadinessItem] = Field(default_factory=list)


class TrainingSelectionResponse(BaseModel):
    annotation_source: Literal["app_output", "source_dataset"]
    mode: Literal["all", "first_n"]
    requested_count: Optional[int] = None
    available_selectable: int
    skipped_ineligible: int
    stable_ids: List[str] = Field(default_factory=list)
    ordering: Dict[str, Any] = Field(default_factory=dict)
    message: Optional[str] = None


class TrainingApprovalRequest(BaseModel):
    state: Literal["approved_for_training", "confirmed_empty"]
    reviewer: str = Field(default="local_user", max_length=120)
    note: Optional[str] = Field(default=None, max_length=500)


class TrainingApprovalResponse(BaseModel):
    success: bool
    item: TrainingReadinessItem


class TrainingBulkApprovalRequest(BaseModel):
    action: Literal["approve", "revoke"]
    expected_count: int = Field(ge=0)
    confirmation: Literal[True]
    reviewer: str = Field(default="local_user", max_length=120)
    note: Optional[str] = Field(default=None, max_length=500)


class TrainingBulkApprovalResponse(BaseModel):
    success: bool
    action: Literal["approve", "revoke"]
    expected_count: int
    affected_count: int
    remaining_approvable: int
    remaining_revokable: int
    message: str


class TrainingPlanningRequest(BaseModel):
    family_id: str = Field(min_length=1, max_length=120)
    annotation_source: Literal["app_output", "source_dataset"]
    selected_candidate_ids: List[str] = Field(default_factory=list, max_length=100000)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    result_page: int = Field(default=1, ge=1)
    result_page_size: int = Field(default=100, ge=1, le=500)


class TrainingClassMapItem(BaseModel):
    class_id: int
    name: str


class TrainingCompatibilityItem(BaseModel):
    stable_id: str
    image_id: Optional[int] = None
    rel_path: Optional[str] = None
    status: Literal["compatible", "compatible_with_warning", "incompatible"]
    provenance: Optional[
        Literal[
            "EXPLICIT_BOX",
            "DERIVED_FROM_POLYGON",
            "DERIVED_FROM_INSTANCE_MASK",
            "CONFIRMED_EMPTY",
        ]
    ] = None
    proposed_box_count: int
    explicit_box_count: int
    derived_box_count: int
    reason_codes: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)


class TrainingCompatibilityResponse(BaseModel):
    schema_version: int
    family_id: str
    adapter_id: str
    annotation_source: Literal["app_output", "source_dataset"]
    selection_digest_inputs: Dict[str, Any]
    selected_candidates: int
    compatible_candidates: int
    directly_compatible_candidates: int
    warning_candidates: int
    incompatible_candidates: int
    confirmed_empty_images: int
    class_map: List[TrainingClassMapItem] = Field(default_factory=list)
    class_map_errors: List[str] = Field(default_factory=list)
    representation_image_counts: Dict[str, int] = Field(default_factory=dict)
    instance_counts: Dict[str, int] = Field(default_factory=dict)
    result_page: int
    result_page_size: int
    result_total_pages: int
    items: List[TrainingCompatibilityItem] = Field(default_factory=list)


class TrainingDraftValidationResponse(TrainingCompatibilityResponse):
    draft_digest: str
    draft_state: Literal[
        "empty",
        "needs_model",
        "needs_candidates",
        "validating",
        "needs_review",
        "valid",
        "stale",
        "error",
    ]
    parameters: Dict[str, Any]
    base_checkpoint_local: bool
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    can_start_training: Literal[False]
    execution_available: Literal[False]
    status_message: str
    execution_message: str


class TrainingAdapterParametersResponse(BaseModel):
    schema_version: int
    adapter_id: str
    fields: Dict[str, Any]
    additional_properties: Literal[False]


class TrainingConfigurationRecommendationResponse(BaseModel):
    schema_version: int
    state: Literal["READY", "READY_WITH_WARNINGS"]
    recommended_parameters: Dict[str, Any]
    detected_hardware: Dict[str, Any]
    rationale: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    user_override_allowed: Literal[True]


class TrainingBaseCheckpointRequest(BaseModel):
    family_id: str = Field(min_length=1, max_length=120)
    model_size: Literal["nano", "small", "medium"]
    pretrained: bool = True
    registry_id: Optional[str] = Field(default=None, max_length=160)


class TrainingBaseCheckpointReference(BaseModel):
    schema_version: int
    registry_id: Optional[str] = None
    display_name: str
    checkpoint_kind: Optional[str] = None
    framework: str
    task: str
    family_id: str
    model_size: str
    file_size_bytes: int
    sha256: Optional[str] = None
    trust_category: str
    availability_status: str
    compatibility_status: str
    checksum_status: str
    from_scratch: bool
    blocking_reasons: List[str] = Field(default_factory=list)
    asset_version: Optional[str] = None
    expected_sha256: Optional[str] = None
    verification_method: Optional[str] = None
    provenance_schema_version: Optional[int] = None
    acquisition_provenance: Optional[Dict[str, Any]] = None


class TrainingBaseCheckpointAcquisitionRequest(BaseModel):
    family_id: Literal["yolo11-detection"]
    model_size: Literal["nano", "small"]


class TrainingBaseCheckpointAcquisition(BaseModel):
    schema_version: int
    acquisition_id: Optional[str] = None
    family_id: Literal["yolo11-detection"]
    model_size: Literal["nano", "small"]
    registry_id: str
    display_name: str
    status: Literal[
        "missing", "downloading", "cancelling", "available", "failed", "cancelled"
    ]
    progress: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    downloaded_bytes: int = Field(ge=0)
    total_bytes: Optional[int] = Field(default=None, ge=0)
    cancellable: bool
    retryable: bool
    error_code: Optional[str] = None
    safe_error_message: Optional[str] = None
    checkpoint: Optional[TrainingBaseCheckpointReference] = None


class TrainingBaseCheckpointListResponse(BaseModel):
    schema_version: int
    family_id: str
    checkpoints: List[TrainingBaseCheckpointReference] = Field(default_factory=list)
    download_available: bool
    acquisitions: List[TrainingBaseCheckpointAcquisition] = Field(default_factory=list)


class TrainingSnapshotPlanRequest(TrainingPlanningRequest):
    adapter_id: str = Field(min_length=1, max_length=120)
    draft_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    split_policy: Literal["respect_existing", "generated_deterministic"]
    base_checkpoint_registry_id: Optional[str] = Field(default=None, max_length=160)
    expected_specification_digest: Optional[str] = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )
    membership_page: int = Field(default=1, ge=1)
    membership_page_size: int = Field(default=100, ge=1, le=500)


class TrainingSnapshotPlanResponse(BaseModel):
    schema_version: int
    specification_state: Literal[
        "incomplete", "planning", "needs_review", "valid", "stale", "error"
    ]
    ready_for_materialization: bool
    status_message: str
    recommended_policy: Literal["respect_existing", "generated_deterministic"]
    available_policies: List[str] = Field(default_factory=list)
    existing_split_counts: Dict[str, int] = Field(default_factory=dict)
    split_summary: Dict[str, Any]
    class_coverage: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[Dict[str, str]] = Field(default_factory=list)
    blocking_reasons: List[Dict[str, str]] = Field(default_factory=list)
    membership_page: int
    membership_page_size: int
    membership_total: int
    membership_total_pages: int
    membership: List[Dict[str, Any]] = Field(default_factory=list)
    specification: Dict[str, Any]
    planning_metrics_ms: Dict[str, float] = Field(default_factory=dict)
    can_start_training: Literal[False]
    snapshot_created: Literal[False]
    run_created: Literal[False]
    process_started: Literal[False]


class TrainingSnapshotMaterializeRequest(TrainingSnapshotPlanRequest):
    specification_id: str = Field(
        pattern=r"^snapshot-spec-[0-9a-f]{24}$", max_length=64
    )
    specification_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    confirmation: Literal[True]


class TrainingSnapshotRecord(BaseModel):
    snapshot_id: str
    specification_id: str
    specification_digest: str
    dataset_id: str
    model_family_id: str
    training_adapter_id: str
    annotation_source: Literal["app_output", "source_dataset"]
    state: Literal[
        "QUEUED",
        "REVALIDATING",
        "STAGING",
        "COPYING_IMAGES",
        "WRITING_ANNOTATIONS",
        "WRITING_MANIFESTS",
        "VERIFYING",
        "PROMOTING",
        "READY",
        "CANCELLING",
        "CANCELLED",
        "FAILED",
        "INTERRUPTED",
        "CORRUPT",
    ]
    current_stage: str
    candidate_count: int
    train_count: int
    validation_count: int
    confirmed_empty_count: int
    estimated_bytes: int
    materialized_bytes: int
    total_files: int
    completed_files: int
    total_bytes: int
    completed_bytes: int
    current_split: Optional[str] = None
    current_candidate_display_name: Optional[str] = None
    created_at: str
    started_at: str
    updated_at: str
    completed_at: Optional[str] = None
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: Optional[float] = None
    failure_code: Optional[str] = None
    failure_message: Optional[str] = None
    manifest_relative_path: Optional[str] = None
    integrity_status: str
    content_digest: Optional[str] = None
    cancellable: bool
    attempt_id: str
    residual_staging: bool = False
    performance_metrics_ms: Dict[str, float] = Field(default_factory=dict)
    can_start_training: Literal[False]
    run_created: Literal[False]
    process_started: Literal[False]


class TrainingSnapshotListResponse(BaseModel):
    schema_version: int
    snapshots: List[TrainingSnapshotRecord] = Field(default_factory=list)
    can_start_training: Literal[False]


class TrainingSnapshotVerifyResponse(BaseModel):
    snapshot_id: str
    verified: bool
    integrity_status: str
    content_digest: Optional[str] = None
    file_count: int = 0
    total_bytes: int = 0
    error: Optional[str] = None
    can_start_training: Literal[False]


class TrainingRunCreateRequest(BaseModel):
    snapshot_id: str = Field(pattern=r"^snapshot-[0-9a-f]{24,64}$", max_length=80)
    model_family_id: str = Field(min_length=1, max_length=120)
    training_adapter_id: str = Field(min_length=1, max_length=120)
    executor_id: Literal["local"]
    execution_mode: Literal[
        "structured_dry_run", "ultralytics-detection-training-v1"
    ]
    display_name: Optional[str] = Field(default=None, max_length=120)
    parameters: Optional[Dict[str, Any]] = None
    checkpoint_reference_id: Optional[str] = Field(default=None, max_length=160)


class TrainingRunStartRequest(BaseModel):
    confirm_inference_unload: bool = False
    unsaved_annotation_work: bool = False
    annotation_save_in_progress: bool = False
    unresolved_preview: bool = False


class TrainingRunAttempt(BaseModel):
    attempt_id: str
    status: str
    created_at: str
    started_at: Optional[str] = None
    heartbeat_at: Optional[str] = None
    completed_at: Optional[str] = None
    exit_code: Optional[int] = None
    failure_code: Optional[str] = None
    safe_failure_message: Optional[str] = None
    execution_bundle_digest: Optional[str] = None
    artifact_manifest_digest: Optional[str] = None
    failure_stage: Optional[str] = None
    diagnostic_id: Optional[str] = None
    launcher_pid: Optional[int] = None
    worker_pid: Optional[int] = None
    worker_parent_pid: Optional[int] = None
    worker_authenticated: bool = False
    handshake_at: Optional[str] = None


class TrainingRunRecord(BaseModel):
    run_id: str
    display_name: str
    schema_version: int
    snapshot_id: str
    snapshot_content_digest: str
    snapshot_specification_digest: str
    model_family_id: str
    training_adapter_id: str
    executor_id: Literal["local"]
    execution_mode: Literal[
        "structured_dry_run", "ultralytics-detection-training-v1"
    ]
    status: str
    created_at: str
    started_at: Optional[str] = None
    updated_at: str
    completed_at: Optional[str] = None
    current_attempt_id: Optional[str] = None
    parameter_digest: str
    checkpoint_reference_id: Optional[str] = None
    error_code: Optional[str] = None
    safe_error_message: Optional[str] = None
    current_stage: str
    latest_safe_message: Optional[str] = None
    failure_stage: Optional[str] = None
    diagnostic_id: Optional[str] = None
    attempts: List[TrainingRunAttempt] = Field(default_factory=list)
    heartbeat_health: str
    cancellable: bool
    retryable: bool
    dry_run: bool
    model_training_performed: bool
    can_start_training: Literal[False]
    current_epoch: Optional[int] = None
    total_epochs: Optional[int] = None
    latest_metrics: Dict[str, Any] = Field(default_factory=dict)
    best_metric: Optional[float] = None
    checkpoint_state: str = "not_applicable"
    parameters: Dict[str, Any] = Field(default_factory=dict)
    previous_inference: Optional[Dict[str, Any]] = None
    model_registered: Literal[False] = False
    model_activated: Literal[False] = False
    training_lease: Optional[Dict[str, Any]] = None


class TrainingRunListResponse(BaseModel):
    schema_version: int
    runs: List[TrainingRunRecord] = Field(default_factory=list)
    can_start_training: Literal[False]


class TrainingExecutorCapabilityResponse(BaseModel):
    executor_id: str
    display_name: str
    local: bool
    remote: bool
    dry_run_supported: bool
    training_supported: bool


class TrainingExecutorListResponse(BaseModel):
    schema_version: int
    executors: List[TrainingExecutorCapabilityResponse] = Field(default_factory=list)
    can_start_training: Literal[False]


class TrainingRunEvent(BaseModel):
    sequence_number: int
    event_type: str
    timestamp: str
    stage: str
    safe_message: str = ""
    payload: Dict[str, Any] = Field(default_factory=dict)


class TrainingRunEventsResponse(BaseModel):
    schema_version: int
    run_id: str
    events: List[TrainingRunEvent] = Field(default_factory=list)
    next_cursor: int


class TrainingRunLogsResponse(BaseModel):
    run_id: str
    stream: Literal["stdout", "stderr"]
    tail: str
    truncated: bool


class TrainingLocalPreflightResponse(BaseModel):
    schema_version: int
    state: str
    reason_codes: List[str] = Field(default_factory=list)
    warnings: List[Dict[str, str]] = Field(default_factory=list)
    python: Dict[str, Any]
    platform: str
    application_worker_module_available: bool
    process_launch_supported: bool
    run_root_writable: bool
    snapshot_root_readable: bool
    free_disk_bytes: int
    total_memory_bytes: Optional[int] = None
    available_memory_bytes: Optional[int] = None
    cpu_count: Optional[int] = None
    cuda: Dict[str, Any]
    gpu: Dict[str, Any]
    active_inference: Dict[str, Any]
    framework_metadata: Dict[str, Any]
    training_environment_identity: Dict[str, Any]
    duration_ms: float
    dry_run_supported: bool
    training_supported: bool
    can_start_training: bool


class TrainingRealPreflightRequest(BaseModel):
    snapshot_id: str = Field(pattern=r"^snapshot-[0-9a-f]{24,64}$", max_length=80)
    parameters: Dict[str, Any]
    checkpoint_reference_id: str = Field(min_length=1, max_length=160)
    unsaved_annotation_work: bool = False
    annotation_save_in_progress: bool = False
    unresolved_preview: bool = False


class TrainingRealPreflightResponse(BaseModel):
    schema_version: int
    state: str
    reason_codes: List[str] = Field(default_factory=list)
    warnings: List[Dict[str, str]] = Field(default_factory=list)
    python: Dict[str, Any]
    platform: str
    application_worker_module_available: bool
    process_launch_supported: bool
    run_root_writable: bool
    snapshot_root_readable: bool
    free_disk_bytes: int
    estimated_required_disk_bytes: int
    total_memory_bytes: Optional[int] = None
    available_memory_bytes: Optional[int] = None
    cpu_count: Optional[int] = None
    cuda: Dict[str, Any]
    mps: Dict[str, Any]
    gpu: Dict[str, Any]
    active_inference: Dict[str, Any]
    framework_metadata: Dict[str, Any]
    checkpoint: Optional[Dict[str, Any]] = None
    offline_required: bool
    network_required: Literal[False]
    training_supported: bool
    can_start_training: bool
    inference_unload_required: bool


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


class SaveAnnotationRequest(AnnotationData):
    """Annotation save payload (frontend may send fractional polygon coords)."""
    polygons: List[List[List[float]]] = Field(default_factory=list)

    export_formats: List[str] = Field(default_factory=list)
    save_severity_annotations: bool = False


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
    gated: bool = False
    auth_provider: Optional[str] = None
    repository_id: Optional[str] = None
    repository_revision: Optional[str] = None
    repository_filename: Optional[str] = None
    repository_access_url: Optional[str] = None
    repository_ids: Dict[str, str] = Field(default_factory=dict)
    repository_filenames: Dict[str, str] = Field(default_factory=dict)


class AIConfigRequest(BaseModel):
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


class PredictResponse(BaseModel):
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
