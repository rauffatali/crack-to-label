// ─── Backend entity types ────────────────────────────────────────────────────

export interface ImageInfo {
  id: number;
  filename: string;
  rel_path: string;
}

export interface ImageDetail extends ImageInfo {
  width: number;
  height: number;
  has_mask: boolean;
  has_box_source?: boolean;
  has_polygon_source?: boolean;
}

export interface DatasetStats {
  total_images: number;
  /** Unique images covered by dataset-native source/reference annotations. */
  annotated_images: number;
  /** Unique images with meaningful Crack to Label output. */
  app_annotated_images: number;
  /** Whether a recognized canonical or legacy app-output root exists. */
  has_app_output: boolean;
  /** Statistics derived only from Crack to Label output. */
  app_progress: AppProgressStats;
  formats: string[];
  bbox_files: number;
  polygon_files: number;
  mask_files: number;
  total_boxes: number;
  total_polygons: number;
  formats_breakdown: Record<string, Record<string, number>>;
}

export interface AppProgressStats {
  processed_images: number;
  remaining_images: number;
  progress_percent: number;
  formats: string[];
  bbox_files: number;
  polygon_files: number;
  mask_files: number;
  total_boxes: number;
  total_polygons: number;
  formats_breakdown: Record<string, Record<string, number>>;
}

export interface DatasetLoadResponse {
  success: boolean;
  message: string;
  images: ImageInfo[];
  labels: string[];
  source_labels?: string[];
  stats: DatasetStats | null;
}

export interface DatasetValidateResponse {
  valid: boolean;
  message: string;
  stats: DatasetStats | null;
}

export interface JobResponse {
  job_id: string;
}

export interface DatasetValidateJobStatus {
  progress: number;
  message: string;
  done: boolean;
  error?: string | null;
  stats?: DatasetStats | null;
}

export interface DatasetInfoResponse {
  path: string;
  name: string;
  total_images: number;
  labels: string[];
  stats: DatasetStats | null;
}

export interface DatasetRescanResponse {
  success: boolean;
  message: string;
  images: ImageInfo[];
  labels: string[];
  source_labels?: string[];
  stats: DatasetStats | null;
}

export interface ClassCountItem {
  label: string;
  count: number;
}

export interface ClassCountsResponse {
  counts: ClassCountItem[];
  total: number;
}

export interface AnalyticsClassItem {
  label: string;
  total: number;
  splits: {
    train: number;
    val: number;
    test: number;
    other: number;
  };
}

export interface AnalyticsPoint {
  image_id: number;
  width: number;
  height: number;
  split: string;
  objects: number;
  class_counts: Record<string, number>;
}

export interface AnalyticsRatioBin {
  name: string;
  count: number;
  ratio: number;
}

export interface AnalyticsHistogramBin {
  label: string;
  count: number;
  ratio: number;
}

export interface AnalyticsHeatmapBox {
  image_id: number;
  split: string;
  label: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface AnalyticsClassBalanceItem {
  label: string;
  images_with_class: number;
  image_ratio: number;
  objects: number;
  count_per_image_avg: number;
  area_pct_avg: number;
}

export interface AnalyticsCooccurrencePair {
  a: string;
  b: string;
  count: number;
  lift: number;
  jaccard: number;
}

export interface AnalyticsDendrogramMerge {
  left: number;
  right: number;
  distance: number;
  size: number;
}

export interface AnalyticsCooccurrence {
  labels: string[];
  counts: number[][];
  lift: number[][];
  jaccard: number[][];
  dendrogram_leaves: number[];
  dendrogram_merges: AnalyticsDendrogramMerge[];
  top_pairs: AnalyticsCooccurrencePair[];
  avoid_pairs: AnalyticsCooccurrencePair[];
  total_images: number;
}

export interface AnalyticsObjectDistributionClass {
  label: string;
  histogram: number[];
  max_k: number;
  median: number;
  p90: number;
  images_with_class: number;
  images_without_class: number;
}

export interface AnalyticsSizeTriplet {
  avg: number;
  min: number;
  max: number;
}

export interface AnalyticsClassSizeItem {
  label: string;
  object_count: number;
  area_pct: AnalyticsSizeTriplet;
  height_pct: AnalyticsSizeTriplet;
  height_px: AnalyticsSizeTriplet;
}

export interface AnalyticsSizeInstance {
  label: string;
  area_pct: number;
  height_pct: number;
}

export interface DatasetAnalyticsResponse {
  generated_at: string;
  summary: {
    total_images: number;
    total_annotations: number;
    avg_annotations_per_image: number;
    avg_image_mp: number;
    min_image_mp: number;
    max_image_mp: number;
    median_image_mp: number;
    median_width: number;
    median_height: number;
    median_ratio_label: string;
    annotated_images: number;
    missing_annotations: number;
    null_examples: number;
    null_label_annotations: number;
    total_classes: number;
  };
  classes: {
    has_splits: boolean;
    items: AnalyticsClassItem[];
  };
  dimensions: {
    points: AnalyticsPoint[];
    total_points: number;
    size_bins: AnalyticsRatioBin[];
    aspect_bins: AnalyticsRatioBin[];
  };
  heatmap: {
    grid_size: number;
    cells: number[][];
    boxes?: AnalyticsHeatmapBox[];
    total_boxes?: number;
    stats: {
      min: number;
      q1: number;
      median: number;
      q3: number;
      max: number;
    };
  };
  class_balance: {
    items: AnalyticsClassBalanceItem[];
  };
  cooccurrence: AnalyticsCooccurrence;
  object_distribution: {
    classes: AnalyticsObjectDistributionClass[];
    total_images: number;
    dataset_p90: number;
  };
  class_size: {
    classes: AnalyticsClassSizeItem[];
    instances: AnalyticsSizeInstance[];
    total_instances: number;
  };
  histogram: {
    bins: AnalyticsHistogramBin[];
  };
  quality_checks: {
    missing_annotation_images: number;
    null_examples: number;
    null_label_annotations: number;
    unknown_label_annotations: number;
    tiny_boxes: number;
    invalid_size_images: number;
  };
  export_readiness: {
    has_annotations: boolean;
    has_boxes: boolean;
    has_polygons: boolean;
    detected_formats: string[];
    recommended_formats: string[];
    warnings: string[];
  };
}

// ─── Annotation types ────────────────────────────────────────────────────────

/** Raw annotation data as sent/received from the backend. */
export interface AnnotationData {
  boxes: [number, number, number, number][];   // [x1, y1, x2, y2] in image coords
  box_labels: string[];
  box_instance_ids?: number[];
  box_severity?: string[];
  box_visibility?: string[];
  box_confidence?: string[];
  box_repair_condition?: string[];
  box_crack_type?: string[];
  box_needs_review?: boolean[];
  box_candidate_classes?: string[][];
  box_review_status?: string[];
  box_provenance?: (AnnotationProvenance | null)[];
  polygons: [number, number][][];              // [[x, y], …] in image coords
  polygon_labels: string[];
  polygon_instance_ids?: number[];
  polygon_severity?: string[];
  polygon_visibility?: string[];
  polygon_confidence?: string[];
  polygon_repair_condition?: string[];
  polygon_crack_type?: string[];
  polygon_needs_review?: boolean[];
  polygon_candidate_classes?: string[][];
  polygon_review_status?: string[];
  polygon_provenance?: (AnnotationProvenance | null)[];
}

export type AnnotationOrigin = 'manual' | 'ai' | 'imported' | 'derived' | 'unknown';
export interface AnnotationProvenance {
  origin: AnnotationOrigin;
  ai_assisted: boolean;
  model_id?: string | null;
  model_version?: string | null;
  initial_score?: number | null;
  human_modified?: boolean;
  human_confirmed?: boolean | null;
}

// ─── AI types ────────────────────────────────────────────────────────────────

export interface AICategory {
  name: string;
  available: boolean;
}

export interface AIModelInfo {
  name: string;
  provider?: string;
  description: string;
  source?: string | null;
  source_label?: string;
  backend?: string;
  runner_key?: string;
  sizes: string[];
  default_size: string;
  size_labels: Record<string, string>;
  checkpoint_ids?: Record<string, string>;
  supported_devices: string[];
  gated?: boolean;
  auth_provider?: string | null;
  repository_id?: string | null;
  repository_revision?: string | null;
  repository_filename?: string | null;
  repository_access_url?: string | null;
  repository_ids?: Record<string, string>;
  repository_filenames?: Record<string, string>;
}

export interface AIConfig {
  category: string;
  model: string;
  provider?: string;
  backend?: string;
  source?: string | null;
  size: string;
  weights: string;
  custom_path?: string;
  source_type?: 'built_in' | 'repository' | 'managed_upload' | 'external_local';
  trust_acknowledged?: boolean;
  load_attempt_id?: string;
}

export interface AIStatus {
  loaded: boolean;
  loading: boolean;
  model: string | null;
  progress: number;
  message: string;
  prompt_family?: 'none' | 'sam' | 'yoloe' | 'clipseg' | 'seggpt';
  supports_prompt?: boolean;
  supports_box_prompt?: boolean;
  supports_text_prompt?: boolean;
  supports_point_prompt?: boolean;
  supports_mask_prompt?: boolean;
  supports_interactive_prompt?: boolean;
  error_code?: string | null;
  load_attempt_id?: string | null;
  auth_required?: boolean;
}

export interface HFAuthStatus {
  configured: boolean;
  source: string;
  validation: string;
  account?: string | null;
  persistence_confirmed: boolean;
}

export interface HFAuthValidation {
  valid: boolean;
  code: string;
  message: string;
  account?: string | null;
  repository_id?: string | null;
  repository_access: boolean;
  persistence_confirmed: boolean;
  load_attempt_id?: string | null;
}

export interface SAMPromptData {
  boxes?: [number, number, number, number][];
  box_labels?: (string | null)[];
  /** Optional per-box SAM prompt signs: 1=positive, 0=negative (SAM3). */
  box_prompt_labels?: (1 | 0)[];
  positive_points?: [number, number][];
  negative_points?: [number, number][];
  text_prompt?: string;
  /** Polygon vertices (image pixel coords) to be rasterized server-side */
  mask_polygon?: [number, number][];
  /** Multiple polygon mask prompts for batch refinement */
  mask_polygons?: [number, number][][];
}

export interface PredictResponse {
  boxes: [number, number, number, number][];
  labels: string[];
  scores: number[];
  polygons: [number, number][][];
}

// ─── Settings types ──────────────────────────────────────────────────────────

export interface MaskSettings {
  polygon_detail: number;
  polygon_min_area: number;
  use_connected_components: boolean;
  connectivity: number;
  min_area_px: number;
  gap_closing: number;
}

export interface AISettings {
  min_area: number;
  confidence: number;
  iou_threshold: number;
  /** Model-specific params (from `hypes.yaml`), keyed by param key. */
  model_params: Record<string, unknown>;
}

export interface Settings {
  mask: MaskSettings;
  ai: AISettings;
}

// ─── Settings schema (dynamic form rendering) ────────────────────────────────

export type SettingFieldType = 'float' | 'int' | 'bool' | 'enum' | 'str';

export interface SettingFieldSchema {
  key: string;
  label: string;
  type: SettingFieldType;
  default: unknown;
  min?: number | null;
  max?: number | null;
  options?: unknown[] | null;
  description?: string | null;
}

export interface SettingsGroupSchema {
  group: string;
  fields: SettingFieldSchema[];
}

export interface SettingsSchemaResponse {
  groups: SettingsGroupSchema[];
}

// ─── Export types ────────────────────────────────────────────────────────────

export interface ExportSyncResponse {
  job_id: string;
}

export interface ExportStatus {
  progress: number;
  message: string;
  done: boolean;
  error?: string;
}

// ─── Health ──────────────────────────────────────────────────────────────────

export interface HealthResponse {
  status: 'ok' | string;
  version: string;
  /** Process-lifetime identity; changes whenever the backend process restarts. */
  backend_instance_id: string;
}

// ─── Collector ───────────────────────────────────────────────────────────────

export type CollectorProvider = 'google' | 'mapillary' | 'kartaview';

export interface CollectorApiKeyStatus {
  present: boolean;
}

export interface CollectorProvidersStatus {
  google: boolean;
  mapillary: boolean;
  kartaview: boolean;
}

export interface CollectorGeocodeResponse {
  start_lat: number;
  start_lon: number;
  end_lat: number;
  end_lon: number;
}

export interface CollectorFocusResponse {
  lat: number;
  lon: number;
}

export type MapillaryResolution = '256' | '1024' | '2048' | 'original';
export type KartaViewResolution = 'thumbnail' | 'large' | 'original';

export interface MapillaryCaptureSettings {
  radius?: number;
  resolution?: MapillaryResolution;
  is_pano?: boolean | null;
  start_captured_at?: string | null;
  end_captured_at?: string | null;
  max_images?: number;
}

export interface KartaViewCaptureSettings {
  radius?: number;
  resolution?: KartaViewResolution;
  date?: string | null;
  max_images?: number;
}

export interface CollectorStartRequest {
  provider?: CollectorProvider;
  dataset_path?: string;
  start_lat: number;
  start_lon: number;
  end_lat: number;
  end_lon: number;
  interval?: number;
  /** Google Street View angles (ignored for other providers). */
  pitch_min?: number;
  pitch_max?: number;
  fov_min?: number;
  fov_max?: number;
  heading_min?: number;
  heading_max?: number;
  image_width?: number;
  image_height?: number;
  scale?: 1 | 2;
  mapillary?: MapillaryCaptureSettings;
  kartaview?: KartaViewCaptureSettings;
}

export interface CollectorTestRequest {
  provider?: CollectorProvider;
  lat: number;
  lon: number;
  pitch_min?: number;
  pitch_max?: number;
  fov_min?: number;
  fov_max?: number;
  heading_min?: number;
  heading_max?: number;
  image_width?: number;
  image_height?: number;
  scale?: 1 | 2;
  mapillary?: MapillaryCaptureSettings;
  kartaview?: KartaViewCaptureSettings;
}

export interface CollectorJobStatus {
  progress: number;
  message: string;
  done: boolean;
  error?: string | null;
  images_added: number;
  stopped?: boolean;
  collected_rel_paths?: string[];
}

// ─── UI / Client-side types ───────────────────────────────────────────────────

export type Tool = 'select' | 'box' | 'polygon' | 'points' | 'smart';
export type DrawingState = 'idle' | 'drawing' | 'editing';

export interface PolygonMergeCandidate {
  sourceId: string;
  sourceVertexIndex: number;
  targetId: string;
  targetVertexIndex: number;
}

/** A box annotation with client-side metadata. */
export interface BoxAnnotation {
  /** Client-side UUID – stripped before sending to backend. */
  id: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  label: string;
  instance_id?: number;
  severity?: string;
  visibility?: string;
  confidence?: string;
  repair_condition?: string;
  crack_type?: string;
  needs_review?: boolean;
  candidate_classes?: string[];
  review_status?: 'reviewed' | 'not_reviewed';
  score?: number;
  provenance?: AnnotationProvenance;
  selected: boolean;
}

/** A polygon annotation with client-side metadata. */
export interface PolygonAnnotation {
  /** Client-side UUID – stripped before sending to backend. */
  id: string;
  points: [number, number][];
  label: string;
  instance_id?: number;
  severity?: string;
  visibility?: string;
  confidence?: string;
  repair_condition?: string;
  crack_type?: string;
  needs_review?: boolean;
  candidate_classes?: string[];
  review_status?: 'reviewed' | 'not_reviewed';
  score?: number;
  provenance?: AnnotationProvenance;
  selected: boolean;
}

export interface ReviewImageSummary {
  image_id: number;
  rel_path: string;
  labels: string[];
  severities: string[];
  confidences: string[];
  has_needs_review: boolean;
  has_unresolved_review: boolean;
  has_reviewed: boolean;
}

export interface ReviewIndexResponse {
  images: ReviewImageSummary[];
  total_images: number;
  unresolved_images: number;
}

// ─── Trainer capability discovery ─────────────────────────────────────────

export type TrainingStatus =
  | 'unsupported'
  | 'planned'
  | 'planning_available'
  | 'experimental'
  | 'available';

export interface TrainerFamilyCapability {
  capability_schema_version: number;
  family_id: string;
  display_name: string;
  framework_id: string;
  inference_supported: boolean;
  training_status: TrainingStatus;
  training_adapter_id: string | null;
  supported_inference_tasks: string[];
  supported_training_tasks: string[];
  required_annotation_representations: string[];
  supported_base_checkpoint_kinds: string[];
  local_training_supported: boolean;
  remote_training_supported: boolean;
  experimental: boolean;
  unavailable_reason_code: string | null;
  unavailable_reason: string | null;
}

export interface TrainerCapabilitiesResponse {
  schema_version: number;
  trainer_status: 'foundation_only' | 'planning_available';
  model_families: TrainerFamilyCapability[];
  registered_training_adapters: string[];
  registered_executors: string[];
  dry_run_available: boolean;
  can_start_training: boolean;
  unavailable_reasons: string[];
}

export type TrainingApprovalState = 'approved_for_training' | 'confirmed_empty';
export type TrainingAnnotationSource = 'app_output' | 'source_dataset';
export type TrainingRepresentation = 'boxes' | 'polygons' | 'masks' | 'confirmed_empty';

export interface TrainingReadinessItem {
  image_id: number;
  stable_id: string;
  rel_path: string;
  source_domain: TrainingAnnotationSource;
  state: 'eligible' | 'ineligible' | 'invalidated' | 'selectable' | 'selectable_with_warning';
  eligible: boolean;
  selectable: boolean;
  approval_state: TrainingApprovalState | null;
  annotation_count: number;
  class_count: number;
  representations: TrainingRepresentation[];
  confirmed_empty: boolean;
  can_approve: boolean;
  can_confirm_empty: boolean;
  reason_codes: string[];
  reasons: string[];
}

export interface TrainingReadinessResponse {
  schema_version: number;
  dataset_loaded: boolean;
  annotation_source: TrainingAnnotationSource;
  class_map_digest: string | null;
  total_images: number;
  candidate_images: number;
  annotated_images: number;
  approved_images: number;
  approvable_images: number;
  revokable_images: number;
  eligible_images: number;
  warning_images: number;
  stale_approval_images: number;
  confirmed_empty_images: number;
  ineligible_images: number;
  representation_counts: Record<string, number>;
  ordering: { key: string; direction: string; version: number };
  page: number;
  page_size: number;
  total_pages: number;
  items: TrainingReadinessItem[];
}

export interface TrainingSelectionResponse {
  annotation_source: TrainingAnnotationSource;
  mode: 'all' | 'first_n';
  requested_count: number | null;
  available_selectable: number;
  skipped_ineligible: number;
  stable_ids: string[];
  ordering: { key: string; direction: string; version: number };
  message: string | null;
}

export interface TrainingApprovalResponse {
  success: boolean;
  item: TrainingReadinessItem;
}

export interface TrainingBulkApprovalResponse {
  success: boolean;
  action: 'approve' | 'revoke';
  expected_count: number;
  affected_count: number;
  remaining_approvable: number;
  remaining_revokable: number;
  message: string;
}

export type TrainingCompatibilityStatus =
  | 'compatible'
  | 'compatible_with_warning'
  | 'incompatible';

export type TrainingBoxProvenance =
  | 'EXPLICIT_BOX'
  | 'DERIVED_FROM_POLYGON'
  | 'DERIVED_FROM_INSTANCE_MASK'
  | 'CONFIRMED_EMPTY';

export interface TrainingCompatibilityItem {
  stable_id: string;
  image_id: number | null;
  rel_path: string | null;
  status: TrainingCompatibilityStatus;
  provenance: TrainingBoxProvenance | null;
  proposed_box_count: number;
  explicit_box_count: number;
  derived_box_count: number;
  reason_codes: string[];
  reasons: string[];
}

export interface TrainingCompatibilityResponse {
  schema_version: number;
  family_id: string;
  adapter_id: string;
  annotation_source: TrainingAnnotationSource;
  selection_digest_inputs: Record<string, unknown>;
  selected_candidates: number;
  compatible_candidates: number;
  directly_compatible_candidates: number;
  warning_candidates: number;
  incompatible_candidates: number;
  confirmed_empty_images: number;
  class_map: Array<{ class_id: number; name: string }>;
  class_map_errors: string[];
  representation_image_counts: Record<string, number>;
  instance_counts: Record<string, number>;
  result_page: number;
  result_page_size: number;
  result_total_pages: number;
  items: TrainingCompatibilityItem[];
}

export type TrainingDraftState =
  | 'empty'
  | 'needs_model'
  | 'needs_candidates'
  | 'validating'
  | 'needs_review'
  | 'valid'
  | 'stale'
  | 'error';

export interface TrainingDraftValidationResponse extends TrainingCompatibilityResponse {
  draft_digest: string;
  draft_state: TrainingDraftState;
  parameters: Record<string, unknown>;
  base_checkpoint_local: false;
  warnings: string[];
  errors: string[];
  can_start_training: false;
  execution_available: false;
  status_message: string;
  execution_message: string;
}

export interface TrainingAdapterParametersResponse {
  schema_version: number;
  adapter_id: string;
  fields: Record<string, {
    type: 'enum' | 'integer' | 'boolean';
    default: string | number | boolean;
    allowed_values?: string[];
    minimum?: number;
    maximum?: number;
    multiple_of?: number;
    advanced?: boolean;
    recommendation?: string;
  }>;
  additional_properties: false;
}

export interface TrainingConfigurationRecommendationResponse {
  schema_version: number;
  state: 'READY' | 'READY_WITH_WARNINGS';
  recommended_parameters: Record<string, string | number | boolean>;
  detected_hardware: {
    platform: string;
    cpu_count: number | null;
    total_memory_bytes: number | null;
    available_memory_bytes: number | null;
    accelerator: {
      kind: 'cpu' | 'cuda' | 'mps';
      name: string;
      availability: string;
      total_memory_bytes: number | null;
      free_memory_bytes: number | null;
    };
  };
  rationale: string[];
  warnings: string[];
  user_override_allowed: true;
}

export type TrainingSplitPolicy = 'respect_existing' | 'generated_deterministic';
export type TrainingSnapshotSpecificationState =
  | 'incomplete'
  | 'planning'
  | 'needs_review'
  | 'valid'
  | 'stale'
  | 'error';

export interface TrainingBaseCheckpointReference {
  schema_version: number;
  registry_id: string | null;
  display_name: string;
  checkpoint_kind: string | null;
  framework: string;
  task: string;
  family_id: string;
  model_size: string;
  file_size_bytes: number;
  sha256: string | null;
  trust_category: string;
  availability_status: string;
  compatibility_status: string;
  checksum_status: string;
  from_scratch: boolean;
  blocking_reasons: string[];
  asset_version: string | null;
  expected_sha256: string | null;
  verification_method: string | null;
  provenance_schema_version: number | null;
  acquisition_provenance: Record<string, unknown> | null;
}

export interface TrainingBaseCheckpointListResponse {
  schema_version: number;
  family_id: string;
  checkpoints: TrainingBaseCheckpointReference[];
  download_available: boolean;
  acquisitions: TrainingBaseCheckpointAcquisition[];
}

export type TrainingBaseCheckpointAcquisitionStatus =
  | 'missing'
  | 'downloading'
  | 'cancelling'
  | 'available'
  | 'failed'
  | 'cancelled';

export interface TrainingBaseCheckpointAcquisition {
  schema_version: number;
  acquisition_id: string | null;
  family_id: 'yolo11-detection';
  model_size: 'nano' | 'small';
  registry_id: string;
  display_name: string;
  status: TrainingBaseCheckpointAcquisitionStatus;
  progress: number | null;
  downloaded_bytes: number;
  total_bytes: number | null;
  cancellable: boolean;
  retryable: boolean;
  error_code: string | null;
  safe_error_message: string | null;
  checkpoint: TrainingBaseCheckpointReference | null;
}

export interface TrainingSnapshotPlanPayload {
  family_id: string;
  adapter_id: string;
  annotation_source: TrainingAnnotationSource;
  selected_candidate_ids: string[];
  parameters: Record<string, unknown>;
  draft_digest: string;
  split_policy: TrainingSplitPolicy;
  base_checkpoint_registry_id: string | null;
  expected_specification_digest?: string;
  membership_page?: number;
  membership_page_size?: number;
}

export interface TrainingClassCoverage {
  training_index: number;
  name: string;
  train_images: number;
  validation_images: number;
  train_instances: number;
  validation_instances: number;
}

export interface TrainingSnapshotSpecification {
  schema_version: number;
  specification_id: string;
  draft_digest: string;
  dataset_id: string;
  model_family_id: string;
  training_adapter_id: string;
  annotation_source: TrainingAnnotationSource;
  selected_candidate_ids: string[];
  included_candidate_ids: string[];
  excluded_candidates: [string, string][];
  split_policy: {
    policy: TrainingSplitPolicy;
    version: number;
    seed: number;
    validation_percent: number;
    mixed_unsplit_behavior: string;
    test_behavior: string;
  };
  train_candidate_ids: string[];
  validation_candidate_ids: string[];
  class_map: Array<{
    training_index: number;
    application_class_id: number;
    name: string;
    normalized_name: string;
    source_label_identity: string;
  }>;
  parameters: Record<string, unknown>;
  representation_summary: Record<string, number>;
  conversion_policy: Record<string, unknown>;
  base_checkpoint_reference: TrainingBaseCheckpointReference;
  estimated_storage: {
    estimate_version: number;
    precision: string;
    selected_image_bytes: number;
    expected_copied_image_bytes: number;
    source_annotation_bytes: number;
    canonical_annotation_bytes: number;
    manifest_metadata_bytes: number;
    temporary_staging_bytes: number;
    framework_export_allowance_bytes: number;
    safety_margin_bytes: number;
    recommended_free_bytes: number;
    available_free_bytes: number;
    volume_inspectable: boolean;
    root_expected_writable: boolean;
    sufficient: boolean;
  };
  snapshot_root: {
    policy_id: string;
    relative_future_directory: string;
    contained: boolean;
    directory_created: false;
  };
  integrity: {
    canonical_serialization: string;
    candidate_integrity: Array<Record<string, unknown>>;
    class_map_digest: string;
    parameter_digest: string;
    split_manifest_digest: string;
    base_checkpoint_checksum: string | null;
    specification_digest: string;
  };
  state: TrainingSnapshotSpecificationState;
  warnings: [string, string][];
  blocking_reasons: [string, string][];
  created_at: string;
}

export interface TrainingSnapshotPreflightSummary {
  selected_images: number;
  compatible_images: number;
  usable_images: number;
  excluded_images: number;
  test_split_excluded: number;
  duplicate_content_excluded: number;
  exclusion_preview: Array<{
    stable_id: string;
    rel_path: string | null;
    original_split: string | null;
    reason_code: 'TEST_SPLIT_EXCLUDED' | 'DUPLICATE_IMAGE_CONTENT' | string;
  }>;
  exclusion_preview_truncated: boolean;
}

export interface TrainingSnapshotPlanResponse {
  schema_version: number;
  specification_state: TrainingSnapshotSpecificationState;
  ready_for_materialization: boolean;
  status_message: string;
  recommended_policy: TrainingSplitPolicy;
  available_policies: TrainingSplitPolicy[];
  existing_split_counts: Record<string, number>;
  split_summary: {
    policy: TrainingSplitPolicy;
    seed: number;
    validation_percent: number;
    training_images: number;
    validation_images: number;
    excluded_images: number;
    usable_images?: number;
    test_split_excluded?: number;
    duplicate_content_excluded?: number;
    exclusion_preview?: TrainingSnapshotPreflightSummary['exclusion_preview'];
    exclusion_preview_truncated?: boolean;
    confirmed_empty_train: number;
    confirmed_empty_validation: number;
  };
  class_coverage: TrainingClassCoverage[];
  warnings: Array<{ code: string; message: string }>;
  blocking_reasons: Array<{ code: string; message: string }>;
  membership_page: number;
  membership_page_size: number;
  membership_total: number;
  membership_total_pages: number;
  membership: Array<{
    stable_id: string;
    original_split: string | null;
    planned_split: 'train' | 'validation' | 'excluded';
    membership_source: 'preserved' | 'generated' | 'excluded';
    provenance: TrainingBoxProvenance | null;
    exclusion_reason_code: string | null;
  }>;
  specification: TrainingSnapshotSpecification;
  planning_metrics_ms: Record<string, number>;
  can_start_training: false;
  snapshot_created: false;
  run_created: false;
  process_started: false;
}

export type TrainingSnapshotState =
  | 'QUEUED'
  | 'REVALIDATING'
  | 'STAGING'
  | 'COPYING_IMAGES'
  | 'WRITING_ANNOTATIONS'
  | 'WRITING_MANIFESTS'
  | 'VERIFYING'
  | 'PROMOTING'
  | 'READY'
  | 'CANCELLING'
  | 'CANCELLED'
  | 'FAILED'
  | 'INTERRUPTED'
  | 'CORRUPT';

export interface TrainingSnapshotMaterializePayload extends TrainingSnapshotPlanPayload {
  specification_id: string;
  specification_digest: string;
  confirmation: true;
}

export interface TrainingSnapshotRecord {
  snapshot_id: string;
  specification_id: string;
  specification_digest: string;
  dataset_id: string;
  model_family_id: string;
  training_adapter_id: string;
  annotation_source: TrainingAnnotationSource;
  state: TrainingSnapshotState;
  current_stage: string;
  candidate_count: number;
  train_count: number;
  validation_count: number;
  confirmed_empty_count: number;
  estimated_bytes: number;
  materialized_bytes: number;
  total_files: number;
  completed_files: number;
  total_bytes: number;
  completed_bytes: number;
  current_split: string | null;
  current_candidate_display_name: string | null;
  created_at: string;
  started_at: string;
  updated_at: string;
  completed_at: string | null;
  elapsed_seconds: number;
  estimated_remaining_seconds: number | null;
  failure_code: string | null;
  failure_message: string | null;
  manifest_relative_path: string | null;
  integrity_status: string;
  content_digest: string | null;
  cancellable: boolean;
  attempt_id: string;
  residual_staging: boolean;
  performance_metrics_ms: Record<string, number>;
  can_start_training: false;
  run_created: false;
  process_started: false;
}

export interface TrainingSnapshotListResponse {
  schema_version: number;
  snapshots: TrainingSnapshotRecord[];
  can_start_training: false;
}

export interface TrainingSnapshotVerifyResponse {
  snapshot_id: string;
  verified: boolean;
  integrity_status: string;
  content_digest: string | null;
  file_count: number;
  total_bytes: number;
  error: string | null;
  can_start_training: false;
}

export type TrainingRunStatus =
  | 'CREATED'
  | 'VALIDATING'
  | 'QUEUED'
  | 'STARTING'
  | 'RUNNING'
  | 'COLLECTING_ARTIFACTS'
  | 'VERIFYING'
  | 'COMPLETED'
  | 'CANCELLING'
  | 'CANCELLED'
  | 'FAILED'
  | 'INTERRUPTED'
  | 'ORPHANED';

export interface TrainingRunCreatePayload {
  snapshot_id: string;
  model_family_id: string;
  training_adapter_id: string;
  executor_id: 'local';
  execution_mode: 'structured_dry_run' | 'ultralytics-detection-training-v1';
  display_name?: string;
  parameters?: Record<string, unknown>;
  checkpoint_reference_id?: string;
}

export interface TrainingRunStartPayload {
  confirm_inference_unload: boolean;
  unsaved_annotation_work: boolean;
  annotation_save_in_progress: boolean;
  unresolved_preview: boolean;
}

export interface TrainingRunAttempt {
  attempt_id: string;
  status: string;
  created_at: string;
  started_at: string | null;
  heartbeat_at: string | null;
  completed_at: string | null;
  exit_code: number | null;
  failure_code: string | null;
  safe_failure_message: string | null;
  execution_bundle_digest: string | null;
  artifact_manifest_digest: string | null;
  failure_stage?: string | null;
  diagnostic_id?: string | null;
  launcher_pid?: number | null;
  worker_pid?: number | null;
  worker_parent_pid?: number | null;
  worker_authenticated?: boolean;
  handshake_at?: string | null;
}

export interface TrainingRunRecord {
  run_id: string;
  display_name: string;
  schema_version: number;
  snapshot_id: string;
  snapshot_content_digest: string;
  snapshot_specification_digest: string;
  model_family_id: string;
  training_adapter_id: string;
  executor_id: 'local';
  execution_mode: 'structured_dry_run' | 'ultralytics-detection-training-v1';
  status: TrainingRunStatus;
  created_at: string;
  started_at: string | null;
  updated_at: string;
  completed_at: string | null;
  current_attempt_id: string | null;
  parameter_digest: string;
  checkpoint_reference_id: string | null;
  error_code: string | null;
  safe_error_message: string | null;
  current_stage: string;
  latest_safe_message: string | null;
  failure_stage: string | null;
  diagnostic_id: string | null;
  attempts: TrainingRunAttempt[];
  heartbeat_health: string;
  cancellable: boolean;
  retryable: boolean;
  dry_run: boolean;
  model_training_performed: boolean;
  can_start_training: false;
  current_epoch: number | null;
  total_epochs: number | null;
  latest_metrics: Record<string, number>;
  best_metric: number | null;
  checkpoint_state: string;
  parameters: Record<string, unknown>;
  previous_inference: Record<string, unknown> | null;
  model_registered: false;
  model_activated: false;
  training_lease: Record<string, unknown> | null;
}

export interface TrainingRunListResponse {
  schema_version: number;
  runs: TrainingRunRecord[];
  can_start_training: false;
}

export interface TrainingRunEvent {
  sequence_number: number;
  event_type: string;
  timestamp: string;
  stage: string;
  safe_message: string;
  payload: Record<string, unknown>;
}

export interface TrainingRunEventsResponse {
  schema_version: number;
  run_id: string;
  events: TrainingRunEvent[];
  next_cursor: number;
}

export interface TrainingRunLogsResponse {
  run_id: string;
  stream: 'stdout' | 'stderr';
  tail: string;
  truncated: boolean;
}

export interface TrainingLocalPreflightResponse {
  schema_version: number;
  state: string;
  reason_codes: string[];
  warnings: Array<{ code: string; message: string }>;
  python: { executable_identity: string; version: string };
  platform: string;
  application_worker_module_available: boolean;
  process_launch_supported: boolean;
  run_root_writable: boolean;
  snapshot_root_readable: boolean;
  free_disk_bytes: number;
  total_memory_bytes: number | null;
  available_memory_bytes: number | null;
  cpu_count: number | null;
  cuda: Record<string, unknown>;
  gpu: Record<string, unknown>;
  active_inference: Record<string, unknown>;
  framework_metadata: Record<string, unknown>;
  training_environment_identity: Record<string, unknown>;
  duration_ms: number;
  dry_run_supported: boolean;
  training_supported: boolean;
  can_start_training: boolean;
}

export interface TrainingRealPreflightPayload {
  snapshot_id: string;
  parameters: Record<string, unknown>;
  checkpoint_reference_id: string;
  unsaved_annotation_work: boolean;
  annotation_save_in_progress: boolean;
  unresolved_preview: boolean;
}

export interface TrainingRealPreflightResponse {
  schema_version: number;
  state: string;
  reason_codes: string[];
  warnings: Array<{ code: string; message: string }>;
  python: { executable_identity: string; version: string };
  platform: string;
  application_worker_module_available: boolean;
  process_launch_supported: boolean;
  run_root_writable: boolean;
  snapshot_root_readable: boolean;
  free_disk_bytes: number;
  estimated_required_disk_bytes: number;
  total_memory_bytes: number | null;
  available_memory_bytes: number | null;
  cpu_count: number | null;
  cuda: Record<string, unknown>;
  mps: Record<string, unknown>;
  gpu: Record<string, unknown>;
  active_inference: Record<string, unknown>;
  framework_metadata: {
    ultralytics_version?: string | null;
    torch_version?: string | null;
    metadata_only?: boolean;
  };
  checkpoint: Record<string, unknown> | null;
  offline_required: true;
  network_required: false;
  training_supported: boolean;
  can_start_training: boolean;
  inference_unload_required: boolean;
}

export interface AnnotationFilterState {
  classLabel: string;
  reviewStatus: 'all' | 'needs_review' | 'unresolved' | 'reviewed';
  severity: 'all' | 'unknown' | 'low' | 'medium' | 'high';
  confidence: 'all' | 'unknown' | 'low' | 'medium' | 'high';
}

/** Combined client-side representation of all annotations for one image. */
export interface ClientAnnotations {
  boxes: BoxAnnotation[];
  polygons: PolygonAnnotation[];
}

/** A single undo/redo snapshot. */
export interface HistorySnapshot {
  boxes: BoxAnnotation[];
  polygons: PolygonAnnotation[];
}

/** Toast notification. */
export type ToastSeverity = 'info' | 'success' | 'warning' | 'error';

export interface Toast {
  id: string;
  message: string;
  severity: ToastSeverity;
  /** Auto-dismiss after this many ms. Default 3500. */
  duration?: number;
}

/** 2-D point in image coordinates. */
export interface Point {
  x: number;
  y: number;
}

/** Axis-aligned bounding box in image coordinates. */
export interface Rect {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** State of an in-progress box draw. */
export interface DrawingBox {
  startX: number;
  startY: number;
  endX: number;
  endY: number;
}

/** State of an in-progress polygon draw. */
export interface DrawingPolygon {
  points: [number, number][];
  /** Current cursor position (not yet committed). */
  cursorX: number;
  cursorY: number;
}

/** Canvas viewport state. */
export interface Viewport {
  zoom: number;
  panX: number;
  panY: number;
}

/** Export format identifiers. */
export type ExportFormat =
  | 'yolo_bbox'
  | 'yolo_seg'
  | 'coco'
  | 'voc'
  | 'voc_bbox'
  | 'voc_seg'
  | 'mask_binary'
  | 'mask_multi'
  | 'mask_instance'
  | 'mask_rgb'
  | 'metadata_json';

/** Label colour helper – a consistent hue derived from label index. */
export interface LabelColor {
  hue: number;
  hex: string;
}
