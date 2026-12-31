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
  review_generation?: string;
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
  success: boolean;
  message: string;
  images: ImageInfo[];
  labels: string[];
  stats: DatasetStats | null;
}

export interface DatasetRescanResponse {
  review_generation?: string;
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

export type InferenceDevice = 'auto' | 'cpu' | 'cuda' | 'mps'
export interface DeviceCapabilities {
  available: Exclude<InferenceDevice, 'auto'>[]
  cuda_name: string | null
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
  explicit_devices?: string[];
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
  device?: InferenceDevice;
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

export interface AIRuntimeIdentity {
  requested_device?: InferenceDevice | null;
  display_name?: string | null;
  source_type?: string | null;
  source_label?: string | null;
  role?: string | null;
  destination_scope?: string | null;
  dataset_generation?: number | null;
  selection_mode?: 'active' | 'session' | 'preview' | null;
  model: string;
  scale: string | null;
  family: string | null;
  task: string | null;
  version_id: string | null;
  checkpoint_sha256: string | null;
  project_scope: string | null;
  preview: boolean;
  generation: string | null;
  device: string | null;
}

export interface AIStatus {
  loaded_model?: AIRuntimeIdentity | null;
  requested_model?: AIRuntimeIdentity | null;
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

export type FeedbackShape =
  | { kind: 'box'; label: string; geometry: [number, number, number, number] }
  | { kind: 'polygon'; label: string; geometry: [number, number][] };

export interface DetectContext {
  before: Record<string, FeedbackShape>;
  complete_search: boolean;
}

export interface DetectCapture {
  imageId: number;
  datasetVersion: number;
  batchId: string;
  displayedIds: string[];
  unresolvedIds?: string[];
  saveWithoutFeedback?: boolean;
  retryAfterNetworkFailure?: boolean;
}

export interface AutomaticFeedbackSave {
  batch_id: string;
  displayed_ids: string[];
  canvas_ids: (string | null)[];
  drawn_ids: string[];
  reviewed_empty: boolean;
  unresolved_ids?: string[];
  skip_capture?: boolean;
  retry_after_network_failure?: boolean;
  empty_revision?: string;
  class_assignments?: Record<string, 'default' | 'human'>;
}

export interface FeedbackSave {
  request_id: string;
  expected_revision: string;
  reviewed_empty: boolean;
}

export interface PredictResponse {
  proposal_ids?: string[];
  feedback_batch_id?: string | null;
  feedback_warning?: string | null;
  provenance?: AIRuntimeIdentity | null;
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
  /** True while the export is still reading and can be stopped safely. */
  cancellable?: boolean;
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
  feedbackDrawn?: boolean;
  feedbackClass?: 'unassigned' | 'default' | 'human';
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
  feedbackDrawn?: boolean;
  feedbackClass?: 'unassigned' | 'default' | 'human';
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
  review_token?: string;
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
  review_generation?: string;
  images: ReviewImageSummary[];
  total_images: number;
  unresolved_images: number;
}

export interface AnnotationFilterState {
  search: string;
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
  detectCapture?: DetectCapture;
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
