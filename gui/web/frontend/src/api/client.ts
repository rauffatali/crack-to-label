import axios from 'axios';
import type {
  DatasetLoadResponse,
  DatasetValidateResponse,
  DatasetValidateJobStatus,
  JobResponse,
  DatasetInfoResponse,
  DatasetRescanResponse,
  ClassCountsResponse,
  DatasetAnalyticsResponse,
  ImageInfo,
  ImageDetail,
  AnnotationData,
  AICategory,
  AIModelInfo,
  HFAuthStatus,
  HFAuthValidation,
  AIConfig,
  AIStatus,
  SAMPromptData,
  PredictResponse,
  Settings,
  SettingsSchemaResponse,
  ExportSyncResponse,
  ExportStatus,
  HealthResponse,
  CollectorApiKeyStatus,
  CollectorFocusResponse,
  CollectorGeocodeResponse,
  CollectorProvider,
  CollectorProvidersStatus,
  CollectorStartRequest,
  CollectorTestRequest,
  CollectorJobStatus,
  ReviewIndexResponse,
  TrainerCapabilitiesResponse,
  TrainingAdapterParametersResponse,
  TrainingConfigurationRecommendationResponse,
  TrainingApprovalResponse,
  TrainingAnnotationSource,
  TrainingApprovalState,
  TrainingReadinessResponse,
  TrainingSelectionResponse,
  TrainingCompatibilityResponse,
  TrainingDraftValidationResponse,
  TrainingBaseCheckpointListResponse,
  TrainingBaseCheckpointAcquisition,
  TrainingBaseCheckpointReference,
  TrainingSnapshotPlanPayload,
  TrainingSnapshotPlanResponse,
  TrainingSnapshotMaterializePayload,
  TrainingSnapshotRecord,
  TrainingSnapshotListResponse,
  TrainingSnapshotVerifyResponse,
  TrainingRunCreatePayload,
  TrainingRunRecord,
  TrainingRunListResponse,
  TrainingRunEventsResponse,
  TrainingRunLogsResponse,
  TrainingLocalPreflightResponse,
  TrainingRealPreflightPayload,
  TrainingRealPreflightResponse,
  TrainingRunStartPayload,
} from '../types';

function resolveApiBase(): string {
  // Resolve backend base URL (desktop injection, env override, or /api).
  const injected = (globalThis as unknown as { window?: any })?.window?.ctl?.apiBase;
  if (typeof injected === 'string' && injected.trim()) return injected.trim();
  const envBase = (import.meta as any)?.env?.VITE_API_BASE;
  if (typeof envBase === 'string' && envBase.trim()) return envBase.trim();
  return '/api';
}

const BASE_URL = resolveApiBase();

function withCacheKey(url: string, cacheKey?: string | number): string {
  if (cacheKey === undefined || cacheKey === null || cacheKey === '') return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}v=${encodeURIComponent(String(cacheKey))}`;
}

const http = axios.create({
  baseURL: BASE_URL,
  timeout: 30_000,
  headers: { 'Content-Type': 'application/json' },
});

export function isStaleAIPredictionError(error: unknown): boolean {
  const err = error as { response?: { status?: number; data?: { detail?: unknown } } };
  if (err?.response?.status !== 409) return false;
  const detail = err.response.data?.detail;
  if (detail && typeof detail === 'object' && 'code' in detail) {
    return (detail as { code?: unknown }).code === 'AI_PREDICTION_STALE';
  }
  // Compatibility with older backends that returned a plain string detail.
  return typeof detail === 'string' && (
    detail.startsWith('Prediction request is stale')
    || detail.startsWith('Prediction result is stale')
  );
}

export function isCheckpointTrustAckError(error: unknown): boolean {
  const err = error as { response?: { status?: number; data?: { detail?: unknown } } };
  if (err?.response?.status !== 409) return false;
  const detail = err.response.data?.detail;
  return Boolean(
    detail
      && typeof detail === 'object'
      && 'code' in detail
      && (detail as { code?: unknown }).code === 'CHECKPOINT_TRUST_ACK_REQUIRED',
  );
}

export function isDatasetValidationJobNotFoundError(error: unknown): boolean {
  const err = error as {
    response?: { status?: number; data?: { detail?: unknown } };
    friendlyMessage?: unknown;
  };
  if (err?.response?.status !== 404) return false;
  const detail = err.response.data?.detail;
  if (detail && typeof detail === 'object' && 'code' in detail) {
    return (detail as { code?: unknown }).code === 'JOB_NOT_FOUND';
  }
  // Compatibility with a backend process that predates the structured code.
  return typeof detail === 'string' && /unknown job_id/i.test(detail);
}

export function isTransientBackendConnectionError(error: unknown): boolean {
  const err = error as { response?: unknown; code?: unknown; message?: unknown };
  if (err?.response) return false;
  const code = String(err?.code ?? '').toUpperCase();
  if (['ECONNABORTED', 'ECONNREFUSED', 'ERR_NETWORK', 'ETIMEDOUT'].includes(code)) return true;
  const message = String(err?.message ?? '').toLowerCase();
  return message.includes('network error') || message.includes('timeout');
}

// Response interceptor for uniform error handling.

http.interceptors.response.use(
  (res) => res,
  (err) => {
    const detail = err?.response?.data?.detail;
    let message: string = '';
    if (Array.isArray(detail)) {
      message = detail
        .map((item) => {
          if (typeof item === 'string') return item;
          if (item && typeof item === 'object' && 'msg' in item) return String((item as { msg?: unknown }).msg ?? '');
          return JSON.stringify(item);
        })
        .filter(Boolean)
        .join('; ');
    } else if (typeof detail === 'string') {
      message = detail;
    } else if (detail && typeof detail === 'object') {
      message = typeof detail.message === 'string' ? detail.message : JSON.stringify(detail);
    } else if (typeof err?.response?.data?.message === 'string') {
      message = err.response.data.message;
    } else if (typeof err?.message === 'string') {
      message = err.message;
    } else {
      message = 'Unknown error';
    }
    if (!err?.response && String(err?.message || '').toLowerCase().includes('network error')) {
      message = 'Cannot reach backend API (network error).';
    }
    // Re-attach a friendly message so callers can display it
    err.friendlyMessage = message;
    return Promise.reject(err);
  },
);

// ─── Dataset ─────────────────────────────────────────────────────────────────

async function loadDataset(
  path: string,
  options?: { skipValidation?: boolean; timeoutMs?: number; labels?: string[]; resetAnnotations?: boolean },
): Promise<DatasetLoadResponse> {
  const payload: {
    path: string;
    skip_validation?: boolean;
    labels?: string[];
    reset_annotations?: boolean;
  } = { path };
  if (options?.skipValidation) payload.skip_validation = true;
  if (Array.isArray(options?.labels)) payload.labels = options.labels;
  if (options?.resetAnnotations) payload.reset_annotations = true;

  const { data } = await http.post<DatasetLoadResponse>('/dataset/load', payload, {
    timeout: options?.timeoutMs ?? 30_000,
  });
  return data;
}

async function validateDataset(path: string): Promise<DatasetValidateResponse> {
  const { data } = await http.post<DatasetValidateResponse>('/dataset/validate', { path });
  return data;
}

async function startValidateDataset(path: string): Promise<JobResponse> {
  const { data } = await http.post<JobResponse>('/dataset/validate-async', { path }, {
    timeout: 120_000,
  });
  return data;
}

async function getValidateDatasetStatus(jobId: string): Promise<DatasetValidateJobStatus> {
  const { data } = await http.get<DatasetValidateJobStatus>(`/dataset/validate-status/${jobId}`, {
    timeout: 120_000,
  });
  return data;
}

async function getDatasetInfo(): Promise<DatasetInfoResponse> {
  const { data } = await http.get<DatasetInfoResponse>('/dataset/info');
  return data;
}

async function rescanDataset(): Promise<DatasetRescanResponse> {
  const { data } = await http.post<DatasetRescanResponse>('/dataset/rescan', {});
  return data;
}

async function getDatasetLabels(): Promise<string[]> {
  const { data } = await http.get<{ labels: string[] }>('/dataset/labels');
  return data.labels;
}

/** Extract label names from annotation files at ``path`` (no dataset load). */
async function extractLabelsFromPath(path: string): Promise<{
  labels: string[];
  ok: boolean;
  message?: string;
}> {
  const { data } = await http.post<{ labels: string[]; ok: boolean; message?: string }>(
    '/dataset/extract-labels',
    { path },
  );
  return data;
}

async function getDefaultLabels(): Promise<string[]> {
  const { data } = await http.get<{ labels: string[] }>('/dataset/defaults');
  return data.labels;
}

async function updateDatasetLabels(
  labels: string[],
  renameLog?: { from: string; to: string }[],
): Promise<{ success: boolean; message?: string }> {
  const { data } = await http.put<{ success: boolean; message?: string }>('/dataset/labels', {
    labels,
    rename_log: Array.isArray(renameLog) ? renameLog : [],
  });
  return data;
}

async function getClassCounts(): Promise<ClassCountsResponse> {
  const { data } = await http.get<ClassCountsResponse>('/annotations/class-counts', {
    timeout: 120_000,
  });
  return data;
}

async function getDatasetAnalytics(
  params?: {
    gridSize?: number;
    maxPoints?: number;
    className?: string;
    force?: boolean;
    includeBoxes?: boolean;
    timeoutMs?: number;
  },
): Promise<DatasetAnalyticsResponse> {
  const { data } = await http.get<DatasetAnalyticsResponse>('/dataset/analytics', {
    params: {
      grid_size: params?.gridSize,
      max_points: params?.maxPoints,
      class_name: params?.className,
      force: params?.force ? true : undefined,
      include_boxes: params?.includeBoxes ? true : undefined,
    },
    timeout: params?.timeoutMs ?? 10 * 60_000,
  });
  return data;
}

// ─── Images ──────────────────────────────────────────────────────────────────

async function listImages(): Promise<ImageInfo[]> {
  const { data } = await http.get<ImageInfo[]>('/images');
  return data;
}

async function getImageInfo(id: number, cacheKey?: string | number): Promise<ImageDetail> {
  const { data } = await http.get<ImageDetail>(withCacheKey(`/images/${id}`, cacheKey));
  return data;
}

function getImageUrl(id: number, cacheKey?: string | number): string {
  return withCacheKey(`${BASE_URL}/images/${id}/content`, cacheKey);
}

function getThumbnailUrl(id: number, cacheKey?: string | number): string {
  return withCacheKey(`${BASE_URL}/images/${id}/thumbnail`, cacheKey);
}

function getMaskUrl(id: number, cacheKey?: string | number, showLabels = false): string {
  const base = `${BASE_URL}/images/${id}/mask${showLabels ? '?labels=1' : ''}`;
  return withCacheKey(base, cacheKey);
}

function getBoxUrl(id: number, cacheKey?: string | number, showLabels = false): string {
  const base = `${BASE_URL}/images/${id}/boxes${showLabels ? '?labels=1' : ''}`;
  return withCacheKey(base, cacheKey);
}

async function deleteImage(id: number): Promise<{ success: boolean; message?: string }> {
  const { data } = await http.delete<{ success: boolean; message?: string }>(`/images/${id}`);
  return data;
}

// ─── Annotations ─────────────────────────────────────────────────────────────

async function getAnnotations(id: number, cacheKey?: string | number): Promise<AnnotationData> {
  const { data } = await http.get<AnnotationData>(withCacheKey(`/images/${id}/annotations`, cacheKey));
  return data;
}

async function saveAnnotations(
  id: number,
  annotationData: AnnotationData,
  exportFormats?: string[],
  saveSeverityAnnotations?: boolean,
): Promise<{ success: boolean }> {
  const payload = {
    ...annotationData,
    export_formats: exportFormats && exportFormats.length > 0 ? exportFormats : [],
    save_severity_annotations: Boolean(saveSeverityAnnotations),
  };
  const { data } = await http.put<{ success: boolean }>(`/images/${id}/annotations`, payload);
  return data;
}

async function clearAnnotations(id: number): Promise<void> {
  await http.delete(`/images/${id}/annotations`);
}

async function loadBoxesFromFiles(id: number): Promise<AnnotationData> {
  const { data } = await http.post<AnnotationData>(`/images/${id}/annotations/load-boxes`, {});
  return data;
}

async function loadPolygonsFromFiles(id: number): Promise<AnnotationData> {
  const { data } = await http.post<AnnotationData>(`/images/${id}/annotations/load-polygons`, {});
  return data;
}

async function generateBoxesFromMask(id: number): Promise<AnnotationData> {
  const { data } = await http.post<AnnotationData>(`/images/${id}/annotations/generate-from-mask`, {});
  return data;
}

async function getReviewIndex(): Promise<ReviewIndexResponse> {
  const { data } = await http.get<ReviewIndexResponse>('/annotations/review-index', {
    timeout: 120_000,
  });
  return data;
}

// ─── Trainer ───────────────────────────────────────────────────────────────

const SUPPORTED_TRAINER_CAPABILITY_SCHEMA_VERSION = 2;

async function getTrainerCapabilities(): Promise<TrainerCapabilitiesResponse> {
  const { data } = await http.get<TrainerCapabilitiesResponse>('/trainer/capabilities');
  if (data.schema_version !== SUPPORTED_TRAINER_CAPABILITY_SCHEMA_VERSION) {
    const error = new Error('Unsupported Trainer capability schema version.');
    (error as Error & { friendlyMessage: string }).friendlyMessage =
      'This Trainer capability response is newer than this application supports.';
    throw error;
  }
  return data;
}

async function getTrainingReadiness(
  annotationSource: TrainingAnnotationSource = 'app_output',
  page = 1,
  pageSize = 25,
): Promise<TrainingReadinessResponse> {
  const { data } = await http.get<TrainingReadinessResponse>('/trainer/readiness', {
    params: { annotation_source: annotationSource, page, page_size: pageSize },
  });
  if (data.schema_version !== 2) {
    const error = new Error('Unsupported Trainer readiness schema version.');
    (error as Error & { friendlyMessage: string }).friendlyMessage =
      'This training-readiness response is newer than this application supports.';
    throw error;
  }
  return data;
}

async function getTrainingSelection(
  annotationSource: TrainingAnnotationSource,
  mode: 'all' | 'first_n',
  count?: number,
): Promise<TrainingSelectionResponse> {
  const { data } = await http.get<TrainingSelectionResponse>('/trainer/readiness/selection', {
    params: {
      annotation_source: annotationSource,
      mode,
      ...(count === undefined ? {} : { count }),
    },
  });
  return data;
}

async function updateTrainingApproval(
  imageId: number,
  state: TrainingApprovalState,
): Promise<TrainingApprovalResponse> {
  const { data } = await http.put<TrainingApprovalResponse>(
    `/trainer/images/${imageId}/approval`,
    { state, reviewer: 'local_user' },
  );
  return data;
}

async function revokeTrainingApproval(imageId: number): Promise<TrainingApprovalResponse> {
  const { data } = await http.delete<TrainingApprovalResponse>(
    `/trainer/images/${imageId}/approval`,
  );
  return data;
}

async function getTrainingAdapterParameters(
  adapterId: string,
): Promise<TrainingAdapterParametersResponse> {
  const { data } = await http.get<TrainingAdapterParametersResponse>(
    `/trainer/adapters/${encodeURIComponent(adapterId)}/parameters`,
  );
  return data;
}

async function getTrainingConfigurationRecommendation(
  adapterId: string,
): Promise<TrainingConfigurationRecommendationResponse> {
  const { data } = await http.get<TrainingConfigurationRecommendationResponse>(
    `/trainer/adapters/${encodeURIComponent(adapterId)}/recommendation`,
  );
  return data;
}

interface TrainingPlanningPayload {
  family_id: string;
  annotation_source: TrainingAnnotationSource;
  selected_candidate_ids: string[];
  parameters: Record<string, unknown>;
  result_page?: number;
  result_page_size?: number;
}

async function validateTrainingCompatibility(
  payload: TrainingPlanningPayload,
): Promise<TrainingCompatibilityResponse> {
  const { data } = await http.post<TrainingCompatibilityResponse>(
    '/trainer/compatibility',
    payload,
  );
  return data;
}

async function validateTrainingDraft(
  payload: TrainingPlanningPayload,
): Promise<TrainingDraftValidationResponse> {
  const { data } = await http.post<TrainingDraftValidationResponse>(
    '/trainer/draft/validate',
    payload,
  );
  return data;
}

async function getTrainingBaseCheckpoints(
  familyId: string,
): Promise<TrainingBaseCheckpointListResponse> {
  const { data } = await http.get<TrainingBaseCheckpointListResponse>(
    '/trainer/base-checkpoints',
    { params: { family_id: familyId } },
  );
  return data;
}

async function validateTrainingBaseCheckpoint(payload: {
  family_id: string;
  model_size: 'nano' | 'small' | 'medium';
  pretrained: boolean;
  registry_id: string | null;
}): Promise<TrainingBaseCheckpointReference> {
  const { data } = await http.post<TrainingBaseCheckpointReference>(
    '/trainer/base-checkpoint/validate',
    payload,
  );
  return data;
}

async function acquireTrainingBaseCheckpoint(payload: {
  family_id: 'yolo11-detection' | 'yolo11-segmentation';
  model_size: 'nano' | 'small';
}): Promise<TrainingBaseCheckpointAcquisition> {
  const { data } = await http.post<TrainingBaseCheckpointAcquisition>(
    '/trainer/base-checkpoints/acquire',
    payload,
  );
  return data;
}

async function cancelTrainingBaseCheckpointAcquisition(
  familyId: 'yolo11-detection' | 'yolo11-segmentation',
  modelSize: 'nano' | 'small',
): Promise<TrainingBaseCheckpointAcquisition> {
  const { data } = await http.delete<TrainingBaseCheckpointAcquisition>(
    `/trainer/base-checkpoints/acquire/${modelSize}`,
    { params: { family_id: familyId } },
  );
  return data;
}

async function planTrainingSnapshot(
  payload: TrainingSnapshotPlanPayload,
): Promise<TrainingSnapshotPlanResponse> {
  const { data } = await http.post<TrainingSnapshotPlanResponse>(
    '/trainer/split/plan',
    payload,
  );
  return data;
}

async function finalizeTrainingSnapshotSpecification(
  payload: TrainingSnapshotPlanPayload,
): Promise<TrainingSnapshotPlanResponse> {
  const { data } = await http.post<TrainingSnapshotPlanResponse>(
    '/trainer/snapshot-specification/validate',
    payload,
  );
  return data;
}

async function materializeTrainingSnapshot(
  payload: TrainingSnapshotMaterializePayload,
): Promise<TrainingSnapshotRecord> {
  const { data } = await http.post<TrainingSnapshotRecord>(
    '/trainer/snapshots/materialize',
    payload,
  );
  return data;
}

async function listTrainingSnapshots(): Promise<TrainingSnapshotListResponse> {
  const { data } = await http.get<TrainingSnapshotListResponse>('/trainer/snapshots');
  return data;
}

async function getTrainingSnapshot(snapshotId: string): Promise<TrainingSnapshotRecord> {
  const { data } = await http.get<TrainingSnapshotRecord>(
    `/trainer/snapshots/${encodeURIComponent(snapshotId)}`,
  );
  return data;
}

async function cancelTrainingSnapshot(snapshotId: string): Promise<TrainingSnapshotRecord> {
  const { data } = await http.post<TrainingSnapshotRecord>(
    `/trainer/snapshots/${encodeURIComponent(snapshotId)}/cancel`,
    {},
  );
  return data;
}

async function retryTrainingSnapshot(snapshotId: string): Promise<TrainingSnapshotRecord> {
  const { data } = await http.post<TrainingSnapshotRecord>(
    `/trainer/snapshots/${encodeURIComponent(snapshotId)}/retry`,
    {},
  );
  return data;
}

async function verifyTrainingSnapshot(
  snapshotId: string,
): Promise<TrainingSnapshotVerifyResponse> {
  const { data } = await http.get<TrainingSnapshotVerifyResponse>(
    `/trainer/snapshots/${encodeURIComponent(snapshotId)}/verify`,
  );
  return data;
}

async function getTrainingLocalPreflight(): Promise<TrainingLocalPreflightResponse> {
  const { data } = await http.get<TrainingLocalPreflightResponse>('/trainer/local-preflight');
  return data;
}

async function getTrainingRealPreflight(
  payload: TrainingRealPreflightPayload,
): Promise<TrainingRealPreflightResponse> {
  const { data } = await http.post<TrainingRealPreflightResponse>(
    '/trainer/local-training-preflight',
    payload,
  );
  return data;
}

async function createTrainingRun(
  payload: TrainingRunCreatePayload,
): Promise<TrainingRunRecord> {
  const { data } = await http.post<TrainingRunRecord>('/trainer/runs', payload);
  return data;
}

async function listTrainingRuns(): Promise<TrainingRunListResponse> {
  const { data } = await http.get<TrainingRunListResponse>('/trainer/runs');
  return data;
}

async function getTrainingRun(runId: string): Promise<TrainingRunRecord> {
  const { data } = await http.get<TrainingRunRecord>(
    `/trainer/runs/${encodeURIComponent(runId)}`,
  );
  return data;
}

async function startTrainingDryRun(runId: string): Promise<TrainingRunRecord> {
  const { data } = await http.post<TrainingRunRecord>(
    `/trainer/runs/${encodeURIComponent(runId)}/start-dry-run`,
  );
  return data;
}

async function startLocalTraining(
  runId: string,
  payload: TrainingRunStartPayload,
): Promise<TrainingRunRecord> {
  const { data } = await http.post<TrainingRunRecord>(
    `/trainer/runs/${encodeURIComponent(runId)}/start-local-training`,
    payload,
  );
  return data;
}

async function cancelTrainingRun(runId: string): Promise<TrainingRunRecord> {
  const { data } = await http.post<TrainingRunRecord>(
    `/trainer/runs/${encodeURIComponent(runId)}/cancel`,
  );
  return data;
}

async function retryTrainingRun(runId: string): Promise<TrainingRunRecord> {
  const { data } = await http.post<TrainingRunRecord>(
    `/trainer/runs/${encodeURIComponent(runId)}/retry`,
  );
  return data;
}

async function reconcileTrainingRun(runId: string): Promise<TrainingRunRecord> {
  const { data } = await http.post<TrainingRunRecord>(
    `/trainer/runs/${encodeURIComponent(runId)}/reconcile`,
  );
  return data;
}

async function getTrainingRunEvents(
  runId: string,
  after = 0,
): Promise<TrainingRunEventsResponse> {
  const { data } = await http.get<TrainingRunEventsResponse>(
    `/trainer/runs/${encodeURIComponent(runId)}/events`,
    { params: { after } },
  );
  return data;
}

async function getTrainingRunLogs(
  runId: string,
  stream: 'stdout' | 'stderr' = 'stderr',
): Promise<TrainingRunLogsResponse> {
  const { data } = await http.get<TrainingRunLogsResponse>(
    `/trainer/runs/${encodeURIComponent(runId)}/logs`,
    { params: { stream, max_bytes: 8192 } },
  );
  return data;
}

// ─── AI ──────────────────────────────────────────────────────────────────────

async function getAICategories(backendFilter = 'all'): Promise<AICategory[]> {
  const { data } = await http.get<AICategory[]>('/ai/categories', {
    params: { backend_filter: backendFilter },
  });
  return data;
}

async function getAIModels(category: string, backendFilter = 'all'): Promise<AIModelInfo[]> {
  const { data } = await http.get<AIModelInfo[]>('/ai/models', {
    params: { category, backend_filter: backendFilter },
  });
  return data;
}

async function getAIConfig(): Promise<AIConfig | null> {
  const { data } = await http.get<{ config: AIConfig | null }>('/ai/config');
  return data.config ?? null;
}

async function setAIConfig(config: AIConfig): Promise<{ success: boolean; load_attempt_id?: string | null }> {
  const { data } = await http.post<{ success: boolean; load_attempt_id?: string | null }>('/ai/config', config);
  return data;
}

async function getAIAuthStatus(): Promise<HFAuthStatus> {
  const { data } = await http.get<HFAuthStatus>('/ai/auth/status')
  return data
}

async function validateAIAuth(request: {
  model_id: string
  category?: string
  size?: string
  token: string
  load_attempt_id?: string
}): Promise<HFAuthValidation> {
  const { data } = await http.post<HFAuthValidation>('/ai/auth/validate', request)
  return data
}

async function uploadCustomWeights(file: File): Promise<{ ok: boolean; path?: string }> {
  const form = new FormData()
  form.append('file', file)
  const { data } = await http.post<{ ok: boolean; path?: string }>('/ai/weights/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 10 * 60_000,
  })
  return data
}

async function getAIStatus(): Promise<AIStatus> {
  const { data } = await http.get<AIStatus>('/ai/status');
  return data;
}

async function predict(
  imageId: number,
  prompt?: SAMPromptData,
  options?: { interactive?: boolean },
): Promise<PredictResponse> {
  const body: { image_id: number; prompt?: SAMPromptData; interactive?: boolean } = {
    image_id: imageId,
  };
  if (prompt) body.prompt = prompt;
  if (options?.interactive) body.interactive = true;
  const { data } = await http.post<PredictResponse>('/ai/predict', body);
  return data;
}

// ─── Settings ────────────────────────────────────────────────────────────────

async function getSettings(): Promise<Settings> {
  const { data } = await http.get<Settings>('/settings');
  return data;
}

async function saveSettings(settings: Settings): Promise<Settings> {
  const { data } = await http.put<Settings>('/settings', settings);
  return data;
}

async function getSettingsSchema(): Promise<SettingsSchemaResponse> {
  const { data } = await http.get<SettingsSchemaResponse>('/settings/schema');
  return data;
}

// ─── Export ──────────────────────────────────────────────────────────────────

async function syncExport(formats: string[], saveSeverityAnnotations = false): Promise<ExportSyncResponse> {
  const { data } = await http.post<ExportSyncResponse>('/export/sync', {
    formats,
    save_severity_annotations: Boolean(saveSeverityAnnotations),
  });
  return data;
}

async function listExportFormats(): Promise<string[]> {
  const { data } = await http.get<{ formats: string[] }>('/export/formats');
  return data.formats;
}

async function getExportStatus(jobId: string): Promise<ExportStatus> {
  const { data } = await http.get<ExportStatus>(`/export/status/${jobId}`);
  return data;
}

// ─── Health ──────────────────────────────────────────────────────────────────

async function health(): Promise<HealthResponse> {
  const { data } = await http.get<HealthResponse>('/health', { timeout: 3_000 });
  return data;
}

// ─── Collector ──────────────────────────────────────────────────────────────

async function getCollectorApiKeyStatus(
  provider: CollectorProvider = 'google',
): Promise<CollectorApiKeyStatus> {
  const { data } = await http.get<CollectorApiKeyStatus>('/collector/api-key/status', {
    params: { provider },
  })
  return data
}

async function getCollectorProvidersStatus(): Promise<CollectorProvidersStatus> {
  const { data } = await http.get<CollectorProvidersStatus>('/collector/providers/status')
  return data
}

async function setCollectorApiKey(
  apiKey: string,
  provider: CollectorProvider = 'google',
): Promise<{ success: boolean; message?: string }> {
  const { data } = await http.post<{ success: boolean; message?: string }>('/collector/api-key', {
    api_key: apiKey,
    provider,
  })
  return data
}

async function geocodeCollectorRoute(payload: {
  country?: string
  city?: string
  start_street?: string
  end_street?: string
  start_address?: string
  end_address?: string
}): Promise<CollectorGeocodeResponse> {
  const { data } = await http.post<CollectorGeocodeResponse>('/collector/geocode', payload)
  return data
}

async function focusCollectorCity(payload: {
  country?: string
  city?: string
  street?: string
  address?: string
}): Promise<CollectorFocusResponse> {
  const { data } = await http.post<CollectorFocusResponse>('/collector/focus', payload)
  return data
}

async function startCollectorJob(payload: CollectorStartRequest): Promise<{ job_id: string }> {
  const { data } = await http.post<{ job_id: string }>('/collector/start', payload)
  return data
}

async function getCollectorJobStatus(jobId: string): Promise<CollectorJobStatus> {
  const { data } = await http.get<CollectorJobStatus>(`/collector/status/${jobId}`)
  return data
}

async function stopCollectorJob(jobId: string): Promise<{ success: boolean; message?: string }> {
  const { data } = await http.post<{ success: boolean; message?: string }>(`/collector/stop/${jobId}`, {})
  return data
}

async function testCollectorShot(payload: CollectorTestRequest): Promise<Blob> {
  try {
    const { data } = await http.post('/collector/test-shot', payload, {
      responseType: 'blob',
    })
    return data as Blob
  } catch (err: any) {
    const maybeBlob = err?.response?.data
    if (maybeBlob instanceof Blob) {
      try {
        const text = await maybeBlob.text()
        const parsed = JSON.parse(text)
        err.friendlyMessage = parsed?.detail || text || err?.friendlyMessage
      } catch {
        err.friendlyMessage = err?.friendlyMessage || 'Street View test request failed.'
      }
    }
    throw err
  }
}

// ─── Exported API object ─────────────────────────────────────────────────────

export const api = {
  // Dataset
  loadDataset,
  validateDataset,
  startValidateDataset,
  getValidateDatasetStatus,
  getDatasetInfo,
  rescanDataset,
  getDatasetLabels,
  extractLabelsFromPath,
  getDefaultLabels,
  updateDatasetLabels,
  getClassCounts,
  getDatasetAnalytics,

  // Images
  listImages,
  getImageInfo,
  getImageUrl,
  getThumbnailUrl,
  getMaskUrl,
  getBoxUrl,
  deleteImage,

  // Annotations
  getAnnotations,
  saveAnnotations,
  clearAnnotations,
  loadBoxesFromFiles,
  loadPolygonsFromFiles,
  generateBoxesFromMask,
  getReviewIndex,

  // Trainer
  getTrainerCapabilities,
  getTrainingReadiness,
  getTrainingSelection,
  updateTrainingApproval,
  revokeTrainingApproval,
  getTrainingAdapterParameters,
  getTrainingConfigurationRecommendation,
  validateTrainingCompatibility,
  validateTrainingDraft,
  getTrainingBaseCheckpoints,
  validateTrainingBaseCheckpoint,
  acquireTrainingBaseCheckpoint,
  cancelTrainingBaseCheckpointAcquisition,
  planTrainingSnapshot,
  finalizeTrainingSnapshotSpecification,
  materializeTrainingSnapshot,
  listTrainingSnapshots,
  getTrainingSnapshot,
  cancelTrainingSnapshot,
  retryTrainingSnapshot,
  verifyTrainingSnapshot,
  getTrainingLocalPreflight,
  getTrainingRealPreflight,
  createTrainingRun,
  listTrainingRuns,
  getTrainingRun,
  startTrainingDryRun,
  startLocalTraining,
  cancelTrainingRun,
  retryTrainingRun,
  reconcileTrainingRun,
  getTrainingRunEvents,
  getTrainingRunLogs,

  // AI
  getAICategories,
  getAIModels,
  getAIConfig,
  setAIConfig,
  getAIAuthStatus,
  validateAIAuth,
  uploadCustomWeights,
  getAIStatus,
  predict,

  // Settings
  getSettings,
  saveSettings,
  getSettingsSchema,

  // Export
  syncExport,
  getExportStatus,
  listExportFormats,

  // Health
  health,

  // Collector
  getCollectorApiKeyStatus,
  getCollectorProvidersStatus,
  setCollectorApiKey,
  focusCollectorCity,
  geocodeCollectorRoute,
  startCollectorJob,
  getCollectorJobStatus,
  stopCollectorJob,
  testCollectorShot,
};

export default api;
