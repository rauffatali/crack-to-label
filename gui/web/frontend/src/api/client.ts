import axios from 'axios';
import { clearTrainerOperation, reserveTrainerOperation, type PendingTrainerOperation } from './trainerPending';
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
  AIRuntimeIdentity,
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

export interface TrainerRun {
  run_id: string;
  execution_kind: 'contract_probe' | 'ultralytics_train_v1';
  state: 'CREATED' | 'STARTING' | 'RUNNING' | 'CANCEL_REQUESTED' | 'SUCCEEDED' | 'FAILED' | 'CANCELLED' | 'INTERRUPTED';
  plan_id?: string;
  revision: number;
  created_at: string;
  evaluation_source_run_id?: string | null;
  submission_id?: string | null;
  retry_of?: string | null;
  process_exit?: { exit_code: number; observed_at: string } | null;
  progress: { completed: number; total: number };
  result: { kind: 'contract_probe' } | { kind: 'ultralytics_train_v1'; output_sha256: string } | null;
  error: { code: string } | null;
}

async function getTrainerProject(signal: AbortSignal) {
  const { data } = await http.get<{ project_scope: string }>('/trainer/current-project', { signal });
  return data.project_scope;
}

async function getTrainerRuns(projectScope: string, after: string | null, signal: AbortSignal) {
  const { data } = await http.get<{ items: TrainerRun[]; next_after_run_id: string | null }>('/trainer/runs', {
    signal,
    params: { project_scope: projectScope, after_run_id: after, limit: 25 },
  });
  return data;
}

async function getTrainerRun(projectScope: string, runId: string, signal: AbortSignal) {
  const { data } = await http.get<{ run: TrainerRun }>(`/trainer/runs/${runId}`, {
    signal, params: { project_scope: projectScope },
  });
  return data.run;
}

async function cancelTrainerRun(projectScope: string, run: TrainerRun) {
  const { data } = await http.post<{ run: TrainerRun }>(`/trainer/runs/${run.run_id}/cancel`, {
    project_scope: projectScope, expected_revision: run.revision,
  });
  return data.run;
}

export interface TrainerRunRecovery {
  project_scope: string;
  run_id: string;
  revision: number;
  status: 'not_started' | 'terminal' | 'busy' | 'unverified' |
    'alive_unowned' | 'cessation_observed' | 'requires_intervention';
  code: string | null;
  requires_intervention: boolean;
}

async function checkTrainerRunRecovery(projectScope: string, run: TrainerRun) {
  const { data } = await http.post<TrainerRunRecovery>(`/trainer/runs/${run.run_id}/reconcile`, {
    project_scope: projectScope, expected_revision: run.revision,
  });
  return data;
}

export interface TrainerCapabilities {
  project_scope: string;
  control_token: string;
  host: string;
  framework_available: boolean;
  profiles: Record<string, string[]>;
  profile_reasons: Record<string, string | null>;
  devices: { id: string; label: string; total_mib?: number; free_mib?: number }[];
  models: { resource: string; checkpoint_supported: boolean; gpu_requirements?: Record<string, [number, number][]> }[];
  checkpoint_model: string | null;
  checkpoint_error: string | null;
  checkpoint_assets: { model: string; bytes: number; sha256: string }[];
  limits: { smoke_epochs: number; smoke_batch: number; strict_research_epochs: number;
    strict_research_batch: number; trusted_research_epochs: number; cpu_research_batch: number;
    cuda_research_batch: number; max_images: number; research_max_images?: number;
    extended_research_epochs?: number; extended_research_images?: number; extended_research_image_epochs?: number;
    extended_research_seconds?: number };
}

export interface TrainerSubmission {
  submission_id: string;
  scope_id: string;
  kind: 'training' | 'evaluation' | 'retry';
  status: 'preparing' | 'running' | 'cancel_requested' | 'finished' | 'failed' | 'cancelled' |
    'preparation_unverified' | 'preparation_ready' | 'run_associated' | 'interrupted' | 'requires_intervention';
  created_at: string;
  updated_at: string;
  revision: number;
  run_revision: number | null;
  retry_of: string | null;
  model_version_id?: string | null;
  experiment_name?: string;
  experiment_description?: string;
  prepare_only?: true;
  preparation?: { publication_id: string; phase: 'publishing' | 'ready'; total: number; completed: number } | null;
  run_id: string | null;
  error: string | null;
}

export interface TrainerResourceReference {
  kind: string; id: string; reason: string; live: boolean;
}

export interface TrainerStorageItem {
  kind: string; id: string; state: string; files: number | null;
  logical_bytes: number; allocated_bytes: number | null; reserved_bytes: number; retained_bytes: number;
  references: TrainerResourceReference[]; blocking_reasons: string[]; reclaimable: boolean;
}

export interface TrainerStorageInventory {
  project_scope: string;
  items: TrainerStorageItem[];
  limits: { provider_reservations: number; provider_bytes: number; workspace_bytes: number; submissions: number;
    workspace_slots: number; project_workspace_bytes: number; model_artifact_bytes: number | null };
}

export interface TrainerSnapshotDetails {
  project_scope: string; snapshot_id: string;
  class_map: { class_id: number; label: string }[];
  members: { stable_image_id: string; normalized_rel_path: string; annotation_count: number; approval_state: string }[];
}

export type TrainerReclamationKind = 'workspace' | 'provider_publication'

export interface TrainerReclamationPreview {
  project_scope: string; resource_id: string; kind: TrainerReclamationKind; preview_token: string | null;
  state: string; reclaimable_bytes: number; blocking_reasons: string[]; references: TrainerResourceReference[];
}

type TrainerAuthority = Pick<TrainerCapabilities, 'project_scope' | 'control_token'>

async function getTrainerStorage(cap: TrainerAuthority, signal?: AbortSignal) {
  return (await http.get<TrainerStorageInventory>('/trainer/storage', lakeConfig(cap, signal))).data
}

async function getTrainerSnapshot(cap: TrainerAuthority, id: string, signal?: AbortSignal) {
  return (await http.get<TrainerSnapshotDetails>(`/trainer/snapshot-library/${id}`, lakeConfig(cap, signal))).data
}

const reclaimPath = (kind: TrainerReclamationKind, id: string) =>
  `/trainer/storage/${kind === 'workspace' ? 'workspaces' : 'publications'}/${id}/reclaim`

async function previewTrainerReclamation(cap: TrainerCapabilities, kind: TrainerReclamationKind, id: string) {
  return (await http.get<TrainerReclamationPreview>(
    reclaimPath(kind, id), lakeConfig(cap))).data
}

async function confirmTrainerReclamation(cap: TrainerCapabilities, preview: TrainerReclamationPreview) {
  return (await http.post<{ project_scope: string; resource_id: string; kind: TrainerReclamationKind;
    reclaimed_bytes: number; state: string }>(reclaimPath(preview.kind, preview.resource_id),
    { project_scope: cap.project_scope, preview_token: preview.preview_token }, lakeConfig(cap))).data
}

async function getTrainerSubmissions(cap: TrainerCapabilities, signal: AbortSignal, after: string | null) {
  const { data } = await http.get<{ project_scope: string; items: TrainerSubmission[];
    next_after_submission_id: string | null }>('/trainer/submissions', {
    signal, params: { project_scope: cap.project_scope, after_submission_id: after },
    headers: { 'X-Trainer-Control': cap.control_token },
  });
  return data;
}

async function acknowledgeTrainerSubmission(cap: TrainerCapabilities, receipt: TrainerSubmission) {
  const { data } = await http.post<TrainerSubmission>(`/trainer/submissions/${receipt.submission_id}/abandon`, {
    project_scope: cap.project_scope, expected_revision: receipt.revision,
    expected_run_revision: receipt.run_revision,
  }, { headers: { 'X-Trainer-Control': cap.control_token } });
  return data;
}

async function retryTrainerRun(cap: TrainerCapabilities, run: TrainerRun, submissionId: string) {
  return sendTrainerOperation(cap, reserveTrainerOperation(cap.project_scope, 'retry', {
    source_run_id: run.run_id, expected_revision: run.revision,
    submission_id: submissionId,
  }));
}

async function continueTrainerPreparation(cap: TrainerCapabilities, receipt: TrainerSubmission, launch: boolean) {
  const action = launch ? 'launch-prepared' : 'resume-preparation'
  const { data } = await http.post<TrainerSubmission>(`/trainer/submissions/${receipt.submission_id}/${action}`, {
    project_scope: cap.project_scope, expected_revision: receipt.revision,
  }, { headers: { 'X-Trainer-Control': cap.control_token } })
  return data
}

function confirmTrainerOperation(operation: PendingTrainerOperation, receipt: TrainerSubmission) {
  if (receipt.scope_id !== operation.scope || receipt.kind !== operation.kind ||
      receipt.submission_id !== operation.intent.submission_id ||
      operation.kind === 'retry' && receipt.retry_of !== operation.intent.source_run_id ||
      operation.kind === 'evaluation' && (receipt.model_version_id ?? null) !== (operation.intent.model_version_id ?? null)) {
    throw new Error('The response does not match the saved Trainer request.')
  }
  clearTrainerOperation(operation)
  return receipt
}

async function recoverTrainerOperation(cap: TrainerCapabilities, operation: PendingTrainerOperation, submit = false): Promise<TrainerSubmission> {
  if (cap.project_scope !== operation.scope) throw new Error('Trainer project changed.')
  if (submit) return sendTrainerOperation(cap, operation)
  return confirmTrainerOperation(operation, await getTrainerSubmission(cap, operation.intent.submission_id))
}

async function sendTrainerOperation(cap: TrainerCapabilities, operation: PendingTrainerOperation): Promise<TrainerSubmission> {
  const path = operation.kind === 'training' ? '/trainer/submissions' : operation.kind === 'evaluation'
    ? '/trainer/evaluations' : `/trainer/runs/${operation.intent.source_run_id}/retry`
  try {
    const { data } = await http.post<TrainerSubmission>(path, operation.intent, {
      headers: { 'X-Trainer-Control': cap.control_token },
    })
    return confirmTrainerOperation(operation, data)
  } catch (issue) {
    if (axios.isAxiosError(issue) && issue.response?.status === 422) clearTrainerOperation(operation)
    try {
      const current = axios.isAxiosError(issue) && issue.response?.status === 403
        ? await getTrainerCapabilities() : cap
      return await recoverTrainerOperation(current, operation)
    } catch { throw issue }
  }
}

async function getTrainerCapabilities(reference?: string) {
  const { data } = await http.get<TrainerCapabilities>('/trainer/capabilities', {
    params: { checkpoint_reference: reference },
  });
  return data;
}

async function getTrainerApprovedImages(pageSize = 96) {
  const { data } = await http.get<{ inventory_token: string; matched_count: number;
    items: { stable_image_id: string; normalized_rel_path: string }[] }>('/trainer/inventory', {
    params: { eligible: true, page_size: pageSize },
  });
  return data;
}

async function getTrainerApprovalCandidates() {
  const { data } = await http.get<{ items: { image_id: number; stable_image_id: string; normalized_rel_path: string;
    current_raw_identity: string | null; state: string; annotation_mode: 'empty' | 'nonempty' | 'unknown' }[] }>(
    '/trainer/inventory', { params: { eligible: false, page_size: 25 } });
  return data.items;
}

async function adoptTrainerOutput(scope: string, image: number, identity: string) {
  await http.post(`/trainer/images/${image}/adoption`, { expected_raw_identity: identity },
    { params: { project_scope: scope } });
}

async function approveTrainerOutput(scope: string, image: number, identity: string, empty: boolean) {
  await http.put(`/trainer/images/${image}/approval`, {
    expected_raw_identity: identity, state: empty ? 'confirmed_empty' : 'approved_for_training',
  }, { params: { project_scope: scope } });
}

async function prepareTrainerSnapshot(inventoryToken: string, members: string[]) {
  const { data: spec } = await http.post('/trainer/snapshot-specifications', {
    inventory_token: inventoryToken, stable_image_ids: members,
  });
  const { data } = await http.post<{ snapshot_id: string }>('/trainer/snapshots', { spec });
  return data.snapshot_id;
}

async function submitTrainerRun(capabilities: TrainerCapabilities, values: object) {
  return sendTrainerOperation(capabilities, reserveTrainerOperation(capabilities.project_scope, 'training', values))
}

async function getTrainerSubmission(capabilities: TrainerCapabilities, id: string, cancel = false) {
  const { data } = await http.request<TrainerSubmission>({
    method: cancel ? 'POST' : 'GET', url: `/trainer/submissions/${id}${cancel ? '/cancel' : ''}`,
    params: { project_scope: capabilities.project_scope },
    headers: { 'X-Trainer-Control': capabilities.control_token },
  });
  return data;
}

async function getTrainerArtifacts(projectScope: string, runId: string) {
  const { data } = await http.get<{ items: { role: string; bytes: number; sha256: string }[] }>(
    `/trainer/runs/${runId}/artifacts`, { params: { project_scope: projectScope } });
  return data.items;
}

export interface TrainerArtifact {
  availability?: 'reclaimed';
  role: string;
  bytes: number;
  sha256: string;
}

export type TrainerMetricRow = Record<string, number | null>;
export type TrainerScores = Record<'precision' | 'recall' | 'map50' | 'map50_95', number | null>;

export interface TrainerEvaluationConfig {
  image_size: number;
  batch_size: number;
  confidence_ppm: number;
  iou_ppm: number;
  max_detections: number;
  seed: number;
  precision: 'fp32';
}

interface TrainerEvaluationIntent {
  source_run_id: string;
  checkpoint_role: 'best' | 'last';
  checkpoint_sha256: string;
  dataset: 'training_validation' | 'independent_test';
  selection?: { snapshot_id: string; member_ids: string[] } | null;
  settings: TrainerEvaluationConfig;
}

interface TrainerResultBase {
  workspace_state?: 'reclaimed' | 'interrupted';
  run_id: string;
  elapsed_seconds: number | null;
  output_sha256: string;
  verification: 'verified';
  artifacts: TrainerArtifact[];
  provenance: {
    plan_id: string;
    snapshot_id: string;
    split_plan: { train_member_ids: string[]; validation_member_ids: string[] };
    model_identity: { model_family: string; model_scale: string; architecture_head: string };
    training_config: { epochs: number; batch_size: number; training_seed: number };
    execution_profile?: string;
    device?: string;
    publication_id?: string;
    software?: Record<string, string | null> | null;
    initialization?: { kind: 'registered_parent'; version_id: string; role: 'best' | 'last' };
    parent_checkpoint?: { parameters_verified: number; parameters_changed: number };
    cpu_policy?: { max_logical_cpus: number; framework_threads: number };
    research_settings?: { image_size: number; optimizer: string; learning_rate_ppm: number; horizontal_flip_ppm: number };
  };
}

export type TrainerResults = TrainerResultBase & (
  {kind: 'historical_training'; epochs?: TrainerMetricRow[]; final?: TrainerMetricRow} |
  {kind: 'training'; epochs: TrainerMetricRow[]; final: TrainerMetricRow; best: TrainerMetricRow | null;
   training_duration_ms?: number | null; optimizer_steps?: number | null;
   effective_training_settings?: Record<string, string> | null;
   checkpoints: Record<'best' | 'last', (TrainerArtifact & {epoch: number | null}) | null>} |
  {kind: 'evaluation'; evaluation: TrainerEvaluationIntent;
   population?: {labels: string[]; source_counts: number[]; evaluated_counts: number[]; digest: string};
   pixel_metrics?: {classes: TrainerPixelClass[]} | null;
   metrics: {
    images: number; instances: number; duration_ms: number; box: TrainerScores | null; mask: TrainerScores | null;
    classes: {class_id: number; label?: string; instances: number; box: TrainerScores | null; mask: TrainerScores | null}[];
    charts?: TrainerEvaluationCharts;
  }});

export interface TrainerEvaluationCharts {
  curves: Record<string, [number, number][]>;
  confusion_counts: number[][] | null;
}

export interface TrainerPixelMacro {
  image_count: number;
  mean_iou: number | null;
  mean_dice: number | null;
  mean_precision: number | null;
  mean_recall: number | null;
  precision_image_count: number;
  recall_image_count: number;
}

export interface TrainerPixelClass extends TrainerPixelMacro {
  class_id: number;
  label: string;
  mean_iou: number;
  median_iou: number;
  global_iou: number;
  mean_dice: number;
  median_dice: number;
  global_dice: number;
  global_precision: number | null;
  global_recall: number | null;
  zero_prediction_count: number;
  foreground_positive: TrainerPixelMacro;
  background_only: TrainerPixelMacro;
  per_image: {member_id: string; shape: number[]; truth: number; predicted: number; intersection: number;
    union: number; iou: number; dice: number; precision: number | null; recall: number | null}[];
}

export interface TrainerComparison {
  classification: 'strict' | 'environment_differences' | 'incompatible';
  differences: string[];
  other: TrainerResults;
}

async function getTrainerComparison(projectScope: string, runId: string, otherId: string, signal: AbortSignal) {
  const { data } = await http.get<TrainerComparison>(`/trainer/runs/${runId}/comparison`,
    { params: { project_scope: projectScope, other_run_id: otherId }, signal });
  return data;
}

async function getTrainerResults(projectScope: string, runId: string, signal?: AbortSignal) {
  const { data } = await http.get<TrainerResults>(`/trainer/runs/${runId}/results`,
    { params: { project_scope: projectScope }, signal });
  return data;
}

async function getTrainerResultCsv(projectScope: string, runId: string) {
  const { data } = await http.get<Blob>(`/trainer/runs/${runId}/results`,
    { params: { project_scope: projectScope, format: 'csv' }, responseType: 'blob' });
  return data;
}

async function submitTrainerEvaluation(capabilities: TrainerCapabilities, values: object) {
  return sendTrainerOperation(capabilities, reserveTrainerOperation(capabilities.project_scope, 'evaluation', values))
}

export interface LakeVersion {
  id: string;
  name: string;
  status: 'candidate' | 'active' | 'superseded' | 'rejected';
  created_at: string;
  run_id: string;
  role: 'best' | 'last';
  bytes: number;
  sha256: string;
  task: string;
  family: string;
  scale: string;
  compatibility_error: string | null;
  evaluation_count: number;
}

export interface LakeRule {
  metric: string;
  direction: 'maximize' | 'minimize';
  minimum: number;
  required: boolean;
}

export interface LakeAssessment {
  id: string;
  candidate: string;
  evaluation_id: string;
  eligible: boolean;
  comparability: { classification: string; differences: string[] };
  outcomes: { rule: LakeRule; baseline: number | null; candidate: number | null;
    improvement: number | null; outcome: string }[];
}

export interface LakeMetric {
  id: string;
  label: string;
  unit: 'fraction' | 'count';
  reduction: string;
  policy_eligible: boolean;
  direction: LakeRule['direction'] | null;
  availability: 'available' | 'unavailable';
}

export interface LakeInventory {
  scope: string;
  revision: number;
  active: string | null;
  baseline: { version_id: string; evaluation_id: string } | null;
  policy: { id: string; rules: LakeRule[] } | null;
  assessment: LakeAssessment | null;
  comparison?: (Pick<TrainerEvaluationIntent, 'dataset' | 'selection' | 'settings'> & { member_ids: string[]; source_run_id: string }) | null;
  capacity: { artifact_bytes: number; pending_bytes: number; limit_bytes: number; max_versions: number;
    registry_bytes: number; registry_bytes_remaining: number; max_registry_bytes: number; max_revisions: number;
    revisions_remaining: number; orphan_artifact_bytes: number; max_evaluations_per_version: number };
  runtime: { version_id: string | null; sha256: string | null; preview: boolean; loading: boolean;
    requested_version: string | null; error: string | null; device: string | null;
    loaded_model?: AIRuntimeIdentity | null; requested_model?: AIRuntimeIdentity | null; attempt_id?: string | null };
  versions: LakeVersion[];
}

export interface LakeDetails {
  id: string;
  name: string;
  description: string;
  parent: string | null;
  verification: string;
  metric_catalog: { schema_version: number; metrics: LakeMetric[] };
  source: { classes: string[]; plan: { split_plan: { validation_member_ids: string[] } }; run_id: string; role: 'best' | 'last';
    epoch: number | null; execution_profile: string; software: unknown; metrics: TrainerMetricRow | null };
  evaluations: Record<string, { result: Extract<TrainerResults, { kind: 'evaluation' }>;
    observations: Record<string, number | null>; contributors?: Record<string, number> }>;
  history: { revision: number; action: string; at: string; reason?: string }[];
}

function lakeConfig(capabilities: TrainerAuthority, signal?: AbortSignal) {
  return { headers: { 'X-Trainer-Control': capabilities.control_token }, signal,
    params: { project_scope: capabilities.project_scope }, timeout: 120_000 };
}

async function getModelLake(capabilities: TrainerCapabilities, signal?: AbortSignal) {
  return (await http.get<LakeInventory>('/model-lake', lakeConfig(capabilities, signal))).data;
}

async function getModelLakeDetails(capabilities: TrainerCapabilities, id: string, signal?: AbortSignal) {
  return (await http.get<LakeDetails>(`/model-lake/versions/${id}`, lakeConfig(capabilities, signal))).data;
}

async function updateModelLake<T = unknown>(capabilities: TrainerCapabilities, path: string, values: object) {
  return (await http.post<T>(`/model-lake${path}`, values, lakeConfig(capabilities))).data;
}

export function modelLakeError(error: unknown) {
  const err = error as { response?: { data?: { detail?: { code?: string } } } };
  const code = err.response?.data?.detail?.code;
  const messages: Record<string, string> = {
    stale_revision: 'The registry changed. Review the current selection before retrying.',
    stale_assessment: 'Run a new assessment before promoting this version.',
    registry_invalid: 'The Model Lake registry failed validation.',
    evaluation_evidence_invalid: 'The retained evaluation failed scientific verification.',
    registry_capacity: 'The registry has reached its metadata or revision limit.',
    promotion_capacity: 'The registry has insufficient capacity for both assessment and promotion.',
    evidence_capacity: 'This version has reached its attached evaluation limit.',
    annotation_insufficient_memory: 'Available memory is below the admission threshold.',
    annotation_load_busy: 'Another annotation model is loading.',
    artifact_invalid: 'The registered checkpoint is missing or corrupted.',
    artifact_capacity: 'This checkpoint would exceed the project storage limit.',
    evaluation_checkpoint_mismatch: 'The evaluation is bound to a different checkpoint.',
    annotation_checkpoint_incompatible: 'The checkpoint does not match the registered model or classes.',
    annotation_device_unavailable: 'The selected inference device is unavailable.',
    annotation_class_mapping_changed: 'The annotator labels no longer match the registered model.',
  };
  return code ? messages[code] ?? code.replace(/_/g, ' ') : 'The Model Lake request failed.';
}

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

// â”€â”€â”€ Dataset â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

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

// â”€â”€â”€ Images â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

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

// â”€â”€â”€ Annotations â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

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

// â”€â”€â”€ AI â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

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

// â”€â”€â”€ Settings â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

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

// â”€â”€â”€ Export â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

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

async function cancelExport(jobId: string): Promise<void> {
  await http.post(`/export/cancel/${jobId}`, {});
}

// â”€â”€â”€ Health â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

async function health(): Promise<HealthResponse> {
  const { data } = await http.get<HealthResponse>('/health', { timeout: 3_000 });
  return data;
}

// â”€â”€â”€ Collector â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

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

// â”€â”€â”€ Exported API object â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

export const api = {
  getTrainerProject,
  getTrainerRuns,
  getTrainerRun,
  cancelTrainerRun,
  checkTrainerRunRecovery,
  getModelLake,
  getModelLakeDetails,
  updateModelLake,
  getTrainerCapabilities,
  getTrainerApprovedImages,
  getTrainerApprovalCandidates,
  adoptTrainerOutput,
  approveTrainerOutput,
  prepareTrainerSnapshot,
  submitTrainerRun,
  getTrainerSubmission,
  getTrainerSubmissions,
  acknowledgeTrainerSubmission,
  retryTrainerRun,
  continueTrainerPreparation,
  getTrainerStorage,
  getTrainerSnapshot,
  previewTrainerReclamation,
  confirmTrainerReclamation,
  recoverTrainerOperation,
  getTrainerArtifacts,
  getTrainerResults,
  getTrainerComparison,
  getTrainerResultCsv,
  submitTrainerEvaluation,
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
  cancelExport,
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
