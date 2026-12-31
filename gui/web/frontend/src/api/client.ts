import axios from 'axios';
import {forgetTrainerCache} from './trainerReadCache';
import type { ResearchRecipe } from './trainerResearchSettings';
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
  DeviceCapabilities,
  AIModelInfo,
  HFAuthStatus,
  HFAuthValidation,
  AIConfig,
  AIStatus,
  AIRuntimeIdentity,
  SAMPromptData,
  PredictResponse,
  AutomaticFeedbackSave,
  DetectContext,
  FeedbackSave,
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

export type TrainerResumeSelection = {source_run_id:string;source_output_sha256:string;source_partition_id?:string;target_partition_id?:string;source_recovery_sha256?:never}
  | {source_run_id:string;source_recovery_sha256:string;source_output_sha256?:never;source_partition_id?:never;target_partition_id?:never}
export type TrainerContinuationProgress={source_run_id:string;source_epoch:number;target_epoch:number;mode:'same_dataset'|'expanded'|'recovery'}
export type TrainerResumeState=TrainerArtifact&{format:'ultralytics-native-v1';epoch:number}
export type TrainerContinuationEvidence={source_checkpoint_sha256:string;source_epoch:number;target_epoch:number;optimizer_entries_restored:number;ema_updates_restored:number;scaler_restored:true;scheduler_policy:string;dataset_policy?:string;best_fitness_policy?:string}
export type TrainerContinuationIdentity=TrainerResumeSelection&{kind:'resume_training';source_epoch:number;checkpoint_sha256:string;dataset_expansion?:{added_train_count:number;validation_count:number;test_count:number;source_partition_id:string;target_partition_id:string;source_test_snapshot_id:string;target_test_snapshot_id:string}}
export interface TrainerRun {
  run_id: string;
  execution_kind: 'contract_probe' | 'ultralytics_train_v1';
  state: 'CREATED' | 'STARTING' | 'RUNNING' | 'CANCEL_REQUESTED' | 'SUCCEEDED' | 'FAILED' | 'CANCELLED' | 'INTERRUPTED';
  plan_id?: string;
  revision: number;
  created_at: string;
  updated_at?: string;
  archive_eligible?: boolean;
  resume_candidate?: boolean|null;
  continuation?: TrainerContinuationProgress|null;
  recovery_checkpoint?: {phase_epoch:number;cumulative_epoch:number;target_epoch:number;source_recovery_sha256:string;sha256:string;bytes:number;cessation_recorded:boolean}|null;
  started_at?: string | null;
  finished_at?: string | null;
  evaluation_source_run_id?: string | null;
  evaluation_intake_id?: string | null;
  evaluation_dataset?: 'training_validation' | 'independent_test' | null;
  evaluation_checkpoint_role?: 'best' | 'last' | null;
  submission_id?: string | null;
  retry_of?: string | null;
  process_exit?: { exit_code: number; observed_at: string } | null;
  progress: { completed: number; total: number };
  result: { kind: 'contract_probe' } | { kind: 'ultralytics_train_v1'; output_sha256: string } | null;
  error: { code: string } | null;
}

export type TrainerLivePhase = 'initializing' | 'training' | 'validation' | 'saving' | 'epoch_complete' | 'finalizing' | 'verifying'
export interface TrainerLiveActivity {
  phase: TrainerLivePhase;
  epoch: number;
  elapsed_ms: number;
}
export interface TrainerLiveSample extends TrainerLiveActivity {
  batch: number;
  batches: number;
  metrics: Record<string, number>;
}
export interface TrainerLiveEpoch {
  epoch: number;
  elapsed_ms: number;
  metrics: Record<string, number>;
}
export interface TrainerLiveSnapshot {
  latest: TrainerLiveSample | null;
  epochs: TrainerLiveEpoch[];
  activity: TrainerLiveActivity[];
  age_ms: number;
}
export interface TrainerLiveMonitorResponse {
  project_scope: string;
  run: TrainerRun;
  live: TrainerLiveSnapshot | null;
}

async function getTrainerLiveMonitor(projectScope: string, runId: string, signal: AbortSignal) {
  const { data } = await http.get<TrainerLiveMonitorResponse>(`/trainer/runs/${runId}/live`, {
    signal, params: { project_scope: projectScope },
  });
  if (data.project_scope !== projectScope || data.run?.run_id !== runId)
    throw new Error('Live monitor identity mismatch.');
  return data;
}

async function getTrainerProject(signal: AbortSignal) {
  const { data } = await http.get<{ project_scope: string }>('/trainer/current-project', { signal });
  return data.project_scope;
}

async function getTrainerRuns(projectScope: string, after: string | null, signal: AbortSignal, recent = false) {
  const { data } = await http.get<{ items: TrainerRun[]; next_after_run_id: string | null }>('/trainer/runs', {
    signal,
    params: { project_scope: projectScope, after_run_id: after, limit: 25, ...(recent?{order:'recent'}:{}) },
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
  hardware?: { cpu_threads: number | null; total_memory_bytes: number | null; available_memory_bytes: number | null };
  models: { resource: string; checkpoint_supported: boolean;
    identity?: { provider_id: string; model_family: string; model_scale: string; architecture_head: string };
    gpu_requirements?: Record<string, [number, number][]>;
    research_gpu_requirements_by_size?: Record<string, [number, number][]>;
    local_cuda_estimated_mib_by_size?: Record<string, number[]>;
    research_cpu_requirements_by_size?: Record<string, boolean[]>;
    research_cpu_memory_mib_by_size?: Record<string, number[]> }[];
  candidate_scan_version?: number | null;
  reviewed_approval_version?: number;
  held_out_evaluation_version?: number;
  held_out_approval_batch_limit?: number;
  held_out_freeze_version?: number;
  evaluation_geometry_version?: number;
  shape_evaluation_version?: number;
  partition_planner_version?: number;
  research_settings_version?: number;
  tensor_adaptation?: Record<string,ResearchRecipe>;
  local_research_version?: number;
  local_cuda_policy_version?: number;
  preparation_recovery_version?: number;
  research_image_sizes?: number[];
  research_pixel_epoch_limit?: number;
  extended_pixel_epoch_limit?: number;
  checkpoint_model: string | null;
  checkpoint_error: string | null;
  checkpoint_release?: string;
  checkpoint_assets: { model: string; bytes: number; sha256: string }[];
  limits: { smoke_epochs: number; smoke_batch: number; strict_research_epochs: number;
    strict_research_batch: number; trusted_research_epochs: number; cpu_research_batch: number;
    cuda_research_batch: number; max_images: number; research_max_images?: number;
    extended_research_epochs?: number; extended_research_images?: number; extended_research_image_epochs?: number;
    extended_research_seconds?: number; local_research_images?: number; local_research_epochs?: number; local_research_batch?: number };
}

export interface TrainerPreparationActivity {
  mode: 'prepare' | 'launch';
  stage: 'checkpoint' | 'configuration' | 'resources' | 'convert' | 'publish' | 'verify' | 'reuse' | 'ready' | 'request' | 'associate';
  completed: number | null;
  total: number | null;
  started_at: string;
  reused: boolean;
}

export type TrainerPreparationFailure = {schema_version:1;code:string} & (
  | {kind:'ram';dataset_bytes:number;worker_bytes:number;reserve_bytes:number;available_bytes:number}
  | {kind:'disk';required_bytes:number;available_bytes:number}
  | {kind:'cpu_memory'|'dataset_size'|'publication_bytes';required_bytes:number;limit_bytes:number}
  | {kind:'gpu_memory';required_total_mib:number;required_free_mib:number;total_mib:number;free_mib:number}
  | {kind:'publication_count';current_count:number;limit_count:number}
  | {kind:'file_count';required_count:number;limit_count:number}
  | {kind:'member';image_id:string;image_index:number;image_count:number;image_name?:string;annotation_index?:number;geometry_detail?:string}
  | {kind:'asset';asset_name:string}
  | {kind:'composition_input';source_scope:string;image_name:string;contribution:'new'|'replay'}
  | {kind:'independent_test';detail:string}
)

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
  preparation_retry_of?: string;
  model_version_id?: string | null;
  experiment_name?: string | null;
  experiment_description?: string | null;
  experiment_id?: string;
  associated_run?: TrainerRun | null;
  model?: string;
  epochs?: number;
  evaluation_source_run_id?: string;
  evaluation_intake_id?: string;
  evaluation_dataset?: 'training_validation' | 'independent_test';
  evaluation_checkpoint_role?: 'best' | 'last';
  prepare_only?: true;
  preparation_activity?: TrainerPreparationActivity;
  preparation_failure?: TrainerPreparationFailure;
  preparation?: { publication_id: string; phase: 'publishing' | 'ready'; total: number; completed: number } | null;
  run_id: string | null;
  error: string | null;
}

export interface TrainerSavedIntent {
  project_scope: string;
  submission_id: string;
  prepare_only: true;
  experiment_name?: string;
  experiment_description?: string;
  snapshot_id: string;
  model: string;
  profile: string;
  device: string;
  workload: string;
  checkpoint_reference?: string;
  tensor_parent?: { version_id:string; sha256:string; trust_acknowledged:true };
  registered_parent?: { version_id: string; role: 'best' | 'last' };
  resume_source?: TrainerResumeSelection;
  epochs: number;
  batch_size: number;
  training_seed: number;
  research_settings?: ResearchRecipe;
  split: { kind: 'explicit'; policy_version: 1; train_member_ids: string[]; validation_member_ids: string[] };
}

export interface TrainerResumeOptions {
  project_scope:string;run_id:string;experiment_name:string|null;
  source:TrainerResumeSelection&{source_epoch:number;source_target_epoch?:number;checkpoint_sha256:string;checkpoint_bytes:number;platform:string;device:string};
  configuration:Pick<TrainerSavedIntent,'model'|'profile'|'device'|'workload'|'batch_size'|'training_seed'|'research_settings'>;
  original:Pick<TrainerSavedIntent,'snapshot_id'|'split'>;
  max_additional_epochs:number;
  expansions:(Pick<TrainerSavedIntent,'snapshot_id'|'split'>&{source_partition_id:string;target_partition_id:string;added_train_count:number;test_count:number})[];
}
export interface TrainerLineagePhase {run_id:string;state:TrainerRun['state'];mode:'initial'|'expanded'|'same_dataset'|'recovery';from_epoch:number;to_epoch:number;snapshot_id:string;train_count:number;validation_count:number;output_sha256:string|null}
async function getTrainerResumeOptions(cap:TrainerAuthority,runId:string,signal:AbortSignal){
  const {data}=await http.get<TrainerResumeOptions>(`/trainer/runs/${runId}/resume-options`,{...lakeConfig(cap,signal),timeout:180_000})
  if(data.project_scope!==cap.project_scope||data.run_id!==runId||data.source?.source_run_id!==runId||
    data.configuration?.device!==data.source.device||data.configuration?.workload!=='local_research'||
    data.configuration?.profile!=='trusted-local-v1'||!Number.isInteger(data.source.source_epoch)||
    !Number.isInteger(data.max_additional_epochs)||data.max_additional_epochs<1||
    data.source.source_epoch+data.max_additional_epochs>500)throw new Error('Resume source identity mismatch.')
  return data
}
async function getTrainerLineage(cap:TrainerAuthority,runId:string,signal:AbortSignal){
  const {data}=await http.get<{project_scope:string;run_id:string;phases:TrainerLineagePhase[]}>(`/trainer/runs/${runId}/lineage`,{...lakeConfig(cap,signal),timeout:180_000})
  if(data.project_scope!==cap.project_scope||data.run_id!==runId||data.phases.at(-1)?.run_id!==runId||
    !data.phases.length||data.phases.length>500||
    data.phases.some((p,i)=>p.from_epoch!==(i?data.phases[i-1].to_epoch+1:1)||p.to_epoch<p.from_epoch))throw new Error('Lineage identity mismatch.')
  return data.phases
}

export function canRetryTrainerPreparation(receipt: TrainerSubmission | null): boolean {
  return receipt !== null && receipt.kind === 'training' && receipt.prepare_only === true &&
    !receipt.run_id && ['failed', 'cancelled', 'interrupted'].includes(receipt.status) &&
    receipt.error !== 'cancellation_requires_intervention';
}

export interface TrainerResourceReference {
  kind: string; id: string; reason: string; live: boolean; name?:string;
}

export interface TrainerDatasetDetails {
  name?:string; created_at?:string; last_used_at?:string|null; experiment_names?:string[];
  member_count?:number|null; class_count?:number|null; train_count?:number|null; validation_count?:number|null;
  annotation_count_total?:number; confirmed_empty_count?:number; prepared_publications?:number;
  snapshot_id?:string|null; dataset_role?:string; metadata_unavailable?:boolean;
  composition_kind?: 'adaptation' | 'independent_test';
}
export interface TrainerPreviousSplit {
  id:string;name:string;created_at:string;train_member_ids:string[];validation_member_ids:string[];
}
export interface TrainerStorageItem {
  kind: string; id: string; state: string; files: number | null;
  logical_bytes: number; allocated_bytes: number | null; reserved_bytes: number; retained_bytes: number;
  references: TrainerResourceReference[]; blocking_reasons: string[]; reclaimable: boolean;
  details?:TrainerDatasetDetails|null;
}

export interface TrainerStorageInventory {
  project_scope: string;
  items: TrainerStorageItem[];
  limits: { provider_reservations: number; provider_bytes: number; workspace_bytes: number; submissions: number;
    workspace_slots: number; project_workspace_bytes: number; model_artifact_bytes: number | null;
    local_dynamic_capacity?:boolean;local_available_bytes?:number;local_publication_count_limit?:number;
    local_workspace_count_limit?:number;local_publication_bytes?:number };
}

export interface AdaptationSource {
  scope: string; dataset: string; partition_id: string
  counts: Record<'train' | 'validation' | 'test', number>
}

export interface CompositionReceipt {
  kind: 'adaptation'
  parent: {version_id: string; role: 'best' | 'last'}
  replay: {count: number; seed: number; excluded?: {member_id: string; reason: string}[]}
  contributions: {scope: string; kind: 'new' | 'replay'; role: string; source_members: number}[]
  independent_tests: {scope: string; partition_id: string; snapshot_id: string}[]
  members: Record<string, {role: 'train' | 'validation'; origins: {
    scope: string; snapshot_id: string; member_id: string; source_path: string; contribution: 'new' | 'replay'
    feedback: {observation_id: string}[]
    ancestral_origins?: {scope: string; snapshot_id: string; member_id: string}[]
  }[]}>
}

export interface TrainerSnapshotDetails {
  project_scope: string; snapshot_id: string;
  details?:TrainerDatasetDetails; previous_splits?:TrainerPreviousSplit[]; composition?: CompositionReceipt | {kind: 'independent_test'};
  class_map: { class_id: number; label: string }[];
  members: { stable_image_id: string; normalized_rel_path: string; annotation_count: number; approval_state: string }[];
}

export type TrainerReclamationKind = 'workspace' | 'provider_publication' | 'snapshot'

export interface TrainerReclamationPreview {
  project_scope: string; resource_id: string; kind: TrainerReclamationKind; preview_token: string | null;
  state: string; reclaimable_bytes: number; blocking_reasons: string[]; references: TrainerResourceReference[];
}

export type TrainerAuthority = Pick<TrainerCapabilities, 'project_scope' | 'control_token'>
export interface TrainerContext extends TrainerAuthority {
  history_version?: number
  linked_evaluations_version?: number
  evaluation_status_version?: number
  compute_labels_version?: number
  artifact_cleanup_version?: number
}
export function unsupportedTrainerRead(issue:unknown){
  return axios.isAxiosError(issue)&&[404,501].includes(issue.response?.status??0)
}
async function getTrainerContext(signal?:AbortSignal,allowLegacy=true):Promise<TrainerContext>{
  try{
    const {data}=await http.get<TrainerContext>('/trainer/context',{signal})
    if(!/^[a-f0-9]{64}$/.test(data.project_scope)||typeof data.control_token!=='string'||!data.control_token)
      throw new Error('Invalid Trainer project context.')
    return data
  }catch(issue){
    if(!allowLegacy||!unsupportedTrainerRead(issue))throw issue
    return getTrainerCapabilities(undefined,signal)
  }
}
export interface TrainerHistoryPage {
  project_scope:string
  runs:TrainerRun[]
  submissions:TrainerSubmission[]
  archive:TrainerHistoryArchive
  next_after_run_id:string|null
  next_after_submission_id:string|null
}
async function getTrainerHistory(cap:TrainerAuthority,params:{after_run_id?:string|null;after_submission_id?:string|null;
  run_limit?:number;submission_limit?:number;include_run_id?:string|null},signal:AbortSignal){
  const {data}=await http.get<TrainerHistoryPage>('/trainer/history',{signal,
    headers:{'X-Trainer-Control':cap.control_token},params:{project_scope:cap.project_scope,...params}})
  if(data.project_scope!==cap.project_scope||data.archive.project_scope!==cap.project_scope||
     data.submissions.some(item=>item.scope_id!==cap.project_scope))throw new Error('Project changed.')
  return data
}

export type PartitionRole = 'train' | 'validation' | 'test' | 'excluded'
export interface PartitionSettings {
  schema_version: 1
  policy: 'generate' | 'existing'
  method: 'random' | 'stratified' | 'balanced'
  seed: number
  validation_percent: number
  test_percent: number
  filename_prefix: boolean
  separator: string
  prefix_tokens: number
  continuity: boolean
  numeric_gap: number
  boundary_mae_ppm: number
  boundary_correlation_ppm: number
  capture_metadata: boolean
  capture_gap_seconds: number
  gps_decimals: number
  parent_folder: boolean
  visual_similarity: boolean
  morphology: boolean
  dhash_distance: number
  ahash_distance: number
  similarity_mae_ppm: number
}
export interface PartitionSummary {
  partition_id: string
  population_snapshot_id: string
  training_snapshot_id: string
  test_snapshot_id: string
  settings: PartitionSettings
  counts: Record<PartitionRole, number>
  target_counts: Record<Exclude<PartitionRole,'excluded'>,number>
  train_member_ids: string[]
  validation_member_ids: string[]
  test_member_ids: string[]
  excluded_member_ids: string[]
}
export interface PartitionCatalog {
  project_scope: string
  items: PartitionSummary[]
  roles: Record<string, PartitionRole>
}
export interface PartitionReview {
  merges: string[][]
  dismissed: string[][]
  manual_groups: Record<string,string>
  manual_roles: Record<string,PartitionRole>
}
export interface PartitionAnalysis {
  project_scope: string
  analysis_id: string
  snapshot_id: string
  settings: PartitionSettings
  reused_features: boolean
  members: {id:string; path:string; image_sha256:string; group_keys:string[]; features:Record<string,number>}[]
  proposal: {
    assignments: Record<string,PartitionRole>
    groups: {id:string;members:string[];role:PartitionRole;evidence:string[];features:Record<string,number>}[]
    counts: Record<PartitionRole,number>
    target_counts: Record<Exclude<PartitionRole,'excluded'>,number>
    distribution: Record<Exclude<PartitionRole,'excluded'>,Record<string,number>>
    conflicts: {image_sha256:string;members:string[]}[]
    warnings: string[]
  }
  screen: {enabled:boolean; complete_within_threshold:boolean; high_count:number;review_count:number;comparisons:number;
    pairs:{members:string[];tier:'high'|'review';dhash_distance:number;ahash_distance:number;mae_ppm:number;reviewed_false_positive?:boolean}[]}
  review: PartitionReview
}
async function getTrainerPartitions(cap:TrainerAuthority,signal?:AbortSignal) {
  return (await http.get<PartitionCatalog>('/trainer/partitions',lakeConfig(cap,signal))).data
}
async function analyzeTrainerPartition(cap:TrainerAuthority,snapshot_id:string,settings:PartitionSettings,review:PartitionReview,signal?:AbortSignal) {
  return (await http.post<PartitionAnalysis>('/trainer/partitions/analyze',{snapshot_id,settings,...review},
    {...lakeConfig(cap,signal),timeout:600_000})).data
}
async function freezeTrainerPartition(cap:TrainerAuthority,analysis_id:string,signal?:AbortSignal) {
  return (await http.post<PartitionSummary>('/trainer/partitions/freeze',{analysis_id,review_confirmed:true},
    {...lakeConfig(cap,signal),timeout:600_000})).data
}
async function getTrainerPartitionManifest(cap:TrainerAuthority,id:string,signal?:AbortSignal) {
  return (await http.get<unknown>(`/trainer/partitions/${id}`,lakeConfig(cap,signal))).data
}
async function getTrainerPartitionPreview(cap:TrainerAuthority,analysis:string,member:string,signal?:AbortSignal) {
  return (await http.get<Blob>(`/trainer/partitions/analysis/${analysis}/preview/${member}`,
    {...lakeConfig(cap,signal),responseType:'blob'})).data
}

async function getTrainerStorage(cap: TrainerAuthority, signal?: AbortSignal) {
  return (await http.get<TrainerStorageInventory>('/trainer/storage', lakeConfig(cap, signal))).data
}

async function getTrainerSnapshot(cap: TrainerAuthority, id: string, signal?: AbortSignal) {
  return (await http.get<TrainerSnapshotDetails>(`/trainer/snapshot-library/${id}`, lakeConfig(cap, signal))).data
}

async function listAdaptationSources(cap: TrainerAuthority, signal?: AbortSignal) {
  return (await http.get<{project_scope: string; sources: AdaptationSource[]; unavailable_scopes?: string[]}>('/trainer/adaptation-sources',
    lakeConfig(cap, signal))).data
}

async function composeAdaptation(cap: TrainerAuthority, body: {
  version_id: string; role: 'best' | 'last'; replay_count: number; replay_seed: number; use_corrected_replay?: boolean
  sources: {scope: string; partition_id: string; require_feedback: boolean}[]
}, signal?: AbortSignal) {
  return (await http.post<{snapshot_id: string; composition: CompositionReceipt}>('/trainer/adaptation-compositions',
    body, {...lakeConfig(cap, signal), timeout: 600_000})).data
}

const reclaimPath = (kind: TrainerReclamationKind, id: string) =>
  `/trainer/storage/${kind === 'workspace' ? 'workspaces' : kind === 'snapshot' ? 'snapshots' : 'publications'}/${id}/reclaim`

async function previewTrainerReclamation(cap: TrainerAuthority, kind: TrainerReclamationKind, id: string) {
  return (await http.get<TrainerReclamationPreview>(
    reclaimPath(kind, id), {...lakeConfig(cap),timeout:600_000})).data
}

async function confirmTrainerReclamation(cap: TrainerAuthority, preview: TrainerReclamationPreview) {
  return (await http.post<{ project_scope: string; resource_id: string; kind: TrainerReclamationKind;
    reclaimed_bytes: number; state: string }>(reclaimPath(preview.kind, preview.resource_id),
    { project_scope: cap.project_scope, preview_token: preview.preview_token }, {...lakeConfig(cap),timeout:600_000})).data
}

async function getTrainerSubmissions(cap: TrainerAuthority, signal: AbortSignal, after: string | null, history = false) {
  const { data } = await http.get<{ project_scope: string; items: TrainerSubmission[];
    next_after_submission_id: string | null }>('/trainer/submissions', {
    signal, params: { project_scope: cap.project_scope, after_submission_id: after, ...(history?{history:true}:{}) },
    headers: { 'X-Trainer-Control': cap.control_token },
  });
  return data;
}

export interface TrainerArchiveEntry {
  kind: 'run' | 'submission'
  id: string
  revision: number
  run_id: string | null
  run_revision: number | null
}
export interface TrainerHistoryArchive {
  project_scope: string
  revision: number
  entries: TrainerArchiveEntry[]
  deleted?: TrainerArchiveEntry[]
  pending_deletion?: TrainerArchiveEntry[]
}

export interface TrainerDeletionPreview {
  project_scope:string
  expected_revision:number
  entries:TrainerArchiveEntry[]
  blockers:{code:string;id:string}[]
  reclaimable_bytes:number
  resources:{run_id:string;files:number;checkpoint_files:number;logical_bytes:number}[]
  publications?:{publication_id:string;files:number;logical_bytes:number}[]
  preview_token:string|null
}
function equivalentHistoryEntries(a:TrainerArchiveEntry[],b:TrainerArchiveEntry[]){
  return a.length===b.length&&a.every(item=>b.some(other=>item.id===other.id&&item.kind===other.kind&&
    item.revision===other.revision&&item.run_id===other.run_id&&item.run_revision===other.run_revision))
}
async function previewTrainerHistoryDeletion(cap:TrainerAuthority,revision:number,entries:TrainerArchiveEntry[]){
  const {data}=await http.post<TrainerDeletionPreview>('/trainer/history-deletion/preview',{
    project_scope:cap.project_scope,expected_revision:revision,entries,
  },{headers:{'X-Trainer-Control':cap.control_token}})
  if(data.project_scope!==cap.project_scope||data.expected_revision!==revision||!equivalentHistoryEntries(entries,data.entries))
    throw new Error('Deletion preview identity changed.')
  return data
}
async function confirmTrainerHistoryDeletion(cap:TrainerAuthority,preview:TrainerDeletionPreview){
  if(preview.project_scope!==cap.project_scope||!preview.preview_token||preview.blockers.length)
    throw new Error('Deletion preview is not eligible.')
  const {data}=await http.post<{archive:TrainerHistoryArchive;reclaimed_bytes:number}>('/trainer/history-deletion/confirm',{
    project_scope:cap.project_scope,expected_revision:preview.expected_revision,entries:preview.entries,
    preview_token:preview.preview_token,
  },{headers:{'X-Trainer-Control':cap.control_token}})
  if(data.archive.project_scope!==cap.project_scope||!preview.entries.every(entry=>
    equivalentHistoryEntries([entry],data.archive.deleted?.filter(item=>item.kind===entry.kind&&item.id===entry.id)??[]))||
    data.archive.pending_deletion?.length)
    throw new Error('Deletion completion could not be verified.')
  return data
}

export interface TrainerArtifactCleanupPreview {
  project_scope:string
  expected_revision:number
  entries:TrainerArchiveEntry[]
  blockers:{code:string;id:string}[]
  reclaimable_bytes:number
  resources:{run_id:string;files:number;logical_bytes:number;state:string}[]
  preview_token:string|null
}
async function previewTrainerArtifactCleanup(cap:TrainerAuthority,revision:number,entries:TrainerArchiveEntry[]){
  const {data}=await http.post<TrainerArtifactCleanupPreview>('/trainer/artifact-cleanup/preview',{
    project_scope:cap.project_scope,expected_revision:revision,entries,
  },{headers:{'X-Trainer-Control':cap.control_token},timeout:180000})
  if(data.project_scope!==cap.project_scope||data.expected_revision!==revision||!equivalentHistoryEntries(entries,data.entries))
    throw new Error('Artifact cleanup preview identity changed.')
  return data
}
async function confirmTrainerArtifactCleanup(cap:TrainerAuthority,preview:TrainerArtifactCleanupPreview){
  if(preview.project_scope!==cap.project_scope||!preview.preview_token||preview.blockers.length)
    throw new Error('Artifact cleanup preview is not eligible.')
  const {data}=await http.post<{project_scope:string;entries:TrainerArchiveEntry[];run_ids:string[];reclaimed_bytes:number}>('/trainer/artifact-cleanup/confirm',{
    project_scope:cap.project_scope,expected_revision:preview.expected_revision,entries:preview.entries,
    preview_token:preview.preview_token,
  },{headers:{'X-Trainer-Control':cap.control_token},timeout:180000})
  if(data.project_scope!==cap.project_scope||!equivalentHistoryEntries(preview.entries,data.entries)||
      !data.run_ids.every(id=>preview.resources.some(resource=>resource.run_id===id))||
      !Number.isSafeInteger(data.reclaimed_bytes)||data.reclaimed_bytes<0)
    throw new Error('Artifact cleanup completion could not be verified.')
  return data
}

async function getTrainerHistoryArchive(cap: TrainerAuthority, signal?: AbortSignal) {
  const {data} = await http.get<TrainerHistoryArchive>('/trainer/history-archive', {
    params: {project_scope:cap.project_scope}, headers:{'X-Trainer-Control':cap.control_token}, signal,
  })
  if(data.project_scope!==cap.project_scope) throw new Error('Project changed.')
  return data
}

async function updateTrainerHistoryArchive(cap: TrainerAuthority, revision: number,
  operation: 'archive'|'restore', entries: TrainerArchiveEntry[]) {
  const {data}=await http.post<TrainerHistoryArchive>('/trainer/history-archive',{
    project_scope:cap.project_scope, expected_revision:revision, operation, entries,
  },{headers:{'X-Trainer-Control':cap.control_token}})
  if(data.project_scope!==cap.project_scope)throw new Error('Project changed.')
  return data
}

async function discardTrainerPreparation(cap: TrainerAuthority, receipt: TrainerSubmission) {
  const {data}=await http.post<TrainerSubmission>(`/trainer/submissions/${receipt.submission_id}/discard`,{
    project_scope:cap.project_scope,expected_revision:receipt.revision,expected_updated_at:receipt.updated_at,
    expected_status:receipt.status,
  },{headers:{'X-Trainer-Control':cap.control_token}})
  if(data.scope_id!==cap.project_scope||data.submission_id!==receipt.submission_id||
    data.run_id!==null||data.status!=='cancelled')throw new Error('Discard could not be verified.')
  return data
}

async function acknowledgeTrainerSubmission(cap: TrainerAuthority, receipt: TrainerSubmission) {
  const { data } = await http.post<TrainerSubmission>(`/trainer/submissions/${receipt.submission_id}/abandon`, {
    project_scope: cap.project_scope, expected_revision: receipt.revision,
    expected_run_revision: receipt.run_revision,
  }, { headers: { 'X-Trainer-Control': cap.control_token } });
  return data;
}

async function retryTrainerRun(cap: TrainerAuthority, run: TrainerRun, submissionId: string) {
  return sendTrainerOperation(cap, reserveTrainerOperation(cap.project_scope, 'retry', {
    source_run_id: run.run_id, expected_revision: run.revision,
    submission_id: submissionId,
  }));
}

async function getTrainerSavedConfiguration(cap: TrainerAuthority, id: string, signal?: AbortSignal) {
  const { data } = await http.get<{ project_scope: string; submission_id: string; intent: TrainerSavedIntent }>(
    `/trainer/submissions/${id}/configuration`, lakeConfig(cap, signal));
  if (data.project_scope !== cap.project_scope || data.submission_id !== id ||
      data.intent?.project_scope !== cap.project_scope || data.intent?.submission_id !== id ||
      data.intent?.prepare_only !== true) throw new Error('Saved configuration identity mismatch.');
  return data.intent;
}

async function retryTrainerPreparation(cap: TrainerAuthority, receipt: TrainerSubmission) {
  if (!canRetryTrainerPreparation(receipt) || receipt.scope_id !== cap.project_scope)
    throw new Error('Preparation retry is unavailable.');
  const { data } = await http.post<TrainerSubmission>(
    `/trainer/submissions/${receipt.submission_id}/retry-preparation`,
    { project_scope: cap.project_scope, expected_revision: receipt.revision },
    { headers: { 'X-Trainer-Control': cap.control_token } });
  if (data.scope_id !== cap.project_scope || data.kind !== 'training' || data.prepare_only !== true ||
      data.preparation_retry_of !== receipt.submission_id || data.submission_id === receipt.submission_id ||
      !/^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/.test(data.submission_id))
    throw new Error('Preparation retry identity mismatch.');
  return data;
}

async function continueTrainerPreparation(cap: TrainerAuthority, receipt: TrainerSubmission, launch: boolean) {
  const action = launch ? 'launch-prepared' : 'resume-preparation'
  const { data } = await http.post<TrainerSubmission>(`/trainer/submissions/${receipt.submission_id}/${action}`, {
    project_scope: cap.project_scope, expected_revision: receipt.revision,
  }, { headers: { 'X-Trainer-Control': cap.control_token } })
  return data
}

function confirmTrainerOperation(operation: PendingTrainerOperation, receipt: TrainerSubmission) {
  const prepared=operation.intent.preparation as TrainerSavedIntent|undefined
  if (receipt.scope_id !== operation.scope || receipt.kind !== operation.kind ||
      operation.kind==='evaluation' && (receipt.evaluation_intake_id??null)!==(prepared?.tensor_parent?.version_id??null) ||
      receipt.submission_id !== operation.intent.submission_id ||
      operation.kind === 'retry' && receipt.retry_of !== operation.intent.source_run_id ||
      operation.kind === 'evaluation' && ((receipt.model_version_id ?? null) !== (operation.intent.model_version_id ?? null) ||
        receipt.evaluation_source_run_id!==undefined&&receipt.evaluation_source_run_id!==operation.intent.source_run_id ||
        receipt.evaluation_dataset!==undefined&&receipt.evaluation_dataset!==operation.intent.dataset ||
        receipt.evaluation_checkpoint_role!==undefined&&receipt.evaluation_checkpoint_role!==operation.intent.checkpoint_role)) {
    throw new Error('The response does not match the saved Trainer request.')
  }
  clearTrainerOperation(operation)
  return receipt
}

async function recoverTrainerOperation(cap: TrainerAuthority, operation: PendingTrainerOperation, submit = false): Promise<TrainerSubmission> {
  if (cap.project_scope !== operation.scope) throw new Error('Trainer project changed.')
  if (submit) return sendTrainerOperation(cap, operation)
  return confirmTrainerOperation(operation, await getTrainerSubmission(cap, operation.intent.submission_id))
}

async function sendTrainerOperation(cap: TrainerAuthority, operation: PendingTrainerOperation): Promise<TrainerSubmission> {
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

async function getTrainerCapabilities(reference?: string, signal?: AbortSignal) {
  const { data } = await http.get<TrainerCapabilities>('/trainer/capabilities', {
    signal, params: { checkpoint_reference: reference },
  });
  return data;
}

async function acquireTrainerCheckpoint(cap: TrainerAuthority, model: string, signal?: AbortSignal) {
  return (await http.post<{ project_scope: string; model: string; reference: string }>(
    '/trainer/checkpoints/acquire', null, { signal, timeout: 210_000,
      headers: { 'X-Trainer-Control': cap.control_token }, params: { project_scope: cap.project_scope, model } })).data
}

async function getTrainerApprovedImages(pageSize = 96, signal?: AbortSignal) {
  const { data } = await http.get<{ inventory_token: string; matched_count: number;
    items: { stable_image_id: string; normalized_rel_path: string; image_id?: number; annotation_count?: number | null }[] }>('/trainer/inventory', {
    signal, timeout: 120_000, params: { eligible: true, page_size: pageSize },
  });
  return data;
}

export interface TrainerCandidate {
  stable_image_id: string
  normalized_rel_path: string
  image_id?: number
  current_raw_identity?: string | null
  adopted_identity?: string | null
  approved_identity?: string | null
  state?: string
  eligible?: boolean
  reason_code?: string | null
  annotation_count?: number | null
  approval_state?: string | null
  annotation_mode?: 'empty' | 'nonempty' | 'unknown'
  readiness_cached?: boolean
  partition_role?: PartitionRole
}
export interface TrainerCandidateInventory {
  inventory_token?: string
  dataset_binding?: string
  scan_id?: string
  complete?: boolean
  matched_count: number
  items: TrainerCandidate[]
  summary?: Record<string, number>
}
export interface TrainerCandidateScan {
  scan_id: string
  dataset_binding: string
  state: 'running' | 'complete' | 'cancelled' | 'failed'
  processed: number
  total: number
  candidate_count: number
  reused: number
  workers?: number
  checked?: number
  phase?: 'serial' | 'parallel' | 'serial_fallback' | 'finalizing' | 'complete'
  items: TrainerCandidate[]
  next_after: number
  error: string | null
}
async function getTrainerDataCandidates(signal?: AbortSignal) {
  return (await http.get<TrainerCandidateInventory>('/trainer/training-candidates',
    { signal, timeout: 120_000 })).data
}
async function startTrainerCandidateScan(scope: string, force: boolean, signal?: AbortSignal) {
  return (await http.post<{ scan_id: string; dataset_binding: string }>('/trainer/training-candidates/scans',
    null, { signal, params: { project_scope: scope, force } })).data
}
async function readTrainerCandidateScan(scope: string, scanId: string, after: number, signal?: AbortSignal) {
  return (await http.get<TrainerCandidateScan>(`/trainer/training-candidates/scans/${scanId}`,
    { signal, params: { project_scope: scope, after } })).data
}
async function cancelTrainerCandidateScan(scope: string, scanId: string) {
  await http.delete(`/trainer/training-candidates/scans/${scanId}`, {
    params: { project_scope: scope }, timeout: 5000,
  })
}
async function prepareSelectedTrainerSnapshot(scope: string, binding: string, rows: TrainerCandidate[], timeout?: number, heldOut=false) {
  const members = rows.map(row => {
    if (!row.current_raw_identity || !row.eligible || !['approved_for_training', 'confirmed_empty'].includes(row.approval_state ?? ''))
      throw new Error('Selected annotation readiness is incomplete.')
    return { stable_image_id: row.stable_image_id, current_raw_identity: row.current_raw_identity, approval_state: row.approval_state }
  })
  if(heldOut){
    const {data,headers}=await http.post<{snapshot_id:string;materialized:boolean;verified:boolean;summary:{member_count:number}}>('/trainer/held-out-snapshots',
      {project_scope:scope,dataset_binding:binding,members},{timeout:timeout??180_000})
    if(headers['x-crack-to-label-project-scope']!==scope||! /^[0-9a-f]{64}$/.test(data.snapshot_id)||
      data.materialized!==true||data.verified!==true||data.summary?.member_count!==members.length)
      throw new Error('Frozen test snapshot identity or population mismatch.')
    return data.snapshot_id
  }
  const { data: spec } = await http.post('/trainer/selected-snapshot-specifications', {
    project_scope: scope, dataset_binding: binding, members,
  }, { timeout: timeout ?? 120_000 })
  const { data } = await http.post<{ snapshot_id: string }>('/trainer/snapshots', { spec },
    { params: { project_scope: scope, dataset_binding: binding }, timeout: timeout ?? 180_000 })
  return data.snapshot_id
}

async function revokeTrainerOutput(scope: string, image: number, identity: string) {
  return (await http.delete<TrainerCandidate>(`/trainer/images/${image}/approval`, {
    params: { project_scope: scope }, data: { expected_raw_identity: identity }, timeout: 120_000,
  })).data
}

async function getTrainerApprovalCandidates(page = 1, signal?: AbortSignal) {
  const { data } = await http.get<{ matched_count: number; total_pages: number; items: {
    image_id: number; stable_image_id: string; normalized_rel_path: string; reason_code?: string;
    current_raw_identity: string | null; state: string; annotation_mode: 'empty' | 'nonempty' | 'unknown';
    annotation_count?: number | null }[] }>(
    '/trainer/inventory', { signal, timeout: 120_000, params: { eligible: false, page_size: 50, page } });
  return data;
}

async function adoptTrainerOutput(scope: string, image: number, identity: string) {
  return (await http.post<TrainerCandidate>(`/trainer/images/${image}/adoption`, { expected_raw_identity: identity },
    { params: { project_scope: scope }, timeout: 120_000 })).data;
}

async function approveTrainerOutput(scope: string, image: number, identity: string, empty: boolean) {
  return (await http.put<TrainerCandidate>(`/trainer/images/${image}/approval`, {
    expected_raw_identity: identity, state: empty ? 'confirmed_empty' : 'approved_for_training',
  }, { params: { project_scope: scope }, timeout: 120_000 })).data;
}

async function approveReviewedTrainerOutput(scope: string, binding: string, rows: TrainerCandidate[], purpose?: 'held_out_evaluation') {
  const members = rows.map(row => {
    if (!row.current_raw_identity || !['empty', 'nonempty'].includes(row.annotation_mode ?? ''))
      throw new Error('Review approval requires the current annotation identity.')
    return { stable_image_id: row.stable_image_id, expected_raw_identity: row.current_raw_identity,
      state: row.annotation_mode === 'empty' ? 'confirmed_empty' : 'approved_for_training' }
  })
  return (await http.post<{ items: TrainerCandidate[]; failed: { stable_image_id: string; code: string; message: string }[] }>(
    '/trainer/reviewed-approvals', { project_scope: scope, dataset_binding: binding, members, ...(purpose ? { purpose } : {}) },
    { timeout: 180_000 })).data
}

export interface HeldOutCandidates {
  dataset_binding: string
  total_test_images: number
  items: TrainerCandidate[]
}
async function getHeldOutCandidates(scope: string, signal?: AbortSignal) {
  return (await http.get<HeldOutCandidates>('/trainer/held-out-candidates', {
    params: { project_scope: scope }, signal, timeout: 180_000,
  })).data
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

async function getTrainerSubmission(capabilities: TrainerAuthority, id: string, cancel = false, signal?: AbortSignal) {
  const { data } = await http.request<TrainerSubmission>({
    method: cancel ? 'POST' : 'GET', url: `/trainer/submissions/${id}${cancel ? '/cancel' : ''}`, signal,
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
export interface TrainerClassValidationRow {class_id:number;label:string;instances:number;box:TrainerScores|null;mask:TrainerScores|null}
export type TrainerClassValidation = {schema_version:1;checkpoints:Record<'best'|'last',{epoch:number;images:number;classes:TrainerClassValidationRow[]}|null>}
  | {schema_version:1;status:'capacity_exceeded'};

export interface TrainerShapeProfile {
  schema_version: 1
  boundary_tolerance_pixels: number
  cldice_labels: string[]
}
export type TrainerShapeMetric = 'cldice' | 'boundary_fscore' | 'boundary_fscore_sensitivity' | 'assd_pixels' | 'hd95_pixels'
export interface TrainerShapeObservation {
  value: number | null
  status: string
  normalized_value?: number | null
  skeleton_precision?: number
  skeleton_sensitivity?: number
  precision?: number
  recall?: number
}
export interface TrainerShapeSummary {
  mean: number | null
  median: number | null
  image_count: number
  defined_count: number
  mean_normalized?: number | null
  status_counts: Record<string, number>
}
export type TrainerShapeReduction = Record<TrainerShapeMetric, TrainerShapeSummary>

export interface TrainerEvaluationConfig {
  image_size: number;
  batch_size: number;
  confidence_ppm: number;
  pixel_confidence_ppm?: number;
  iou_ppm: number;
  max_detections: number;
  seed: number;
  precision: 'fp32';
  inference_profile?: 'square_letterbox_v1';
  shape_metrics?: TrainerShapeProfile;
}

type TrainerEvaluationIntent = (
  | { intake_id: string; source_run_id?: never; checkpoint_role?: never }
  | { intake_id?: never; source_run_id: string; checkpoint_role: 'best' | 'last' }
) & {
  checkpoint_sha256: string;
  dataset: 'training_validation' | 'independent_test';
  selection?: { snapshot_id: string; member_ids: string[] } | null;
  settings: TrainerEvaluationConfig;
}

interface TrainerResultBase {
  project_scope: string;
  workspace_state?: 'reclaimed' | 'interrupted';
  artifact_cleanup_state?: 'cleared' | 'interrupted';
  run_id: string;
  elapsed_seconds: number | null;
  output_sha256: string;
  verification: 'verified'|'recorded';
  artifacts: TrainerArtifact[];
  provenance: {
    plan_id: string;
    plan_digest?: string;
    snapshot_id: string;
    split_plan: { train_member_ids: string[]; validation_member_ids: string[] };
    model_identity: { model_family: string; model_scale: string; architecture_head: string };
    training_config: { epochs: number; batch_size: number; training_seed: number };
    execution_profile?: string;
    recipe_profile?: string;
    device?: string;
    publication_id?: string;
    manifest_sha256?: string;
    request_sha256?: string;
    initial_checkpoint?: { byte_count: number; sha256: string };
    platform?: string;
    framework_version?: string | null;
    torch_version?: string | null;
    software?: Record<string, string | null> | null;
    initialization?: { kind:'imported_safetensors'; version_id:string; checkpoint_sha256:string } | { kind: 'registered_parent'; version_id: string; role: 'best' | 'last' } | TrainerContinuationIdentity;
    parent_checkpoint?: { first_step?: {optimizer:string; frozen:number; groups:{parameters:number;lr:string;weight_decay:string}[]}; parameters_verified: number; parameters_changed: number };
    cpu_policy?: { max_logical_cpus: number; framework_threads: number };
    research_settings?: { image_size: number; optimizer: string; learning_rate_ppm: number; horizontal_flip_ppm: number };
  };
}

export type TrainerResults = TrainerResultBase & (
  {kind: 'historical_training'; epochs?: TrainerMetricRow[]; final?: TrainerMetricRow} |
  {kind: 'training'; epochs: TrainerMetricRow[]; final: TrainerMetricRow; best: TrainerMetricRow | null;
   resume_state?:TrainerResumeState; continuation?:TrainerContinuationEvidence;
   class_validation?:TrainerClassValidation;
   training_duration_ms?: number | null; optimizer_steps?: number | null;
   effective_training_settings?: Record<string, string> | null;
   selection?: { framework: string; framework_version: string; fitness: string[]; ties: string };
   checkpoints: Record<'best' | 'last', (TrainerArtifact & {epoch: number | null}) | null>} |
  {kind: 'evaluation'; evaluation: TrainerEvaluationIntent;
   population?: {labels: string[]; source_counts: number[]; evaluated_counts: number[]; digest: string; member_ids?: string[]};
   pixel_metrics?: {classes: TrainerPixelClass[]; shape_profile?: TrainerShapeProfile} | null;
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
  shape_metrics?: {all_images: TrainerShapeReduction; foreground_positive: TrainerShapeReduction; background_only: TrainerShapeReduction};
  per_image: {member_id: string; shape: number[]; truth: number; predicted: number; intersection: number;
    union: number; iou: number; dice: number; precision: number | null; recall: number | null;
    shape_metrics?: Record<TrainerShapeMetric, TrainerShapeObservation>; shape_preview?: {width: number; height: number; bits: string}}[];
}

export interface TrainerComparison {
  classification: 'strict' | 'environment_differences' | 'incompatible';
  differences: string[];
  comparison_kind?: 'adaptation';
  independence?: 'unknown';
  retention?: 'unknown';
  eligible?: false;
  other: TrainerResults;
}

async function getTrainerComparison(projectScope: string, runId: string, otherId: string, signal: AbortSignal) {
  const { data } = await http.get<TrainerComparison>(`/trainer/runs/${runId}/comparison`,
    { params: { project_scope: projectScope, other_run_id: otherId }, signal });
  return data;
}

export interface TrainerTestComparisonRow {
  dataset?: 'training_validation' | 'independent_test'
  evaluation_run_id: string
  verification?: 'verified'|'recorded'
  source_run_id: string
  source_output_sha256?: string
  created_at: string
  checkpoint_role: 'best' | 'last'
  checkpoint_sha256: string
  snapshot_id: string
  population_digest: string
  comparison_group: string
  task: string
  model: { model_family: string; model_scale: string; architecture_head: string }
  device: string | null
  platform: string | null
  execution_profile: string | null
  settings: TrainerEvaluationConfig
  images: number
  labels: string[]
  box: TrainerScores | null
  mask: TrainerScores | null
  validation: {box: number | null; mask: number | null} | null
  /** Retained instance scores on source-scoped linked evaluations only. */
  instance_classes?: TrainerClassValidationRow[]
  classes: {class_id: number; label: string; foreground_positive: TrainerPixelMacro;
    global_iou: number; global_dice: number; shape: TrainerShapeReduction | null}[]
}
export interface TrainerLibraryCheckpoint extends TrainerArtifact {
  role: 'best' | 'last' | 'checkpoint'
  epoch: number | null
  validation: {box: TrainerScores | null; mask: TrainerScores | null} | null
}
export interface TrainerLibraryRun {
  run_id: string
  output_sha256: string
  experiment_name?: string
  model: TrainerTestComparisonRow['model']
  task: string
  finished_at: string
  completed_epochs: number
  total_epochs: number
  result_kind: 'training' | 'historical_training' | 'unavailable' | 'pending'
  verification?: 'verified' | 'recorded'
  workspace_state?: 'reclaimed' | 'interrupted'
  artifact_cleanup_state?: 'cleared' | 'interrupted'
  checkpoints: TrainerLibraryCheckpoint[]
  resume_state?:TrainerResumeState
  continuation?:TrainerContinuationEvidence
}
export interface TrainerLibraryPage {
  project_scope: string
  items: TrainerLibraryRun[]
  test_results: TrainerTestComparisonRow[]
  validation_results?: TrainerTestComparisonRow[]
  unavailable_tests: {evaluation_run_id: string; code: string}[]
  pending_summaries?: number
  evaluation_pending?: boolean
  next_after_run_id: string | null
}

async function getTrainerModelLibrary(scope: string, cursor: string | null, signal?: AbortSignal,
  authority?:TrainerContext,backfill=false) {
  const summary=authority?.history_version===1
  const {data} = await http.get<TrainerLibraryPage>('/trainer/model-library', {
    params: {project_scope: scope, after_run_id: cursor, limit: 8,...(summary?{summary:true,backfill}:{})},
    ...(summary?{headers:{'X-Trainer-Control':authority.control_token}}:{}),signal,timeout:180_000,
  })
  if(data.project_scope !== scope) throw new Error('Project changed.')
  return data
}

async function getTrainerTestComparisons(scope: string, cursor: string | null, signal?: AbortSignal) {
  return (await http.get<{project_scope: string; items: TrainerTestComparisonRow[];
    unavailable: {evaluation_run_id: string; code: string}[]; next_after_run_id: string | null}>('/trainer/test-evaluations', {
    params: {project_scope: scope, after_run_id: cursor, limit: 25}, signal, timeout: 180_000,
  })).data
}

export interface TrainerLinkedTests {
  project_scope:string
  items:TrainerTestComparisonRow[]
  validation_items?:TrainerTestComparisonRow[]
  unavailable:{evaluation_run_id:string;code:string}[]
  next_after_run_id:string|null
  pending_summaries:number
  evaluation_pending:boolean
}

async function getTrainerLinkedTests(cap:TrainerContext,sourceRunId:string,cursor:string|null,backfill:boolean,signal:AbortSignal){
  const {data}=await http.get<TrainerLinkedTests>('/trainer/test-evaluations',{
    ...lakeConfig(cap,signal),params:{project_scope:cap.project_scope,source_run_id:sourceRunId,
      after_run_id:cursor,limit:8,backfill,include_validation:true},timeout:180_000})
  if(data.project_scope!==cap.project_scope)throw new Error('Project changed.')
  return data
}

export type TrainerEvaluationActivity = {submission_id:string} & (
  | {intake_id:string; source_run_id?:never; checkpoint_role?:never; dataset:'training_validation'|'independent_test'}
  | {intake_id?:never; source_run_id:string; checkpoint_role:'best'|'last'; dataset:'training_validation'|'independent_test'}
)
async function getTrainerEvaluationStatus(cap:TrainerContext,sourceRunId:string|undefined,signal:AbortSignal){
  const {data}=await http.get<{project_scope:string;evaluation_pending:boolean;evaluation:TrainerEvaluationActivity|null}>('/trainer/evaluation-status',{
    ...lakeConfig(cap,signal),params:{project_scope:cap.project_scope,source_run_id:sourceRunId},timeout:10000})
  if(data.project_scope!==cap.project_scope||typeof data.evaluation_pending!=='boolean'||
    (data.evaluation_pending!==!!data.evaluation)||(sourceRunId&&data.evaluation&&data.evaluation.source_run_id!==sourceRunId))
    throw new Error('Evaluation status identity mismatch.')
  return data
}

export interface EvaluationGeometryIssue { image:string|null;code:string;detail?:string }
async function getEvaluationGeometry(cap:TrainerAuthority,sourceRunId:string,snapshotId:string,signal?:AbortSignal){
  const {data}=await http.get<{project_scope:string;source_run_id:string;snapshot_id:string;images:number;issues:EvaluationGeometryIssue[]}>('/trainer/evaluation-geometry',{
    ...lakeConfig(cap,signal),params:{project_scope:cap.project_scope,source_run_id:sourceRunId,snapshot_id:snapshotId},timeout:180000})
  if(data.project_scope!==cap.project_scope||data.source_run_id!==sourceRunId||data.snapshot_id!==snapshotId||
      !Number.isInteger(data.images)||data.images<1||data.images>95||!Array.isArray(data.issues)||data.issues.length>data.images||data.issues.some(issue=>
        !issue||typeof issue.image!=='string'||typeof issue.code!=='string'||issue.image.length>4096||issue.code.length>128||
        (issue.detail!==undefined&&(typeof issue.detail!=='string'||issue.detail.length>512))))
    throw new Error('Test geometry response identity mismatch.')
  return data
}

async function getTrainerComputeLabels(cap:TrainerAuthority,signal:AbortSignal){
  const {data}=await http.get<{project_scope:string;devices:{id:string;label:string}[]}>('/trainer/compute-labels',lakeConfig(cap,signal))
  if(data.project_scope!==cap.project_scope||!Array.isArray(data.devices))throw new Error('Project changed.')
  return data.devices
}

export interface TrainerResultView {
  project_scope:string
  run:TrainerRun
  result:TrainerResults|null
  verification:'pending'|'recorded'|'verified'
  metadata:{experiment_name?:string;experiment_description?:string}|null
}
export function matchesEvaluationSource(run:TrainerRun, result:TrainerResults) {
  if(result.kind!=='evaluation') return !run.evaluation_source_run_id && !run.evaluation_intake_id
  const source=result.evaluation
  return source.intake_id
    ? source.intake_id===run.evaluation_intake_id && !run.evaluation_source_run_id && !source.source_run_id && !source.checkpoint_role
    : Boolean(source.source_run_id && source.source_run_id===run.evaluation_source_run_id && !run.evaluation_intake_id)
}

async function getTrainerResultView(cap:TrainerAuthority,runId:string,full:boolean,signal:AbortSignal){
  const {data}=await http.get<TrainerResultView>(`/trainer/runs/${runId}/result-view`,{
    ...lakeConfig(cap,signal),params:{project_scope:cap.project_scope,full},timeout:180_000})
  if(data.project_scope!==cap.project_scope||data.run.run_id!==runId||data.run.state!=='SUCCEEDED'||
    (full&&(data.verification!=='verified'||!data.result))||
    (data.result&&(data.result.project_scope!==cap.project_scope||data.result.run_id!==runId||
      data.run.result?.kind!=='ultralytics_train_v1'||data.result.output_sha256!==data.run.result.output_sha256||data.result.verification!==data.verification||
      !matchesEvaluationSource(data.run,data.result))))
    throw new Error('Result identity mismatch.')
  return data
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

async function submitTrainerEvaluation(capabilities: TrainerCapabilities, values: object, onReserved?:(id:string)=>void) {
  const operation=reserveTrainerOperation(capabilities.project_scope, 'evaluation', values)
  onReserved?.(operation.intent.submission_id)
  return sendTrainerOperation(capabilities,operation)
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
  source_output_sha256?: string | null;
  task: string;
  family: string;
  scale: string;
  compatibility_error: string | null;
  evaluation_count: number;
  epoch?: number | null;
  recorded_validation?: {box: TrainerScores | null; mask: TrainerScores | null} | null;
}

export interface AnnotationModel extends LakeVersion {
  supported_devices: string[];
  source_scope: string;
  source_label: string;
  revision: number;
  classes: string[];
  baseline: boolean;
  backend: string;
  verification: 'verified' | 'artifact_invalid' | 'verify_on_load';
  evaluations: { id: string; dataset: string; images: number; scores: Record<string, number | null> }[];
}

export type TensorCatalogEntry = Pick<AnnotationModel,'id'|'name'|'sha256'|'source_scope'|'source_label'|'revision'>
export interface AnnotationCatalog {
  weights?: TensorCatalogEntry[];
  destination_scope: string;
  dataset_generation: number;
  devices: ('cpu' | 'cuda')[];
  versions: AnnotationModel[];
  issues: { source_scope: string | null; code: string }[];
  truncated: boolean;
}

export interface LakeRule {
  metric: string;
  direction: 'maximize' | 'minimize';
  minimum: number;
  required: boolean;
}

export interface LakeAssessment {
  prospective?: {technical:{classification:string};independence:string;conflicts:string[];missing:string[];lineages:string[][]};
  id: string;
  candidate: string;
  evaluation_id: string;
  eligible: boolean;
  comparability: { classification: string; differences: string[] };
  outcomes: { rule: LakeRule; baseline: number | null; candidate: number | null;
    improvement: number | null; outcome: string }[];
}

export interface LakeImportedAssessment {
  id: string;
  revision: number;
  baseline: { kind: 'intake'; version_id: string; evaluation_id: string };
  candidate: { kind: 'registered'; version_id: string; evaluation_id: string };
  policy_id: string | null;
  comparability: LakeAssessment['comparability'];
  outcomes: LakeAssessment['outcomes'];
  conflicts: string[];
  missing: string[];
  local_exclusions: 'conflict' | 'verified_direct_parent' | 'unknown';
  independence: string;
  retention: string;
  eligible: boolean;
  adopted: boolean;
  activated: boolean;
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

export type StoredWeights = {
  tensor_training?: boolean
  resource?:string|null; graph_candidate?:boolean
  id:string; name:string; bytes:number; sha256:string; kind:'imported'|'transfer'|'tensor_transfer'|'object_import'|'graph_imported'|'converted_tensor'
  source_scope:string|null; source_version:string|null; ancestry:string[]
}

export interface LakeOperationalCampaign {
  id:string; anchor:{id:string;sha256:string}; revision:number; role:'target_operational';
  criteria:{min_images:number;min_groups:number;min_instances_per_class:number;min_ap_ppm:number};
  settings:TrainerEvaluationConfig; policy:{id:string;rules:LakeRule[]};
  partition_id:string; test_snapshot_id:string; preparation_id:string;
  status?:'active'|'adopted'|'closed'; closure?:{revision:number;at:string;reason:string}|null;
}

export interface OperationalPreconditions {
  revision:number; phase:string; can_declare:boolean; ready_preparation_id:string|null;
  run_count:number; receipt_count:number; reasons:string[];
}

export interface LakeOperationalAssessment {
  id:string; revision:number; campaign_id:string;
  baseline:{id:string;evaluation_id:string}; candidate:{id:string;evaluation_id:string};
  comparability:LakeAssessment['comparability']; outcomes:LakeAssessment['outcomes'];
  coverage:Record<string,unknown>; adequacy:string; eligible:boolean; independence:string; retention:string;
  conflicts?:string[]; upstream_membership?:string; statistical_adequacy?:string; evaluation_settings?:TrainerEvaluationConfig;
}

export interface LakeInventory {
  operational_campaigns?: LakeOperationalCampaign[];
  operational_selection?: {kind:'registered'|'intake';id:string;campaign_id:string;retention:'unknown';device:'cpu';evaluation_settings:TrainerEvaluationConfig}|null;
  intake?: StoredWeights[];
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
  source: { classes: string[]; plan: { split_plan: { train_member_ids?: string[]; validation_member_ids: string[] }; initialization?: { kind: string; version_id?: string } }; run_id: string; role: 'best' | 'last';
    epoch: number | null; execution_profile: string; output_sha256?:string; software: unknown; metrics: TrainerMetricRow | null };
  evaluations: Record<string, { result: Extract<TrainerResults, { kind: 'evaluation' }>;
    observations: Record<string, number | null>; contributors?: Record<string, number> }>;
  history: { revision: number; action: string; at: string; reason?: string }[];
}

function lakeConfig(capabilities: TrainerAuthority, signal?: AbortSignal) {
  return { headers: { 'X-Trainer-Control': capabilities.control_token }, signal,
    params: { project_scope: capabilities.project_scope }, timeout: 120_000 };
}

async function getAnnotationCatalog(signal: AbortSignal, includeWeights=false) {
  const authority = await getTrainerContext(signal, false);
  const { data } = await http.get<AnnotationCatalog>(includeWeights?'/model-lake/catalog?include_weights=true':'/model-lake/catalog', lakeConfig(authority, signal));
  if (data.destination_scope !== authority.project_scope) throw new Error('Project changed');
  return { authority, ...data };
}

async function stageWeights(authority: TrainerAuthority, revision: number, name: string, file: File,
  signal: AbortSignal, progress: (message:string)=>void, graphMetadata=true) {
  const config = lakeConfig(authority, signal)
  const data = await file.arrayBuffer()
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data))
  const sha256 = Array.from(digest, byte=>byte.toString(16).padStart(2,'0')).join('')
  signal.throwIfAborted()
  return (await http.post<StoredWeights>('/model-lake/weights', data, {
    ...config, headers: {...config.headers, 'Content-Type':'application/octet-stream'},
    params: {...config.params, revision, name, sha256, format:file.name.toLowerCase().endsWith('.pt')?'pt':graphMetadata?'graph':'safetensors'},
    onUploadProgress: ({loaded})=>progress(loaded===data.byteLength?'Verifying file…':
      'Uploading '+Math.floor(loaded*100/data.byteLength)+'%'),
  })).data
}

async function getModelLake(capabilities: TrainerAuthority, signal?: AbortSignal) {
  return (await http.get<LakeInventory>('/model-lake', lakeConfig(capabilities, signal))).data;
}

export interface LoopEvidence {
  snapshot_id: string
  baseline_evaluation_id: string
  candidate_evaluation_id: string
}

export interface LoopCycle {
  id: string
  started_at: string
  baseline_id: string
  scopes: string[]
  target: number
  intent?: {sources: {scope: string; partition_id: string}[]; replay_count: number | null; replay_seed: number}
  preparation?: {snapshot_id: string; eligible_images: number}
  decision?: {decision: 'adopt' | 'retain' | 'reject' | 'end'; candidate_id: string | null; reason: string}
  rollback?: {at: string; reason: string}
}

export interface LoopOverview {
  scope: string
  revision: number
  active: string | null
  current: string | null
  policy: LakeInventory['policy']
  runtime: LakeInventory['runtime']
  cycles: LoopCycle[]
  datasets: {scope: string; name: string; path: string; unavailable?: boolean;
    partitions: {id: string; counts: Record<string, number>}[];
    feedback?: {eligible: number; excluded: number; unresolved: number; unavailable: number;
      outcomes: Record<string, number>} | null}[]
  attempts: {submission_id?: string; run_id?: string; kind: string; state: string; name?: string;
    error?: string; progress?: {completed: number; total: number} | null}[]
  composition: Pick<CompositionReceipt, 'contributions' | 'replay'> | null
  metric_labels?: Record<string, string>
  collections: {cycle_id: string; scope: string; name: string; path: string;
    baseline_id: string; baseline_name: string; feedback: {eligible: number; unresolved: number; excluded: number} | null}[]
  candidates: {id: string; status: string; comparisons: {
    scope: string; snapshot_id: string; baseline_count: number; candidate_count: number;
    images: number | null;
    settings: TrainerEvaluationConfig | null;
    pair: (Omit<LoopEvidence, 'snapshot_id'> & {eligible: boolean;
      comparison: {classification: string; differences: string[]};
      rules: {rule: {metric: string}; baseline: number | null; candidate: number | null;
        outcome: string}[]}) | null}[]}[]
}

async function getHumanLoop(authority: TrainerAuthority, signal: AbortSignal, cycleId?: string, scan = false) {
  const config = lakeConfig(authority, signal)
  return (await http.get<LoopOverview>('/model-lake/human-loop', {
    ...config, params: { ...config.params, cycle_id: cycleId, scan },
  })).data
}

async function getOperationalPreconditions(capabilities: TrainerAuthority, signal?: AbortSignal) {
  return (await http.get<OperationalPreconditions>('/model-lake/operational/preconditions',lakeConfig(capabilities,signal))).data;
}

async function getModelLakeDetails(capabilities: TrainerAuthority, id: string, signal?: AbortSignal) {
  return (await http.get<LakeDetails>(`/model-lake/versions/${id}`, lakeConfig(capabilities, signal))).data;
}

async function getIntakeEvidence(authority: TrainerAuthority, id: string, signal?: AbortSignal) {
  return (await http.get<{ evaluations: LakeDetails['evaluations'] }>(
    `/model-lake/weights/${id}/evidence`, lakeConfig(authority, signal))).data.evaluations;
}

async function updateModelLake<T = unknown>(capabilities: TrainerAuthority, path: string, values: object, signal?: AbortSignal) {
  return (await http.post<T>(`/model-lake${path}`, values, lakeConfig(capabilities, signal))).data;
}

export const SUBMISSION_BUSY_MESSAGE = 'A Trainer operation holds the project lock. Try again after it completes.';

export function modelLakeError(error: unknown) {
  const err = error as { response?: { data?: { detail?: { code?: string; message?: string } } } };
  const code = err.response?.data?.detail?.code;
  const messages: Record<string, string> = {
    human_loop_conflict: 'This cycle or operational selection changed. Refresh before continuing.',
    human_loop_policy_required: 'Save a comparison policy in Model Lake before starting a cycle.',
    human_loop_unverified: 'The cycle data could not be verified.',
    human_loop_evidence_required: 'The candidate needs matching, passing held-out evidence.',
    human_loop_candidate_requires_adoption: 'This adaptation candidate needs an explicit adoption decision before it can become a baseline.',
    human_loop_dataset_unavailable: 'A selected dataset is unavailable.',
    human_loop_feedback_unavailable: 'Feedback could not be verified. Review the dataset before preparing.',
    human_loop_scan_busy: 'A feedback scan is already running. Refresh when it finishes.',
    human_loop_data_conflict: err.response?.data?.detail?.message ?? 'Review the selected partition evidence.',
    version_rejected: 'Rejected models cannot be loaded.',
    project_changed: 'The dataset changed. Refresh My Models before loading.',
    annotation_framework_unsupported: 'This installation does not match the checkpoint framework.',
    stale_revision: 'The registry changed. Review the current selection before retrying.',
    unregister_ineligible: 'Only an unused candidate can be unregistered. Baselines, active or historical selections, rejected models and parents of registered models are protected.',
    unregister_dependency: 'Another training or evaluation depends on this model. Unregistration is blocked.',
    unregister_dependency_unknown: 'Model dependencies could not be verified. Unregistration is blocked.',
    unregister_loaded: 'Unload this model in Annotator and finish any pending load in all open sessions before continuing.',
    training_source_unverified: 'The original training checkpoint or its immutable provenance could not be verified.',
    stale_assessment: 'Run a new assessment before promoting this version.',
    registry_invalid: 'The Model Lake registry failed validation.',
    evaluation_evidence_invalid: 'The retained evaluation failed scientific verification.',
    unsupported_weights_format: 'Unsupported tensor layout. Use a YOLO state dictionary in SafeTensors format.',
    upload_timeout: 'Upload timed out. Check the library before retrying.',
    registry_capacity: 'The registry has reached its metadata or revision limit.',
    promotion_capacity: 'The registry has insufficient capacity for both assessment and promotion.',
    evidence_capacity: 'This version has reached its attached evaluation limit.',
    annotation_insufficient_memory: 'Available memory is below the admission threshold.',
    annotation_load_busy: 'Another annotation model is loading.',
    artifact_invalid: 'The registered checkpoint is missing or corrupted.',
    artifact_capacity: 'This checkpoint would exceed the project storage limit.',
    evaluation_checkpoint_mismatch: 'The evaluation is bound to a different checkpoint.',
    annotation_checkpoint_incompatible: 'The checkpoint does not match the registered model or classes.',
    annotation_device_unsupported: 'This model cannot use the selected device. Choose Auto or a supported device.',
    annotation_device_mismatch: 'The runner changed devices. The requested device could not be confirmed.',
    annotation_device_unavailable: 'The selected inference device is unavailable.',
    operational_device_mismatch: 'The operational selection must use its reserved CPU FP32 settings.',
    campaign_inference_profile_required: 'Operational adoption requires a prospectively reserved fixed-square inference profile. Earlier experimental campaigns without it cannot authorize adoption.',
    campaign_population_mismatch: 'This evaluation does not match what the active operational campaign reserved. If the campaign can no longer succeed, close it under Operational adoption and rollback to resume ordinary evaluations.',
    campaign_chronology_unverified: 'An operational campaign is active and its original evaluation must finish before this training starts.',
    campaign_closed: 'This operational campaign is closed. It cannot be assessed, adopted or reopened.',
    campaign_closure_ineligible: 'Only an active campaign that has not been adopted can be closed.',
    submission_busy: SUBMISSION_BUSY_MESSAGE,
    campaign_operation_pending: 'Finish or cancel the pending evaluation or training before closing the campaign.',
    campaign_history_unverified: 'The first-cycle run history does not match the reservation. Extra or out-of-order submissions cannot be used for adoption.',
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

function affectsTrainerDisplay(config?:{method?:string;url?:string}){
  if(!config?.method||['get','head','options'].includes(config.method.toLowerCase()))return false
  const url=config.url??''
  return /^\/model-lake(?:\/|$)/.test(url)||
    /^\/trainer\/(?:submissions|evaluations|runs|history-archive|history-deletion\/confirm|artifact-cleanup\/confirm|storage)(?:\/|$)/.test(url)
}
http.interceptors.request.use(config=>{
  if(affectsTrainerDisplay(config))forgetTrainerCache()
  return config
})
http.interceptors.response.use(
  (res) => {if(affectsTrainerDisplay(res.config))forgetTrainerCache();return res},
  (err) => {
    if(affectsTrainerDisplay(err?.config))forgetTrainerCache()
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

function getTrainerThumbnailUrl(id: number, scope: string, stableId: string, scanId?: string): string {
  const params = new URLSearchParams({ project_scope: scope, stable_image_id: stableId })
  if (scanId) params.set('v', scanId)
  return `${BASE_URL}/trainer/images/${id}/thumbnail?${params}`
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

async function getAnnotationFeedback(id: number): Promise<{ revision: string | null }> {
  const { data } = await http.get<{ revision: string | null }>(`/images/${id}/annotation-feedback`);
  return data;
}

async function saveAnnotations(
  id: number,
  annotationData: AnnotationData,
  exportFormats?: string[],
  saveSeverityAnnotations?: boolean,
  reviewToken?: string,
  feedback?: FeedbackSave,
  automaticFeedback?: AutomaticFeedbackSave,
): Promise<{ success: boolean; feedback_warning?: string; confirmed_ids?: string[] }> {
  const payload = {
    ...annotationData,
    export_formats: exportFormats && exportFormats.length > 0 ? exportFormats : [],
    save_severity_annotations: Boolean(saveSeverityAnnotations),
    feedback,
    automatic_feedback: automaticFeedback,
  };
  const { data } = await http.put<{ success: boolean; feedback_warning?: string; confirmed_ids?: string[] }>(`/images/${id}/annotations`, payload, {
    params: reviewToken ? { review_token: reviewToken } : undefined,
  });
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

async function getReviewPreview(image: ImageInfo, token: string, signal: AbortSignal) {
  const { data } = await http.get<{ detail: ImageDetail; annotations: AnnotationData }>(
    `/images/${image.id}/review-preview`, { params: { token }, signal },
  );
  const { detail } = data;
  if (detail.id !== image.id || detail.rel_path !== image.rel_path ||
      !Number.isSafeInteger(detail.width) || !Number.isSafeInteger(detail.height) ||
      detail.width <= 0 || detail.height <= 0) throw new Error('Review image changed');
  return data;
}

async function getReviewThumbnail(id: number, token: string, size: number, signal: AbortSignal) {
  const { data } = await http.get<Blob>(`/images/${id}/review-thumbnail`, {
    params: { token, size }, responseType: 'blob', signal,
  });
  return data;
}

async function getReviewIndex(signal?: AbortSignal, refresh = false): Promise<ReviewIndexResponse> {
  const { data } = await http.get<ReviewIndexResponse>('/annotations/review-index', { params: refresh ? { refresh: true } : undefined,
    signal,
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

async function getInferenceDevices(signal: AbortSignal) {
  return (await http.get<DeviceCapabilities>('/ai/devices', {signal})).data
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
  options?: { interactive?: boolean; detectContext?: DetectContext },
): Promise<PredictResponse> {
  const body = {
    image_id: imageId,
    prompt,
    interactive: options?.interactive,
    detect_context: options?.detectContext,
  };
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

async function syncExport(formats: string[], saveSeverityAnnotations = false, projectScope?: string): Promise<ExportSyncResponse> {
  const { data } = await http.post<ExportSyncResponse>('/export/sync', {
    formats,
    save_severity_annotations: Boolean(saveSeverityAnnotations),
    ...(projectScope ? { project_scope: projectScope } : {}),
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
  getTrainerContext,getTrainerHistory,getTrainerResultView,
  getTrainerLiveMonitor,
  getTrainerRuns,
  getTrainerRun,
  cancelTrainerRun,
  checkTrainerRunRecovery,
  getTrainerResumeOptions,getTrainerLineage,
  getAnnotationCatalog,
  stageWeights,
  getModelLake,
  getHumanLoop,
  getModelLakeDetails,
  getOperationalPreconditions,
  getIntakeEvidence,
  updateModelLake,
  getTrainerCapabilities,
  acquireTrainerCheckpoint,
  getTrainerApprovedImages,
  getTrainerDataCandidates,
  startTrainerCandidateScan,
  readTrainerCandidateScan,
  cancelTrainerCandidateScan,
  prepareSelectedTrainerSnapshot,
  revokeTrainerOutput,
  getTrainerApprovalCandidates,
  adoptTrainerOutput,
  approveTrainerOutput,
  approveReviewedTrainerOutput,
  prepareTrainerSnapshot,
  getHeldOutCandidates,
  submitTrainerRun,
  getTrainerSubmission,
  getTrainerSubmissions,
  getTrainerHistoryArchive, updateTrainerHistoryArchive, discardTrainerPreparation,
  previewTrainerHistoryDeletion, confirmTrainerHistoryDeletion,
  previewTrainerArtifactCleanup, confirmTrainerArtifactCleanup,
  acknowledgeTrainerSubmission,
  retryTrainerRun,
  continueTrainerPreparation, getTrainerSavedConfiguration, retryTrainerPreparation,
  getTrainerStorage,
  getTrainerPartitions, analyzeTrainerPartition, freezeTrainerPartition, getTrainerPartitionManifest, getTrainerPartitionPreview,
  getTrainerSnapshot,
  listAdaptationSources,
  composeAdaptation,
  previewTrainerReclamation,
  confirmTrainerReclamation,
  recoverTrainerOperation,
  getTrainerArtifacts,
  getTrainerResults,
  getTrainerTestComparisons,getTrainerLinkedTests,getTrainerEvaluationStatus,getEvaluationGeometry,getTrainerComputeLabels,
  getTrainerModelLibrary,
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
  getTrainerThumbnailUrl,
  getMaskUrl,
  getBoxUrl,
  deleteImage,

  // Annotations
  getAnnotations,
  saveAnnotations,
  getAnnotationFeedback,
  clearAnnotations,
  loadBoxesFromFiles,
  loadPolygonsFromFiles,
  generateBoxesFromMask,
  getReviewIndex,
  getReviewPreview,
  getReviewThumbnail,

  // AI
  getAICategories,
  getAIModels,
  getInferenceDevices,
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
