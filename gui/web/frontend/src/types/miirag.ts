export type MiiragOutcome = 'accepted' | 'corrected' | 'redrawn' | 'rejected'

export interface MiiragHumanLoopConfig {
  enabled: boolean
  threshold: number
  eligible_outcomes: MiiragOutcome[]
  minimum_corrected: number
  manual_promotion: boolean
}

export interface MiiragCapabilities {
  human_loop_available: boolean
  supported_training_families: string[]
  adapters: Record<string, string>
  feedback_train_split_guard: boolean
  feedback_split_source_digest: string | null
}

export interface MiiragModelVersion {
  version_id: string
  model_family: string
  adapter_id: string
  checkpoint_path: string
  parent_version: string | null
  created_at: string
  status: 'candidate' | 'active' | 'superseded' | 'rejected' | string
  metrics: Record<string, number>
  metadata: Record<string, unknown>
}

export interface MiiragFeedbackStatus {
  model_version: string
  total_records: number
  available_records: number
  eligible_records: number
  corrected_records: number
  threshold: number
  minimum_corrected: number
  enabled: boolean
  ready: boolean
}

export interface MiiragTrainingConfig {
  epochs: number
  image_size: number
  batch_size: number
  device: string
  workers?: number
  seed?: number
}

export interface MiiragResolvedConfig {
  project?: {
    name?: string
    description?: string
  }
  dataset: {
    profile: string
    path: string
  }
  dataset_profile?: {
    id?: string
    display_name?: string
    task?: string
    class_names?: string[]
    notes?: string
    images?: Record<string, unknown>
    masks?: Record<string, unknown>
  } | null
  model: {
    family: string
    pretrained: string
  }
  baseline_split: {
    train_fraction: number
    validation_fraction: number
    test_fraction: number
    seed: number
  }
  baseline_training?: MiiragTrainingConfig
  human_loop: MiiragHumanLoopConfig
  adaptation: MiiragTrainingConfig
  promotion?: Record<string, unknown>
}

export interface MiiragProjectConfigResponse {
  resolved: MiiragResolvedConfig
  profiles: string[]
  local_config_path: string
  local_config_exists: boolean
}

export interface MiiragMetricEvaluation {
  rule: {
    metric: string
    direction: 'maximize' | 'minimize'
    minimum_improvement: number
    required: boolean
  }
  baseline_value: number | null
  candidate_value: number | null
  improvement: number | null
  passed: boolean
  reason: string
}

export interface MiiragEvaluationSummary {
  baseline_version: string
  candidate_version: string
  evaluated_at: string
  passed: boolean
  results: MiiragMetricEvaluation[]
  report_path: string
}

export interface MiiragHardwareDevice {
  value: string
  label: string
  kind: 'cpu' | 'cuda' | 'mps' | string
  memory_gb: number | null
}

export interface MiiragHardwareInfo {
  devices: MiiragHardwareDevice[]
  recommended_device: string
  device_defaults: Record<string, {
    image_size: number
    workers: number
  }>
  managed_fields: string[]
}

export interface MiiragModelFamilyOption {
  value: string
  label: string
  pretrained: string[]
}

export interface MiiragModelOptions {
  families: MiiragModelFamilyOption[]
}

export interface MiiragWorkflowState {
  dataset_bound: boolean
  prepared: boolean
  configured_path_matches_loaded: boolean
}

export interface MiiragDashboardResponse {
  dataset_loaded: boolean
  dataset_path: string | null
  project: MiiragProjectConfigResponse
  hardware: MiiragHardwareInfo
  model_options: MiiragModelOptions
  workflow: MiiragWorkflowState
  human_loop: MiiragHumanLoopConfig | null
  capabilities: MiiragCapabilities | null
  models: MiiragModelVersion[]
  history: Record<string, unknown>[]
  active_model: MiiragModelVersion | null
  feedback: MiiragFeedbackStatus | null
  evaluations: Record<string, MiiragEvaluationSummary>
}

export interface MiiragProjectConfigPatch {
  dataset_profile?: string
  dataset_path?: string
  enabled?: boolean
  threshold?: number
  minimum_corrected?: number
  eligible_outcomes?: MiiragOutcome[]
  manual_promotion?: boolean
  /** Legacy fields retained for backwards-compatible config parsing. Training UI belongs to Trainer. */
  device?: string
  epochs?: number
  image_size?: number
  batch_size?: number
  workers?: number
  adaptation_seed?: number
  model_family?: string
  pretrained?: string
  train_fraction?: number
  validation_fraction?: number
  test_fraction?: number
  split_seed?: number
  baseline_epochs?: number
  baseline_image_size?: number
  baseline_batch_size?: number
  baseline_device?: string
  baseline_workers?: number
  baseline_seed?: number
}

export type MiiragJobStatus = 'queued' | 'running' | 'succeeded' | 'failed'

export interface MiiragJob {
  job_id: string
  kind: string
  status: MiiragJobStatus
  message: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  result: Record<string, unknown> | null
  error: string | null
  progress_percent?: number | null
  progress_stage?: string | null
  progress_current?: number | null
  progress_total?: number | null
}

export interface MiiragTrainerRunSummary {
  run_id: string
  display_name: string
  snapshot_id: string
  status: string
  completed_at: string | null
  model_family_id: string
  model_size: string | null
  epochs: number | null
  image_size: number | null
  batch_size: number | null
  device: string | null
  best_metric: number | null
  checkpoint_state: string
  registered_version: string | null
}

export interface MiiragTrainerRunListResponse {
  runs: MiiragTrainerRunSummary[]
}

export interface MiiragAdaptationHandoff {
  schema_version: number
  handoff_id: string
  purpose: 'human-loop-adaptation'
  created_at: string
  source_dataset_path: string
  training_dataset_path: string
  parent_version: string
  parent_checkpoint_registry_id: string
  parent_checkpoint_sha256: string
  model_family_id: 'yolo11-segmentation'
  model_size: 'nano' | 'small' | 'medium'
  candidate_version: string
  batch_id: string
  train_count: number
  validation_count: number
  feedback_outcomes: Record<MiiragOutcome, number> | Record<string, number>
  experiment_snapshot: string
  feedback_split: string
  status: string
  trainer_run_id?: string
}

export interface MiiragFeedbackAnalyticsRecord {
  feedback_session_id: string
  image_id: string
  outcome: MiiragOutcome
  duration_seconds: number
  edit_count: number | null
  interaction_rounds: number | null
  eligible_for_supervised_batch: boolean
  completed_at: string
}

export interface MiiragFeedbackAnalytics {
  model_version: string
  total_records: number
  outcomes: Record<MiiragOutcome, number>
  rates: {
    acceptance_rate: number
    correction_rate: number
    redraw_rate: number
    rejection_rate: number
  }
  effort: {
    mean_duration_seconds: number | null
    median_duration_seconds: number | null
    mean_edit_count: number | null
    mean_interaction_rounds: number | null
    duration_samples: number
    edit_count_samples: number
    interaction_round_samples: number
  }
  signal_roles: Record<MiiragOutcome, string>
  recent: MiiragFeedbackAnalyticsRecord[]
}
