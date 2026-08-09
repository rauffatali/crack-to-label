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
}
