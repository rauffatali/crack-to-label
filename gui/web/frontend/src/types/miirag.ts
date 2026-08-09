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
  human_loop: MiiragHumanLoopConfig
  adaptation: {
    epochs: number
    image_size: number
    batch_size: number
    device: string
    workers?: number
    seed?: number
  }
  promotion?: Record<string, unknown>
}

export interface MiiragProjectConfigResponse {
  resolved: MiiragResolvedConfig
  profiles: string[]
  local_config_path: string
  local_config_exists: boolean
}

export interface MiiragDashboardResponse {
  dataset_loaded: boolean
  dataset_path: string | null
  project: MiiragProjectConfigResponse
  human_loop: MiiragHumanLoopConfig | null
  capabilities: MiiragCapabilities | null
  models: MiiragModelVersion[]
  history: Record<string, unknown>[]
  active_model: MiiragModelVersion | null
  feedback: MiiragFeedbackStatus | null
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
}
