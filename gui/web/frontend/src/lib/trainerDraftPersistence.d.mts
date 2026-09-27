import type { TrainingAnnotationSource, TrainingSplitPolicy } from '../types'

export interface TrainerDraftSnapshot {
  schemaVersion: 1
  datasetPath: string
  handoffId: string | null
  selectedBackendId: string
  selectedCategoryId: string
  selectedFamilyId: string | null
  annotationSource: TrainingAnnotationSource
  selectedCandidateIds: string[]
  parameters: Record<string, unknown>
  splitPolicy: TrainingSplitPolicy
  baseCheckpointId: string | null
  savedAt: string
}

export interface StorageLike {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
  removeItem(key: string): void
}

export function comparableTrainerDatasetPath(value: unknown): string
export function currentHumanLoopHandoffId(storage?: StorageLike): string | null
export function peekTrainerDraft(
  datasetPath: string,
  handoffId?: string | null,
  storage?: StorageLike,
): TrainerDraftSnapshot | null
export function loadTrainerDraft(
  datasetPath: string,
  handoffId?: string | null,
  storage?: StorageLike,
): TrainerDraftSnapshot | null
export function requestTrainerDraftRestore(storage?: StorageLike): boolean
export function clearTrainerDraftRestoreRequest(storage?: StorageLike): void
export function saveTrainerDraft(
  value: Omit<TrainerDraftSnapshot, 'schemaVersion' | 'savedAt'> & Partial<Pick<TrainerDraftSnapshot, 'schemaVersion' | 'savedAt'>>,
  storage?: StorageLike,
): boolean
export function clearTrainerDraft(storage?: StorageLike): void
export const TRAINER_DRAFT_STORAGE_KEY: string
export const TRAINER_DRAFT_RESTORE_REQUEST_KEY: string
