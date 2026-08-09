import axios from 'axios'
import type {
  MiiragDashboardResponse,
  MiiragJob,
  MiiragModelVersion,
  MiiragProjectConfigPatch,
  MiiragProjectConfigResponse,
} from '../types/miirag'

function resolveApiBase(): string {
  const injected = (globalThis as unknown as { window?: any })?.window?.ctl?.apiBase
  if (typeof injected === 'string' && injected.trim()) return injected.trim()
  const envBase = (import.meta as any)?.env?.VITE_API_BASE
  if (typeof envBase === 'string' && envBase.trim()) return envBase.trim()
  return '/api'
}

const http = axios.create({
  baseURL: resolveApiBase(),
  timeout: 30_000,
  headers: { 'Content-Type': 'application/json' },
})

export function miiragErrorMessage(error: unknown): string {
  const err = error as {
    friendlyMessage?: unknown
    message?: unknown
    response?: { data?: { detail?: unknown } }
  }
  if (typeof err?.friendlyMessage === 'string') return err.friendlyMessage
  const detail = err?.response?.data?.detail
  if (typeof detail === 'string') return detail
  if (detail && typeof detail === 'object') return JSON.stringify(detail)
  if (typeof err?.message === 'string') return err.message
  return 'Unknown MIIRAG error'
}

export async function getMiiragProjectConfig(): Promise<MiiragProjectConfigResponse> {
  const { data } = await http.get<MiiragProjectConfigResponse>('/miirag/project-config')
  return data
}

export async function updateMiiragProjectConfig(
  patch: MiiragProjectConfigPatch,
): Promise<MiiragProjectConfigResponse> {
  const { data } = await http.put<MiiragProjectConfigResponse>('/miirag/project-config', patch)
  return data
}

export async function getMiiragDashboard(): Promise<MiiragDashboardResponse> {
  const { data } = await http.get<MiiragDashboardResponse>('/miirag/dashboard')
  return data
}

export async function getMiiragJobs(): Promise<MiiragJob[]> {
  const { data } = await http.get<{ jobs: MiiragJob[] }>('/miirag/jobs')
  return data.jobs
}

export async function startMiiragPrepare(): Promise<MiiragJob> {
  const { data } = await http.post<MiiragJob>('/miirag/jobs/prepare', {
    verify_files: false,
    rebuild_yolo: false,
    replace_split: false,
  })
  return data
}

export async function startMiiragTrainV0(): Promise<MiiragJob> {
  const { data } = await http.post<MiiragJob>('/miirag/jobs/train-v0', {})
  return data
}

export async function startMiiragCreateCandidate(): Promise<MiiragJob> {
  const { data } = await http.post<MiiragJob>('/miirag/jobs/create-candidate', {})
  return data
}

export async function startMiiragEvaluateCandidate(candidateVersion?: string): Promise<MiiragJob> {
  const { data } = await http.post<MiiragJob>('/miirag/jobs/evaluate-candidate', {
    candidate_version: candidateVersion || null,
  })
  return data
}

export async function promoteMiiragCandidate(candidateVersion: string): Promise<MiiragModelVersion> {
  const { data } = await http.post<MiiragModelVersion>(
    `/miirag/models/${encodeURIComponent(candidateVersion)}/promote`,
    { reason: 'Promoted from MIIRAG experiment dashboard after persisted passing evaluation' },
  )
  return data
}

export async function rejectMiiragCandidate(candidateVersion: string): Promise<MiiragModelVersion> {
  const { data } = await http.post<MiiragModelVersion>(
    `/miirag/models/${encodeURIComponent(candidateVersion)}/reject`,
    { reason: 'Rejected from MIIRAG experiment dashboard after evaluation/manual review' },
  )
  return data
}

export async function rollbackMiiragModel(targetVersion: string): Promise<MiiragModelVersion> {
  const { data } = await http.post<MiiragModelVersion>(
    '/miirag/models/yolo-segmentation/rollback',
    {
      target_version: targetVersion,
      reason: 'Rollback requested from MIIRAG experiment dashboard',
    },
  )
  return data
}

export async function loadActiveMiiragModel(): Promise<Record<string, unknown>> {
  const { data } = await http.post<Record<string, unknown>>('/miirag/models/active/load', {
    model_family: 'yolo-segmentation',
  })
  return data
}

type AIRuntimeStatus = {
  loaded: boolean
  loading: boolean
  message?: string
  error_code?: string | null
  load_attempt_id?: string | null
}

type AIRuntimeConfig = {
  custom_path?: string | null
}

export type MiiragActiveRestoreResult = {
  active_version: string | null
  checkpoint_path: string | null
  restored: boolean
}

function normaliseCheckpointPath(value: string | null | undefined): string {
  const raw = String(value || '').trim().replace(/\\/g, '/').replace(/\/+/g, '/')
  if (/^[A-Za-z]:\//.test(raw)) return raw.toLowerCase()
  return raw
}

function sameCheckpointPath(a: string | null | undefined, b: string | null | undefined): boolean {
  const left = normaliseCheckpointPath(a)
  const right = normaliseCheckpointPath(b)
  return Boolean(left && right && left === right)
}

async function getAIRuntimeStatus(): Promise<AIRuntimeStatus> {
  const { data } = await http.get<AIRuntimeStatus>('/ai/status')
  return data
}

async function getAIRuntimeConfig(): Promise<AIRuntimeConfig | null> {
  const { data } = await http.get<{ config: AIRuntimeConfig | null }>('/ai/config')
  return data.config ?? null
}

/**
 * Make the persistent MIIRAG registry state and the process-local AI runner agree.
 *
 * A backend restart keeps the active registry entry on disk but clears the model
 * runner from memory. This helper restores that exact active checkpoint and waits
 * until the asynchronous AI loader has finished. It is safe to call repeatedly.
 */
export async function ensureActiveMiiragModelLoaded(
  timeoutMs = 5 * 60_000,
): Promise<MiiragActiveRestoreResult> {
  const dashboard = await getMiiragDashboard()
  const active = dashboard.active_model
  if (!dashboard.dataset_loaded || !active) {
    return { active_version: null, checkpoint_path: null, restored: false }
  }

  const checkpoint = active.checkpoint_path
  let [status, config] = await Promise.all([
    getAIRuntimeStatus(),
    getAIRuntimeConfig(),
  ])

  if (status.loaded && !status.loading && sameCheckpointPath(config?.custom_path, checkpoint)) {
    return {
      active_version: active.version_id,
      checkpoint_path: checkpoint,
      restored: false,
    }
  }

  // If the desired active checkpoint is not already the in-flight configuration,
  // start a fresh exact-active load. If it is already loading, simply wait for it.
  if (!(status.loading && sameCheckpointPath(config?.custom_path, checkpoint))) {
    await loadActiveMiiragModel()
  }

  const deadline = Date.now() + Math.max(5_000, timeoutMs)
  while (Date.now() < deadline) {
    await new Promise((resolve) => window.setTimeout(resolve, 400))
    status = await getAIRuntimeStatus()

    if (status.error_code && !status.loading) {
      throw new Error(status.message || `AI model load failed (${status.error_code}).`)
    }

    if (status.loaded && !status.loading) {
      config = await getAIRuntimeConfig()
      if (!sameCheckpointPath(config?.custom_path, checkpoint)) {
        throw new Error(
          'AI runtime finished loading a checkpoint that does not match the active MIIRAG model.',
        )
      }
      return {
        active_version: active.version_id,
        checkpoint_path: checkpoint,
        restored: true,
      }
    }
  }

  throw new Error(`Timed out while restoring active MIIRAG model '${active.version_id}'.`)
}
