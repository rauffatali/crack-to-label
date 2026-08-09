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
