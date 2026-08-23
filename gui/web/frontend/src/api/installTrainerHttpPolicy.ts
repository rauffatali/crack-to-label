import axios, { type AxiosResponse } from 'axios'

import { requestTrainerResync } from '../lib/trainerSync'

const TRAINER_TIMEOUT_MS = 5 * 60_000
const SPLIT_PLANNING_TIMEOUT_MS = 30 * 60_000
const SNAPSHOT_FINALIZATION_TIMEOUT_MS = 30 * 60_000
const SNAPSHOT_MATERIALIZATION_TIMEOUT_MS = 2 * 60 * 60_000
const BACKEND_API_ACTIVITY_GRACE_MS = 30_000
const TRAINER_ACTIVITY_EVENT = 'trainer-activity'
const TRAINER_WORKFLOW_EVENT = 'trainer-workflow'
const BACKEND_API_SUCCESS_EVENT = 'backend-api-success'
const originalCreate = axios.create.bind(axios)

type TrainerActivityDetail = {
  id: string
  phase: 'start' | 'end'
  label: string
  mode?: 'blocking' | 'inline'
  startedAt?: string
}

type TrainerWorkflowDetail =
  | {
      type: 'specification-finalized'
      specificationId: string
      specificationDigest: string
    }
  | {
      type: 'snapshot-state'
      snapshotId: string
      specificationId: string
      state: string
    }

type BackendApiSuccessDetail = {
  at: number
  url: string
}

type ActivityAwareRequest = {
  url?: string
  method?: string
  timeout?: number
  __trainerActivityId?: string
  __trainerActivityLabel?: string
  __trainerActivityMode?: 'blocking' | 'inline'
  __trainerActivityStartedAt?: string
  __trainerPollKey?: string
}

type ActivityDescriptor = {
  label: string
  mode: 'blocking' | 'inline'
}

type FinalizedSpecification = {
  specificationId: string
  specificationDigest: string
}

let lastFinalizedSpecification: FinalizedSpecification | null = null
let lastSuccessfulApiAt = 0
let lastVerifiedHealthResponse: AxiosResponse | null = null
let backendConnectivityLost = false
const trainerReadsInFlight = new Set<string>()

function trainerReadKey(url: string, method: string): string | null {
  if (method.toUpperCase() !== 'GET') return null
  if (url === '/trainer/runs' || url === '/trainer/snapshots') return url
  if (/^\/trainer\/runs\/[^/?]+(?:\?.*)?$/.test(url)) return url
  if (/^\/trainer\/runs\/[^/?]+\/events(?:\?.*)?$/.test(url)) return url
  return null
}

/**
 * Keep exactly one copy of each high-frequency Trainer read in flight.
 * Under CPU pressure an individual request can take several seconds. Starting
 * another copy every second would build an unbounded queue; aborting the older
 * copy would instead starve slow responses. Preserve the first request and
 * suppress only duplicate polls until that request settles.
 */
function beginSingleFlightTrainerRead(request: ActivityAwareRequest): void {
  const url = String(request.url ?? '')
  const key = trainerReadKey(url, String(request.method ?? 'GET'))
  if (!key) return
  if (trainerReadsInFlight.has(key)) {
    throw new axios.CanceledError('Duplicate Trainer poll suppressed while the previous request is still in flight.')
  }
  trainerReadsInFlight.add(key)
  request.__trainerPollKey = key
}

function finishSingleFlightTrainerRead(config: unknown): void {
  const request = config as ActivityAwareRequest | undefined
  if (request?.__trainerPollKey) trainerReadsInFlight.delete(request.__trainerPollKey)
}

function dispatchBackendSuccess(url: string): void {
  if (typeof window === 'undefined') return
  window.dispatchEvent(new CustomEvent<BackendApiSuccessDetail>(BACKEND_API_SUCCESS_EVENT, {
    detail: { at: lastSuccessfulApiAt, url },
  }))
}

/**
 * Any real successful API response proves the backend process is serving work.
 * During CPU-heavy local training, the lightweight /health request can be
 * delayed even while Trainer polling continues to receive 200 responses.
 * Successful API traffic therefore clears the global offline state immediately.
 *
 * If a real outage was observed, the first successful response also asks every
 * Trainer surface to refresh its durable run/snapshot state immediately. This
 * closes the common case where training finishes while the browser was unable
 * to poll the backend.
 */
function recordBackendSuccess(response: AxiosResponse): void {
  lastSuccessfulApiAt = Date.now()
  if (response.config?.url === '/health') lastVerifiedHealthResponse = response
  dispatchBackendSuccess(String(response.config?.url ?? ''))
  if (backendConnectivityLost) {
    backendConnectivityLost = false
    requestTrainerResync('backend-reconnected')
  }
}

function backendRecentlyResponsive(maxAgeMs = BACKEND_API_ACTIVITY_GRACE_MS): boolean {
  return lastSuccessfulApiAt > 0 && Date.now() - lastSuccessfulApiAt <= maxAgeMs
}

function recentApiActivityHealthFallback(error: unknown): AxiosResponse | null {
  const candidate = error as { config?: { url?: string } } | undefined
  if (candidate?.config?.url !== '/health' || !lastVerifiedHealthResponse) return null
  if (!backendRecentlyResponsive()) return null
  return lastVerifiedHealthResponse
}

/**
 * Passive recalculations and long-running preparation stay inline so the app
 * does not look frozen. Short explicit lifecycle mutations remain blocking.
 */
function activityDescriptor(url: string, method: string): ActivityDescriptor | null {
  const upperMethod = method.toUpperCase()

  if (url.startsWith('/trainer/split/plan')) {
    return { label: 'Updating training split', mode: 'inline' }
  }

  if (url.startsWith('/trainer/snapshot-specification/validate')) {
    return { label: 'Preparing training data', mode: 'inline' }
  }
  if (url === '/trainer/snapshots/materialize' && upperMethod === 'POST') {
    return { label: 'Creating training snapshot', mode: 'inline' }
  }
  if (url.includes('/verify') && url.startsWith('/trainer/snapshots/')) {
    return { label: 'Checking training snapshot', mode: 'blocking' }
  }

  if (upperMethod === 'PUT' && url === '/miirag/project-config') return { label: 'Saving Human Loop policy', mode: 'blocking' }
  if (upperMethod === 'POST' && url === '/miirag/adaptation/prepare') return { label: 'Freezing feedback for V1', mode: 'blocking' }
  if (upperMethod === 'POST' && url === '/miirag/models/baseline/from-trainer') return { label: 'Registering baseline model', mode: 'blocking' }
  if (upperMethod === 'POST' && url === '/miirag/models/candidate/from-trainer') return { label: 'Attaching V1 candidate', mode: 'blocking' }
  if (upperMethod === 'POST' && url === '/miirag/jobs/evaluate-candidate') return { label: 'Starting V0 vs V1 evaluation', mode: 'blocking' }
  if (upperMethod === 'POST' && /\/miirag\/models\/[^/]+\/preview-load$/.test(url)) return { label: 'Loading V1 preview', mode: 'blocking' }
  if (upperMethod === 'POST' && /\/miirag\/models\/[^/]+\/promote$/.test(url)) return { label: 'Promoting V1', mode: 'blocking' }
  if (upperMethod === 'POST' && /\/miirag\/models\/[^/]+\/reject$/.test(url)) return { label: 'Keeping current model', mode: 'blocking' }
  if (upperMethod === 'POST' && url === '/miirag/models/yolo-segmentation/rollback') return { label: 'Rolling back active model', mode: 'blocking' }
  if (upperMethod === 'POST' && url === '/miirag/models/active/load') return { label: 'Loading active Human Loop model', mode: 'blocking' }
  return null
}

function dispatchActivity(detail: TrainerActivityDetail): void {
  if (typeof window === 'undefined') return
  window.dispatchEvent(new CustomEvent<TrainerActivityDetail>(TRAINER_ACTIVITY_EVENT, { detail }))
}

function dispatchWorkflow(detail: TrainerWorkflowDetail): void {
  if (typeof window === 'undefined') return
  window.dispatchEvent(new CustomEvent<TrainerWorkflowDetail>(TRAINER_WORKFLOW_EVENT, { detail }))
}

function specificationIdentity(data: unknown): FinalizedSpecification | null {
  if (!data || typeof data !== 'object') return null
  const record = data as Record<string, unknown>
  if (record.specification_state !== 'valid') return null
  const specification = record.specification as Record<string, unknown> | undefined
  const integrity = specification?.integrity as Record<string, unknown> | undefined
  const specificationId = String(specification?.specification_id ?? '')
  const specificationDigest = String(integrity?.specification_digest ?? '')
  return specificationId && specificationDigest
    ? { specificationId, specificationDigest }
    : null
}

function dispatchWorkflowFromResponse(url: string | undefined, data: unknown): void {
  if (!url || !data || typeof data !== 'object') return
  const record = data as Record<string, unknown>

  if (url.startsWith('/trainer/snapshot-specification/validate')) {
    const identity = specificationIdentity(data)
    if (!identity) return
    lastFinalizedSpecification = identity
    dispatchWorkflow({ type: 'specification-finalized', ...identity })
    return
  }

  if (url.startsWith('/trainer/split/plan')) {
    const identity = specificationIdentity(data)
    if (
      identity
      && lastFinalizedSpecification
      && identity.specificationDigest === lastFinalizedSpecification.specificationDigest
      && identity.specificationId === lastFinalizedSpecification.specificationId
    ) {
      dispatchWorkflow({ type: 'specification-finalized', ...lastFinalizedSpecification })
    }
    return
  }

  const isSnapshotMutation = url === '/trainer/snapshots/materialize'
  const isSnapshotRead = /^\/trainer\/snapshots\/[^/]+$/.test(url)
  if (!isSnapshotMutation && !isSnapshotRead) return

  const snapshotId = String(record.snapshot_id ?? '')
  const specificationId = String(record.specification_id ?? '')
  const state = String(record.state ?? '')
  if (snapshotId && specificationId && state) {
    dispatchWorkflow({ type: 'snapshot-state', snapshotId, specificationId, state })
  }
}

function rejectedFinalizationMessage(url: string | undefined, data: unknown): string | null {
  if (!url?.startsWith('/trainer/snapshot-specification/validate')) return null
  if (!data || typeof data !== 'object') return null
  const record = data as Record<string, unknown>
  if (record.specification_state === 'valid') return null
  const reasons = Array.isArray(record.blocking_reasons) ? record.blocking_reasons : []
  const first = reasons[0] as Record<string, unknown> | undefined
  const detail = String(first?.message ?? '').trim()
  return detail
    ? `Training data could not be prepared: ${detail}`
    : 'Training data could not be prepared because the current plan changed. Review the split and try again.'
}

function finishActivity(config: unknown): void {
  const request = config as ActivityAwareRequest | undefined
  if (!request?.__trainerActivityId || !request.__trainerActivityLabel) return
  dispatchActivity({
    id: request.__trainerActivityId,
    phase: 'end',
    label: request.__trainerActivityLabel,
    mode: request.__trainerActivityMode ?? 'blocking',
    startedAt: request.__trainerActivityStartedAt,
  })
}

axios.create = ((config) => {
  const instance = originalCreate(config)
  instance.interceptors.request.use((request) => {
    if (typeof request.url === 'string') {
      if (request.url.startsWith('/trainer/')) {
        const trainerBudget = request.url.startsWith('/trainer/split/plan')
          ? SPLIT_PLANNING_TIMEOUT_MS
          : request.url.startsWith('/trainer/snapshot-specification/validate')
            ? SNAPSHOT_FINALIZATION_TIMEOUT_MS
            : request.url === '/trainer/snapshots/materialize'
              ? SNAPSHOT_MATERIALIZATION_TIMEOUT_MS
              : TRAINER_TIMEOUT_MS
        request.timeout = Math.max(Number(request.timeout ?? 0), trainerBudget)
      }

      beginSingleFlightTrainerRead(request as ActivityAwareRequest)

      const activity = activityDescriptor(request.url, String(request.method ?? 'GET'))
      if (activity) {
        const activityId = typeof crypto !== 'undefined' && 'randomUUID' in crypto
          ? crypto.randomUUID()
          : `trainer-${Date.now()}-${Math.random().toString(16).slice(2)}`
        const startedAt = new Date().toISOString()
        const activityRequest = request as ActivityAwareRequest
        activityRequest.__trainerActivityId = activityId
        activityRequest.__trainerActivityLabel = activity.label
        activityRequest.__trainerActivityMode = activity.mode
        activityRequest.__trainerActivityStartedAt = startedAt
        dispatchActivity({ id: activityId, phase: 'start', label: activity.label, mode: activity.mode, startedAt })
      }
    }
    return request
  })
  instance.interceptors.response.use(
    (response) => {
      finishSingleFlightTrainerRead(response.config)
      recordBackendSuccess(response)
      finishActivity(response.config)
      const rejectedMessage = rejectedFinalizationMessage(response.config?.url, response.data)
      if (rejectedMessage) {
        const error = new Error(rejectedMessage) as Error & { friendlyMessage?: string }
        error.friendlyMessage = rejectedMessage
        return Promise.reject(error)
      }
      dispatchWorkflowFromResponse(response.config?.url, response.data)
      return response
    },
    (error) => {
      finishSingleFlightTrainerRead(error?.config)
      finishActivity(error?.config)

      if (String(error?.code ?? '').toUpperCase() === 'ERR_CANCELED') {
        return Promise.reject(error)
      }

      const fallback = recentApiActivityHealthFallback(error)
      if (fallback) return fallback
      const failedUrl = String(error?.config?.url ?? '')
      if (failedUrl === '/health' || failedUrl.startsWith('/trainer/')) {
        backendConnectivityLost = true
      }
      return Promise.reject(error)
    },
  )
  return instance
}) as typeof axios.create

export {
  BACKEND_API_SUCCESS_EVENT,
  TRAINER_ACTIVITY_EVENT,
  TRAINER_WORKFLOW_EVENT,
  backendRecentlyResponsive,
}
export type { BackendApiSuccessDetail, TrainerActivityDetail, TrainerWorkflowDetail }
