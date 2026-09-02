import axios, { type AxiosInstance, type AxiosResponse } from 'axios'

import { requestTrainerResync } from '../lib/trainerSync'

const TRAINER_TIMEOUT_MS = 5 * 60_000
const SPLIT_PLANNING_TIMEOUT_MS = 30 * 60_000
const SNAPSHOT_FINALIZATION_TIMEOUT_MS = 30 * 60_000
const SNAPSHOT_MATERIALIZATION_TIMEOUT_MS = 2 * 60 * 60_000
const BACKEND_API_ACTIVITY_GRACE_MS = 30_000
const TRAINER_ACTIVITY_EVENT = 'trainer-activity'
const TRAINER_WORKFLOW_EVENT = 'trainer-workflow'
const BACKEND_API_SUCCESS_EVENT = 'backend-api-success'
const TRAINER_EVENT_PAGE_SIZE = 200
const TRAINER_EVENT_MAX_BACKFILL_PAGES = 50
const TRAINER_EVENT_CACHE_LIMIT = 20_000
const originalCreate = axios.create.bind(axios)

const ACTIVE_TRAINER_RUN_STATES = new Set([
  'VALIDATING', 'QUEUED', 'STARTING', 'RUNNING',
  'COLLECTING_ARTIFACTS', 'VERIFYING', 'CANCELLING',
])

const METRIC_KEYS = [
  'box_loss', 'seg_loss', 'cls_loss', 'dfl_loss',
  'precision', 'recall', 'map50', 'map50_95',
] as const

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
  params?: Record<string, unknown>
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

type TrainerEventRecord = {
  sequence_number: number
  event_type: string
  timestamp: string
  stage: string
  safe_message?: string | null
  payload: Record<string, unknown>
}

type TrainerEventCacheEntry = {
  attemptId: string | null
  events: TrainerEventRecord[]
  nextCursor: number
}

let lastFinalizedSpecification: FinalizedSpecification | null = null
let lastSuccessfulApiAt = 0
let lastVerifiedHealthResponse: AxiosResponse | null = null
let backendConnectivityLost = false
const trainerReadsInFlight = new Set<string>()
const trainerEventCache = new Map<string, TrainerEventCacheEntry>()

function trainerReadKey(url: string, method: string): string | null {
  if (method.toUpperCase() !== 'GET') return null
  if (url === '/trainer/runs' || url === '/trainer/snapshots') return url
  if (/^\/trainer\/runs\/[^/?]+(?:\?.*)?$/.test(url)) return url
  if (/^\/trainer\/runs\/[^/?]+\/events(?:\?.*)?$/.test(url)) return url
  return null
}

function trainerEventRunId(url: string): string | null {
  const match = /^\/trainer\/runs\/([^/?]+)\/events(?:\?.*)?$/.exec(url)
  if (!match) return null
  try {
    return decodeURIComponent(match[1])
  } catch {
    return match[1]
  }
}

function trainerSingleRunId(url: string): string | null {
  const match = /^\/trainer\/runs\/([^/?]+)(?:\?.*)?$/.exec(url)
  if (!match) return null
  try {
    return decodeURIComponent(match[1])
  } catch {
    return match[1]
  }
}

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function trainerEvent(value: unknown): TrainerEventRecord | null {
  if (!value || typeof value !== 'object') return null
  const record = value as Record<string, unknown>
  const sequence = finiteNumber(record.sequence_number)
  if (sequence === null || sequence <= 0) return null
  return {
    sequence_number: sequence,
    event_type: String(record.event_type ?? ''),
    timestamp: String(record.timestamp ?? ''),
    stage: String(record.stage ?? ''),
    safe_message: typeof record.safe_message === 'string' ? record.safe_message : null,
    payload: record.payload && typeof record.payload === 'object'
      ? record.payload as Record<string, unknown>
      : {},
  }
}

function ensureTrainerAttempt(run: Record<string, unknown>): TrainerEventCacheEntry | null {
  const runId = String(run.run_id ?? '')
  if (!runId) return null
  const attemptId = typeof run.current_attempt_id === 'string' && run.current_attempt_id
    ? run.current_attempt_id
    : null
  const existing = trainerEventCache.get(runId)
  if (existing && existing.attemptId && attemptId && existing.attemptId !== attemptId) {
    trainerEventCache.delete(runId)
  }
  const current = trainerEventCache.get(runId)
  if (current) {
    if (!current.attemptId && attemptId) current.attemptId = attemptId
    return current
  }
  const created: TrainerEventCacheEntry = { attemptId, events: [], nextCursor: 0 }
  trainerEventCache.set(runId, created)
  return created
}

function eventTimestamp(value: TrainerEventRecord | undefined): number {
  if (!value?.timestamp) return Number.NaN
  return Date.parse(value.timestamp)
}

function mergeTrainerEventPage(runId: string, data: unknown): Record<string, unknown> | null {
  if (!data || typeof data !== 'object') return null
  const record = data as Record<string, unknown>
  const page = Array.isArray(record.events)
    ? record.events.map(trainerEvent).filter((item): item is TrainerEventRecord => item !== null)
    : []
  let existing = trainerEventCache.get(runId)
    ?? { attemptId: null, events: [], nextCursor: 0 }

  // Worker sequence numbers restart at 1 for every Retry/Resume attempt.  An
  // explicit from-zero poll is deliberately preserved (see
  // rewriteTrainerEventCursor) so we can recognize a newer attempt even if its
  // events response wins the race against the sibling run-state poll.  A page
  // that starts at sequence 1, is behind the old cursor, and is newer in wall
  // clock time cannot belong to the cached attempt; discard the old attempt's
  // tail before merging so stale high-sequence events never flash in the UI.
  if (existing.events.length > 0 && page.length > 0 && page[0].sequence_number === 1) {
    const pageCursor = page[page.length - 1].sequence_number
    const cachedTime = eventTimestamp(existing.events[existing.events.length - 1])
    const pageTime = eventTimestamp(page[page.length - 1])
    if (
      pageCursor < existing.nextCursor
      && Number.isFinite(pageTime)
      && Number.isFinite(cachedTime)
      && pageTime > cachedTime
    ) {
      existing = { attemptId: null, events: [], nextCursor: 0 }
    }
  }

  const bySequence = new Map(existing.events.map((event) => [event.sequence_number, event]))
  for (const event of page) bySequence.set(event.sequence_number, event)
  const events = [...bySequence.values()].sort((left, right) => left.sequence_number - right.sequence_number)
  const boundedEvents = events.length > TRAINER_EVENT_CACHE_LIMIT
    ? events.slice(events.length - TRAINER_EVENT_CACHE_LIMIT)
    : events
  const responseCursor = finiteNumber(record.next_cursor) ?? 0
  const eventCursor = boundedEvents.length > 0
    ? boundedEvents[boundedEvents.length - 1].sequence_number
    : 0
  const nextCursor = Math.max(existing.nextCursor, responseCursor, eventCursor)
  const updated: TrainerEventCacheEntry = {
    attemptId: existing.attemptId,
    events: boundedEvents,
    nextCursor,
  }
  trainerEventCache.set(runId, updated)
  return { ...record, events: boundedEvents, next_cursor: nextCursor }
}

function trainerEventPageCount(data: unknown): number {
  if (!data || typeof data !== 'object') return 0
  const events = (data as Record<string, unknown>).events
  return Array.isArray(events) ? events.length : 0
}

function rewriteTrainerEventCursor(request: ActivityAwareRequest): void {
  const runId = trainerEventRunId(String(request.url ?? ''))
  if (!runId) return
  const params = request.params && typeof request.params === 'object' ? request.params : {}

  // An explicit after=0 is a semantic request for the current attempt's first
  // page.  Do not silently turn it into the previous attempt's high cursor.
  // Internal backfill requests use the raw event client and continue from the
  // merged cursor efficiently after this first-page attempt boundary check.
  if (Object.prototype.hasOwnProperty.call(params, 'after')) return

  const cached = trainerEventCache.get(runId)
  if (!cached || cached.nextCursor <= 0) return
  request.params = { ...params, after: cached.nextCursor }
}

async function backfillTrainerEvents(
  client: AxiosInstance,
  runId: string,
  initialData?: unknown,
): Promise<Record<string, unknown> | null> {
  let merged = initialData === undefined ? null : mergeTrainerEventPage(runId, initialData)
  let pageCount = initialData === undefined ? TRAINER_EVENT_PAGE_SIZE : trainerEventPageCount(initialData)
  let pages = 0

  while (pages < TRAINER_EVENT_MAX_BACKFILL_PAGES) {
    const cached = trainerEventCache.get(runId)
    const cursor = cached?.nextCursor ?? 0
    if (initialData !== undefined && pageCount < TRAINER_EVENT_PAGE_SIZE) break
    try {
      const response = await client.get(`/trainer/runs/${encodeURIComponent(runId)}/events`, {
        params: { after: cursor },
        timeout: TRAINER_TIMEOUT_MS,
      })
      const previousCursor = cursor
      pageCount = trainerEventPageCount(response.data)
      const next = mergeTrainerEventPage(runId, response.data)
      if (next) merged = next
      const nextCursor = trainerEventCache.get(runId)?.nextCursor ?? previousCursor
      pages += 1
      if (pageCount < TRAINER_EVENT_PAGE_SIZE || nextCursor <= previousCursor) break
      initialData = undefined
    } catch {
      break
    }
  }

  if (!merged) {
    const cached = trainerEventCache.get(runId)
    if (!cached) return null
    merged = {
      schema_version: 1,
      run_id: runId,
      events: cached.events,
      next_cursor: cached.nextCursor,
    }
  }
  return merged
}

function trainerRunProjection(run: Record<string, unknown>): Record<string, unknown> {
  const cache = ensureTrainerAttempt(run)
  if (!cache || cache.events.length === 0) return run

  let currentEpoch: number | null = null
  let totalEpochs: number | null = null
  let latestStage = ''
  let latestMessage = ''
  let latestTimestamp = ''
  let latestMetrics: Record<string, number> = {}
  let latestMetricSequence = -1
  let bestMetric: number | null = null

  for (const event of cache.events) {
    const epoch = finiteNumber(event.payload.epoch)
    if (
      epoch !== null
      && ['EPOCH_STARTED', 'EPOCH_COMPLETED', 'BATCH_PROGRESS', 'VALIDATION_COMPLETED'].includes(event.event_type)
    ) {
      currentEpoch = currentEpoch === null ? epoch : Math.max(currentEpoch, epoch)
    }
    const eventTotalEpochs = finiteNumber(event.payload.total_epochs)
    if (eventTotalEpochs !== null) totalEpochs = eventTotalEpochs
    if (event.stage) latestStage = event.stage
    if (event.safe_message) latestMessage = event.safe_message
    if (event.timestamp) latestTimestamp = event.timestamp

    if (['EPOCH_COMPLETED', 'VALIDATION_COMPLETED'].includes(event.event_type)) {
      const metrics: Record<string, number> = {}
      for (const key of METRIC_KEYS) {
        const value = finiteNumber(event.payload[key])
        if (value !== null) metrics[key] = value
      }
      if (Object.keys(metrics).length > 0 && event.sequence_number >= latestMetricSequence) {
        latestMetrics = metrics
        latestMetricSequence = event.sequence_number
      }
      const map = finiteNumber(event.payload.map50_95)
      if (map !== null) bestMetric = bestMetric === null ? map : Math.max(bestMetric, map)
    }
  }

  const projected = { ...run }
  const backendEpoch = finiteNumber(run.current_epoch)
  const effectiveEpoch = currentEpoch === null
    ? backendEpoch
    : backendEpoch === null
      ? currentEpoch
      : Math.max(backendEpoch, currentEpoch)
  if (effectiveEpoch !== null) projected.current_epoch = effectiveEpoch
  if (totalEpochs !== null) projected.total_epochs = totalEpochs

  const backendBest = finiteNumber(run.best_metric)
  if (bestMetric !== null) {
    projected.best_metric = backendBest === null ? bestMetric : Math.max(backendBest, bestMetric)
  }
  if (
    Object.keys(latestMetrics).length > 0
    && (backendEpoch === null || currentEpoch === null || currentEpoch >= backendEpoch)
  ) {
    projected.latest_metrics = latestMetrics
  }

  if (ACTIVE_TRAINER_RUN_STATES.has(String(run.status ?? ''))) {
    if (latestStage) projected.current_stage = latestStage
    if (latestMessage) projected.latest_safe_message = latestMessage
  }

  if (latestTimestamp) {
    const backendUpdatedAt = Date.parse(String(run.updated_at ?? ''))
    const progressUpdatedAt = Date.parse(latestTimestamp)
    if (Number.isFinite(progressUpdatedAt) && (!Number.isFinite(backendUpdatedAt) || progressUpdatedAt > backendUpdatedAt)) {
      projected.updated_at = latestTimestamp
    }
  }

  return projected
}

async function synchronizeTrainerResponse(response: AxiosResponse, eventClient: AxiosInstance): Promise<AxiosResponse> {
  const url = String(response.config?.url ?? '')
  const eventRunId = trainerEventRunId(url)
  if (eventRunId) {
    const merged = await backfillTrainerEvents(eventClient, eventRunId, response.data)
    if (merged) response.data = merged
    return response
  }

  if (url === '/trainer/runs' && response.data && typeof response.data === 'object') {
    const record = response.data as Record<string, unknown>
    const runs = Array.isArray(record.runs)
      ? record.runs.filter((run): run is Record<string, unknown> => Boolean(run && typeof run === 'object'))
      : []
    for (const run of runs) ensureTrainerAttempt(run)
    const activeRealRuns = runs.filter((run) => (
      ACTIVE_TRAINER_RUN_STATES.has(String(run.status ?? ''))
      && String(run.execution_mode ?? '') === 'ultralytics-detection-training-v1'
      && String(run.run_id ?? '')
    ))
    await Promise.all(activeRealRuns.map((run) => backfillTrainerEvents(
      eventClient,
      String(run.run_id),
    )))
    response.data = { ...record, runs: runs.map(trainerRunProjection) }
    return response
  }

  const singleRunId = trainerSingleRunId(url)
  if (singleRunId && response.data && typeof response.data === 'object') {
    const run = response.data as Record<string, unknown>
    ensureTrainerAttempt(run)
    response.data = trainerRunProjection(run)
  }
  return response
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
  const eventClient = originalCreate(config)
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

      rewriteTrainerEventCursor(request as ActivityAwareRequest)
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
    async (response) => {
      finishSingleFlightTrainerRead(response.config)
      recordBackendSuccess(response)
      finishActivity(response.config)
      response = await synchronizeTrainerResponse(response, eventClient)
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
        if (String(error?.message ?? '').startsWith('Duplicate Trainer poll suppressed')) {
          error.message = ''
          error.friendlyMessage = ''
          error.__trainerSilent = true
        }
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
