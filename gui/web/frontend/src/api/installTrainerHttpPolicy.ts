import axios from 'axios'

const TRAINER_TIMEOUT_MS = 5 * 60_000
const SPLIT_PLANNING_TIMEOUT_MS = 30 * 60_000
const SNAPSHOT_FINALIZATION_TIMEOUT_MS = 30 * 60_000
const SNAPSHOT_MATERIALIZATION_TIMEOUT_MS = 2 * 60 * 60_000
const TRAINER_ACTIVITY_EVENT = 'trainer-activity'
const TRAINER_WORKFLOW_EVENT = 'trainer-workflow'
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

type ActivityAwareRequest = {
  url?: string
  method?: string
  timeout?: number
  __trainerActivityId?: string
  __trainerActivityLabel?: string
  __trainerActivityMode?: 'blocking' | 'inline'
  __trainerActivityStartedAt?: string
}

type ActivityDescriptor = {
  label: string
  mode: 'blocking' | 'inline'
}

type FinalizedSpecification = {
  specificationId: string
  specificationDigest: string
}

// The guided Trainer can legitimately trigger a background split refresh after
// finalization. Keep the last explicit finalization in this HTTP policy so a
// recomputation of the exact same specification can restore the wizard state
// instead of being mistaken for a configuration change.
let lastFinalizedSpecification: FinalizedSpecification | null = null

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
      // A harmless refresh of the same finalized plan must not strand the
      // wizard back on the split panel. Re-announce the explicit finalization.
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
      finishActivity(error?.config)
      return Promise.reject(error)
    },
  )
  return instance
}) as typeof axios.create

export { TRAINER_ACTIVITY_EVENT, TRAINER_WORKFLOW_EVENT }
export type { TrainerActivityDetail, TrainerWorkflowDetail }
