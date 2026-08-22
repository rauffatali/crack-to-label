import axios from 'axios'

const TRAINER_TIMEOUT_MS = 5 * 60_000
const SPLIT_PLANNING_TIMEOUT_MS = 30 * 60_000
const SNAPSHOT_FINALIZATION_TIMEOUT_MS = 30 * 60_000
const TRAINER_ACTIVITY_EVENT = 'trainer-activity'
const TRAINER_WORKFLOW_EVENT = 'trainer-workflow'
const originalCreate = axios.create.bind(axios)

type TrainerActivityDetail = {
  id: string
  phase: 'start' | 'end'
  label: string
  mode?: 'blocking' | 'inline'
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
}

type ActivityDescriptor = {
  label: string
  mode: 'blocking' | 'inline'
}

/**
 * Explicit lifecycle mutations use a blocking activity. Passive recalculations
 * stay inline so normal form editing is not interrupted. Split planning is
 * still surfaced as an inline activity because wizard navigation must wait for
 * the current plan even though users may continue editing its fields.
 */
function activityDescriptor(url: string, method: string): ActivityDescriptor | null {
  const upperMethod = method.toUpperCase()

  if (url.startsWith('/trainer/split/plan')) {
    return { label: 'Updating split plan', mode: 'inline' }
  }

  // Explicit Trainer commit actions.
  if (url.startsWith('/trainer/snapshot-specification/validate')) {
    return { label: 'Finalizing snapshot specification', mode: 'blocking' }
  }
  if (url === '/trainer/snapshots/materialize' && upperMethod === 'POST') {
    return { label: 'Creating immutable snapshot', mode: 'blocking' }
  }
  if (url.includes('/verify') && url.startsWith('/trainer/snapshots/')) {
    return { label: 'Verifying snapshot integrity', mode: 'blocking' }
  }

  // Human Loop write operations use the same blocking interaction contract.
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

function dispatchWorkflowFromResponse(url: string | undefined, data: unknown): void {
  if (!url || !data || typeof data !== 'object') return
  const record = data as Record<string, unknown>

  if (url.startsWith('/trainer/snapshot-specification/validate')) {
    if (record.specification_state !== 'valid') return
    const specification = record.specification as Record<string, unknown> | undefined
    const integrity = specification?.integrity as Record<string, unknown> | undefined
    const specificationId = String(specification?.specification_id ?? '')
    const specificationDigest = String(integrity?.specification_digest ?? '')
    if (specificationId && specificationDigest) {
      dispatchWorkflow({ type: 'specification-finalized', specificationId, specificationDigest })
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
    ? `Snapshot specification was not finalized: ${detail}`
    : 'Snapshot specification was not finalized because the current plan changed or is no longer valid. Review the current split plan and finalize it again.'
}

function finishActivity(config: unknown): void {
  const request = config as ActivityAwareRequest | undefined
  if (!request?.__trainerActivityId || !request.__trainerActivityLabel) return
  dispatchActivity({
    id: request.__trainerActivityId,
    phase: 'end',
    label: request.__trainerActivityLabel,
    mode: request.__trainerActivityMode ?? 'blocking',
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
            : TRAINER_TIMEOUT_MS
        request.timeout = Math.max(Number(request.timeout ?? 0), trainerBudget)
      }
      const activity = activityDescriptor(request.url, String(request.method ?? 'GET'))
      if (activity) {
        const activityId = typeof crypto !== 'undefined' && 'randomUUID' in crypto
          ? crypto.randomUUID()
          : `trainer-${Date.now()}-${Math.random().toString(16).slice(2)}`
        const activityRequest = request as ActivityAwareRequest
        activityRequest.__trainerActivityId = activityId
        activityRequest.__trainerActivityLabel = activity.label
        activityRequest.__trainerActivityMode = activity.mode
        dispatchActivity({ id: activityId, phase: 'start', label: activity.label, mode: activity.mode })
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
