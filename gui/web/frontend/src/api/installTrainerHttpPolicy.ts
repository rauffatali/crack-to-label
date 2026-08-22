import axios from 'axios'

const TRAINER_TIMEOUT_MS = 5 * 60_000
const TRAINER_ACTIVITY_EVENT = 'trainer-activity'
const originalCreate = axios.create.bind(axios)

type TrainerActivityDetail = {
  id: string
  phase: 'start' | 'end'
  label: string
}

type ActivityAwareRequest = {
  url?: string
  method?: string
  timeout?: number
  __trainerActivityId?: string
  __trainerActivityLabel?: string
}

/**
 * Return a label only for explicit lifecycle mutations that should temporarily
 * block conflicting user actions. Passive Trainer recalculations intentionally
 * return null: they already expose local loading/planning state inside their
 * panels and must not interrupt normal form editing with a global overlay.
 */
function activityLabel(url: string, method: string): string | null {
  const upperMethod = method.toUpperCase()

  // Do NOT globally block for automatic/background Trainer work such as:
  // readiness checks, compatibility checks, draft validation, checkpoint list
  // refreshes, split planning, recommendation recalculation, or training
  // preflight. These requests can fire whenever a user edits a field.

  // Explicit Trainer commit actions.
  if (url.startsWith('/trainer/snapshot-specification/validate')) {
    return 'Finalizing snapshot specification'
  }
  if (url === '/trainer/snapshots/materialize' && upperMethod === 'POST') {
    return 'Creating immutable snapshot'
  }
  if (url.includes('/verify') && url.startsWith('/trainer/snapshots/')) {
    return 'Verifying snapshot integrity'
  }

  // Human Loop write operations use the same blocking interaction contract:
  // one in-flight lifecycle mutation at a time while backend state is changing.
  if (upperMethod === 'PUT' && url === '/miirag/project-config') return 'Saving Human Loop policy'
  if (upperMethod === 'POST' && url === '/miirag/adaptation/prepare') return 'Freezing feedback for V1'
  if (upperMethod === 'POST' && url === '/miirag/models/baseline/from-trainer') return 'Registering baseline model'
  if (upperMethod === 'POST' && url === '/miirag/models/candidate/from-trainer') return 'Attaching V1 candidate'
  if (upperMethod === 'POST' && url === '/miirag/jobs/evaluate-candidate') return 'Starting V0 vs V1 evaluation'
  if (upperMethod === 'POST' && /\/miirag\/models\/[^/]+\/preview-load$/.test(url)) return 'Loading V1 preview'
  if (upperMethod === 'POST' && /\/miirag\/models\/[^/]+\/promote$/.test(url)) return 'Promoting V1'
  if (upperMethod === 'POST' && /\/miirag\/models\/[^/]+\/reject$/.test(url)) return 'Keeping current model'
  if (upperMethod === 'POST' && url === '/miirag/models/yolo-segmentation/rollback') return 'Rolling back active model'
  if (upperMethod === 'POST' && url === '/miirag/models/active/load') return 'Loading active Human Loop model'
  return null
}

function dispatchActivity(detail: TrainerActivityDetail): void {
  if (typeof window === 'undefined') return
  window.dispatchEvent(new CustomEvent<TrainerActivityDetail>(TRAINER_ACTIVITY_EVENT, { detail }))
}

function finishActivity(config: unknown): void {
  const request = config as ActivityAwareRequest | undefined
  if (!request?.__trainerActivityId || !request.__trainerActivityLabel) return
  dispatchActivity({
    id: request.__trainerActivityId,
    phase: 'end',
    label: request.__trainerActivityLabel,
  })
}

// Trainer operations can legitimately take longer on CPU-only machines when
// they vectorize masks, hash checkpoints, or inspect large snapshots. Keep the
// normal API timeout unchanged for the rest of the application and only raise
// the budget for /trainer/* requests created through the shared Axios client.
// Only explicit lifecycle commits emit the shared blocking activity event;
// automatic recalculation remains non-modal and is represented locally.
axios.create = ((config) => {
  const instance = originalCreate(config)
  instance.interceptors.request.use((request) => {
    if (typeof request.url === 'string') {
      if (request.url.startsWith('/trainer/')) {
        request.timeout = Math.max(Number(request.timeout ?? 0), TRAINER_TIMEOUT_MS)
      }
      const label = activityLabel(request.url, String(request.method ?? 'GET'))
      if (label) {
        const activityId = typeof crypto !== 'undefined' && 'randomUUID' in crypto
          ? crypto.randomUUID()
          : `trainer-${Date.now()}-${Math.random().toString(16).slice(2)}`
        const activityRequest = request as ActivityAwareRequest
        activityRequest.__trainerActivityId = activityId
        activityRequest.__trainerActivityLabel = label
        dispatchActivity({ id: activityId, phase: 'start', label })
      }
    }
    return request
  })
  instance.interceptors.response.use(
    (response) => {
      finishActivity(response.config)
      return response
    },
    (error) => {
      finishActivity(error?.config)
      return Promise.reject(error)
    },
  )
  return instance
}) as typeof axios.create

export { TRAINER_ACTIVITY_EVENT }
export type { TrainerActivityDetail }
