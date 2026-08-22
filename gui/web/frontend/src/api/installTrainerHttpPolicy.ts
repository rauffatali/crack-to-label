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

function activityLabel(url: string, method: string): string | null {
  const upperMethod = method.toUpperCase()
  if (url.startsWith('/trainer/readiness/selection')) return 'Selecting training candidates'
  if (url.startsWith('/trainer/readiness')) return 'Checking training-data readiness'
  if (url.startsWith('/trainer/compatibility')) return 'Checking model compatibility'
  if (url.startsWith('/trainer/draft/validate')) return 'Validating training draft'
  if (url.startsWith('/trainer/base-checkpoint/validate')) return 'Verifying local checkpoint'
  if (url === '/trainer/base-checkpoints' && upperMethod === 'GET') return 'Refreshing local checkpoints'
  if (url.startsWith('/trainer/split/plan')) return 'Planning train/validation split'
  if (url.startsWith('/trainer/snapshot-specification/validate')) return 'Finalizing snapshot specification'
  if (url === '/trainer/snapshots/materialize' && upperMethod === 'POST') return 'Creating immutable snapshot'
  if (url.includes('/verify') && url.startsWith('/trainer/snapshots/')) return 'Verifying snapshot integrity'
  if (url.startsWith('/trainer/local-training-preflight')) return 'Checking training environment'

  // Human Loop write operations use the same blocking interaction contract as
  // Trainer: one in-flight lifecycle mutation at a time, with conflicting UI
  // navigation paused until the backend has committed the new state.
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
// Long, user-triggered lifecycle operations emit one shared activity event so
// the UI presents a consistent blocking state instead of leaving conflicting
// navigation/actions clickable while backend state is changing.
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
