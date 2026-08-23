export const TRAINER_RESYNC_EVENT = 'trainer-backend-resync'

export type TrainerResyncDetail = {
  reason: 'manual' | 'backend-reconnected' | 'backend-process-changed'
  requestedAt: string
}

export function requestTrainerResync(reason: TrainerResyncDetail['reason']): void {
  if (typeof window === 'undefined') return
  window.dispatchEvent(new CustomEvent<TrainerResyncDetail>(TRAINER_RESYNC_EVENT, {
    detail: {
      reason,
      requestedAt: new Date().toISOString(),
    },
  }))
}
