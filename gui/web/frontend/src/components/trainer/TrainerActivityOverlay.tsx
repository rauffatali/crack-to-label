import { useEffect, useMemo, useState } from 'react'

import {
  TRAINER_ACTIVITY_EVENT,
  type TrainerActivityDetail,
} from '../../api/installTrainerHttpPolicy'

export default function TrainerActivityOverlay() {
  const [active, setActive] = useState<Map<string, string>>(new Map())

  useEffect(() => {
    const onActivity = (event: Event) => {
      const detail = (event as CustomEvent<TrainerActivityDetail>).detail
      if (!detail?.id) return
      setActive((current) => {
        const next = new Map(current)
        if (detail.phase === 'start') next.set(detail.id, detail.label)
        else next.delete(detail.id)
        return next
      })
    }
    window.addEventListener(TRAINER_ACTIVITY_EVENT, onActivity)
    return () => window.removeEventListener(TRAINER_ACTIVITY_EVENT, onActivity)
  }, [])

  const labels = useMemo(() => Array.from(new Set(active.values())), [active])
  if (labels.length === 0) return null

  const label = labels.at(-1) ?? 'Trainer is working'
  const extraCount = Math.max(0, labels.length - 1)

  return (
    <div
      className="pointer-events-none fixed left-1/2 top-3 z-[100] w-[min(92vw,34rem)] -translate-x-1/2"
      role="status"
      aria-live="polite"
      aria-busy="true"
    >
      <div className="overflow-hidden rounded-lg border border-blue-500/50 bg-gray-950/95 shadow-2xl backdrop-blur">
        <div className="flex items-center gap-3 px-4 py-3">
          <span
            aria-hidden="true"
            className="h-5 w-5 shrink-0 animate-spin rounded-full border-2 border-blue-300/25 border-t-blue-300"
          />
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-semibold text-gray-100">{label}</p>
            <p className="mt-0.5 text-xs text-gray-400">
              The Trainer is still processing. You can keep this page open while it finishes.
              {extraCount > 0 ? ` ${extraCount} other operation${extraCount === 1 ? '' : 's'} also active.` : ''}
            </p>
          </div>
        </div>
        <div className="h-1 overflow-hidden bg-gray-800">
          <div className="h-full w-full animate-pulse bg-blue-400" />
        </div>
      </div>
    </div>
  )
}
