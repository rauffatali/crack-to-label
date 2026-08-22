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
      if (!detail?.id || detail.mode === 'inline') return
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

  const label = labels.at(-1) ?? 'Processing'
  const extraCount = Math.max(0, labels.length - 1)

  return (
    <div
      className="fixed inset-0 z-[100] flex items-start justify-center bg-gray-950/35 px-3 pt-3 backdrop-blur-[1px]"
      role="status"
      aria-live="polite"
      aria-busy="true"
      aria-label={`${label}. Controls are temporarily paused.`}
      onWheel={(event) => event.preventDefault()}
      onTouchMove={(event) => event.preventDefault()}
    >
      <div className="w-[min(92vw,36rem)] overflow-hidden rounded-xl border border-blue-500/60 bg-gray-950/98 shadow-2xl">
        <div className="flex items-center gap-3 px-4 py-3.5">
          <span
            aria-hidden="true"
            className="h-5 w-5 shrink-0 animate-spin rounded-full border-2 border-blue-300/25 border-t-blue-300"
          />
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-semibold text-gray-100">{label}</p>
            <p className="mt-1 text-xs leading-5 text-gray-400">
              Please wait for this operation to finish. Conflicting controls and navigation are temporarily paused to prevent an inconsistent state.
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
