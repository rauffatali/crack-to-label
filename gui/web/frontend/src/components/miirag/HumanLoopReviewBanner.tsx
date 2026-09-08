import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'

type ReviewFeedback = {
  eligible_records: number
  threshold: number
  ready: boolean
}

type ReviewSessionPayload = {
  campaign_id: string | null
  model_version: string | null
  active: Record<string, unknown> | null
  feedback: ReviewFeedback | null
  remaining_feedback: number | null
}

/**
 * Determines the API base URL from runtime configuration, build-time environment configuration, or the default `/api` path.
 *
 * @returns The trimmed configured API base URL, or `/api` when no valid configuration is available.
 */
function apiBase(): string {
  const injected = (globalThis as unknown as { window?: { ctl?: { apiBase?: unknown } } })?.window?.ctl?.apiBase
  if (typeof injected === 'string' && injected.trim()) return injected.trim()
  const envBase = (import.meta as unknown as { env?: { VITE_API_BASE?: unknown } })?.env?.VITE_API_BASE
  if (typeof envBase === 'string' && envBase.trim()) return envBase.trim()
  return '/api'
}

/**
 * Lightweight Human Loop context for the existing Annotator.
 *
 * Annotator remains the single annotation workspace; this banner only exposes
 * the model-bound review campaign progress and the return action owned by Human
 * Loop. It intentionally contains no training or model-lifecycle controls.
 */
export default function HumanLoopReviewBanner() {
  const navigate = useNavigate()
  const [state, setState] = useState<ReviewSessionPayload | null>(null)
  const inFlight = useRef(false)

  useEffect(() => {
    let mounted = true
    const refresh = async () => {
      if (inFlight.current || document.visibilityState !== 'visible') return
      inFlight.current = true
      try {
        const response = await fetch(`${apiBase()}/miirag/review-session`, {
          headers: { Accept: 'application/json' },
        })
        if (!response.ok) {
          if (mounted) setState(null)
          return
        }
        const payload = await response.json() as ReviewSessionPayload
        if (mounted) setState(payload)
      } catch {
        // Annotation must remain usable if the Human Loop status endpoint is
        // temporarily unavailable. The next poll will reconnect quietly.
      } finally {
        inFlight.current = false
      }
    }

    void refresh()
    const timer = window.setInterval(() => { void refresh() }, 1500)
    const onVisibility = () => { if (document.visibilityState === 'visible') void refresh() }
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      mounted = false
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [])

  const feedback = state?.feedback
  const active = Boolean(state?.active)
  const ready = Boolean(feedback?.ready)
  if (!state?.campaign_id || !feedback || (!active && !ready)) return null

  const eligible = Math.min(feedback.eligible_records, feedback.threshold)
  const target = feedback.threshold
  const remaining = Math.max(0, state.remaining_feedback ?? target - eligible)

  return (
    <section
      data-testid="human-loop-review-banner"
      className={`flex shrink-0 flex-col gap-2 border-b px-4 py-2.5 text-sm sm:flex-row sm:items-center sm:justify-between ${ready ? 'border-emerald-700/60 bg-emerald-950/35 text-emerald-100' : 'border-blue-700/60 bg-blue-950/35 text-blue-100'}`}
      aria-label="Human Loop review progress"
    >
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 font-medium">
          <span>Human Loop review</span>
          {state.model_version && <span className="truncate text-xs opacity-75">· {state.model_version}</span>}
        </div>
        <div className="mt-0.5 text-xs opacity-80">
          {ready
            ? `${target} / ${target} eligible · Feedback target reached ✓`
            : `${eligible} / ${target} eligible · ${remaining} remaining`}
        </div>
      </div>
      <button
        type="button"
        className="btn-secondary min-h-9 shrink-0 px-3 text-xs"
        onClick={() => navigate('/human-loop')}
      >
        Return to Human Loop →
      </button>
    </section>
  )
}
