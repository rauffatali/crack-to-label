import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { ensureActiveMiiragModelLoaded } from '../../api/miirag'
import { allowAnnotatorEntry } from '../../lib/annotatorEntryIntent'
import { ensureAnnotatorResumeAlignment } from '../../lib/annotatorResumeAlignment'
import { loadWebSession } from '../../lib/sessionPersistence'
import { TRAINER_RESYNC_EVENT } from '../../lib/trainerSync'

type WorkflowState =
  | 'NOT_CONFIGURED'
  | 'NEEDS_BASELINE'
  | 'READY_FOR_REVIEW'
  | 'REVIEW_IN_PROGRESS'
  | 'FEEDBACK_READY'
  | 'TRAINING_IN_PROGRESS'
  | 'CANDIDATE_READY'
  | 'DECISION_REQUIRED'

export type WorkflowResponse = {
  schema_version: number
  state: WorkflowState
  title: string
  description: string
  action: string
  action_label: string
  destination: string
  dataset_available: boolean
  dataset_loaded: boolean
  dataset_path: string | null
  human_loop_enabled: boolean
  active_model_id: string | null
  candidate_model_id: string | null
  feedback_count: number
  feedback_target: number
  review_session?: Record<string, unknown> | null
  training_run_id: string | null
  training_run_status: string | null
  pending_handoff: Record<string, unknown> | null
  campaign_id?: string | null
  campaign_dataset_count?: number
  campaign_remaining?: number
  campaign_current_dataset_compatible?: boolean | null
  campaign_current_dataset_enrolled?: boolean
}

export type WorkflowActionHandler = (
  workflow: WorkflowResponse,
) => void | Promise<void>

const HANDOFF_STORAGE_KEY = 'miiragTrainerHandoff'

function resolveApiBase(): string {
  const injected = (globalThis as unknown as { window?: { ctl?: { apiBase?: unknown } } })?.window?.ctl?.apiBase
  if (typeof injected === 'string' && injected.trim()) return injected.trim()
  const envBase = (import.meta as unknown as { env?: { VITE_API_BASE?: unknown } })?.env?.VITE_API_BASE
  if (typeof envBase === 'string' && envBase.trim()) return envBase.trim()
  return '/api'
}

function synchronizeHandoffCache(workflow: WorkflowResponse): void {
  try {
    const handoff = workflow.pending_handoff
    const handoffId = typeof handoff?.handoff_id === 'string' ? handoff.handoff_id.trim() : ''
    const status = String(handoff?.status ?? '').trim().toLowerCase()
    if (handoffId && !['cancelled', 'candidate_registered'].includes(status)) {
      window.sessionStorage.setItem(HANDOFF_STORAGE_KEY, JSON.stringify(handoff))
      return
    }
    window.sessionStorage.removeItem(HANDOFF_STORAGE_KEY)
  } catch {
    // Browser storage is only a cache; backend workflow state remains authoritative.
  }
}

function stateClasses(state: WorkflowState): string {
  if (state === 'DECISION_REQUIRED') return 'border-violet-700/60 bg-violet-950/20 text-violet-100'
  if (state === 'CANDIDATE_READY' || state === 'FEEDBACK_READY') return 'border-emerald-700/60 bg-emerald-950/20 text-emerald-100'
  if (state === 'TRAINING_IN_PROGRESS' || state === 'REVIEW_IN_PROGRESS') return 'border-blue-700/60 bg-blue-950/20 text-blue-100'
  if (state === 'NEEDS_BASELINE' || state === 'NOT_CONFIGURED') return 'border-amber-700/60 bg-amber-950/20 text-amber-100'
  return 'border-gray-700 bg-gray-800/60 text-gray-100'
}

function humanStateLabel(state: WorkflowState): string {
  const labels: Record<WorkflowState, string> = {
    NOT_CONFIGURED: 'Not configured',
    NEEDS_BASELINE: 'Needs baseline',
    READY_FOR_REVIEW: 'Ready for review',
    REVIEW_IN_PROGRESS: 'Review in progress',
    FEEDBACK_READY: 'Feedback ready',
    TRAINING_IN_PROGRESS: 'Candidate training',
    CANDIDATE_READY: 'Candidate ready',
    DECISION_REQUIRED: 'Decision required',
  }
  return labels[state]
}

function frozenCycleCancellationAvailable(state: WorkflowState): boolean {
  return state === 'TRAINING_IN_PROGRESS' || state === 'CANDIDATE_READY' || state === 'DECISION_REQUIRED'
}

function reviewCancellationAvailable(workflow: WorkflowResponse): boolean {
  if (!workflow.campaign_id && !workflow.review_session) return false
  return workflow.state === 'READY_FOR_REVIEW'
    || workflow.state === 'REVIEW_IN_PROGRESS'
    || workflow.state === 'FEEDBACK_READY'
}

export default function WorkflowStatusCard({
  compact = false,
  hideWhenUnavailable = false,
  actionHandlers = {},
  onWorkflowChange,
  pollIntervalMs = 12000,
}: {
  compact?: boolean
  hideWhenUnavailable?: boolean
  actionHandlers?: Readonly<Record<string, WorkflowActionHandler | undefined>>
  onWorkflowChange?: (workflow: WorkflowResponse) => void
  /** Set to 0 when the owning page already refreshes workflow state. */
  pollIntervalMs?: number
}) {
  const navigate = useNavigate()
  const [workflow, setWorkflow] = useState<WorkflowResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(false)
  const [actionBusy, setActionBusy] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [actionNotice, setActionNotice] = useState<string | null>(null)
  const refreshInFlight = useRef<Promise<void> | null>(null)

  const refresh = useCallback((): Promise<void> => {
    if (refreshInFlight.current) return refreshInFlight.current
    const request = (async () => {
      try {
        const response = await fetch(`${resolveApiBase()}/miirag/workflow-state`, {
          headers: { Accept: 'application/json' },
        })
        if (!response.ok) throw new Error(`Workflow request failed (${response.status})`)
        const next = await response.json() as WorkflowResponse
        synchronizeHandoffCache(next)
        setWorkflow(next)
        onWorkflowChange?.(next)
        setError(false)
      } catch {
        setError(true)
      } finally {
        setLoading(false)
      }
    })()
    refreshInFlight.current = request
    void request.finally(() => {
      if (refreshInFlight.current === request) refreshInFlight.current = null
    })
    return request
  }, [onWorkflowChange])

  useEffect(() => {
    void refresh()
    if (pollIntervalMs <= 0) return undefined
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') void refresh()
    }, Math.max(1000, pollIntervalMs))
    const onVisibility = () => {
      if (document.visibilityState === 'visible') void refresh()
    }
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [pollIntervalMs, refresh])
  useEffect(() => {
    const onResync = () => { void refresh() }
    window.addEventListener(TRAINER_RESYNC_EVENT, onResync)
    return () => window.removeEventListener(TRAINER_RESYNC_EVENT, onResync)
  }, [refresh])

  if (loading) {
    return compact ? null : <div className="rounded-xl border border-gray-700 bg-gray-800/50 p-4 text-sm text-gray-400">Loading project workflow…</div>
  }
  if (error || !workflow) return null
  if (hideWhenUnavailable && !workflow.dataset_available) return null

  const feedbackText = workflow.feedback_target > 0 && workflow.active_model_id
    ? `${workflow.feedback_count} / ${workflow.feedback_target} reviews`
    : null
  const campaignText = workflow.campaign_id
    ? `Campaign ${workflow.campaign_id} · ${workflow.campaign_dataset_count ?? 0} dataset${(workflow.campaign_dataset_count ?? 0) === 1 ? '' : 's'} · ${workflow.campaign_remaining ?? 0} remaining`
    : null
  const currentDatasetCampaignState = workflow.campaign_id
    ? workflow.campaign_current_dataset_enrolled
      ? 'Current dataset enrolled'
      : workflow.campaign_current_dataset_compatible === false
        ? 'Current dataset incompatible'
        : 'Current dataset compatible · enroll before review'
    : null
  const cancellationRequested = String(workflow.pending_handoff?.status ?? '') === 'cancellation_requested'
  const canCancelFrozenCycle = frozenCycleCancellationAvailable(workflow.state)
  const canCancelReview = reviewCancellationAvailable(workflow)
  const canCancelCurrent = canCancelFrozenCycle || canCancelReview

  const runAction = async () => {
    if (actionBusy) return
    setActionError(null)
    setActionNotice(null)
    const ownerHandler = actionHandlers[workflow.action]
    if (ownerHandler) {
      setActionBusy(true)
      try {
        await ownerHandler(workflow)
        await refresh()
      } catch (caught) {
        setActionError(caught instanceof Error ? caught.message : 'The workflow action could not be completed.')
      } finally {
        setActionBusy(false)
      }
      return
    }
    const reviewAction = workflow.action === 'start_review' || workflow.action === 'continue_review'
    if (!reviewAction) {
      navigate(workflow.destination)
      return
    }
    setActionBusy(true)
    try {
      // Reconcile the Setup-owned browser dataset with the process-local backend
      // before mutating campaign/session state. This prevents a stale Trainer or
      // restarted backend dataset from receiving Human Loop feedback.
      await ensureAnnotatorResumeAlignment()
      const expectedDatasetPath = loadWebSession()?.datasetPath ?? null
      const response = await fetch(`${resolveApiBase()}/miirag/review-session/start`, {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: JSON.stringify({ expected_dataset_path: expectedDatasetPath }),
      })
      if (!response.ok) {
        const payload = await response.json().catch(() => null) as { detail?: unknown } | null
        throw new Error(typeof payload?.detail === 'string' ? payload.detail : `Review session could not start (${response.status}).`)
      }
      await ensureActiveMiiragModelLoaded()
      await refresh()
      allowAnnotatorEntry('human-loop')
      navigate('/annotate')
    } catch (caught) {
      setActionError(caught instanceof Error ? caught.message : 'Review session could not start.')
    } finally {
      setActionBusy(false)
    }
  }

  const cancelCurrentCycle = async () => {
    if (actionBusy || !canCancelCurrent || cancellationRequested) return
    const trainingWarning = workflow.state === 'TRAINING_IN_PROGRESS'
      ? '\n\nIf Trainer is still running, a safe cancellation will be requested first and the dataset will remain locked until the worker stops.'
      : ''
    const reviewWarning = canCancelReview
      ? '\n\nThe active review session and campaign will be closed. Existing feedback and audit evidence remain on disk.'
      : ''
    const confirmed = window.confirm(
      'Cancel current Human Loop work?\n\nThe current active model will remain unchanged.'
      + reviewWarning
      + trainingWarning,
    )
    if (!confirmed) return

    setActionBusy(true)
    setActionError(null)
    setActionNotice(null)
    try {
      const endpoint = canCancelReview
        ? `${resolveApiBase()}/miirag/workflow/cancel-review`
        : `${resolveApiBase()}/miirag/workflow/cancel-cycle`
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: 'Cancelled by user from Human Loop workflow' }),
      })
      const payload = await response.json().catch(() => null) as {
        detail?: unknown
        cancelled?: boolean
        cancellation_pending?: boolean
        message?: unknown
      } | null
      if (!response.ok) {
        throw new Error(typeof payload?.detail === 'string' ? payload.detail : `Human Loop cancellation failed (${response.status}).`)
      }
      const message = typeof payload?.message === 'string'
        ? payload.message
        : payload?.cancellation_pending
          ? 'Trainer cancellation was requested. Waiting for the worker to stop safely.'
          : 'Current Human Loop work cancelled.'
      setActionNotice(message)
      if (payload?.cancelled) {
        window.sessionStorage.removeItem(HANDOFF_STORAGE_KEY)
      }
      await refresh()
      window.dispatchEvent(new CustomEvent(TRAINER_RESYNC_EVENT))
      if (payload?.cancelled) {
        void ensureActiveMiiragModelLoaded().catch(() => undefined)
      }
    } catch (caught) {
      setActionError(caught instanceof Error ? caught.message : 'The current Human Loop work could not be cancelled.')
    } finally {
      setActionBusy(false)
    }
  }

  return (
    <section className={`min-w-0 rounded-xl border p-4 ${stateClasses(workflow.state)}`} aria-label="Project workflow status">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-[0.15em] opacity-70">Human Loop workflow</span>
            <span className="rounded-full border border-current/30 px-2 py-0.5 text-[11px] font-medium opacity-90">{humanStateLabel(workflow.state)}</span>
          </div>
          <h2 className={`${compact ? 'mt-1 text-base' : 'mt-1.5 text-lg'} font-semibold`}>{workflow.title}</h2>
          <p className="mt-1 max-w-3xl text-sm leading-5 opacity-80">{workflow.description}</p>
          {!compact && (
            <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs opacity-70">
              {workflow.active_model_id && <span>Active model: <strong className="font-medium">{workflow.active_model_id}</strong></span>}
              {feedbackText && <span>{feedbackText}</span>}
              {campaignText && <span>{campaignText}</span>}
              {currentDatasetCampaignState && <span>{currentDatasetCampaignState}</span>}
              {workflow.review_session && <span>Review session active</span>}
              {workflow.training_run_status && <span>Training: {workflow.training_run_status.replace(/_/g, ' ').toLowerCase()}</span>}
            </div>
          )}
          {actionNotice && <p className="mt-2 text-xs text-emerald-200">{actionNotice}</p>}
          {actionError && <p className="mt-2 text-xs text-red-200">{actionError}</p>}
        </div>
        <div className="flex shrink-0 flex-col gap-2 sm:items-stretch">
          <button
            type="button"
            className="btn-primary min-h-11 px-4"
            disabled={actionBusy}
            onClick={() => void runAction()}
          >
            {actionBusy ? 'Working…' : `${workflow.action_label} →`}
          </button>
          {canCancelCurrent && (
            <button
              type="button"
              className="min-h-10 rounded-md border border-red-800/70 bg-red-950/20 px-4 text-xs font-medium text-red-200 transition hover:border-red-600 hover:bg-red-950/35 disabled:cursor-not-allowed disabled:opacity-60"
              disabled={actionBusy || cancellationRequested}
              onClick={() => void cancelCurrentCycle()}
            >
              {cancellationRequested ? 'Cancellation requested' : canCancelReview ? 'Cancel current review' : 'Cancel current cycle'}
            </button>
          )}
        </div>
      </div>
    </section>
  )
}
