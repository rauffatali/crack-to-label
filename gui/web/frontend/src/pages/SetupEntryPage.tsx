import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { ensureActiveMiiragModelLoaded, miiragErrorMessage } from '../api/miirag'
import WorkflowStatusCard, { type WorkflowResponse } from '../components/miirag/WorkflowStatusCard'
import { allowAnnotatorEntry } from '../lib/annotatorEntryIntent'
import { ensureAnnotatorResumeAlignment } from '../lib/annotatorResumeAlignment'
import { clearWebSession, loadWebSession } from '../lib/sessionPersistence'
import { useStore } from '../store'
import SetupPage from './SetupPage'

/**
 * Renders a choice card with descriptive content and an optional action button.
 *
 * @param primary - Applies the primary visual style when enabled.
 * @param disabled - Disables the action button.
 * @param disabledReason - Explains why the action is unavailable.
 * @param hideAction - Omits the action button when enabled.
 */
function ChoiceCard({ title, description, actionLabel, onClick, primary = false, disabled = false, disabledReason, hideAction = false }: { title: string; description: string; actionLabel: string; onClick: () => void; primary?: boolean; disabled?: boolean; disabledReason?: string; hideAction?: boolean }) {
  return (
    <section className={`flex min-h-[180px] min-w-0 flex-col rounded-xl border p-5 ${primary ? 'border-blue-600/60 bg-blue-950/20' : 'border-gray-700 bg-gray-800/60'}`}>
      <h2 className="text-lg font-semibold text-gray-100">{title}</h2>
      <p className="mt-2 flex-1 text-sm leading-6 text-gray-400">{description}</p>
      {disabled && disabledReason && <p className="mt-3 text-xs leading-5 text-amber-300">{disabledReason}</p>}
      {!hideAction && <button type="button" className={primary ? 'btn-primary mt-5 min-h-11 w-full' : 'btn-secondary mt-5 min-h-11 w-full'} onClick={onClick} disabled={disabled} title={disabled ? disabledReason : undefined}>{actionLabel} →</button>}
    </section>
  )
}

function workflowApiBase(): string {
  const injected = (globalThis as unknown as { window?: { ctl?: { apiBase?: unknown } } })?.window?.ctl?.apiBase
  if (typeof injected === 'string' && injected.trim()) return injected.trim()
  const envBase = (import.meta as unknown as { env?: { VITE_API_BASE?: unknown } })?.env?.VITE_API_BASE
  if (typeof envBase === 'string' && envBase.trim()) return envBase.trim()
  return '/api'
}

async function startHumanLoopReview(): Promise<void> {
  const expectedDatasetPath = await ensureAnnotatorResumeAlignment()
  if (!expectedDatasetPath) {
    throw new Error('The Setup dataset is unavailable for Human Loop review.')
  }
  const response = await fetch(`${workflowApiBase()}/miirag/review-session/start`, {
    method: 'POST',
    headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
    body: JSON.stringify({ expected_dataset_path: expectedDatasetPath }),
  })
  if (!response.ok) {
    let detail = `Human Loop review could not start (${response.status}).`
    try {
      const payload = await response.json() as { detail?: unknown }
      if (typeof payload.detail === 'string' && payload.detail.trim()) detail = payload.detail
    } catch { /* HTTP fallback is enough. */ }
    throw new Error(detail)
  }
  await ensureActiveMiiragModelLoaded()
}

/**
 * Provides the project entry screen for annotation, Human Loop review, training, and dataset management.
 *
 * @param backendReady - Whether the backend is available for workflow operations.
 * @param backendInstanceId - Identifier for the active backend instance.
 */
export default function SetupEntryPage({ backendReady = true, backendInstanceId = null }: { backendReady?: boolean; backendInstanceId?: string | null }) {
  const navigate = useNavigate()
  const images = useStore((state) => state.images)
  const dirty = useStore((state) => state.dirtyAnnotations)
  const saving = useStore((state) => state.savingAnnotations)
  const preview = useStore((state) => state.samPreview)
  const addToast = useStore((state) => state.addToast)
  const [switchDataset, setSwitchDataset] = useState(false)
  const [reviewChoicesOpen, setReviewChoicesOpen] = useState(false)
  const [reviewStarting, setReviewStarting] = useState(false)
  const [detaching, setDetaching] = useState(false)
  const [workflow, setWorkflow] = useState<WorkflowResponse | null>(null)
  const session = loadWebSession()
  const hasActiveDataset = images.length > 0
  const hasActiveAnnotationSession = hasActiveDataset && session?.lastImageId != null

  useEffect(() => {
    if (!hasActiveDataset || !backendReady) return
    let active = true
    let inFlight = false
    const refresh = async () => {
      if (inFlight || document.visibilityState !== 'visible') return
      inFlight = true
      try {
        const response = await fetch(`${workflowApiBase()}/miirag/workflow-state`, { headers: { Accept: 'application/json' } })
        if (!response.ok) return
        const next = await response.json() as WorkflowResponse
        if (active) setWorkflow(next)
      } catch { /* Setup remains usable while workflow status reconnects. */ }
      finally { inFlight = false }
    }
    void refresh()
    const timer = window.setInterval(() => { void refresh() }, 10000)
    const onVisibility = () => { if (document.visibilityState === 'visible') void refresh() }
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      active = false
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [backendReady, backendInstanceId, hasActiveDataset])

  const lifecycleLocksDataset = Boolean(workflow && ['FEEDBACK_READY', 'TRAINING_IN_PROGRESS', 'CANDIDATE_READY', 'DECISION_REQUIRED'].includes(workflow.state))
  const annotationSafetyLocksDataset = dirty || saving || Boolean(preview)
  const datasetSwitchBlocked = lifecycleLocksDataset || annotationSafetyLocksDataset
  const datasetSwitchReason = annotationSafetyLocksDataset ? 'Save or cancel annotation edits and previews before changing the dataset.' : lifecycleLocksDataset ? 'Finish the frozen feedback/training/candidate cycle before changing the dataset.' : undefined
  const detachBlocked = annotationSafetyLocksDataset || Boolean(workflow && ['TRAINING_IN_PROGRESS', 'CANDIDATE_READY', 'DECISION_REQUIRED'].includes(workflow.state))
  const detachReason = annotationSafetyLocksDataset
    ? 'Save or cancel annotation edits and previews before detaching the dataset.'
    : detachBlocked
      ? 'Cancel the current frozen Trainer/candidate cycle before detaching the dataset.'
      : undefined

  if (!hasActiveDataset || switchDataset) {
    return <div className="h-full min-h-0 overflow-y-auto bg-gray-900">{hasActiveDataset && <div className="mx-auto max-w-xl px-4 pt-5"><button className="btn-secondary" type="button" onClick={() => setSwitchDataset(false)}>← Keep current dataset</button></div>}<SetupPage backendReady={backendReady} backendInstanceId={backendInstanceId} /></div>
  }

  const trainerDestination = workflow?.state === 'TRAINING_IN_PROGRESS' ? workflow.destination : '/trainer'
  const trainerActionLabel = workflow?.state === 'TRAINING_IN_PROGRESS' ? workflow.action_label : 'Open Trainer'
  const reviewInProgress = workflow?.state === 'REVIEW_IN_PROGRESS'
  const annotatorActionLabel = reviewInProgress ? 'Continue reviewing' : 'Choose review mode'
  const humanLoopActionLabel = !workflow?.human_loop_enabled ? 'Configure Human Loop' : workflow?.state === 'READY_FOR_REVIEW' ? 'Start Human Loop review' : ['REVIEW_IN_PROGRESS', 'FEEDBACK_READY', 'TRAINING_IN_PROGRESS', 'CANDIDATE_READY', 'DECISION_REQUIRED'].includes(workflow?.state ?? '') ? 'Continue Human Loop' : 'Open Human Loop'

  const enterAnnotator = (intent: 'standard' | 'human-loop') => {
    allowAnnotatorEntry(intent)
    navigate('/annotate')
  }

  const resumeActiveSession = () => {
    if (!reviewInProgress) {
      enterAnnotator('standard')
      return
    }
    void (async () => {
      setReviewStarting(true)
      try {
        await startHumanLoopReview()
        enterAnnotator('human-loop')
      } catch (caught) {
        addToast(miiragErrorMessage(caught), 'error', 6500)
      } finally { setReviewStarting(false) }
    })()
  }

  const openAnnotateOrReview = () => {
    if (reviewInProgress) return
    setReviewChoicesOpen((current) => !current)
  }

  const openHumanLoopReview = async () => {
    if (!workflow?.human_loop_enabled || workflow.state !== 'READY_FOR_REVIEW') {
      navigate('/human-loop')
      return
    }
    setReviewStarting(true)
    try {
      await startHumanLoopReview()
      addToast('Human Loop review started with the verified active model.', 'success', 3500)
      enterAnnotator('human-loop')
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6500)
    } finally { setReviewStarting(false) }
  }

  const detachCurrentDataset = async () => {
    if (detaching || detachBlocked) return
    const confirmed = window.confirm(
      'Detach the current dataset from this app?\n\n'
      + 'Any active Human Loop review/campaign will be cancelled safely. The backend dataset session, browser resume state and machine-local dataset binding will be cleared.\n\n'
      + 'Images, annotations, feedback, models, Trainer runs and audit files will NOT be deleted.',
    )
    if (!confirmed) return

    setDetaching(true)
    try {
      const response = await fetch(`${workflowApiBase()}/dataset/detach`, {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: JSON.stringify({
          cancel_human_loop_review: true,
          reason: 'Dataset detached by user from Setup',
        }),
      })
      const payload = await response.json().catch(() => null) as { detail?: unknown; message?: unknown } | null
      if (!response.ok) {
        throw new Error(typeof payload?.detail === 'string' ? payload.detail : `Dataset detach failed (${response.status}).`)
      }
      clearWebSession()
      try {
        window.sessionStorage.removeItem('miiragTrainerHandoff')
        window.sessionStorage.removeItem('miiragCandidatePreview')
      } catch {
        // Browser storage is only a cache; backend detachment is authoritative.
      }
      window.location.assign('/setup')
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 7000)
      setDetaching(false)
    }
  }

  return (
    <div className="h-full min-h-0 overflow-y-auto bg-gray-900 text-gray-100">
      <main className="mx-auto max-w-5xl space-y-5 px-4 py-7 sm:px-6 lg:py-10">
        <header className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
          <div><div className="text-xs font-semibold uppercase tracking-[0.16em] text-blue-300">Setup · Project entry</div><h1 className="mt-2 text-2xl font-bold tracking-tight">What would you like to do?</h1><p className="mt-2 max-w-3xl text-sm leading-6 text-gray-400">Setup owns the dataset. Choose annotation/review work or training; Human Loop is a review mode around the existing Annotator, not a parallel annotation application.</p></div>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-secondary min-h-11" onClick={() => setSwitchDataset(true)} disabled={datasetSwitchBlocked || reviewStarting || detaching} title={datasetSwitchReason}>Change dataset</button>
            <button type="button" className="min-h-11 rounded-md border border-red-800/70 bg-red-950/20 px-4 text-sm font-medium text-red-200 transition hover:border-red-600 hover:bg-red-950/35 disabled:cursor-not-allowed disabled:opacity-60" onClick={() => void detachCurrentDataset()} disabled={detachBlocked || reviewStarting || detaching} title={detachReason}>{detaching ? 'Detaching…' : 'Detach dataset'}</button>
          </div>
        </header>

        {hasActiveAnnotationSession && <section className="rounded-xl border border-emerald-800/60 bg-emerald-950/15 p-4"><div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between"><div className="min-w-0"><div className="text-[11px] font-semibold uppercase tracking-[0.14em] text-emerald-300">Active annotation session</div><div className="mt-1 text-base font-semibold">Resume where you left off</div>{session?.datasetPath && <div className="mt-1 truncate text-xs text-gray-400" title={session.datasetPath}>{session.datasetPath}</div>}<p className="mt-2 text-sm text-gray-400">{reviewInProgress ? 'A Human Loop review is active. Continue it from the workflow card below so there is one authoritative review action.' : 'An image was already opened in Annotator. Resume directly, or choose a different review mode below.'}</p></div>{!reviewInProgress && <button type="button" className="btn-primary min-h-11 shrink-0 px-5" onClick={resumeActiveSession} disabled={reviewStarting}>Resume annotation →</button>}</div></section>}

        {workflow?.human_loop_enabled && <WorkflowStatusCard hideWhenUnavailable onWorkflowChange={setWorkflow} pollIntervalMs={0} />}

        <div className="grid gap-4 md:grid-cols-2">
          <ChoiceCard title="Annotate or review" description={reviewInProgress ? 'Human Loop review is already active. Use the workflow action above to continue the same model-bound review session.' : 'Use the existing Annotator for normal annotation, or enter it with a Human Loop review campaign that captures feedback against the active model.'} actionLabel={reviewStarting ? 'Preparing review…' : annotatorActionLabel} onClick={openAnnotateOrReview} disabled={reviewStarting || detaching} hideAction={reviewInProgress} primary={!reviewInProgress && (workflow?.state === 'READY_FOR_REVIEW' || !workflow?.human_loop_enabled)} />
          <ChoiceCard title="Train a model" description="Create a baseline, run an experiment, reuse a prepared snapshot, or continue the exact frozen Human Loop handoff. Trainer remains the only training workspace." actionLabel={trainerActionLabel} onClick={() => navigate(trainerDestination)} disabled={reviewStarting || detaching} />
        </div>

        {reviewChoicesOpen && !reviewInProgress && <section className="rounded-xl border border-blue-700/50 bg-blue-950/10 p-5" aria-label="Annotate or review mode"><div className="flex items-start justify-between gap-4"><div><div className="text-xs font-semibold uppercase tracking-[0.14em] text-blue-300">Annotate or review</div><h2 className="mt-1 text-lg font-semibold">Choose how this dataset should open</h2></div><button type="button" className="btn-ghost text-gray-400" onClick={() => setReviewChoicesOpen(false)} aria-label="Close review mode choices">✕</button></div><div className="mt-4 grid gap-3 sm:grid-cols-2">
          <button type="button" className="rounded-xl border border-gray-700 bg-gray-900/50 p-4 text-left transition hover:border-gray-500 hover:bg-gray-800/70 disabled:cursor-not-allowed disabled:opacity-60" onClick={() => enterAnnotator('standard')} disabled={reviewStarting || detaching}><div className="font-semibold text-gray-100">Standard annotation</div><p className="mt-1 text-xs leading-5 text-gray-400">Open Annotator normally. No Human Loop review session is started and no feedback campaign is required.</p><div className="mt-3 text-sm font-medium text-blue-300">Open Annotator →</div></button>
          <button type="button" className="rounded-xl border border-blue-600/60 bg-blue-950/25 p-4 text-left transition hover:border-blue-400 hover:bg-blue-950/40 disabled:cursor-not-allowed disabled:opacity-60" onClick={() => void openHumanLoopReview()} disabled={reviewStarting || detaching}><div className="font-semibold text-gray-100">Annotation with Human Loop</div><p className="mt-1 text-xs leading-5 text-gray-400">Configure or continue the model-bound review campaign, verify the exact active checkpoint, then review predictions in the unchanged Annotator.</p><div className="mt-3 text-sm font-medium text-blue-300">{reviewStarting ? 'Preparing verified model…' : `${humanLoopActionLabel} →`}</div></button>
        </div></section>}

        {datasetSwitchBlocked && datasetSwitchReason && <p className="text-center text-xs text-amber-300">Dataset switching is locked: {datasetSwitchReason}</p>}
        {detachBlocked && detachReason && <p className="text-center text-xs text-amber-300">Dataset detaching is locked: {detachReason}</p>}
        <p className="text-center text-xs text-gray-600">Detach clears only the app binding. Dataset files and MIIRAG/Trainer evidence stay on disk.</p>
      </main>
    </div>
  )
}