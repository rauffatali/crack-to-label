import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import WorkflowStatusCard, { type WorkflowResponse } from '../components/miirag/WorkflowStatusCard'
import { allowAnnotatorEntry } from '../lib/annotatorEntryIntent'
import { clearWebSession, loadWebSession } from '../lib/sessionPersistence'
import { useStore } from '../store'
import SetupPage from './SetupPage'

function ChoiceCard({ title, description, actionLabel, onClick, primary = false, disabled = false, disabledReason }: { title: string; description: string; actionLabel: string; onClick: () => void; primary?: boolean; disabled?: boolean; disabledReason?: string }) {
  return (
    <section className={`flex min-h-[180px] min-w-0 flex-col rounded-xl border p-5 ${primary ? 'border-blue-600/60 bg-blue-950/20' : 'border-gray-700 bg-gray-800/60'}`}>
      <h2 className="text-lg font-semibold text-gray-100">{title}</h2>
      <p className="mt-2 flex-1 text-sm leading-6 text-gray-400">{description}</p>
      {disabled && disabledReason && <p className="mt-3 text-xs leading-5 text-amber-300">{disabledReason}</p>}
      <button type="button" className={primary ? 'btn-primary mt-5 min-h-11 w-full' : 'btn-secondary mt-5 min-h-11 w-full'} onClick={onClick} disabled={disabled} title={disabled ? disabledReason : undefined}>{actionLabel} →</button>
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

function datasetDisplayName(path: string): string {
  const normalized = path.replace(/[\\/]+$/, '')
  if (!normalized) return 'Loaded dataset'
  const parts = normalized.split(/[\\/]/).filter(Boolean)
  return parts[parts.length - 1] ?? 'Loaded dataset'
}

export default function SetupEntryPage({ backendReady = true, backendInstanceId = null }: { backendReady?: boolean; backendInstanceId?: string | null }) {
  const navigate = useNavigate()
  const images = useStore((state) => state.images)
  const datasetVersion = useStore((state) => state.datasetVersion)
  const dirty = useStore((state) => state.dirtyAnnotations)
  const saving = useStore((state) => state.savingAnnotations)
  const preview = useStore((state) => state.samPreview)
  const addToast = useStore((state) => state.addToast)
  const [switchDataset, setSwitchDataset] = useState(false)
  const switchStartDatasetVersionRef = useRef<number | null>(null)
  const [removing, setRemoving] = useState(false)
  const [workflow, setWorkflow] = useState<WorkflowResponse | null>(null)
  const session = loadWebSession()
  const hasActiveDataset = images.length > 0
  const hasActiveAnnotationSession = hasActiveDataset && session?.lastImageId != null

  useEffect(() => {
    if (!switchDataset || switchStartDatasetVersionRef.current === null) return
    if (datasetVersion !== switchStartDatasetVersionRef.current) {
      switchStartDatasetVersionRef.current = null
      setSwitchDataset(false)
    }
  }, [datasetVersion, switchDataset])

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
  const removeBlocked = annotationSafetyLocksDataset || Boolean(workflow && ['TRAINING_IN_PROGRESS', 'CANDIDATE_READY', 'DECISION_REQUIRED'].includes(workflow.state))
  const removeReason = annotationSafetyLocksDataset
    ? 'Save or cancel annotation edits and previews before removing the dataset.'
    : removeBlocked
      ? 'Cancel the current frozen Trainer/candidate cycle before removing the dataset.'
      : undefined

  if (!hasActiveDataset || switchDataset) {
    return <div className="h-full min-h-0 overflow-y-auto bg-gray-900">{hasActiveDataset && <div className="mx-auto max-w-xl px-4 pt-5"><button className="btn-secondary" type="button" onClick={() => { switchStartDatasetVersionRef.current = null; setSwitchDataset(false) }}>← Keep current dataset</button></div>}<SetupPage backendReady={backendReady} backendInstanceId={backendInstanceId} /></div>
  }

  const trainerDestination = workflow?.state === 'TRAINING_IN_PROGRESS' ? workflow.destination : '/trainer'
  const trainerActionLabel = workflow?.state === 'TRAINING_IN_PROGRESS' ? workflow.action_label : 'Open Trainer'
  const reviewInProgress = workflow?.state === 'REVIEW_IN_PROGRESS'
  const activeDatasetPath = session?.datasetPath?.trim() || workflow?.dataset_path?.trim() || ''
  const activeDatasetName = datasetDisplayName(activeDatasetPath)

  const enterStandardAnnotator = () => {
    allowAnnotatorEntry('standard')
    navigate('/annotate')
  }

  const removeCurrentDataset = async () => {
    if (removing || removeBlocked) return
    const confirmed = window.confirm(
      'Remove the current dataset from this app?\n\n'
      + 'Any active Human Loop review/campaign will be cancelled safely. The backend dataset session, browser resume state and machine-local dataset binding will be cleared.\n\n'
      + 'Dataset files, annotations, feedback, models, Trainer runs and audit files will NOT be deleted.',
    )
    if (!confirmed) return

    setRemoving(true)
    try {
      const response = await fetch(`${workflowApiBase()}/dataset/detach`, {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: JSON.stringify({
          cancel_human_loop_review: true,
          reason: 'Dataset removed by user from Setup',
        }),
      })
      const payload = await response.json().catch(() => null) as { detail?: unknown; message?: unknown } | null
      if (!response.ok) {
        throw new Error(typeof payload?.detail === 'string' ? payload.detail : `Dataset removal failed (${response.status}).`)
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
      addToast(caught instanceof Error ? caught.message : 'Dataset removal failed.', 'error', 7000)
      setRemoving(false)
    }
  }

  const standardDescription = reviewInProgress
    ? 'A Human Loop review is active. Continue or cancel that review before returning to normal annotation.'
    : hasActiveAnnotationSession
      ? 'Resume the Annotator exactly where you left off. This opens normal annotation without starting a Human Loop campaign.'
      : 'Open Annotator normally. No Human Loop review session is started and no feedback campaign is required.'
  const standardActionLabel = hasActiveAnnotationSession ? 'Resume annotation' : 'Open Annotator'

  return (
    <div className="h-full min-h-0 overflow-y-auto bg-gray-900 text-gray-100">
      <main className="mx-auto max-w-5xl space-y-5 px-4 py-7 sm:px-6 lg:py-10">
        <header>
          <div className="text-xs font-semibold uppercase tracking-[0.16em] text-blue-300">Setup · Project entry</div>
          <h1 className="mt-2 text-2xl font-bold tracking-tight">What would you like to do?</h1>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-gray-400">Setup owns the dataset. Choose annotation/review work or training; Human Loop is a review mode around the existing Annotator, not a parallel annotation application.</p>
        </header>

        <section className="rounded-xl border border-gray-700 bg-gray-800/30 p-4 sm:p-5" aria-labelledby="dataset-heading">
          <div className="text-xs font-semibold uppercase tracking-[0.14em] text-blue-300">Dataset</div>
          <h2 id="dataset-heading" className="mt-1 text-lg font-semibold">Current dataset</h2>
          <p className="mt-1 text-sm text-gray-400">This dataset is currently loaded in Setup and shared by Annotator, Human Loop, and Trainer.</p>

          <div className="mt-4 flex flex-col gap-4 rounded-xl border border-gray-700 bg-gray-900/35 p-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="min-w-0">
              <div className="text-[11px] font-semibold uppercase tracking-[0.14em] text-gray-500">Dataset name</div>
              <div className="mt-1 text-base font-semibold text-gray-100">{activeDatasetName}</div>
              <div className="mt-3 text-[11px] font-semibold uppercase tracking-[0.14em] text-gray-500">Path</div>
              <div className="mt-1 break-all font-mono text-xs text-gray-400" title={activeDatasetPath}>{activeDatasetPath || 'Dataset path unavailable'}</div>
            </div>
            <div className="flex shrink-0 flex-wrap gap-2 sm:flex-col sm:items-stretch">
              <button type="button" className="btn-secondary min-h-11 min-w-36" onClick={() => { switchStartDatasetVersionRef.current = datasetVersion; setSwitchDataset(true) }} disabled={datasetSwitchBlocked || removing} title={datasetSwitchReason}>Change dataset</button>
              <button type="button" className="min-h-11 min-w-36 rounded-md border border-red-800/70 bg-red-950/20 px-4 text-sm font-medium text-red-200 transition hover:border-red-600 hover:bg-red-950/35 disabled:cursor-not-allowed disabled:opacity-60" onClick={() => void removeCurrentDataset()} disabled={removeBlocked || removing} title={removeReason}>{removing ? 'Removing…' : 'Remove dataset'}</button>
            </div>
          </div>
        </section>

        <section className="rounded-xl border border-gray-700 bg-gray-800/30 p-4 sm:p-5" aria-labelledby="annotation-review-heading">
          <div className="mb-4">
            <div className="text-xs font-semibold uppercase tracking-[0.14em] text-blue-300">Annotate or review</div>
            <h2 id="annotation-review-heading" className="mt-1 text-lg font-semibold">Choose how this dataset should open</h2>
            <p className="mt-1 text-sm text-gray-400">Normal annotation and Human Loop review share the same Annotator. Pick the mode that matches what you want to do now.</p>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <section className={`flex min-h-[210px] flex-col rounded-xl border p-5 ${reviewInProgress ? 'border-gray-700 bg-gray-900/40' : 'border-emerald-800/60 bg-emerald-950/15'}`}>
              <div className="text-[11px] font-semibold uppercase tracking-[0.14em] text-emerald-300">Standard annotation</div>
              <h3 className="mt-1 text-base font-semibold text-gray-100">{hasActiveAnnotationSession ? 'Resume where you left off' : 'Open Annotator'}</h3>
              {hasActiveAnnotationSession && session?.datasetPath && <div className="mt-1 truncate text-xs text-gray-500" title={session.datasetPath}>{session.datasetPath}</div>}
              <p className="mt-2 flex-1 text-sm leading-6 text-gray-400">{standardDescription}</p>
              <button type="button" className="btn-primary mt-4 min-h-11 w-full" onClick={enterStandardAnnotator} disabled={reviewInProgress || removing} title={reviewInProgress ? 'Finish or cancel the active Human Loop review first.' : undefined}>{standardActionLabel} →</button>
            </section>

            <div className="min-w-0 [&>section]:h-full [&>section]:min-h-[210px] [&>section>div]:h-full [&>section>div]:flex-col [&>section>div]:items-stretch sm:[&>section>div]:flex-col sm:[&>section>div]:items-stretch [&>section>div>div:first-child]:flex-1 [&>section>div>div:last-child]:mt-auto [&>section>div>div:last-child]:pt-4 [&>section>div>div:last-child>button:first-child]:w-full">
              {workflow?.human_loop_enabled ? (
                <WorkflowStatusCard compact hideWhenUnavailable onWorkflowChange={setWorkflow} pollIntervalMs={0} />
              ) : (
                <section className="flex min-h-[210px] flex-col rounded-xl border border-amber-700/60 bg-amber-950/15 p-5">
                  <div className="text-[11px] font-semibold uppercase tracking-[0.14em] text-amber-300">Human Loop review</div>
                  <h3 className="mt-1 text-base font-semibold">Human Loop is not configured</h3>
                  <p className="mt-2 flex-1 text-sm leading-6 text-gray-400">Configure Human Loop before starting a model-bound feedback review.</p>
                  <button type="button" className="btn-primary mt-4 min-h-11 w-full" onClick={() => navigate('/human-loop')} disabled={removing}>Configure Human Loop →</button>
                </section>
              )}
            </div>
          </div>
        </section>

        <ChoiceCard title="Train a model" description="Create a baseline, run an experiment, reuse a prepared snapshot, or continue the exact frozen Human Loop handoff. Trainer remains the only training workspace." actionLabel={trainerActionLabel} onClick={() => navigate(trainerDestination)} disabled={removing} />

        {datasetSwitchBlocked && datasetSwitchReason && <p className="text-center text-xs text-amber-300">Dataset switching is locked: {datasetSwitchReason}</p>}
        {removeBlocked && removeReason && <p className="text-center text-xs text-amber-300">Dataset removal is locked: {removeReason}</p>}
        <p className="text-center text-xs text-gray-600">Remove clears only the app binding. Dataset files and MIIRAG/Trainer evidence stay on disk.</p>
      </main>
    </div>
  )
}
