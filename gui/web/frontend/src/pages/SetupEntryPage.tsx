import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import WorkflowStatusCard, { type WorkflowResponse } from '../components/miirag/WorkflowStatusCard'
import { loadWebSession } from '../lib/sessionPersistence'
import { useStore } from '../store'
import SetupPage from './SetupPage'

function ChoiceCard({
  title,
  description,
  actionLabel,
  onClick,
  primary = false,
  disabled = false,
  disabledReason,
}: {
  title: string
  description: string
  actionLabel: string
  onClick: () => void
  primary?: boolean
  disabled?: boolean
  disabledReason?: string
}) {
  return (
    <section className={`flex min-h-[180px] min-w-0 flex-col rounded-xl border p-5 ${primary ? 'border-blue-600/60 bg-blue-950/20' : 'border-gray-700 bg-gray-800/60'}`}>
      <h2 className="text-lg font-semibold text-gray-100">{title}</h2>
      <p className="mt-2 flex-1 text-sm leading-6 text-gray-400">{description}</p>
      {disabled && disabledReason && <p className="mt-3 text-xs leading-5 text-amber-300">{disabledReason}</p>}
      <button
        type="button"
        className={primary ? 'btn-primary mt-5 min-h-11 w-full' : 'btn-secondary mt-5 min-h-11 w-full'}
        onClick={onClick}
        disabled={disabled}
        title={disabled ? disabledReason : undefined}
      >
        {actionLabel} →
      </button>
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

export default function SetupEntryPage({
  backendReady = true,
  backendInstanceId = null,
}: {
  backendReady?: boolean
  backendInstanceId?: string | null
}) {
  const navigate = useNavigate()
  const images = useStore((state) => state.images)
  const dirty = useStore((state) => state.dirtyAnnotations)
  const saving = useStore((state) => state.savingAnnotations)
  const preview = useStore((state) => state.samPreview)
  const [switchDataset, setSwitchDataset] = useState(false)
  const [workflow, setWorkflow] = useState<WorkflowResponse | null>(null)
  const session = loadWebSession()
  const hasActiveDataset = images.length > 0
  const hasActiveAnnotationSession = hasActiveDataset && session?.lastImageId != null

  useEffect(() => {
    if (!hasActiveDataset || !backendReady) return
    let active = true
    const refresh = async () => {
      try {
        const response = await fetch(`${workflowApiBase()}/miirag/workflow-state`, { headers: { Accept: 'application/json' } })
        if (!response.ok) return
        const next = await response.json() as WorkflowResponse
        if (active) setWorkflow(next)
      } catch {
        // Setup remains usable even if workflow status is temporarily unavailable.
      }
    }
    void refresh()
    const timer = window.setInterval(() => { void refresh() }, 5000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [backendReady, backendInstanceId, hasActiveDataset])

  const lifecycleLocksDataset = Boolean(workflow && [
    'REVIEW_IN_PROGRESS',
    'FEEDBACK_READY',
    'TRAINING_IN_PROGRESS',
    'CANDIDATE_READY',
    'DECISION_REQUIRED',
  ].includes(workflow.state))
  const annotationSafetyLocksDataset = dirty || saving || Boolean(preview)
  const datasetSwitchBlocked = lifecycleLocksDataset || annotationSafetyLocksDataset
  const datasetSwitchReason = annotationSafetyLocksDataset
    ? 'Save or cancel annotation edits and previews before changing the dataset.'
    : lifecycleLocksDataset
      ? 'Finish the current Human Loop review/candidate cycle before changing the dataset.'
      : undefined

  if (!hasActiveDataset || switchDataset) {
    return (
      <div className="h-full min-h-0 overflow-y-auto bg-gray-900">
        {hasActiveDataset && (
          <div className="mx-auto max-w-xl px-4 pt-5">
            <button className="btn-secondary" type="button" onClick={() => setSwitchDataset(false)}>
              ← Keep current dataset
            </button>
          </div>
        )}
        <SetupPage backendReady={backendReady} backendInstanceId={backendInstanceId} />
      </div>
    )
  }

  const trainerDestination = workflow?.state === 'TRAINING_IN_PROGRESS'
    ? workflow.destination
    : '/trainer'
  const trainerActionLabel = workflow?.state === 'TRAINING_IN_PROGRESS'
    ? workflow.action_label
    : 'Open Trainer'
  const annotatorActionLabel = workflow?.state === 'REVIEW_IN_PROGRESS'
    ? 'Continue reviewing'
    : 'Open Annotator'
  const humanLoopActionLabel = !workflow?.human_loop_enabled
    ? 'Set up Human Loop'
    : ['READY_FOR_REVIEW', 'REVIEW_IN_PROGRESS', 'FEEDBACK_READY', 'TRAINING_IN_PROGRESS', 'CANDIDATE_READY', 'DECISION_REQUIRED'].includes(workflow?.state ?? '')
      ? 'Continue Human Loop'
      : 'Open Human Loop'

  return (
    <div className="h-full min-h-0 overflow-y-auto bg-gray-900 text-gray-100">
      <main className="mx-auto max-w-6xl space-y-5 px-4 py-7 sm:px-6 lg:py-10">
        <header className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <div className="text-xs font-semibold uppercase tracking-[0.16em] text-blue-300">Setup · Project entry</div>
            <h1 className="mt-2 text-2xl font-bold tracking-tight">What would you like to do?</h1>
            <p className="mt-2 max-w-3xl text-sm leading-6 text-gray-400">
              Setup owns the dataset and starts the workflow. Trainer owns training, Annotator owns annotation work, and Human Loop owns feedback-driven model evolution.
            </p>
          </div>
          <button
            type="button"
            className="btn-secondary min-h-11"
            onClick={() => setSwitchDataset(true)}
            disabled={datasetSwitchBlocked}
            title={datasetSwitchReason}
          >
            Change dataset
          </button>
        </header>

        {hasActiveAnnotationSession && (
          <section className="rounded-xl border border-emerald-800/60 bg-emerald-950/15 p-4">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div className="min-w-0">
                <div className="text-[11px] font-semibold uppercase tracking-[0.14em] text-emerald-300">Active annotation session</div>
                <div className="mt-1 text-base font-semibold">Resume where you left off</div>
                {session?.datasetPath && <div className="mt-1 truncate text-xs text-gray-400" title={session.datasetPath}>{session.datasetPath}</div>}
                <p className="mt-2 text-sm text-gray-400">An image was already opened in Annotator, so resuming that session is the safest default.</p>
              </div>
              <button type="button" className="btn-primary min-h-11 shrink-0 px-5" onClick={() => navigate('/annotate')}>
                Resume annotation →
              </button>
            </div>
          </section>
        )}

        {workflow?.human_loop_enabled && (
          <WorkflowStatusCard hideWhenUnavailable onWorkflowChange={setWorkflow} />
        )}

        <div className="grid gap-4 md:grid-cols-3">
          <ChoiceCard
            title="Annotate or review"
            description="Open the existing Annotator exactly as it is. Human Loop review context is captured behind the scenes when the active workflow requires feedback."
            actionLabel={annotatorActionLabel}
            onClick={() => navigate('/annotate')}
            primary={workflow?.state === 'REVIEW_IN_PROGRESS' || !workflow?.human_loop_enabled}
          />
          <ChoiceCard
            title="Train a model"
            description="Create a baseline, run an experiment, reuse a prepared snapshot, or recover an interrupted training run. Human Loop candidate work returns to its exact frozen handoff."
            actionLabel={trainerActionLabel}
            onClick={() => navigate(trainerDestination)}
          />
          <ChoiceCard
            title="Improve with Human Loop"
            description="Configure feedback collection, follow the recommended review → train → evaluate → decide lifecycle, and keep model lineage clear across iterations."
            actionLabel={humanLoopActionLabel}
            onClick={() => navigate('/human-loop')}
          />
        </div>

        {datasetSwitchBlocked && datasetSwitchReason && (
          <p className="text-center text-xs text-amber-300">Dataset switching is locked: {datasetSwitchReason}</p>
        )}
        <p className="text-center text-xs text-gray-600">
          You can move between these workspaces at any time; the project workflow state keeps the recommended next action consistent.
        </p>
      </main>
    </div>
  )
}
