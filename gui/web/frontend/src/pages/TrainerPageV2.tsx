import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'

import { api } from '../api/client'
import {
  BACKEND_API_SUCCESS_EVENT,
  TRAINER_ACTIVITY_EVENT,
  TRAINER_WORKFLOW_EVENT,
  type BackendApiSuccessDetail,
  type TrainerActivityDetail,
  type TrainerWorkflowDetail,
} from '../api/installTrainerHttpPolicy'
import TrainingResultsWorkspace from '../components/TrainingResultsWorkspace'
import { formatElapsed, formatRelativeTime, formatTimestamp } from '../lib/timePresentation'
import { TRAINER_RESYNC_EVENT, requestTrainerResync } from '../lib/trainerSync'
import { useStore } from '../store'
import type { TrainingRunRecord } from '../types'
import LegacyTrainerPage from './TrainerPage'

type TrainerMode = 'library' | 'wizard'
type TrainingPurpose = 'baseline' | 'miirag-v1' | 'experiment'
type WizardStep = 1 | 2 | 3 | 4 | 5
type InlineActivity = { label: string; startedAt: string }
type TrainerEntryIntent = {
  purpose: TrainingPurpose
  suggestedName: string
  handoffId: string | null
}

const ACTIVE = new Set([
  'VALIDATING', 'QUEUED', 'STARTING', 'RUNNING',
  'COLLECTING_ARTIFACTS', 'VERIFYING', 'CANCELLING',
])

const PURPOSE_LABELS: Record<TrainingPurpose, string> = {
  baseline: 'Baseline model',
  'miirag-v1': 'MIIRAG V1 adaptation',
  experiment: 'Experiment',
}

const STEPS: ReadonlyArray<{ id: WizardStep; label: string; short: string; helper: string }> = [
  { id: 1, label: 'Name your model', short: 'Name', helper: 'Give this training a clear identity.' },
  { id: 2, label: 'Choose model', short: 'Model', helper: 'Select what you want to train.' },
  { id: 3, label: 'Data & settings', short: 'Configure', helper: 'Choose data and main training settings.' },
  { id: 4, label: 'Prepare training', short: 'Prepare', helper: 'Freeze the split and training data.' },
  { id: 5, label: 'Train model', short: 'Train', helper: 'Start training and follow progress.' },
]

function readTrainerEntryIntent(): TrainerEntryIntent | null {
  try {
    const params = new URLSearchParams(window.location.search)
    const handoffId = params.get('handoff')?.trim() || null
    if (handoffId) {
      let suggestedName = 'Human Loop candidate'
      const raw = window.sessionStorage.getItem('miiragTrainerHandoff')
      if (raw) {
        const handoff = JSON.parse(raw) as { handoff_id?: unknown; candidate_version?: unknown }
        if (
          handoff.handoff_id === handoffId
          && typeof handoff.candidate_version === 'string'
          && handoff.candidate_version.trim()
        ) {
          suggestedName = handoff.candidate_version.trim()
        }
      }
      return { purpose: 'miirag-v1', suggestedName, handoffId }
    }
    const requestedPurpose = params.get('purpose')
    // A Human Loop adaptation may only be entered through a durable handoff.
    // Never let a generic query parameter masquerade as V1 lineage.
    if (requestedPurpose === 'baseline' || requestedPurpose === 'experiment') {
      return {
        purpose: requestedPurpose,
        suggestedName: '',
        handoffId: null,
      }
    }
  } catch {
    // A malformed optional route intent should never make Trainer unavailable.
  }
  return null
}

function label(value: string): string {
  return value
    .split(/[-_]/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(' ')
}

function operationStartTime(value: string | null): string {
  if (!value) return '—'
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return '—'
  return parsed.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

function metricName(run: TrainingRunRecord): string {
  return run.model_family_id.includes('segmentation') ? 'Mask mAP50–95' : 'mAP50–95'
}

function statusClasses(status: string): string {
  if (status === 'COMPLETED') return 'border-green-700/60 bg-green-950/30 text-green-200'
  if (ACTIVE.has(status)) return 'border-blue-700/60 bg-blue-950/30 text-blue-200'
  if (status === 'FAILED') return 'border-red-700/60 bg-red-950/30 text-red-200'
  return 'border-gray-600 bg-gray-800/70 text-gray-300'
}

function ModelLibrary({ onStartTraining }: { onStartTraining: () => void }) {
  const images = useStore((state) => state.images)
  const [runs, setRuns] = useState<TrainingRunRecord[]>([])
  const [loading, setLoading] = useState(true)
  const [syncing, setSyncing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [expandedRunId, setExpandedRunId] = useState<string | null>(null)
  const [resultsRunId, setResultsRunId] = useState<string | null>(null)
  const [filter, setFilter] = useState<'all' | 'completed' | 'active' | 'failed'>('all')

  const refresh = async (initial = false) => {
    if (initial) setLoading(true)
    else setSyncing(true)
    try {
      const response = await api.listTrainingRuns()
      setRuns(response.runs)
      setError(null)
    } catch (caught: unknown) {
      setError((caught as { friendlyMessage?: string }).friendlyMessage ?? 'Training runs could not be loaded.')
    } finally {
      setLoading(false)
      setSyncing(false)
    }
  }

  useEffect(() => { void refresh(true) }, [])
  useEffect(() => {
    const onResync = () => { void refresh(false) }
    window.addEventListener(TRAINER_RESYNC_EVENT, onResync)
    return () => window.removeEventListener(TRAINER_RESYNC_EVENT, onResync)
  }, [])
  useEffect(() => {
    if (!runs.some((run) => ACTIVE.has(run.status))) return
    const timer = window.setInterval(() => { void refresh(false) }, 1200)
    return () => window.clearInterval(timer)
  }, [runs])

  const visibleRuns = useMemo(() => runs.filter((run) => {
    if (filter === 'completed') return run.status === 'COMPLETED' && !run.dry_run
    if (filter === 'active') return ACTIVE.has(run.status)
    if (filter === 'failed') return ['FAILED', 'CANCELLED', 'INTERRUPTED', 'ORPHANED'].includes(run.status)
    return true
  }), [filter, runs])

  const completedModels = runs.filter((run) => run.status === 'COMPLETED' && !run.dry_run).length
  const activeRuns = runs.filter((run) => ACTIVE.has(run.status)).length
  const latestCompleted = runs
    .filter((run) => run.completed_at)
    .sort((a, b) => Date.parse(b.completed_at!) - Date.parse(a.completed_at!))[0]?.completed_at ?? null
  const startBlocked = images.length === 0 || activeRuns > 0
  const startBlockedReason = images.length === 0
    ? 'Load a dataset in Setup before starting training.'
    : activeRuns > 0
      ? 'A local training run is already active. Open Running to follow it.'
      : undefined

  if (resultsRunId) {
    return <TrainingResultsWorkspace runId={resultsRunId} onClose={() => setResultsRunId(null)} />
  }

  return (
    <>
      <section className="rounded-2xl border border-gray-700/80 bg-gray-800/70 p-4 shadow-lg sm:p-5">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.18em] text-blue-300">Trainer library</p>
            <h2 className="mt-1 text-xl font-semibold text-gray-100 sm:text-2xl">Models & training runs</h2>
            <p className="mt-1 max-w-2xl text-sm leading-6 text-gray-400">Find the model you already trained first. Open a card only when you need its technical details.</p>
            {latestCompleted && <p className="mt-1 text-xs text-gray-500" title={latestCompleted}>Latest completion: {formatTimestamp(latestCompleted)} · {formatRelativeTime(latestCompleted)}</p>}
          </div>
          <button type="button" className="btn-primary min-h-11 shrink-0 px-4" disabled={startBlocked} title={startBlockedReason} onClick={onStartTraining}>+ Start new training</button>
        </div>
        {startBlockedReason && <p className="mt-3 text-xs text-amber-300">{startBlockedReason}</p>}
        <div className="mt-5 grid grid-cols-2 gap-3 sm:max-w-md">
          <div className="rounded-xl border border-gray-700 bg-gray-900/45 p-3"><div className="text-2xl font-semibold text-gray-100">{completedModels}</div><div className="mt-1 text-xs text-gray-500">Completed models</div></div>
          <div className="rounded-xl border border-gray-700 bg-gray-900/45 p-3"><div className="text-2xl font-semibold text-gray-100">{activeRuns}</div><div className="mt-1 text-xs text-gray-500">Running now</div></div>
        </div>
      </section>

      <section className="mt-4 rounded-2xl border border-gray-700/80 bg-gray-800/55 p-3 sm:p-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex gap-1 overflow-x-auto pb-1" role="group" aria-label="Filter training runs">
            {([['all', 'All'], ['completed', 'Models'], ['active', 'Running'], ['failed', 'Needs attention']] as const).map(([id, text]) => (
              <button key={id} type="button" onClick={() => setFilter(id)} className={['min-h-10 whitespace-nowrap rounded-lg px-3 text-sm font-medium transition', filter === id ? 'bg-blue-600 text-white' : 'text-gray-300 hover:bg-gray-700'].join(' ')}>{text}</button>
            ))}
          </div>
          <button type="button" className="btn-ghost min-h-10 px-3 text-sm" disabled={syncing} onClick={() => { void refresh(false) }}>{syncing ? 'Syncing…' : 'Refresh'}</button>
        </div>
        {error && <p className="mt-4 text-sm text-red-300" role="alert">{error}</p>}
        {loading && <p className="mt-5 text-sm text-gray-400" role="status">Loading models…</p>}
        {!loading && visibleRuns.length === 0 && (
          <div className="mt-4 rounded-xl border border-dashed border-gray-700 p-6 text-center sm:p-8"><h3 className="font-medium text-gray-200">No matching models yet</h3><p className="mt-1 text-sm text-gray-500">{startBlockedReason ?? 'Start a training when you are ready.'}</p><button type="button" className="btn-primary mt-4 min-h-11" disabled={startBlocked} title={startBlockedReason} onClick={onStartTraining}>Start new training</button></div>
        )}
        <div className="mt-4 grid grid-cols-1 gap-3 xl:grid-cols-2">
          {visibleRuns.map((run) => {
            const expanded = expandedRunId === run.run_id
            const isModel = run.status === 'COMPLETED' && !run.dry_run
            const hasVerifiedResults = isModel && run.checkpoint_state === 'verified'
            const lifecycleTime = ACTIVE.has(run.status) ? run.started_at : run.completed_at ?? run.updated_at
            return (
              <article key={run.run_id} className="min-w-0 rounded-xl border border-gray-700 bg-gray-900/45 p-4 transition hover:border-gray-600">
                <button type="button" className="w-full rounded-lg text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-400" aria-expanded={expanded} onClick={() => setExpandedRunId(expanded ? null : run.run_id)}>
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2"><h3 className="break-words text-base font-semibold text-gray-100 sm:text-lg">{run.display_name}</h3>{isModel && <span className="rounded-full border border-cyan-700/60 bg-cyan-950/25 px-2 py-0.5 text-[11px] font-medium text-cyan-200">Trained model</span>}</div>
                      <p className="mt-1 text-xs text-gray-500" title={run.created_at}>{label(run.model_family_id)} · Created {formatTimestamp(run.created_at)}</p>
                      {lifecycleTime && <p className="mt-1 text-xs text-gray-500" title={lifecycleTime}>{ACTIVE.has(run.status) ? `Running ${formatElapsed(run.started_at, null)} · started ${formatRelativeTime(run.started_at)}` : `${label(run.status)} ${formatRelativeTime(lifecycleTime)}`}</p>}
                    </div>
                    <span className={`shrink-0 rounded-full border px-2.5 py-1 text-xs ${statusClasses(run.status)}`}>{label(run.status)}</span>
                  </div>
                  <div className="mt-4 grid grid-cols-2 gap-3 text-sm sm:grid-cols-3">
                    <div><div className="text-xs text-gray-500">Type</div><div className="mt-0.5 text-gray-200">{run.dry_run ? 'Dry run' : 'Training'}</div></div>
                    <div><div className="text-xs text-gray-500">{metricName(run)}</div><div className="mt-0.5 text-gray-200">{run.best_metric == null ? '—' : run.best_metric.toFixed(4)}</div></div>
                    <div className="col-span-2 sm:col-span-1"><div className="text-xs text-gray-500">Checkpoint</div><div className="mt-0.5 text-gray-200">{run.dry_run ? 'Not applicable' : label(run.checkpoint_state)}</div></div>
                  </div>
                  <div className="mt-4 flex items-center justify-between border-t border-gray-800 pt-3 text-xs"><span className="truncate pr-3 text-gray-600">{run.run_id}</span><span className="shrink-0 font-medium text-blue-300">{expanded ? 'Hide details' : 'View details'} {expanded ? '↑' : '↓'}</span></div>
                </button>
                {hasVerifiedResults && (
                  <div className="mt-3 flex justify-end border-t border-gray-800 pt-3">
                    <button type="button" className="btn-primary min-h-10 px-4 text-sm" onClick={() => setResultsRunId(run.run_id)}>Training results →</button>
                  </div>
                )}
                {expanded && (
                  <div className="mt-4 border-t border-gray-700 pt-4">
                    <dl className="grid grid-cols-1 gap-3 text-sm sm:grid-cols-2">
                      <div><dt className="text-xs text-gray-500">Snapshot</dt><dd className="mt-0.5 break-all text-gray-300">{run.snapshot_id}</dd></div>
                      <div><dt className="text-xs text-gray-500">Model family</dt><dd className="mt-0.5 text-gray-300">{run.model_family_id}</dd></div>
                      <div><dt className="text-xs text-gray-500">Current stage</dt><dd className="mt-0.5 text-gray-300">{label(run.current_stage)}</dd></div>
                      <div><dt className="text-xs text-gray-500">Epoch</dt><dd className="mt-0.5 text-gray-300">{run.dry_run ? 'Not applicable' : `${run.current_epoch ?? '—'} / ${run.total_epochs ?? '—'}`}</dd></div>
                      <div><dt className="text-xs text-gray-500">Model size</dt><dd className="mt-0.5 text-gray-300">{String(run.parameters.model_size ?? '—')}</dd></div>
                      <div><dt className="text-xs text-gray-500">Attempts</dt><dd className="mt-0.5 text-gray-300">{run.attempts.length}</dd></div>
                      <div><dt className="text-xs text-gray-500">Created</dt><dd className="mt-0.5 text-gray-300" title={run.created_at}>{formatTimestamp(run.created_at)}</dd></div>
                      <div><dt className="text-xs text-gray-500">Started</dt><dd className="mt-0.5 text-gray-300" title={run.started_at ?? undefined}>{formatTimestamp(run.started_at)}</dd></div>
                      <div><dt className="text-xs text-gray-500">Completed</dt><dd className="mt-0.5 text-gray-300" title={run.completed_at ?? undefined}>{formatTimestamp(run.completed_at)}</dd></div>
                      <div><dt className="text-xs text-gray-500">Duration</dt><dd className="mt-0.5 text-gray-300">{formatElapsed(run.started_at, run.completed_at)}</dd></div>
                      <div><dt className="text-xs text-gray-500">Last update</dt><dd className="mt-0.5 text-gray-300" title={run.updated_at}>{formatTimestamp(run.updated_at)}</dd></div>
                    </dl>
                    <p className="mt-4 rounded-lg bg-gray-950/35 p-3 text-sm leading-6 text-gray-400">{run.safe_error_message ?? run.latest_safe_message ?? 'No additional run message.'}</p>
                  </div>
                )}
              </article>
            )
          })}
        </div>
      </section>
    </>
  )
}

function WizardIdentity({ modelName, setModelName, purpose, setPurpose, lockedPurpose = null, onContinue }: {
  modelName: string
  setModelName: (value: string) => void
  purpose: TrainingPurpose
  setPurpose: (value: TrainingPurpose) => void
  lockedPurpose?: TrainingPurpose | null
  onContinue: () => void
}) {
  const valid = modelName.trim().length >= 3
  const options = lockedPurpose ? [lockedPurpose] : (Object.keys(PURPOSE_LABELS) as TrainingPurpose[])
  return (
    <section className="rounded-2xl border border-gray-700 bg-gray-800/70 p-4 sm:p-6">
      <div className="max-w-2xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-blue-300">Step 1</p>
        <h2 className="mt-1 text-xl font-semibold text-gray-100 sm:text-2xl">Name this model before you train it</h2>
        <p className="mt-2 text-sm leading-6 text-gray-400">This is the name you will recognize later in Trainer and MIRAG Human Loop. Technical checkpoint names remain available in details.</p>
        <label className="mt-6 block"><span className="text-sm font-medium text-gray-200">Model display name</span><input autoFocus className="input mt-2 min-h-12 w-full text-base" maxLength={120} placeholder="Example: EDM Crack Baseline V0" value={modelName} onChange={(event) => setModelName(event.target.value)} /><span className="mt-1.5 block text-xs text-gray-500">Use a clear name that describes the dataset and purpose.</span></label>
        <fieldset className="mt-6"><legend className="text-sm font-medium text-gray-200">Training purpose</legend>{lockedPurpose && <p className="mt-1 text-xs text-blue-200">This candidate purpose is fixed by the Human Loop handoff. Baseline and Experiment are intentionally unavailable here.</p>}<div className={`mt-2 grid grid-cols-1 gap-2 ${lockedPurpose ? 'sm:max-w-md' : 'sm:grid-cols-3'}`}>{options.map((value) => (
          <label key={value} className={['rounded-xl border p-3 transition', lockedPurpose ? 'cursor-default' : 'cursor-pointer', purpose === value ? 'border-blue-500 bg-blue-950/30 ring-1 ring-blue-500/40' : 'border-gray-700 bg-gray-900/35 hover:border-gray-600'].join(' ')}><input className="sr-only" type="radio" name="purpose" disabled={Boolean(lockedPurpose)} checked={purpose === value} onChange={() => { if (!lockedPurpose) setPurpose(value) }} /><span className="block text-sm font-medium text-gray-100">{PURPOSE_LABELS[value]}</span><span className="mt-1 block text-xs leading-5 text-gray-500">{value === 'baseline' && 'Create a new reference model such as V0.'}{value === 'miirag-v1' && 'Train the candidate from this exact Human Loop handoff.'}{value === 'experiment' && 'Keep an exploratory run clearly separated.'}</span></label>
        ))}</div></fieldset>
        <div className="mt-7 flex justify-end"><button type="button" className="btn-primary min-h-11 px-5" disabled={!valid} onClick={onContinue}>Continue to model selection →</button></div>
      </div>
    </section>
  )
}

function TrainingProgressRail({ step, furthestStep, onStepChange }: {
  step: WizardStep
  furthestStep: WizardStep
  onStepChange: (step: WizardStep) => void
}) {
  const progress = furthestStep * 20
  const current = STEPS.find((item) => item.id === step) ?? STEPS[0]
  return (
    <div className="sticky top-0 z-40 -mx-3 mb-5 border-y border-gray-700/80 bg-gray-900/95 px-3 py-3 shadow-xl backdrop-blur sm:-mx-5 sm:px-5">
      <div className="mx-auto max-w-[1280px]">
        <div className="mb-2 flex items-center justify-between gap-3 text-xs">
          <div className="min-w-0">
            <span className="font-semibold text-gray-100">Viewing step {step} of 5 · {current.label}</span>
            <span className="ml-2 hidden text-gray-500 md:inline">{current.helper}</span>
          </div>
          <span className="shrink-0 font-medium text-blue-300">Reached {furthestStep}/5 · {progress}%</span>
        </div>
        <div className="h-1.5 overflow-hidden rounded-full bg-gray-800" aria-label={`Training setup reached step ${furthestStep} of 5`}>
          <div className="h-full rounded-full bg-blue-500 transition-[width] duration-500" style={{ width: `${progress}%` }} />
        </div>
        <ol className="mt-2 flex gap-1 overflow-x-auto pb-1" aria-label="Training progress">
          {STEPS.map((item) => {
            const reached = item.id <= furthestStep
            const complete = item.id < furthestStep
            const active = item.id === step
            return (
              <li key={item.id} className="min-w-[7.5rem] flex-1">
                <button
                  type="button"
                  disabled={!reached}
                  onClick={() => { if (reached) onStepChange(item.id) }}
                  className={[
                    'flex min-h-9 w-full items-center gap-2 rounded-lg px-2.5 text-left text-xs transition',
                    active ? 'bg-blue-600 text-white shadow-sm' : complete ? 'bg-gray-800 text-gray-200 hover:bg-gray-700' : reached ? 'bg-gray-800/70 text-gray-200 hover:bg-gray-700' : 'text-gray-600',
                  ].join(' ')}
                  aria-current={active ? 'step' : undefined}
                  title={reached ? `Open ${item.label}` : `${item.label} has not been reached yet`}
                >
                  <span className={['flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[10px] font-bold', active ? 'bg-white/15' : complete ? 'bg-emerald-900/60 text-emerald-300' : reached ? 'bg-blue-950/60 text-blue-300' : 'bg-gray-800'].join(' ')}>{complete ? '✓' : item.id}</span>
                  <span className="truncate font-medium">{item.short}</span>
                </button>
              </li>
            )
          })}
        </ol>
      </div>
    </div>
  )
}

function GuidedLegacyTrainer({ step, currentSnapshotReady, specificationFinalized, showAdvancedSettings, showQuickCheck }: {
  step: WizardStep
  currentSnapshotReady: boolean
  specificationFinalized: boolean
  showAdvancedSettings: boolean
  showQuickCheck: boolean
}) {
  return (
    <div className={`legacy-trainer-shell trainer-stage-${step} ${currentSnapshotReady ? 'trainer-current-snapshot-ready' : ''} ${specificationFinalized ? 'trainer-spec-finalized' : ''} ${showAdvancedSettings ? 'show-advanced-settings' : ''} ${showQuickCheck ? 'show-quick-check' : ''}`}>
      <style>{`
        .legacy-trainer-shell > div { height: auto !important; min-height: 0 !important; overflow: visible !important; background: transparent !important; padding: 0 !important; }
        .legacy-trainer-shell > div > main { max-width: none !important; padding-bottom: 0 !important; }
        .legacy-trainer-shell > div > main > nav,
        .legacy-trainer-shell > div > main > header,
        .legacy-trainer-shell > div > main > [role="tablist"] { display: none !important; }
        .legacy-trainer-shell [role="tabpanel"] { outline: none !important; }
        .legacy-trainer-shell [role="tabpanel"] > .space-y-4 > * { display: none !important; }
        .trainer-stage-2 [role="tabpanel"] > .space-y-4 > *:nth-child(1) { display: block !important; }
        .trainer-stage-3 [role="tabpanel"] > .space-y-4 > *:nth-child(2),
        .trainer-stage-3 [role="tabpanel"] > .space-y-4 > *:nth-child(3) { display: block !important; }
        .trainer-stage-3:not(.show-advanced-settings) [role="tabpanel"] > .space-y-4 > *:nth-child(3) details { display: none !important; }
        .trainer-stage-4:not(.trainer-spec-finalized) [role="tabpanel"] > .space-y-4 > *:nth-child(4) { display: block !important; }
        .trainer-stage-4.trainer-spec-finalized [role="tabpanel"] > .space-y-4 > *:nth-child(5) { display: block !important; }
        .trainer-stage-5.trainer-current-snapshot-ready [role="tabpanel"] > .space-y-4 > *:nth-child(7) { display: block !important; }
        .trainer-stage-5.trainer-current-snapshot-ready.show-quick-check [role="tabpanel"] > .space-y-4 > *:nth-child(6) { display: block !important; }
        .legacy-trainer-shell .panel { border-radius: 0.85rem !important; }
      `}</style>
      <LegacyTrainerPage />
    </div>
  )
}

export default function TrainerPageV2() {
  const navigate = useNavigate()
  const initialEntryIntent = useMemo(() => readTrainerEntryIntent(), [])
  const [entryIntent, setEntryIntent] = useState<TrainerEntryIntent | null>(initialEntryIntent)
  const [mode, setMode] = useState<TrainerMode>(initialEntryIntent ? 'wizard' : 'library')
  const [step, setStep] = useState<WizardStep>(1)
  const [furthestStep, setFurthestStep] = useState<WizardStep>(1)
  const [modelName, setModelName] = useState(initialEntryIntent?.suggestedName ?? '')
  const [purpose, setPurpose] = useState<TrainingPurpose>(initialEntryIntent?.purpose ?? 'baseline')
  const [showAdvancedSettings, setShowAdvancedSettings] = useState(false)
  const [showQuickCheck, setShowQuickCheck] = useState(false)
  const [inlineActivities, setInlineActivities] = useState<Map<string, InlineActivity>>(new Map())
  const [finalizedSpecificationId, setFinalizedSpecificationId] = useState<string | null>(null)
  const finalizedSpecificationIdRef = useRef<string | null>(null)
  const [, setCurrentSnapshotId] = useState<string | null>(null)
  const [currentSnapshotReady, setCurrentSnapshotReady] = useState(false)
  const [, setClockTick] = useState(0)
  const [manualSyncState, setManualSyncState] = useState<'idle' | 'syncing' | 'synced'>('idle')
  const manualSyncRequestedAtRef = useRef(0)

  const inlineBusy = inlineActivities.size > 0
  const inlineActivity = Array.from(inlineActivities.values()).at(-1) ?? null
  const inlineMessage = inlineActivity?.label ?? null
  const inlineStartedAt = inlineActivity?.startedAt ?? null
  const creatingSnapshot = inlineMessage === 'Creating training snapshot'

  const advanceToStep = (target: WizardStep) => {
    setFurthestStep((current) => Math.max(current, target) as WizardStep)
    setStep(target)
  }

  const openReachedStep = (target: WizardStep) => {
    if (target <= furthestStep) setStep(target)
  }

  useEffect(() => {
    if (!inlineBusy) return
    const timer = window.setInterval(() => setClockTick((value) => value + 1), 1000)
    return () => window.clearInterval(timer)
  }, [inlineBusy])

  useEffect(() => {
    const onBackendSuccess = (event: Event) => {
      const detail = (event as CustomEvent<BackendApiSuccessDetail>).detail
      if (manualSyncState !== 'syncing' || !detail?.at || detail.at < manualSyncRequestedAtRef.current) return
      setManualSyncState('synced')
      window.setTimeout(() => setManualSyncState('idle'), 1800)
    }
    window.addEventListener(BACKEND_API_SUCCESS_EVENT, onBackendSuccess)
    return () => window.removeEventListener(BACKEND_API_SUCCESS_EVENT, onBackendSuccess)
  }, [manualSyncState])

  useEffect(() => {
    const onActivity = (event: Event) => {
      const detail = (event as CustomEvent<TrainerActivityDetail>).detail
      if (!detail?.id || detail.mode !== 'inline') return
      setInlineActivities((current) => {
        const next = new Map(current)
        if (detail.phase === 'start') {
          next.set(detail.id, { label: detail.label, startedAt: detail.startedAt ?? new Date().toISOString() })
          if (detail.label === 'Updating split plan' || detail.label === 'Updating training split') {
            finalizedSpecificationIdRef.current = null
            setFinalizedSpecificationId(null)
            setCurrentSnapshotId(null)
            setCurrentSnapshotReady(false)
            setFurthestStep((currentFurthest) => Math.min(currentFurthest, 4) as WizardStep)
            setStep((currentStep) => currentStep === 5 ? 4 : currentStep)
          }
        } else {
          next.delete(detail.id)
        }
        return next
      })
    }
    window.addEventListener(TRAINER_ACTIVITY_EVENT, onActivity)
    return () => window.removeEventListener(TRAINER_ACTIVITY_EVENT, onActivity)
  }, [])

  useEffect(() => {
    const onWorkflow = (event: Event) => {
      const detail = (event as CustomEvent<TrainerWorkflowDetail>).detail
      if (!detail) return
      if (detail.type === 'specification-finalized') {
        setInlineActivities(new Map())
        finalizedSpecificationIdRef.current = detail.specificationId
        setFinalizedSpecificationId(detail.specificationId)
        setCurrentSnapshotId(null)
        setCurrentSnapshotReady(false)
        return
      }
      if (detail.type === 'snapshot-state') {
        const expectedSpecificationId = finalizedSpecificationIdRef.current
        if (!expectedSpecificationId || detail.specificationId !== expectedSpecificationId) return
        setCurrentSnapshotId(detail.snapshotId)
        setCurrentSnapshotReady(detail.state === 'READY')
      }
    }
    window.addEventListener(TRAINER_WORKFLOW_EVENT, onWorkflow)
    return () => window.removeEventListener(TRAINER_WORKFLOW_EVENT, onWorkflow)
  }, [])

  useEffect(() => {
    if (step === 4 && currentSnapshotReady && !inlineBusy) advanceToStep(5)
  }, [currentSnapshotReady, inlineBusy, step])

  useEffect(() => {
    if (mode !== 'wizard') return
    const originalCreateTrainingRun = api.createTrainingRun
    api.createTrainingRun = ((payload: Parameters<typeof originalCreateTrainingRun>[0]) => originalCreateTrainingRun({ ...payload, display_name: modelName.trim() || undefined })) as typeof api.createTrainingRun
    return () => { api.createTrainingRun = originalCreateTrainingRun }
  }, [mode, modelName])

  const resetWorkflowMilestones = () => {
    setInlineActivities(new Map())
    finalizedSpecificationIdRef.current = null
    setFinalizedSpecificationId(null)
    setCurrentSnapshotId(null)
    setCurrentSnapshotReady(false)
    setFurthestStep(1)
    setShowAdvancedSettings(false)
    setShowQuickCheck(false)
  }

  const startNewTraining = () => {
    setEntryIntent(null)
    setMode('wizard')
    setStep(1)
    setFurthestStep(1)
    setModelName('')
    setPurpose('baseline')
    resetWorkflowMilestones()
  }

  const leaveWizard = () => {
    setEntryIntent(null)
    setMode('library')
    setStep(1)
    setFurthestStep(1)
    resetWorkflowMilestones()
  }

  const exitWizard = () => {
    if (entryIntent?.handoffId) {
      navigate('/human-loop')
      return
    }
    leaveWizard()
  }

  const syncWithBackend = () => {
    manualSyncRequestedAtRef.current = Date.now()
    setManualSyncState('syncing')
    requestTrainerResync('manual')
  }

  const canContinue = !inlineBusy

  return (
    <div className="min-h-[100dvh] overflow-x-hidden bg-gray-900 px-3 py-4 text-gray-200 sm:px-5 sm:py-6">
      <main className="mx-auto max-w-[1280px] pb-10">
        <nav className="flex flex-wrap items-center gap-2" aria-label="Primary pages">
          <Link to="/annotate" className="btn-secondary min-h-10 px-3 text-sm">← Annotator</Link>
          <Link to="/human-loop" className="btn-ghost min-h-10 px-3 text-sm text-gray-400">Human Loop</Link>
          <Link to="/setup" className="btn-ghost min-h-10 px-3 text-sm text-gray-500">Setup</Link>
          <button type="button" className="btn-ghost ml-auto min-h-10 px-3 text-xs text-blue-300" disabled={manualSyncState === 'syncing'} onClick={syncWithBackend} title="Immediately reload Trainer run, event, snapshot and recovery state from the backend">{manualSyncState === 'syncing' ? '↻ Syncing…' : manualSyncState === 'synced' ? '✓ Synced' : '↻ Sync with backend'}</button>
        </nav>
        <header className="mt-5 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between"><div><h1 className="text-2xl font-semibold text-gray-100 sm:text-3xl">Trainer</h1><p className="mt-1 max-w-3xl text-sm leading-6 text-gray-400">{mode === 'library' ? 'Your models first. Technical training details stay one click away.' : `New training · ${PURPOSE_LABELS[purpose]}${modelName.trim() ? ` · ${modelName.trim()}` : ''}`}</p></div>{mode === 'wizard' && <button type="button" className="btn-ghost min-h-10 self-start px-3 text-sm sm:self-auto" disabled={inlineBusy} onClick={exitWizard}>{entryIntent?.handoffId ? 'Return to Human Loop' : 'Cancel training setup'}</button>}</header>

        {mode === 'library' ? <div className="mt-5"><ModelLibrary onStartTraining={startNewTraining} /></div> : (
          <div className="mt-5">
            {entryIntent && (
              <section className="mb-4 rounded-xl border border-blue-700/60 bg-blue-950/20 p-4">
                <div className="text-[11px] font-semibold uppercase tracking-[0.15em] text-blue-300">Requested workflow</div>
                <div className="mt-1 text-sm font-semibold text-blue-100">{entryIntent.handoffId ? 'Human Loop candidate adaptation' : PURPOSE_LABELS[entryIntent.purpose]}</div>
                <p className="mt-1 text-xs leading-5 text-gray-400">{entryIntent.handoffId ? 'The frozen feedback dataset and exact parent checkpoint are carried into this training. The adaptation purpose is locked so this run cannot be mistaken for a baseline.' : 'Trainer opened directly from the current project workflow. You can still review the configuration before training.'}</p>
              </section>
            )}
            <TrainingProgressRail step={step} furthestStep={furthestStep} onStepChange={openReachedStep} />

            {step === 1 ? <WizardIdentity modelName={modelName} setModelName={setModelName} purpose={purpose} setPurpose={setPurpose} lockedPurpose={entryIntent?.handoffId ? 'miirag-v1' : null} onContinue={() => advanceToStep(2)} /> : <>
              <div className="mb-4 rounded-xl border border-blue-800/50 bg-blue-950/20 p-3 sm:p-4"><div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between"><div><p className="text-sm font-semibold text-blue-100">{STEPS.find((item) => item.id === step)?.label}</p><p className="mt-0.5 text-xs leading-5 text-gray-400">{STEPS.find((item) => item.id === step)?.helper}</p></div><div className="rounded-lg border border-gray-700 bg-gray-900/50 px-3 py-2 text-xs text-gray-300"><span className="font-medium text-gray-100">{modelName}</span><span className="mx-2 text-gray-600">·</span>{PURPOSE_LABELS[purpose]}</div></div></div>

              {step === 3 && (
                <div className="mb-4 rounded-xl border border-gray-700 bg-gray-800/55 p-3">
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <div><div className="text-sm font-medium text-gray-100">Advanced settings <span className="ml-1 rounded-full border border-gray-600 px-2 py-0.5 text-[10px] text-gray-400">Optional</span></div><p className="mt-1 text-xs text-gray-400">Skip this to use the recommended settings for this computer.</p></div>
                    <div className="flex gap-2"><button type="button" disabled={inlineBusy} className={!showAdvancedSettings ? 'btn-primary text-xs' : 'btn-secondary text-xs'} onClick={() => setShowAdvancedSettings(false)}>Use recommended</button><button type="button" disabled={inlineBusy} className={showAdvancedSettings ? 'btn-primary text-xs' : 'btn-secondary text-xs'} onClick={() => setShowAdvancedSettings(true)}>Customize</button></div>
                  </div>
                </div>
              )}

              {step === 5 && (
                <div className="mb-4 rounded-xl border border-gray-700 bg-gray-800/55 p-3">
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <div><div className="text-sm font-medium text-gray-100">Quick setup check <span className="ml-1 rounded-full border border-gray-600 px-2 py-0.5 text-[10px] text-gray-400">Optional</span></div><p className="mt-1 text-xs text-gray-400">Useful for the first training on a computer. It does not train the model.</p></div>
                    <div className="flex gap-2"><button type="button" disabled={inlineBusy} className={!showQuickCheck ? 'btn-primary text-xs' : 'btn-secondary text-xs'} onClick={() => setShowQuickCheck(false)}>Skip</button><button type="button" disabled={inlineBusy} className={showQuickCheck ? 'btn-primary text-xs' : 'btn-secondary text-xs'} onClick={() => setShowQuickCheck(true)}>Show check</button></div>
                  </div>
                </div>
              )}

              <GuidedLegacyTrainer step={step} currentSnapshotReady={currentSnapshotReady} specificationFinalized={Boolean(finalizedSpecificationId)} showAdvancedSettings={showAdvancedSettings} showQuickCheck={showQuickCheck} />
              <div className="sticky bottom-3 z-30 mt-5 rounded-xl border border-gray-700 bg-gray-900/95 p-3 shadow-2xl backdrop-blur">
                {inlineBusy && !creatingSnapshot && <div className="mb-3 flex items-center gap-2 rounded-lg border border-blue-800/60 bg-blue-950/25 px-3 py-2 text-xs text-blue-100" role="status" aria-live="polite"><span aria-hidden="true" className="h-3.5 w-3.5 shrink-0 animate-spin rounded-full border-2 border-blue-300/25 border-t-blue-300" /><span><strong>{inlineMessage ?? 'Preparing training'}…</strong> You can keep editing. This step continues when the update is ready.{inlineStartedAt && <span className="ml-2 whitespace-nowrap text-blue-200/80">Started at {operationStartTime(inlineStartedAt)} · {formatElapsed(inlineStartedAt, null)} elapsed</span>}</span></div>}
                {step === 4 && !inlineBusy && finalizedSpecificationId && !currentSnapshotReady && <div className="mb-3 rounded-lg border border-amber-800/60 bg-amber-950/20 px-3 py-2 text-xs text-amber-100" role="status"><strong>Training data is prepared.</strong> Create the training snapshot in the open section above. Train opens automatically when it is ready.</div>}
                {step === 4 && currentSnapshotReady && <div className="mb-3 rounded-lg border border-green-800/60 bg-green-950/20 px-3 py-2 text-xs text-green-100" role="status"><strong>Training snapshot ready.</strong> Opening Train…</div>}
                <div className="flex items-center justify-between gap-3">
                  <button type="button" className="btn-secondary min-h-11 px-4" disabled={inlineBusy} onClick={() => setStep((Math.max(1, step - 1)) as WizardStep)}>← Back</button>
                  {step === 4 ? (
                    <div className="rounded-lg border border-gray-700 bg-gray-800/80 px-3 py-2 text-xs text-gray-400">{currentSnapshotReady ? 'Opening Train…' : creatingSnapshot ? 'Preparing snapshot…' : finalizedSpecificationId ? 'Create the snapshot above' : 'Finish preparation above'}</div>
                  ) : step < 5 ? (
                    <button type="button" className="btn-primary min-h-11 px-5" disabled={!canContinue} onClick={() => advanceToStep((step + 1) as WizardStep)}>{inlineBusy ? 'Updating…' : 'Continue →'}</button>
                  ) : (
                    <button type="button" className="btn-secondary min-h-11 px-4" disabled={inlineBusy} onClick={exitWizard}>{entryIntent?.handoffId ? 'Return to Human Loop' : 'Back to models'}</button>
                  )}
                </div>
              </div>
            </>}
          </div>
        )}
      </main>
    </div>
  )
}
