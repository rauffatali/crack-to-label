import { useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { api } from '../api/client'
import {
  adoptMiiragBaselineFromTrainer,
  adoptMiiragCandidateFromTrainer,
  getMiiragDashboard,
  getMiiragFeedbackAnalytics,
  getMiiragJobs,
  getMiiragTrainerRuns,
  loadActiveMiiragModel,
  miiragErrorMessage,
  prepareMiiragAdaptation,
  promoteMiiragCandidate,
  rejectMiiragCandidate,
  rollbackMiiragModel,
  startMiiragEvaluateCandidate,
  updateMiiragProjectConfig,
} from '../api/miirag'
import { useStore } from '../store'
import type {
  MiiragAdaptationHandoff,
  MiiragDashboardResponse,
  MiiragFeedbackAnalytics,
  MiiragHumanLoopConfig,
  MiiragJob,
  MiiragModelVersion,
  MiiragOutcome,
  MiiragTrainerRunSummary,
} from '../types/miirag'

type Tab = 'overview' | 'feedback' | 'models' | 'settings'

const HANDOFF_STORAGE_KEY = 'miiragTrainerHandoff'
const OUTCOME_ORDER: MiiragOutcome[] = ['accepted', 'corrected', 'redrawn', 'rejected']
const OUTCOME_COPY: Record<MiiragOutcome, { label: string; description: string; signal: string }> = {
  accepted: {
    label: 'Accepted',
    description: 'The annotator kept the model proposal.',
    signal: 'Validated geometry',
  },
  corrected: {
    label: 'Corrected',
    description: 'The annotator kept the proposal but edited it.',
    signal: 'Validated geometry + correction signal',
  },
  redrawn: {
    label: 'Redrawn',
    description: 'The annotator substantially replaced the proposal.',
    signal: 'Validated geometry + strong correction signal',
  },
  rejected: {
    label: 'Rejected',
    description: 'The proposal was unacceptable and no replacement geometry was supplied.',
    signal: 'Negative preference / error signal',
  },
}

const inputClass = 'w-full rounded border border-gray-600 bg-gray-900 px-2.5 py-2 text-sm text-gray-100 outline-none transition focus:border-blue-500 focus:ring-1 focus:ring-blue-500/40 disabled:cursor-not-allowed disabled:opacity-50'
const checkClass = 'h-4 w-4 rounded border-gray-600 bg-gray-900 text-blue-500 focus:ring-blue-500/40'

function formatPercent(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—'
}

function formatNumber(value: number | null | undefined, digits = 2): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—'
}

function metadataText(model: MiiragModelVersion | null, key: string): string | null {
  if (!model) return null
  const value = model.metadata?.[key]
  return typeof value === 'string' && value.trim() ? value : null
}

function isBaseline(model: MiiragModelVersion): boolean {
  return model.metadata?.baseline === true || model.metadata?.role === 'baseline'
}

function readStoredHandoff(): MiiragAdaptationHandoff | null {
  try {
    const raw = window.sessionStorage.getItem(HANDOFF_STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as MiiragAdaptationHandoff
    return parsed?.handoff_id ? parsed : null
  } catch {
    return null
  }
}

function Section({ title, description, children }: {
  title: string
  description?: string
  children: React.ReactNode
}) {
  return (
    <section className="rounded-xl border border-gray-700 bg-gray-800/70 p-4 shadow-panel">
      <div className="mb-4">
        <h2 className="text-base font-semibold text-gray-100">{title}</h2>
        {description && <p className="mt-1 text-sm leading-relaxed text-gray-400">{description}</p>}
      </div>
      {children}
    </section>
  )
}

function Stat({ label, value, detail, good }: {
  label: string
  value: string
  detail?: string
  good?: boolean
}) {
  return (
    <div className="rounded-lg border border-gray-700 bg-gray-900/45 p-3">
      <div className="text-[11px] font-medium uppercase tracking-wide text-gray-500">{label}</div>
      <div className={`mt-1 text-lg font-semibold ${good === true ? 'text-emerald-300' : good === false ? 'text-amber-300' : 'text-gray-100'}`}>{value}</div>
      {detail && <div className="mt-1 text-xs text-gray-500">{detail}</div>}
    </div>
  )
}

function LifecycleRail({
  hasBaseline,
  feedbackReady,
  candidate,
  evaluated,
  promoted,
}: {
  hasBaseline: boolean
  feedbackReady: boolean
  candidate: boolean
  evaluated: boolean
  promoted: boolean
}) {
  const steps = [
    { label: 'Baseline', done: hasBaseline, active: !hasBaseline },
    { label: 'Collect feedback', done: feedbackReady, active: hasBaseline && !feedbackReady },
    { label: 'Train candidate', done: candidate, active: feedbackReady && !candidate },
    { label: 'Evaluate', done: evaluated, active: candidate && !evaluated },
    { label: 'Decide', done: promoted, active: evaluated && !promoted },
  ]
  return (
    <div className="grid gap-2 sm:grid-cols-5" aria-label="Human Loop lifecycle">
      {steps.map((step, index) => (
        <div
          key={step.label}
          className={`rounded-lg border p-3 ${
            step.done
              ? 'border-emerald-700/60 bg-emerald-950/20'
              : step.active
                ? 'border-blue-600/70 bg-blue-950/25 ring-1 ring-blue-500/30'
                : 'border-gray-700 bg-gray-900/35'
          }`}
        >
          <div className="text-[10px] font-semibold uppercase tracking-wider text-gray-500">Step {index + 1}</div>
          <div className={`mt-1 text-sm font-semibold ${step.done ? 'text-emerald-200' : step.active ? 'text-blue-200' : 'text-gray-400'}`}>
            {step.done ? '✓ ' : ''}{step.label}
          </div>
        </div>
      ))}
    </div>
  )
}

function TrainerRunCard({
  run,
  actionLabel,
  onAction,
  disabled,
}: {
  run: MiiragTrainerRunSummary
  actionLabel?: string
  onAction?: () => void
  disabled?: boolean
}) {
  return (
    <div className="rounded-lg border border-gray-700 bg-gray-900/40 p-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="font-medium text-gray-100">{run.display_name}</div>
          <div className="mt-0.5 text-xs text-gray-500">{run.model_size || 'YOLO11'} · {run.epochs ?? '—'} epochs · {run.device || '—'}</div>
        </div>
        {run.registered_version
          ? <span className="rounded-full border border-emerald-700 px-2 py-0.5 text-xs text-emerald-300">Registered as {run.registered_version}</span>
          : actionLabel && onAction
            ? <button className="btn-primary text-xs" disabled={disabled} onClick={onAction}>{actionLabel}</button>
            : null}
      </div>
      <div className="mt-2 grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
        <div><span className="text-gray-500">Image</span><div className="text-gray-200">{run.image_size ?? '—'}</div></div>
        <div><span className="text-gray-500">Batch</span><div className="text-gray-200">{run.batch_size ?? '—'}</div></div>
        <div><span className="text-gray-500">Best metric</span><div className="text-gray-200">{formatNumber(run.best_metric, 4)}</div></div>
        <div><span className="text-gray-500">Checkpoint</span><div className="text-gray-200">{run.checkpoint_state}</div></div>
      </div>
    </div>
  )
}

export default function MiiragPage() {
  const navigate = useNavigate()
  const addToast = useStore((state) => state.addToast)
  const [tab, setTab] = useState<Tab>('overview')
  const [dashboard, setDashboard] = useState<MiiragDashboardResponse | null>(null)
  const [jobs, setJobs] = useState<MiiragJob[]>([])
  const [trainerRuns, setTrainerRuns] = useState<MiiragTrainerRunSummary[]>([])
  const [analytics, setAnalytics] = useState<MiiragFeedbackAnalytics | null>(null)
  const [handoff, setHandoff] = useState<MiiragAdaptationHandoff | null>(() => readStoredHandoff())
  const [settings, setSettings] = useState<MiiragHumanLoopConfig | null>(null)
  const [settingsDirty, setSettingsDirty] = useState(false)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const fetchState = useCallback(async (resetSettings = false) => {
    let nextDashboard = await getMiiragDashboard()
    const stored = readStoredHandoff()
    if (
      stored
      && stored.status !== 'candidate_registered'
      && nextDashboard.dataset_loaded
      && nextDashboard.dataset_path
      && nextDashboard.dataset_path.replace(/\\/g, '/').toLowerCase()
        !== stored.source_dataset_path.replace(/\\/g, '/').toLowerCase()
    ) {
      await api.loadDataset(stored.source_dataset_path, { skipValidation: true })
      nextDashboard = await getMiiragDashboard()
    }
    const [nextJobs, runResponse] = await Promise.all([
      getMiiragJobs().catch(() => []),
      getMiiragTrainerRuns().catch(() => ({ runs: [] })),
    ])
    setDashboard(nextDashboard)
    setJobs(nextJobs)
    setTrainerRuns(runResponse.runs)
    setHandoff(readStoredHandoff())
    const human = nextDashboard.human_loop ?? nextDashboard.project.resolved.human_loop
    if (resetSettings || !settingsDirty) setSettings({ ...human, eligible_outcomes: [...human.eligible_outcomes] })
    if (nextDashboard.active_model) {
      setAnalytics(
        await getMiiragFeedbackAnalytics(nextDashboard.active_model.version_id).catch(() => null),
      )
    } else {
      setAnalytics(null)
    }
  }, [settingsDirty])

  useEffect(() => {
    let mounted = true
    void (async () => {
      setLoading(true)
      setError(null)
      try {
        await fetchState(true)
      } catch (caught) {
        if (mounted) setError(miiragErrorMessage(caught))
      } finally {
        if (mounted) setLoading(false)
      }
    })()
    return () => { mounted = false }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const runningJob = useMemo(
    () => jobs.find((job) => job.status === 'queued' || job.status === 'running') ?? null,
    [jobs],
  )

  useEffect(() => {
    const interval = window.setInterval(() => {
      void fetchState(false).catch(() => undefined)
    }, runningJob ? 1500 : 7000)
    return () => window.clearInterval(interval)
  }, [fetchState, runningJob])

  const candidate = useMemo(
    () => dashboard?.models.find((model) => model.status === 'candidate' && !isBaseline(model)) ?? null,
    [dashboard?.models],
  )
  const evaluation = candidate && dashboard ? dashboard.evaluations[candidate.version_id] ?? null : null
  const feedback = dashboard?.feedback ?? null
  const baseline = dashboard?.active_model ?? null
  const baselineHistory = dashboard?.models.filter(isBaseline).sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at)) ?? []
  const unregisteredRuns = trainerRuns.filter((run) => !run.registered_version)

  const refresh = async () => {
    setBusy(true)
    try {
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 5000)
    } finally {
      setBusy(false)
    }
  }

  const adoptBaseline = async (run: MiiragTrainerRunSummary) => {
    if (!window.confirm(`Use “${run.display_name}” as the MIIRAG V0 baseline?`)) return
    setBusy(true)
    try {
      await adoptMiiragBaselineFromTrainer(run.run_id)
      await loadActiveMiiragModel()
      addToast('Trainer run registered as the active V0 baseline.', 'success', 3500)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const startAdaptationHandoff = async () => {
    setBusy(true)
    try {
      const next = await prepareMiiragAdaptation()
      window.sessionStorage.setItem(HANDOFF_STORAGE_KEY, JSON.stringify(next))
      setHandoff(next)
      addToast('Feedback batch frozen. Trainer will open with this Human Loop adaptation.', 'success', 3500)
      navigate(`/trainer?handoff=${encodeURIComponent(next.handoff_id)}`)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6500)
    } finally {
      setBusy(false)
    }
  }

  const adoptCandidate = async (run: MiiragTrainerRunSummary) => {
    if (!handoff) return
    if (!window.confirm(`Attach “${run.display_name}” as candidate ${handoff.candidate_version}?`)) return
    setBusy(true)
    try {
      await adoptMiiragCandidateFromTrainer(run.run_id, handoff.handoff_id)
      window.sessionStorage.removeItem(HANDOFF_STORAGE_KEY)
      setHandoff(null)
      addToast('Trainer run attached as the V1 candidate. Evaluate it before promotion.', 'success', 4000)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6500)
    } finally {
      setBusy(false)
    }
  }

  const evaluateCandidate = async () => {
    if (!candidate) return
    setBusy(true)
    try {
      await startMiiragEvaluateCandidate(candidate.version_id)
      addToast('V0 vs V1 evaluation started.', 'success', 2500)
      await fetchState(false)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const promote = async () => {
    if (!candidate || !evaluation?.passed) return
    if (!window.confirm(`Promote ${candidate.version_id} and make it the active annotation model?`)) return
    setBusy(true)
    try {
      await promoteMiiragCandidate(candidate.version_id)
      await loadActiveMiiragModel()
      addToast('V1 promoted and loaded for annotation.', 'success', 3500)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const reject = async () => {
    if (!candidate) return
    if (!window.confirm(`Reject ${candidate.version_id}? V0 remains active.`)) return
    setBusy(true)
    try {
      await rejectMiiragCandidate(candidate.version_id)
      addToast('Candidate rejected. The active model did not change.', 'success', 3000)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const rollback = async (version: string) => {
    if (!window.confirm(`Roll back to ${version} and load it for annotation?`)) return
    setBusy(true)
    try {
      await rollbackMiiragModel(version)
      await loadActiveMiiragModel()
      addToast('Rollback completed and the restored model is loaded.', 'success', 3500)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const saveSettings = async () => {
    if (!settings) return
    if (settings.threshold < 1 || settings.minimum_corrected < 0 || settings.minimum_corrected > settings.threshold) {
      addToast('Check the threshold and minimum corrected/redrawn values.', 'error', 4000)
      return
    }
    if (settings.eligible_outcomes.length === 0) {
      addToast('Select at least one supervised feedback outcome.', 'error', 4000)
      return
    }
    setBusy(true)
    try {
      await updateMiiragProjectConfig({
        enabled: settings.enabled,
        threshold: settings.threshold,
        minimum_corrected: settings.minimum_corrected,
        eligible_outcomes: settings.eligible_outcomes,
        manual_promotion: settings.manual_promotion,
      })
      setSettingsDirty(false)
      addToast('Human Loop policy saved. No training was started.', 'success', 3000)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  if (loading && !dashboard) {
    return <div className="flex h-full items-center justify-center bg-gray-900 text-gray-300">Loading Human Loop…</div>
  }

  if (!dashboard || !settings) {
    return (
      <div className="h-full overflow-y-auto bg-gray-900 p-6 text-gray-200">
        <div className="mx-auto max-w-3xl rounded-xl border border-red-800 bg-red-950/30 p-5">
          <div className="font-semibold text-red-200">Human Loop could not load</div>
          <div className="mt-2 text-sm text-red-300">{error || 'Unknown error'}</div>
          <button className="btn-secondary mt-4" onClick={() => void refresh()}>Retry</button>
        </div>
      </div>
    )
  }

  if (!dashboard.dataset_loaded) {
    return (
      <div className="h-full overflow-y-auto bg-gray-900 text-gray-200">
        <main className="mx-auto flex min-h-full max-w-3xl items-center px-5 py-10">
          <div className="w-full rounded-2xl border border-gray-700 bg-gray-800/70 p-7 shadow-panel">
            <div className="text-xs font-semibold uppercase tracking-widest text-blue-300">Human Loop · Step 1</div>
            <h1 className="mt-2 text-2xl font-bold text-gray-50">Load the dataset first</h1>
            <p className="mt-3 text-sm leading-relaxed text-gray-400">
              Dataset selection belongs to Setup. Human Loop uses that exact dataset and never maintains a second dataset selector.
            </p>
            <button className="btn-primary mt-6" onClick={() => navigate('/setup')}>Open Setup</button>
          </div>
        </main>
      </div>
    )
  }

  const hasBaseline = Boolean(baseline)
  const feedbackReady = Boolean(feedback?.ready)
  const evaluated = Boolean(evaluation)
  const newestActiveIsAdapted = Boolean(baseline?.parent_version)

  let primaryTitle = 'Train a baseline in Trainer'
  let primaryDescription = 'Human Loop needs a trained model before feedback collection can begin.'
  let primaryAction = <button className="btn-primary" onClick={() => navigate('/trainer')}>Open Trainer</button>
  if (baseline && !feedbackReady) {
    primaryTitle = 'Collect Human Loop feedback'
    primaryDescription = `Review model proposals in Annotator. ${feedback?.eligible_records ?? 0} of ${feedback?.threshold ?? settings.threshold} eligible records are ready.`
    primaryAction = <button className="btn-primary" onClick={() => navigate('/annotate')}>Open Annotator</button>
  } else if (baseline && feedbackReady && !candidate && !handoff) {
    primaryTitle = 'Feedback threshold reached'
    primaryDescription = 'Freeze the eligible feedback and send the adaptation job to Trainer. Training parameters will be reviewed there, not here.'
    primaryAction = <button className="btn-primary" disabled={busy} onClick={() => void startAdaptationHandoff()}>Prepare V1 in Trainer</button>
  } else if (handoff && !candidate) {
    primaryTitle = 'V1 training handoff is ready'
    primaryDescription = 'Complete the adaptation run in Trainer, then return here and attach the completed run as the candidate.'
    primaryAction = <button className="btn-primary" onClick={() => navigate(`/trainer?handoff=${encodeURIComponent(handoff.handoff_id)}`)}>Continue in Trainer</button>
  } else if (candidate && !evaluation) {
    primaryTitle = 'Evaluate V1 against V0'
    primaryDescription = 'MIIRAG will compare the candidate against the active parent using the frozen evaluation policy before any model can be promoted.'
    primaryAction = <button className="btn-primary" disabled={busy || Boolean(runningJob)} onClick={() => void evaluateCandidate()}>Evaluate V1</button>
  } else if (candidate && evaluation) {
    primaryTitle = evaluation.passed ? 'Candidate passed the evaluation gate' : 'Candidate did not pass the evaluation gate'
    primaryDescription = evaluation.passed
      ? 'Review the result, test the model if desired, then choose whether to promote it.'
      : 'Keep V0 active or reject this candidate. Training never changes the active model automatically.'
    primaryAction = evaluation.passed
      ? <div className="flex flex-wrap gap-2"><button className="btn-primary" disabled={busy} onClick={() => void promote()}>Promote V1</button><button className="btn-secondary" onClick={() => navigate('/annotate')}>Open Annotator</button></div>
      : <button className="btn-secondary" disabled={busy} onClick={() => void reject()}>Reject candidate</button>
  } else if (newestActiveIsAdapted) {
    primaryTitle = 'Human Loop cycle completed'
    primaryDescription = 'The promoted model is active. New feedback now belongs to this model version and starts the next cycle.'
    primaryAction = <button className="btn-primary" onClick={() => navigate('/annotate')}>Continue annotating</button>
  }

  return (
    <div className="h-full overflow-y-auto bg-gray-900 text-gray-100">
      <header className="sticky top-0 z-20 border-b border-gray-700 bg-gray-900/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-5 py-3">
          <button className="btn-secondary" onClick={() => navigate('/annotate')}>← Annotator</button>
          <div className="min-w-0 flex-1">
            <h1 className="text-base font-semibold">MIIRAG Human Loop</h1>
            <p className="truncate text-xs text-gray-500">Human feedback → Trainer adaptation → evaluation → human-controlled promotion</p>
          </div>
          <button className="btn-secondary text-xs" disabled={busy} onClick={() => void refresh()}>{busy ? 'Working…' : 'Refresh'}</button>
        </div>
        <nav className="mx-auto flex max-w-7xl gap-1 overflow-x-auto px-5 pb-3" aria-label="Human Loop sections">
          {([
            ['overview', 'Overview'],
            ['feedback', 'Feedback'],
            ['models', 'Models'],
            ['settings', 'Settings'],
          ] as [Tab, string][]).map(([value, label]) => (
            <button
              key={value}
              className={tab === value ? 'btn-primary whitespace-nowrap text-xs' : 'btn-ghost whitespace-nowrap text-xs'}
              onClick={() => setTab(value)}
            >{label}</button>
          ))}
        </nav>
      </header>

      <main className="mx-auto max-w-7xl space-y-4 px-5 py-5">
        {error && <div className="rounded-lg border border-red-800 bg-red-950/25 p-3 text-sm text-red-200">{error}</div>}

        {tab === 'overview' && (
          <>
            <Section title="Human Loop lifecycle" description="Training happens in Trainer. This page decides when feedback is ready, tracks model lineage, evaluates candidates, and controls promotion.">
              <LifecycleRail
                hasBaseline={hasBaseline}
                feedbackReady={feedbackReady}
                candidate={Boolean(candidate)}
                evaluated={evaluated}
                promoted={newestActiveIsAdapted}
              />
            </Section>

            <section className="rounded-xl border border-blue-800/60 bg-blue-950/20 p-5">
              <div className="text-xs font-semibold uppercase tracking-wider text-blue-300">Recommended next action</div>
              <h2 className="mt-1 text-xl font-semibold text-gray-50">{primaryTitle}</h2>
              <p className="mt-2 max-w-3xl text-sm leading-relaxed text-gray-300">{primaryDescription}</p>
              <div className="mt-4">{primaryAction}</div>
            </section>

            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Stat label="Active model" value={baseline?.version_id || 'No baseline'} detail={baseline ? `${metadataText(baseline, 'model_size') || 'YOLO'} · ${baseline.model_family}` : 'Train in Trainer first'} good={Boolean(baseline)} />
              <Stat label="Feedback" value={feedback ? `${feedback.eligible_records} / ${feedback.threshold}` : 'Not collecting'} detail={feedback?.ready ? 'Threshold reached' : 'Eligible reviewed records'} good={feedback?.ready} />
              <Stat label="Candidate" value={candidate?.version_id || 'None'} detail={candidate ? 'Not active until promoted' : 'Created only after feedback is ready'} />
              <Stat label="Evaluation" value={evaluation ? (evaluation.passed ? 'PASS' : 'FAIL') : 'Not evaluated'} detail={evaluation ? `${evaluation.results.length} persisted rules` : 'Required before promotion'} good={evaluation ? evaluation.passed : undefined} />
            </div>

            {!baseline && (
              <Section title="Choose the baseline from Trainer" description="Train the model once in Trainer, then attach the completed run here. Human Loop does not duplicate model, checkpoint, split or hardware controls.">
                <div className="space-y-2">
                  {unregisteredRuns.length > 0 ? unregisteredRuns.slice(0, 4).map((run) => (
                    <TrainerRunCard key={run.run_id} run={run} actionLabel="Use as V0" disabled={busy} onAction={() => void adoptBaseline(run)} />
                  )) : (
                    <div className="rounded-lg border border-dashed border-gray-700 p-5 text-center text-sm text-gray-400">
                      No unregistered completed YOLO11 Segmentation run is available yet.
                      <div><button className="btn-primary mt-3" onClick={() => navigate('/trainer')}>Train baseline</button></div>
                    </div>
                  )}
                </div>
              </Section>
            )}

            {handoff && !candidate && (
              <Section title="Pending V1 Trainer handoff" description={`Feedback batch ${handoff.batch_id} is frozen and belongs to parent ${handoff.parent_version}. Only a Trainer run initialized from that exact parent checkpoint can be attached.`}>
                <div className="grid gap-3 sm:grid-cols-3">
                  <Stat label="Feedback train" value={String(handoff.train_count)} />
                  <Stat label="Feedback validation" value={String(handoff.validation_count)} />
                  <Stat label="Candidate name" value={handoff.candidate_version} />
                </div>
                <div className="mt-4 space-y-2">
                  {unregisteredRuns.length > 0 ? unregisteredRuns.slice(0, 5).map((run) => (
                    <TrainerRunCard key={run.run_id} run={run} actionLabel="Use as V1 candidate" disabled={busy} onAction={() => void adoptCandidate(run)} />
                  )) : <p className="text-sm text-gray-400">Finish the adaptation run in Trainer, then return here.</p>}
                </div>
              </Section>
            )}

            {candidate && evaluation && (
              <Section title="V0 vs V1 evaluation" description="The active model is never replaced automatically. Promotion is a separate human decision after the persisted comparison.">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead className="text-xs uppercase text-gray-500"><tr><th className="py-2 pr-3">Metric</th><th className="py-2 pr-3">V0</th><th className="py-2 pr-3">V1</th><th className="py-2 pr-3">Change</th><th className="py-2">Gate</th></tr></thead>
                    <tbody className="divide-y divide-gray-800">
                      {evaluation.results.map((result) => (
                        <tr key={result.rule.metric}><td className="py-2 pr-3 font-medium text-gray-200">{result.rule.metric}</td><td className="py-2 pr-3">{formatNumber(result.baseline_value, 4)}</td><td className="py-2 pr-3">{formatNumber(result.candidate_value, 4)}</td><td className="py-2 pr-3">{formatNumber(result.improvement, 4)}</td><td className={result.passed ? 'py-2 text-emerald-300' : 'py-2 text-red-300'}>{result.passed ? 'Pass' : 'Fail'}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="mt-4 flex flex-wrap gap-2">
                  <button className="btn-secondary" onClick={() => navigate('/annotate')}>Test in Annotator</button>
                  {evaluation.passed && <button className="btn-primary" disabled={busy} onClick={() => void promote()}>Promote V1</button>}
                  <button className="btn-secondary" disabled={busy} onClick={() => void reject()}>Keep V0 / Reject V1</button>
                </div>
              </Section>
            )}
          </>
        )}

        {tab === 'feedback' && (
          <>
            <Section title="Feedback signals" description="MIIRAG preserves all four human outcomes. Rejected proposals are valuable negative/error evidence even though they do not contain positive target geometry for ordinary supervised segmentation.">
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {OUTCOME_ORDER.map((outcome) => (
                  <div key={outcome} className="rounded-lg border border-gray-700 bg-gray-900/40 p-3">
                    <div className="flex items-center justify-between gap-2"><div className="font-semibold text-gray-100">{OUTCOME_COPY[outcome].label}</div><div className="text-xl font-bold text-gray-200">{analytics?.outcomes[outcome] ?? 0}</div></div>
                    <p className="mt-2 text-xs leading-relaxed text-gray-400">{OUTCOME_COPY[outcome].description}</p>
                    <div className="mt-2 rounded bg-gray-800 px-2 py-1 text-[11px] text-blue-200">{OUTCOME_COPY[outcome].signal}</div>
                  </div>
                ))}
              </div>
            </Section>

            <Section title="Human-effort analytics" description="These measures complement model-quality metrics because MIIRAG's objective is to reduce the amount of human correction required.">
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <Stat label="Acceptance rate" value={formatPercent(analytics?.rates.acceptance_rate)} />
                <Stat label="Correction rate" value={formatPercent(analytics?.rates.correction_rate)} />
                <Stat label="Redraw rate" value={formatPercent(analytics?.rates.redraw_rate)} />
                <Stat label="Median review time" value={analytics?.effort.median_duration_seconds != null ? `${analytics.effort.median_duration_seconds.toFixed(1)}s` : '—'} />
              </div>
              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                <Stat label="Mean edits" value={formatNumber(analytics?.effort.mean_edit_count, 1)} detail={`${analytics?.effort.edit_count_samples ?? 0} records with edit counts`} />
                <Stat label="Mean interaction rounds" value={formatNumber(analytics?.effort.mean_interaction_rounds, 1)} detail={`${analytics?.effort.interaction_round_samples ?? 0} records with interaction-round data`} />
              </div>
            </Section>

            <Section title="Recent reviews" description="A compact audit view of the latest feedback attributed to the active model.">
              {analytics?.recent.length ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead className="text-xs uppercase text-gray-500"><tr><th className="py-2 pr-3">Image</th><th className="py-2 pr-3">Outcome</th><th className="py-2 pr-3">Time</th><th className="py-2 pr-3">Edits</th><th className="py-2">Supervised batch</th></tr></thead>
                    <tbody className="divide-y divide-gray-800">
                      {analytics.recent.map((record) => (
                        <tr key={record.feedback_session_id}><td className="py-2 pr-3 text-gray-200">{record.image_id}</td><td className="py-2 pr-3">{OUTCOME_COPY[record.outcome].label}</td><td className="py-2 pr-3">{record.duration_seconds.toFixed(1)}s</td><td className="py-2 pr-3">{record.edit_count ?? '—'}</td><td className="py-2">{record.eligible_for_supervised_batch ? 'Yes' : record.outcome === 'rejected' ? 'Negative signal' : 'No'}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : <p className="text-sm text-gray-400">No Human Loop feedback has been recorded for the active model yet.</p>}
            </Section>
          </>
        )}

        {tab === 'models' && (
          <>
            <Section title="Model lifecycle" description="Trainer produces checkpoints. Human Loop adds lineage, evaluation state, promotion and rollback without overwriting previous models.">
              <div className="space-y-3">
                {[...(dashboard.models || [])].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at)).map((model) => {
                  const trainerRunId = metadataText(model, 'trainer_run_id')
                  return (
                    <div key={model.version_id} className="rounded-lg border border-gray-700 bg-gray-900/40 p-4">
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div><div className="font-semibold text-gray-100">{model.version_id}</div><div className="mt-1 text-xs text-gray-500">{model.parent_version ? `Parent: ${model.parent_version}` : 'Baseline'} · {model.model_family}</div></div>
                        <span className={`rounded-full border px-2 py-0.5 text-xs ${model.status === 'active' ? 'border-emerald-700 text-emerald-300' : model.status === 'candidate' ? 'border-blue-700 text-blue-300' : model.status === 'rejected' ? 'border-red-800 text-red-300' : 'border-gray-600 text-gray-300'}`}>{model.status}</span>
                      </div>
                      <div className="mt-3 flex flex-wrap gap-2 text-xs text-gray-400"><span>Source: {metadataText(model, 'training_owner') || 'legacy MIIRAG'}</span>{trainerRunId && <span>Trainer run: {trainerRunId}</span>}{metadataText(model, 'feedback_batch_id') && <span>Feedback batch: {metadataText(model, 'feedback_batch_id')}</span>}</div>
                      <div className="mt-3 flex flex-wrap gap-2">
                        {trainerRunId && <button className="btn-secondary text-xs" onClick={() => navigate('/trainer')}>View Trainer runs</button>}
                        {model.status === 'superseded' && <button className="btn-secondary text-xs" disabled={busy} onClick={() => void rollback(model.version_id)}>Rollback to this model</button>}
                      </div>
                    </div>
                  )
                })}
                {dashboard.models.length === 0 && <p className="text-sm text-gray-400">No MIIRAG model lineage exists yet. Train a baseline in Trainer first.</p>}
              </div>
            </Section>

            {trainerRuns.length > 0 && (
              <Section title="Trainer run history" description="Training details remain in Trainer rather than being duplicated in Human Loop.">
                <div className="space-y-2">{trainerRuns.slice(0, 8).map((run) => <TrainerRunCard key={run.run_id} run={run} />)}</div>
                <button className="btn-secondary mt-4" onClick={() => navigate('/trainer')}>Open full Training Runs</button>
              </Section>
            )}
          </>
        )}

        {tab === 'settings' && (
          <Section title="Human Loop policy" description="Only feedback and promotion policy lives here. Model family, checkpoint, epochs, batch size, image size, device, workers and AMP are intentionally owned by Trainer.">
            <div className="rounded-lg border border-blue-900/60 bg-blue-950/20 p-3 text-sm text-blue-100">
              <strong>One training owner:</strong> change training parameters in Trainer. Changing this policy never starts training.
            </div>
            <div className="mt-4 flex items-center justify-between rounded-lg border border-gray-700 bg-gray-900/50 p-3">
              <div><div className="font-medium text-gray-100">Enable Human Loop</div><div className="mt-1 text-xs text-gray-500">Capture proposals and review outcomes for the active MIIRAG model.</div></div>
              <input type="checkbox" className={checkClass} checked={settings.enabled} onChange={(event) => { setSettings({ ...settings, enabled: event.target.checked }); setSettingsDirty(true) }} />
            </div>
            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              <label><span className="mb-1 block text-xs font-medium text-gray-300">Eligible feedback threshold</span><input type="number" min={1} className={inputClass} value={settings.threshold} onChange={(event) => { setSettings({ ...settings, threshold: Number(event.target.value) }); setSettingsDirty(true) }} /><span className="mt-1 block text-[11px] text-gray-500">When this many supervised records are ready, Human Loop can freeze the next adaptation batch.</span></label>
              <label><span className="mb-1 block text-xs font-medium text-gray-300">Minimum corrected or redrawn</span><input type="number" min={0} className={inputClass} value={settings.minimum_corrected} onChange={(event) => { setSettings({ ...settings, minimum_corrected: Number(event.target.value) }); setSettingsDirty(true) }} /><span className="mt-1 block text-[11px] text-gray-500">Guarantees that an adaptation batch contains actual correction evidence.</span></label>
            </div>
            <div className="mt-5">
              <div className="text-sm font-semibold text-gray-200">Supervised batch outcomes</div>
              <p className="mt-1 text-xs text-gray-500">Rejected proposals remain stored as negative/error signals. They normally stay outside ordinary supervised geometry training because they do not contain a positive target mask.</p>
              <div className="mt-3 grid gap-2 sm:grid-cols-2">
                {OUTCOME_ORDER.map((outcome) => {
                  const supervised = outcome !== 'rejected'
                  const checked = settings.eligible_outcomes.includes(outcome)
                  return (
                    <label key={outcome} className={`flex gap-3 rounded-lg border p-3 ${supervised ? 'border-gray-700 bg-gray-900/40' : 'border-amber-900/60 bg-amber-950/10'}`}>
                      <input
                        type="checkbox"
                        className={checkClass}
                        checked={checked}
                        disabled={!supervised}
                        onChange={(event) => {
                          const next = event.target.checked
                            ? [...settings.eligible_outcomes, outcome]
                            : settings.eligible_outcomes.filter((item) => item !== outcome)
                          setSettings({ ...settings, eligible_outcomes: next })
                          setSettingsDirty(true)
                        }}
                      />
                      <div><div className="text-sm font-medium text-gray-200">{OUTCOME_COPY[outcome].label}</div><div className="mt-1 text-xs text-gray-500">{OUTCOME_COPY[outcome].signal}</div></div>
                    </label>
                  )
                })}
              </div>
            </div>
            <label className="mt-5 flex items-center gap-3 rounded-lg border border-gray-700 bg-gray-900/40 p-3">
              <input type="checkbox" className={checkClass} checked={settings.manual_promotion} onChange={(event) => { setSettings({ ...settings, manual_promotion: event.target.checked }); setSettingsDirty(true) }} />
              <div><div className="text-sm font-medium text-gray-200">Require human promotion decision</div><div className="mt-1 text-xs text-gray-500">Recommended. A completed training run or passing evaluation never activates a model by itself.</div></div>
            </label>
            <div className="mt-5 flex flex-wrap items-center gap-3">
              <button className="btn-primary" disabled={!settingsDirty || busy} onClick={() => void saveSettings()}>{busy ? 'Saving…' : 'Save Human Loop policy'}</button>
              {settingsDirty && <span className="text-xs text-amber-300">Unsaved policy changes</span>}
            </div>
          </Section>
        )}
      </main>
    </div>
  )
}
