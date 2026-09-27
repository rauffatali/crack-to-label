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
  previewMiiragCandidate,
  promoteMiiragCandidate,
  rejectMiiragCandidate,
  rollbackMiiragModel,
  startMiiragEvaluateCandidate,
  updateMiiragProjectConfig,
} from '../api/miirag'
import { useStore } from '../store'
import { formatElapsed, formatRelativeTime, formatTimestamp } from '../lib/timePresentation'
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
const PREVIEW_STORAGE_KEY = 'miiragCandidatePreview'
const OUTCOMES: MiiragOutcome[] = ['accepted', 'corrected', 'redrawn', 'rejected']
const COPY: Record<MiiragOutcome, { label: string; meaning: string; role: string }> = {
  accepted: { label: 'Accepted', meaning: 'The model proposal was kept.', role: 'Validated geometry' },
  corrected: { label: 'Corrected', meaning: 'The proposal was edited and saved.', role: 'Geometry + correction evidence' },
  redrawn: { label: 'Redrawn', meaning: 'The proposal was replaced by a manual result.', role: 'Geometry + strong correction evidence' },
  rejected: { label: 'Rejected', meaning: 'The proposal was not acceptable.', role: 'Negative/error evidence' },
}

const inputClass = 'w-full rounded border border-gray-600 bg-gray-900 px-2.5 py-2 text-sm text-gray-100 outline-none transition focus:border-blue-500 focus:ring-1 focus:ring-blue-500/40'
const checkClass = 'h-4 w-4 rounded border-gray-600 bg-gray-900 text-blue-500 focus:ring-blue-500/40'

function readHandoff(): MiiragAdaptationHandoff | null {
  try {
    const raw = window.sessionStorage.getItem(HANDOFF_STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as MiiragAdaptationHandoff
    return parsed?.handoff_id ? parsed : null
  } catch {
    return null
  }
}

function isBaseline(model: MiiragModelVersion): boolean {
  return model.metadata?.baseline === true || model.metadata?.role === 'baseline'
}

function meta(model: MiiragModelVersion | null, key: string): string | null {
  const value = model?.metadata?.[key]
  return typeof value === 'string' && value.trim() ? value : null
}

function fmt(value: number | null | undefined, digits = 3): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—'
}

function pct(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—'
}

function Section({ title, description, children }: { title: string; description?: string; children: React.ReactNode }) {
  return (
    <section className="rounded-xl border border-gray-700 bg-gray-800/70 p-4 shadow-panel">
      <h2 className="text-base font-semibold text-gray-100">{title}</h2>
      {description && <p className="mt-1 text-sm leading-relaxed text-gray-400">{description}</p>}
      <div className="mt-4">{children}</div>
    </section>
  )
}

function Stat({ label, value, detail, good }: { label: string; value: string; detail?: string; good?: boolean }) {
  return (
    <div className="rounded-lg border border-gray-700 bg-gray-900/45 p-3">
      <div className="text-[11px] font-medium uppercase tracking-wide text-gray-500">{label}</div>
      <div className={`mt-1 text-lg font-semibold ${good === true ? 'text-emerald-300' : good === false ? 'text-amber-300' : 'text-gray-100'}`}>{value}</div>
      {detail && <div className="mt-1 text-xs text-gray-500">{detail}</div>}
    </div>
  )
}

function TimeLine({ label, value, detail }: { label: string; value: string | null | undefined; detail?: string }) {
  if (!value) return null
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 border-b border-gray-800 py-2 last:border-0">
      <span className="text-xs text-gray-500">{label}</span>
      <span className="text-right text-xs text-gray-300" title={value}>{formatTimestamp(value)}{detail ? ` · ${detail}` : ''}</span>
    </div>
  )
}

function Lifecycle({ hasBaseline, feedbackReady, candidate, evaluated, promoted }: { hasBaseline: boolean; feedbackReady: boolean; candidate: boolean; evaluated: boolean; promoted: boolean }) {
  const rows = [
    ['Baseline', hasBaseline, !hasBaseline],
    ['Collect feedback', feedbackReady, hasBaseline && !feedbackReady],
    ['Train candidate', candidate, feedbackReady && !candidate],
    ['Evaluate', evaluated, candidate && !evaluated],
    ['Decide', promoted, evaluated && !promoted],
  ] as const
  return (
    <div className="grid gap-2 sm:grid-cols-5">
      {rows.map(([label, done, active], index) => (
        <div key={label} className={`rounded-lg border p-3 ${done ? 'border-emerald-700/60 bg-emerald-950/20' : active ? 'border-blue-600/70 bg-blue-950/25 ring-1 ring-blue-500/30' : 'border-gray-700 bg-gray-900/35'}`}>
          <div className="text-[10px] font-semibold uppercase tracking-wider text-gray-500">Step {index + 1}</div>
          <div className={`mt-1 text-sm font-semibold ${done ? 'text-emerald-200' : active ? 'text-blue-200' : 'text-gray-400'}`}>{done ? '✓ ' : ''}{label}</div>
        </div>
      ))}
    </div>
  )
}

function RunCard({ run, label, action, disabled }: { run: MiiragTrainerRunSummary; label?: string; action?: () => void; disabled?: boolean }) {
  return (
    <div className="rounded-lg border border-gray-700 bg-gray-900/40 p-3">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="font-medium text-gray-100">{run.display_name}</div>
          <div className="mt-1 text-xs text-gray-500">{run.model_size || 'YOLO11'} · {run.epochs ?? '—'} epochs · {run.image_size ?? '—'}px · {run.device || '—'}</div>
          {run.completed_at && <div className="mt-1 text-xs text-gray-500" title={run.completed_at}>Completed {formatTimestamp(run.completed_at)} · {formatRelativeTime(run.completed_at)}</div>}
        </div>
        {run.registered_version
          ? <span className="rounded-full border border-emerald-700 px-2 py-0.5 text-xs text-emerald-300">Registered</span>
          : label && action
            ? <button className="btn-primary text-xs" disabled={disabled} onClick={action}>{label}</button>
            : null}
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
  const [runs, setRuns] = useState<MiiragTrainerRunSummary[]>([])
  const [analytics, setAnalytics] = useState<MiiragFeedbackAnalytics | null>(null)
  const [handoff, setHandoff] = useState<MiiragAdaptationHandoff | null>(() => readHandoff())
  const [settings, setSettings] = useState<MiiragHumanLoopConfig | null>(null)
  const [settingsDirty, setSettingsDirty] = useState(false)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const fetchState = useCallback(async (resetSettings = false) => {
    let next = await getMiiragDashboard()
    const storedHandoff = readHandoff()
    if (storedHandoff && storedHandoff.status !== 'candidate_registered' && next.dataset_loaded && next.dataset_path) {
      const normalise = (value: string) => value.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase()
      if (normalise(next.dataset_path) !== normalise(storedHandoff.source_dataset_path)) {
        await api.loadDataset(storedHandoff.source_dataset_path, { skipValidation: true })
        next = await getMiiragDashboard()
      }
    }
    const [nextJobs, trainer] = await Promise.all([
      getMiiragJobs().catch(() => []),
      getMiiragTrainerRuns().catch(() => ({ runs: [] })),
    ])
    setDashboard(next)
    setJobs(nextJobs)
    setRuns(trainer.runs)
    setHandoff(readHandoff())
    const policy = next.human_loop ?? next.project.resolved.human_loop
    if (resetSettings || !settingsDirty) setSettings({ ...policy, eligible_outcomes: [...policy.eligible_outcomes] })
    setAnalytics(next.active_model ? await getMiiragFeedbackAnalytics(next.active_model.version_id).catch(() => null) : null)
  }, [settingsDirty])

  useEffect(() => {
    let mounted = true
    void (async () => {
      setLoading(true)
      setError(null)
      try {
        if (window.sessionStorage.getItem(PREVIEW_STORAGE_KEY)) {
          await loadActiveMiiragModel().catch(() => undefined)
          window.sessionStorage.removeItem(PREVIEW_STORAGE_KEY)
        }
        await fetchState(true)
      } catch (caught) {
        if (mounted) setError(miiragErrorMessage(caught))
      } finally {
        if (mounted) setLoading(false)
      }
    })()
    return () => { mounted = false }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const running = useMemo(() => jobs.find((job) => job.status === 'queued' || job.status === 'running') ?? null, [jobs])
  useEffect(() => {
    const timer = window.setInterval(() => void fetchState(false).catch(() => undefined), running ? 1500 : 7000)
    return () => window.clearInterval(timer)
  }, [fetchState, running])

  const candidate = dashboard?.models.find((model) => model.status === 'candidate' && !isBaseline(model)) ?? null
  const evaluation = candidate && dashboard ? dashboard.evaluations[candidate.version_id] ?? null : null
  const baseline = dashboard?.active_model ?? null
  const feedback = dashboard?.feedback ?? null
  const unregisteredRuns = runs.filter((run) => !run.registered_version)
  const feedbackReady = Boolean(feedback?.ready)
  const adaptedActive = Boolean(baseline?.parent_version)
  const lastFeedbackAt = analytics?.recent
    .map((record) => record.completed_at)
    .filter(Boolean)
    .sort((a, b) => Date.parse(b) - Date.parse(a))[0] ?? null
  const lastJob = [...jobs].sort((a, b) => Date.parse(b.finished_at ?? b.started_at ?? b.created_at) - Date.parse(a.finished_at ?? a.started_at ?? a.created_at))[0] ?? null
  const lastActivityAt = [lastFeedbackAt, evaluation?.evaluated_at, handoff?.created_at, candidate?.created_at, baseline?.created_at, lastJob?.finished_at, lastJob?.started_at]
    .filter((value): value is string => Boolean(value))
    .sort((a, b) => Date.parse(b) - Date.parse(a))[0] ?? null

  const refresh = async () => {
    setBusy(true)
    try { await fetchState(true) } catch (caught) { addToast(miiragErrorMessage(caught), 'error', 5000) } finally { setBusy(false) }
  }

  const adoptBaseline = async (run: MiiragTrainerRunSummary) => {
    if (!window.confirm(`Use “${run.display_name}” as the Human Loop baseline?`)) return
    setBusy(true)
    try {
      await adoptMiiragBaselineFromTrainer(run.run_id)
      await loadActiveMiiragModel()
      addToast('Baseline registered and loaded for annotation.', 'success', 3500)
      await fetchState(true)
    } catch (caught) { addToast(miiragErrorMessage(caught), 'error', 6000) } finally { setBusy(false) }
  }

  const prepareAdaptation = async () => {
    setBusy(true)
    try {
      const next = await prepareMiiragAdaptation()
      window.sessionStorage.setItem(HANDOFF_STORAGE_KEY, JSON.stringify(next))
      setHandoff(next)
      addToast('Feedback batch frozen. Continue in Trainer to create V1.', 'success', 3500)
      navigate(`/trainer?handoff=${encodeURIComponent(next.handoff_id)}`)
    } catch (caught) { addToast(miiragErrorMessage(caught), 'error', 6500) } finally { setBusy(false) }
  }

  const adoptCandidate = async (run: MiiragTrainerRunSummary) => {
    if (!handoff || !window.confirm(`Use “${run.display_name}” as candidate ${handoff.candidate_version}?`)) return
    setBusy(true)
    try {
      await adoptMiiragCandidateFromTrainer(run.run_id, handoff.handoff_id)
      window.sessionStorage.removeItem(HANDOFF_STORAGE_KEY)
      setHandoff(null)
      addToast('V1 candidate attached. Evaluate it before promotion.', 'success', 3500)
      await fetchState(true)
    } catch (caught) { addToast(miiragErrorMessage(caught), 'error', 6500) } finally { setBusy(false) }
  }

  const evaluate = async () => {
    if (!candidate) return
    setBusy(true)
    try {
      await startMiiragEvaluateCandidate(candidate.version_id)
      addToast('V0 versus V1 evaluation started.', 'success', 2500)
      await fetchState(false)
    } catch (caught) { addToast(miiragErrorMessage(caught), 'error', 6000) } finally { setBusy(false) }
  }

  const preview = async () => {
    if (!candidate) return
    setBusy(true)
    try {
      await previewMiiragCandidate(candidate.version_id)
      window.sessionStorage.setItem(PREVIEW_STORAGE_KEY, candidate.version_id)
      addToast('V1 preview loaded. Feedback capture is suspended until you return to Human Loop.', 'success', 4500)
      navigate('/annotate')
    } catch (caught) { addToast(miiragErrorMessage(caught), 'error', 6000); setBusy(false) }
  }

  const promote = async () => {
    if (!candidate || !evaluation?.passed || !window.confirm(`Promote ${candidate.version_id} as the active model?`)) return
    setBusy(true)
    try {
      await promoteMiiragCandidate(candidate.version_id)
      await loadActiveMiiragModel()
      addToast('V1 promoted and loaded. The previous model remains available for rollback.', 'success', 4000)
      await fetchState(true)
    } catch (caught) { addToast(miiragErrorMessage(caught), 'error', 6000) } finally { setBusy(false) }
  }

  const reject = async () => {
    if (!candidate || !window.confirm(`Reject ${candidate.version_id}? The current V0 stays active.`)) return
    setBusy(true)
    try { await rejectMiiragCandidate(candidate.version_id); await loadActiveMiiragModel(); await fetchState(true) }
    catch (caught) { addToast(miiragErrorMessage(caught), 'error', 6000) }
    finally { setBusy(false) }
  }

  const rollback = async (version: string) => {
    if (!window.confirm(`Roll back to ${version}?`)) return
    setBusy(true)
    try { await rollbackMiiragModel(version); await loadActiveMiiragModel(); await fetchState(true) }
    catch (caught) { addToast(miiragErrorMessage(caught), 'error', 6000) }
    finally { setBusy(false) }
  }

  const savePolicy = async () => {
    if (!settings) return
    if (settings.threshold < 1 || settings.minimum_corrected < 0 || settings.minimum_corrected > settings.threshold || settings.eligible_outcomes.length === 0) {
      addToast('Check the Human Loop threshold and eligible outcomes.', 'error', 4000)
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
    } catch (caught) { addToast(miiragErrorMessage(caught), 'error', 6000) } finally { setBusy(false) }
  }

  if (loading && !dashboard) return <div className="flex h-full items-center justify-center bg-gray-900 text-gray-300">Loading Human Loop…</div>
  if (!dashboard || !settings) return <div className="h-full bg-gray-900 p-6 text-red-200">Human Loop could not load. {error}<button className="btn-secondary ml-3" onClick={() => void refresh()}>Retry</button></div>

  if (!dashboard.dataset_loaded) {
    return <div className="flex h-full items-center justify-center bg-gray-900 p-6 text-gray-100"><div className="max-w-xl rounded-2xl border border-gray-700 bg-gray-800/70 p-7"><div className="text-xs font-semibold uppercase tracking-wider text-blue-300">Step 1</div><h1 className="mt-2 text-2xl font-bold">Load a dataset</h1><p className="mt-3 text-sm text-gray-400">Dataset selection belongs to Setup. Human Loop never maintains a second dataset selector.</p><button className="btn-primary mt-5" onClick={() => navigate('/setup')}>Open Setup</button></div></div>
  }

  let nextTitle = 'Train a baseline in Trainer'
  let nextDescription = 'Human Loop needs one completed YOLO11 Segmentation training run before feedback collection starts.'
  let nextAction: React.ReactNode = <button className="btn-primary" onClick={() => navigate('/trainer')}>Open Trainer</button>
  if (baseline && !feedbackReady) {
    nextTitle = 'Collect Human Loop feedback'
    nextDescription = `Review predictions in Annotator. ${feedback?.eligible_records ?? 0} of ${feedback?.threshold ?? settings.threshold} eligible reviews are ready.`
    nextAction = <button className="btn-primary" onClick={() => navigate('/annotate')}>Open Annotator</button>
  } else if (baseline && feedbackReady && !candidate && !handoff) {
    nextTitle = 'Feedback is ready for adaptation'
    nextDescription = 'Freeze the reviewed feedback, then Trainer will handle every training parameter and the V1 run.'
    nextAction = <button className="btn-primary" disabled={busy} onClick={() => void prepareAdaptation()}>Prepare V1 in Trainer</button>
  } else if (handoff && !candidate) {
    nextTitle = 'Complete V1 training in Trainer'
    nextDescription = 'The feedback membership and parent checkpoint are frozen. Finish the standard Trainer workflow and return here.'
    nextAction = <button className="btn-primary" onClick={() => navigate(`/trainer?handoff=${encodeURIComponent(handoff.handoff_id)}`)}>Continue in Trainer</button>
  } else if (candidate && !evaluation) {
    nextTitle = 'Evaluate V1 against V0'
    nextDescription = 'Evaluation is mandatory before promotion. Training never activates a model automatically.'
    nextAction = <button className="btn-primary" disabled={busy || Boolean(running)} onClick={() => void evaluate()}>Evaluate V1</button>
  } else if (candidate && evaluation) {
    nextTitle = evaluation.passed ? 'V1 passed the evaluation gate' : 'V1 did not pass the evaluation gate'
    nextDescription = evaluation.passed ? 'Preview V1 in Annotator if desired, then decide whether to promote it.' : 'Keep the current model or reject this candidate.'
    nextAction = evaluation.passed
      ? <div className="flex flex-wrap gap-2"><button className="btn-secondary" disabled={busy} onClick={() => void preview()}>Preview V1 in Annotator</button><button className="btn-primary" disabled={busy} onClick={() => void promote()}>Promote V1</button><button className="btn-secondary" disabled={busy} onClick={() => void reject()}>Keep V0</button></div>
      : <button className="btn-secondary" disabled={busy} onClick={() => void reject()}>Reject V1 and keep V0</button>
  } else if (adaptedActive) {
    nextTitle = 'Human Loop cycle completed'
    nextDescription = 'The promoted model is active. New feedback starts a fresh cycle for this model version.'
    nextAction = <button className="btn-primary" onClick={() => navigate('/annotate')}>Continue annotating</button>
  }

  return (
    <div className="h-full overflow-y-auto bg-gray-900 text-gray-100">
      <header className="sticky top-0 z-20 border-b border-gray-700 bg-gray-900/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-5 py-3">
          <button className="btn-secondary" onClick={() => navigate('/annotate')}>← Annotator</button>
          <div className="min-w-0 flex-1"><h1 className="text-base font-semibold">MIIRAG Human Loop</h1><p className="truncate text-xs text-gray-500">Feedback → Trainer adaptation → evaluation → human decision</p></div>
          {lastActivityAt && <div className="hidden text-right text-[11px] text-gray-500 md:block" title={lastActivityAt}><div>Last activity</div><div className="text-gray-300">{formatRelativeTime(lastActivityAt)}</div></div>}
          <button className="btn-secondary text-xs" disabled={busy} onClick={() => void refresh()}>{busy ? 'Working…' : 'Refresh'}</button>
        </div>
        <nav className="mx-auto flex max-w-7xl gap-1 overflow-x-auto px-5 pb-3">
          {([['overview', 'Overview'], ['feedback', 'Feedback'], ['models', 'Models'], ['settings', 'Settings']] as [Tab, string][]).map(([value, label]) => <button key={value} className={tab === value ? 'btn-primary whitespace-nowrap text-xs' : 'btn-ghost whitespace-nowrap text-xs'} onClick={() => setTab(value)}>{label}</button>)}
        </nav>
      </header>

      <main className="mx-auto max-w-7xl space-y-4 p-5 pb-10">
        {error && <div className="rounded-lg border border-red-800 bg-red-950/25 p-3 text-sm text-red-200">{error}</div>}

        {tab === 'overview' && <>
          <Section title="Human Loop lifecycle" description="There is one training owner: Trainer. Human Loop manages feedback, lineage, evaluation and model decisions."><Lifecycle hasBaseline={Boolean(baseline)} feedbackReady={feedbackReady} candidate={Boolean(candidate)} evaluated={Boolean(evaluation)} promoted={adaptedActive} /></Section>
          <section className="rounded-xl border border-blue-800/60 bg-blue-950/20 p-5"><div className="text-xs font-semibold uppercase tracking-wider text-blue-300">Recommended next action</div><h2 className="mt-1 text-xl font-semibold">{nextTitle}</h2><p className="mt-2 max-w-3xl text-sm text-gray-300">{nextDescription}</p><div className="mt-4">{nextAction}</div></section>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4"><Stat label="Active model" value={baseline?.version_id || 'No baseline'} good={Boolean(baseline)} detail={baseline ? `${meta(baseline, 'model_size') || 'YOLO'} · created ${formatRelativeTime(baseline.created_at)}` : 'Train in Trainer'} /><Stat label="Feedback" value={feedback ? `${feedback.eligible_records} / ${feedback.threshold}` : 'Not collecting'} good={feedback?.ready} detail={lastFeedbackAt ? `Last review ${formatRelativeTime(lastFeedbackAt)}` : undefined} /><Stat label="Candidate" value={candidate?.version_id || 'None'} detail={candidate ? `Created ${formatRelativeTime(candidate.created_at)}` : 'Never active until promoted'} /><Stat label="Evaluation" value={evaluation ? (evaluation.passed ? 'PASS' : 'FAIL') : 'Not evaluated'} good={evaluation?.passed} detail={evaluation ? `Completed ${formatRelativeTime(evaluation.evaluated_at)}` : undefined} /></div>

          {(baseline || candidate || evaluation || handoff || lastJob) && <Section title="Lifecycle timestamps" description="Key state changes are timestamped for traceability. Exact times are shown in your local timezone."><div className="rounded-lg border border-gray-700 bg-gray-900/35 px-3"><TimeLine label="Active model registered" value={baseline?.created_at} /><TimeLine label="Candidate attached" value={candidate?.created_at} /><TimeLine label="Feedback batch frozen" value={handoff?.created_at} /><TimeLine label="Candidate evaluated" value={evaluation?.evaluated_at} /><TimeLine label={lastJob?.status === 'running' ? 'Current job started' : 'Latest job finished'} value={lastJob?.status === 'running' ? lastJob.started_at : lastJob?.finished_at} detail={lastJob?.started_at ? `duration ${formatElapsed(lastJob.started_at, lastJob.finished_at)}` : undefined} /></div></Section>}

          {!baseline && <Section title="Choose a baseline from Trainer" description="Only completed, verified YOLO11 Segmentation runs are offered. Training details stay in Trainer."><div className="space-y-2">{unregisteredRuns.length ? unregisteredRuns.slice(0, 5).map((run) => <RunCard key={run.run_id} run={run} label="Use as V0" disabled={busy} action={() => void adoptBaseline(run)} />) : <div className="rounded-lg border border-dashed border-gray-700 p-5 text-center text-sm text-gray-400">No completed unregistered segmentation run yet.<div><button className="btn-primary mt-3" onClick={() => navigate('/trainer')}>Train baseline</button></div></div>}</div></Section>}

          {handoff && !candidate && <Section title="Pending V1 Trainer handoff" description={`Feedback batch ${handoff.batch_id} was frozen ${formatTimestamp(handoff.created_at)} from ${handoff.parent_version}.`}><div className="grid gap-3 sm:grid-cols-3"><Stat label="Train feedback" value={String(handoff.train_count)} /><Stat label="Validation feedback" value={String(handoff.validation_count)} /><Stat label="Candidate" value={handoff.candidate_version} detail={`Frozen ${formatRelativeTime(handoff.created_at)}`} /></div><div className="mt-4 space-y-2">{unregisteredRuns.length ? unregisteredRuns.slice(0, 5).map((run) => <RunCard key={run.run_id} run={run} label="Use as V1" disabled={busy} action={() => void adoptCandidate(run)} />) : <p className="text-sm text-gray-400">Finish the adaptation run in Trainer, then return here.</p>}</div></Section>}

          {candidate && evaluation && <Section title="V0 vs V1 evaluation" description={`Evaluated ${formatTimestamp(evaluation.evaluated_at)}. Promotion is always a separate human decision; candidate preview does not change registry state.`}><div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead className="text-xs uppercase text-gray-500"><tr><th className="py-2 pr-3">Metric</th><th className="py-2 pr-3">V0</th><th className="py-2 pr-3">V1</th><th className="py-2 pr-3">Change</th><th className="py-2">Gate</th></tr></thead><tbody className="divide-y divide-gray-800">{evaluation.results.map((result) => <tr key={result.rule.metric}><td className="py-2 pr-3 font-medium">{result.rule.metric}</td><td className="py-2 pr-3">{fmt(result.baseline_value, 4)}</td><td className="py-2 pr-3">{fmt(result.candidate_value, 4)}</td><td className="py-2 pr-3">{fmt(result.improvement, 4)}</td><td className={result.passed ? 'py-2 text-emerald-300' : 'py-2 text-red-300'}>{result.passed ? 'Pass' : 'Fail'}</td></tr>)}</tbody></table></div><div className="mt-4 flex flex-wrap gap-2">{evaluation.passed && <><button className="btn-secondary" disabled={busy} onClick={() => void preview()}>Preview V1 in Annotator</button><button className="btn-primary" disabled={busy} onClick={() => void promote()}>Promote V1</button></>}<button className="btn-secondary" disabled={busy} onClick={() => void reject()}>Keep V0 / Reject V1</button></div></Section>}
        </>}

        {tab === 'feedback' && <>
          <Section title="Feedback signals" description="All four outcomes are kept. Rejected proposals are valuable negative evidence but are not positive segmentation targets."><div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">{OUTCOMES.map((outcome) => <div key={outcome} className="rounded-lg border border-gray-700 bg-gray-900/40 p-3"><div className="flex justify-between gap-2"><div className="font-semibold">{COPY[outcome].label}</div><div className="text-xl font-bold">{analytics?.outcomes[outcome] ?? 0}</div></div><p className="mt-2 text-xs text-gray-400">{COPY[outcome].meaning}</p><div className="mt-2 rounded bg-gray-800 px-2 py-1 text-[11px] text-blue-200">{COPY[outcome].role}</div></div>)}</div></Section>
          <Section title="Human-effort analytics" description="These metrics measure whether future suggestions require less human work."><div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4"><Stat label="Acceptance rate" value={pct(analytics?.rates.acceptance_rate)} /><Stat label="Correction rate" value={pct(analytics?.rates.correction_rate)} /><Stat label="Redraw rate" value={pct(analytics?.rates.redraw_rate)} /><Stat label="Median review time" value={analytics?.effort.median_duration_seconds != null ? `${analytics.effort.median_duration_seconds.toFixed(1)}s` : '—'} /></div><div className="mt-3 grid gap-3 sm:grid-cols-2"><Stat label="Mean edits" value={fmt(analytics?.effort.mean_edit_count, 1)} /><Stat label="Mean interaction rounds" value={fmt(analytics?.effort.mean_interaction_rounds, 1)} /></div></Section>
          <Section title="Recent reviews" description={lastFeedbackAt ? `Last feedback ${formatTimestamp(lastFeedbackAt)}.` : undefined}><div className="overflow-x-auto">{analytics?.recent.length ? <table className="w-full text-left text-sm"><thead className="text-xs uppercase text-gray-500"><tr><th className="py-2 pr-3">Reviewed at</th><th className="py-2 pr-3">Image</th><th className="py-2 pr-3">Outcome</th><th className="py-2 pr-3">Review time</th><th className="py-2">Training role</th></tr></thead><tbody className="divide-y divide-gray-800">{analytics.recent.map((record) => <tr key={record.feedback_session_id}><td className="whitespace-nowrap py-2 pr-3 text-xs text-gray-400" title={record.completed_at}>{formatTimestamp(record.completed_at)}</td><td className="py-2 pr-3">{record.image_id}</td><td className="py-2 pr-3">{COPY[record.outcome].label}</td><td className="py-2 pr-3">{record.duration_seconds.toFixed(1)}s</td><td className="py-2">{record.eligible_for_supervised_batch ? 'Supervised' : record.outcome === 'rejected' ? 'Negative signal' : 'Not eligible'}</td></tr>)}</tbody></table> : <p className="text-sm text-gray-400">No feedback recorded for the active model yet.</p>}</div></Section>
        </>}

        {tab === 'models' && <>
          <Section title="Model lifecycle" description="Trainer owns checkpoints and training history. Human Loop adds parentage, candidate state, promotion and rollback."><div className="space-y-3">{[...dashboard.models].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at)).map((model) => <div key={model.version_id} className="rounded-lg border border-gray-700 bg-gray-900/40 p-4"><div className="flex flex-wrap items-start justify-between gap-2"><div><div className="font-semibold">{model.version_id}</div><div className="mt-1 text-xs text-gray-500">{model.parent_version ? `Parent: ${model.parent_version}` : 'Baseline'} · {model.model_family}</div><div className="mt-1 text-xs text-gray-500" title={model.created_at}>Registered {formatTimestamp(model.created_at)} · {formatRelativeTime(model.created_at)}</div></div><span className="rounded-full border border-gray-600 px-2 py-0.5 text-xs">{model.status}</span></div><div className="mt-3 text-xs text-gray-400">Source: {meta(model, 'training_owner') || 'legacy MIIRAG'}{meta(model, 'feedback_batch_id') ? ` · Feedback: ${meta(model, 'feedback_batch_id')}` : ''}</div><div className="mt-3 flex flex-wrap gap-2">{meta(model, 'trainer_run_id') && <button className="btn-secondary text-xs" onClick={() => navigate('/trainer')}>View Trainer runs</button>}{model.status === 'superseded' && <button className="btn-secondary text-xs" disabled={busy} onClick={() => void rollback(model.version_id)}>Rollback</button>}</div></div>)}{dashboard.models.length === 0 && <p className="text-sm text-gray-400">No model lineage yet.</p>}</div></Section>
          {runs.length > 0 && <Section title="Training history" description="Detailed training controls and curves remain in Trainer. Completion times help distinguish similar runs."><div className="space-y-2">{runs.slice(0, 8).map((run) => <RunCard key={run.run_id} run={run} />)}</div><button className="btn-secondary mt-4" onClick={() => navigate('/trainer')}>Open Training Runs</button></Section>}
          {jobs.length > 0 && <Section title="Human Loop job history" description="Evaluation and lifecycle jobs retain their own execution timestamps."><div className="space-y-2">{[...jobs].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at)).slice(0, 8).map((job) => <div key={job.job_id} className="rounded-lg border border-gray-700 bg-gray-900/40 p-3"><div className="flex flex-wrap items-start justify-between gap-3"><div><div className="font-medium text-gray-100">{job.kind}</div><div className="mt-1 text-xs text-gray-500">Created {formatTimestamp(job.created_at)}{job.started_at ? ` · started ${formatTimestamp(job.started_at)}` : ''}{job.finished_at ? ` · finished ${formatTimestamp(job.finished_at)}` : ''}</div></div><span className="rounded-full border border-gray-600 px-2 py-0.5 text-xs">{job.status}</span></div>{job.started_at && <div className="mt-2 text-xs text-gray-500">Duration: {formatElapsed(job.started_at, job.finished_at)}</div>}</div>)}</div></Section>}
        </>}

        {tab === 'settings' && <Section title="Human Loop policy" description="Only feedback and promotion policy belongs here. All training configuration belongs to Trainer."><div className="rounded-lg border border-blue-900/60 bg-blue-950/20 p-3 text-sm text-blue-100"><strong>No duplicate training controls:</strong> model, checkpoint, split, epochs, batch, image size, device, workers and AMP are intentionally configured only in Trainer.</div><div className="mt-4 flex items-center justify-between rounded-lg border border-gray-700 bg-gray-900/50 p-3"><div><div className="font-medium">Enable Human Loop</div><div className="mt-1 text-xs text-gray-500">Capture review outcomes for the active MIIRAG model.</div></div><input type="checkbox" className={checkClass} checked={settings.enabled} onChange={(event) => { setSettings({ ...settings, enabled: event.target.checked }); setSettingsDirty(true) }} /></div><div className="mt-4 grid gap-4 sm:grid-cols-2"><label><span className="mb-1 block text-xs font-medium">Feedback threshold</span><input type="number" min={1} className={inputClass} value={settings.threshold} onChange={(event) => { setSettings({ ...settings, threshold: Number(event.target.value) }); setSettingsDirty(true) }} /></label><label><span className="mb-1 block text-xs font-medium">Minimum corrected/redrawn</span><input type="number" min={0} className={inputClass} value={settings.minimum_corrected} onChange={(event) => { setSettings({ ...settings, minimum_corrected: Number(event.target.value) }); setSettingsDirty(true) }} /></label></div><div className="mt-5"><div className="text-sm font-semibold">Supervised feedback outcomes</div><p className="mt-1 text-xs text-gray-500">Rejected stays recorded as negative/error evidence and is intentionally not selectable as positive target geometry.</p><div className="mt-3 grid gap-2 sm:grid-cols-3">{OUTCOMES.filter((outcome) => outcome !== 'rejected').map((outcome) => <label key={outcome} className="flex gap-3 rounded-lg border border-gray-700 bg-gray-900/40 p-3"><input type="checkbox" className={checkClass} checked={settings.eligible_outcomes.includes(outcome)} onChange={(event) => { const next = event.target.checked ? [...settings.eligible_outcomes, outcome] : settings.eligible_outcomes.filter((item) => item !== outcome); setSettings({ ...settings, eligible_outcomes: next }); setSettingsDirty(true) }} /><div><div className="text-sm font-medium">{COPY[outcome].label}</div><div className="mt-1 text-xs text-gray-500">{COPY[outcome].role}</div></div></label>)}</div></div><label className="mt-5 flex items-center gap-3 rounded-lg border border-gray-700 bg-gray-900/40 p-3"><input type="checkbox" className={checkClass} checked={settings.manual_promotion} onChange={(event) => { setSettings({ ...settings, manual_promotion: event.target.checked }); setSettingsDirty(true) }} /><div><div className="text-sm font-medium">Require human promotion decision</div><div className="mt-1 text-xs text-gray-500">Recommended. Passing evaluation never activates a model by itself.</div></div></label><div className="mt-5 flex items-center gap-3"><button className="btn-primary" disabled={!settingsDirty || busy} onClick={() => void savePolicy()}>{busy ? 'Saving…' : 'Save Human Loop policy'}</button>{settingsDirty && <span className="text-xs text-amber-300">Unsaved changes</span>}</div></Section>}
      </main>
    </div>
  )
}
