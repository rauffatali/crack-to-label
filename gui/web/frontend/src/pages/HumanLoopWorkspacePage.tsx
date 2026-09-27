import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import {
  adoptMiiragBaselineFromTrainer,
  adoptMiiragCandidateFromTrainer,
  getMiiragDashboard,
  getMiiragFeedbackAnalytics,
  getMiiragJob,
  getMiiragJobs,
  getMiiragTrainerRuns,
  loadActiveMiiragModel,
  miiragErrorMessage,
  prepareMiiragAdaptation,
  previewMiiragCandidate,
  promoteMiiragCandidate,
  rejectMiiragCandidate,
  resolveMiiragFeedbackLabel,
  replaceMiiragBaselineFromTrainer,
  rollbackMiiragModel,
  startMiiragEvaluateCandidate,
  updateMiiragProjectConfig,
} from '../api/miirag'
import WorkflowStatusCard, {
  type WorkflowActionHandler,
  type WorkflowResponse,
} from '../components/miirag/WorkflowStatusCard'
import { formatElapsed, formatRelativeTime, formatTimestamp } from '../lib/timePresentation'
import { TRAINER_RESYNC_EVENT } from '../lib/trainerSync'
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

type FeedbackLabelIssue = {
  code: 'FEEDBACK_LABEL_REQUIRED'
  message: string
  feedback_session_id: string
  image_id: string
  polygon_index: number
  class_names: string[]
}

function feedbackLabelIssue(error: unknown): FeedbackLabelIssue | null {
  const detail = (error as {
    response?: { data?: { detail?: unknown } }
  })?.response?.data?.detail
  if (!detail || typeof detail !== 'object') return null
  const value = detail as Partial<FeedbackLabelIssue>
  if (
    value.code !== 'FEEDBACK_LABEL_REQUIRED'
    || typeof value.feedback_session_id !== 'string'
    || typeof value.image_id !== 'string'
    || typeof value.polygon_index !== 'number'
    || !Number.isInteger(value.polygon_index)
    || !Array.isArray(value.class_names)
  ) return null
  return {
    code: 'FEEDBACK_LABEL_REQUIRED',
    message: typeof value.message === 'string' ? value.message : 'A feedback polygon needs a class.',
    feedback_session_id: value.feedback_session_id,
    image_id: value.image_id,
    polygon_index: Number(value.polygon_index),
    class_names: value.class_names.map((item) => String(item)),
  }
}

const HANDOFF_STORAGE_KEY = 'miiragTrainerHandoff'
const PREVIEW_STORAGE_KEY = 'miiragCandidatePreview'
const OUTCOMES: MiiragOutcome[] = ['accepted', 'corrected', 'redrawn', 'rejected']
const LOCKED_CYCLE_STATES = new Set([
  'REVIEW_IN_PROGRESS',
  'FEEDBACK_READY',
  'TRAINING_IN_PROGRESS',
  'CANDIDATE_READY',
  'DECISION_REQUIRED',
])
const BASELINE_REPLACEMENT_BLOCKED_STATES = new Set([
  'TRAINING_IN_PROGRESS',
  'CANDIDATE_READY',
  'DECISION_REQUIRED',
])
const COPY: Record<MiiragOutcome, { label: string; role: string }> = {
  accepted: { label: 'Accepted', role: 'Validated model result' },
  corrected: { label: 'Corrected', role: 'Geometry + correction evidence' },
  redrawn: { label: 'Redrawn', role: 'Geometry + strong correction evidence' },
  rejected: { label: 'Rejected', role: 'Negative/error evidence' },
}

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

function Section({ title, description, children }: { title: string; description?: string; children: React.ReactNode }) {
  return (
    <section className="rounded-xl border border-gray-700 bg-gray-800/70 p-4 shadow-panel">
      <h2 className="text-base font-semibold text-gray-100">{title}</h2>
      {description && <p className="mt-1 text-sm leading-6 text-gray-400">{description}</p>}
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

function pct(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—'
}

function fmt(value: number | null | undefined, digits = 3): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—'
}

function isBaseline(model: MiiragModelVersion): boolean {
  return model.metadata?.baseline === true || model.metadata?.role === 'baseline'
}

function meta(model: MiiragModelVersion | null, key: string): string | null {
  const value = model?.metadata?.[key]
  return typeof value === 'string' && value.trim() ? value : null
}

function RunCard({ run, actionLabel, onAction, disabled, disabledReason }: { run: MiiragTrainerRunSummary; actionLabel?: string; onAction?: () => void; disabled?: boolean; disabledReason?: string }) {
  return (
    <article className="rounded-lg border border-gray-700 bg-gray-900/40 p-3">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="min-w-0">
          <div className="break-words font-medium text-gray-100">{run.display_name}</div>
          <div className="mt-1 text-xs text-gray-500">{run.model_size || 'YOLO11'} · {run.epochs ?? '—'} epochs · {run.image_size ?? '—'}px · {run.device || '—'}</div>
          {run.completed_at && <div className="mt-1 text-xs text-gray-500" title={run.completed_at}>Completed {formatTimestamp(run.completed_at)} · {formatRelativeTime(run.completed_at)}</div>}
        </div>
        {run.registered_version
          ? <span className="self-start rounded-full border border-emerald-700 px-2 py-0.5 text-xs text-emerald-300">Registered</span>
          : actionLabel && onAction
            ? <button className="btn-primary min-h-10 shrink-0 text-xs" disabled={disabled} title={disabled ? disabledReason : undefined} onClick={onAction}>{actionLabel}</button>
            : null}
      </div>
    </article>
  )
}

export default function HumanLoopWorkspacePage() {
  const navigate = useNavigate()
  const addToast = useStore((state) => state.addToast)
  const [tab, setTab] = useState<Tab>('overview')
  const [dashboard, setDashboard] = useState<MiiragDashboardResponse | null>(null)
  const [runs, setRuns] = useState<MiiragTrainerRunSummary[]>([])
  const [jobs, setJobs] = useState<MiiragJob[]>([])
  const [analytics, setAnalytics] = useState<MiiragFeedbackAnalytics | null>(null)
  const [handoff, setHandoff] = useState<MiiragAdaptationHandoff | null>(() => readHandoff())
  const [workflow, setWorkflow] = useState<WorkflowResponse | null>(null)
  const [settings, setSettings] = useState<MiiragHumanLoopConfig | null>(null)
  const [settingsDirty, setSettingsDirty] = useState(false)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [labelIssue, setLabelIssue] = useState<FeedbackLabelIssue | null>(null)
  const [selectedFeedbackClass, setSelectedFeedbackClass] = useState('')
  const fetchInFlight = useRef<Promise<void> | null>(null)

  const fetchState = useCallback((resetSettings = false): Promise<void> => {
    if (fetchInFlight.current) return fetchInFlight.current
    const request = (async () => {
      const next = await getMiiragDashboard()
      const [trainer, nextJobs, nextAnalytics] = await Promise.all([
        getMiiragTrainerRuns().catch(() => ({ runs: [] })),
        getMiiragJobs().catch(() => []),
        next.active_model ? getMiiragFeedbackAnalytics(next.active_model.version_id).catch(() => null) : Promise.resolve(null),
      ])
      setDashboard(next)
      setRuns(trainer.runs)
      setJobs(nextJobs)
      setHandoff(readHandoff())
      const policy = next.human_loop ?? next.project.resolved.human_loop
      if (resetSettings || !settingsDirty) setSettings({ ...policy, eligible_outcomes: [...policy.eligible_outcomes] })
      setAnalytics(nextAnalytics)
    })()
    fetchInFlight.current = request
    void request.finally(() => {
      if (fetchInFlight.current === request) fetchInFlight.current = null
    })
    return request
  }, [settingsDirty])

  useEffect(() => {
    let mounted = true
    void (async () => {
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

  useEffect(() => {
    const onResync = () => { void fetchState(false).catch(() => undefined) }
    window.addEventListener(TRAINER_RESYNC_EVENT, onResync)
    return () => window.removeEventListener(TRAINER_RESYNC_EVENT, onResync)
  }, [fetchState])

  const runningJob = useMemo(() => jobs.find((job) => job.status === 'queued' || job.status === 'running') ?? null, [jobs])
  const latestEvaluationJob = useMemo(
    () => jobs.find((job) => job.kind === 'evaluate-v1-candidate') ?? null,
    [jobs],
  )
  const evaluationProgress = Math.max(
    0,
    Math.min(
      100,
      Number(latestEvaluationJob?.progress_percent ?? (
        latestEvaluationJob?.status === 'succeeded' ? 100 : 0
      )),
    ),
  )
  const evaluationProgressLabel = latestEvaluationJob?.progress_stage
    || latestEvaluationJob?.message
    || 'Waiting to start'
  const evaluationProgressCount = (
    latestEvaluationJob?.progress_current != null
    && latestEvaluationJob?.progress_total != null
    && latestEvaluationJob.progress_total > 0
  )
    ? `${latestEvaluationJob.progress_current} / ${latestEvaluationJob.progress_total} images`
    : null
  useEffect(() => {
    const pollMs = runningJob ? 2500 : 15000
    const refreshVisible = () => {
      if (document.visibilityState === 'visible') void fetchState(false).catch(() => undefined)
    }
    const timer = window.setInterval(refreshVisible, pollMs)
    const onVisibility = () => { if (document.visibilityState === 'visible') refreshVisible() }
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [fetchState, runningJob])

  const baseline = dashboard?.active_model ?? null
  const candidate = dashboard?.models.find((model) => model.status === 'candidate' && !isBaseline(model)) ?? null
  const evaluation = candidate && dashboard ? dashboard.evaluations[candidate.version_id] ?? null : null
  const feedback = dashboard?.feedback ?? null
  const feedbackRemaining = feedback ? Math.max(0, feedback.threshold - feedback.eligible_records) : null
  const unregisteredRuns = runs.filter((run) => !run.registered_version)
  const exactHandoffRun = handoff?.trainer_run_id
    ? unregisteredRuns.find((run) => run.run_id === handoff.trainer_run_id) ?? null
    : null
  const policyLocked = Boolean(workflow && LOCKED_CYCLE_STATES.has(workflow.state))
  const lineageMutationLocked = Boolean(workflow && LOCKED_CYCLE_STATES.has(workflow.state))
  const baselineReplacementLocked = Boolean(
    handoff
    || candidate
    || (workflow && BASELINE_REPLACEMENT_BLOCKED_STATES.has(workflow.state)),
  )
  const baselineReplacementReason = baselineReplacementLocked
    ? 'Finish or cancel the frozen Trainer/candidate cycle before changing the baseline.'
    : undefined
  const policyValid = Boolean(settings
    && Number.isFinite(settings.threshold)
    && settings.threshold >= 1
    && Number.isFinite(settings.minimum_corrected)
    && settings.minimum_corrected >= 0
    && settings.minimum_corrected <= settings.threshold
    && settings.eligible_outcomes.length > 0)

  const adoptBaseline = async (run: MiiragTrainerRunSummary) => {
    if (!window.confirm(`Use “${run.display_name}” as the Human Loop baseline?`)) return
    setBusy(true)
    try {
      await adoptMiiragBaselineFromTrainer(run.run_id)
      await loadActiveMiiragModel()
      addToast('Baseline registered and loaded for annotation.', 'success', 3500)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const replaceBaseline = async (run: MiiragTrainerRunSummary) => {
    if (baselineReplacementLocked) return
    const confirmed = window.confirm(
      `Replace the active Human Loop baseline with “${run.display_name}”?\n\n`
      + 'The current review campaign, if any, will be closed. Completed feedback and audit evidence are preserved, unresolved prediction proposals are cleared, and the selected verified Trainer checkpoint becomes the new active baseline.',
    )
    if (!confirmed) return
    setBusy(true)
    try {
      await replaceMiiragBaselineFromTrainer(run.run_id)
      await loadActiveMiiragModel()
      addToast('Baseline replaced safely. Start a new review cycle with the new active model.', 'success', 4500)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6500)
    } finally {
      setBusy(false)
    }
  }

  const prepareAdaptation = async () => {
    setBusy(true)
    try {
      setLabelIssue(null)
      const next = await prepareMiiragAdaptation()
      window.sessionStorage.setItem(HANDOFF_STORAGE_KEY, JSON.stringify(next))
      setHandoff(next)
      addToast('Feedback batch frozen. Trainer is now bound to that exact feedback set.', 'success', 4000)
      navigate(`/trainer?handoff=${encodeURIComponent(next.handoff_id)}`)
    } catch (caught) {
      const issue = feedbackLabelIssue(caught)
      if (issue) {
        setLabelIssue(issue)
        setSelectedFeedbackClass(issue.class_names[0] || '')
        setTab('overview')
        addToast(`Choose the class for ${issue.image_id} to continue.`, 'warning', 6500)
        return
      }
      addToast(miiragErrorMessage(caught), 'error', 6500)
      throw caught
    } finally {
      setBusy(false)
    }
  }

  const resolveFeedbackLabelAndRetry = async () => {
    if (!labelIssue || !baseline || !selectedFeedbackClass) return
    setBusy(true)
    try {
      await resolveMiiragFeedbackLabel(
        baseline.version_id,
        labelIssue.feedback_session_id,
        labelIssue.polygon_index,
        selectedFeedbackClass,
      )
      addToast(
        `Saved “${selectedFeedbackClass}” for ${labelIssue.image_id}. Retrying V1 preparation…`,
        'success',
        3500,
      )
      setLabelIssue(null)
      const next = await prepareMiiragAdaptation()
      window.sessionStorage.setItem(HANDOFF_STORAGE_KEY, JSON.stringify(next))
      setHandoff(next)
      navigate(`/trainer?handoff=${encodeURIComponent(next.handoff_id)}`)
    } catch (caught) {
      const issue = feedbackLabelIssue(caught)
      if (issue) {
        setLabelIssue(issue)
        setSelectedFeedbackClass(issue.class_names[0] || '')
        addToast(`Another polygon needs a class: ${issue.image_id}.`, 'warning', 6500)
      } else {
        addToast(miiragErrorMessage(caught), 'error', 6500)
      }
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
      addToast('Candidate attached. Evaluation is required before promotion.', 'success', 3500)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6500)
      throw caught
    } finally {
      setBusy(false)
    }
  }

  const evaluate = async () => {
    if (!candidate || runningJob) return
    setBusy(true)
    setError(null)
    try {
      let job = await startMiiragEvaluateCandidate(candidate.version_id)
      setJobs((previous) => [
        job,
        ...previous.filter((item) => item.job_id !== job.job_id),
      ])
      addToast(
        'Candidate evaluation started. This can take several minutes on CPU.',
        'success',
        4000,
      )

      const deadline = Date.now() + 60 * 60_000
      while (job.status === 'queued' || job.status === 'running') {
        if (Date.now() >= deadline) {
          throw new Error(
            'Candidate evaluation is still running after one hour. The job was not cancelled; refresh Human Loop to inspect its status.',
          )
        }
        await new Promise((resolve) => window.setTimeout(resolve, 1500))
        job = await getMiiragJob(job.job_id)
        setJobs((previous) => [
          job,
          ...previous.filter((item) => item.job_id !== job.job_id),
        ])
      }

      if (job.status === 'failed') {
        const message = job.error || job.message || 'Candidate evaluation failed.'
        setError(message)
        addToast(message, 'error', 12_000)
        await fetchState(false)
        return
      }

      const passed = job.result?.passed === true
      addToast(
        passed
          ? 'Candidate evaluation completed: PASS.'
          : 'Candidate evaluation completed: FAIL.',
        passed ? 'success' : 'warning',
        7000,
      )
      await fetchState(true)
    } catch (caught) {
      const message = miiragErrorMessage(caught)
      setError(message)
      addToast(message, 'error', 10_000)
    } finally {
      setBusy(false)
    }
  }

  const preview = async () => {
    if (!candidate) return
    setBusy(true)
    try {
      await previewMiiragCandidate(candidate.version_id)
      window.sessionStorage.setItem(PREVIEW_STORAGE_KEY, candidate.version_id)
      addToast('Candidate preview loaded. Feedback capture is suspended until you return.', 'success', 4500)
      navigate('/annotate')
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const promote = async () => {
    if (!candidate || !evaluation?.passed || !window.confirm(`Promote ${candidate.version_id} as the active model?`)) return
    setBusy(true)
    try {
      await promoteMiiragCandidate(candidate.version_id)
      await loadActiveMiiragModel()
      addToast('Candidate promoted. The next review cycle will use the new active model.', 'success', 4000)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const reject = async () => {
    if (!candidate || !window.confirm(`Reject ${candidate.version_id} and keep the current active model?`)) return
    setBusy(true)
    try {
      await rejectMiiragCandidate(candidate.version_id)
      await loadActiveMiiragModel()
      addToast('Candidate rejected. The current active model stays unchanged.', 'success', 3000)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const rollback = async (version: string) => {
    if (lineageMutationLocked) return
    if (!window.confirm(`Roll back to ${version}?`)) return
    setBusy(true)
    try {
      await rollbackMiiragModel(version)
      await loadActiveMiiragModel()
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const savePolicy = async () => {
    if (!settings || policyLocked || !policyValid) return
    setBusy(true)
    try {
      await updateMiiragProjectConfig({
        enabled: settings.enabled,
        threshold: settings.threshold,
        minimum_corrected: settings.minimum_corrected,
        eligible_outcomes: OUTCOMES.filter((outcome) => outcome === 'rejected' || settings.eligible_outcomes.includes(outcome)),
        manual_promotion: settings.manual_promotion,
      })
      setSettingsDirty(false)
      addToast('Human Loop policy saved.', 'success', 3000)
      await fetchState(true)
    } catch (caught) {
      addToast(miiragErrorMessage(caught), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const workflowActions = useMemo<Record<string, WorkflowActionHandler | undefined>>(() => ({
    prepare_adaptation: async () => { await prepareAdaptation() },
    evaluate_candidate: async () => { await evaluate() },
    register_candidate: async (current) => {
      const runId = current.training_run_id || handoff?.trainer_run_id
      const run = runId ? unregisteredRuns.find((item) => item.run_id === runId) : null
      if (!run) {
        setError('The completed Trainer run is not available for candidate registration yet. Refresh and try again.')
        return
      }
      await adoptCandidate(run)
    },
  }), [candidate, handoff, unregisteredRuns, runningJob]) // eslint-disable-line react-hooks/exhaustive-deps

  if (loading && !dashboard) return <div className="flex h-full items-center justify-center bg-gray-900 text-gray-300">Loading Human Loop…</div>
  if (!dashboard || !settings) return <div className="h-full bg-gray-900 p-6 text-red-200">Human Loop could not load. {error}<button className="btn-secondary ml-3" onClick={() => void fetchState(true)}>Retry</button></div>
  if (!dashboard.dataset_loaded) return <div className="flex h-full items-center justify-center bg-gray-900 p-6"><button className="btn-primary" onClick={() => navigate('/setup')}>Open Setup</button></div>

  return (
    <div className="h-full min-h-0 overflow-y-auto bg-gray-900 text-gray-100">
      <header className="sticky top-0 z-20 border-b border-gray-700 bg-gray-900/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-3 sm:px-5">
          <button className="btn-secondary" onClick={() => navigate('/setup')}>← Setup</button>
          <div className="min-w-0 flex-1">
            <h1 className="text-base font-semibold">MIRAG Human Loop</h1>
            <p className="truncate text-xs text-gray-500">Review → feedback → Trainer → evaluation → human decision</p>
          </div>
          <button className="btn-secondary text-xs" disabled={busy} onClick={() => void fetchState(true)}>{busy ? 'Working…' : 'Refresh'}</button>
        </div>
        <nav className="mx-auto flex max-w-7xl gap-1 overflow-x-auto px-4 pb-3 sm:px-5">
          {([['overview', 'Overview'], ['feedback', 'Feedback'], ['models', 'Models'], ['settings', 'Settings']] as [Tab, string][]).map(([value, label]) => (
            <button key={value} className={tab === value ? 'btn-primary whitespace-nowrap text-xs' : 'btn-ghost whitespace-nowrap text-xs'} onClick={() => setTab(value)}>{label}</button>
          ))}
        </nav>
      </header>

      <main className="mx-auto max-w-7xl space-y-4 p-4 pb-10 sm:p-5">
        {error && <div className="rounded-lg border border-red-800 bg-red-950/25 p-3 text-sm text-red-200">{error}</div>}

        {tab === 'overview' && <>
          <WorkflowStatusCard actionHandlers={workflowActions} onWorkflowChange={setWorkflow} />

          {labelIssue && <Section
            title="Class required for frozen feedback"
            description="This reviewed polygon has no trustworthy class in the saved feedback or source evidence. Choose its class explicitly; the raw feedback record remains unchanged and the resolution is stored separately for audit."
          >
            <div className="grid gap-3 lg:grid-cols-[1fr_1fr_auto] lg:items-end">
              <div>
                <div className="text-xs font-medium uppercase tracking-wide text-gray-500">Image</div>
                <div className="mt-1 break-all text-sm text-gray-100">{labelIssue.image_id}</div>
                <div className="mt-1 text-xs text-gray-500">Polygon {labelIssue.polygon_index + 1} · session {labelIssue.feedback_session_id}</div>
              </div>
              <label>
                <span className="mb-1 block text-xs font-medium text-gray-400">Correct class</span>
                <select
                  className="input w-full"
                  value={selectedFeedbackClass}
                  disabled={busy}
                  onChange={(event) => setSelectedFeedbackClass(event.target.value)}
                >
                  {labelIssue.class_names.map((className) => (
                    <option key={className} value={className}>{className}</option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                className="btn-primary min-h-11"
                disabled={busy || !selectedFeedbackClass}
                onClick={() => void resolveFeedbackLabelAndRetry()}
              >
                {busy ? 'Applying…' : 'Apply class & retry'}
              </button>
            </div>
          </Section>}

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Active model" value={baseline?.version_id || 'No baseline'} good={Boolean(baseline)} detail={baseline ? `${meta(baseline, 'model_size') || 'YOLO'} · ${formatRelativeTime(baseline.created_at)}` : 'Choose or train V0'} />
            <Stat label="Feedback" value={feedback ? `${feedback.eligible_records} / ${feedback.threshold}` : 'Not collecting'} good={feedback?.ready} detail={feedbackRemaining != null ? `${feedbackRemaining} remaining in current review cycle` : undefined} />
            <Stat label="Candidate" value={candidate?.version_id || 'None'} detail={candidate ? `Registered ${formatRelativeTime(candidate.created_at)}` : workflow?.training_run_status === 'COMPLETED' ? 'Trainer run ready to attach' : 'Never active automatically'} />
            <Stat label="Evaluation" value={evaluation ? (evaluation.passed ? 'PASS' : 'FAIL') : 'Not evaluated'} good={evaluation?.passed} detail={evaluation ? formatRelativeTime(evaluation.evaluated_at) : undefined} />
          </div>

          {!baseline && <Section title="Choose an existing baseline" description="Only completed verified YOLO11 Segmentation runs are shown. Or open Trainer to create a new baseline.">
            <div className="space-y-2">
              {unregisteredRuns.length > 0
                ? unregisteredRuns.slice(0, 6).map((run) => <RunCard key={run.run_id} run={run} actionLabel="Use as V0" disabled={busy} onAction={() => void adoptBaseline(run)} />)
                : <p className="text-sm text-gray-400">No completed unregistered segmentation model is available yet.</p>}
            </div>
            <button className="btn-secondary mt-4" disabled={busy} onClick={() => navigate('/trainer?purpose=baseline')}>Train a new baseline</button>
          </Section>}

          {baseline && unregisteredRuns.length > 0 && <Section title="Change baseline" description="Use another completed verified Trainer run as V0 without terminal commands. The current review campaign is closed before the active model changes; completed feedback and audit history stay preserved.">
            <div className="space-y-2">
              {unregisteredRuns.slice(0, 6).map((run) => (
                <RunCard
                  key={run.run_id}
                  run={run}
                  actionLabel="Use as new baseline"
                  disabled={busy || baselineReplacementLocked}
                  disabledReason={baselineReplacementReason}
                  onAction={() => void replaceBaseline(run)}
                />
              ))}
            </div>
            {baselineReplacementReason && <p className="mt-3 text-xs text-amber-300">{baselineReplacementReason}</p>}
          </Section>}

          {handoff && !candidate && <Section title="Frozen Trainer handoff" description={`Feedback batch ${handoff.batch_id} is frozen from ${handoff.parent_version}. Only its exact Trainer run can become ${handoff.candidate_version}.`}>
            <div className="grid gap-3 sm:grid-cols-3">
              <Stat label="Train feedback" value={String(handoff.train_count)} />
              <Stat label="Validation feedback" value={String(handoff.validation_count)} />
              <Stat label="Candidate" value={handoff.candidate_version} />
            </div>
            <div className="mt-4">
              {exactHandoffRun
                ? <RunCard run={exactHandoffRun} actionLabel="Attach as candidate" disabled={busy} onAction={() => void adoptCandidate(exactHandoffRun)} />
                : workflow?.training_run_status === 'COMPLETED'
                  ? <button className="btn-secondary" disabled title="Waiting for the verified completed run to appear">Attach as candidate · waiting for verified run</button>
                  : <p className="text-sm text-gray-400">Finish or recover this candidate training in Trainer.</p>}
            </div>
          </Section>}

          {candidate && !evaluation && <Section title="Candidate ready for evaluation" description="Training alone never activates a model. You can evaluate it against its parent, or reject it now and keep the current model.">
            {latestEvaluationJob && <div className={`mb-4 rounded-lg border p-4 text-sm ${
              latestEvaluationJob.status === 'failed'
                ? 'border-red-800 bg-red-950/25 text-red-200'
                : latestEvaluationJob.status === 'succeeded'
                  ? 'border-emerald-800 bg-emerald-950/20 text-emerald-200'
                  : 'border-blue-800 bg-blue-950/20 text-blue-100'
            }`}>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="font-medium">
                  Evaluation job: {latestEvaluationJob.status}
                </div>
                <div className="font-mono text-xs">
                  {Math.round(evaluationProgress)}%
                </div>
              </div>

              {(latestEvaluationJob.status === 'queued' || latestEvaluationJob.status === 'running') && <>
                <div
                  className="mt-3 h-2.5 overflow-hidden rounded-full bg-gray-900/70"
                  role="progressbar"
                  aria-label="Candidate evaluation progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(evaluationProgress)}
                >
                  <div
                    className="h-full rounded-full bg-blue-500 transition-[width] duration-500"
                    style={{ width: `${evaluationProgress}%` }}
                  />
                </div>

                <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span>{evaluationProgressLabel}</span>
                  {evaluationProgressCount && <span className="font-mono opacity-80">{evaluationProgressCount}</span>}
                </div>

                <div className="mt-3 grid grid-cols-4 gap-2 text-[10px] uppercase tracking-wide">
                  {[
                    { label: 'Checks', threshold: 2 },
                    { label: 'V0 baseline', threshold: 15 },
                    { label: 'V1 candidate', threshold: 52 },
                    { label: 'Gate', threshold: 92 },
                  ].map((step) => (
                    <div
                      key={step.label}
                      className={`rounded border px-2 py-1 text-center ${
                        evaluationProgress >= step.threshold
                          ? 'border-blue-500/60 bg-blue-500/10 text-blue-100'
                          : 'border-gray-700 text-gray-500'
                      }`}
                    >
                      {step.label}
                    </div>
                  ))}
                </div>
              </>}

              {latestEvaluationJob.status === 'failed' && <div className="mt-2 break-words text-xs">
                {latestEvaluationJob.error || latestEvaluationJob.message || 'Candidate evaluation failed.'}
              </div>}

              {latestEvaluationJob.status === 'succeeded' && <div className="mt-2 text-xs">
                {latestEvaluationJob.message || 'Candidate evaluation completed.'}
              </div>}
            </div>}
            <div className="flex flex-wrap gap-2">
              <button className="btn-primary" disabled={busy || Boolean(runningJob)} onClick={() => void evaluate()}>
                {runningJob?.kind === 'evaluate-v1-candidate'
                  ? `Evaluating… ${Math.round(evaluationProgress)}%`
                  : 'Evaluate candidate'}
              </button>
              <button className="btn-secondary" disabled={busy || Boolean(runningJob)} onClick={() => void reject()}>Reject candidate / keep current</button>
            </div>
          </Section>}

          {candidate && evaluation && <Section title="Parent vs candidate" description={`Evaluated ${formatTimestamp(evaluation.evaluated_at)}. Promotion remains a separate human decision.`}>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[620px] text-left text-sm">
                <thead className="text-xs uppercase text-gray-500"><tr><th className="py-2 pr-3">Metric</th><th className="py-2 pr-3">Parent</th><th className="py-2 pr-3">Candidate</th><th className="py-2 pr-3">Change</th><th className="py-2">Gate</th></tr></thead>
                <tbody className="divide-y divide-gray-800">{evaluation.results.map((result) => <tr key={result.rule.metric}><td className="py-2 pr-3 font-medium">{result.rule.metric}</td><td className="py-2 pr-3">{fmt(result.baseline_value, 4)}</td><td className="py-2 pr-3">{fmt(result.candidate_value, 4)}</td><td className="py-2 pr-3">{fmt(result.improvement, 4)}</td><td className={result.passed ? 'py-2 text-emerald-300' : 'py-2 text-red-300'}>{result.passed ? 'Pass' : 'Fail'}</td></tr>)}</tbody>
              </table>
            </div>
            <div className="mt-4 flex flex-wrap gap-2">
              <button className="btn-secondary" disabled={busy} onClick={() => void preview()}>Preview in Annotator</button>
              {evaluation.passed && <button className="btn-primary" disabled={busy} onClick={() => void promote()}>Promote candidate</button>}
              <button className={evaluation.passed ? 'btn-secondary' : 'btn-primary'} disabled={busy} onClick={() => void reject()}>{evaluation.passed ? 'Reject candidate / keep current' : 'Keep current model / reject candidate'}</button>
            </div>
          </Section>}
        </>}

        {tab === 'feedback' && <>
          <Section
            title="Current review cycle"
            description="This progress belongs only to the active Human Loop review cycle. Feedback from earlier cycles is preserved below as model history but does not count toward this target."
          >
            {feedback ? <>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <Stat label="Reviewed" value={`${feedback.eligible_records} / ${feedback.threshold}`} good={feedback.ready} detail="Eligible reviews in this cycle" />
                <Stat label="Remaining" value={String(feedbackRemaining ?? 0)} detail="Until feedback target" />
                <Stat label="Corrected / redrawn" value={String(feedback.corrected_records)} detail={`Minimum required: ${feedback.minimum_corrected}`} />
                <Stat label="Cycle status" value={feedback.ready ? 'Ready' : 'Collecting'} good={feedback.ready} detail={feedback.ready ? 'Ready for the next Human Loop stage' : 'Continue reviewing in Annotator'} />
              </div>
              {feedback.eligible_records === 0 && <p className="mt-4 text-sm text-gray-400">No feedback has been collected in the current review cycle yet.</p>}
            </> : <p className="text-sm text-gray-400">No active feedback cycle is currently collecting reviews.</p>}
          </Section>

          <Section title={`Model feedback history${baseline ? ` — ${baseline.version_id}` : ''}`} description="Lifetime feedback for the active model across previous and current review cycles. These records are kept for auditability and trend analysis; they are not the current-cycle counter.">
            <div className="mb-4 text-sm text-gray-400">{analytics ? `${analytics.total_records} total review${analytics.total_records === 1 ? '' : 's'} recorded for this model.` : 'No model feedback history is available yet.'}</div>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">{OUTCOMES.map((outcome) => <div key={outcome} className="rounded-lg border border-gray-700 bg-gray-900/40 p-3"><div className="flex justify-between gap-2"><div className="font-semibold">{COPY[outcome].label}</div><div className="text-xl font-bold">{analytics?.outcomes[outcome] ?? 0}</div></div><div className="mt-2 text-xs text-blue-200">{COPY[outcome].role}</div></div>)}</div>
          </Section>
          <Section title="Lifetime human effort" description="These measures aggregate feedback for the active model across review cycles so you can track whether model suggestions reduce reviewer work over future versions.">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4"><Stat label="Acceptance rate" value={pct(analytics?.rates.acceptance_rate)} /><Stat label="Correction rate" value={pct(analytics?.rates.correction_rate)} /><Stat label="Redraw rate" value={pct(analytics?.rates.redraw_rate)} /><Stat label="Median review time" value={analytics?.effort.median_duration_seconds != null ? `${analytics.effort.median_duration_seconds.toFixed(1)}s` : '—'} /></div>
          </Section>
          <Section title="Recent reviews across all cycles" description="Most recent persisted feedback for the active model, including reviews from earlier Human Loop cycles.">
            <div className="overflow-x-auto">{analytics?.recent.length ? <table className="w-full min-w-[620px] text-left text-sm"><thead className="text-xs uppercase text-gray-500"><tr><th className="py-2 pr-3">Time</th><th className="py-2 pr-3">Image</th><th className="py-2 pr-3">Outcome</th><th className="py-2 pr-3">Duration</th><th className="py-2">Training role</th></tr></thead><tbody className="divide-y divide-gray-800">{analytics.recent.map((record) => <tr key={record.feedback_session_id}><td className="py-2 pr-3 text-xs text-gray-400">{formatTimestamp(record.completed_at)}</td><td className="py-2 pr-3">{record.image_id}</td><td className="py-2 pr-3">{COPY[record.outcome].label}</td><td className="py-2 pr-3">{record.duration_seconds.toFixed(1)}s</td><td className="py-2">{record.eligible_for_supervised_batch ? 'Supervised' : record.outcome === 'rejected' ? 'Negative signal' : 'Not eligible'}</td></tr>)}</tbody></table> : <p className="text-sm text-gray-400">No feedback recorded for the active model yet.</p>}</div>
          </Section>
        </>}

        {tab === 'models' && <>
          <Section title="Model lineage" description="Trainer owns training artifacts; Human Loop owns parentage, candidate state, promotion and rollback.">
            <div className="space-y-3">{[...dashboard.models].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at)).map((model) => {
              const trainerRunId = meta(model, 'trainer_run_id')
              return <article key={model.version_id} className="rounded-lg border border-gray-700 bg-gray-900/40 p-4"><div className="flex flex-wrap items-start justify-between gap-3"><div><div className="font-semibold">{model.version_id}</div><div className="mt-1 text-xs text-gray-500">{model.parent_version ? `Parent: ${model.parent_version}` : 'Baseline'} · {model.model_family}</div><div className="mt-1 text-xs text-gray-500">Registered {formatTimestamp(model.created_at)}</div></div><span className="rounded-full border border-gray-600 px-2 py-0.5 text-xs">{model.status}</span></div><div className="mt-3 flex flex-wrap gap-2">{trainerRunId && <button className="btn-secondary text-xs" onClick={() => navigate(`/trainer?run=${encodeURIComponent(trainerRunId)}`)}>View Trainer run</button>}{model.status === 'superseded' && <button className="btn-secondary text-xs" disabled={busy || lineageMutationLocked} title={lineageMutationLocked ? 'Finish the current Human Loop cycle before changing model lineage.' : undefined} onClick={() => void rollback(model.version_id)}>Rollback</button>}</div></article>
            })}</div>
          </Section>
          {jobs.length > 0 && <Section title="Lifecycle job history"><div className="space-y-2">{[...jobs].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at)).slice(0, 10).map((job) => <div key={job.job_id} className="rounded-lg border border-gray-700 bg-gray-900/40 p-3"><div className="flex items-start justify-between gap-3"><div className="min-w-0"><div className="font-medium">{job.kind}</div><div className="mt-1 text-xs text-gray-500">{job.started_at ? `${formatTimestamp(job.started_at)} · ${formatElapsed(job.started_at, job.finished_at)}` : formatTimestamp(job.created_at)}</div>{(job.error || job.message) && <div className={`mt-2 break-words text-xs ${job.status === 'failed' ? 'text-red-300' : 'text-gray-400'}`}>{job.error || job.message}</div>}</div><span className="rounded-full border border-gray-600 px-2 py-0.5 text-xs">{job.status}</span></div></div>)}</div></Section>}
        </>}

        {tab === 'settings' && <Section title="Human Loop policy" description="Only feedback and promotion policy lives here. Model, checkpoint, split, epochs, batch, image size and device stay in Trainer.">
          {policyLocked && <div className="mb-4 rounded-lg border border-amber-800/60 bg-amber-950/20 p-3 text-sm text-amber-100">Policy is locked for the current review/candidate cycle. Finish the cycle before changing thresholds or feedback eligibility.</div>}
          {!policyValid && !policyLocked && <div className="mb-4 rounded-lg border border-red-800/60 bg-red-950/20 p-3 text-sm text-red-200">Check the feedback threshold, corrected/redrawn minimum, and eligible outcomes before saving.</div>}
          <fieldset disabled={policyLocked || busy} className={policyLocked ? 'opacity-60' : ''}>
            <div className="grid gap-4 sm:grid-cols-2">
              <label><span className="mb-1 block text-xs font-medium">Feedback threshold</span><input type="number" min={1} className="input w-full" value={settings.threshold} onChange={(event) => { setSettings({ ...settings, threshold: Number(event.target.value) }); setSettingsDirty(true) }} /></label>
              <label><span className="mb-1 block text-xs font-medium">Minimum corrected/redrawn</span><input type="number" min={0} className="input w-full" value={settings.minimum_corrected} onChange={(event) => { setSettings({ ...settings, minimum_corrected: Number(event.target.value) }); setSettingsDirty(true) }} /></label>
            </div>
            <div className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-4">{OUTCOMES.map((outcome) => {
              const required = outcome === 'rejected'
              return <label key={outcome} className="flex gap-3 rounded-lg border border-gray-700 bg-gray-900/40 p-3"><input type="checkbox" className="mt-0.5 h-4 w-4" checked={required || settings.eligible_outcomes.includes(outcome)} disabled={required} onChange={(event) => { if (required) return; const next = event.target.checked ? [...settings.eligible_outcomes, outcome] : settings.eligible_outcomes.filter((item) => item !== outcome); setSettings({ ...settings, eligible_outcomes: next }); setSettingsDirty(true) }} /><div><div className="text-sm font-medium">{COPY[outcome].label}{required ? ' · required' : ''}</div><div className="mt-1 text-xs text-gray-500">{required ? 'Mandatory negative/error signal for every Human Loop cycle' : COPY[outcome].role}</div></div></label>
            })}</div>
            <label className="mt-5 flex gap-3 rounded-lg border border-gray-700 bg-gray-900/40 p-3"><input type="checkbox" className="mt-0.5 h-4 w-4" checked={settings.manual_promotion} onChange={(event) => { setSettings({ ...settings, manual_promotion: event.target.checked }); setSettingsDirty(true) }} /><div><div className="text-sm font-medium">Require human promotion decision</div><div className="mt-1 text-xs text-gray-500">Passing evaluation never activates a candidate automatically.</div></div></label>
          </fieldset>
          <div className="mt-5 flex items-center gap-3"><button className="btn-primary" disabled={!settingsDirty || busy || policyLocked || !policyValid} onClick={() => void savePolicy()}>{busy ? 'Saving…' : 'Save policy'}</button>{settingsDirty && !policyLocked && <span className="text-xs text-amber-300">Unsaved changes</span>}</div>
        </Section>}
      </main>
    </div>
  )
}