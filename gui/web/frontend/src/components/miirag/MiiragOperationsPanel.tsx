import { useCallback, useEffect, useMemo, useState } from 'react'
import { useStore } from '../../store'
import {
  getMiiragDashboard,
  getMiiragJobs,
  loadActiveMiiragModel,
  miiragErrorMessage,
  promoteMiiragCandidate,
  rejectMiiragCandidate,
  rollbackMiiragModel,
  startMiiragCreateCandidate,
  startMiiragEvaluateCandidate,
  startMiiragPrepare,
  startMiiragTrainV0,
} from '../../api/miirag'
import type { MiiragDashboardResponse, MiiragJob } from '../../types/miirag'

export default function MiiragOperationsPanel() {
  const addToast = useStore((s) => s.addToast)
  const [open, setOpen] = useState(true)
  const [jobs, setJobs] = useState<MiiragJob[]>([])
  const [dashboard, setDashboard] = useState<MiiragDashboardResponse | null>(null)
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const [nextJobs, nextDashboard] = await Promise.all([
        getMiiragJobs(),
        getMiiragDashboard(),
      ])
      setJobs(nextJobs)
      setDashboard(nextDashboard)
    } catch {
      // The settings page already surfaces backend errors. Keep this panel quiet.
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const running = useMemo(
    () => jobs.find((job) => job.status === 'queued' || job.status === 'running') ?? null,
    [jobs],
  )
  const latest = jobs[0] ?? null

  useEffect(() => {
    if (!running) return
    const timer = window.setInterval(() => void refresh(), 1500)
    return () => window.clearInterval(timer)
  }, [running, refresh])

  const candidate = dashboard?.models.find((model) => model.status === 'candidate') ?? null
  const evaluation = candidate ? dashboard?.evaluations?.[candidate.version_id] ?? null : null
  const rollbackTarget = dashboard?.active_model?.parent_version
    ? dashboard.models.find(
        (model) => model.version_id === dashboard.active_model?.parent_version && model.status === 'superseded',
      ) ?? null
    : null

  const launch = async (kind: 'prepare' | 'train-v0' | 'create-v1' | 'evaluate-v1') => {
    setBusy(true)
    try {
      let job: MiiragJob
      if (kind === 'prepare') job = await startMiiragPrepare()
      else if (kind === 'train-v0') job = await startMiiragTrainV0()
      else if (kind === 'create-v1') job = await startMiiragCreateCandidate()
      else job = await startMiiragEvaluateCandidate(candidate?.version_id)

      setJobs((current) => [job, ...current.filter((item) => item.job_id !== job.job_id)])
      const labels: Record<typeof kind, string> = {
        prepare: 'Dataset preparation started',
        'train-v0': 'V0 training started',
        'create-v1': 'V1 candidate creation started',
        'evaluate-v1': 'V1 validation/evaluation started',
      }
      addToast(labels[kind], 'success', 2500)
      await refresh()
    } catch (err) {
      addToast(miiragErrorMessage(err), 'error', 5000)
    } finally {
      setBusy(false)
    }
  }

  const promote = async () => {
    if (!candidate || !evaluation?.passed) return
    if (!window.confirm(`Promote ${candidate.version_id} and load it for inference?`)) return
    setBusy(true)
    try {
      await promoteMiiragCandidate(candidate.version_id)
      await loadActiveMiiragModel()
      addToast('Candidate promoted; active checkpoint load started', 'success', 3500)
      await refresh()
    } catch (err) {
      addToast(miiragErrorMessage(err), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const reject = async () => {
    if (!candidate) return
    if (!window.confirm(`Reject candidate ${candidate.version_id}? This keeps the current active model unchanged.`)) return
    setBusy(true)
    try {
      await rejectMiiragCandidate(candidate.version_id)
      addToast('Candidate rejected; active model unchanged', 'success', 3000)
      await refresh()
    } catch (err) {
      addToast(miiragErrorMessage(err), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const rollback = async () => {
    if (!rollbackTarget) return
    if (!window.confirm(`Roll back to ${rollbackTarget.version_id} and load it for inference?`)) return
    setBusy(true)
    try {
      await rollbackMiiragModel(rollbackTarget.version_id)
      await loadActiveMiiragModel()
      addToast('Rollback completed; restored checkpoint load started', 'success', 3500)
      await refresh()
    } catch (err) {
      addToast(miiragErrorMessage(err), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const configured = dashboard?.project.resolved.dataset.path?.trim() || ''
  const hasActive = Boolean(dashboard?.active_model)
  const feedbackReady = Boolean(dashboard?.feedback?.ready)
  const locked = busy || Boolean(running)

  if (!open) {
    return (
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="fixed bottom-5 right-5 z-40 rounded-full border border-blue-700 bg-blue-900 px-4 py-2 text-xs font-semibold text-blue-100 shadow-xl hover:bg-blue-800"
      >
        MIIRAG Operations
      </button>
    )
  }

  return (
    <aside className="fixed bottom-5 right-5 z-40 w-[min(430px,calc(100vw-2.5rem))] rounded-xl border border-gray-600 bg-gray-800/95 shadow-2xl backdrop-blur">
      <div className="flex items-start gap-3 border-b border-gray-700 px-4 py-3">
        <div className="min-w-0 flex-1">
          <div className="text-sm font-semibold text-gray-100">MIIRAG Operations</div>
          <div className="mt-0.5 text-[11px] text-gray-500">Prepare → V0 → feedback → V1 → evaluate → promote/rollback.</div>
        </div>
        <button type="button" className="text-gray-500 hover:text-gray-200" onClick={() => setOpen(false)} aria-label="Hide operations">×</button>
      </div>

      <div className="space-y-3 p-4">
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            className="btn-secondary text-xs"
            disabled={locked || !configured}
            onClick={() => void launch('prepare')}
            title={!configured ? 'Configure and save a dataset path first.' : 'Audit, freeze/reuse split, inspect masks and prepare YOLO data.'}
          >
            1. Prepare Dataset
          </button>
          <button
            type="button"
            className="btn-secondary text-xs"
            disabled={locked || !configured || hasActive}
            onClick={() => void launch('train-v0')}
            title={hasActive ? 'An active baseline/model is already registered.' : 'Train, evaluate and register V0.'}
          >
            2. Train V0
          </button>
          <button
            type="button"
            className="btn-secondary text-xs"
            disabled={locked || !hasActive || !feedbackReady || Boolean(candidate)}
            onClick={() => void launch('create-v1')}
            title={!feedbackReady ? 'Collect enough eligible Human Loop feedback first.' : 'Freeze feedback, materialize it and train a candidate without promotion.'}
          >
            3. Create V1 Candidate
          </button>
          <button
            type="button"
            className="btn-secondary text-xs"
            disabled={locked || !candidate}
            onClick={() => void launch('evaluate-v1')}
            title="Compare V1 on the frozen baseline validation split using rules frozen before training."
          >
            4. Evaluate V1
          </button>
        </div>

        {candidate && (
          <div className="rounded border border-gray-700 bg-gray-900/40 px-3 py-2">
            <div className="truncate text-xs font-medium text-gray-200" title={candidate.version_id}>{candidate.version_id}</div>
            <div className="mt-1 flex items-center gap-2 text-[11px]">
              <span className="text-gray-500">Candidate</span>
              {evaluation ? (
                <span className={evaluation.passed ? 'text-emerald-300' : 'text-red-300'}>
                  Evaluation {evaluation.passed ? 'PASSED' : 'FAILED'}
                </span>
              ) : (
                <span className="text-amber-300">Not evaluated</span>
              )}
            </div>
            {evaluation?.results?.map((result) => (
              <div key={result.rule.metric} className="mt-1 text-[10px] text-gray-500">
                {result.rule.metric}: {result.baseline_value?.toFixed(6) ?? '—'} → {result.candidate_value?.toFixed(6) ?? '—'} · Δ {result.improvement?.toFixed(6) ?? '—'}
              </div>
            ))}
            <div className="mt-2 grid grid-cols-2 gap-2">
              <button type="button" className="btn-primary text-xs" disabled={locked || !evaluation?.passed} onClick={() => void promote()}>
                Promote + Load
              </button>
              <button type="button" className="btn-secondary text-xs" disabled={locked} onClick={() => void reject()}>
                Reject Candidate
              </button>
            </div>
          </div>
        )}

        {rollbackTarget && (
          <button type="button" className="btn-secondary w-full text-xs" disabled={locked} onClick={() => void rollback()}>
            Roll back to {rollbackTarget.version_id}
          </button>
        )}

        {!configured && (
          <div className="rounded border border-amber-800 bg-amber-950/30 px-3 py-2 text-[11px] text-amber-200">
            Save a dataset path in MIIRAG Settings before starting an operation.
          </div>
        )}

        {running && (
          <div className="rounded border border-blue-800 bg-blue-950/30 px-3 py-2">
            <div className="flex items-center gap-2 text-xs font-medium text-blue-200">
              <span className="h-2 w-2 animate-pulse rounded-full bg-blue-400" />
              {running.kind}
            </div>
            <div className="mt-1 text-[11px] text-blue-300/80">{running.message || 'Running…'}</div>
            <div className="mt-1 text-[10px] text-gray-500">Keep the backend running until this operation finishes.</div>
          </div>
        )}

        {!running && latest && (
          <div className={`rounded border px-3 py-2 ${latest.status === 'succeeded' ? 'border-emerald-800 bg-emerald-950/20' : latest.status === 'failed' ? 'border-red-800 bg-red-950/20' : 'border-gray-700 bg-gray-900/30'}`}>
            <div className="flex items-center justify-between gap-3">
              <div className="text-xs font-medium text-gray-200">{latest.kind}</div>
              <span className={`text-[10px] font-semibold uppercase ${latest.status === 'succeeded' ? 'text-emerald-300' : latest.status === 'failed' ? 'text-red-300' : 'text-gray-400'}`}>
                {latest.status}
              </span>
            </div>
            {latest.error && <div className="mt-1 break-words text-[11px] text-red-300">{latest.error}</div>}
            {!latest.error && latest.message && <div className="mt-1 text-[11px] text-gray-500">{latest.message}</div>}
          </div>
        )}

        <div className="flex items-center justify-between text-[10px] text-gray-500">
          <span>Feedback: {dashboard?.feedback ? `${dashboard.feedback.eligible_records}/${dashboard.feedback.threshold}` : '—'}</span>
          <button type="button" className="hover:text-gray-300" onClick={() => void refresh()}>Refresh status</button>
        </div>
      </div>
    </aside>
  )
}
