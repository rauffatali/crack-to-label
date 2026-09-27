import { useCallback, useEffect, useState } from 'react'

import { api } from '../../api/client'
import type { TrainingRunRecord } from '../../types'

const ACTIVE = new Set([
  'VALIDATING', 'QUEUED', 'STARTING', 'RUNNING',
  'COLLECTING_ARTIFACTS', 'VERIFYING', 'CANCELLING',
])

const TERMINAL = new Set([
  'COMPLETED', 'FAILED', 'CANCELLED', 'INTERRUPTED', 'ORPHANED',
])

function label(value: string): string {
  return value
    .split(/[-_]/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(' ')
}

function heartbeatLabel(run: TrainingRunRecord): string {
  return TERMINAL.has(run.status) ? 'Not applicable' : label(run.heartbeat_health)
}

function bestMetricLabel(run: TrainingRunRecord): string {
  return run.model_family_id.includes('segmentation')
    ? 'Best mask mAP50–95'
    : 'Best mAP50–95'
}

export default function TrainingRunsPanel() {
  const [runs, setRuns] = useState<TrainingRunRecord[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [logTail, setLogTail] = useState<Record<string, string>>({})

  const refresh = useCallback(async () => {
    try {
      const response = await api.listTrainingRuns()
      setRuns(response.runs)
      setError(null)
    } catch (caught: unknown) {
      setError(
        (caught as { friendlyMessage?: string }).friendlyMessage
        ?? 'Training runs could not be loaded.',
      )
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { void refresh() }, [refresh])
  useEffect(() => {
    if (!runs.some((run) => ACTIVE.has(run.status))) return
    const timer = window.setInterval(() => { void refresh() }, 600)
    return () => window.clearInterval(timer)
  }, [runs, refresh])

  const cancel = async (run: TrainingRunRecord) => {
    await api.cancelTrainingRun(run.run_id)
    await refresh()
  }

  const retry = async (run: TrainingRunRecord) => {
    await api.retryTrainingRun(run.run_id)
    await refresh()
  }

  const loadLogs = async (run: TrainingRunRecord) => {
    const response = await api.getTrainingRunLogs(run.run_id, 'stderr')
    setLogTail((current) => ({ ...current, [run.run_id]: response.tail || 'No stderr output.' }))
  }

  return (
    <section className="panel p-5" aria-labelledby="training-runs-heading">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 id="training-runs-heading" className="text-lg font-semibold text-gray-100">
            Training Runs
          </h2>
          <p className="mt-1 text-sm text-gray-400">
            Durable execution validation and real local YOLO11 training runs across supported tasks.
          </p>
        </div>
        <button type="button" className="btn-secondary" onClick={() => { void refresh() }}>
          Refresh
        </button>
      </div>

      {error && <p className="mt-3 text-sm text-red-300" role="alert">{error}</p>}
      {loading && <p className="mt-4 text-sm text-gray-400">Loading durable runs…</p>}
      {!loading && runs.length === 0 && (
        <div className="mt-4 rounded-md border border-dashed border-gray-700 p-5">
          <h3 className="font-medium text-gray-200">No local runs yet</h3>
          <p className="mt-1 text-sm text-gray-400">
            Create a verified immutable snapshot, then validate local execution from New Training.
          </p>
        </div>
      )}

      <div className="mt-4 space-y-3">
        {runs.map((run) => (
          <article key={run.run_id} className="rounded-lg border border-gray-700 bg-gray-900/40 p-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="font-semibold text-gray-100">{run.display_name}</h3>
                <p className="mt-0.5 text-xs text-gray-500">{run.run_id}</p>
              </div>
              <span className="rounded-full border border-gray-600 px-2.5 py-1 text-xs text-gray-200">
                {label(run.status)}
              </span>
            </div>
            <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
              <div><dt className="text-xs text-gray-500">Snapshot</dt><dd className="truncate">{run.snapshot_id}</dd></div>
              <div><dt className="text-xs text-gray-500">Model</dt><dd>{run.model_family_id}</dd></div>
              <div><dt className="text-xs text-gray-500">Execution</dt><dd>{run.dry_run ? 'Execution dry run' : 'Real local training'}</dd></div>
              <div><dt className="text-xs text-gray-500">Stage</dt><dd>{label(run.current_stage)}</dd></div>
              <div><dt className="text-xs text-gray-500">Heartbeat</dt><dd>{heartbeatLabel(run)}</dd></div>
              <div><dt className="text-xs text-gray-500">Attempts</dt><dd>{run.attempts.length}</dd></div>
              <div><dt className="text-xs text-gray-500">Created</dt><dd>{new Date(run.created_at).toLocaleString()}</dd></div>
              <div><dt className="text-xs text-gray-500">Epoch</dt><dd>{run.dry_run ? 'Not applicable' : `${run.current_epoch ?? '—'} / ${run.total_epochs ?? '—'}`}</dd></div>
              <div><dt className="text-xs text-gray-500">{bestMetricLabel(run)}</dt><dd>{run.best_metric == null ? '—' : run.best_metric.toFixed(4)}</dd></div>
              <div><dt className="text-xs text-gray-500">Checkpoint</dt><dd>{run.dry_run ? 'Not applicable' : label(run.checkpoint_state)}</dd></div>
              <div><dt className="text-xs text-gray-500">Model size</dt><dd>{String(run.parameters.model_size ?? '—')}</dd></div>
            </dl>
            <p className="mt-3 text-sm text-gray-300">
              {run.safe_error_message ?? run.latest_safe_message}
            </p>
            {run.status === 'FAILED' && run.error_code && (
              <dl className="mt-3 grid gap-2 rounded border border-red-900/70 bg-red-950/20 p-3 text-sm sm:grid-cols-3">
                <div><dt className="text-xs text-gray-500">Failure stage</dt><dd>{label(run.failure_stage ?? run.current_stage)}</dd></div>
                <div><dt className="text-xs text-gray-500">Code</dt><dd className="break-all">{run.error_code}</dd></div>
                {run.diagnostic_id && <div><dt className="text-xs text-gray-500">Diagnostic</dt><dd className="break-all">{run.diagnostic_id}</dd></div>}
              </dl>
            )}
            <div className="mt-3 flex flex-wrap gap-2">
              {run.cancellable && (
                <button type="button" className="btn-secondary" onClick={() => { void cancel(run) }}>
                  Cancel
                </button>
              )}
              {run.retryable && (
                <button type="button" className="btn-secondary" onClick={() => { void retry(run) }}>
                  Retry
                </button>
              )}
              {['FAILED', 'CANCELLED', 'INTERRUPTED', 'ORPHANED'].includes(run.status) && (
                <button type="button" className="btn-ghost" onClick={() => { void loadLogs(run) }}>
                  Show bounded log tail
                </button>
              )}
            </div>
            {logTail[run.run_id] && (
              <pre className="mt-3 max-h-36 overflow-auto whitespace-pre-wrap break-all rounded bg-black/30 p-3 text-xs text-gray-300">
                {logTail[run.run_id]}
              </pre>
            )}
            {run.status === 'COMPLETED' && run.dry_run && (
              <p className="mt-3 text-sm font-medium text-green-200">
                Execution infrastructure validated. No model training was performed.
              </p>
            )}
            {run.status === 'COMPLETED' && !run.dry_run && (
              <p className="mt-3 text-sm font-medium text-green-200">
                Training completed with verified checkpoints. The model was not registered or activated.
              </p>
            )}
          </article>
        ))}
      </div>
    </section>
  )
}