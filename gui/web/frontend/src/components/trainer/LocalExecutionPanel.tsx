import { useEffect, useState } from 'react'

import { api } from '../../api/client'
import type {
  TrainingLocalPreflightResponse,
  TrainingRunRecord,
  TrainingSnapshotRecord,
  TrainingSnapshotVerifyResponse,
} from '../../types'

const ACTIVE = new Set([
  'VALIDATING', 'QUEUED', 'STARTING', 'RUNNING',
  'COLLECTING_ARTIFACTS', 'VERIFYING', 'CANCELLING',
])

function label(value: string): string {
  return value
    .split(/[-_]/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(' ')
}

function newestMeaningfulDryRun(
  runs: TrainingRunRecord[],
  snapshotId: string,
): TrainingRunRecord | null {
  const matching = runs
    .filter((item) => (
      item.snapshot_id === snapshotId
      && item.execution_mode === 'structured_dry_run'
    ))
    .sort((left, right) => Date.parse(right.created_at) - Date.parse(left.created_at))
  return matching.find((item) => item.status === 'COMPLETED' || ACTIVE.has(item.status)) ?? null
}

export default function LocalExecutionPanel({
  snapshot,
  verification,
}: {
  snapshot: TrainingSnapshotRecord | null
  verification: TrainingSnapshotVerifyResponse | null
}) {
  const [preflight, setPreflight] = useState<TrainingLocalPreflightResponse | null>(null)
  const [run, setRun] = useState<TrainingRunRecord | null>(null)
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const ready = snapshot?.state === 'READY'
    && snapshot.integrity_status === 'verified'
    && (!verification || verification.verified)

  useEffect(() => {
    setRun(null)
    setConfirming(false)
    setError(null)
    if (!ready || !snapshot) {
      setPreflight(null)
      return
    }
    let active = true
    void Promise.all([
      api.getTrainingLocalPreflight(),
      api.listTrainingRuns(),
    ]).then(([preflightValue, history]) => {
      if (!active) return
      setPreflight(preflightValue)
      setRun(newestMeaningfulDryRun(history.runs, snapshot.snapshot_id))
    }).catch((caught: unknown) => {
      if (active) {
        setError(
          (caught as { friendlyMessage?: string }).friendlyMessage
          ?? 'Local execution preflight is unavailable.',
        )
      }
    })
    return () => { active = false }
  }, [ready, snapshot?.snapshot_id])

  useEffect(() => {
    if (!run || !ACTIVE.has(run.status)) return
    let active = true
    const timer = window.setInterval(() => {
      void api.getTrainingRun(run.run_id)
        .then((value) => { if (active) setRun(value) })
        .catch(() => undefined)
    }, 500)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [run?.run_id, run?.status])

  if (!ready || !snapshot) return null

  const launch = async () => {
    setBusy(true)
    setError(null)
    try {
      const created = await api.createTrainingRun({
        snapshot_id: snapshot.snapshot_id,
        model_family_id: snapshot.model_family_id,
        training_adapter_id: snapshot.training_adapter_id,
        executor_id: 'local',
        execution_mode: 'structured_dry_run',
      })
      setRun(await api.startTrainingDryRun(created.run_id))
    } catch (caught: unknown) {
      setError(
        (caught as { friendlyMessage?: string }).friendlyMessage
        ?? 'Execution dry run could not be started.',
      )
    } finally {
      setBusy(false)
    }
  }

  const cancel = async () => {
    if (!run) return
    setBusy(true)
    try {
      setRun(await api.cancelTrainingRun(run.run_id))
    } catch (caught: unknown) {
      setError(
        (caught as { friendlyMessage?: string }).friendlyMessage
        ?? 'Dry-run cancellation failed safely.',
      )
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="panel p-4" aria-labelledby="local-execution-heading">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 id="local-execution-heading" className="text-lg font-semibold text-gray-100">
            Local execution validation
          </h2>
          <p className="mt-1 text-sm text-gray-400">
            Validate the isolated worker lifecycle against this verified snapshot.
            No model training will occur.
          </p>
        </div>
        <span className="rounded-full border border-cyan-700/60 bg-cyan-950/30 px-2.5 py-1 text-xs text-cyan-100">
          Dry run only
        </span>
      </div>

      {error && <p className="mt-3 text-sm text-red-300" role="alert">{error}</p>}

      {preflight && !run && (
        <>
          <dl className="mt-4 grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-md bg-gray-900/35 p-3">
              <dt className="text-xs text-gray-500">Environment</dt>
              <dd className="mt-1 text-sm text-gray-100">{label(preflight.state)}</dd>
            </div>
            <div className="rounded-md bg-gray-900/35 p-3">
              <dt className="text-xs text-gray-500">Python</dt>
              <dd className="mt-1 text-sm text-gray-100">{preflight.python.version}</dd>
            </div>
            <div className="rounded-md bg-gray-900/35 p-3">
              <dt className="text-xs text-gray-500">Executor</dt>
              <dd className="mt-1 text-sm text-gray-100">Local structured dry run</dd>
            </div>
            <div className="rounded-md bg-gray-900/35 p-3">
              <dt className="text-xs text-gray-500">Purpose</dt>
              <dd className="mt-1 text-sm text-gray-100">Validation only</dd>
            </div>
          </dl>
          {preflight.warnings.map((warning) => (
            <p key={warning.code} className="mt-2 text-sm text-amber-200">
              {warning.message}
            </p>
          ))}
          <button
            type="button"
            className="btn-primary mt-4"
            disabled={busy || !preflight.dry_run_supported}
            onClick={() => setConfirming(true)}
          >
            Validate local execution
          </button>
        </>
      )}

      {run && ACTIVE.has(run.status) && (
        <div className="mt-4" role="status" aria-live="polite">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-semibold text-gray-100">Execution dry run in progress</h3>
            <span className="text-xs text-gray-300">Heartbeat: {label(run.heartbeat_health)}</span>
          </div>
          <p className="mt-2 text-sm text-gray-300">{run.latest_safe_message}</p>
          <p className="mt-1 text-xs text-gray-500">Stage: {label(run.current_stage)}</p>
          <div className="mt-3 h-2 overflow-hidden rounded-full bg-gray-700">
            <div className="h-full w-2/3 animate-pulse rounded-full bg-cyan-500" />
          </div>
          {run.cancellable && (
            <button type="button" className="btn-secondary mt-4" disabled={busy} onClick={() => { void cancel() }}>
              Cancel dry run
            </button>
          )}
        </div>
      )}

      {run?.status === 'COMPLETED' && (
        <div className="mt-4 rounded-md border border-green-700/60 bg-green-950/20 p-4">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h3 className="font-semibold text-green-100">Execution dry run completed</h3>
              <p className="mt-1 text-sm text-green-200">
                Execution infrastructure validated. No model training was performed.
              </p>
            </div>
            <span className="rounded-full border border-green-700/60 px-2.5 py-1 text-xs text-green-200">
              Restored from run history
            </span>
          </div>
          <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-2">
            {[
              ['Snapshot integrity', 'Verified'],
              ['Execution bundle', 'Verified'],
              ['Worker process', 'Verified'],
              ['Structured events', 'Verified'],
              ['Environment preflight', 'Completed'],
              ['Resource preflight', 'Completed'],
              ['Model training performed', 'No'],
              ['Model loaded', 'No'],
              ['Checkpoint deserialized', 'No'],
              ['GPU training performed', 'No'],
            ].map(([term, value]) => (
              <div key={term} className="flex justify-between gap-3 border-b border-green-900/50 py-1">
                <dt className="text-green-300/70">{term}</dt><dd>{value}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}

      {run && ['FAILED', 'CANCELLED', 'INTERRUPTED', 'ORPHANED'].includes(run.status) && (
        <div className="mt-4 rounded-md border border-amber-700/60 bg-amber-950/20 p-3">
          <h3 className="font-semibold text-amber-100">Dry run {label(run.status)}</h3>
          <p className="mt-1 text-sm text-amber-200">
            {run.safe_error_message ?? run.latest_safe_message}
          </p>
          <p className="mt-1 text-xs text-amber-300">
            Attempt history and bounded logs remain available in Training Runs.
          </p>
        </div>
      )}

      {confirming && preflight && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="dry-run-confirm-heading"
            className="w-full max-w-lg rounded-lg border border-gray-600 bg-gray-800 p-5 shadow-2xl"
          >
            <h3 id="dry-run-confirm-heading" className="text-lg font-semibold text-gray-100">
              Validate local execution?
            </h3>
            <ul className="mt-3 space-y-1 text-sm text-gray-300">
              <li>Snapshot: {snapshot.snapshot_id}</li>
              <li>{snapshot.train_count.toLocaleString()} training and {snapshot.validation_count.toLocaleString()} validation images</li>
              <li>Model family: {snapshot.model_family_id}</li>
              <li>Adapter: {snapshot.training_adapter_id}</li>
              <li>Environment: {label(preflight.state)}</li>
              <li>No model will be loaded.</li>
              <li>No checkpoint will be deserialized.</li>
              <li>No GPU lease will be acquired.</li>
              <li>No training will occur.</li>
            </ul>
            <div className="mt-5 flex justify-end gap-2">
              <button type="button" className="btn-secondary" onClick={() => setConfirming(false)}>
                Back
              </button>
              <button
                type="button"
                className="btn-primary"
                disabled={busy}
                onClick={() => {
                  setConfirming(false)
                  void launch()
                }}
              >
                Confirm dry run
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  )
}