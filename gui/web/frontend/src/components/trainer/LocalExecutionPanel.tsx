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

function newestMeaningfulDryRun(runs: TrainingRunRecord[], snapshotId: string): TrainingRunRecord | null {
  const matching = runs
    .filter((item) => item.snapshot_id === snapshotId && item.execution_mode === 'structured_dry_run')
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
        setError((caught as { friendlyMessage?: string }).friendlyMessage ?? 'The optional quick check is unavailable.')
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
      setError((caught as { friendlyMessage?: string }).friendlyMessage ?? 'The quick check could not be started.')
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
      setError((caught as { friendlyMessage?: string }).friendlyMessage ?? 'The quick check could not be cancelled.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="panel p-4" aria-labelledby="local-execution-heading">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 id="local-execution-heading" className="text-lg font-semibold text-gray-100">Quick setup check</h2>
          <p className="mt-1 text-sm text-gray-400">
            Checks that this computer can start the training process. You can skip it and train directly below.
          </p>
        </div>
        <span className="rounded-full border border-cyan-700/60 bg-cyan-950/30 px-2.5 py-1 text-xs text-cyan-100">Optional</span>
      </div>

      {error && <p className="mt-3 text-sm text-amber-300" role="alert">{error}</p>}

      {preflight && !run && (
        <>
          <div className="mt-4 rounded-md border border-gray-700 bg-gray-900/35 p-3 text-sm text-gray-300">
            <strong className="text-gray-100">Useful when:</strong> this is the first training on this computer or the environment recently changed.
          </div>
          <button type="button" className="btn-secondary mt-4" disabled={busy || !preflight.dry_run_supported} onClick={() => setConfirming(true)}>
            Run quick check
          </button>
        </>
      )}

      {run && ACTIVE.has(run.status) && (
        <div className="mt-4" role="status" aria-live="polite">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-semibold text-gray-100">Quick check in progress</h3>
            <span className="text-xs text-gray-300">{label(run.current_stage)}</span>
          </div>
          <p className="mt-2 text-sm text-gray-300">{run.latest_safe_message}</p>
          <div className="mt-3 h-2 overflow-hidden rounded-full bg-gray-700"><div className="h-full w-2/3 animate-pulse rounded-full bg-cyan-500" /></div>
          {run.cancellable && <button type="button" className="btn-secondary mt-4" disabled={busy} onClick={() => { void cancel() }}>Cancel check</button>}
        </div>
      )}

      {run?.status === 'COMPLETED' && (
        <div className="mt-4 rounded-md border border-green-700/60 bg-green-950/20 p-4">
          <h3 className="font-semibold text-green-100">Quick check passed</h3>
          <p className="mt-1 text-sm text-green-200">The training process can start correctly on this computer. No model training was performed.</p>
          <details className="mt-3 text-xs text-green-200">
            <summary className="cursor-pointer font-medium">Technical details</summary>
            <dl className="mt-2 grid gap-1 sm:grid-cols-2">
              {[
                ['Snapshot integrity', 'Verified'],
                ['Execution bundle', 'Verified'],
                ['Worker process', 'Verified'],
                ['Environment preflight', 'Completed'],
                ['Resource preflight', 'Completed'],
                ['Model training performed', 'No'],
              ].map(([term, value]) => <div key={term} className="flex justify-between gap-3 border-b border-green-900/50 py-1"><dt className="text-green-300/70">{term}</dt><dd>{value}</dd></div>)}
            </dl>
          </details>
        </div>
      )}

      {run && ['FAILED', 'CANCELLED', 'INTERRUPTED', 'ORPHANED'].includes(run.status) && (
        <div className="mt-4 rounded-md border border-amber-700/60 bg-amber-950/20 p-3">
          <h3 className="font-semibold text-amber-100">Quick check {label(run.status)}</h3>
          <p className="mt-1 text-sm text-amber-200">{run.safe_error_message ?? run.latest_safe_message}</p>
          <p className="mt-1 text-xs text-amber-300">This optional check does not remove your training setup.</p>
        </div>
      )}

      {confirming && preflight && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div role="dialog" aria-modal="true" aria-labelledby="dry-run-confirm-heading" className="w-full max-w-md rounded-lg border border-gray-600 bg-gray-800 p-5 shadow-2xl">
            <h3 id="dry-run-confirm-heading" className="text-lg font-semibold text-gray-100">Run quick setup check?</h3>
            <p className="mt-2 text-sm text-gray-300">This tests the training process without actually training the model.</p>
            <div className="mt-5 flex justify-end gap-2">
              <button type="button" className="btn-secondary" onClick={() => setConfirming(false)}>Skip for now</button>
              <button type="button" className="btn-primary" disabled={busy} onClick={() => { setConfirming(false); void launch() }}>Run check</button>
            </div>
          </div>
        </div>
      )}
    </section>
  )
}
