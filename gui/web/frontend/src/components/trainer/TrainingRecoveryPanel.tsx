import { useEffect, useMemo, useState } from 'react'

import { api } from '../../api/client'
import { TRAINER_RESYNC_EVENT } from '../../lib/trainerSync'
import { useStore } from '../../store'
import type {
  TrainingRealPreflightResponse,
  TrainingRunRecord,
  TrainingSnapshotRecord,
} from '../../types'

const RETRYABLE = new Set(['FAILED', 'CANCELLED', 'INTERRUPTED', 'ORPHANED'])
const REAL_MODE = 'ultralytics-detection-training-v1'

function label(value: string): string {
  return value.split(/[-_]/).filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(' ')
}

function resolveApiBase(): string {
  const injected = (globalThis as unknown as { window?: { ctl?: { apiBase?: unknown } } })?.window?.ctl?.apiBase
  if (typeof injected === 'string' && injected.trim()) return injected.trim()
  const envBase = (import.meta as unknown as { env?: { VITE_API_BASE?: unknown } })?.env?.VITE_API_BASE
  if (typeof envBase === 'string' && envBase.trim()) return envBase.trim()
  return '/api'
}

async function restartRun(runId: string, payload: {
  confirm_inference_unload: boolean
  unsaved_annotation_work: boolean
  annotation_save_in_progress: boolean
  unresolved_preview: boolean
}): Promise<TrainingRunRecord> {
  const response = await fetch(
    `${resolveApiBase()}/trainer/runs/${encodeURIComponent(runId)}/restart-local-training`,
    {
      method: 'POST',
      headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
  )
  if (!response.ok) {
    let message = `Training restart failed (${response.status}).`
    try {
      const body = await response.json() as { detail?: string | { message?: string } }
      if (typeof body.detail === 'string') message = body.detail
      else if (body.detail?.message) message = body.detail.message
    } catch {
      // Keep the bounded fallback.
    }
    throw new Error(message)
  }
  return await response.json() as TrainingRunRecord
}

export default function TrainingRecoveryPanel({ onRestarted }: { onRestarted: () => void }) {
  const dirty = useStore((state) => state.dirtyAnnotations)
  const saving = useStore((state) => state.savingAnnotations)
  const preview = useStore((state) => state.samPreview)
  const [runs, setRuns] = useState<TrainingRunRecord[]>([])
  const [snapshots, setSnapshots] = useState<TrainingSnapshotRecord[]>([])
  const [reviewRunId, setReviewRunId] = useState<string | null>(null)
  const [preflight, setPreflight] = useState<TrainingRealPreflightResponse | null>(null)
  const [busyRunId, setBusyRunId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)

  const safety = useMemo(() => ({
    unsaved_annotation_work: dirty,
    annotation_save_in_progress: saving,
    unresolved_preview: Boolean(preview),
  }), [dirty, saving, preview])
  const safetyBlocked = dirty || saving || Boolean(preview)

  const refresh = async () => {
    try {
      const [runResponse, snapshotResponse] = await Promise.all([
        api.listTrainingRuns(),
        api.listTrainingSnapshots(),
      ])
      setRuns(runResponse.runs)
      setSnapshots(snapshotResponse.snapshots)
      setError(null)
    } catch (caught: unknown) {
      setError((caught as { friendlyMessage?: string }).friendlyMessage ?? 'Training recovery status could not be loaded.')
    }
  }

  useEffect(() => { void refresh() }, [])
  useEffect(() => {
    const onResync = () => { void refresh() }
    window.addEventListener(TRAINER_RESYNC_EVENT, onResync)
    return () => window.removeEventListener(TRAINER_RESYNC_EVENT, onResync)
  }, [])

  const readySnapshotIds = useMemo(() => new Set(
    snapshots
      .filter((snapshot) => snapshot.state === 'READY' && snapshot.integrity_status === 'verified')
      .map((snapshot) => snapshot.snapshot_id),
  ), [snapshots])

  const recoverable = useMemo(() => runs.filter((run) => (
    !run.dry_run
    && run.execution_mode === REAL_MODE
    && run.retryable
    && RETRYABLE.has(run.status)
    && readySnapshotIds.has(run.snapshot_id)
  )), [readySnapshotIds, runs])

  useEffect(() => {
    if (recoverable.length === 0) return
    const timer = window.setInterval(() => { void refresh() }, 2500)
    return () => window.clearInterval(timer)
  }, [recoverable.length])

  if (recoverable.length === 0 && !error && !message) return null

  const prepareRestart = async (run: TrainingRunRecord) => {
    if (!run.checkpoint_reference_id) {
      setError('This run no longer has a valid checkpoint reference and cannot be restarted safely.')
      return
    }
    if (safetyBlocked) {
      setError('Save or cancel annotation edits and previews before restarting training.')
      return
    }
    setBusyRunId(run.run_id)
    setError(null)
    setMessage(null)
    try {
      const value = await api.getTrainingRealPreflight({
        snapshot_id: run.snapshot_id,
        parameters: run.parameters,
        checkpoint_reference_id: run.checkpoint_reference_id,
        ...safety,
      })
      if (!value.can_start_training) {
        const reason = value.reason_codes.length > 0
          ? value.reason_codes.map(label).join(', ')
          : 'The training preflight is not ready.'
        throw new Error(reason)
      }
      setReviewRunId(run.run_id)
      setPreflight(value)
    } catch (caught: unknown) {
      setReviewRunId(null)
      setPreflight(null)
      setError(
        (caught as { friendlyMessage?: string }).friendlyMessage
        ?? (caught instanceof Error ? caught.message : 'Training restart preflight failed.'),
      )
    } finally {
      setBusyRunId(null)
    }
  }

  const confirmRestart = async (run: TrainingRunRecord) => {
    if (!preflight || reviewRunId !== run.run_id) return
    setBusyRunId(run.run_id)
    setError(null)
    try {
      const restarted = await restartRun(run.run_id, {
        confirm_inference_unload: Boolean(preflight.inference_unload_required),
        ...safety,
      })
      setReviewRunId(null)
      setPreflight(null)
      setMessage(`${run.display_name} restarted successfully. Attempt ${restarted.attempts.length} is now ${label(restarted.status)}.`)
      await refresh()
      onRestarted()
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Training could not be restarted.')
      await refresh()
    } finally {
      setBusyRunId(null)
    }
  }

  return (
    <section className="border-b border-gray-800 bg-gray-900 px-3 py-3 sm:px-5" aria-labelledby="training-recovery-heading">
      <div className="mx-auto max-w-[1280px] rounded-xl border border-amber-800/60 bg-amber-950/15 p-3 sm:p-4">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0">
            <h2 id="training-recovery-heading" className="text-sm font-semibold text-amber-100">Training recovery</h2>
            <p className="mt-1 text-xs leading-5 text-amber-100/75">
              Interrupted training can restart from its existing verified snapshot. Previous attempts stay in history.
            </p>
          </div>
          <button type="button" className="btn-ghost min-h-10 shrink-0 px-3 text-xs" onClick={() => { void refresh() }}>Refresh</button>
        </div>

        {safetyBlocked && <p className="mt-3 rounded-lg border border-amber-800/60 bg-amber-950/20 p-3 text-xs text-amber-100">Save or cancel annotation edits and previews before restarting training.</p>}
        {message && <p className="mt-3 rounded-lg border border-emerald-800/60 bg-emerald-950/20 p-3 text-sm text-emerald-100" role="status">{message}</p>}
        {error && <p className="mt-3 rounded-lg border border-red-800/60 bg-red-950/20 p-3 text-sm text-red-200" role="alert">{error}</p>}

        <div className="mt-3 grid grid-cols-1 gap-3 xl:grid-cols-2">
          {recoverable.map((run) => {
            const reviewing = reviewRunId === run.run_id && preflight !== null
            const busy = busyRunId === run.run_id
            return (
              <article key={run.run_id} className="min-w-0 rounded-lg border border-amber-900/70 bg-gray-900/45 p-3">
                <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="break-words text-sm font-semibold text-gray-100">{run.display_name}</h3>
                      <span className="rounded-full border border-amber-700/60 px-2 py-0.5 text-[11px] text-amber-200">{label(run.status)}</span>
                    </div>
                    <p className="mt-1 text-xs text-gray-400">
                      Epoch {run.current_epoch ?? '—'} / {run.total_epochs ?? '—'} · {run.attempts.length} previous attempt{run.attempts.length === 1 ? '' : 's'}
                    </p>
                    <p className="mt-1 text-xs text-gray-500">Snapshot ready · existing configuration will be reused</p>
                  </div>
                  {!reviewing && (
                    <button
                      type="button"
                      className="btn-primary min-h-10 shrink-0 px-3 text-sm"
                      disabled={busy || safetyBlocked}
                      title={safetyBlocked ? 'Save or cancel annotation edits and previews first.' : undefined}
                      onClick={() => { void prepareRestart(run) }}
                    >
                      {busy ? 'Checking…' : 'Restart training'}
                    </button>
                  )}
                </div>

                {reviewing && (
                  <div className="mt-3 rounded-lg border border-gray-700 bg-gray-950/35 p-3">
                    <p className="text-sm font-medium text-gray-100">Restart with the same frozen training setup?</p>
                    <p className="mt-1 text-xs leading-5 text-gray-400">
                      This creates attempt {run.attempts.length + 1} on the same immutable snapshot. It does not rebuild or modify the snapshot.
                    </p>
                    {preflight.inference_unload_required && (
                      <p className="mt-2 text-xs leading-5 text-amber-200">The currently loaded inference model will be released before training starts.</p>
                    )}
                    {preflight.warnings.map((warning) => (
                      <p key={warning.code} className="mt-2 text-xs leading-5 text-amber-200">{warning.message}</p>
                    ))}
                    <div className="mt-3 flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
                      <button
                        type="button"
                        className="btn-secondary min-h-10 px-3 text-sm"
                        disabled={busy}
                        onClick={() => { setReviewRunId(null); setPreflight(null) }}
                      >
                        Keep interrupted
                      </button>
                      <button
                        type="button"
                        className="btn-primary min-h-10 px-3 text-sm"
                        disabled={busy || safetyBlocked}
                        onClick={() => { void confirmRestart(run) }}
                      >
                        {busy ? 'Restarting…' : `Restart attempt ${run.attempts.length + 1}`}
                      </button>
                    </div>
                  </div>
                )}
              </article>
            )
          })}
        </div>
      </div>
    </section>
  )
}
