import { useEffect, useMemo, useState } from 'react'

import { api } from '../../api/client'
import { useStore } from '../../store'
import type {
  AIConfig,
  TrainingRealPreflightResponse,
  TrainingRunRecord,
  TrainingSnapshotRecord,
  TrainingSnapshotVerifyResponse,
} from '../../types'

const ACTIVE = new Set([
  'VALIDATING', 'QUEUED', 'STARTING', 'RUNNING',
  'COLLECTING_ARTIFACTS', 'VERIFYING', 'CANCELLING',
])

function label(value: string): string {
  return value.split(/[-_]/).filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(' ')
}

function metric(value: unknown): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : '—'
}

export default function LocalTrainingPanel({
  snapshot,
  verification,
  parameters,
  checkpointReferenceId,
  classCount,
}: {
  snapshot: TrainingSnapshotRecord | null
  verification: TrainingSnapshotVerifyResponse | null
  parameters: Record<string, unknown>
  checkpointReferenceId: string | null
  classCount: number | null
}) {
  const dirty = useStore((state) => state.dirtyAnnotations)
  const saving = useStore((state) => state.savingAnnotations)
  const preview = useStore((state) => state.samPreview)
  const setAIConfig = useStore((state) => state.setAIConfig)
  const [preflight, setPreflight] = useState<TrainingRealPreflightResponse | null>(null)
  const [run, setRun] = useState<TrainingRunRecord | null>(null)
  const [reviewing, setReviewing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [advanced, setAdvanced] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const ready = snapshot?.state === 'READY'
    && snapshot.integrity_status === 'verified'
    && (!verification || verification.verified)
  const safety = useMemo(() => ({
    unsaved_annotation_work: dirty,
    annotation_save_in_progress: saving,
    unresolved_preview: Boolean(preview),
  }), [dirty, saving, preview])

  useEffect(() => {
    if (!ready || !snapshot) return
    let active = true
    void api.listTrainingRuns().then((response) => {
      if (!active) return
      const restored = response.runs.find((item) => (
        item.snapshot_id === snapshot.snapshot_id
        && item.execution_mode === 'ultralytics-detection-training-v1'
        && ACTIVE.has(item.status)
      ))
      if (restored) setRun(restored)
    }).catch(() => undefined)
    return () => { active = false }
  }, [ready, snapshot?.snapshot_id])

  useEffect(() => {
    if (!ready || !snapshot || !checkpointReferenceId || run) {
      setPreflight(null)
      return
    }
    let active = true
    setError(null)
    void api.getTrainingRealPreflight({
      snapshot_id: snapshot.snapshot_id,
      parameters,
      checkpoint_reference_id: checkpointReferenceId,
      ...safety,
    }).then((value) => {
      if (active) setPreflight(value)
    }).catch((caught: unknown) => {
      if (active) {
        setError(
          (caught as { friendlyMessage?: string }).friendlyMessage
          ?? 'Real-training preflight is unavailable.',
        )
      }
    })
    return () => { active = false }
  }, [
    ready, snapshot?.snapshot_id, checkpointReferenceId,
    JSON.stringify(parameters), safety.unsaved_annotation_work,
    safety.annotation_save_in_progress, safety.unresolved_preview, run?.run_id,
  ])

  useEffect(() => {
    if (!run || !ACTIVE.has(run.status)) return
    let active = true
    const timer = window.setInterval(() => {
      void api.getTrainingRun(run.run_id)
        .then((value) => { if (active) setRun(value) })
        .catch(() => undefined)
    }, 1000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [run?.run_id, run?.status])

  if (!ready || !snapshot) return null

  const start = async () => {
    if (!checkpointReferenceId) return
    setBusy(true)
    setError(null)
    try {
      const created = await api.createTrainingRun({
        snapshot_id: snapshot.snapshot_id,
        model_family_id: snapshot.model_family_id,
        training_adapter_id: snapshot.training_adapter_id,
        executor_id: 'local',
        execution_mode: 'ultralytics-detection-training-v1',
        parameters,
        checkpoint_reference_id: checkpointReferenceId,
      })
      setRun(await api.startLocalTraining(created.run_id, {
        confirm_inference_unload: Boolean(preflight?.inference_unload_required),
        ...safety,
      }))
      setReviewing(false)
    } catch (caught: unknown) {
      setError(
        (caught as { friendlyMessage?: string }).friendlyMessage
        ?? 'Local training could not be started.',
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
    } finally {
      setBusy(false)
    }
  }

  const reloadPrevious = async () => {
    if (!run?.previous_inference) return
    setBusy(true)
    try {
      const config = run.previous_inference as unknown as AIConfig
      await api.setAIConfig(config)
      setAIConfig(config)
    } catch (caught: unknown) {
      setError(
        (caught as { friendlyMessage?: string }).friendlyMessage
        ?? 'The previous inference model could not be reloaded safely.',
      )
    } finally {
      setBusy(false)
    }
  }

  const safetyBlocked = dirty || saving || Boolean(preview)
  const framework = preflight?.framework_metadata
  const latest = run?.latest_metrics ?? {}

  return (
    <section className="panel p-4" aria-labelledby="local-training-heading">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 id="local-training-heading" className="text-lg font-semibold text-gray-100">
            Local YOLO11 Detection training
          </h2>
          <p className="mt-1 text-sm text-gray-400">
            Real training runs in an isolated process and produces unregistered checkpoints.
          </p>
        </div>
        <span className="rounded-full border border-green-700 bg-green-950/30 px-2.5 py-1 text-xs text-green-100">
          Real local training
        </span>
      </div>

      {error && <p role="alert" className="mt-3 text-sm text-red-300">{error}</p>}
      {!checkpointReferenceId && (
        <p className="mt-3 text-sm text-amber-200">
          A locally integrity-checked YOLO11 Nano or Small checkpoint is required. Its displayed
          trust category distinguishes local hashing from authority verification. Use the explicit
          checkpoint download action in the split plan before starting training.
        </p>
      )}
      {safetyBlocked && (
        <p className="mt-3 text-sm text-amber-200">
          Save or cancel unsaved annotations, an active save, and any unresolved preview before training.
        </p>
      )}

      {preflight && !run && (
        <>
          <dl className="mt-4 grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">Preflight</dt><dd>{label(preflight.state)}</dd></div>
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">Ultralytics</dt><dd>{framework?.ultralytics_version ?? 'Missing'}</dd></div>
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">PyTorch</dt><dd>{framework?.torch_version ?? 'Missing'}</dd></div>
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">Disk estimate</dt><dd>{Math.ceil(preflight.estimated_required_disk_bytes / 1048576)} MiB</dd></div>
          </dl>
          {preflight.reason_codes.map((reason) => (
            <p key={reason} className="mt-2 text-sm text-red-300">{label(reason)}</p>
          ))}
          {preflight.warnings.map((warning) => (
            <p key={warning.code} className="mt-2 text-sm text-amber-200">{warning.message}</p>
          ))}
          <button
            type="button"
            className="btn-primary mt-4"
            disabled={!preflight.can_start_training || safetyBlocked || busy}
            onClick={() => setReviewing(true)}
          >
            Start local training
          </button>
        </>
      )}

      {run && ACTIVE.has(run.status) && (
        <div className="mt-4" role="status" aria-live="polite">
          <div className="flex flex-wrap justify-between gap-2">
            <h3 className="font-semibold">Training YOLO11 Detection</h3>
            <span className="text-xs">Heartbeat: {label(run.heartbeat_health)}</span>
          </div>
          <p className="mt-2">Epoch {run.current_epoch ?? '—'} / {run.total_epochs ?? '—'}</p>
          <p className="text-sm text-gray-400">{run.latest_safe_message}</p>
          <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-5">
            <div><dt>Box loss</dt><dd>{metric(latest.box_loss)}</dd></div>
            <div><dt>Precision</dt><dd>{metric(latest.precision)}</dd></div>
            <div><dt>Recall</dt><dd>{metric(latest.recall)}</dd></div>
            <div><dt>mAP50</dt><dd>{metric(latest.map50)}</dd></div>
            <div><dt>mAP50–95</dt><dd>{metric(latest.map50_95)}</dd></div>
          </dl>
          {run.cancellable && (
            <button type="button" className="btn-secondary mt-4" disabled={busy} onClick={() => { void cancel() }}>
              Cancel training
            </button>
          )}
        </div>
      )}

      {run?.status === 'COMPLETED' && (
        <div className="mt-4 rounded border border-green-700 bg-green-950/20 p-4">
          <h3 className="font-semibold text-green-100">Training completed</h3>
          <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-2">
            <div><dt>Best checkpoint</dt><dd>{run.checkpoint_state === 'verified' ? 'Verified' : '—'}</dd></div>
            <div><dt>Last checkpoint</dt><dd>{run.checkpoint_state === 'verified' ? 'Verified' : '—'}</dd></div>
            <div><dt>Completed epochs</dt><dd>{run.current_epoch ?? '—'}</dd></div>
            <div><dt>Box mAP50</dt><dd>{metric(latest.map50)}</dd></div>
            <div><dt>Box mAP50–95</dt><dd>{metric(latest.map50_95)}</dd></div>
            <div><dt>Precision / Recall</dt><dd>{metric(latest.precision)} / {metric(latest.recall)}</dd></div>
          </dl>
          <p className="mt-3 text-sm text-green-200">
            This checkpoint has not been evaluated independently, registered in Model Lake, or activated.
          </p>
          {run.previous_inference && (
            <button type="button" className="btn-secondary mt-3" disabled={busy} onClick={() => { void reloadPrevious() }}>
              Reload previous inference model
            </button>
          )}
        </div>
      )}

      {run && ['FAILED', 'CANCELLED', 'INTERRUPTED', 'ORPHANED'].includes(run.status) && (
        <div className="mt-4 rounded border border-amber-700 bg-amber-950/20 p-4">
          <h3 className="font-semibold">{run.status === 'CANCELLED' ? 'Training cancelled' : `Training ${label(run.status)}`}</h3>
          {run.error_code && (
            <dl className="mt-2 grid gap-2 text-sm sm:grid-cols-3">
              <div><dt className="text-xs text-gray-500">Stage</dt><dd>{label(run.failure_stage ?? run.current_stage)}</dd></div>
              <div><dt className="text-xs text-gray-500">Code</dt><dd className="break-all">{run.error_code}</dd></div>
              {run.diagnostic_id && <div><dt className="text-xs text-gray-500">Diagnostic</dt><dd className="break-all">{run.diagnostic_id}</dd></div>}
            </dl>
          )}
          <p className="mt-1 text-sm">{run.safe_error_message ?? run.latest_safe_message}</p>
          {run.error_code === 'TRAINING_CUDA_OOM' && (
            <p className="mt-2 text-sm">Reduce batch or image size, use YOLO11 Nano, or select CPU.</p>
          )}
          <p className="mt-2 text-sm">No model was registered. Partial checkpoints are non-final.</p>
        </div>
      )}

      <button type="button" className="btn-ghost mt-4" onClick={() => setAdvanced((value) => !value)}>
        {advanced ? 'Hide advanced parameters' : 'Show advanced parameters'}
      </button>
      {advanced && (
        <dl className="mt-2 grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-5">
          {['batch_size', 'workers', 'amp', 'patience', 'seed'].map((name) => (
            <div key={name}><dt>{label(name)}</dt><dd>{String(parameters[name] ?? '—')}</dd></div>
          ))}
        </dl>
      )}

      {reviewing && preflight && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div role="dialog" aria-modal="true" aria-labelledby="training-review-heading" className="w-full max-w-xl rounded-lg border border-gray-600 bg-gray-800 p-5">
            <h3 id="training-review-heading" className="text-lg font-semibold">Review local training</h3>
            <ul className="mt-3 space-y-1 text-sm">
              <li>Model: YOLO11 Detection — {label(String(parameters.model_size))}</li>
              <li>Checkpoint: {checkpointReferenceId}</li>
              <li>Snapshot: {snapshot.snapshot_id}</li>
              <li>Annotation source: {label(snapshot.annotation_source)}</li>
              <li>Images: {snapshot.train_count} train / {snapshot.validation_count} validation</li>
              <li>Classes: {classCount ?? 'Verified frozen class map'}</li>
              <li>Image size / epochs / batch: {String(parameters.image_size)} / {String(parameters.epochs)} / {String(parameters.batch_size)}</li>
              <li>Device / AMP: {String(parameters.device)} / {String(parameters.amp)}</li>
              <li>Disk estimate: {Math.ceil(preflight.estimated_required_disk_bytes / 1048576)} MiB</li>
              <li>Inference unload: {preflight.inference_unload_required ? 'Required after this confirmation' : 'Not required'}</li>
              <li>Environment: Ultralytics {framework?.ultralytics_version}, PyTorch {framework?.torch_version}</li>
              <li>No automatic Model Lake registration or activation will occur.</li>
            </ul>
            {preflight.inference_unload_required && (
              <p className="mt-3 rounded border border-amber-700 p-3 text-sm text-amber-200">
                The active inference model will be unloaded and AI prediction will be unavailable during training.
                Annotation data remains intact. The model will not reload automatically.
              </p>
            )}
            <div className="mt-5 flex justify-end gap-2">
              <button type="button" className="btn-secondary" onClick={() => setReviewing(false)}>Cancel</button>
              <button type="button" className="btn-primary" disabled={busy} onClick={() => { void start() }}>
                {preflight.inference_unload_required ? 'Unload model and start training' : 'Confirm and start training'}
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  )
}
