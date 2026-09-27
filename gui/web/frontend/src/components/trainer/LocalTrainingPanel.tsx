import { useEffect, useMemo, useState } from 'react'

import { api } from '../../api/client'
import { TRAINER_RESYNC_EVENT } from '../../lib/trainerSync'
import { useStore } from '../../store'
import type {
  AIConfig,
  TrainingRealPreflightResponse,
  TrainingRunEvent,
  TrainingRunRecord,
  TrainingSnapshotRecord,
  TrainingSnapshotVerifyResponse,
} from '../../types'

const ACTIVE = new Set([
  'VALIDATING', 'QUEUED', 'STARTING', 'RUNNING',
  'COLLECTING_ARTIFACTS', 'VERIFYING', 'CANCELLING',
])

type SnapshotExecutionConfiguration = {
  schema_version: number
  snapshot_id: string
  specification_digest: string
  model_family_id: string
  training_adapter_id: string
  parameters: Record<string, unknown>
  checkpoint_reference_id: string
  checkpoint: Record<string, unknown>
}

function resolveTrainerApiBase(): string {
  const injected = (globalThis as unknown as { window?: { ctl?: { apiBase?: unknown } } })?.window?.ctl?.apiBase
  if (typeof injected === 'string' && injected.trim()) return injected.trim()
  const envBase = (import.meta as unknown as { env?: { VITE_API_BASE?: unknown } })?.env?.VITE_API_BASE
  if (typeof envBase === 'string' && envBase.trim()) return envBase.trim()
  return '/api'
}

async function getSnapshotExecutionConfiguration(snapshotId: string): Promise<SnapshotExecutionConfiguration> {
  const response = await fetch(
    `${resolveTrainerApiBase()}/trainer/snapshots/${encodeURIComponent(snapshotId)}/execution-configuration`,
    { headers: { Accept: 'application/json' } },
  )
  if (!response.ok) {
    throw new Error(`Snapshot execution configuration request failed (${response.status}).`)
  }
  return await response.json() as SnapshotExecutionConfiguration
}

function label(value: string): string {
  return value.split(/[-_]/).filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(' ')
}

function metric(value: unknown): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : '—'
}

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function formatDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return '—'
  const total = Math.round(seconds)
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const secs = total % 60
  if (hours > 0) return `${hours}h ${minutes}m ${secs}s`
  if (minutes > 0) return `${minutes}m ${secs}s`
  return `${secs}s`
}

function elapsedSeconds(startedAt: string | null, completedAt: string | null): number | null {
  if (!startedAt) return null
  const start = Date.parse(startedAt)
  const end = completedAt ? Date.parse(completedAt) : Date.now()
  if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) return null
  return (end - start) / 1000
}

type EpochPoint = {
  epoch: number
  box_loss?: number
  seg_loss?: number
  cls_loss?: number
  dfl_loss?: number
  precision?: number
  recall?: number
  map50?: number
  map50_95?: number
}

type EpochMetricKey = Exclude<keyof EpochPoint, 'epoch'>

type ChartSeries = {
  key: EpochMetricKey
  label: string
  strokeClass: string
  dotClass: string
}

function epochPoints(events: TrainingRunEvent[]): EpochPoint[] {
  const byEpoch = new Map<number, EpochPoint>()
  for (const event of events) {
    if (event.event_type !== 'EPOCH_COMPLETED') continue
    const epoch = finiteNumber(event.payload.epoch)
    if (epoch === null) continue
    const point: EpochPoint = { epoch }
    for (const key of [
      'box_loss', 'seg_loss', 'cls_loss', 'dfl_loss',
      'precision', 'recall', 'map50', 'map50_95',
    ] as EpochMetricKey[]) {
      const value = finiteNumber(event.payload[key])
      if (value !== null) point[key] = value
    }
    byEpoch.set(epoch, point)
  }
  return [...byEpoch.values()].sort((a, b) => a.epoch - b.epoch)
}

function latestBatchProgress(events: TrainingRunEvent[]): {
  epoch: number
  batch: number
  totalBatches: number
} | null {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index]
    if (event.event_type !== 'BATCH_PROGRESS') continue
    const epoch = finiteNumber(event.payload.epoch)
    const batch = finiteNumber(event.payload.batch)
    const totalBatches = finiteNumber(event.payload.total_batches)
    if (epoch !== null && batch !== null && totalBatches !== null && totalBatches > 0) {
      return { epoch, batch, totalBatches }
    }
  }
  return null
}

function bestEpochPoint(points: EpochPoint[]): EpochPoint | null {
  let best: EpochPoint | null = null
  for (const point of points) {
    if (point.map50_95 === undefined) continue
    if (!best || best.map50_95 === undefined || point.map50_95 > best.map50_95) {
      best = point
    }
  }
  return best
}

function TrainingLineChart({
  title,
  description,
  points,
  series,
  fixedRange,
}: {
  title: string
  description: string
  points: EpochPoint[]
  series: ChartSeries[]
  fixedRange?: [number, number]
}) {
  const width = 640
  const height = 220
  const left = 46
  const right = 18
  const top = 18
  const bottom = 34
  const plotWidth = width - left - right
  const plotHeight = height - top - bottom
  const values = points.flatMap((point) => (
    series
      .map((item) => point[item.key])
      .filter((value): value is number => typeof value === 'number' && Number.isFinite(value))
  ))

  if (points.length === 0 || values.length === 0) {
    return (
      <div className="rounded border border-gray-700 bg-gray-900/30 p-3">
        <h4 className="text-sm font-semibold text-gray-200">{title}</h4>
        <p className="mt-1 text-xs text-gray-500">Waiting for the first completed epoch.</p>
      </div>
    )
  }

  let minValue = fixedRange?.[0] ?? Math.min(...values)
  let maxValue = fixedRange?.[1] ?? Math.max(...values)
  if (!fixedRange && minValue === maxValue) {
    const padding = Math.abs(minValue) > 0 ? Math.abs(minValue) * 0.05 : 0.05
    minValue -= padding
    maxValue += padding
  }
  const minEpoch = points[0].epoch
  const maxEpoch = points[points.length - 1].epoch
  const epochSpan = Math.max(1, maxEpoch - minEpoch)
  const valueSpan = maxValue - minValue

  const x = (epoch: number) => left + ((epoch - minEpoch) / epochSpan) * plotWidth
  const y = (value: number) => top + ((maxValue - value) / valueSpan) * plotHeight
  const pathFor = (key: EpochMetricKey) => points
    .filter((point) => typeof point[key] === 'number')
    .map((point, index) => `${index === 0 ? 'M' : 'L'} ${x(point.epoch).toFixed(2)} ${y(point[key] as number).toFixed(2)}`)
    .join(' ')

  return (
    <div className="rounded border border-gray-700 bg-gray-900/30 p-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h4 className="text-sm font-semibold text-gray-200">{title}</h4>
          <p className="mt-0.5 text-xs text-gray-500">{description}</p>
        </div>
        <div className="flex flex-wrap gap-3 text-xs text-gray-400">
          {series.map((item) => (
            <span key={item.key} className="inline-flex items-center gap-1.5">
              <span className={`h-2 w-2 rounded-full ${item.dotClass}`} />
              {item.label}
            </span>
          ))}
        </div>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="mt-3 h-48 w-full"
        role="img"
        aria-label={`${title}. ${description}`}
      >
        {[0, 0.5, 1].map((fraction) => {
          const gridY = top + fraction * plotHeight
          const gridValue = maxValue - fraction * valueSpan
          return (
            <g key={fraction}>
              <line x1={left} x2={width - right} y1={gridY} y2={gridY} className="stroke-gray-800" strokeWidth="1" />
              <text x={left - 7} y={gridY + 4} textAnchor="end" className="fill-gray-500 text-[10px]">
                {gridValue.toFixed(3)}
              </text>
            </g>
          )
        })}
        <line x1={left} x2={width - right} y1={height - bottom} y2={height - bottom} className="stroke-gray-700" strokeWidth="1" />
        {series.map((item) => (
          <g key={item.key}>
            <path d={pathFor(item.key)} fill="none" className={item.strokeClass} strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
            {points.map((point) => {
              const value = point[item.key]
              if (typeof value !== 'number') return null
              return (
                <circle
                  key={`${item.key}-${point.epoch}`}
                  cx={x(point.epoch)}
                  cy={y(value)}
                  r="3"
                  className={`${item.strokeClass} fill-gray-950`}
                  strokeWidth="2"
                />
              )
            })}
          </g>
        ))}
        <text x={left} y={height - 10} className="fill-gray-500 text-[10px]">Epoch {minEpoch}</text>
        <text x={width - right} y={height - 10} textAnchor="end" className="fill-gray-500 text-[10px]">Epoch {maxEpoch}</text>
      </svg>
    </div>
  )
}

export default function LocalTrainingPanel({
  snapshot,
  verification,
  parameters,
  checkpointReferenceId,
  classCount,
  externalStartBlocked = false,
  externalStartBlockMessage,
}: {
  snapshot: TrainingSnapshotRecord | null
  verification: TrainingSnapshotVerifyResponse | null
  parameters: Record<string, unknown>
  checkpointReferenceId: string | null
  classCount: number | null
  externalStartBlocked?: boolean
  externalStartBlockMessage?: string
}) {
  const dirty = useStore((state) => state.dirtyAnnotations)
  const saving = useStore((state) => state.savingAnnotations)
  const preview = useStore((state) => state.samPreview)
  const setAIConfig = useStore((state) => state.setAIConfig)
  const [preflight, setPreflight] = useState<TrainingRealPreflightResponse | null>(null)
  const [run, setRun] = useState<TrainingRunRecord | null>(null)
  const [events, setEvents] = useState<TrainingRunEvent[]>([])
  const [reviewing, setReviewing] = useState(false)
  const [reviewConfiguration, setReviewConfiguration] = useState<SnapshotExecutionConfiguration | null>(null)
  const [busy, setBusy] = useState(false)
  const [advanced, setAdvanced] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [otherActiveRun, setOtherActiveRun] = useState<TrainingRunRecord | null>(null)

  const ready = snapshot?.state === 'READY'
    && snapshot.integrity_status === 'verified'
    && (!verification || verification.verified)
  const safety = useMemo(() => ({
    unsaved_annotation_work: dirty,
    annotation_save_in_progress: saving,
    unresolved_preview: Boolean(preview),
  }), [dirty, saving, preview])

  const refreshRunState = async () => {
    if (!snapshot) return
    try {
      const response = await api.listTrainingRuns()
      const activeForSnapshot = response.runs.find((item) => (
        item.snapshot_id === snapshot.snapshot_id
        && item.execution_mode === 'ultralytics-detection-training-v1'
        && ACTIVE.has(item.status)
      ))
      const other = response.runs.find((item) => (
        item.execution_mode === 'ultralytics-detection-training-v1'
        && ACTIVE.has(item.status)
        && item.run_id !== run?.run_id
        && item.snapshot_id !== snapshot.snapshot_id
      )) ?? null
      setOtherActiveRun(other)
      if (!run && activeForSnapshot) setRun(activeForSnapshot)
      if (run) {
        const fresh = response.runs.find((item) => item.run_id === run.run_id)
        if (fresh) setRun(fresh)
      }
    } catch {
      // Existing polling/error surfaces remain authoritative.
    }
    if (run) {
      void api.getTrainingRunEvents(run.run_id, 0)
        .then((response) => setEvents(response.events))
        .catch(() => undefined)
    }
  }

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
      const other = response.runs.find((item) => (
        item.execution_mode === 'ultralytics-detection-training-v1'
        && ACTIVE.has(item.status)
        && item.snapshot_id !== snapshot.snapshot_id
      )) ?? null
      setOtherActiveRun(other)
      if (restored) setRun(restored)
    }).catch(() => undefined)
    return () => { active = false }
  }, [ready, snapshot?.snapshot_id])

  useEffect(() => {
    const onResync = () => { void refreshRunState() }
    window.addEventListener(TRAINER_RESYNC_EVENT, onResync)
    return () => window.removeEventListener(TRAINER_RESYNC_EVENT, onResync)
  }, [run?.run_id, snapshot?.snapshot_id])

  useEffect(() => {
    setReviewConfiguration(null)
    setReviewing(false)
  }, [snapshot?.snapshot_id])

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

  useEffect(() => {
    if (!run) {
      setEvents([])
      return
    }
    let active = true
    const refresh = () => {
      void api.getTrainingRunEvents(run.run_id, 0)
        .then((response) => { if (active) setEvents(response.events) })
        .catch(() => undefined)
    }
    refresh()
    if (!ACTIVE.has(run.status)) {
      return () => { active = false }
    }
    const timer = window.setInterval(refresh, 1000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [run?.run_id, run?.status])

  const history = useMemo(() => epochPoints(events), [events])
  const batchProgress = useMemo(() => latestBatchProgress(events), [events])
  const bestValidationPoint = useMemo(() => bestEpochPoint(history), [history])
  const bestEpochNumber = bestValidationPoint?.epoch ?? null

  if (!ready || !snapshot) return null

  const isSegmentation = snapshot.model_family_id === 'yolo11-segmentation'
  const taskLabel = isSegmentation ? 'Segmentation' : 'Detection'
  const validationMetricLabel = isSegmentation ? 'Mask mAP50–95' : 'mAP50–95'

  const openReview = async () => {
    if (externalStartBlocked || otherActiveRun) return
    setBusy(true)
    setError(null)
    try {
      const configuration = await getSnapshotExecutionConfiguration(snapshot.snapshot_id)
      if (configuration.snapshot_id !== snapshot.snapshot_id) {
        throw new Error('Snapshot execution configuration does not match the selected snapshot.')
      }
      setReviewConfiguration(configuration)
      setReviewing(true)
    } catch (caught: unknown) {
      setReviewConfiguration(null)
      setReviewing(false)
      setError(
        caught instanceof Error
          ? caught.message
          : 'The immutable snapshot execution configuration could not be loaded.',
      )
    } finally {
      setBusy(false)
    }
  }

  const start = async () => {
    if (!checkpointReferenceId || !reviewConfiguration || externalStartBlocked || otherActiveRun) return
    setBusy(true)
    setError(null)
    setEvents([])
    try {
      const created = await api.createTrainingRun({
        snapshot_id: snapshot.snapshot_id,
        model_family_id: snapshot.model_family_id,
        training_adapter_id: snapshot.training_adapter_id,
        executor_id: 'local',
        execution_mode: 'ultralytics-detection-training-v1',
        parameters: reviewConfiguration.parameters,
        checkpoint_reference_id: reviewConfiguration.checkpoint_reference_id,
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
  const startBlocked = safetyBlocked || externalStartBlocked || Boolean(otherActiveRun)
  const framework = preflight?.framework_metadata
  const persistedLatest = run?.latest_metrics ?? {}
  const latestEpochPoint = history.length > 0 ? history[history.length - 1] : null
  const latest = latestEpochPoint ? { ...persistedLatest, ...latestEpochPoint } : persistedLatest
  const latestEvent = events.reduce<TrainingRunEvent | null>((current, event) => (
    !current || event.sequence_number > current.sequence_number ? event : current
  ), null)
  const visibleStage = run && ACTIVE.has(run.status) && latestEvent?.stage
    ? latestEvent.stage
    : run?.current_stage
  const visibleMessage = run && ACTIVE.has(run.status) && latestEvent?.safe_message
    ? latestEvent.safe_message
    : run?.latest_safe_message
  const totalEpochs = run?.total_epochs ?? finiteNumber(parameters.epochs)
  const eventEpoch = latestEvent ? finiteNumber(latestEvent.payload.epoch) : null
  const visibleEpoch = eventEpoch ?? batchProgress?.epoch ?? run?.current_epoch ?? null
  const completedEpochFromHistory = latestEpochPoint?.epoch ?? 0
  const visibleBatchProgress = batchProgress?.epoch === visibleEpoch ? batchProgress : null
  const progressFraction = (() => {
    if (run?.status === 'COMPLETED') return 1
    if (!totalEpochs || totalEpochs <= 0) return 0
    if (batchProgress && batchProgress.epoch <= totalEpochs) {
      return Math.min(1, Math.max(0, (
        (batchProgress.epoch - 1) + (batchProgress.batch / batchProgress.totalBatches)
      ) / totalEpochs))
    }
    return Math.min(1, Math.max(0, completedEpochFromHistory / totalEpochs))
  })()
  const progressPercent = Math.round(progressFraction * 100)
  const elapsed = run ? elapsedSeconds(run.started_at, run.completed_at) : null
  const eta = run && ACTIVE.has(run.status) && elapsed !== null && progressFraction > 0 && progressFraction < 1
    ? Math.max(0, (elapsed / progressFraction) - elapsed)
    : null

  return (
    <section className="panel p-4" aria-labelledby="local-training-heading">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 id="local-training-heading" className="text-lg font-semibold text-gray-100">
            Local YOLO11 {taskLabel} training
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
      {externalStartBlocked && externalStartBlockMessage && <p className="mt-3 text-sm text-amber-200">{externalStartBlockMessage}</p>}
      {otherActiveRun && !run && <p className="mt-3 text-sm text-amber-200">Another local training run ({otherActiveRun.display_name}) is already active. Finish or cancel it before starting another.</p>}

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
            disabled={!preflight.can_start_training || startBlocked || busy}
            title={externalStartBlocked ? externalStartBlockMessage : otherActiveRun ? 'Another local training run is active.' : undefined}
            onClick={() => { void openReview() }}
          >
            {busy ? 'Loading frozen configuration…' : 'Start local training'}
          </button>
        </>
      )}

      {run && ACTIVE.has(run.status) && (
        <div className="mt-4" role="status" aria-live="polite">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h3 className="font-semibold">Training YOLO11 {taskLabel}</h3>
              <p className="mt-1 text-sm text-gray-400">{visibleMessage}</p>
            </div>
            <div className="text-right text-xs text-gray-400">
              <div>{label(run.status)} · {label(visibleStage ?? run.current_stage)}</div>
              <div className="mt-1">Heartbeat: {label(run.heartbeat_health)}</div>
            </div>
          </div>

          <div className="mt-4 rounded border border-gray-700 bg-gray-900/30 p-4">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div>
                <div className="text-xs uppercase tracking-wide text-gray-500">Progress</div>
                <div className="mt-1 text-2xl font-semibold text-gray-100">{progressPercent}%</div>
              </div>
              <div className="text-right text-sm">
                <div>Current epoch {visibleEpoch ?? '—'} / {run.total_epochs ?? '—'}</div>
                {totalEpochs && (
                  <div className="mt-1 text-gray-400">Completed {completedEpochFromHistory} / {totalEpochs}</div>
                )}
                {visibleBatchProgress && (
                  <div className="mt-1 text-gray-400">Batch {visibleBatchProgress.batch} / {visibleBatchProgress.totalBatches}</div>
                )}
              </div>
            </div>
            <div className="mt-3 h-2.5 overflow-hidden rounded-full bg-gray-800" aria-label={`Training progress ${progressPercent}%`}>
              <div className="h-full rounded-full bg-green-500 transition-all duration-500" style={{ width: `${progressPercent}%` }} />
            </div>
            <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-2">
              <div><dt className="text-xs text-gray-500">Elapsed</dt><dd>{formatDuration(elapsed)}</dd></div>
              <div><dt className="text-xs text-gray-500">Estimated remaining</dt><dd>{formatDuration(eta)}</dd></div>
            </dl>
          </div>

          <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">Box loss</dt><dd className="mt-1 text-lg">{metric(latest.box_loss)}</dd></div>
            {isSegmentation && (
              <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">Segmentation loss</dt><dd className="mt-1 text-lg">{metric(latest.seg_loss)}</dd></div>
            )}
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">Class loss</dt><dd className="mt-1 text-lg">{metric(latest.cls_loss)}</dd></div>
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">DFL loss</dt><dd className="mt-1 text-lg">{metric(latest.dfl_loss)}</dd></div>
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">{isSegmentation ? 'Mask precision' : 'Precision'}</dt><dd className="mt-1 text-lg">{metric(latest.precision)}</dd></div>
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">{isSegmentation ? 'Mask recall' : 'Recall'}</dt><dd className="mt-1 text-lg">{metric(latest.recall)}</dd></div>
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">{isSegmentation ? 'Mask mAP50' : 'mAP50'}</dt><dd className="mt-1 text-lg">{metric(latest.map50)}</dd></div>
            <div className="rounded bg-gray-900/40 p-3"><dt className="text-xs text-gray-500">{validationMetricLabel}</dt><dd className="mt-1 text-lg">{metric(latest.map50_95)}</dd></div>
          </dl>
          {bestValidationPoint && (
            <div className="mt-4 rounded border border-blue-800 bg-blue-950/20 p-3">
              <div className="text-xs uppercase tracking-wide text-blue-300">Best so far · by {validationMetricLabel}</div>
              <dl className="mt-2 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-5">
                <div><dt className="text-xs text-gray-500">Epoch</dt><dd>{bestValidationPoint.epoch}</dd></div>
                <div><dt className="text-xs text-gray-500">{validationMetricLabel}</dt><dd>{metric(bestValidationPoint.map50_95)}</dd></div>
                <div><dt className="text-xs text-gray-500">{isSegmentation ? 'Mask mAP50' : 'mAP50'}</dt><dd>{metric(bestValidationPoint.map50)}</dd></div>
                <div><dt className="text-xs text-gray-500">{isSegmentation ? 'Mask precision' : 'Precision'}</dt><dd>{metric(bestValidationPoint.precision)}</dd></div>
                <div><dt className="text-xs text-gray-500">{isSegmentation ? 'Mask recall' : 'Recall'}</dt><dd>{metric(bestValidationPoint.recall)}</dd></div>
              </dl>
            </div>
          )}
          {run.cancellable && (
            <button type="button" className="btn-secondary mt-4" disabled={busy} onClick={() => { void cancel() }}>
              Cancel training
            </button>
          )}
        </div>
      )}

      {run?.status === 'COMPLETED' && (
        <div className="mt-4 rounded border border-green-700 bg-green-950/20 p-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h3 className="font-semibold text-green-100">Training completed</h3>
              <p className="mt-1 text-sm text-green-200">Verified checkpoints and final metrics are available.</p>
            </div>
            <span className="rounded-full border border-green-700 px-2.5 py-1 text-xs text-green-100">100%</span>
          </div>
          <div className="mt-4 rounded border border-green-800 bg-green-950/20 p-3">
            <div className="text-xs uppercase tracking-wide text-green-300">Best validation result · by {validationMetricLabel}</div>
            <dl className="mt-2 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-5">
              <div><dt className="text-xs text-gray-400">Epoch</dt><dd>{bestEpochNumber ?? '—'}</dd></div>
              <div><dt className="text-xs text-gray-400">{validationMetricLabel}</dt><dd>{metric(bestValidationPoint?.map50_95)}</dd></div>
              <div><dt className="text-xs text-gray-400">{isSegmentation ? 'Mask mAP50' : 'mAP50'}</dt><dd>{metric(bestValidationPoint?.map50)}</dd></div>
              <div><dt className="text-xs text-gray-400">{isSegmentation ? 'Mask precision' : 'Precision'}</dt><dd>{metric(bestValidationPoint?.precision)}</dd></div>
              <div><dt className="text-xs text-gray-400">{isSegmentation ? 'Mask recall' : 'Recall'}</dt><dd>{metric(bestValidationPoint?.recall)}</dd></div>
            </dl>
          </div>
          <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <div><dt className="text-xs text-gray-400">Total duration</dt><dd>{formatDuration(elapsed)}</dd></div>
            <div><dt className="text-xs text-gray-400">Completed epochs</dt><dd>{run.current_epoch ?? '—'} / {run.total_epochs ?? '—'}</dd></div>
            <div><dt className="text-xs text-gray-400">Best checkpoint</dt><dd>{run.checkpoint_state === 'verified' ? 'Verified' : '—'}</dd></div>
            <div><dt className="text-xs text-gray-400">Last checkpoint</dt><dd>{run.checkpoint_state === 'verified' ? 'Verified' : '—'}</dd></div>
          </dl>
          <div className="mt-4 border-t border-green-900 pt-3">
            <div className="text-xs uppercase tracking-wide text-gray-400">Configuration used</div>
            <dl className="mt-2 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-5">
              <div><dt className="text-xs text-gray-500">Model</dt><dd>YOLO11 {taskLabel} {label(String(run.parameters.model_size ?? '—'))}</dd></div>
              <div><dt className="text-xs text-gray-500">Device</dt><dd>{String(run.parameters.device ?? '—')}</dd></div>
              <div><dt className="text-xs text-gray-500">Image size</dt><dd>{String(run.parameters.image_size ?? '—')}</dd></div>
              <div><dt className="text-xs text-gray-500">Batch size</dt><dd>{String(run.parameters.batch_size ?? '—')}</dd></div>
              <div><dt className="text-xs text-gray-500">Epochs</dt><dd>{String(run.parameters.epochs ?? run.total_epochs ?? '—')}</dd></div>
            </dl>
          </div>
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

      {run && history.length > 0 && (
        <div className="mt-5">
          <div className="mb-3">
            <h3 className="font-semibold text-gray-100">Training curves</h3>
            <p className="mt-1 text-sm text-gray-400">Metrics recorded after each completed epoch.</p>
          </div>
          <div className="grid gap-4 xl:grid-cols-2">
            <TrainingLineChart
              title="Loss over epochs"
              description="Lower loss generally indicates the model is fitting the training data better."
              points={history}
              series={isSegmentation ? [
                { key: 'box_loss', label: 'Box loss', strokeClass: 'stroke-cyan-400', dotClass: 'bg-cyan-400' },
                { key: 'seg_loss', label: 'Segmentation loss', strokeClass: 'stroke-pink-400', dotClass: 'bg-pink-400' },
                { key: 'cls_loss', label: 'Class loss', strokeClass: 'stroke-violet-400', dotClass: 'bg-violet-400' },
                { key: 'dfl_loss', label: 'DFL loss', strokeClass: 'stroke-amber-400', dotClass: 'bg-amber-400' },
              ] : [
                { key: 'box_loss', label: 'Box loss', strokeClass: 'stroke-cyan-400', dotClass: 'bg-cyan-400' },
                { key: 'cls_loss', label: 'Class loss', strokeClass: 'stroke-violet-400', dotClass: 'bg-violet-400' },
                { key: 'dfl_loss', label: 'DFL loss', strokeClass: 'stroke-amber-400', dotClass: 'bg-amber-400' },
              ]}
            />
            <TrainingLineChart
              title="mAP over epochs"
              description={isSegmentation
                ? 'Higher mask mAP indicates stronger segmentation performance on validation data.'
                : 'Higher mAP indicates stronger detection performance on validation data.'}
              points={history}
              fixedRange={[0, 1]}
              series={[
                { key: 'map50', label: isSegmentation ? 'Mask mAP50' : 'mAP50', strokeClass: 'stroke-green-400', dotClass: 'bg-green-400' },
                { key: 'map50_95', label: validationMetricLabel, strokeClass: 'stroke-blue-400', dotClass: 'bg-blue-400' },
              ]}
            />
            <TrainingLineChart
              title="Precision and recall over epochs"
              description={isSegmentation
                ? 'Mask precision tracks false-positive mask regions; mask recall tracks missed crack regions.'
                : 'Precision tracks false positives; recall tracks missed detections.'}
              points={history}
              fixedRange={[0, 1]}
              series={[
                { key: 'precision', label: isSegmentation ? 'Mask precision' : 'Precision', strokeClass: 'stroke-fuchsia-400', dotClass: 'bg-fuchsia-400' },
                { key: 'recall', label: isSegmentation ? 'Mask recall' : 'Recall', strokeClass: 'stroke-orange-400', dotClass: 'bg-orange-400' },
              ]}
            />
          </div>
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
          {['TRAINING_CUDA_OOM', 'TRAINING_MPS_OOM'].includes(run.error_code ?? '') && (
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

      {reviewing && preflight && reviewConfiguration && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div role="dialog" aria-modal="true" aria-labelledby="training-review-heading" className="w-full max-w-xl rounded-lg border border-gray-600 bg-gray-800 p-5">
            <h3 id="training-review-heading" className="text-lg font-semibold">Review local training</h3>
            <p className="mt-1 text-xs text-green-300">Configuration from immutable snapshot</p>
            <ul className="mt-3 space-y-1 text-sm">
              <li>Model: YOLO11 {taskLabel} — {label(String(reviewConfiguration.parameters.model_size))}</li>
              <li>Checkpoint: {String(reviewConfiguration.checkpoint.display_name ?? reviewConfiguration.checkpoint_reference_id)}</li>
              <li>Snapshot: {snapshot.snapshot_id}</li>
              <li>Annotation source: {label(snapshot.annotation_source)}</li>
              <li>Images: {snapshot.train_count} train / {snapshot.validation_count} validation</li>
              <li>Classes: {classCount ?? 'Verified frozen class map'}</li>
              <li>Image size / epochs / batch: {String(reviewConfiguration.parameters.image_size)} / {String(reviewConfiguration.parameters.epochs)} / {String(reviewConfiguration.parameters.batch_size)}</li>
              <li>Device / AMP: {String(reviewConfiguration.parameters.device)} / {String(reviewConfiguration.parameters.amp)}</li>
              <li>Workers / seed: {String(reviewConfiguration.parameters.workers)} / {String(reviewConfiguration.parameters.seed)}</li>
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
              <button type="button" className="btn-secondary" disabled={busy} onClick={() => setReviewing(false)}>Cancel</button>
              <button type="button" className="btn-primary" disabled={busy || startBlocked} onClick={() => { void start() }}>
                {preflight.inference_unload_required ? 'Unload model and start training' : 'Confirm and start training'}
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  )
}
