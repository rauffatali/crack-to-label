import { useEffect, useMemo, useState } from 'react'

import { api } from '../../api/client'
import { formatRelativeTime, formatTimestamp } from '../../lib/timePresentation'
import { TRAINER_RESYNC_EVENT } from '../../lib/trainerSync'
import type {
  TrainingSnapshotRecord,
  TrainingSnapshotVerifyResponse,
} from '../../types'
import LocalTrainingPanel from './LocalTrainingPanel'

type SnapshotAction = 'train' | 'resume' | 'pause' | 'none'
type ReusedTrainingPurpose = 'baseline' | 'experiment'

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

type SnapshotLibraryRecord = TrainingSnapshotRecord & {
  resumable: boolean
  resume_phase: string | null
  completed_candidates: number
  progress: number
  compatible_for_training: boolean
  primary_action: SnapshotAction
  stage_label: string
}

type SnapshotDetails = SnapshotLibraryRecord & {
  parameters: Record<string, unknown>
  class_map: Array<Record<string, unknown>>
  base_checkpoint_reference: Record<string, unknown>
  representation_summary: Record<string, unknown>
  split_policy: Record<string, unknown>
  execution_configuration: SnapshotExecutionConfiguration | null
  verification: {
    verified: boolean
    content_digest: string | null
    file_count: number
    total_bytes: number
    error: string | null
  } | null
}

const PURPOSE_LABELS: Record<ReusedTrainingPurpose, string> = {
  baseline: 'Baseline model',
  experiment: 'Experiment',
}

const ACTIVE_SNAPSHOT_STATES = new Set([
  'QUEUED', 'REVALIDATING', 'STAGING', 'COPYING_IMAGES',
  'WRITING_ANNOTATIONS', 'WRITING_MANIFESTS', 'VERIFYING',
  'PROMOTING', 'CANCELLING',
])

function resolveApiBase(): string {
  const injected = (globalThis as unknown as { window?: { ctl?: { apiBase?: unknown } } })?.window?.ctl?.apiBase
  if (typeof injected === 'string' && injected.trim()) return injected.trim()
  const envBase = (import.meta as unknown as { env?: { VITE_API_BASE?: unknown } })?.env?.VITE_API_BASE
  if (typeof envBase === 'string' && envBase.trim()) return envBase.trim()
  return '/api'
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${resolveApiBase()}${path}`, {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.method && init.method !== 'GET' ? { 'Content-Type': 'application/json' } : {}),
      ...(init?.headers ?? {}),
    },
  })
  if (!response.ok) {
    let message = `Snapshot request failed (${response.status}).`
    try {
      const payload = await response.json() as { detail?: string | { message?: string } }
      if (typeof payload.detail === 'string') message = payload.detail
      else if (payload.detail?.message) message = payload.detail.message
    } catch {
      // Keep the bounded fallback message.
    }
    throw new Error(message)
  }
  return await response.json() as T
}

function label(value: string): string {
  return value
    .split(/[-_]/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(' ')
}

function formatBytes(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return '—'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let amount = value
  let unit = 0
  while (amount >= 1024 && unit < units.length - 1) {
    amount /= 1024
    unit += 1
  }
  return `${amount.toFixed(unit < 2 ? 0 : 1)} ${units[unit]}`
}

function snapshotStatusClasses(snapshot: SnapshotLibraryRecord): string {
  if (snapshot.state === 'READY' && snapshot.compatible_for_training) {
    return 'border-emerald-700/60 bg-emerald-950/30 text-emerald-200'
  }
  if (ACTIVE_SNAPSHOT_STATES.has(snapshot.state)) {
    return 'border-blue-700/60 bg-blue-950/30 text-blue-200'
  }
  if (snapshot.resumable) {
    return 'border-amber-700/60 bg-amber-950/30 text-amber-200'
  }
  if (snapshot.state === 'CORRUPT' || snapshot.state === 'FAILED') {
    return 'border-red-700/60 bg-red-950/30 text-red-200'
  }
  return 'border-gray-600 bg-gray-800/70 text-gray-300'
}

function suggestedModelName(snapshot: SnapshotLibraryRecord): string {
  const family = snapshot.model_family_id === 'yolo11-segmentation'
    ? 'YOLO11 Segmentation'
    : label(snapshot.model_family_id)
  return `${family} · ${snapshot.train_count} train · ${new Date().toLocaleDateString()}`
}

function SnapshotProgress({ snapshot }: { snapshot: SnapshotLibraryRecord }) {
  if (snapshot.state === 'READY') return null
  const percent = Math.max(0, Math.min(100, Math.round(snapshot.progress * 100)))
  return (
    <div className="mt-3">
      <div className="flex items-center justify-between gap-3 text-xs text-gray-400">
        <span>{snapshot.completed_candidates} of {snapshot.candidate_count} images safely committed</span>
        <span className="shrink-0">{percent}%</span>
      </div>
      <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-gray-800">
        <div
          className="h-full rounded-full bg-blue-500 transition-[width] duration-300"
          style={{ width: `${percent}%` }}
        />
      </div>
    </div>
  )
}

function SnapshotCard({
  snapshot,
  selected,
  disabled,
  onOpen,
}: {
  snapshot: SnapshotLibraryRecord
  selected: boolean
  disabled: boolean
  onOpen: () => void
}) {
  return (
    <article className={[
      'min-w-0 rounded-xl border bg-gray-900/45 p-4 transition',
      selected ? 'border-blue-500 ring-1 ring-blue-500/40' : 'border-gray-700 hover:border-gray-600',
    ].join(' ')}>
      <div className="flex min-w-0 items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="break-words text-base font-semibold text-gray-100">
            {snapshot.model_family_id === 'yolo11-segmentation'
              ? 'YOLO11 Segmentation snapshot'
              : `${label(snapshot.model_family_id)} snapshot`}
          </h3>
          <p className="mt-1 text-xs text-gray-500" title={snapshot.updated_at}>
            Updated {formatRelativeTime(snapshot.updated_at)} · {formatTimestamp(snapshot.updated_at)}
          </p>
        </div>
        <span className={`shrink-0 rounded-full border px-2.5 py-1 text-xs ${snapshotStatusClasses(snapshot)}`}>
          {snapshot.stage_label}
        </span>
      </div>

      <dl className="mt-4 grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
        <div><dt className="text-xs text-gray-500">Images</dt><dd className="mt-0.5 font-medium text-gray-200">{snapshot.candidate_count}</dd></div>
        <div><dt className="text-xs text-gray-500">Train</dt><dd className="mt-0.5 font-medium text-gray-200">{snapshot.train_count}</dd></div>
        <div><dt className="text-xs text-gray-500">Validation</dt><dd className="mt-0.5 font-medium text-gray-200">{snapshot.validation_count}</dd></div>
        <div><dt className="text-xs text-gray-500">Integrity</dt><dd className="mt-0.5 font-medium text-gray-200">{label(snapshot.integrity_status)}</dd></div>
      </dl>

      <SnapshotProgress snapshot={snapshot} />

      {snapshot.failure_message && (
        <p className="mt-3 text-xs leading-5 text-amber-200/90">{snapshot.failure_message}</p>
      )}

      <button
        type="button"
        className="btn-secondary mt-4 min-h-11 w-full"
        disabled={disabled}
        onClick={onOpen}
      >
        View details →
      </button>
    </article>
  )
}

function ReusedTrainingRail() {
  const items = ['Name', 'Model', 'Configure', 'Prepare', 'Train']
  return (
    <div className="sticky top-0 z-30 -mx-3 mb-5 mt-4 border-y border-gray-700/80 bg-gray-900/95 px-3 py-3 shadow-xl backdrop-blur sm:-mx-5 sm:px-5">
      <div className="mx-auto max-w-[1280px]">
        <div className="mb-2 flex items-center justify-between gap-3 text-xs">
          <span className="font-semibold text-gray-100">Viewing step 5 of 5 · Train model</span>
          <span className="shrink-0 font-medium text-emerald-300">Snapshot reused · 100%</span>
        </div>
        <div className="h-1.5 overflow-hidden rounded-full bg-gray-800">
          <div className="h-full w-full rounded-full bg-emerald-500" />
        </div>
        <ol className="mt-2 flex gap-1 overflow-x-auto pb-1" aria-label="Training progress from reused snapshot">
          {items.map((item, index) => (
            <li key={item} className="min-w-[7.5rem] flex-1">
              <div className={[
                'flex min-h-9 w-full items-center gap-2 rounded-lg px-2.5 text-xs',
                index === 4 ? 'bg-blue-600 text-white' : 'bg-gray-800 text-gray-200',
              ].join(' ')}>
                <span className={[
                  'flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[10px] font-bold',
                  index === 4 ? 'bg-white/15' : 'bg-emerald-900/60 text-emerald-300',
                ].join(' ')}>{index === 4 ? '5' : '✓'}</span>
                <span className="truncate font-medium">{item}</span>
              </div>
            </li>
          ))}
        </ol>
      </div>
    </div>
  )
}

export default function SnapshotWorkspace({ onBack }: { onBack: () => void }) {
  const [snapshots, setSnapshots] = useState<SnapshotLibraryRecord[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [details, setDetails] = useState<SnapshotDetails | null>(null)
  const [view, setView] = useState<'library' | 'details' | 'training'>('library')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [modelName, setModelName] = useState('')
  const [purpose, setPurpose] = useState<ReusedTrainingPurpose>('experiment')

  const refreshLibrary = async (quiet = false) => {
    if (!quiet) setLoading(true)
    try {
      const response = await requestJson<{
        schema_version: number
        snapshots: SnapshotLibraryRecord[]
      }>('/trainer/snapshot-library')
      setSnapshots(response.snapshots)
      setError(null)
      if (selectedId && !response.snapshots.some((item) => item.snapshot_id === selectedId)) {
        setSelectedId(null)
        setDetails(null)
        setView('library')
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Snapshots could not be loaded.')
    } finally {
      if (!quiet) setLoading(false)
    }
  }

  const loadDetails = async (snapshotId: string): Promise<SnapshotDetails> => {
    const value = await requestJson<SnapshotDetails>(
      `/trainer/snapshot-library/${encodeURIComponent(snapshotId)}`,
    )
    setDetails(value)
    setSnapshots((current) => current.map((item) => (
      item.snapshot_id === value.snapshot_id ? { ...item, ...value } : item
    )))
    return value
  }

  useEffect(() => { void refreshLibrary() }, [])
  useEffect(() => {
    const onResync = () => {
      void refreshLibrary(true)
      if (selectedId) void loadDetails(selectedId).catch(() => undefined)
    }
    window.addEventListener(TRAINER_RESYNC_EVENT, onResync)
    return () => window.removeEventListener(TRAINER_RESYNC_EVENT, onResync)
  }, [selectedId])

  const hasActive = snapshots.some((snapshot) => ACTIVE_SNAPSHOT_STATES.has(snapshot.state))
  useEffect(() => {
    if (!hasActive || view === 'training') return
    let active = true
    const timer = window.setInterval(() => {
      void requestJson<{ schema_version: number; snapshots: SnapshotLibraryRecord[] }>('/trainer/snapshot-library')
        .then((response) => {
          if (!active) return
          setSnapshots(response.snapshots)
          if (selectedId) {
            const selected = response.snapshots.find((item) => item.snapshot_id === selectedId)
            if (selected) setDetails((current) => current ? { ...current, ...selected } : current)
          }
        })
        .catch(() => undefined)
    }, 1200)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [hasActive, selectedId, view])

  const selected = useMemo(
    () => snapshots.find((snapshot) => snapshot.snapshot_id === selectedId) ?? null,
    [selectedId, snapshots],
  )

  const openDetails = async (snapshotId: string) => {
    setSelectedId(snapshotId)
    setView('details')
    setBusy(true)
    setError(null)
    try {
      await loadDetails(snapshotId)
    } catch (caught) {
      setDetails(null)
      setError(caught instanceof Error ? caught.message : 'Snapshot details could not be loaded.')
    } finally {
      setBusy(false)
    }
  }

  const runLifecycleAction = async (action: 'pause' | 'resume') => {
    if (!selected) return
    setBusy(true)
    setError(null)
    try {
      await requestJson<SnapshotLibraryRecord>(
        `/trainer/snapshot-library/${encodeURIComponent(selected.snapshot_id)}/${action}`,
        { method: 'POST', body: '{}' },
      )
      await refreshLibrary(true)
      await loadDetails(selected.snapshot_id)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : `Snapshot ${action} failed.`)
    } finally {
      setBusy(false)
    }
  }

  const useForTraining = async () => {
    if (!selected) return
    setBusy(true)
    setError(null)
    try {
      const value = await loadDetails(selected.snapshot_id)
      if (!value.compatible_for_training || !value.execution_configuration || !value.verification?.verified) {
        throw new Error('This snapshot is no longer verified and compatible for training.')
      }
      setModelName(suggestedModelName(value))
      setPurpose('experiment')
      setView('training')
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Snapshot could not be opened for training.')
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    if (view !== 'training') return
    const originalCreateTrainingRun = api.createTrainingRun
    api.createTrainingRun = ((payload: Parameters<typeof originalCreateTrainingRun>[0]) => (
      originalCreateTrainingRun({ ...payload, display_name: modelName.trim() || undefined })
    )) as typeof api.createTrainingRun
    return () => { api.createTrainingRun = originalCreateTrainingRun }
  }, [modelName, view])

  if (view === 'training' && details?.execution_configuration && details.verification?.verified) {
    const verification: TrainingSnapshotVerifyResponse = {
      snapshot_id: details.snapshot_id,
      verified: true,
      integrity_status: details.integrity_status,
      content_digest: details.verification.content_digest,
      file_count: details.verification.file_count,
      total_bytes: details.verification.total_bytes,
      error: null,
      can_start_training: false,
    }
    const modelNameValid = modelName.trim().length >= 3

    return (
      <div className="min-w-0 bg-gray-900 px-3 py-4 text-gray-200 sm:px-5 sm:py-6">
        <main className="mx-auto max-w-[1280px] pb-10">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <button type="button" className="btn-secondary min-h-11 px-4" onClick={() => setView('details')}>← Snapshot details</button>
            <button type="button" className="btn-ghost min-h-11 px-3 text-sm" onClick={onBack}>Back to models</button>
          </div>

          <ReusedTrainingRail />

          <div className="rounded-xl border border-emerald-800/60 bg-emerald-950/20 p-4">
            <h2 className="font-semibold text-emerald-100">Using an existing training snapshot</h2>
            <p className="mt-1 text-sm leading-6 text-emerald-100/80">
              Training data was prepared previously. No split, scan, conversion, or snapshot creation will run again.
            </p>
          </div>

          <section className="mt-4 rounded-xl border border-gray-700 bg-gray-800/60 p-4 sm:p-5">
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(14rem,22rem)]">
              <label className="min-w-0">
                <span className="text-sm font-medium text-gray-200">Model display name</span>
                <input
                  className="input mt-2 min-h-11 w-full"
                  maxLength={120}
                  value={modelName}
                  onChange={(event) => setModelName(event.target.value)}
                />
                <span className={`mt-1.5 block text-xs ${modelNameValid ? 'text-gray-500' : 'text-amber-300'}`}>{modelNameValid ? 'This names the new run; the snapshot itself is not changed.' : 'Enter at least 3 characters before starting training.'}</span>
              </label>
              <label>
                <span className="text-sm font-medium text-gray-200">Training purpose</span>
                <select
                  className="input mt-2 min-h-11 w-full"
                  value={purpose}
                  onChange={(event) => setPurpose(event.target.value as ReusedTrainingPurpose)}
                >
                  {(Object.keys(PURPOSE_LABELS) as ReusedTrainingPurpose[]).map((value) => (
                    <option key={value} value={value}>{PURPOSE_LABELS[value]}</option>
                  ))}
                </select>
                <span className="mt-1.5 block text-xs text-gray-500">Human Loop V1 is intentionally unavailable here; V1 must come from its frozen Human Loop handoff.</span>
              </label>
            </div>
            <dl className="mt-4 grid grid-cols-2 gap-3 border-t border-gray-700 pt-4 text-sm sm:grid-cols-4">
              <div><dt className="text-xs text-gray-500">Images</dt><dd className="mt-0.5 text-gray-200">{details.candidate_count}</dd></div>
              <div><dt className="text-xs text-gray-500">Train / validation</dt><dd className="mt-0.5 text-gray-200">{details.train_count} / {details.validation_count}</dd></div>
              <div><dt className="text-xs text-gray-500">Model</dt><dd className="mt-0.5 text-gray-200">{label(details.model_family_id)}</dd></div>
              <div><dt className="text-xs text-gray-500">Image size</dt><dd className="mt-0.5 text-gray-200">{String(details.execution_configuration.parameters.image_size ?? '—')}</dd></div>
            </dl>
          </section>

          <div className="mt-4">
            <LocalTrainingPanel
              snapshot={details}
              verification={verification}
              parameters={details.execution_configuration.parameters}
              checkpointReferenceId={details.execution_configuration.checkpoint_reference_id}
              classCount={details.class_map.length || null}
              externalStartBlocked={!modelNameValid}
              externalStartBlockMessage="Enter a model display name with at least 3 characters before starting training."
            />
          </div>
        </main>
      </div>
    )
  }

  return (
    <div className="min-w-0 bg-gray-900 px-3 py-4 text-gray-200 sm:px-5 sm:py-6">
      <main className="mx-auto max-w-[1280px] pb-10">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div className="min-w-0">
            <button type="button" className="btn-ghost min-h-10 px-2 text-sm text-gray-400" onClick={onBack}>← Back to Trainer</button>
            <h1 className="mt-3 text-2xl font-semibold text-gray-100 sm:text-3xl">Training snapshots</h1>
            <p className="mt-1 max-w-3xl text-sm leading-6 text-gray-400">
              Resume prepared data after an interruption, or train a new model directly from a verified snapshot without preparing the dataset again.
            </p>
          </div>
          <button type="button" className="btn-secondary min-h-11 shrink-0 px-4" disabled={loading || busy} onClick={() => { void refreshLibrary() }}>Refresh</button>
        </div>

        {error && (
          <div className="mt-4 rounded-xl border border-red-800/60 bg-red-950/20 p-3 text-sm text-red-200" role="alert">
            {error}
          </div>
        )}
        {loading && snapshots.length === 0 && <p className="mt-6 text-sm text-gray-400" role="status">Loading training snapshots…</p>}

        {!loading && snapshots.length === 0 && (
          <div className="mt-5 rounded-xl border border-dashed border-gray-700 p-6 text-center sm:p-8">
            <h2 className="font-medium text-gray-200">No training snapshots yet</h2>
            <p className="mt-1 text-sm text-gray-500">Create one through the normal Trainer preparation flow first.</p>
            <button type="button" className="btn-primary mt-4 min-h-11" onClick={onBack}>Start new training</button>
          </div>
        )}

        <div className="mt-5 grid min-w-0 grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.1fr)_minmax(22rem,0.9fr)]">
          <section className="min-w-0">
            <div className="grid grid-cols-1 gap-3 2xl:grid-cols-2">
              {snapshots.map((snapshot) => (
                <SnapshotCard
                  key={snapshot.snapshot_id}
                  snapshot={snapshot}
                  selected={selectedId === snapshot.snapshot_id}
                  disabled={busy}
                  onOpen={() => { void openDetails(snapshot.snapshot_id) }}
                />
              ))}
            </div>
          </section>

          <aside className="min-w-0 xl:sticky xl:top-4 xl:self-start">
            <div className="rounded-xl border border-gray-700 bg-gray-800/60 p-4 sm:p-5">
              {!selected && (
                <p className="text-sm leading-6 text-gray-400">Select a snapshot to see its preparation, integrity, model, and training details.</p>
              )}
              {selected && !details && busy && <p className="text-sm text-gray-400" role="status">Loading snapshot details…</p>}
              {selected && details && (
                <>
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0">
                      <p className="text-xs font-semibold uppercase tracking-[0.16em] text-blue-300">Snapshot details</p>
                      <h2 className="mt-1 break-words text-lg font-semibold text-gray-100">{details.stage_label}</h2>
                    </div>
                    <span className={`rounded-full border px-2.5 py-1 text-xs ${snapshotStatusClasses(details)}`}>{label(details.state)}</span>
                  </div>

                  <dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
                    <div><dt className="text-xs text-gray-500">Images</dt><dd className="mt-0.5 text-gray-200">{details.candidate_count}</dd></div>
                    <div><dt className="text-xs text-gray-500">Train / validation</dt><dd className="mt-0.5 text-gray-200">{details.train_count} / {details.validation_count}</dd></div>
                    <div><dt className="text-xs text-gray-500">Model</dt><dd className="mt-0.5 break-words text-gray-200">{label(details.model_family_id)}</dd></div>
                    <div><dt className="text-xs text-gray-500">Prepared size</dt><dd className="mt-0.5 text-gray-200">{formatBytes(details.materialized_bytes || details.estimated_bytes)}</dd></div>
                    <div><dt className="text-xs text-gray-500">Created</dt><dd className="mt-0.5 text-gray-200">{formatTimestamp(details.created_at)}</dd></div>
                    <div><dt className="text-xs text-gray-500">Integrity</dt><dd className="mt-0.5 text-gray-200">{details.verification?.verified ? 'Verified' : label(details.integrity_status)}</dd></div>
                  </dl>

                  <SnapshotProgress snapshot={details} />

                  {details.failure_message && (
                    <div className="mt-4 rounded-lg border border-amber-800/60 bg-amber-950/20 p-3 text-xs leading-5 text-amber-100">
                      {details.failure_message}
                    </div>
                  )}

                  <div className="mt-5 flex flex-col gap-2 sm:flex-row xl:flex-col 2xl:flex-row">
                    {details.primary_action === 'train' && (
                      <button type="button" className="btn-primary min-h-11 flex-1" disabled={busy} onClick={() => { void useForTraining() }}>Train from this snapshot</button>
                    )}
                    {details.primary_action === 'resume' && (
                      <button type="button" className="btn-primary min-h-11 flex-1" disabled={busy} onClick={() => { void runLifecycleAction('resume') }}>Continue preparation</button>
                    )}
                    {details.primary_action === 'pause' && (
                      <button type="button" className="btn-secondary min-h-11 flex-1" disabled={busy} onClick={() => { void runLifecycleAction('pause') }}>Pause preparation</button>
                    )}
                    <button type="button" className="btn-secondary min-h-11 flex-1" disabled={busy} onClick={() => { void openDetails(details.snapshot_id) }}>Refresh details</button>
                  </div>

                  <details className="mt-5 border-t border-gray-700 pt-4">
                    <summary className="cursor-pointer text-sm font-medium text-gray-300">Technical details</summary>
                    <dl className="mt-3 space-y-2 text-xs">
                      <div><dt className="text-gray-500">Snapshot ID</dt><dd className="mt-0.5 break-all text-gray-400">{details.snapshot_id}</dd></div>
                      <div><dt className="text-gray-500">Specification</dt><dd className="mt-0.5 break-all text-gray-400">{details.specification_id}</dd></div>
                      <div><dt className="text-gray-500">Resume phase</dt><dd className="mt-0.5 text-gray-400">{details.resume_phase ? label(details.resume_phase) : 'Not applicable'}</dd></div>
                    </dl>
                  </details>
                </>
              )}
            </div>
          </aside>
        </div>
      </main>
    </div>
  )
}
