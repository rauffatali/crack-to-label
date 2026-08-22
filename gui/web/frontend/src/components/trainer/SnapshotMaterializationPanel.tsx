import { useEffect, useState } from 'react'

import type {
  TrainingSnapshotPlanResponse,
  TrainingSnapshotRecord,
  TrainingSnapshotVerifyResponse,
} from '../../types'

const ACTIVE_STATES = new Set([
  'QUEUED',
  'REVALIDATING',
  'STAGING',
  'COPYING_IMAGES',
  'WRITING_ANNOTATIONS',
  'WRITING_MANIFESTS',
  'VERIFYING',
  'PROMOTING',
  'CANCELLING',
])

const SNAPSHOT_STAGES = [
  { key: 'REVALIDATING', label: 'Check data' },
  { key: 'STAGING', label: 'Prepare' },
  { key: 'COPYING_IMAGES', label: 'Copy data' },
  { key: 'WRITING_MANIFESTS', label: 'Write metadata' },
  { key: 'VERIFYING', label: 'Verify' },
  { key: 'PROMOTING', label: 'Finalize' },
] as const

function displayIdentifier(value: string): string {
  return value
    .split(/[-_]/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(' ')
}

function formatBytes(value: number): string {
  if (!Number.isFinite(value) || value < 0) return 'Unavailable'
  if (value < 1024) return `${value} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let amount = value / 1024
  let unit = units[0]
  for (let index = 1; index < units.length && amount >= 1024; index += 1) {
    amount /= 1024
    unit = units[index]
  }
  return `${amount >= 10 ? amount.toFixed(1) : amount.toFixed(2)} ${unit}`
}

function formatDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return 'Calculating…'
  const rounded = Math.round(seconds)
  if (rounded < 60) return `${rounded}s`
  const minutes = Math.floor(rounded / 60)
  const remainder = rounded % 60
  return `${minutes}m ${remainder}s`
}

function formatClockTime(value: string | null): string {
  if (!value) return '—'
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return '—'
  return parsed.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

function normalizedStage(state: string): string {
  if (state === 'WRITING_ANNOTATIONS') return 'COPYING_IMAGES'
  return state
}

function stageIndex(state: string): number {
  const normalized = normalizedStage(state)
  return SNAPSHOT_STAGES.findIndex((stage) => stage.key === normalized)
}

function stageDescription(state: string): string {
  switch (normalizedStage(state)) {
    case 'REVALIDATING': return 'Checking that the selected data still matches the finalized plan.'
    case 'STAGING': return 'Preparing protected storage for this training snapshot.'
    case 'COPYING_IMAGES': return 'Copying training data and writing its annotations.'
    case 'WRITING_MANIFESTS': return 'Data copy is complete. Writing metadata and recomputing integrity information.'
    case 'VERIFYING': return 'Checking the completed snapshot file by file before it can be used.'
    case 'PROMOTING': return 'Finalizing the verified snapshot and making it available to Trainer.'
    case 'CANCELLING': return 'Stopping snapshot creation safely.'
    default: return 'Preparing the training snapshot.'
  }
}

export default function SnapshotMaterializationPanel({
  plan,
  finalizedDigest,
  finalizedStaleReason,
  snapshot,
  verification,
  busy,
  error,
  onCreate,
  onCancel,
  onRetry,
  onVerify,
}: {
  plan: TrainingSnapshotPlanResponse | null
  finalizedDigest: string | null
  finalizedStaleReason: string | null
  snapshot: TrainingSnapshotRecord | null
  verification: TrainingSnapshotVerifyResponse | null
  busy: boolean
  error: string | null
  onCreate: () => void
  onCancel: () => void
  onRetry: () => void
  onVerify: () => void
}) {
  const [confirming, setConfirming] = useState(false)
  const [localStartedAt, setLocalStartedAt] = useState<string | null>(null)
  const [, setClockTick] = useState(0)

  const eligible = Boolean(
    plan?.ready_for_materialization
    && finalizedDigest
    && !finalizedStaleReason
    && plan.specification.integrity.specification_digest === finalizedDigest,
  )

  const snapshotMatchesCurrentSpecification = Boolean(
    snapshot
    && eligible
    && plan
    && snapshot.specification_id === plan.specification.specification_id,
  )
  const currentSnapshot = snapshotMatchesCurrentSpecification ? snapshot : null

  const active = currentSnapshot ? ACTIVE_STATES.has(currentSnapshot.state) : false
  const ready = currentSnapshot?.state === 'READY'
  const retryable = currentSnapshot
    ? ['FAILED', 'CANCELLED', 'INTERRUPTED'].includes(currentSnapshot.state)
    : false
  const storage = plan?.specification.estimated_storage
  const copyProgressPercent = currentSnapshot && currentSnapshot.total_bytes > 0
    ? Math.min(100, Math.round((currentSnapshot.completed_bytes / currentSnapshot.total_bytes) * 100))
    : currentSnapshot && currentSnapshot.total_files > 0
      ? Math.min(100, Math.round((currentSnapshot.completed_files / currentSnapshot.total_files) * 100))
      : 0

  const currentStageIndex = currentSnapshot ? stageIndex(currentSnapshot.state) : -1
  const copyStageActive = currentSnapshot
    ? ['COPYING_IMAGES', 'WRITING_ANNOTATIONS'].includes(currentSnapshot.state)
    : false
  const stageStartedAt = currentSnapshot?.updated_at ?? null
  const stageElapsedSeconds = stageStartedAt
    ? Math.max(0, (Date.now() - Date.parse(stageStartedAt)) / 1000)
    : null

  useEffect(() => {
    if (busy && !currentSnapshot && !localStartedAt) setLocalStartedAt(new Date().toISOString())
    if (!busy && currentSnapshot) setLocalStartedAt(null)
  }, [busy, currentSnapshot, localStartedAt])

  useEffect(() => {
    if (!(busy || active)) return
    const timer = window.setInterval(() => setClockTick((value) => value + 1), 1000)
    return () => window.clearInterval(timer)
  }, [busy, active])

  useEffect(() => {
    if (!currentSnapshot || !plan || !eligible || typeof window === 'undefined') return
    const specificationId = plan.specification.specification_id
    const specificationDigest = plan.specification.integrity.specification_digest

    window.dispatchEvent(new CustomEvent('trainer-workflow', {
      detail: {
        type: 'specification-finalized',
        specificationId,
        specificationDigest,
      },
    }))
    window.dispatchEvent(new CustomEvent('trainer-workflow', {
      detail: {
        type: 'snapshot-state',
        snapshotId: currentSnapshot.snapshot_id,
        specificationId,
        state: currentSnapshot.state,
      },
    }))
  }, [
    currentSnapshot?.snapshot_id,
    currentSnapshot?.state,
    eligible,
    plan?.specification.specification_id,
    plan?.specification.integrity.specification_digest,
  ])

  const showCurrentWorkflow = eligible || Boolean(currentSnapshot)
  if (!showCurrentWorkflow) return null

  const liveStartedAt = currentSnapshot?.started_at ?? localStartedAt
  const liveElapsedSeconds = currentSnapshot
    ? Math.max(currentSnapshot.elapsed_seconds, liveStartedAt ? (Date.now() - Date.parse(liveStartedAt)) / 1000 : 0)
    : liveStartedAt
      ? Math.max(0, (Date.now() - Date.parse(liveStartedAt)) / 1000)
      : null

  return (
    <div className="space-y-4">
      <style>{`
        @keyframes trainerSnapshotSweep {
          0% { transform: translateX(-120%); }
          50% { transform: translateX(170%); }
          100% { transform: translateX(170%); }
        }
      `}</style>
      <section className={`panel p-4 ${active ? 'trainer-snapshot-active' : ''}`} aria-labelledby="training-snapshot-heading">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-[0.16em] text-emerald-300">Required preparation</div>
            <h2 id="training-snapshot-heading" className="mt-1 text-lg font-semibold text-gray-100">Training snapshot</h2>
            <p className="mt-1 text-sm text-gray-400">
              Freezes the exact data used for this training so the model can be reproduced later.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <span className="rounded-full border border-blue-700/60 bg-blue-950/25 px-2.5 py-1 text-xs text-blue-200">Required</span>
            {currentSnapshot && (
              <span className="rounded-full border border-gray-600 px-2.5 py-1 text-xs text-gray-200" aria-live="polite">
                {displayIdentifier(currentSnapshot.state)}
              </span>
            )}
          </div>
        </div>

        {error && <p className="mt-3 text-sm text-red-300" role="alert">{error}</p>}

        {!currentSnapshot && eligible && plan && storage && (
          <>
            <div className="mt-4 rounded-md border border-emerald-800/60 bg-emerald-950/15 p-3 text-sm text-emerald-100">
              <p className="font-medium">Ready to create training snapshot</p>
              <p className="mt-1 text-xs text-gray-300">
                This keeps the current train/validation split and annotations fixed for this model.
              </p>
            </div>
            <dl className="mt-4 grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
              {[
                ['Images', plan.specification.included_candidate_ids.length.toLocaleString()],
                ['Training', plan.split_summary.training_images.toLocaleString()],
                ['Validation', plan.split_summary.validation_images.toLocaleString()],
                ['Estimated copy', formatBytes(storage.expected_copied_image_bytes)],
                ['Required free space', formatBytes(storage.recommended_free_bytes)],
                ['Available space', formatBytes(storage.available_free_bytes)],
                ['Annotation source', displayIdentifier(plan.specification.annotation_source)],
                ['Saved in', 'App-managed training storage'],
              ].map(([itemLabel, value]) => (
                <div key={itemLabel} className="rounded-md bg-gray-900/35 px-3 py-2">
                  <dt className="text-xs text-gray-500">{itemLabel}</dt>
                  <dd className="mt-0.5 text-sm font-medium text-gray-100">{value}</dd>
                </div>
              ))}
            </dl>
            <button type="button" className="btn-primary mt-4" disabled={busy} onClick={() => setConfirming(true)}>
              Create training snapshot
            </button>
          </>
        )}

        {!currentSnapshot && busy && (
          <div className="mt-4 rounded-md border border-blue-800/60 bg-blue-950/20 p-3 text-sm text-blue-100" role="status" aria-live="polite">
            <p className="font-medium">Creating training snapshot…</p>
            <p className="mt-1 text-xs text-gray-300">The backend is preparing the files. This can take several minutes on a CPU-only computer.</p>
            {liveStartedAt && <p className="mt-2 text-xs text-blue-200">Started at {formatClockTime(liveStartedAt)} · {formatDuration(liveElapsedSeconds)} elapsed</p>}
          </div>
        )}

        {currentSnapshot && active && (
          <div className="mt-4" role="status" aria-live="polite">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="text-base font-semibold text-gray-100">Creating training snapshot</h3>
                <p className="mt-1 text-sm font-medium text-blue-200">
                  {currentStageIndex >= 0 ? `Stage ${currentStageIndex + 1} of ${SNAPSHOT_STAGES.length} · ${SNAPSHOT_STAGES[currentStageIndex].label}` : displayIdentifier(currentSnapshot.current_stage)}
                </p>
                <p className="mt-1 text-xs leading-5 text-gray-400">{stageDescription(currentSnapshot.state)}</p>
              </div>
              <div className="text-right text-xs text-gray-400">
                <div>Started at {formatClockTime(currentSnapshot.started_at)}</div>
                <div className="mt-1">{formatDuration(liveElapsedSeconds)} total</div>
                {!copyStageActive && currentSnapshot.state !== 'QUEUED' && (
                  <div className="mt-1 text-blue-200">Current stage: {formatDuration(stageElapsedSeconds)}</div>
                )}
              </div>
            </div>

            <ol className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6" aria-label="Snapshot preparation stages">
              {SNAPSHOT_STAGES.map((stage, index) => {
                const completed = currentStageIndex > index
                const current = currentStageIndex === index
                return (
                  <li key={stage.key} className={[
                    'rounded-lg border px-2.5 py-2 text-xs transition',
                    completed ? 'border-emerald-800/60 bg-emerald-950/20 text-emerald-200' : current ? 'border-blue-600/70 bg-blue-950/30 text-blue-100' : 'border-gray-700 bg-gray-900/30 text-gray-500',
                  ].join(' ')}>
                    <div className="flex items-center gap-2">
                      <span className={[
                        'flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[10px] font-bold',
                        completed ? 'bg-emerald-900/70 text-emerald-200' : current ? 'animate-pulse bg-blue-600 text-white' : 'bg-gray-800 text-gray-500',
                      ].join(' ')}>{completed ? '✓' : index + 1}</span>
                      <span className="font-medium">{stage.label}</span>
                    </div>
                  </li>
                )
              })}
            </ol>

            <div className="relative mt-4 h-2 overflow-hidden rounded-full bg-gray-700" role="progressbar" aria-label={copyStageActive ? 'Current data copy progress' : 'Current snapshot stage is active'} aria-valuemin={0} aria-valuemax={100} aria-valuenow={copyStageActive ? copyProgressPercent : undefined}>
              {copyStageActive ? (
                <div className="h-full bg-blue-500 transition-[width]" style={{ width: `${copyProgressPercent}%` }} />
              ) : (
                <>
                  <div className="h-full bg-blue-950/80" />
                  <div className="absolute inset-y-0 left-0 w-1/3 rounded-full bg-blue-400" style={{ animation: 'trainerSnapshotSweep 1.4s ease-in-out infinite' }} />
                </>
              )}
            </div>
            <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-gray-400">
                {copyStageActive ? `${copyProgressPercent}% of data copied` : 'Working on this stage…'}
              </span>
              {currentStageIndex >= 0 && <span className="text-blue-200">Overall stage {currentStageIndex + 1} / {SNAPSHOT_STAGES.length}</span>}
            </div>

            <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
              <div><dt className="text-xs text-gray-500">Data files</dt><dd>{currentSnapshot.completed_files.toLocaleString()} / {currentSnapshot.total_files.toLocaleString()}</dd></div>
              <div><dt className="text-xs text-gray-500">Copied data</dt><dd>{formatBytes(currentSnapshot.completed_bytes)} / {formatBytes(currentSnapshot.total_bytes)}</dd></div>
              <div><dt className="text-xs text-gray-500">Current item</dt><dd>{currentSnapshot.current_candidate_display_name ?? (currentSnapshot.current_split ? displayIdentifier(currentSnapshot.current_split) : 'Stage-level work')}</dd></div>
              <div><dt className="text-xs text-gray-500">Estimated remaining</dt><dd>{copyStageActive ? formatDuration(currentSnapshot.estimated_remaining_seconds) : 'Not estimated for this stage'}</dd></div>
            </dl>
            {currentSnapshot.cancellable && (
              <button type="button" className="btn-secondary mt-4" disabled={busy || currentSnapshot.state === 'CANCELLING'} onClick={onCancel}>
                {currentSnapshot.state === 'CANCELLING' ? 'Cancelling…' : 'Cancel'}
              </button>
            )}
          </div>
        )}

        {currentSnapshot && ready && (
          <div className="mt-4 rounded-md border border-green-700/60 bg-green-900/20 p-3">
            <h3 className="font-semibold text-green-100">Training snapshot ready</h3>
            <p className="mt-1 text-xs text-green-200">The exact training data is fixed and ready to use.</p>
            <p className="mt-1 text-xs text-green-200/80">Prepared in {formatDuration(currentSnapshot.elapsed_seconds)} · completed at {formatClockTime(currentSnapshot.completed_at)}</p>
            <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
              <div><dt className="text-xs text-green-300/70">Images</dt><dd>{currentSnapshot.candidate_count.toLocaleString()}</dd></div>
              <div><dt className="text-xs text-green-300/70">Training</dt><dd>{currentSnapshot.train_count.toLocaleString()}</dd></div>
              <div><dt className="text-xs text-green-300/70">Validation</dt><dd>{currentSnapshot.validation_count.toLocaleString()}</dd></div>
              <div><dt className="text-xs text-green-300/70">Size</dt><dd>{formatBytes(currentSnapshot.materialized_bytes)}</dd></div>
            </dl>
            <details className="mt-3 text-xs">
              <summary className="cursor-pointer font-medium text-green-100">Technical details</summary>
              <dl className="mt-2 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1">
                <dt>Snapshot ID</dt><dd className="break-all">{currentSnapshot.snapshot_id}</dd>
                <dt>Specification</dt><dd className="break-all">{currentSnapshot.specification_id}</dd>
                <dt>Model</dt><dd>{currentSnapshot.model_family_id}</dd>
                <dt>Adapter</dt><dd>{currentSnapshot.training_adapter_id}</dd>
                <dt>Integrity</dt><dd>{displayIdentifier(currentSnapshot.integrity_status)}</dd>
                <dt>Content digest</dt><dd className="break-all">{currentSnapshot.content_digest ?? 'Unavailable'}</dd>
                <dt>Started</dt><dd>{currentSnapshot.started_at}</dd>
                <dt>Completed</dt><dd>{currentSnapshot.completed_at ?? 'Unavailable'}</dd>
              </dl>
            </details>
            <div className="mt-3 flex flex-wrap items-center gap-3">
              <button type="button" className="btn-secondary" disabled={busy} onClick={onVerify}>Check again</button>
              <span className="text-xs text-gray-400"><strong className="text-gray-300">Optional:</strong> use this only if you want an extra integrity check.</span>
            </div>
            {verification && (
              <p className={`mt-2 text-xs ${verification.verified ? 'text-green-200' : 'text-red-300'}`}>
                {verification.verified
                  ? `Integrity verified: ${verification.file_count} files, ${formatBytes(verification.total_bytes)}.`
                  : verification.error ?? 'Integrity verification failed.'}
              </p>
            )}
          </div>
        )}

        {currentSnapshot && !active && !ready && (
          <div className="mt-4 rounded-md border border-amber-700/60 bg-amber-950/20 p-3" role="alert">
            <h3 className="font-semibold text-amber-100">Snapshot {displayIdentifier(currentSnapshot.state)}</h3>
            <p className="mt-1 text-sm text-amber-100">{currentSnapshot.failure_message ?? 'The training snapshot is not ready.'}</p>
            {retryable && <button type="button" className="btn-secondary mt-3" disabled={busy} onClick={onRetry}>Retry snapshot creation</button>}
          </div>
        )}

        {confirming && plan && storage && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" role="presentation" onMouseDown={(event) => { if (event.currentTarget === event.target) setConfirming(false) }}>
            <div role="dialog" aria-modal="true" aria-labelledby="snapshot-confirm-heading" className="w-full max-w-lg rounded-lg border border-gray-600 bg-gray-800 p-5 shadow-2xl">
              <h3 id="snapshot-confirm-heading" className="text-lg font-semibold text-gray-100">Create training snapshot?</h3>
              <p className="mt-2 text-sm text-gray-300">
                This saves a fixed copy of {plan.specification.included_candidate_ids.length.toLocaleString()} selected images for this training.
              </p>
              <ul className="mt-3 space-y-1 text-sm text-gray-300">
                <li>{plan.split_summary.training_images.toLocaleString()} training images</li>
                <li>{plan.split_summary.validation_images.toLocaleString()} validation images</li>
                <li>About {formatBytes(storage.expected_copied_image_bytes)} of copied image data</li>
                <li>No training starts yet.</li>
              </ul>
              <div className="mt-5 flex justify-end gap-2">
                <button type="button" className="btn-secondary" onClick={() => setConfirming(false)}>Back</button>
                <button type="button" className="btn-primary" disabled={busy} onClick={() => { setConfirming(false); onCreate() }}>Create snapshot</button>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  )
}
