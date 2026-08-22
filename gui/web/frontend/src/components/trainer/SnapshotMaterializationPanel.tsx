import { useState } from 'react'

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

function PreviousSnapshotSummary({ snapshot }: { snapshot: TrainingSnapshotRecord }) {
  return (
    <section
      className="panel border-amber-800/50 bg-amber-950/10 p-4"
      aria-labelledby="previous-snapshot-heading"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-[0.16em] text-amber-300">
            Historical artifact
          </div>
          <h2 id="previous-snapshot-heading" className="mt-1 text-base font-semibold text-gray-100">
            Previous snapshot
          </h2>
          <p className="mt-1 max-w-3xl text-sm leading-6 text-gray-400">
            This immutable snapshot belongs to an earlier training configuration. It remains preserved,
            but it is not the snapshot for the draft you are currently editing.
          </p>
        </div>
        <span className="rounded-full border border-amber-700/60 bg-amber-950/20 px-2.5 py-1 text-xs text-amber-200">
          {displayIdentifier(snapshot.state)}
        </span>
      </div>

      <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
        <div>
          <dt className="text-xs text-gray-500">Snapshot ID</dt>
          <dd className="mt-0.5 break-all text-gray-300">{snapshot.snapshot_id}</dd>
        </div>
        <div>
          <dt className="text-xs text-gray-500">Images</dt>
          <dd className="mt-0.5 text-gray-300">{snapshot.candidate_count.toLocaleString()}</dd>
        </div>
        <div>
          <dt className="text-xs text-gray-500">Training</dt>
          <dd className="mt-0.5 text-gray-300">{snapshot.train_count.toLocaleString()}</dd>
        </div>
        <div>
          <dt className="text-xs text-gray-500">Validation</dt>
          <dd className="mt-0.5 text-gray-300">{snapshot.validation_count.toLocaleString()}</dd>
        </div>
      </dl>

      <details className="mt-3 text-xs text-gray-400">
        <summary className="cursor-pointer font-medium text-amber-200">View previous snapshot details</summary>
        <dl className="mt-2 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1">
          <dt>Specification</dt><dd className="break-all">{snapshot.specification_id}</dd>
          <dt>Model</dt><dd>{snapshot.model_family_id}</dd>
          <dt>Adapter</dt><dd>{snapshot.training_adapter_id}</dd>
          <dt>Size</dt><dd>{formatBytes(snapshot.materialized_bytes)}</dd>
          <dt>Integrity</dt><dd>{displayIdentifier(snapshot.integrity_status)}</dd>
          <dt>Completed</dt><dd>{snapshot.completed_at ?? 'Unavailable'}</dd>
        </dl>
      </details>
    </section>
  )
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

  const eligible = Boolean(
    plan?.ready_for_materialization
    && finalizedDigest
    && !finalizedStaleReason
    && plan.specification.integrity.specification_digest === finalizedDigest,
  )

  // A snapshot is considered part of the *current* workflow only when the
  // current split/specification is itself eligible and the immutable snapshot
  // was created from that exact specification. Otherwise it remains available
  // as historical context without competing visually with the current draft.
  const snapshotMatchesCurrentSpecification = Boolean(
    snapshot
    && eligible
    && plan
    && snapshot.specification_id === plan.specification.specification_id,
  )
  const currentSnapshot = snapshotMatchesCurrentSpecification ? snapshot : null
  const previousSnapshot = snapshot && !snapshotMatchesCurrentSpecification ? snapshot : null

  const active = currentSnapshot ? ACTIVE_STATES.has(currentSnapshot.state) : false
  const ready = currentSnapshot?.state === 'READY'
  const retryable = currentSnapshot
    ? ['FAILED', 'CANCELLED', 'INTERRUPTED'].includes(currentSnapshot.state)
    : false
  const storage = plan?.specification.estimated_storage
  const progressPercent = currentSnapshot && currentSnapshot.total_bytes > 0
    ? Math.min(100, Math.round((currentSnapshot.completed_bytes / currentSnapshot.total_bytes) * 100))
    : currentSnapshot && currentSnapshot.total_files > 0
      ? Math.min(100, Math.round((currentSnapshot.completed_files / currentSnapshot.total_files) * 100))
      : 0

  // Progressive disclosure: before the current split/specification is ready,
  // do not show the active Immutable Snapshot workflow. A preserved older
  // snapshot may still be shown separately as historical context.
  const showCurrentWorkflow = eligible || Boolean(currentSnapshot)
  if (!showCurrentWorkflow && !previousSnapshot) return null

  return (
    <div className="space-y-4">
      {previousSnapshot && <PreviousSnapshotSummary snapshot={previousSnapshot} />}

      {showCurrentWorkflow && (
        <section className="panel p-4" aria-labelledby="immutable-snapshot-heading">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 id="immutable-snapshot-heading" className="text-lg font-semibold text-gray-100">
                Immutable snapshot
              </h2>
              <p className="mt-1 text-sm text-gray-400">
                Create a self-contained physical copy in app-managed training storage.
                No training will begin.
              </p>
            </div>
            {currentSnapshot && (
              <span
                className="rounded-full border border-gray-600 px-2.5 py-1 text-xs text-gray-200"
                aria-live="polite"
              >
                Status: {displayIdentifier(currentSnapshot.state)}
              </span>
            )}
          </div>

          {error && <p className="mt-3 text-sm text-red-300" role="alert">{error}</p>}

          {!currentSnapshot && eligible && plan && storage && (
            <>
              <div className="mt-4 rounded-md border border-emerald-800/60 bg-emerald-950/15 p-3 text-sm text-emerald-100">
                <p className="font-medium">Current split and specification are ready</p>
                <p className="mt-1 text-xs text-gray-300">
                  The snapshot step is now available for the configuration you just reviewed.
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
                  ['Destination', 'App-managed training storage'],
                ].map(([itemLabel, value]) => (
                  <div key={itemLabel} className="rounded-md bg-gray-900/35 px-3 py-2">
                    <dt className="text-xs text-gray-500">{itemLabel}</dt>
                    <dd className="mt-0.5 text-sm font-medium text-gray-100">{value}</dd>
                  </div>
                ))}
              </dl>
              <button
                type="button"
                className="btn-primary mt-4"
                disabled={busy}
                onClick={() => setConfirming(true)}
              >
                Create immutable snapshot
              </button>
            </>
          )}

          {currentSnapshot && active && (
            <div className="mt-4" role="status" aria-live="polite">
              <h3 className="text-base font-semibold text-gray-100">
                Creating immutable snapshot
              </h3>
              <p className="mt-1 text-sm text-gray-300">{displayIdentifier(currentSnapshot.current_stage)}</p>
              <div
                className="mt-3 h-2 overflow-hidden rounded-full bg-gray-700"
                role="progressbar"
                aria-label="Snapshot materialization progress"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={progressPercent}
              >
                <div className="h-full bg-blue-500 transition-[width]" style={{ width: `${progressPercent}%` }} />
              </div>
              <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
                <div>
                  <dt className="text-xs text-gray-500">Files</dt>
                  <dd>{currentSnapshot.completed_files.toLocaleString()} / {currentSnapshot.total_files.toLocaleString()}</dd>
                </div>
                <div>
                  <dt className="text-xs text-gray-500">Copied data</dt>
                  <dd>{formatBytes(currentSnapshot.completed_bytes)} / {formatBytes(currentSnapshot.total_bytes)}</dd>
                </div>
                <div>
                  <dt className="text-xs text-gray-500">Current split</dt>
                  <dd>{currentSnapshot.current_split ? displayIdentifier(currentSnapshot.current_split) : '—'}</dd>
                </div>
                <div>
                  <dt className="text-xs text-gray-500">Estimated remaining</dt>
                  <dd>{formatDuration(currentSnapshot.estimated_remaining_seconds)}</dd>
                </div>
              </dl>
              {currentSnapshot.current_candidate_display_name && (
                <p className="mt-2 truncate text-xs text-gray-400">
                  Current candidate: {currentSnapshot.current_candidate_display_name}
                </p>
              )}
              {currentSnapshot.cancellable && (
                <button
                  type="button"
                  className="btn-secondary mt-4"
                  disabled={busy || currentSnapshot.state === 'CANCELLING'}
                  onClick={onCancel}
                >
                  {currentSnapshot.state === 'CANCELLING' ? 'Cancelling…' : 'Cancel'}
                </button>
              )}
            </div>
          )}

          {currentSnapshot && ready && (
            <div className="mt-4 rounded-md border border-green-700/60 bg-green-900/20 p-3">
              <h3 className="font-semibold text-green-100">Snapshot ready</h3>
              <p className="mt-1 text-xs text-green-200">
                This snapshot is immutable. Real training uses the model, checkpoint, split and parameters frozen here;
                changes made in a new draft do not alter this snapshot.
              </p>
              <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
                <div><dt className="text-xs text-green-300/70">Snapshot ID</dt><dd className="break-all">{currentSnapshot.snapshot_id}</dd></div>
                <div><dt className="text-xs text-green-300/70">Images</dt><dd>{currentSnapshot.candidate_count.toLocaleString()}</dd></div>
                <div><dt className="text-xs text-green-300/70">Training</dt><dd>{currentSnapshot.train_count.toLocaleString()}</dd></div>
                <div><dt className="text-xs text-green-300/70">Validation</dt><dd>{currentSnapshot.validation_count.toLocaleString()}</dd></div>
                <div><dt className="text-xs text-green-300/70">Confirmed empty</dt><dd>{currentSnapshot.confirmed_empty_count.toLocaleString()}</dd></div>
                <div><dt className="text-xs text-green-300/70">Size</dt><dd>{formatBytes(currentSnapshot.materialized_bytes)}</dd></div>
                <div><dt className="text-xs text-green-300/70">Integrity</dt><dd>{displayIdentifier(currentSnapshot.integrity_status)}</dd></div>
                <div><dt className="text-xs text-green-300/70">Source</dt><dd>{displayIdentifier(currentSnapshot.annotation_source)}</dd></div>
              </dl>
              <details className="mt-3 text-xs">
                <summary className="cursor-pointer font-medium text-green-100">View snapshot details</summary>
                <dl className="mt-2 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1">
                  <dt>Specification</dt><dd className="break-all">{currentSnapshot.specification_id}</dd>
                  <dt>Model</dt><dd>{currentSnapshot.model_family_id}</dd>
                  <dt>Adapter</dt><dd>{currentSnapshot.training_adapter_id}</dd>
                  <dt>Content digest</dt><dd className="break-all">{currentSnapshot.content_digest ?? 'Unavailable'}</dd>
                  <dt>Completed</dt><dd>{currentSnapshot.completed_at ?? 'Unavailable'}</dd>
                </dl>
              </details>
              <button type="button" className="btn-secondary mt-3" disabled={busy} onClick={onVerify}>
                Verify integrity
              </button>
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
              <h3 className="font-semibold text-amber-100">
                Snapshot {displayIdentifier(currentSnapshot.state)}
              </h3>
              <p className="mt-1 text-sm text-amber-100">
                {currentSnapshot.failure_message ?? 'The snapshot was not promoted and no partial snapshot is ready.'}
              </p>
              {currentSnapshot.residual_staging && (
                <p className="mt-1 text-xs text-amber-200">
                  Residual staging was reported and requires a safe retry or later cleanup.
                </p>
              )}
              {retryable && (
                <button type="button" className="btn-secondary mt-3" disabled={busy} onClick={onRetry}>
                  Retry materialization
                </button>
              )}
            </div>
          )}

          {confirming && plan && storage && (
            <div
              className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
              role="presentation"
              onMouseDown={(event) => {
                if (event.currentTarget === event.target) setConfirming(false)
              }}
            >
              <div
                role="dialog"
                aria-modal="true"
                aria-labelledby="snapshot-confirm-heading"
                className="w-full max-w-lg rounded-lg border border-gray-600 bg-gray-800 p-5 shadow-2xl"
              >
                <h3 id="snapshot-confirm-heading" className="text-lg font-semibold text-gray-100">
                  Create immutable snapshot?
                </h3>
                <p className="mt-2 text-sm text-gray-300">
                  This physically copies {plan.specification.included_candidate_ids.length.toLocaleString()} images
                  into app-managed training storage.
                </p>
                <ul className="mt-3 space-y-1 text-sm text-gray-300">
                  <li>{plan.split_summary.training_images.toLocaleString()} training images</li>
                  <li>{plan.split_summary.validation_images.toLocaleString()} validation images</li>
                  <li>Approximately {formatBytes(storage.expected_copied_image_bytes)} copied image data</li>
                  <li>Source: {displayIdentifier(plan.specification.annotation_source)}</li>
                  <li>No model will be loaded and no training will begin.</li>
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
                      onCreate()
                    }}
                  >
                    Confirm and create
                  </button>
                </div>
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  )
}
