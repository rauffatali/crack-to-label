import { useEffect } from 'react'

import type {
  TrainingBaseCheckpointAcquisition,
  TrainingBaseCheckpointReference,
  TrainingDraftValidationResponse,
  TrainingSnapshotPlanResponse,
  TrainingSnapshotPreflightSummary,
  TrainingSplitPolicy,
} from '../../types'

function displayIdentifier(value: string): string {
  return value
    .split(/[-_]/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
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

export default function SnapshotPlanningPanel({
  draft,
  draftStale,
  parameters,
  splitPolicy,
  onSplitPolicyChange,
  onPlanningParameterChange,
  checkpoints,
  baseCheckpointId,
  onBaseCheckpointChange,
  acquisitions,
  acquisitionBusy,
  acquisitionError,
  onAcquireCheckpoint,
  onCancelAcquisition,
  plan,
  planning,
  error,
  preflight,
  controlsLocked,
  finalizedDigest,
  finalizedStaleReason,
  finalizing,
  onFinalize,
}: {
  draft: TrainingDraftValidationResponse | null
  draftStale: boolean
  parameters: Record<string, unknown>
  splitPolicy: TrainingSplitPolicy
  onSplitPolicyChange: (value: TrainingSplitPolicy) => void
  onPlanningParameterChange: (name: 'validation_percent' | 'seed', value: number) => void
  checkpoints: TrainingBaseCheckpointReference[]
  baseCheckpointId: string | null
  onBaseCheckpointChange: (value: string | null) => void
  acquisitions: TrainingBaseCheckpointAcquisition[]
  acquisitionBusy: boolean
  acquisitionError: string | null
  onAcquireCheckpoint: (modelSize: 'nano' | 'small') => void
  onCancelAcquisition: (modelSize: 'nano' | 'small') => void
  plan: TrainingSnapshotPlanResponse | null
  planning: boolean
  error: string | null
  preflight: TrainingSnapshotPreflightSummary | null
  controlsLocked: boolean
  finalizedDigest: string | null
  finalizedStaleReason: string | null
  finalizing: boolean
  onFinalize: () => void
}) {
  const draftReady = draft?.draft_state === 'valid' && !draftStale
  const pretrained = parameters.pretrained !== false
  const modelSize = String(parameters.model_size ?? 'nano')
  const compatibleCheckpoints = checkpoints.filter(
    (item) => item.model_size === modelSize
      && item.availability_status === 'available'
      && item.compatibility_status === 'compatible',
  )
  const acquisition = acquisitions.find((item) => item.model_size === modelSize)
  const downloadableModelSize = modelSize === 'nano' || modelSize === 'small'
    ? modelSize
    : null
  const state = planning
    ? 'planning'
    : plan?.specification_state ?? (draftReady ? 'incomplete' : 'incomplete')
  const storage = plan?.specification.estimated_storage
  const checkpoint = plan?.specification.base_checkpoint_reference
  const splitSummary = plan?.split_summary as (
    TrainingSnapshotPlanResponse['split_summary'] & {
      requested_policy?: string
      authoritative_manifest?: {
        source_kind?: string
        source_relative_path?: string
        source_count?: number
        manifest_digest?: string
        train_count?: number
        validation_count?: number
        test_count?: number
      }
    }
  ) | undefined
  const authoritativeManifest = splitSummary?.authoritative_manifest
  const frozenSplitActive = Boolean(authoritativeManifest)
  const specificationFinalized = Boolean(
    plan
    && finalizedDigest
    && !finalizedStaleReason
    && plan.specification.integrity.specification_digest === finalizedDigest,
  )

  // The legacy Trainer owns the authoritative finalized digest. Re-announce it
  // whenever the currently rendered plan still matches that digest so the
  // guided wrapper can recover after HMR, a harmless split refresh, or a missed
  // workflow event without making the user repeat finalization.
  useEffect(() => {
    if (!specificationFinalized || !plan || typeof window === 'undefined') return
    const specificationId = plan.specification.specification_id
    const specificationDigest = plan.specification.integrity.specification_digest
    window.dispatchEvent(new CustomEvent('trainer-workflow', {
      detail: {
        type: 'specification-finalized',
        specificationId,
        specificationDigest,
      },
    }))
  }, [
    specificationFinalized,
    plan?.specification.specification_id,
    plan?.specification.integrity.specification_digest,
  ])

  return (
    <section className="panel p-4" aria-labelledby="snapshot-plan-heading">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 id="snapshot-plan-heading" className="text-lg font-semibold text-gray-100">
            Split and snapshot plan
          </h2>
          <p className="mt-1 text-sm text-gray-400">
            Review deterministic membership and an inert specification before any data is copied.
          </p>
        </div>
        <span
          className="rounded-full border border-gray-600 px-2.5 py-1 text-xs text-gray-200"
          aria-live="polite"
        >
          Status: {displayIdentifier(state)}
        </span>
      </div>

      {!draftReady ? (
        <div className="mt-4 rounded-md border border-gray-700 bg-gray-900/35 p-3 text-sm text-gray-300">
          Validate a current Phase 1C draft with compatible selected candidates, a valid class map,
          and valid adapter parameters before planning the split.
        </div>
      ) : (
        <>
          {frozenSplitActive && (
            <div className="mt-4 rounded-md border border-cyan-700/60 bg-cyan-950/20 p-3 text-sm text-cyan-100" role="status">
              <p className="font-semibold">Authoritative frozen split detected for this dataset</p>
              <p className="mt-1 text-xs text-gray-300">
                This dataset carries a verified scientific train/validation/test manifest. Trainer
                preserves that exact membership and keeps the test role out of the training snapshot.
                Other datasets without a frozen manifest continue to use the normal split controls.
              </p>
              <dl className="mt-3 grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 gap-y-1 text-xs sm:max-w-2xl">
                <dt className="text-gray-400">Train</dt>
                <dd>{authoritativeManifest?.train_count ?? '—'}</dd>
                <dt className="text-gray-400">Validation</dt>
                <dd>{authoritativeManifest?.validation_count ?? '—'}</dd>
                <dt className="text-gray-400">Protected test</dt>
                <dd>{authoritativeManifest?.test_count ?? '—'}</dd>
                <dt className="text-gray-400">Manifest source</dt>
                <dd className="max-w-sm truncate text-right" title={authoritativeManifest?.source_relative_path ?? ''}>
                  {authoritativeManifest?.source_relative_path ?? 'Dataset-local authority'}
                </dd>
              </dl>
            </div>
          )}

          <fieldset className="mt-4 grid grid-cols-1 gap-3 border-t border-gray-700 pt-3 sm:grid-cols-2 lg:grid-cols-4">
            <legend className="text-sm font-semibold text-gray-200">Split controls</legend>
            <label className="text-xs text-gray-400">
              Split policy
              {frozenSplitActive ? (
                <div className="input mt-1 w-full cursor-not-allowed opacity-80">
                  Authoritative frozen manifest
                </div>
              ) : (
                <select
                  className="input mt-1 w-full"
                  value={splitPolicy}
                  disabled={controlsLocked}
                  onChange={(event) => onSplitPolicyChange(event.target.value as TrainingSplitPolicy)}
                >
                  <option value="respect_existing">
                    Respect existing dataset split
                    {plan?.recommended_policy === 'respect_existing' ? ' — recommended' : ''}
                  </option>
                  <option value="generated_deterministic">
                    Generate deterministic split
                    {plan?.recommended_policy === 'generated_deterministic' ? ' — recommended' : ''}
                  </option>
                </select>
              )}
            </label>
            <label className="text-xs text-gray-400">
              Validation percent
              <input
                className="input mt-1 w-full"
                type="number"
                min={5}
                max={50}
                step={1}
                disabled={controlsLocked || frozenSplitActive || splitPolicy !== 'generated_deterministic'}
                value={Number(parameters.validation_percent ?? 20)}
                onChange={(event) => onPlanningParameterChange(
                  'validation_percent',
                  Number(event.target.value),
                )}
              />
              {frozenSplitActive && <span className="mt-1 block">Defined by the frozen manifest.</span>}
            </label>
            <label className="text-xs text-gray-400">
              Deterministic seed
              <input
                className="input mt-1 w-full"
                type="number"
                min={0}
                max={2147483647}
                step={1}
                disabled={controlsLocked || frozenSplitActive}
                value={Number(parameters.seed ?? 42)}
                onChange={(event) => onPlanningParameterChange('seed', Number(event.target.value))}
              />
              {frozenSplitActive && <span className="mt-1 block">Not used to rewrite frozen membership.</span>}
            </label>
            <label className="text-xs text-gray-400">
              Base checkpoint
              <select
                className="input mt-1 w-full"
                disabled={controlsLocked || !pretrained || compatibleCheckpoints.length === 0}
                value={pretrained ? baseCheckpointId ?? '' : 'from_scratch'}
                onChange={(event) => onBaseCheckpointChange(event.target.value || null)}
              >
                {!pretrained && <option value="from_scratch">From scratch</option>}
                {pretrained && compatibleCheckpoints.length === 0 && (
                  <option value="">No compatible local checkpoint</option>
                )}
                {pretrained && compatibleCheckpoints.map((item) => (
                  <option key={item.registry_id} value={item.registry_id ?? ''}>
                    {item.display_name}
                  </option>
                ))}
              </select>
            </label>
          </fieldset>

          {controlsLocked && (
            <p
              className="mt-2 rounded-md border border-blue-700/50 bg-blue-950/20 p-2 text-xs text-blue-100"
              role="status"
              data-testid="trainer-split-controls-locked"
            >
              Split and checkpoint controls are temporarily locked while Trainer is planning,
              finalizing, or materializing the current snapshot. The current plan stays visible
              until that operation finishes.
            </p>
          )}

          {pretrained && compatibleCheckpoints.length === 0 && (
            <div className="mt-3 rounded-md border border-amber-700/70 bg-amber-950/20 p-3 text-sm text-amber-100" role="status">
              <p className="font-medium">No compatible local checkpoint is available.</p>
              {!downloadableModelSize ? (
                <p className="mt-1 text-xs">
                  YOLO11 Medium remains planning-only and cannot be downloaded for local training.
                </p>
              ) : (
                <>
                  <p className="mt-1 text-xs">
                    Download the official Ultralytics base checkpoint into the application weights
                    folder. Training will use it only after local SHA-256 registration succeeds.
                  </p>
                  {(acquisition?.status === 'downloading' || acquisition?.status === 'cancelling') ? (
                    <div className="mt-3">
                      <div className="flex flex-wrap items-center gap-3">
                        <span className="text-xs">
                          {acquisition.status === 'cancelling' ? 'Cancelling download…' : 'Downloading checkpoint…'}
                        </span>
                        {acquisition.cancellable && (
                          <button
                            type="button"
                            className="btn-secondary"
                            disabled={acquisitionBusy}
                            onClick={() => onCancelAcquisition(downloadableModelSize)}
                          >
                            Cancel download
                          </button>
                        )}
                      </div>
                      {acquisition.progress != null ? (
                        <progress
                          className="mt-2 w-full"
                          aria-label="Checkpoint download progress"
                          max={1}
                          value={acquisition.progress}
                        />
                      ) : (
                        <p className="mt-2 text-xs">Download size is not available from the server.</p>
                      )}
                      <p className="mt-1 text-xs">
                        {formatBytes(acquisition.downloaded_bytes)}
                        {acquisition.total_bytes != null
                          ? ` of ${formatBytes(acquisition.total_bytes)}`
                          : ' downloaded'}
                      </p>
                    </div>
                  ) : (
                    <div className="mt-3 flex flex-wrap items-center gap-3">
                      <button
                        type="button"
                        className="btn-primary"
                        disabled={acquisitionBusy}
                        onClick={() => onAcquireCheckpoint(downloadableModelSize)}
                      >
                        {acquisitionBusy
                          ? 'Starting download…'
                          : acquisition?.retryable
                            ? `Retry ${acquisition.display_name} download`
                            : `Download ${displayIdentifier(downloadableModelSize)} checkpoint`}
                      </button>
                      {acquisition?.status === 'cancelled' && (
                        <span className="text-xs">The previous download was cancelled.</span>
                      )}
                    </div>
                  )}
                  {acquisition?.status === 'failed' && (
                    <p className="mt-2 text-xs text-red-200" role="alert">
                      {acquisition.safe_error_message ?? 'Checkpoint download failed.'}
                    </p>
                  )}
                  {acquisitionError && (
                    <p className="mt-2 text-xs text-red-200" role="alert">{acquisitionError}</p>
                  )}
                </>
              )}
            </div>
          )}

          {error && <p className="mt-3 text-sm text-red-300" role="alert">{error}</p>}
          {preflight && (
            <div
              className="mt-3 rounded-md border border-amber-700/60 bg-amber-950/20 p-3 text-sm text-amber-100"
              data-testid="trainer-split-preflight-summary"
            >
              <h3 className="font-semibold">Selected-image preflight</h3>
              <dl className="mt-2 grid max-w-xl grid-cols-[minmax(0,1fr)_auto] gap-x-4 gap-y-1 text-xs">
                <dt className="text-gray-300">Selected compatible images</dt>
                <dd>{preflight.compatible_images.toLocaleString()}</dd>
                <dt className="text-gray-300">Protected test excluded</dt>
                <dd>{preflight.test_split_excluded.toLocaleString()}</dd>
                <dt className="text-gray-300">Duplicate image content excluded</dt>
                <dd>{preflight.duplicate_content_excluded.toLocaleString()}</dd>
                <dt className="font-medium text-amber-100">Usable for train/validation split</dt>
                <dd className="font-semibold">{preflight.usable_images.toLocaleString()}</dd>
              </dl>
              {preflight.exclusion_preview.length > 0 && (
                <div className="mt-3">
                  <p className="text-xs font-medium">Affected images</p>
                  <ul className="mt-1 max-h-40 space-y-1 overflow-y-auto text-xs text-amber-100/85">
                    {preflight.exclusion_preview.slice(0, 12).map((item) => (
                      <li key={item.stable_id} className="break-all">
                        <span className="font-mono">{item.rel_path ?? item.stable_id}</span>
                        {' — '}
                        {item.reason_code === 'TEST_SPLIT_EXCLUDED'
                          ? 'protected test split'
                          : item.reason_code === 'DUPLICATE_IMAGE_CONTENT'
                            ? 'duplicate image content'
                            : displayIdentifier(item.reason_code)}
                      </li>
                    ))}
                  </ul>
                  {(preflight.exclusion_preview.length > 12 || preflight.exclusion_preview_truncated) && (
                    <p className="mt-1 text-[0.6875rem] text-amber-200/70">
                      More excluded images exist; the summary count above is authoritative.
                    </p>
                  )}
                </div>
              )}
            </div>
          )}
          {planning && <p className="mt-3 text-sm text-gray-300" role="status">Planning deterministic split…</p>}

          {plan && (
            <>
              <div className="mt-4 grid gap-3 lg:grid-cols-2">
                <div className="rounded-md border border-gray-700 p-3">
                  <h3 className="text-sm font-semibold text-gray-100">Split plan</h3>
                  <dl className="mt-2 grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 gap-y-1 text-xs">
                    <dt className="text-gray-400">Policy</dt>
                    <dd>{displayIdentifier(String(plan.split_summary.policy))}</dd>
                    <dt className="text-gray-400">Seed</dt>
                    <dd>{frozenSplitActive ? 'Frozen membership' : plan.split_summary.seed}</dd>
                    <dt className="text-gray-400">Training images</dt>
                    <dd>{plan.split_summary.training_images}</dd>
                    <dt className="text-gray-400">Validation images</dt>
                    <dd>{plan.split_summary.validation_images}</dd>
                    <dt className="text-gray-400">Excluded images</dt>
                    <dd>{plan.split_summary.excluded_images}</dd>
                    {(plan.split_summary.test_split_excluded ?? 0) > 0 && (
                      <>
                        <dt className="text-gray-400">Protected test excluded</dt>
                        <dd>{plan.split_summary.test_split_excluded}</dd>
                      </>
                    )}
                    {(plan.split_summary.duplicate_content_excluded ?? 0) > 0 && (
                      <>
                        <dt className="text-gray-400">Duplicate content excluded</dt>
                        <dd>{plan.split_summary.duplicate_content_excluded}</dd>
                      </>
                    )}
                    {plan.split_summary.usable_images != null && (
                      <>
                        <dt className="font-medium text-gray-200">Usable after exclusions</dt>
                        <dd className="font-medium text-gray-100">{plan.split_summary.usable_images}</dd>
                      </>
                    )}
                    <dt className="text-gray-400">Confirmed empty</dt>
                    <dd>
                      {plan.split_summary.confirmed_empty_train} train /{' '}
                      {plan.split_summary.confirmed_empty_validation} validation
                    </dd>
                  </dl>
                </div>

                <div className="rounded-md border border-gray-700 p-3">
                  <h3 className="text-sm font-semibold text-gray-100">Base checkpoint</h3>
                  <dl className="mt-2 grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 gap-y-1 text-xs">
                    <dt className="text-gray-400">Selection</dt>
                    <dd className="text-right">{checkpoint?.display_name ?? 'Not selected'}</dd>
                    <dt className="text-gray-400">Availability</dt>
                    <dd>{displayIdentifier(checkpoint?.availability_status ?? 'unknown')}</dd>
                    <dt className="text-gray-400">Trust</dt>
                    <dd>{displayIdentifier(checkpoint?.trust_category ?? 'unknown')}</dd>
                    <dt className="text-gray-400">Compatibility</dt>
                    <dd>{displayIdentifier(checkpoint?.compatibility_status ?? 'unknown')}</dd>
                    <dt className="text-gray-400">Checksum</dt>
                    <dd>{displayIdentifier(checkpoint?.checksum_status ?? 'not_checked')}</dd>
                    <dt className="text-gray-400">Asset version</dt>
                    <dd>{checkpoint?.asset_version ?? 'Not recorded'}</dd>
                    <dt className="text-gray-400">Verification</dt>
                    <dd>{displayIdentifier(checkpoint?.verification_method ?? 'not_recorded')}</dd>
                    <dt className="text-gray-400">Expected digest</dt>
                    <dd>{checkpoint?.expected_sha256 ? 'Pinned and matched' : 'Not available'}</dd>
                  </dl>
                </div>
              </div>

              {(plan.split_summary.exclusion_preview?.length ?? 0) > 0 && (
                <div className="mt-3 rounded-md border border-amber-800/50 bg-amber-950/15 p-3 text-xs text-amber-100">
                  <h3 className="font-semibold">Excluded selected images</h3>
                  <p className="mt-1 text-amber-200/75">
                    These selected images remain outside the training snapshot.
                  </p>
                  <ul className="mt-2 max-h-40 space-y-1 overflow-y-auto">
                    {(plan.split_summary.exclusion_preview ?? []).slice(0, 12).map((item) => (
                      <li key={item.stable_id} className="break-all">
                        <span className="font-mono">{item.rel_path ?? item.stable_id}</span>
                        {' — '}
                        {item.reason_code === 'TEST_SPLIT_EXCLUDED'
                          ? 'protected test split'
                          : item.reason_code === 'DUPLICATE_IMAGE_CONTENT'
                            ? 'duplicate image content'
                            : displayIdentifier(item.reason_code)}
                      </li>
                    ))}
                  </ul>
                  {((plan.split_summary.exclusion_preview?.length ?? 0) > 12
                    || plan.split_summary.exclusion_preview_truncated) && (
                    <p className="mt-1 text-[0.6875rem] text-amber-200/70">
                      More exclusions exist; the counts in the split plan are authoritative.
                    </p>
                  )}
                </div>
              )}

              <div className="mt-3 rounded-md border border-gray-700 p-3">
                <h3 className="text-sm font-semibold text-gray-100">Per-class coverage</h3>
                <div className="mt-2 overflow-x-auto">
                  <table className="min-w-[42rem] w-full text-left text-xs">
                    <thead className="text-gray-400">
                      <tr>
                        <th className="py-1 pr-3 font-medium">Class</th>
                        <th className="py-1 px-2 text-right font-medium">Train images</th>
                        <th className="py-1 px-2 text-right font-medium">Val images</th>
                        <th className="py-1 px-2 text-right font-medium">Train instances</th>
                        <th className="py-1 pl-2 text-right font-medium">Val instances</th>
                      </tr>
                    </thead>
                    <tbody>
                      {plan.class_coverage.map((row) => (
                        <tr key={row.training_index} className="border-t border-gray-800">
                          <th className="py-1.5 pr-3 font-medium text-gray-200">{row.name}</th>
                          <td className="py-1.5 px-2 text-right">{row.train_images}</td>
                          <td className="py-1.5 px-2 text-right">{row.validation_images}</td>
                          <td className="py-1.5 px-2 text-right">{row.train_instances}</td>
                          <td className="py-1.5 pl-2 text-right">{row.validation_instances}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {storage && (
                <div className="mt-3 rounded-md border border-gray-700 p-3">
                  <h3 className="text-sm font-semibold text-gray-100">Snapshot storage preflight</h3>
                  <p className="mt-1 text-xs text-gray-400">
                    Conservative estimate only; no directory or reservation has been created.
                  </p>
                  <dl className="mt-2 grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 gap-y-1 text-xs sm:max-w-2xl">
                    <dt>Estimated copied data</dt>
                    <dd>{formatBytes(storage.expected_copied_image_bytes + storage.canonical_annotation_bytes)}</dd>
                    <dt>Temporary staging</dt>
                    <dd>{formatBytes(storage.temporary_staging_bytes)}</dd>
                    <dt>Metadata/export allowance</dt>
                    <dd>{formatBytes(storage.manifest_metadata_bytes + storage.framework_export_allowance_bytes)}</dd>
                    <dt>Safety margin</dt>
                    <dd>{formatBytes(storage.safety_margin_bytes)}</dd>
                    <dt className="font-medium text-gray-100">Recommended free space</dt>
                    <dd className="font-medium text-gray-100">{formatBytes(storage.recommended_free_bytes)}</dd>
                    <dt>Available free space</dt>
                    <dd>{formatBytes(storage.available_free_bytes)}</dd>
                  </dl>
                  <p className={`mt-2 text-xs ${storage.sufficient ? 'text-green-300' : 'text-red-300'}`}>
                    {storage.sufficient
                      ? 'Disk preflight passed.'
                      : 'Disk preflight did not pass; finalization is blocked.'}
                  </p>
                </div>
              )}

              {(plan.warnings.length > 0 || plan.blocking_reasons.length > 0) && (
                <div className="mt-3 grid gap-3 lg:grid-cols-2">
                  {plan.warnings.length > 0 && (
                    <div className="rounded-md border border-amber-700/60 bg-amber-950/15 p-3">
                      <h3 className="text-sm font-semibold">Warnings</h3>
                      <ul className="mt-2 space-y-1 text-xs">
                        {plan.warnings.map((warning, index) => (
                          <li key={`${warning.code}-${index}`}>
                            <span className="font-medium">{warning.code}:</span> {warning.message}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {plan.blocking_reasons.length > 0 && (
                    <div className="rounded-md border border-red-700/60 bg-red-950/15 p-3" role="alert">
                      <h3 className="text-sm font-semibold">Finalization blockers</h3>
                      <ul className="mt-2 space-y-1 text-xs">
                        {plan.blocking_reasons.map((reason, index) => (
                          <li key={`${reason.code}-${index}`}>
                            <span className="font-medium">{reason.code}:</span> {reason.message}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              {!specificationFinalized && (
                <div className="mt-4 flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={!plan.ready_for_materialization || finalizing || planning}
                    onClick={onFinalize}
                  >
                    {finalizing ? 'Finalizing specification…' : 'Finalize snapshot specification'}
                  </button>
                  <p className="text-xs text-gray-400">
                    This freezes an in-memory value only. It does not copy data or start training.
                  </p>
                </div>
              )}
            </>
          )}

          {finalizedDigest && !finalizedStaleReason && (
            <div className="mt-4 rounded-md border border-green-700/60 bg-green-900/20 p-3 text-sm text-green-100" role="status">
              <p className="font-medium">Snapshot specification finalized</p>
              <p className="mt-1">Ready for immutable snapshot materialization.</p>
              <p className="mt-1 break-all text-xs text-green-200">
                Specification digest: {finalizedDigest}
              </p>
            </div>
          )}
          {finalizedDigest && finalizedStaleReason && (
            <div className="mt-4 rounded-md border border-amber-700/60 bg-amber-950/20 p-3 text-sm text-amber-100" role="alert">
              <p className="font-medium">Finalized specification is stale</p>
              <p className="mt-1">{finalizedStaleReason}</p>
              <p className="mt-1 text-xs">Regenerate and finalize the current preview explicitly.</p>
            </div>
          )}
        </>
      )}
    </section>
  )
}
