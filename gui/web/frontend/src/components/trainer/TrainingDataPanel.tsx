import { useCallback, useEffect, useRef, useState } from 'react'

import { api } from '../../api/client'
import { loadWebSession } from '../../lib/sessionPersistence'
import {
  currentHumanLoopHandoffId,
  loadTrainerDraft,
} from '../../lib/trainerDraftPersistence.mjs'
import { TRAINER_RESYNC_EVENT } from '../../lib/trainerSync'
import type {
  TrainingAnnotationSource,
  TrainingApprovalState,
  TrainingCompatibilityItem,
  TrainingReadinessItem,
  TrainingReadinessResponse,
} from '../../types'

export interface TrainingDataContext {
  annotationSource: TrainingAnnotationSource
  selectedCandidateIds: string[]
  classMapDigest: string | null
}

interface TrainingDataPanelProps {
  compatibilityById?: ReadonlyMap<string, TrainingCompatibilityItem>
  onContextChange?: (context: TrainingDataContext) => void
}

const PAGE_SIZE = 25
const SOURCES: ReadonlyArray<{
  value: TrainingAnnotationSource
  label: string
}> = [
  { value: 'app_output', label: 'Saved App Output' },
  { value: 'source_dataset', label: 'Source dataset' },
]

function title(value: string): string {
  return value
    .split('_')
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

function candidateIdentity(relPath: string): {
  filename: string
  context: string
  safeRelativePath: string
} {
  const normalized = relPath.replace(/\\/g, '/')
  const absolute = /^[a-zA-Z]:\//.test(normalized) || normalized.startsWith('/')
  const parts = normalized.split('/').filter(Boolean)
  const filename = parts.at(-1) ?? 'Dataset image'
  const context = absolute
    ? 'Dataset image'
    : parts.length > 1
      ? `${parts.slice(0, -1).join('/')}/`
      : 'Dataset root'
  return {
    filename,
    context,
    safeRelativePath: absolute ? filename : normalized,
  }
}

function CandidateThumbnail({
  imageId,
  stableId,
  filename,
}: {
  imageId: number
  stableId: string
  filename: string
}) {
  const [failed, setFailed] = useState(false)

  return (
    <div className="relative h-32 w-full overflow-hidden rounded-md border border-gray-700 bg-gray-800">
      {!failed && (
        <img
          src={api.getThumbnailUrl(imageId, stableId)}
          alt={`Preview of ${filename}`}
          className="h-full w-full object-contain"
          width="224"
          height="128"
          loading="lazy"
          decoding="async"
          onError={() => setFailed(true)}
        />
      )}
      {failed && (
        <div
          className="flex h-full w-full flex-col items-center justify-center gap-1 text-gray-500"
          role="img"
          aria-label={`Preview unavailable for ${filename}`}
        >
          <svg
            aria-hidden="true"
            viewBox="0 0 24 24"
            className="h-5 w-5"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
          >
            <rect x="3" y="4" width="18" height="16" rx="2" />
            <path d="m5 17 4-4 3 3 2-2 5 5M8.5 9h.01" />
          </svg>
          <span className="text-[0.625rem]">Preview unavailable</span>
        </div>
      )}
    </div>
  )
}

export default function TrainingDataPanel({
  compatibilityById = new Map(),
  onContextChange,
}: TrainingDataPanelProps) {
  const initialSession = useRef(loadWebSession()).current
  const initialHandoffId = useRef(currentHumanLoopHandoffId()).current
  const restoredDraft = useRef(
    loadTrainerDraft(initialSession?.datasetPath ?? '', initialHandoffId),
  ).current
  const initialSource: TrainingAnnotationSource = initialHandoffId
    ? 'source_dataset'
    : restoredDraft?.annotationSource ?? 'app_output'
  const [humanLoopHandoff, setHumanLoopHandoff] = useState(Boolean(initialHandoffId))
  const [source, setSource] = useState<TrainingAnnotationSource>(initialSource)
  const [pages, setPages] = useState<Record<TrainingAnnotationSource, number>>({
    app_output: 1,
    source_dataset: 1,
  })
  const [report, setReport] = useState<TrainingReadinessResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [pendingImageId, setPendingImageId] = useState<number | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [selectionBusy, setSelectionBusy] = useState(false)
  const [selectionMessage, setSelectionMessage] = useState<string | null>(null)
  const [bulkBusy, setBulkBusy] = useState(false)
  const [bulkConfirmation, setBulkConfirmation] = useState<'approve' | 'revoke' | null>(null)
  const [exactCounts, setExactCounts] = useState<Record<TrainingAnnotationSource, string>>({
    app_output: '',
    source_dataset: '',
  })
  const [candidateCounts, setCandidateCounts] = useState<
    Record<TrainingAnnotationSource, number | null>
  >({
    app_output: null,
    source_dataset: null,
  })
  const [selected, setSelected] = useState<Record<TrainingAnnotationSource, Set<string>>>(() => ({
    app_output: new Set(
      initialSource === 'app_output' ? restoredDraft?.selectedCandidateIds ?? [] : [],
    ),
    source_dataset: new Set(
      initialSource === 'source_dataset' ? restoredDraft?.selectedCandidateIds ?? [] : [],
    ),
  }))
  const requestId = useRef(0)
  const summaryRequestId = useRef(0)
  const autoSelectedHandoff = useRef(false)
  const candidateViewport = useRef<HTMLDivElement | null>(null)
  const page = pages[source]
  const exactCount = exactCounts[source]
  const activeSelected = selected[source]

  useEffect(() => {
    const synchronizeHandoff = () => {
      const active = Boolean(currentHumanLoopHandoffId())
      setHumanLoopHandoff(active)
      if (active) {
        setSource('source_dataset')
      } else {
        // A cancelled/finalized handoff must immediately release Trainer's
        // source/membership controls instead of surviving in a mount-time ref.
        autoSelectedHandoff.current = false
      }
    }
    window.addEventListener(TRAINER_RESYNC_EVENT, synchronizeHandoff)
    return () => window.removeEventListener(TRAINER_RESYNC_EVENT, synchronizeHandoff)
  }, [])

  useEffect(() => {
    onContextChange?.({
      annotationSource: source,
      selectedCandidateIds: Array.from(activeSelected),
      classMapDigest: report?.class_map_digest ?? null,
    })
  }, [activeSelected, onContextChange, report?.class_map_digest, source])

  const load = useCallback(async () => {
    const currentRequest = ++requestId.current
    setLoading(true)
    setError(null)
    try {
      const response = await api.getTrainingReadiness(source, page, PAGE_SIZE)
      if (currentRequest !== requestId.current) return
      setReport(response)
      setCandidateCounts((current) => ({
        ...current,
        [source]: response.candidate_images,
      }))
      setExactCounts((current) => ({
        ...current,
        [source]: response.eligible_images === 0
          ? ''
          : current[source]
          || String(Math.min(100, response.eligible_images)),
      }))
      setSelected((current) => {
        const next = new Set(current[source])
        response.items.forEach((item) => {
          if (!item.selectable) next.delete(item.stable_id)
        })
        return { ...current, [source]: next }
      })
    } catch (caught: unknown) {
      if (currentRequest !== requestId.current) return
      setReport(null)
      setError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Training-data readiness is temporarily unavailable.',
      )
    } finally {
      if (currentRequest === requestId.current) setLoading(false)
    }
  }, [page, source])

  useEffect(() => {
    void load()
    return () => { requestId.current += 1 }
  }, [load])

  useEffect(() => {
    if (
      !humanLoopHandoff
      || source !== 'source_dataset'
      || !report
      || report.eligible_images < 1
      || autoSelectedHandoff.current
    ) return
    autoSelectedHandoff.current = true
    setSelectionBusy(true)
    void api.getTrainingSelection('source_dataset', 'all')
      .then((response) => {
        setSelected((current) => ({
          ...current,
          source_dataset: new Set(response.stable_ids),
        }))
        setSelectionMessage('Frozen Human Loop feedback selected automatically for this adaptation.')
      })
      .catch((caught: unknown) => {
        autoSelectedHandoff.current = false
        setSelectionMessage(
          (caught as { friendlyMessage?: string })?.friendlyMessage
          ?? 'Frozen Human Loop feedback could not be selected automatically.',
        )
      })
      .finally(() => setSelectionBusy(false))
  }, [humanLoopHandoff, report, source])

  useEffect(() => {
    candidateViewport.current?.scrollTo({ top: 0 })
  }, [page, source])

  useEffect(() => {
    const inactiveSource: TrainingAnnotationSource = source === 'app_output'
      ? 'source_dataset'
      : 'app_output'
    if (candidateCounts[inactiveSource] !== null) return
    const currentRequest = ++summaryRequestId.current
    void api.getTrainingReadiness(inactiveSource, 1, 1)
      .then((response) => {
        if (currentRequest !== summaryRequestId.current) return
        setCandidateCounts((current) => ({
          ...current,
          [inactiveSource]: response.candidate_images,
        }))
      })
      .catch(() => {
        // The active-source request owns the actionable error state. A source
        // count remains unknown until that source is opened and retried.
      })
  }, [source])

  const updateApproval = async (
    item: TrainingReadinessItem,
    state?: TrainingApprovalState,
  ) => {
    setPendingImageId(item.image_id)
    setActionError(null)
    try {
      if (state) await api.updateTrainingApproval(item.image_id, state)
      else await api.revokeTrainingApproval(item.image_id)
      await load()
    } catch (caught: unknown) {
      setActionError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Training approval could not be updated.',
      )
    } finally {
      setPendingImageId(null)
    }
  }

  const applyBulkApproval = async (action: 'approve' | 'revoke') => {
    if (!report || source !== 'app_output') return
    const expectedCount = action === 'approve'
      ? report.approvable_images
      : report.revokable_images
    if (expectedCount < 1) {
      setBulkConfirmation(null)
      return
    }
    setBulkBusy(true)
    setActionError(null)
    try {
      const response = await api.updateTrainingApprovalsBulk(action, expectedCount)
      setSelectionMessage(response.message)
      setBulkConfirmation(null)
      await load()
    } catch (caught: unknown) {
      setActionError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Bulk training approval could not be updated.',
      )
      setBulkConfirmation(null)
      await load()
    } finally {
      setBulkBusy(false)
    }
  }

  const applySelection = async (mode: 'all' | 'first_n') => {
    setSelectionMessage(null)
    let count: number | undefined
    if (mode === 'first_n') {
      if (!/^[1-9]\d*$/.test(exactCount)) {
        setSelectionMessage('Enter a positive whole number.')
        return
      }
      count = Number(exactCount)
      if (!Number.isSafeInteger(count)) {
        setSelectionMessage('Enter a smaller positive whole number.')
        return
      }
    }
    setSelectionBusy(true)
    try {
      const response = await api.getTrainingSelection(source, mode, count)
      setSelected((current) => ({ ...current, [source]: new Set(response.stable_ids) }))
      setSelectionMessage(
        response.message
        ?? (response.skipped_ineligible
          ? `${response.skipped_ineligible} ineligible images were not selected.`
          : null),
      )
    } catch (caught: unknown) {
      setSelectionMessage(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Candidates could not be selected.',
      )
    } finally {
      setSelectionBusy(false)
    }
  }

  const toggle = (item: TrainingReadinessItem) => {
    if (!item.selectable) return
    setSelected((current) => {
      const next = new Set(current[source])
      if (next.has(item.stable_id)) next.delete(item.stable_id)
      else next.add(item.stable_id)
      return { ...current, [source]: next }
    })
  }

  if (loading) {
    return <section className="panel p-4 text-sm text-gray-300" role="status">Checking training-data readiness…</section>
  }
  if (error) {
    return (
      <section className="rounded-lg border border-red-700/60 bg-red-900/20 p-4" role="alert">
        <h2 className="font-semibold text-red-100">Training-data readiness could not be loaded</h2>
        <p className="mt-1 text-sm text-red-200">{error}</p>
        <button type="button" className="btn-secondary mt-3" onClick={() => { void load() }}>Retry readiness</button>
      </section>
    )
  }
  if (!report) return null
  if (!report.dataset_loaded) {
    return (
      <section className="panel p-4">
        <h2 className="text-lg font-semibold text-gray-100">Training data</h2>
        <p className="mt-2 text-sm text-gray-400">Load a dataset from Setup to review annotated training candidates.</p>
      </section>
    )
  }

  const selectFirstValid = /^[1-9]\d*$/.test(exactCount)
    && Number.isSafeInteger(Number(exactCount))
  return (
    <section className="panel p-4" aria-labelledby="trainer-readiness-heading">
      <div>
        <h2 id="trainer-readiness-heading" className="text-lg font-semibold text-gray-100">Training data</h2>
        <p className="mt-1 max-w-3xl text-sm text-gray-400">
          {humanLoopHandoff
            ? 'This Human Loop adaptation is bound to its frozen feedback dataset. Source and membership are kept fixed to avoid training on the wrong review set.'
            : 'App and source annotations remain separate. Final model-specific compatibility will be checked before snapshot creation.'}
        </p>
      </div>

      <fieldset className="mt-3 min-w-0">
        <legend className="sr-only">Annotation source</legend>
        <div className="grid w-full grid-cols-2 rounded-lg border border-gray-700 bg-gray-900 p-1 sm:inline-grid sm:w-auto sm:min-w-[24rem]">
          {SOURCES.map(({ value, label }) => {
            const lockedOut = humanLoopHandoff && value !== 'source_dataset'
            return (
            <button
              key={value}
              type="button"
              disabled={lockedOut}
              aria-pressed={source === value}
              aria-label={`${label}, ${
                candidateCounts[value] === null
                  ? 'candidate count loading'
                  : `${candidateCounts[value]} candidates`
              }`}
              className={[
                'flex min-w-0 items-center justify-center gap-2 rounded-md px-2.5 py-1.5 text-sm outline-none focus-visible:ring-2 focus-visible:ring-blue-400',
                source === value ? 'bg-blue-600 text-white' : 'text-gray-300 hover:bg-gray-700',
                lockedOut ? 'cursor-not-allowed opacity-40' : '',
              ].join(' ')}
              onClick={() => {
                if (lockedOut) return
                setSelectionMessage(null)
                setSource(value)
              }}
            >
              <span className="truncate">{label}</span>
              <span
                className={[
                  'min-w-6 rounded-full px-1.5 py-0.5 text-center text-[0.6875rem] tabular-nums',
                  source === value ? 'bg-blue-800/70 text-blue-100' : 'bg-gray-800 text-gray-400',
                ].join(' ')}
                aria-hidden="true"
              >
                {candidateCounts[value] ?? '…'}
              </span>
            </button>
          )})}
        </div>
      </fieldset>

      {report.candidate_images > 0 && (
      <dl className="mt-3 flex flex-wrap gap-x-5 gap-y-1.5 border-y border-gray-800 py-2 text-xs">
        {source === 'app_output' ? (
          <>
            <div className="flex gap-1.5"><dt className="text-gray-500">Annotated</dt><dd className="tabular-nums">{report.annotated_images}</dd></div>
            <div className="flex gap-1.5"><dt className="text-gray-500">Approved</dt><dd className="tabular-nums">{report.approved_images}</dd></div>
            <div className="flex gap-1.5"><dt className="text-gray-500">Confirmed empty</dt><dd className="tabular-nums">{report.confirmed_empty_images}</dd></div>
            <div className="flex gap-1.5"><dt className="text-gray-500">Stale</dt><dd className="tabular-nums">{report.stale_approval_images}</dd></div>
            <div className="flex gap-1.5"><dt className="text-gray-500">Ineligible</dt><dd className="tabular-nums">{report.ineligible_images}</dd></div>
          </>
        ) : (
          <>
            <div className="flex gap-1.5"><dt className="text-gray-500">Valid</dt><dd className="tabular-nums">{report.eligible_images - report.warning_images}</dd></div>
            <div className="flex gap-1.5"><dt className="text-gray-500">Warnings</dt><dd className="tabular-nums">{report.warning_images}</dd></div>
            <div className="flex gap-1.5"><dt className="text-gray-500">Ineligible</dt><dd className="tabular-nums">{report.ineligible_images}</dd></div>
            <div className="flex gap-1.5"><dt className="text-gray-500">Masks</dt><dd className="tabular-nums">{report.representation_counts.masks ?? 0}</dd></div>
            <div className="flex gap-1.5"><dt className="text-gray-500">Boxes / polygons</dt><dd className="tabular-nums">{report.representation_counts.boxes ?? 0} / {report.representation_counts.polygons ?? 0}</dd></div>
          </>
        )}
      </dl>
      )}

      {report.candidate_images > 0 && (
        <div className="mt-3">
          <h3 className="text-sm font-semibold text-gray-200">Training candidates</h3>

          {report.eligible_images > 0 && (
            <div className="mt-2 rounded-md bg-gray-900/35 px-2.5 py-2">
              <div className="flex flex-col gap-2.5 sm:flex-row sm:items-start sm:justify-between">
                <div className="flex min-w-0 flex-col gap-1.5">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <form
                      className="flex min-w-0 flex-wrap items-center gap-2"
                      data-testid="training-subset-actions"
                      onSubmit={(event) => {
                        event.preventDefault()
                        if (selectFirstValid) void applySelection('first_n')
                      }}
                    >
                      <label className="text-xs text-gray-300" htmlFor="trainer-select-first">
                        Select first
                      </label>
                      <input
                        id="trainer-select-first"
                        className="input h-9 w-20 px-2 text-xs [appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none"
                        type="number"
                        inputMode="numeric"
                        pattern="[1-9][0-9]*"
                        min="1"
                        value={exactCount}
                        onChange={(event) => setExactCounts((current) => ({
                          ...current,
                          [source]: event.target.value,
                        }))}
                        aria-label="Number of candidates to select"
                        aria-invalid={!selectFirstValid}
                        aria-describedby="trainer-select-first-available trainer-select-first-validation"
                        disabled={humanLoopHandoff}
                      />
                      <span className="text-xs text-gray-400">images</span>
                      <button
                        type="submit"
                        className="btn-primary h-9 px-3 text-xs"
                        disabled={humanLoopHandoff || selectionBusy || !selectFirstValid}
                      >
                        Apply
                      </button>
                    </form>
                  <div className="flex flex-wrap items-center gap-2" data-testid="training-bulk-actions">
                    {source === 'app_output' && (
                      <>
                        <button
                          type="button"
                          className="btn-secondary h-9 px-3 text-xs"
                          disabled={humanLoopHandoff || selectionBusy || bulkBusy || report.approvable_images === 0}
                          onClick={() => setBulkConfirmation('approve')}
                        >
                          Approve all reviewed ({report.approvable_images.toLocaleString()})
                        </button>
                        <button
                          type="button"
                          className="btn-ghost h-9 px-3 text-xs"
                          disabled={humanLoopHandoff || selectionBusy || bulkBusy || report.revokable_images === 0}
                          onClick={() => setBulkConfirmation('revoke')}
                        >
                          Revoke approvals ({report.revokable_images.toLocaleString()})
                        </button>
                      </>
                    )}
                    <button
                      type="button"
                      className="btn-secondary h-9 px-3 text-xs"
                      disabled={humanLoopHandoff || selectionBusy || bulkBusy}
                      onClick={() => { void applySelection('all') }}
                    >
                      Select all
                    </button>
                    <button
                      type="button"
                      className="btn-ghost h-9 px-3 text-xs"
                      disabled={humanLoopHandoff || selectionBusy || activeSelected.size === 0}
                      onClick={() => {
                        setSelected((current) => ({ ...current, [source]: new Set() }))
                        setSelectionMessage('Selection cleared for this annotation source.')
                      }}
                    >
                      Clear selection
                    </button>
                    {Array.from(activeSelected).some((id) => (
                      compatibilityById.get(id)?.status === 'incompatible'
                    )) && (
                      <button
                        type="button"
                        className="btn-secondary h-9 px-3 text-xs"
                        onClick={() => {
                          setSelected((current) => ({
                            ...current,
                            [source]: new Set(
                              Array.from(current[source]).filter((id) => (
                                compatibilityById.get(id)?.status !== 'incompatible'
                              )),
                            ),
                          }))
                          setSelectionMessage('Incompatible candidates removed from the local selection.')
                        }}
                      >
                        Remove incompatible
                      </button>
                    )}
                  </div>
                  </div>
                  {source === 'app_output' && bulkConfirmation && report && (
                    <div
                      className="mt-2 rounded-md border border-amber-700/60 bg-amber-950/25 p-3 text-xs text-amber-100"
                      role="alertdialog"
                      aria-label="Confirm bulk training approval"
                    >
                      <p className="font-medium">
                        {bulkConfirmation === 'approve'
                          ? `Approve ${report.approvable_images.toLocaleString()} reviewed Saved App Output image${report.approvable_images === 1 ? '' : 's'} for training?`
                          : `Revoke approval from ${report.revokable_images.toLocaleString()} Saved App Output image${report.revokable_images === 1 ? '' : 's'}?`}
                      </p>
                      <p className="mt-1 text-amber-200/80">
                        {bulkConfirmation === 'approve'
                          ? 'This records explicit approval for the current annotation and class-map digests. It does not select images or start training.'
                          : 'This removes training approval only. Saved annotations and candidate files are not deleted.'}
                      </p>
                      <div className="mt-2 flex flex-wrap gap-2">
                        <button
                          type="button"
                          className="btn-primary h-8 px-3 text-xs"
                          disabled={bulkBusy}
                          onClick={() => { void applyBulkApproval(bulkConfirmation) }}
                        >
                          {bulkBusy ? 'Applying…' : 'Confirm'}
                        </button>
                        <button
                          type="button"
                          className="btn-secondary h-8 px-3 text-xs"
                          disabled={bulkBusy}
                          onClick={() => setBulkConfirmation(null)}
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                  <p id="trainer-select-first-available" className="text-[0.6875rem] text-gray-500">
                    Up to {report.eligible_images.toLocaleString()} candidates; larger values select all available.
                  </p>
                  <p id="trainer-select-first-validation" className="min-h-3 text-[0.6875rem] text-amber-300">
                    {!selectFirstValid && exactCount
                      ? 'Enter a positive whole number.'
                      : <span className="sr-only">Positive whole numbers only.</span>}
                  </p>
                </div>
                <div className="shrink-0 text-left text-xs sm:text-right">
                  <p className="text-gray-400">{report.eligible_images.toLocaleString()} available</p>
                  {activeSelected.size > 0 && (
                    <p className="mt-0.5 font-medium text-blue-200" aria-live="polite">
                      {activeSelected.size.toLocaleString()} selected
                    </p>
                  )}
                </div>
              </div>
              {selectionMessage && <p className="mt-2 text-xs text-gray-300" role="status">{selectionMessage}</p>}
            </div>
          )}
        </div>
      )}

      {actionError && <p className="mt-3 rounded border border-red-700/60 bg-red-900/20 p-2 text-xs text-red-200" role="alert">{actionError}</p>}
      {source === 'source_dataset'
        && report.candidate_images > 0
        && report.eligible_images === 0 && (
          <p className="mt-3 rounded border border-amber-700/60 bg-amber-900/20 p-3 text-sm text-amber-100" role="status">
            Source annotations were found, but none currently pass readiness validation.
          </p>
      )}

      {report.candidate_images === 0 ? (
        <div className="mt-3 rounded-lg border border-gray-700 bg-gray-900/50 p-3 text-sm text-gray-400">
          {source === 'app_output' ? (
            <>
              <p>No Saved App Output annotations are available for training.</p>
              <p className="mt-1">Annotate and save images in the app, or explicitly confirm empty images, to create training candidates.</p>
            </>
          ) : <p>No source annotations were found in the supported dataset formats.</p>}
        </div>
      ) : (
        <div
          ref={candidateViewport}
          className="mt-3 grid min-h-[14.5rem] content-start grid-cols-[repeat(auto-fill,minmax(13.75rem,1fr))] gap-2 overflow-y-auto overflow-x-hidden pr-1 focus-visible:ring-2 focus-visible:ring-blue-400"
          style={{ maxHeight: 'clamp(18rem, 45vh, 25rem)' }}
          tabIndex={0}
          aria-label={`${source === 'app_output' ? 'Saved App Output' : 'Source dataset'} candidates`}
          data-testid="training-candidate-grid"
        >
          {report.items.map((item) => {
            const pending = pendingImageId === item.image_id
            const identity = candidateIdentity(item.rel_path)
            const readinessLabel = source === 'app_output'
              ? item.eligible
                ? item.confirmed_empty ? 'Confirmed empty' : 'Approved'
                : 'Ineligible'
              : item.state === 'selectable'
                ? 'Valid source'
                : item.state === 'selectable_with_warning'
                  ? 'Warning'
                  : 'Ineligible'
            return (
              <article key={item.stable_id} className="relative flex min-h-[14rem] min-w-0 flex-col rounded-md border border-gray-700 bg-gray-900/45 p-2">
                <div className="flex min-w-0 w-full flex-1 flex-col gap-2">
                  <input
                    type="checkbox"
                    className="absolute left-3 top-3 z-10 h-4 w-4 shrink-0 rounded bg-gray-950/80"
                    aria-label={`Select ${identity.filename} in ${identity.context}`}
                    checked={activeSelected.has(item.stable_id)}
                    disabled={!item.selectable || humanLoopHandoff}
                    onChange={() => toggle(item)}
                  />
                  <span className="absolute right-3 top-3 z-10 max-w-[70%] truncate rounded-full bg-gray-950/85 px-2 py-0.5 text-[0.6875rem] text-gray-200">
                    {readinessLabel}
                  </span>
                  <CandidateThumbnail
                    imageId={item.image_id}
                    stableId={item.stable_id}
                    filename={identity.filename}
                  />
                  <div className="min-w-0 flex-1">
                    <p
                      className="truncate text-sm font-medium text-gray-200"
                      title={identity.safeRelativePath}
                    >
                      {identity.filename}
                    </p>
                    <p className="truncate text-[0.6875rem] text-gray-500">{identity.context}</p>
                    <p className="line-clamp-2 text-xs text-gray-400">
                      {source === 'app_output'
                        ? item.eligible
                          ? item.confirmed_empty ? 'Confirmed empty' : 'Approved'
                          : item.reasons[0] ?? 'Explicit approval is required.'
                        : item.state === 'selectable'
                          ? 'Valid source annotation'
                          : item.state === 'selectable_with_warning'
                            ? `Warning — ${item.reasons[0] ?? 'not reviewed in app'}`
                            : `Invalid — ${item.reasons[0] ?? 'readiness validation failed'}`}
                    </p>
                    <div className="mt-1 border-t border-gray-800 pt-1 text-[0.6875rem]">
                      <p className="text-gray-500">
                        Generic readiness: <span className="text-gray-300">{readinessLabel}</span>
                      </p>
                      {(() => {
                        const compatibility = compatibilityById.get(item.stable_id)
                        if (!compatibility) {
                          return <p className="text-gray-500">Model compatibility: Not evaluated</p>
                        }
                        const label = compatibility.status === 'compatible'
                          ? 'Compatible'
                          : compatibility.status === 'compatible_with_warning'
                            ? 'Compatible with warning'
                            : 'Incompatible'
                        const detail = compatibility.provenance === 'EXPLICIT_BOX'
                          ? `${compatibility.explicit_box_count} explicit boxes`
                          : compatibility.provenance === 'DERIVED_FROM_POLYGON'
                            ? `${compatibility.derived_box_count} boxes will be derived from polygons`
                            : compatibility.provenance === 'CONFIRMED_EMPTY'
                              ? 'Confirmed-empty negative image'
                              : compatibility.reasons[0] ?? 'Not compatible with this model'
                        return (
                          <>
                            <p className={
                              compatibility.status === 'incompatible'
                                ? 'text-red-300'
                                : compatibility.status === 'compatible_with_warning'
                                  ? 'text-amber-300'
                                  : 'text-green-300'
                            }>
                              Model compatibility: {label}
                            </p>
                            <p className="line-clamp-2 text-gray-400">{detail}</p>
                          </>
                        )
                      })()}
                    </div>
                    <p className="truncate text-[0.6875rem] text-gray-500">
                      {item.annotation_count} {item.annotation_count === 1 ? 'instance' : 'instances'}
                      {' · '}{item.class_count} {item.class_count === 1 ? 'class' : 'classes'}
                      {' · '}{item.representations.length ? item.representations.map(title).join(', ') : 'No representation'}
                    </p>
                  </div>
                </div>
                {source === 'app_output' && (
                  <div className="mt-auto flex flex-wrap justify-end gap-2 pt-2">
                    {item.eligible || item.approval_state ? (
                      <button type="button" className="btn-secondary px-2.5 py-1.5 text-xs" disabled={pending} onClick={() => { void updateApproval(item) }}>Revoke</button>
                    ) : item.can_confirm_empty ? (
                      <button type="button" className="btn-secondary px-2.5 py-1.5 text-xs" disabled={pending} onClick={() => { void updateApproval(item, 'confirmed_empty') }}>Confirm empty</button>
                    ) : item.can_approve ? (
                      <button type="button" className="btn-secondary px-2.5 py-1.5 text-xs" disabled={pending} onClick={() => { void updateApproval(item, 'approved_for_training') }}>Approve</button>
                    ) : null}
                  </div>
                )}
              </article>
            )
          })}
        </div>
      )}

      {report.total_pages > 1 && (
        <div className="mt-3 flex items-center justify-between gap-3 text-xs text-gray-400">
          <button type="button" className="btn-secondary text-xs" disabled={report.page <= 1} onClick={() => setPages((current) => ({ ...current, [source]: Math.max(1, current[source] - 1) }))}>Previous page</button>
          <span>Page {report.page} of {report.total_pages}</span>
          <button type="button" className="btn-secondary text-xs" disabled={report.page >= report.total_pages} onClick={() => setPages((current) => ({ ...current, [source]: current[source] + 1 }))}>Next page</button>
        </div>
      )}
    </section>
  )
}
