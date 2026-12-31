import ApprovalProgress, { type ApprovalProgressState } from './ApprovalProgress'
import { useEffect, useRef, useState } from 'react'
import { api, type TrainerCandidate, type TrainerCandidateScan } from '../../api/client'

// Candidate thumbnail and path presentation adapted directly from PR #1.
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
  scope,
  scanId,
}: {
  imageId: number
  stableId: string
  filename: string
  scope?: string
  scanId?: string
}) {
  const [failed, setFailed] = useState(false)

  return (
    <div className="relative h-32 w-full overflow-hidden rounded-md border border-gray-700 bg-gray-800">
      {!failed && (
        <img
          src={scope ? api.getTrainerThumbnailUrl(imageId, scope, stableId, scanId) : api.getThumbnailUrl(imageId, stableId)}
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

const PAGE_SIZE = 25
export function isHeldOutCandidate(path: string) {
  return path.toLowerCase().replace(/\\/g, '/').split('/').slice(0, -1)
    .some(part => part === 'test' || part === 'testing')
}
export function isTrainingExcluded(row: TrainerCandidate) {
  return row.partition_role === 'test' || row.partition_role === 'excluded' || isHeldOutCandidate(row.normalized_rel_path)
}
const canApprove = (row: TrainerCandidate) => !isTrainingExcluded(row) &&
  typeof row.image_id === 'number' && Boolean(row.current_raw_identity) &&
  ['requires_adoption', 'stale', 'awaiting_approval'].includes(row.state ?? '') &&
  ['empty', 'nonempty'].includes(row.annotation_mode ?? '') && row.reason_code !== 'review_required'
const canRevoke = (row: TrainerCandidate) => !isTrainingExcluded(row) && typeof row.image_id === 'number' &&
  Boolean(row.current_raw_identity && row.approval_state)
const readiness = (row: TrainerCandidate, prepared: boolean) => {
  if (row.partition_role === 'test') return 'Frozen test'
  if (row.partition_role === 'excluded') return 'Excluded by partition'
  if (isTrainingExcluded(row)) return 'Test folder'
  if (prepared) return 'Prepared'
  if (row.eligible) return row.approval_state === 'confirmed_empty' ? 'Confirmed empty' : 'Approved'
  if (row.reason_code === 'legacy_content_reapproval_required') return 'Needs reapproval'
  if (row.state === 'requires_adoption') return 'Needs adoption'
  if (row.state === 'awaiting_approval') return 'Needs approval'
  if (row.state === 'stale') return 'Stale'
  return 'Ineligible'
}

type Action = { kind: 'approve' | 'revoke'; rows: TrainerCandidate[] }

export default function TrainingDataPanel({ rows, prepared, scope, selected, disabled, loading, error,
  onToggle, onSelect, onApproval, onBusyChange, maxImages, scan, complete, partialReady, modernPreview, batchApprovalBinding, onCancel, onResume, onFullRescan }: {
  rows: TrainerCandidate[] | undefined; prepared: boolean; scope: string; selected: Record<string, string>;
  disabled: boolean; loading: boolean; error: string;
  scan: TrainerCandidateScan | null; complete: boolean; partialReady: boolean; modernPreview: boolean;
  batchApprovalBinding?: string;
  onCancel: () => void; onResume: () => void; onFullRescan: () => void;
  onToggle: (id: string, value: boolean) => void; onSelect: (mode: 'first' | 'all' | 'clear', count?: number) => void;
  onApproval: () => Promise<void>; onBusyChange: (busy: boolean) => void; maxImages?: number
}) {
  const [page, setPage] = useState(1)
  const [selectionTarget, setSelectionTarget] = useState<{ id: string; page: number } | null>(null)
  const [exactCount, setExactCount] = useState('20')
  const [approvalCount, setApprovalCount] = useState('20')
  const [action, setAction] = useState<Action | null>(null)
  const [confirmEmpty, setConfirmEmpty] = useState(false)
  const [busy, setBusy] = useState(false)
  const [lastResult, setLastResult] = useState<{ kind: Action['kind']; completed: number; total: number; refreshed: boolean } | null>(null)
  const [approvalError, setApprovalError] = useState('')
  const [progress, setProgress] = useState<ApprovalProgressState | null>(null)
  const request = useRef<AbortController | null>(null)
  const candidateViewport = useRef<HTMLDivElement | null>(null)
  const confirmation = useRef<HTMLDivElement | null>(null)
  useEffect(() => () => { request.current?.abort(); onBusyChange(false) }, [onBusyChange])
  const all = rows ?? []
  // The checked count may be ahead of the ordered, published gallery rows.
  // Never use it to authorize selection or preparation.
  const checked = scan ? Math.min(scan.total, Math.max(scan.processed, scan.checked ?? scan.processed)) : 0
  const scanLabel = scan?.phase === 'serial_fallback' ? 'Continuing with a single worker...'
    : scan?.phase === 'finalizing' || (scan && scan.processed === scan.total) ? 'Finalizing candidate index...'
    : scan?.phase === 'parallel' && scan.workers && scan.workers > 1 ? `Checking dataset with ${scan.workers} workers...`
    : 'Checking dataset approvals...'

  const eligible = all.filter(row => row.eligible === true && !isTrainingExcluded(row))
  const selectedCount = eligible.filter(row => Boolean(selected[row.stable_image_id])).length
  const approvable = prepared ? [] : all.filter(canApprove)
  const legacyCount = approvable.filter(row => row.reason_code === 'legacy_content_reapproval_required').length
  const trainingRows = all.filter(row => !isTrainingExcluded(row))
  const blockedCount = trainingRows.filter(row => !row.eligible && !canApprove(row)).length
  const partitionExcluded = all.filter(row => row.partition_role === 'excluded').length
  const heldOutCount = all.length - trainingRows.length - partitionExcluded
  const confirmedEmptyCount = eligible.filter(row => row.approval_state === 'confirmed_empty').length
  const staleCount = trainingRows.filter(row => row.state === 'stale').length
  const countsArePartial = !prepared && (!complete || loading || Boolean(error))

  const revocable = prepared ? [] : all.filter(canRevoke)
  const pages = Math.ceil(all.length / PAGE_SIZE)
  const currentPage = Math.min(page, Math.max(1, pages))
  const shown = all.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE)
  const validCount = /^[1-9]\d*$/.test(exactCount) && Number.isSafeInteger(Number(exactCount))
  const validApprovalCount = /^[1-9]\d*$/.test(approvalCount) && Number.isSafeInteger(Number(approvalCount))
  const nextApprovalCount = validApprovalCount ? Math.min(Number(approvalCount), approvable.length) : 0
  const browseLocked = disabled || busy
  const selectionLocked = browseLocked || Boolean(error) || (loading && !partialReady)
  const locked = selectionLocked || loading || !complete
  const partial = modernPreview && !prepared && !complete
  const empties = action?.kind === 'approve' ? action.rows.filter(row => row.annotation_mode === 'empty').length : 0
  useEffect(() => { candidateViewport.current?.scrollTo({ top: 0 }) }, [currentPage])
  // A bulk selection may begin on a later page (for example after test
  // folders). Reveal its first card even if the same subset was reapplied.
  useEffect(() => {
    if (!selectionTarget || selectionTarget.page !== currentPage) return
    const viewport = candidateViewport.current
    const card = viewport?.querySelector<HTMLElement>(
      '[data-candidate-id="' + CSS.escape(selectionTarget.id) + '"]')
    if (viewport && card) {
      viewport.scrollTop = Math.max(0, viewport.scrollTop +
        card.getBoundingClientRect().top - viewport.getBoundingClientRect().top)
      card.scrollIntoView({ block: 'nearest', inline: 'nearest' })
    }
    setSelectionTarget(null)
  }, [selectionTarget, currentPage])
  // A fresh inventory invalidates any open confirmation, but never silently approves anything.
  useEffect(() => { setAction(null); setConfirmEmpty(false) }, [rows])
  useEffect(() => { if (action) confirmation.current?.scrollIntoView({ block: 'nearest' }) }, [action])

  function applySelection(mode: 'first' | 'all', count?: number) {
    if (selectionLocked || !eligible.length ||
        (mode === 'first' && (!Number.isSafeInteger(count) || count! < 1))) return
    const first = eligible[0]
    const firstIndex = all.findIndex(row => row.stable_image_id === first.stable_image_id)
    onSelect(mode, count)
    if (firstIndex >= 0) {
      const firstPage = Math.floor(firstIndex / PAGE_SIZE) + 1
      setPage(firstPage)
      setSelectionTarget({ id: first.stable_image_id, page: firstPage })
    }
  }

  function chooseAction(kind: Action['kind'], items: TrainerCandidate[]) {
    setAction({ kind, rows: items })
    setConfirmEmpty(false)
    setLastResult(null)
    setApprovalError('')
  }

  async function applyAction() {
    if (!action || locked || (empties > 0 && !confirmEmpty)) return
    const reviewed = action
    const controller = new AbortController()
    request.current?.abort()
    request.current = controller
    setAction(null)
    setBusy(true)
    onBusyChange(true)
    setLastResult(null)
    setApprovalError('')
    let completed = 0
    let failures = 0
    const updateProgress = (refreshing=false) => setProgress({kind:reviewed.kind,total:reviewed.rows.length,completed,failed:failures,refreshing})
    updateProgress()
    const reasons: string[] = []
    function reportFailure(error: unknown) {
      const problem = error as { friendlyMessage?: string; message?: string }
      const reason = problem?.friendlyMessage || problem?.message || 'Approval could not be verified.'
      if (!reasons.includes(reason) && reasons.length < 3) reasons.push(reason)
    }
    function assertApproved(actual: TrainerCandidate, expected: TrainerCandidate) {
      if (!actual.eligible || actual.state !== 'approved' || actual.stable_image_id !== expected.stable_image_id ||
          actual.current_raw_identity !== expected.current_raw_identity ||
          actual.approved_identity !== expected.current_raw_identity ||
          actual.approval_state !== (expected.annotation_mode === 'empty' ? 'confirmed_empty' : 'approved_for_training'))
        throw new Error('The saved approval did not match the reviewed image.')
    }
    try {
      if (reviewed.kind === 'approve' && batchApprovalBinding) {
        for (let offset = 0; offset < reviewed.rows.length; offset += 20) {
          if (controller.signal.aborted) return
          const batch = reviewed.rows.slice(offset, offset + 20)
          const result = await api.approveReviewedTrainerOutput(scope, batchApprovalBinding, batch)
          if (controller.signal.aborted) return
          const returned = new Set<string>()
          // Count only a verified success with the exact requested identity.
          for (const actual of result.items) {
            const expected = batch.find(row => row.stable_image_id === actual.stable_image_id)
            if (!expected || returned.has(actual.stable_image_id)) throw new Error('Unexpected approval response.')
            assertApproved(actual, expected)
            returned.add(actual.stable_image_id)
            completed++
          }
          for (const failure of result.failed) {
            if (!batch.some(row => row.stable_image_id === failure.stable_image_id) || returned.has(failure.stable_image_id))
              throw new Error('Unexpected approval response.')
            returned.add(failure.stable_image_id)
            failures++
            reportFailure({ message: failure.message || failure.code })
          }
          if (returned.size !== batch.length) throw new Error('Incomplete approval response.')
          updateProgress()
        }
      } else {
        for (const row of reviewed.rows) {
          if (controller.signal.aborted) return
          try {
            const identity = row.current_raw_identity!
            if (reviewed.kind === 'approve') {
              if (row.state === 'requires_adoption' || row.state === 'stale') {
                const adopted = await api.adoptTrainerOutput(scope, row.image_id!, identity)
                if (adopted.stable_image_id !== row.stable_image_id || adopted.adopted_identity !== identity)
                  throw new Error('The reviewed image could not be adopted.')
              }
              if (controller.signal.aborted) return
              assertApproved(await api.approveTrainerOutput(scope, row.image_id!, identity, row.annotation_mode === 'empty'), row)
            } else {
              const revoked = await api.revokeTrainerOutput(scope, row.image_id!, identity)
              if (revoked.stable_image_id !== row.stable_image_id || revoked.eligible || revoked.approval_state)
                throw new Error('Revocation could not be verified.')
            }
            completed++
          } catch (error) {
            failures++
            reportFailure(error)
            // Avoid hundreds of identical failing requests after a systemic error.
            if (completed === 0 && failures >= 3) break
          }
          updateProgress()
        }
      }
    } catch (error) {
      reportFailure(error)
    } finally {
      if (!controller.signal.aborted) {
        const unverified = reviewed.rows.length - completed - failures
        if (failures || unverified || reasons.length)
          setApprovalError(`${failures} failed; ${Math.max(0, unverified)} not verified. ${reasons.join(' ')}`)
        updateProgress(true)
        let refreshed = false
        try {
          await onApproval()
          refreshed = true
        } catch (error) {
          reportFailure(error)
          setApprovalError(reasons.join(' '))
        } finally {
          if (!controller.signal.aborted) {
            setLastResult({ kind: reviewed.kind, completed, total: reviewed.rows.length, refreshed })
            setProgress(null)
            setBusy(false)
            onBusyChange(false)
            setConfirmEmpty(false)
          }
        }
      }
    }
  }

  return <>
    {error && <p role="alert" className="mt-3 rounded border border-red-700/60 bg-red-900/20 p-2 text-sm text-red-200">{error}</p>}
    {loading && <div role="region" aria-label="Dataset loading progress" className="mt-3 space-y-2 rounded-md border border-gray-700 bg-gray-900/35 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p role="status" className="text-sm text-gray-300">{scanLabel}</p>
        <div className="flex items-center gap-3">
          {scan && <span className="text-xs tabular-nums text-gray-300">{checked.toLocaleString()} / {scan.total.toLocaleString()} images{scan.checked !== undefined ? ' checked' : ''}</span>}
          {modernPreview && <button type="button" className="btn-secondary text-xs" onClick={onCancel}>Cancel scan</button>}
        </div>
      </div>
      {scan && <progress aria-label="Images checked" className="h-1.5 w-full accent-blue-500" max={Math.max(1, scan.total)} value={checked} />}
      {scan && <p className="text-xs text-gray-400">{scan.candidate_count.toLocaleString()} candidates found · {scan.reused.toLocaleString()} reused identities{scan.workers ? ' · ' + scan.workers + (scan.workers === 1 ? ' worker' : ' workers') : ''}. {checked > scan.processed ? 'Publishing checked candidates in order. ' : ''}Select loaded images while the scan continues; bulk selection waits for completion.</p>}
    </div>}
    {partial && !loading && !error && rows && <div className="mt-3 flex items-center justify-between gap-2 rounded border border-gray-700 p-2 text-xs text-gray-400">
      <span>Partial index. Resume to load the remaining candidates.</span>
      <button type="button" className="btn-secondary text-xs" disabled={disabled || busy} onClick={onResume}>Resume scan</button>
    </div>}
    {modernPreview && !prepared && !loading && <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
      <p className="text-xs text-gray-400">{complete && scan
        ? `Readiness index · ${scan.reused.toLocaleString()} unchanged identities reused${scan.workers ? ' · ' + scan.workers + (scan.workers === 1 ? ' worker' : ' workers') : ''}. Selected images and approvals are verified again before preparation.`
        : 'A full rescan checks all current annotation identities again.'}</p>
      <button type="button" className="btn-ghost text-xs" disabled={disabled || busy}
        title="Rebuild the readiness index without reusing saved identities" onClick={onFullRescan}>Full rescan</button>
    </div>}
    {rows && all.length > 0 && <>
      <div className="mt-3 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h3 className="text-sm font-semibold text-gray-200">Training candidates</h3>
        <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs tabular-nums text-gray-400">
          <span>{trainingRows.length.toLocaleString()} {countsArePartial ? 'loaded ' : ''}training candidates</span>
          {heldOutCount > 0 && <span>{heldOutCount.toLocaleString()} held-out test images</span>}
          {partitionExcluded > 0 && <span>{partitionExcluded.toLocaleString()} excluded by partition</span>}
        </div>
      </div>
      {complete && !prepared && legacyCount > 0 && <div role="status" className="mt-3 rounded-md border border-gray-600 bg-gray-900/35 p-3 text-xs text-gray-300">
        <p className="font-medium text-gray-100">{legacyCount.toLocaleString()} images need reapproval</p>
        <p className="mt-1">These images have older Trainer metadata. Confirm approval of reviewed annotations to bind their current saved contents to the new format. Test images remain excluded.</p>
      </div>}
      {complete && !prepared && !legacyCount && !eligible.length && <p className="mt-3 text-xs text-gray-300">
        {approvable.length ? 'No approved training candidates yet. Approve reviewed images first.' : 'No images are ready for approval or selection. Check the readiness reasons on the candidate cards.'}
      </p>}
      <div className="mt-2 space-y-2">
        {!prepared && <section aria-label="Annotation approval" className="rounded-md bg-gray-900/35 px-3 py-2.5 space-y-2">
          <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
            <h4 className="text-sm font-semibold text-blue-300">Annotation approval</h4>
            <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 text-xs tabular-nums" aria-live="polite" aria-atomic="true">
              <span className="font-medium text-emerald-300">{eligible.length.toLocaleString()} approved</span>
              <span className="text-amber-200">{approvable.length.toLocaleString()} awaiting approval</span>
              {blockedCount > 0 && <span className="text-gray-400">{blockedCount.toLocaleString()} blocked</span>}
            </div>
          </div>
          {trainingRows.length > 0 && <progress aria-label="Dataset approval coverage" max={trainingRows.length} value={eligible.length}
            className="block h-1.5 w-full accent-emerald-500" title="Currently approved training candidates, including confirmed empty images" />}
          <div className="flex flex-wrap items-center gap-x-2 gap-y-2" data-testid="training-approval-actions">
            <label className="text-xs text-gray-300" htmlFor="trainer-approve-next">Approve next</label>
            <input id="trainer-approve-next" className="input h-9 w-20 px-2 text-xs [appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none"
              type="number" inputMode="numeric" min="1" value={approvalCount} aria-label="Number of candidates to approve"
              aria-invalid={!validApprovalCount} disabled={locked} onChange={event => setApprovalCount(event.target.value)} />
            <button type="button" className="btn-secondary h-9 px-3 text-xs" disabled={locked || !validApprovalCount || !approvable.length}
              onClick={() => chooseAction('approve', approvable.slice(0, nextApprovalCount))}>Approve</button>
            <button type="button" className="btn-secondary h-9 px-3 text-xs" disabled={locked || !approvable.length}
              onClick={() => chooseAction('approve', approvable)}>Approve all ({approvable.length.toLocaleString()})</button>
            <button type="button" className="btn-ghost h-9 px-3 text-xs" disabled={locked || !revocable.length}
              title="Revoke saved approval records, including any revocable stale records"
              onClick={() => chooseAction('revoke', revocable)}>Revoke all ({revocable.length.toLocaleString()})</button>
          </div>
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 text-xs text-gray-400">
            <p>Approvals are saved across sessions and training experiments.</p>
            <span className="tabular-nums">Annotated: {trainingRows.filter(row => (row.annotation_count ?? 0) > 0).length.toLocaleString()}</span>
            <span className="tabular-nums">Confirmed empty: {confirmedEmptyCount.toLocaleString()}</span>
            {staleCount > 0 && <span className="tabular-nums">Stale: {staleCount.toLocaleString()}</span>}
          </div>
          {countsArePartial && <p className="text-xs text-gray-400">Counts reflect loaded candidates; approval waits for the completed readiness scan.</p>}
          {!validApprovalCount && approvalCount && <p className="text-xs text-amber-300">Enter a positive whole number to approve.</p>}
          {validApprovalCount && Number(approvalCount) > approvable.length && approvable.length > 0 &&
            <p className="text-xs text-gray-400">Only {approvable.length.toLocaleString()} candidates await approval; the request will be limited to those images.</p>}
          {revocable.length !== eligible.length && <p className="text-xs text-gray-400">Revocation counts saved, revocable records, which may include stale approvals.</p>}
          {action && <div ref={confirmation} className="mt-3 rounded-md border border-amber-700/60 bg-amber-950/25 p-3 text-sm text-amber-100"
            role="alertdialog" aria-label="Confirm training approval change">
            <p className="font-medium">{action.kind === 'approve'
              ? `Approve ${action.rows.length} reviewed Saved App Output image(s) for training?`
              : `Revoke approval from ${action.rows.length} Saved App Output image(s)?`}</p>
            <p className="mt-1 text-xs">{action.kind === 'approve'
              ? 'Confirm that you have reviewed these annotations. Approval binds their current saved contents; it does not select images or start training.'
              : 'This removes training approval only. Saved annotations are not deleted.'}</p>
            {action.kind === 'approve' && action.rows.some(row => row.reason_code === 'legacy_content_reapproval_required') &&
              <p className="mt-1 text-xs">Older Trainer content and approval records for these images will be replaced with current identity-bound records. Saved images and annotations are not changed.</p>}
            {empties > 0 && <label className="mt-2 flex gap-2 text-xs"><input type="checkbox" checked={confirmEmpty}
              onChange={event => setConfirmEmpty(event.target.checked)} />I confirm {empties} selected images intentionally contain no annotations.</label>}
            <div className="mt-2 flex gap-2">
              <button type="button" className="btn-primary h-9 px-3 text-xs" disabled={locked || (empties > 0 && !confirmEmpty)}
                onClick={() => { void applyAction() }}>{action.kind === 'approve' ? 'Confirm approval' : 'Confirm revocation'}</button>
              <button type="button" className="btn-secondary h-9 px-3 text-xs" onClick={() => setAction(null)}>Cancel</button>
            </div>
          </div>}
          {progress && <ApprovalProgress state={progress}/>}
          {lastResult && <p role="status" className="mt-2 flex flex-wrap items-baseline gap-x-2 gap-y-1 text-xs text-gray-300">
            {lastResult.completed === lastResult.total && lastResult.kind === 'approve'
              ? <span className="font-medium text-emerald-300">{lastResult.completed.toLocaleString()} newly approved</span>
              : <span>{lastResult.completed.toLocaleString()} of {lastResult.total.toLocaleString()} {lastResult.kind === 'approve' ? 'approvals' : 'revocations'} verified.</span>}
            {lastResult.refreshed && !countsArePartial && !busy && <span className="text-gray-400">{eligible.length.toLocaleString()} total approved</span>}
          </p>}
          {approvalError && <p role="alert" className="mt-2 rounded-md border border-amber-700/60 bg-amber-950/25 p-2 text-sm text-amber-100">{approvalError}</p>}
        </section>}
        <section aria-label="Training image selection" className="rounded-md bg-gray-900/35 px-3 py-2.5 space-y-2">
          <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
            <h4 className="text-sm font-semibold text-blue-300">Training image selection</h4>
            <p className="font-semibold text-blue-200 text-sm tabular-nums" aria-live="polite" aria-atomic="true">{selectedCount.toLocaleString()} of {eligible.length.toLocaleString()} selected</p>
          </div>
          <div className="flex flex-wrap items-center gap-2" data-testid="training-subset-actions">
            <label className="text-xs text-gray-300" htmlFor="trainer-select-first">Select first</label>
            <input id="trainer-select-first" className="input h-9 w-20 px-2 text-xs [appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none"
              type="number" inputMode="numeric" min="1" value={exactCount} aria-label="Number of candidates to select"
              aria-invalid={!validCount} disabled={selectionLocked} onChange={event => setExactCount(event.target.value)} />
            <button type="button" className="btn-primary h-9 px-3 text-xs" disabled={selectionLocked || !validCount || !eligible.length || (!complete && Number(exactCount) > eligible.length)}
              onClick={() => applySelection('first', Number(exactCount))}>Apply</button>
            <button type="button" className="btn-secondary h-9 px-3 text-xs" disabled={locked || !eligible.length}
              onClick={() => applySelection('all')}>Select all</button>
            <button type="button" className="btn-ghost h-9 px-3 text-xs" disabled={selectionLocked || !selectedCount}
              onClick={() => onSelect('clear')}>Clear selection</button>
          </div>
          <p className="text-xs text-gray-400">Selection applies only to the current training experiment.</p>
          {(busy || error || !eligible.length || partial || validCount && Number(exactCount) > eligible.length) &&
            <p className="text-xs text-gray-400">{busy ? 'Wait for approval verification and readiness refresh to finish.'
              : error ? 'Refresh readiness before selecting images.'
              : !eligible.length ? 'Select first becomes available after images are approved and verified.'
              : partial ? `First ${eligible.length.toLocaleString()} eligible candidates are loaded so far.`
              : `Up to ${eligible.length.toLocaleString()} candidates; larger values select all available.`}</p>}
          {!validCount && exactCount && <p className="text-xs text-amber-300">Enter a positive whole number.</p>}
          {maxImages !== undefined && selectedCount > maxImages && <p className="text-xs text-amber-200">The selected execution profile currently accepts up to {maxImages} images per run.</p>}
        </section>
      </div>
      <div ref={candidateViewport} className="mt-3 grid min-h-[14.5rem] content-start grid-cols-[repeat(auto-fill,minmax(min(13.75rem,100%),1fr))] gap-2 overflow-y-auto overflow-x-hidden pr-1 focus-visible:ring-2 focus-visible:ring-blue-400"
        style={{ maxHeight: 'clamp(18rem, 45vh, 25rem)' }} tabIndex={0}
        aria-label={prepared ? 'Prepared dataset candidates' : 'Saved App Output candidates'} data-testid="training-candidate-grid">
        {shown.map(row => {
          const identity = candidateIdentity(row.normalized_rel_path)
          const status = readiness(row, prepared)
          const statusLabel = row.readiness_cached && !prepared ? status + " (cached)" : status
          const selectable = row.eligible === true && !isTrainingExcluded(row)
          const selectedRow = selectable && Boolean(selected[row.stable_image_id])
          return <article aria-label={row.normalized_rel_path} key={row.stable_image_id} data-candidate-id={row.stable_image_id}
            className={`relative flex min-h-[14rem] min-w-0 flex-col rounded-md border bg-gray-900/45 p-2 ${selectedRow ? 'border-blue-500' : 'border-gray-700'}`}>
            <div className="flex min-w-0 w-full flex-1 flex-col gap-2">
              <input type="checkbox" className="absolute left-3 top-3 z-10 h-4 w-4 shrink-0 rounded bg-gray-950/80"
                aria-label={`Select ${row.normalized_rel_path}`} checked={selectedRow} disabled={selectionLocked || !selectable}
                onChange={event => onToggle(row.stable_image_id, event.target.checked)} />
              <span className="absolute right-3 top-3 z-10 max-w-[70%] truncate rounded-full bg-gray-950/85 px-2 py-0.5 text-xs text-gray-200" title={statusLabel}>{statusLabel}</span>
              {typeof row.image_id === 'number' ? <CandidateThumbnail key={row.stable_image_id + ":" + (scan?.scan_id ?? "")} imageId={row.image_id} stableId={row.stable_image_id} filename={identity.filename} scope={modernPreview ? scope : undefined} scanId={scan?.scan_id} />
                : <div className="flex h-32 items-center justify-center rounded-md border border-gray-700 bg-gray-800 text-xs text-gray-400">Preview unavailable</div>}
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium text-gray-200" title={identity.safeRelativePath}>{identity.filename}</p>
                <p className="truncate text-xs text-gray-500">{identity.context}</p>
                <p className="line-clamp-2 text-xs text-gray-400">{selectable ? status : isTrainingExcluded(row)
                  ? row.partition_role ? 'Reserved by frozen partition' : 'Excluded by test-folder name' : row.reason_code === 'legacy_content_reapproval_required'
                    ? 'Older Trainer metadata; confirm current approval.' : row.reason_code?.replace(/_/g, ' ') ?? 'Explicit approval is required.'}</p>
                <div className="mt-1 border-t border-gray-800 pt-1 text-xs">
                  <p className="text-gray-500">Generic readiness: <span className="text-gray-300">{statusLabel}</span></p>
                  <p className="text-gray-500">Model compatibility: Checked during preparation</p>
                </div>
                {row.annotation_count != null && <p className="mt-1 truncate text-xs text-gray-500">{row.annotation_count} {row.annotation_count === 1 ? 'instance' : 'instances'}</p>}
              </div>
            </div>
            {!prepared && (canApprove(row) || canRevoke(row)) && <div className="mt-auto flex flex-wrap justify-end gap-2 pt-2">
              {canRevoke(row) && <button type="button" className="btn-secondary px-2.5 py-1.5 text-xs" disabled={locked}
                onClick={() => chooseAction('revoke', [row])}>Revoke</button>}
              {canApprove(row) && <button type="button" className="btn-secondary px-2.5 py-1.5 text-xs" disabled={locked}
                onClick={() => chooseAction('approve', [row])}>{row.annotation_mode === 'empty' ? 'Confirm empty' : 'Approve'}</button>}
            </div>}
          </article>
        })}
      </div>
      {pages > 1 && <div className="mt-3 flex items-center justify-between gap-3 text-xs text-gray-400">
        <button type="button" className="btn-secondary text-xs" disabled={browseLocked || currentPage <= 1} onClick={() => setPage(currentPage - 1)}>Previous page</button>
        <span>Page {currentPage} of {pages}</span>
        <button type="button" className="btn-secondary text-xs" disabled={browseLocked || currentPage >= pages} onClick={() => setPage(currentPage + 1)}>Next page</button>
      </div>}
    </>}
    {rows && !all.length && !loading && !error && <div className="mt-3 rounded-lg border border-gray-700 bg-gray-900/50 p-3 text-sm text-gray-400">
      <p>{prepared ? 'No prepared dataset images are available.' : 'No Saved App Output annotations are available for training.'}</p>
      {!prepared && <p className="mt-1">Annotate and save images in the app, or import existing source annotations to review.</p>}
    </div>}
  </>
}
