import { useEffect, useMemo, useRef, useState } from 'react'
import ModalShell from './ModalShell'
import { useNavigate } from 'react-router-dom'
import { comparisonBlocker, selectFilteredImages, selectHasUnsavedChanges, useStore } from '../../store'
import { api } from '../../api/client'

interface FilterDialogProps {
  comparing?: boolean
  onClose: () => void
}

export default function FilterDialog({ onClose, comparing }: FilterDialogProps) {
  const navigate = useNavigate()
  const matches = useStore(selectFilteredImages)
  const total = useStore(s => s.images.length)
  const current = useStore(s => s.currentImageId)
  const dirty = useStore(selectHasUnsavedChanges)
  const blocker = useStore(comparisonBlocker)
  const status = useStore(s => s.reviewStatus)
  const version = useStore(s => s.datasetVersion)
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])

  async function compare() {
    const state = useStore.getState()
    if (comparisonBlocker(state) || state.reviewStatus !== 'ready' || !selectFilteredImages(state).length) return
    if (selectHasUnsavedChanges(state)) {
      const token = state.currentImageId === null ? undefined : state.reviewIndexByImageId[state.currentImageId]?.review_token
      if (!dirty || !token || !await state.saveCurrentAnnotations(token)) return
    }
    const latest = useStore.getState()
    if (!mounted.current || latest.datasetVersion !== state.datasetVersion || latest.currentImageId !== state.currentImageId
        || comparisonBlocker(latest) || selectHasUnsavedChanges(latest)) return
    onClose()
    navigate('/compare')
  }

  const sourceLabels = useStore((s) => s.sourceLabels)
  const filters = useStore((s) => s.reviewFilters)
  const reviewIndexByImageId = useStore((s) => s.reviewIndexByImageId)
  const setReviewFilters = useStore((s) => s.setReviewFilters)
  const resetReviewFilters = useStore((s) => s.resetReviewFilters)
  const loadReviewIndex = useStore((s) => s.loadReviewIndex)
  const [countLabels, setCountLabels] = useState<string[]>([])

  useEffect(() => {
    if (status === 'idle') void loadReviewIndex()
  }, [loadReviewIndex, status])

  useEffect(() => {
    let cancelled = false
    setCountLabels([])
    ;(async () => {
      try {
        const data = await api.getClassCounts()
        if (cancelled) return
        const labels = (data.counts || [])
          .filter((item) => Number(item.count ?? 0) > 0)
          .map((item) => String(item.label ?? '').trim())
          .filter(Boolean)
        setCountLabels(labels)
      } catch {
        if (!cancelled) setCountLabels([])
      }
    })()
    return () => {
      cancelled = true
    }
  }, [version])

  const indexed = status === 'ready' || status === 'refreshing'
  const stats = useMemo(() => {
    const values = Object.values(reviewIndexByImageId)
    const unresolved = values.filter((v) => v.has_unresolved_review).length
    const needsReview = values.filter((v) => v.has_needs_review).length
    return { total: values.length, unresolved, needsReview }
  }, [reviewIndexByImageId])

  const classOptions = useMemo(() => {
    const out: string[] = []
    const seen = new Set<string>()
    const severityTokens = new Set(['low', 'medium', 'high', 'unknown'])

    const push = (raw: unknown) => {
      const text = String(raw ?? '').trim()
      if (!text) return
      // Keep class filter strictly class-oriented.
      if (severityTokens.has(text.toLowerCase())) return
      if (seen.has(text)) return
      seen.add(text)
      out.push(text)
    }

    for (const summary of Object.values(reviewIndexByImageId)) {
      for (const label of summary?.labels || []) push(label)
    }
    for (const label of sourceLabels) push(label)
    for (const label of countLabels) push(label)
    if (filters.classLabel !== '__all__') push(filters.classLabel)

    return out
  }, [reviewIndexByImageId, sourceLabels, countLabels, filters.classLabel])

  return (
    <ModalShell
      title="Image Filters"
      onClose={onClose}
      containFocus
      widthClass="w-[min(460px,96vw)]"
      footer={(
        <>
          <button
            type="button"
            className="btn-secondary text-xs px-3 py-1.5"
            onClick={() => resetReviewFilters()}
          >
            Reset
          </button>
          <button
            type="button"
            className="btn-primary text-xs px-3 py-1.5"
            onClick={onClose}
          >
            Apply
          </button>
        </>
      )}
    >
      <div className="space-y-3">
        <div className="grid grid-cols-3 gap-2 text-xs">
          <div className="rounded border border-gray-700 bg-gray-900/60 px-2 py-1.5">
            <p className="text-gray-300">Indexed</p>
            <p className="text-gray-200 tabular-nums">{indexed ? stats.total : '—'}</p>
          </div>
          <div className="rounded border border-red-900/50 bg-red-950/20 px-2 py-1.5">
            <p className="text-red-300">Unresolved</p>
            <p className="text-red-200 tabular-nums">{indexed ? stats.unresolved : '—'}</p>
          </div>
          <div className="rounded border border-amber-900/40 bg-amber-950/20 px-2 py-1.5">
            <p className="text-amber-300">Needs review</p>
            <p className="text-amber-200 tabular-nums">{indexed ? stats.needsReview : '—'}</p>
          </div>
        </div>

        <label className="block text-xs text-gray-300">
          Filename or relative path
          <input className="input mt-1 text-xs" type="search" value={filters.search}
            placeholder="Search images" onChange={e => setReviewFilters({ search: e.target.value })} />
        </label>
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label className="text-xs text-gray-300" htmlFor="filter-classLabel">Class</label>
            <select id="filter-classLabel"
              className="input mt-1 text-xs"
              value={filters.classLabel}
              onChange={(e) => setReviewFilters({ classLabel: e.target.value })}
            >
              <option value="__all__">All classes</option>
              {classOptions.map((label) => (
                <option key={label} value={label}>
                  {label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="text-xs text-gray-300" htmlFor="filter-reviewStatus">Review status</label>
            <select id="filter-reviewStatus"
              className="input mt-1 text-xs"
              value={filters.reviewStatus}
              onChange={(e) =>
                setReviewFilters({
                  reviewStatus: e.target.value as 'all' | 'needs_review' | 'unresolved' | 'reviewed',
                })}
            >
              <option value="all">All</option>
              <option value="needs_review">Needs review</option>
              <option value="unresolved">Unreviewed only</option>
              <option value="reviewed">Reviewed</option>
            </select>
          </div>

          <div>
            <label className="text-xs text-gray-300" htmlFor="filter-severity">Severity</label>
            <select id="filter-severity"
              className="input mt-1 text-xs"
              value={filters.severity}
              onChange={(e) =>
                setReviewFilters({
                  severity: e.target.value as 'all' | 'unknown' | 'low' | 'medium' | 'high',
                })}
            >
              <option value="all">All</option>
              <option value="unknown">unknown</option>
              <option value="low">low</option>
              <option value="medium">medium</option>
              <option value="high">high</option>
            </select>
          </div>

          <div>
            <label className="text-xs text-gray-300" htmlFor="filter-confidence">Confidence</label>
            <select id="filter-confidence"
              className="input mt-1 text-xs"
              value={filters.confidence}
              onChange={(e) =>
                setReviewFilters({
                  confidence: e.target.value as 'all' | 'unknown' | 'low' | 'medium' | 'high',
                })}
            >
              <option value="all">All</option>
              <option value="unknown">unknown</option>
              <option value="low">low</option>
              <option value="medium">medium</option>
              <option value="high">high</option>
            </select>
          </div>
        </div>
        <p className="text-xs text-gray-400">
          Filters apply to the whole image. Different shapes can match different criteria.
        </p>
        <div role="status" className="text-sm text-gray-200">
          {status === 'ready' ? <>
            <strong>{matches.length} of {total} images</strong>
            {!matches.length ? ' · No matches' : current !== null && !matches.some(i => i.id === current)
              ? ' · Current image outside filters' : ''}
          </> : status === 'error' ? <>Index unavailable. <button className="btn-secondary text-xs" onClick={() => void loadReviewIndex()}>Retry</button></>
            : 'Indexing images…'}
        </div>
        {!comparing && <>
          {blocker && <p className="text-xs text-amber-200">{blocker}</p>}
          <button type="button" className="btn-secondary w-full text-sm disabled:opacity-50"
            disabled={Boolean(blocker) || status !== 'ready' || !matches.length} onClick={() => void compare()}>
            {dirty ? 'Save & Compare' : 'Compare matching images'}
          </button>
        </>}
      </div>
    </ModalShell>
  )
}
