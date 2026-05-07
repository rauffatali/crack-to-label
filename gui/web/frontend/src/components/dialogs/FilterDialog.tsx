import { useEffect, useMemo, useState } from 'react'
import ModalShell from './ModalShell'
import { useStore } from '../../store'
import { api } from '../../api/client'

interface FilterDialogProps {
  onClose: () => void
}

export default function FilterDialog({ onClose }: FilterDialogProps) {
  const sourceLabels = useStore((s) => s.sourceLabels)
  const filters = useStore((s) => s.reviewFilters)
  const reviewIndexByImageId = useStore((s) => s.reviewIndexByImageId)
  const setReviewFilters = useStore((s) => s.setReviewFilters)
  const resetReviewFilters = useStore((s) => s.resetReviewFilters)
  const loadReviewIndex = useStore((s) => s.loadReviewIndex)
  const [countLabels, setCountLabels] = useState<string[]>([])

  useEffect(() => {
    if (Object.keys(reviewIndexByImageId).length > 0) return
    void loadReviewIndex()
  }, [loadReviewIndex, reviewIndexByImageId])

  useEffect(() => {
    let cancelled = false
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
  }, [])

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

    return out
  }, [reviewIndexByImageId, sourceLabels, countLabels])

  return (
    <ModalShell
      title="Image Filters"
      onClose={onClose}
      widthClass="max-w-md"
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
        <div className="grid grid-cols-3 gap-2 text-[11px]">
          <div className="rounded border border-gray-700 bg-gray-900/60 px-2 py-1.5">
            <p className="text-gray-500">Indexed</p>
            <p className="text-gray-200 tabular-nums">{stats.total}</p>
          </div>
          <div className="rounded border border-red-900/50 bg-red-950/20 px-2 py-1.5">
            <p className="text-red-300">Unresolved</p>
            <p className="text-red-200 tabular-nums">{stats.unresolved}</p>
          </div>
          <div className="rounded border border-amber-900/40 bg-amber-950/20 px-2 py-1.5">
            <p className="text-amber-300">Needs review</p>
            <p className="text-amber-200 tabular-nums">{stats.needsReview}</p>
          </div>
        </div>

        <div>
          <label className="text-[10px] text-gray-500">Class</label>
          <select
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
          <label className="text-[10px] text-gray-500">Review status</label>
          <select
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
          <label className="text-[10px] text-gray-500">Severity</label>
          <select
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
          <label className="text-[10px] text-gray-500">Confidence</label>
          <select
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
    </ModalShell>
  )
}
