import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../api/client'
import { useStore, selectFilteredImages } from '../../store'
import { labelToFill, labelToStroke } from '../../lib/labelColors'
import { IcoChartBars } from '../icons/Icons'

// ─── Helpers ──────────────────────────────────────────────────────────────────

function folderName(path: string | null): string {
  if (!path) return '—'
  // Handle both Windows and Unix separators
  const parts = path.replace(/\\/g, '/').split('/')
  return parts.filter(Boolean).pop() ?? path
}

// ─── Section header ───────────────────────────────────────────────────────────

function SectionHeader({ title }: { title: string }) {
  return (
    <div className="px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider
                    text-gray-500 border-b border-gray-700/60 bg-gray-800/40
                    select-none">
      {title}
    </div>
  )
}

// ─── Dataset info section ─────────────────────────────────────────────────────

function DatasetInfo() {
  const datasetPath = useStore((s) => s.datasetPath)
  const images      = useStore((s) => s.images)
  const stats       = useStore((s) => s.stats)
  const labels      = useStore((s) => s.labels)
  const sourceLabels = useStore((s) => s.sourceLabels)
  const reviewIndexByImageId = useStore((s) => s.reviewIndexByImageId)

  const name = folderName(datasetPath)
  const [showClassCounts, setShowClassCounts] = useState(false)
  const [countsLoading, setCountsLoading] = useState(false)
  const [countsHydrated, setCountsHydrated] = useState(false)
  const [countsError, setCountsError] = useState<string | null>(null)
  const [countsTotal, setCountsTotal] = useState(0)
  const [classCounts, setClassCounts] = useState<{ label: string; count: number }[]>([])
  const countsButtonRef = useRef<HTMLButtonElement | null>(null)
  const countsPopoverRef = useRef<HTMLDivElement | null>(null)
  const [countsAnchor, setCountsAnchor] = useState<{
    left: number
    top: number
    width: number
    height: number
  } | null>(null)

  const refreshCountsAnchor = useCallback(() => {
    const el = countsButtonRef.current
    if (!el) return
    const r = el.getBoundingClientRect()
    setCountsAnchor({ left: r.left, top: r.top, width: r.width, height: r.height })
  }, [])

  const fetchClassCounts = useCallback(async (silent = false) => {
    if (!silent) setCountsLoading(true)
    setCountsError(null)
    try {
      const data = await api.getClassCounts()
      setClassCounts(data.counts ?? [])
      setCountsTotal(data.total ?? 0)
    } catch (err: unknown) {
      const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to load class counts'
      setCountsError(msg)
    } finally {
      setCountsHydrated(true)
      if (!silent) setCountsLoading(false)
    }
  }, [])

  useEffect(() => {
    if (sourceLabels.length > 0) return
    setShowClassCounts(false)
  }, [sourceLabels.length])

  useEffect(() => {
    // Startup hydration: pull persisted on-disk class labels (including relabeled
    // output classes) so they appear in the Labels list without opening popovers.
    if (!datasetPath || images.length === 0) return
    setCountsHydrated(false)
    void fetchClassCounts(true)
  }, [datasetPath, images.length, labels.join('\u0000'), sourceLabels.join('\u0000'), fetchClassCounts])

  useEffect(() => {
    if (!showClassCounts) return

    refreshCountsAnchor()
    void fetchClassCounts(false)
    const interval = window.setInterval(() => {
      void fetchClassCounts(true)
    }, 15000)

    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as Node | null
      if (!target) return
      if (countsButtonRef.current?.contains(target)) return
      if (countsPopoverRef.current?.contains(target)) return
      setShowClassCounts(false)
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setShowClassCounts(false)
    }

    const onReflow = () => refreshCountsAnchor()

    document.addEventListener('mousedown', onMouseDown)
    document.addEventListener('keydown', onKeyDown)
    window.addEventListener('resize', onReflow)
    window.addEventListener('scroll', onReflow, true)

    return () => {
      window.clearInterval(interval)
      document.removeEventListener('mousedown', onMouseDown)
      document.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('resize', onReflow)
      window.removeEventListener('scroll', onReflow, true)
    }
  }, [showClassCounts, fetchClassCounts, refreshCountsAnchor])

  const countsPopoverPos = useMemo(() => {
    if (!countsAnchor || typeof window === 'undefined') return null
    const margin = 8
    const maxW = Math.min(320, window.innerWidth - margin * 2)
    let left = countsAnchor.left + countsAnchor.width + 18
    if (left + maxW > window.innerWidth - margin) {
      left = Math.max(margin, countsAnchor.left - maxW - 18)
    }
    const top = Math.max(margin, Math.min(window.innerHeight - margin - 10, countsAnchor.top - 2))
    return { left, top, width: maxW }
  }, [countsAnchor])

  const displayLabels = useMemo(() => {
    const out: string[] = []
    const seen = new Set<string>()
    const active = new Set<string>()
    const push = (raw: unknown) => {
      const label = String(raw ?? '').trim()
      if (!label || seen.has(label)) return
      seen.add(label)
      out.push(label)
    }
    const markActive = (raw: unknown) => {
      const label = String(raw ?? '').trim()
      if (label) active.add(label)
    }
    for (const label of labels) markActive(label)
    for (const label of sourceLabels) markActive(label)
    for (const summary of Object.values(reviewIndexByImageId)) {
      for (const label of summary?.labels || []) markActive(label)
    }
    for (const label of sourceLabels) push(label)
    for (const summary of Object.values(reviewIndexByImageId)) {
      for (const label of summary?.labels || []) push(label)
    }
    for (const item of classCounts) {
      const label = String(item.label ?? '').trim()
      if ((item.count ?? 0) > 0 && (!active.size || active.has(label))) push(label)
    }
    if (out.length === 0 && countsHydrated) {
      for (const label of labels) push(label)
    }
    return out
  }, [sourceLabels, reviewIndexByImageId, classCounts, labels, countsHydrated])

  const orderedClassCounts = useMemo(() => {
    const countMap = new Map(classCounts.map((item) => [item.label, item.count] as const))
    const result = displayLabels.map((label) => ({ label, count: countMap.get(label) ?? 0 }))
    const labelSet = new Set(displayLabels)
    const active = new Set(displayLabels)
    for (const item of classCounts) {
      if (!labelSet.has(item.label) && (item.count ?? 0) > 0 && (!active.size || active.has(item.label))) result.push(item)
    }
    return result
  }, [classCounts, displayLabels])

  const countsListMaxHeight = orderedClassCounts.length > 10 ? 333 : undefined

  return (
    <div>
      <SectionHeader title="Dataset" />
      <div className="px-3 py-3 space-y-2.5">
        {/* Dataset name */}
        <div>
          <p className="text-[10px] text-gray-500 mb-0.5">Folder</p>
          <p
            className="text-sm font-medium text-gray-200 truncate"
            title={datasetPath ?? ''}
          >
            {name}
          </p>
        </div>

        {/* Stats row */}
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded bg-gray-900/60 px-2.5 py-2 text-center">
            <p className="text-lg font-bold text-blue-400 leading-none">
              {images.length}
            </p>
            <p className="text-[10px] text-gray-500 mt-0.5">images</p>
          </div>
          <div className="rounded bg-gray-900/60 px-2.5 py-2 text-center">
            <p className="text-lg font-bold text-blue-400 leading-none">
              {stats?.app_annotated_images ?? 0}
            </p>
            <p className="text-[10px] text-gray-500 mt-0.5">app output</p>
          </div>
        </div>

        {/* Progress bar */}
        {images.length > 0 && (
          <div>
            <div className="flex justify-between text-[10px] text-gray-500 mb-1">
              <span>Progress</span>
              <span>
                {Math.round(((stats?.app_annotated_images ?? 0) / images.length) * 100)}%
              </span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{
                  width: `${Math.round(
                    ((stats?.app_annotated_images ?? 0) / images.length) * 100,
                  )}%`,
                }}
              />
            </div>
          </div>
        )}

        {/* Format tags */}
        {stats && stats.formats.length > 0 && (
          <div>
            <p className="text-[10px] text-gray-500 mb-1">Formats</p>
            <div className="flex flex-wrap gap-1">
              {stats.formats.map((fmt) => (
                <span key={fmt} className="badge-blue text-[10px]">
                  {fmt}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Labels (persisted/existing dataset + output labels) */}
        {displayLabels.length > 0 && (
          <div>
            <p className="text-[10px] text-gray-500 mb-1">Labels</p>
            <div className="flex items-start gap-2">
              <div className="flex flex-wrap gap-1 flex-1 min-w-0">
                {displayLabels.map((lbl) => {
                  return (
                    <span
                      key={lbl}
                      className="badge text-[10px]"
                      style={{
                        backgroundColor: labelToFill(lbl, displayLabels, 0.18),
                        color: labelToStroke(lbl, displayLabels),
                        border: `1px solid ${labelToFill(lbl, displayLabels, 0.35)}`,
                      }}
                    >
                      {lbl}
                    </span>
                  )
                })}
              </div>
              <button
                ref={countsButtonRef}
                type="button"
                className="mt-0.5 flex h-6 w-6 flex-shrink-0 items-center justify-center rounded-full border border-gray-700/70 bg-gray-900/80 text-blue-300 transition-colors hover:border-blue-500/60 hover:bg-blue-500/10 hover:text-blue-200"
                title="Show class counts"
                aria-label="Show class counts"
                onClick={() => {
                  if (!showClassCounts) refreshCountsAnchor()
                  setShowClassCounts((v) => !v)
                }}
              >
                <IcoChartBars />
              </button>
            </div>

            {showClassCounts && countsPopoverPos && (
              <div
                ref={countsPopoverRef}
                className="fixed z-50 rounded-md border border-gray-700 bg-gray-900/95 shadow-2xl"
                style={{
                  left: countsPopoverPos.left,
                  top: countsPopoverPos.top,
                  width: countsPopoverPos.width,
                }}
                role="dialog"
                aria-label="Class counts"
              >
                <div className="flex items-center justify-between border-b border-gray-700 px-3 py-2">
                  <p className="text-xs font-semibold text-gray-100">Class Counts</p>
                  <span className="text-[10px] text-gray-400 tabular-nums">total {countsTotal}</span>
                </div>

                <div
                  className="p-2 space-y-1"
                  style={{
                    maxHeight: countsListMaxHeight,
                    overflowY: orderedClassCounts.length > 10 ? 'auto' : 'visible',
                  }}
                >
                  {countsLoading && (
                    <p className="text-[11px] text-gray-400 px-1 py-1">Loading counts...</p>
                  )}

                  {!countsLoading && countsError && (
                    <p className="text-[11px] text-red-300 px-1 py-1">{countsError}</p>
                  )}

                  {!countsLoading && !countsError && orderedClassCounts.length === 0 && (
                    <p className="text-[11px] text-gray-400 px-1 py-1">No saved annotations found.</p>
                  )}

                  {!countsLoading && !countsError && orderedClassCounts.map((item) => (
                    <div
                      key={item.label}
                      className="flex items-center justify-between gap-2 rounded px-2 py-1
                                 border border-gray-700/60 bg-gray-800/80"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <span
                          className="h-2.5 w-2.5 rounded-full flex-shrink-0"
                          style={{
                            backgroundColor: labelToStroke(item.label, displayLabels),
                            boxShadow: `0 0 0 1px ${labelToFill(item.label, displayLabels, 0.35)} inset`,
                          }}
                        />
                        <span className="text-xs text-gray-200 truncate">{item.label}</span>
                      </div>
                      <span className="text-xs text-gray-300 tabular-nums">{item.count}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

// ─── Navigation section ───────────────────────────────────────────────────────

function NavigationSection({ currentIndex }: { currentIndex: number }) {
  const images             = useStore(selectFilteredImages)
  const currentImageId     = useStore((s) => s.currentImageId)
  const currentImageDetail = useStore((s) => s.currentImageDetail)
  const loadingImage       = useStore((s) => s.loadingImage)
  const navigateTo      = useStore((s) => s.navigateTo)
  const navigatePrev    = useStore((s) => s.navigatePrev)
  const navigateNext    = useStore((s) => s.navigateNext)

  const total    = images.length
  const hasPrev  = currentIndex > 0
  const hasNext  = currentIndex < total - 1
  const isLoading = loadingImage

  const currentImage = currentIndex < 0 ? currentImageDetail :
    currentImageId !== null &&
    currentImageId >= 0 &&
    currentImageId < images.length &&
    images[currentImageId]?.id === currentImageId
      ? images[currentImageId]
      : images.find((img) => img.id === currentImageId)

  const handlePrev = useCallback(() => {
    if (!isLoading && hasPrev) void navigatePrev()
  }, [isLoading, hasPrev, navigatePrev])

  const handleNext = useCallback(() => {
    if (!isLoading && hasNext) void navigateNext()
  }, [isLoading, hasNext, navigateNext])

  return (
    <div>
      <SectionHeader title="Navigation" />
      <div className="px-3 py-3 space-y-3">
        {/* Prev / counter / Next */}
        <div className="flex items-center gap-1.5">
          <button
            className="btn-secondary flex-shrink-0 px-2 py-1.5 text-xs disabled:opacity-30"
            onClick={handlePrev}
            disabled={!hasPrev || isLoading}
            title="Previous image  [← / A]"
            aria-label="Previous image"
          >
            ←
          </button>

          <div className="flex-1 text-center">
            <span className="text-sm font-semibold text-gray-200 tabular-nums">
              {total > 0 ? currentIndex + 1 : 0}
            </span>
            <span className="text-xs text-gray-500 mx-1">/</span>
            <span className="text-xs text-gray-400 tabular-nums">{total}</span>
          </div>

          <button
            className="btn-secondary flex-shrink-0 px-2 py-1.5 text-xs disabled:opacity-30"
            onClick={handleNext}
            disabled={!hasNext || isLoading}
            title="Next image  [→ / D]"
            aria-label="Next image"
          >
            →
          </button>
        </div>

        {currentIndex < 0 && currentImageId !== null && (
          <div className="text-xs text-gray-300">
            {total ? <button className="btn-secondary w-full text-xs" disabled={isLoading} onClick={handleNext}>
              Go to first match ({total})
            </button> : 'No matching images'}
          </div>
        )}

        {/* Current filename */}
        {currentImage && (
          <div
            className="rounded bg-gray-900/70 px-2.5 py-2 border border-gray-700/50"
            title={currentImage.rel_path}
          >
            <p className="text-[10px] text-gray-500 mb-0.5 leading-none">Current file</p>
            <p className="text-xs text-gray-300 font-mono truncate leading-snug">
              {currentImage.filename}
            </p>
            {currentImage.rel_path !== currentImage.filename && (
              <p className="text-[10px] text-gray-600 font-mono truncate mt-0.5 leading-snug">
                {currentImage.rel_path}
              </p>
            )}
            {currentImageDetail &&
              currentImageDetail.id === currentImage.id &&
              currentImageDetail.width > 0 &&
              currentImageDetail.height > 0 && (
                <p className="text-[10px] text-gray-500 mt-1.5 tabular-nums">
                  {currentImageDetail.width} × {currentImageDetail.height} px
                  {currentImageDetail.has_mask ? ' · mask' : ''}
                </p>
              )}
          </div>
        )}

        {/* Jump to image */}
        {total > 1 && (
          <ImageJumper
            currentIndex={currentIndex}
            total={total}
            images={images}
            onNavigate={navigateTo}
            disabled={isLoading}
          />
        )}
      </div>
    </div>
  )
}

// ─── Jump-to input ────────────────────────────────────────────────────────────

interface ImageJumperProps {
  currentIndex: number
  total: number
  images: { id: number; filename: string; rel_path: string }[]
  onNavigate: (id: number) => Promise<boolean>
  disabled: boolean
}

function ImageJumper({
  currentIndex,
  total,
  images,
  onNavigate,
  disabled,
}: ImageJumperProps) {
  const [input, setInput] = React.useState('')

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key !== 'Enter') return
    const n = parseInt(input, 10)
    if (!Number.isNaN(n) && n >= 1 && n <= total) {
      const target = images[n - 1]
      if (target) void onNavigate(target.id)
    }
    setInput('')
  }

  return (
    <div className="flex items-center gap-1.5">
      <label className="text-[10px] text-gray-500 flex-shrink-0">Jump to</label>
      <input
        type="number"
        min={1}
        max={total}
        value={input}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={String(currentIndex + 1)}
        disabled={disabled}
        className="input-sm w-20 text-center tabular-nums"
        title={`Enter image number (1–${total}) and press Enter`}
      />
      <span className="text-[10px] text-gray-600 flex-shrink-0">of {total}</span>
    </div>
  )
}

// ─── Image thumbnail strip ────────────────────────────────────────────────────

function ThumbnailStrip({ currentIndex }: { currentIndex: number }) {
  const images     = useStore(selectFilteredImages)
  const navigateTo = useStore((s) => s.navigateTo)
  const loading    = useStore((s) => s.loadingImage)

  // Show a small window of thumbnails around the current index
  const WINDOW = 3
  const start  = Math.max(0, currentIndex - WINDOW)
  const end    = Math.min(images.length - 1, currentIndex + WINDOW)
  const slice  = images.slice(start, end + 1)

  if (images.length <= 1) return null

  return (
    <div>
      <SectionHeader title="Nearby Images" />
      <div className="px-2 py-2 space-y-1 overflow-y-auto max-h-48">
        {slice.map((img, i) => {
          const absIdx   = start + i
          const isCurrent = img.id === useStore.getState().currentImageId
          return (
            <button
              key={img.id}
              className={`w-full text-left rounded px-2 py-1.5 text-xs transition-colors duration-75
                          flex items-center gap-2 group
                          ${isCurrent
                            ? 'bg-blue-700/40 text-blue-200 border border-blue-600/40'
                            : 'text-gray-400 hover:bg-gray-700/60 hover:text-gray-200 border border-transparent'
                          }`}
              onClick={() => {
                if (!isCurrent && !loading) void navigateTo(img.id)
              }}
              disabled={loading && !isCurrent}
              title={img.rel_path}
            >
              <span
                className={`flex-shrink-0 tabular-nums text-[10px] w-6 text-right
                            ${isCurrent ? 'text-blue-400' : 'text-gray-600 group-hover:text-gray-500'}`}
              >
                {absIdx + 1}
              </span>
              <span className="truncate font-mono">{img.filename}</span>
              {isCurrent && (
                <span className="ml-auto flex-shrink-0 text-blue-400 text-[10px]">●</span>
              )}
            </button>
          )
        })}
      </div>
    </div>
  )
}

// ─── Annotation summary section ───────────────────────────────────────────────

function AnnotationSummary() {
  const boxes             = useStore((s) => s.boxes)
  const polygons          = useStore((s) => s.polygons)
  const currentImageId     = useStore((s) => s.currentImageId)
  const hasBoxSource       = useStore(
    (s) => s.currentImageDetail?.has_box_source ?? true,
  )
  const hasPolygonSource   = useStore(
    (s) => s.currentImageDetail?.has_polygon_source ?? (s.currentImageDetail?.has_mask ?? false),
  )
  const hasMaskSource      = useStore((s) => s.currentImageDetail?.has_mask ?? false)
  const loadingAnnotations = useStore((s) => s.loadingAnnotations)
  const loadBoxesFromFiles = useStore((s) => s.loadBoxesFromFiles)
  const loadPolygonsFromFiles = useStore((s) => s.loadPolygonsFromFiles)
  const generateBoxesFromMask = useStore((s) => s.generateBoxesFromMask)
  const clearBoxes = useStore((s) => s.clearBoxes)
  const clearPolygons = useStore((s) => s.clearPolygons)

  const selectedBoxCount     = boxes.filter((b) => b.selected).length
  const selectedPolygonCount = polygons.filter((p) => p.selected).length
  const hasSelection         = selectedBoxCount > 0 || selectedPolygonCount > 0
  const canRunActions = currentImageId !== null && !loadingAnnotations
  const canRunBoxActions = canRunActions && hasBoxSource
  const canRunPolygonActions = canRunActions && hasPolygonSource
  const canRunMaskActions = canRunActions && hasMaskSource

  const handleLoadBoxes = useCallback(() => {
    if (!canRunBoxActions) return
    void loadBoxesFromFiles()
  }, [canRunBoxActions, loadBoxesFromFiles])

  const handleLoadPolygons = useCallback(() => {
    if (!canRunPolygonActions) return
    void loadPolygonsFromFiles()
  }, [canRunPolygonActions, loadPolygonsFromFiles])

  const handleGenerateFromMask = useCallback(() => {
    if (!canRunMaskActions) return
    void generateBoxesFromMask()
  }, [canRunMaskActions, generateBoxesFromMask])

  const handleClearBoxes = useCallback(() => {
    if (!canRunActions || boxes.length === 0) return
    clearBoxes()
  }, [boxes.length, canRunActions, clearBoxes])

  const handleClearPolygons = useCallback(() => {
    if (!canRunActions || polygons.length === 0) return
    clearPolygons()
  }, [polygons.length, canRunActions, clearPolygons])

  return (
    <div>
      <SectionHeader title="Annotations" />
      <div className="px-3 py-3 space-y-2.5">
        {/* Keep content mounted during loading to avoid scroll/focus jumps. */}
        {loadingAnnotations && (
          <div className="flex items-center gap-2 text-[10px] text-gray-500">
            <span className="spinner-sm" />
            Updating annotations…
          </div>
        )}

        {/* Count row */}
        <div className="grid grid-cols-2 gap-2">
          {/* Boxes */}
          <div
            className={`rounded border px-2.5 py-2 transition-colors
                        ${selectedBoxCount > 0
                          ? 'bg-blue-900/30 border-blue-600/50'
                          : 'bg-gray-900/60 border-gray-700/50'
                        }`}
          >
            <p className="text-lg font-bold text-gray-100 leading-none tabular-nums">
              {boxes.length}
            </p>
            <p className="text-[10px] text-gray-500 mt-0.5">
              {boxes.length === 1 ? 'box' : 'boxes'}
              {selectedBoxCount > 0 && (
                <span className="ml-1 text-blue-400">
                  ({selectedBoxCount} sel.)
                </span>
              )}
            </p>
          </div>

          {/* Polygons */}
          <div
            className={`rounded border px-2.5 py-2 transition-colors
                        ${selectedPolygonCount > 0
                          ? 'bg-blue-900/30 border-blue-600/50'
                          : 'bg-gray-900/60 border-gray-700/50'
                        }`}
          >
            <p className="text-lg font-bold text-gray-100 leading-none tabular-nums">
              {polygons.length}
            </p>
            <p className="text-[10px] text-gray-500 mt-0.5">
              {polygons.length === 1 ? 'polygon' : 'polygons'}
              {selectedPolygonCount > 0 && (
                <span className="ml-1 text-blue-400">
                  ({selectedPolygonCount} sel.)
                </span>
              )}
            </p>
          </div>
        </div>

        {/* Selection hint */}
        {hasSelection && (
          <p className="text-[10px] text-blue-400 text-center">
            {selectedBoxCount + selectedPolygonCount} annotation
            {selectedBoxCount + selectedPolygonCount !== 1 ? 's' : ''} selected
            &nbsp;—&nbsp;press Del to delete
          </p>
        )}

        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            className="btn-secondary text-xs py-1.5 disabled:opacity-40"
            disabled={!canRunActions || boxes.length === 0}
            onClick={handleClearBoxes}
            title={boxes.length > 0 ? 'Clear all boxes on this image' : 'No boxes to clear'}
          >
            Clear boxes
          </button>
          <button
            type="button"
            className="btn-secondary text-xs py-1.5 disabled:opacity-40"
            disabled={!canRunActions || polygons.length === 0}
            onClick={handleClearPolygons}
            title={polygons.length > 0 ? 'Clear all polygons on this image' : 'No polygons to clear'}
          >
            Clear polygons
          </button>
        </div>

        <div className="pt-1 space-y-1.5">
          <button
            type="button"
            className="btn-secondary w-full text-xs py-1.5 disabled:opacity-40"
            disabled={!canRunBoxActions}
            onClick={handleLoadBoxes}
            title={hasBoxSource ? 'Load boxes from available annotation files' : 'Requires box annotations for the current image'}
          >
            Load Boxes
          </button>
          <button
            type="button"
            className="btn-secondary w-full text-xs py-1.5 disabled:opacity-40"
            disabled={!canRunPolygonActions}
            onClick={handleLoadPolygons}
            title={hasPolygonSource ? 'Load polygons from available annotation files' : 'Requires polygon or mask annotations for the current image'}
          >
            Load Polygons
          </button>
          <button
            type="button"
            className="btn-secondary w-full text-xs py-1.5 disabled:opacity-40"
            disabled={!canRunMaskActions}
            onClick={handleGenerateFromMask}
            title={hasMaskSource ? 'Generate boxes from the image mask' : 'Requires an image mask for the current image'}
          >
            Generate from Mask
          </button>
        </div>
      </div>
    </div>
  )
}

// ─── LeftPanel ────────────────────────────────────────────────────────────────

interface LeftPanelProps {
  currentIndex: number
}

export default function LeftPanel({ currentIndex }: LeftPanelProps) {
  return (
    <aside
      className="flex flex-col flex-shrink-0 bg-gray-800 border-r border-gray-700
                 overflow-y-auto overflow-x-hidden"
      style={{ width: 'var(--left-panel-w, 280px)' }}
      aria-label="Left panel"
    >
      <DatasetInfo />
      <div className="border-t border-gray-700/60" />
      <NavigationSection currentIndex={currentIndex} />
      <div className="border-t border-gray-700/60" />
      <ThumbnailStrip currentIndex={currentIndex} />
      <div className="border-t border-gray-700/60" />
      <AnnotationSummary />
      {/* Bottom spacer */}
      <div className="flex-1" />
    </aside>
  )
}
