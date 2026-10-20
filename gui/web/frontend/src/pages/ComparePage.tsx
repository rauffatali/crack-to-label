import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api/client'
import { labelToFill, labelToStroke } from '../lib/labelColors'
import { useStore } from '../store'
import type { AnnotationData, ReviewImageSummary } from '../types'

const MAX_PINNED = 4
const CROP_PADDING = 0.15
const MAX_CONCURRENT_LOADS = 4

type Shape =
  | { kind: 'box'; label: string; rect: [number, number, number, number] }
  | { kind: 'polygon'; label: string; points: [number, number][] }

interface TileData {
  width: number
  height: number
  shapes: Shape[]
}

type Rect = { x: number; y: number; w: number; h: number }

function toShapes(data: AnnotationData): Shape[] {
  const shapes: Shape[] = []
  data.boxes.forEach((rect, i) => {
    shapes.push({ kind: 'box', label: String(data.box_labels[i] ?? '').trim(), rect })
  })
  data.polygons.forEach((points, i) => {
    if (points.length < 3) return
    shapes.push({ kind: 'polygon', label: String(data.polygon_labels[i] ?? '').trim(), points })
  })
  return shapes
}

function shapeBounds(shape: Shape): Rect {
  if (shape.kind === 'box') {
    const [x1, y1, x2, y2] = shape.rect
    return { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1) }
  }
  const xs = shape.points.map((p) => p[0])
  const ys = shape.points.map((p) => p[1])
  const x = Math.min(...xs)
  const y = Math.min(...ys)
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y }
}

/** Union of the target shapes' bounds, padded and clamped to the image. */
function cropRect(shapes: Shape[], width: number, height: number): Rect {
  if (!shapes.length) return { x: 0, y: 0, w: width, h: height }
  let x1 = Infinity
  let y1 = Infinity
  let x2 = -Infinity
  let y2 = -Infinity
  for (const s of shapes) {
    const b = shapeBounds(s)
    x1 = Math.min(x1, b.x)
    y1 = Math.min(y1, b.y)
    x2 = Math.max(x2, b.x + b.w)
    y2 = Math.max(y2, b.y + b.h)
  }
  const pad = Math.max(x2 - x1, y2 - y1, 32) * CROP_PADDING
  x1 = Math.max(0, x1 - pad)
  y1 = Math.max(0, y1 - pad)
  x2 = Math.min(width, x2 + pad)
  y2 = Math.min(height, y2 + pad)
  return { x: x1, y: y1, w: Math.max(1, x2 - x1), h: Math.max(1, y2 - y1) }
}

// ─── Annotation loading (shared cache + concurrency limit) ───────────────────

function useTileLoader() {
  const cache = useRef(new Map<number, Promise<TileData>>())
  const active = useRef(0)
  const queue = useRef<Array<() => void>>([])

  const runLimited = useCallback(<T,>(task: () => Promise<T>): Promise<T> => {
    return new Promise<T>((resolve, reject) => {
      const start = () => {
        active.current += 1
        task().then(resolve, reject).finally(() => {
          active.current -= 1
          queue.current.shift()?.()
        })
      }
      if (active.current < MAX_CONCURRENT_LOADS) start()
      else queue.current.push(start)
    })
  }, [])

  return useCallback((imageId: number): Promise<TileData> => {
    let pending = cache.current.get(imageId)
    if (!pending) {
      pending = runLimited(async () => {
        const [info, data] = await Promise.all([api.getImageInfo(imageId), api.getAnnotations(imageId)])
        return { width: info.width, height: info.height, shapes: toShapes(data) }
      })
      pending.catch(() => cache.current.delete(imageId))
      cache.current.set(imageId, pending)
    }
    return pending
  }, [runLimited])
}

// ─── Annotated image (SVG so crop = viewBox) ─────────────────────────────────

function AnnotatedImage({
  imageId,
  data,
  targetLabel,
  labels,
  crop,
  showOthers,
}: {
  imageId: number
  data: TileData
  targetLabel: string
  labels: string[]
  crop: boolean
  showOthers: boolean
}) {
  const targets = data.shapes.filter((s) => s.label === targetLabel)
  const others = showOthers ? data.shapes.filter((s) => s.label !== targetLabel) : []
  const view = crop ? cropRect(targets, data.width, data.height) : { x: 0, y: 0, w: data.width, h: data.height }
  // Keep stroke width roughly constant on screen regardless of crop zoom.
  const stroke = Math.max(view.w, view.h) / 250

  const renderShape = (s: Shape, i: number, dim: boolean) => {
    const common = {
      stroke: labelToStroke(s.label, labels),
      fill: labelToFill(s.label, labels, dim ? 0.05 : 0.2),
      strokeWidth: dim ? stroke * 0.6 : stroke,
      strokeOpacity: dim ? 0.45 : 1,
      strokeDasharray: dim ? `${stroke * 3} ${stroke * 2}` : undefined,
    }
    if (s.kind === 'box') {
      const b = shapeBounds(s)
      return <rect key={i} x={b.x} y={b.y} width={b.w} height={b.h} {...common} />
    }
    return <polygon key={i} points={s.points.map((p) => p.join(',')).join(' ')} {...common} />
  }

  return (
    <svg
      viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`}
      preserveAspectRatio="xMidYMid meet"
      className="w-full h-full block"
    >
      <image href={api.getImageUrl(imageId)} x={0} y={0} width={data.width} height={data.height} />
      {others.map((s, i) => renderShape(s, i, true))}
      {targets.map((s, i) => renderShape(s, i, false))}
    </svg>
  )
}

// ─── Grid tile (loads when scrolled into view) ───────────────────────────────

function CompareTile({
  summary,
  filename,
  targetLabel,
  labels,
  crop,
  showOthers,
  pinned,
  loadTile,
  onTogglePin,
  onOpen,
}: {
  summary: ReviewImageSummary
  filename: string
  targetLabel: string
  labels: string[]
  crop: boolean
  showOthers: boolean
  pinned: boolean
  loadTile: (id: number) => Promise<TileData>
  onTogglePin: (id: number) => void
  onOpen: (id: number) => void
}) {
  const ref = useRef<HTMLDivElement>(null)
  const [visible, setVisible] = useState(false)
  const [data, setData] = useState<TileData | null>(null)
  const [error, setError] = useState(false)

  useEffect(() => {
    const el = ref.current
    if (!el || visible) return
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) setVisible(true)
      },
      { rootMargin: '300px' },
    )
    observer.observe(el)
    return () => observer.disconnect()
  }, [visible])

  useEffect(() => {
    if (!visible) return
    let cancelled = false
    loadTile(summary.image_id).then(
      (d) => { if (!cancelled) setData(d) },
      () => { if (!cancelled) setError(true) },
    )
    return () => { cancelled = true }
  }, [visible, loadTile, summary.image_id])

  const count = data?.shapes.filter((s) => s.label === targetLabel).length

  return (
    <div
      ref={ref}
      role="button"
      tabIndex={0}
      title="Click to pin for side-by-side · double-click to open in annotator"
      onClick={() => onTogglePin(summary.image_id)}
      onDoubleClick={() => onOpen(summary.image_id)}
      onKeyDown={(e) => {
        if (e.key === 'Enter') onOpen(summary.image_id)
        else if (e.key === ' ') { e.preventDefault(); onTogglePin(summary.image_id) }
      }}
      className={`panel overflow-hidden cursor-pointer transition-colors ${
        pinned ? 'ring-2 ring-sky-500 border-sky-500' : 'hover:border-gray-500'
      }`}
    >
      <div className="aspect-square bg-gray-950 flex items-center justify-center">
        {data ? (
          <AnnotatedImage
            imageId={summary.image_id}
            data={data}
            targetLabel={targetLabel}
            labels={labels}
            crop={crop}
            showOthers={showOthers}
          />
        ) : (
          <span className="text-xs text-gray-500">{error ? 'Failed to load' : 'Loading…'}</span>
        )}
      </div>
      <div className="px-2 py-1.5 flex items-center justify-between gap-2 text-xs">
        <span className="truncate text-gray-300" title={summary.rel_path}>{filename}</span>
        <span className="flex-shrink-0 text-gray-500">
          {count !== undefined ? `${count}×` : ''}
          {pinned && <span className="ml-1 text-sky-400">●</span>}
        </span>
      </div>
    </div>
  )
}

// ─── Pinned side-by-side row ─────────────────────────────────────────────────

function PinnedPanel({
  imageId,
  filename,
  targetLabel,
  labels,
  crop,
  showOthers,
  loadTile,
  onUnpin,
  onOpen,
}: {
  imageId: number
  filename: string
  targetLabel: string
  labels: string[]
  crop: boolean
  showOthers: boolean
  loadTile: (id: number) => Promise<TileData>
  onUnpin: (id: number) => void
  onOpen: (id: number) => void
}) {
  const [data, setData] = useState<TileData | null>(null)

  useEffect(() => {
    let cancelled = false
    loadTile(imageId).then((d) => { if (!cancelled) setData(d) }, () => {})
    return () => { cancelled = true }
  }, [imageId, loadTile])

  return (
    <div className="flex-1 min-w-0 panel overflow-hidden flex flex-col">
      <div className="px-2 py-1.5 flex items-center justify-between gap-2 border-b border-gray-700 text-xs">
        <span className="truncate text-gray-300">{filename}</span>
        <span className="flex items-center gap-1 flex-shrink-0">
          <button type="button" className="btn-ghost text-xs py-0.5 px-1.5" onClick={() => onOpen(imageId)}>
            Open
          </button>
          <button
            type="button"
            className="btn-ghost btn-icon text-gray-400 hover:text-gray-100"
            aria-label="Unpin"
            onClick={() => onUnpin(imageId)}
          >
            ✕
          </button>
        </span>
      </div>
      <div className="h-[55vh] bg-gray-950 flex items-center justify-center">
        {data ? (
          <AnnotatedImage
            imageId={imageId}
            data={data}
            targetLabel={targetLabel}
            labels={labels}
            crop={crop}
            showOthers={showOthers}
          />
        ) : (
          <span className="text-xs text-gray-500">Loading…</span>
        )}
      </div>
    </div>
  )
}

// ─── Page ─────────────────────────────────────────────────────────────────────

export default function ComparePage() {
  const datasetPath = useStore((s) => s.datasetPath)
  const images = useStore((s) => s.images)
  const labels = useStore((s) => s.labels)
  const navigateToImage = useStore((s) => s.navigateTo)
  const navigate = useNavigate()

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [index, setIndex] = useState<ReviewImageSummary[]>([])
  const [selectedLabel, setSelectedLabel] = useState('')
  const [search, setSearch] = useState('')
  const [crop, setCrop] = useState(true)
  const [showOthers, setShowOthers] = useState(false)
  const [tileSize, setTileSize] = useState(220)
  const [pinned, setPinned] = useState<number[]>([])

  const loadTile = useTileLoader()

  useEffect(() => {
    if (!datasetPath) return
    let cancelled = false
    setLoading(true)
    setError(null)
    api.getReviewIndex().then(
      (payload) => { if (!cancelled) setIndex(payload.images) },
      (err) => { if (!cancelled) setError(String(err?.message || err)) },
    ).finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [datasetPath])

  const filenameById = useMemo(() => {
    const map = new Map<number, string>()
    for (const img of images) map.set(img.id, img.filename)
    return map
  }, [images])

  const labelCounts = useMemo(() => {
    const counts = new Map<string, number>()
    for (const entry of index) {
      for (const raw of new Set(entry.labels)) {
        const label = String(raw || '').trim()
        if (label) counts.set(label, (counts.get(label) ?? 0) + 1)
      }
    }
    return Array.from(counts.entries())
      .map(([label, count]) => ({ label, count }))
      .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label))
  }, [index])

  useEffect(() => {
    if (!labelCounts.length) return
    if (!labelCounts.some((c) => c.label === selectedLabel)) setSelectedLabel(labelCounts[0].label)
  }, [labelCounts, selectedLabel])

  useEffect(() => {
    setPinned([])
  }, [selectedLabel])

  const matches = useMemo(() => {
    const query = search.trim().toLowerCase()
    return index.filter((entry) => {
      if (!entry.labels.includes(selectedLabel)) return false
      if (!query) return true
      return entry.rel_path.toLowerCase().includes(query)
    })
  }, [index, selectedLabel, search])

  const nameOf = useCallback(
    (id: number) => filenameById.get(id) ?? index.find((e) => e.image_id === id)?.rel_path ?? `#${id}`,
    [filenameById, index],
  )

  const togglePin = useCallback((id: number) => {
    setPinned((current) => {
      if (current.includes(id)) return current.filter((v) => v !== id)
      if (current.length >= MAX_PINNED) return [...current.slice(1), id]
      return [...current, id]
    })
  }, [])

  const openImage = useCallback(async (id: number) => {
    await navigateToImage(id)
    navigate('/annotate')
  }, [navigate, navigateToImage])

  const navLinks = (
    <div className="flex items-center gap-3">
      <Link to="/annotate" className="btn-secondary text-sm py-1.5 px-3">← Annotator</Link>
      <Link to="/analytics" className="btn-ghost text-sm text-gray-500 py-1.5 px-2">Analytics</Link>
      <Link to="/setup" className="btn-ghost text-sm text-gray-500 py-1.5 px-2">Setup</Link>
    </div>
  )

  if (!datasetPath) {
    return (
      <div className="h-[100dvh] overflow-y-auto bg-gray-900 text-gray-200 px-4 py-10">
        <div className="max-w-3xl mx-auto space-y-4">
          {navLinks}
          <div className="panel p-5">
            <h1 className="text-2xl font-semibold text-gray-100">Compare by Class</h1>
            <p className="text-sm text-gray-400 mt-2">Load a dataset first from Setup to compare images.</p>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="h-[100dvh] overflow-y-auto bg-gray-900 text-gray-200 px-4 py-6">
      <div className="max-w-[1600px] mx-auto space-y-5 pb-6">
        {navLinks}

        <div className="panel p-4">
          <h1 className="text-3xl font-semibold text-gray-100">Compare by Class</h1>
          <p className="text-sm text-gray-400 mt-2">
            Every image containing the selected label, side by side. Click tiles to pin up to {MAX_PINNED} for a
            larger comparison; double-click to open in the annotator.
          </p>
        </div>

        {error && (
          <div className="rounded border border-red-700/60 bg-red-900/20 px-3 py-2 text-sm text-red-200">
            {error}
          </div>
        )}

        {loading && !index.length && <div className="panel p-4 text-sm text-gray-300">Indexing annotations…</div>}

        {!loading && !error && !labelCounts.length && (
          <div className="panel p-4 text-sm text-gray-400">No annotated images found in this dataset.</div>
        )}

        {labelCounts.length > 0 && (
          <>
            <section className="panel p-4 space-y-3">
              <div className="flex flex-wrap gap-2">
                {labelCounts.map(({ label, count }) => {
                  const active = label === selectedLabel
                  return (
                    <button
                      key={label}
                      type="button"
                      onClick={() => setSelectedLabel(label)}
                      className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-sm transition-colors ${
                        active
                          ? 'border-sky-500 bg-sky-900/40 text-gray-100'
                          : 'border-gray-700 bg-gray-800 text-gray-300 hover:border-gray-500'
                      }`}
                    >
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: labelToStroke(label, labels) }}
                      />
                      {label}
                      <span className="text-xs text-gray-500">{count}</span>
                    </button>
                  )
                })}
              </div>

              <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm text-gray-300">
                <input
                  className="input w-[240px]"
                  placeholder="Filter by filename"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
                <label className="inline-flex items-center gap-2">
                  <input type="checkbox" checked={crop} onChange={(e) => setCrop(e.target.checked)} />
                  Crop to annotation
                </label>
                <label className="inline-flex items-center gap-2">
                  <input type="checkbox" checked={showOthers} onChange={(e) => setShowOthers(e.target.checked)} />
                  Show other labels
                </label>
                <label className="inline-flex items-center gap-2">
                  Tile size
                  <input
                    type="range"
                    min={120}
                    max={480}
                    step={20}
                    value={tileSize}
                    onChange={(e) => setTileSize(Number(e.target.value))}
                  />
                </label>
                <span className="text-xs text-gray-500 ml-auto">
                  {matches.length} image{matches.length === 1 ? '' : 's'}
                </span>
              </div>
            </section>

            {pinned.length > 0 && (
              <section className="space-y-2">
                <div className="flex items-center justify-between">
                  <h2 className="text-lg font-semibold text-gray-100">Side by side</h2>
                  <button type="button" className="btn-ghost text-xs" onClick={() => setPinned([])}>
                    Clear
                  </button>
                </div>
                <div className="flex gap-3">
                  {pinned.map((id) => (
                    <PinnedPanel
                      key={id}
                      imageId={id}
                      filename={nameOf(id)}
                      targetLabel={selectedLabel}
                      labels={labels}
                      crop={crop}
                      showOthers={showOthers}
                      loadTile={loadTile}
                      onUnpin={togglePin}
                      onOpen={(v) => { void openImage(v) }}
                    />
                  ))}
                </div>
              </section>
            )}

            <section
              className="grid gap-3"
              style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${tileSize}px, 1fr))` }}
            >
              {matches.map((entry) => (
                <CompareTile
                  key={entry.image_id}
                  summary={entry}
                  filename={nameOf(entry.image_id)}
                  targetLabel={selectedLabel}
                  labels={labels}
                  crop={crop}
                  showOthers={showOthers}
                  pinned={pinned.includes(entry.image_id)}
                  loadTile={loadTile}
                  onTogglePin={togglePin}
                  onOpen={(v) => { void openImage(v) }}
                />
              ))}
            </section>
          </>
        )}
      </div>
    </div>
  )
}
