import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api/client'
import { formatExportLabel } from '../lib/exportFormatLabels'
import { useStore } from '../store'
import type {
  AnalyticsHeatmapBox,
  AnalyticsClassItem,
  AnalyticsHistogramBin,
  AnalyticsPoint,
  DatasetAnalyticsResponse,
} from '../types'

const HIST_LABELS = ['0', '1', '2-4', '5-7', '8-10', '11-13', '14+']
const HEATMAP_GRID_OPTIONS = [20, 30, 40, 50, 60, 80, 100]

function bucketCount(v: number): string {
  if (v <= 0) return '0'
  if (v === 1) return '1'
  if (v <= 4) return '2-4'
  if (v <= 7) return '5-7'
  if (v <= 10) return '8-10'
  if (v <= 13) return '11-13'
  return '14+'
}


function pct(value: number): string {
  return `${Math.round(value * 100)}%`
}

function fmtNumber(v: number): string {
  return new Intl.NumberFormat().format(v)
}

function fmtFloat(v: number, digits = 2): string {
  return Number.isFinite(v) ? v.toFixed(digits) : '0.00'
}

function fmtDateLocal(iso: string): string {
  try {
    return new Date(iso).toLocaleString()
  } catch {
    return iso
  }
}

type SplitKey = 'train' | 'val' | 'test'

type SplitHoverState = {
  key: SplitKey
  label: string
  count: number
}

const SPLIT_META: Array<{ key: SplitKey; label: string; colorClass: string }> = [
  { key: 'train', label: 'Train', colorClass: 'bg-violet-500' },
  { key: 'val', label: 'Val', colorClass: 'bg-sky-500' },
  { key: 'test', label: 'Test', colorClass: 'bg-orange-500' },
]

function splitColor(split: string): string {
  if (split === 'train') return '#7c3aed'
  if (split === 'val') return '#0ea5e9'
  if (split === 'test') return '#f97316'
  return '#6b7280'
}

type HistogramImageItem = {
  imageId: number
  filename: string
  relPath: string
  split: string
  objectCount: number
}

function splitBadgeText(split: string): string {
  if (split === 'train') return 'Train'
  if (split === 'val') return 'Val'
  if (split === 'test') return 'Test'
  return 'Other'
}

function splitBadgeTone(split: string): string {
  if (split === 'train') return 'bg-violet-500/90 border-violet-300/40 text-violet-100'
  if (split === 'val') return 'bg-sky-500/90 border-sky-300/40 text-sky-100'
  if (split === 'test') return 'bg-orange-500/90 border-orange-300/40 text-orange-100'
  return 'bg-gray-700/80 border-gray-400/40 text-gray-200'
}

type SizeBand = {
  key: 'tiny' | 'small' | 'medium'
  label: string
  maxMegapixels: number
  fill: string
  stroke: string
  swatchClass: string
}

const SIZE_BANDS: SizeBand[] = [
  {
    key: 'tiny',
    label: 'Tiny',
    maxMegapixels: 0.05,
    fill: 'rgba(168, 85, 247, 0.14)',
    stroke: 'rgba(168, 85, 247, 0.55)',
    swatchClass: 'bg-violet-400',
  },
  {
    key: 'small',
    label: 'Small',
    maxMegapixels: 0.20,
    fill: 'rgba(14, 165, 233, 0.10)',
    stroke: 'rgba(14, 165, 233, 0.50)',
    swatchClass: 'bg-sky-400',
  },
  {
    key: 'medium',
    label: 'Medium',
    maxMegapixels: 1.20,
    fill: 'rgba(34, 197, 94, 0.08)',
    stroke: 'rgba(34, 197, 94, 0.40)',
    swatchClass: 'bg-emerald-400',
  },
]

function megapixelsToSide(mp: number): number {
  return Math.sqrt(mp * 1_000_000)
}

function scaleToPct(value: number, max: number): number {
  if (max <= 0) return 0
  return Math.max(0, Math.min(100, (value / max) * 100))
}

function DimensionMap({
  analytics,
  points,
  selectedClass,
  hasSplits,
}: {
  analytics: DatasetAnalyticsResponse
  points: AnalyticsPoint[]
  selectedClass: string
  hasSplits: boolean
}) {
  const sizeBinLookup = useMemo(() => {
    return new Map(analytics.dimensions.size_bins.map((bin) => [bin.name, bin]))
  }, [analytics.dimensions.size_bins])

  const plotMax = useMemo(() => {
    const pointMax = analytics.dimensions.points.reduce((acc, point) => {
      return Math.max(acc, point.width, point.height)
    }, 1)
    const mediumSide = megapixelsToSide(SIZE_BANDS[SIZE_BANDS.length - 1].maxMegapixels)
    const summaryMax = Math.max(analytics.summary.median_width, analytics.summary.median_height)
    return Math.max(pointMax, mediumSide * 1.08, summaryMax, 1)
  }, [analytics.dimensions.points, analytics.summary.median_height, analytics.summary.median_width])

  const scale = useCallback((value: number) => scaleToPct(value, plotMax), [plotMax])
  const plotMin = 0
  const plotMaxCoord = 110
  const plotSpan = plotMaxCoord - plotMin
  const mapX = useCallback((value: number) => plotMin + (scale(value) / 100) * plotSpan, [scale])
  const mapY = useCallback((value: number) => plotMaxCoord - (scale(value) / 100) * plotSpan, [scale])

  const medianX = mapX(analytics.summary.median_width)
  const medianY = mapY(analytics.summary.median_height)

  const sizeBands = useMemo(() => {
    return SIZE_BANDS.map((band) => {
      const bin = sizeBinLookup.get(band.key)
      return {
        ...band,
        sidePx: (scale(megapixelsToSide(band.maxMegapixels)) / 100) * plotSpan,
        count: bin?.count ?? 0,
        ratio: bin?.ratio ?? 0,
      }
    })
  }, [plotSpan, scale, sizeBinLookup])

  const sizeBandBoundaries = useMemo(() => {
    const tiny = sizeBands.find((band) => band.key === 'tiny')?.sidePx ?? 0
    const small = sizeBands.find((band) => band.key === 'small')?.sidePx ?? tiny
    const medium = sizeBands.find((band) => band.key === 'medium')?.sidePx ?? small

    return {
      tiny: Math.max(0, tiny),
      small: Math.max(tiny, small),
      medium: Math.max(small, medium),
      large: plotSpan,
    }
  }, [plotSpan, sizeBands])

  const tinyLabelX = plotMin + 1
  const smallLabelX = plotMin + sizeBandBoundaries.tiny + 1
  const mediumLabelX = plotMin + sizeBandBoundaries.small + 1
  const largeLabelX = plotMin + sizeBandBoundaries.medium + 1
  const sizeLabelY = plotMaxCoord - 1
  const medianWidthLabelX = Math.max(plotMin + 0.8, Math.min(plotMaxCoord + 4, medianX + 0.8))

  const splitLegend = [
    { label: 'Train', colorClass: 'bg-violet-500' },
    { label: 'Val', colorClass: 'bg-sky-500' },
    { label: 'Test', colorClass: 'bg-orange-500' },
  ]

  const displayedPoints = points

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-gray-400">
        <div className="flex flex-wrap items-center gap-3">
          {hasSplits ? (
            <>
              <span className="text-gray-500">Point colors by split:</span>
              {splitLegend.map((item) => (
                <span key={item.label} className="inline-flex items-center gap-1">
                  <span className={`h-2 w-2 rounded-full ${item.colorClass}`} />
                  {item.label}
                </span>
              ))}
            </>
          ) : (
            <span className="text-gray-500">No train/val/test split folders detected.</span>
          )}
        </div>
        <span className="tabular-nums">{fmtNumber(displayedPoints.length)} / {fmtNumber(analytics.dimensions.total_points)} points</span>
      </div>

      <div className="rounded-lg border border-gray-700 bg-[#0b1020]/90 p-2.5 shadow-inner">
        <svg viewBox="0 0 115 110" className="mx-auto w-full max-w-[600px] max-h-[562px] aspect-square overflow-visible rounded border border-gray-700 bg-gray-950/70">
          <rect x="0" y="0" width="115" height="110" fill="rgba(15, 23, 42, 0.92)" />

          {Array.from({ length: 11 }).map((_, i) => {
            const t = i / 10
            const pos = plotMin + t * plotSpan
            return (
              <g key={i} opacity={0.26}>
                <line x1={pos} y1={plotMin} x2={pos} y2={plotMaxCoord+5} stroke="rgba(148, 163, 184, 0.18)" strokeWidth={0.25} />
                <line x1={plotMin} y1={pos} x2={plotMaxCoord+5} y2={pos} stroke="rgba(148, 163, 184, 0.18)" strokeWidth={0.25} />
              </g>
            )
          })}

          <rect x={plotMin} y={plotMin} width={plotSpan+5} height={plotSpan} rx="2" fill="transparent" stroke="rgba(148, 163, 184, 0.2)" />

          {[...sizeBands].reverse().map((band) => {
            const side = band.sidePx
            const y = plotMaxCoord - side
            return (
              <rect
                key={band.key}
                x={plotMin}
                y={y}
                width={side}
                height={side}
                rx={1.5}
                fill={band.fill}
                stroke={band.stroke}
                strokeDasharray="2 1.5"
              />
            )
          })}

          {displayedPoints.map((point: AnalyticsPoint) => (
            <circle
              key={`${point.image_id}-${point.width}-${point.height}`}
              cx={mapX(point.width)}
              cy={mapY(point.height)}
              r={0.42}
              fill={splitColor(point.split)}
              opacity={0.28}
            />
          ))}

          <line x1={medianX} y1={plotMin} x2={medianX} y2={plotMaxCoord} stroke="rgba(255, 255, 255, 0.45)" strokeDasharray="2 2" strokeWidth={0.35} />
          <line x1={plotMin} y1={medianY} x2={plotMaxCoord+5} y2={medianY} stroke="rgba(255, 255, 255, 0.45)" strokeDasharray="2 2" strokeWidth={0.35} />

          <circle cx={medianX} cy={medianY} r={1.3} fill="rgba(255, 255, 255, 0.1)" stroke="rgba(255, 255, 255, 0.8)" strokeWidth={0.4} />
          <circle cx={medianX} cy={medianY} r={0.55} fill="white" opacity={0.95} />

          <text x={plotMin + 0.8} y={medianY - 0.8} fill="#9ca3af" fontSize={2.6} textAnchor="start">Median (height)</text>
          <text
            x={medianWidthLabelX}
            y={plotMin + 3}
            fill="#9ca3af"
            fontSize={2.6}
            textAnchor="start"
            transform={`rotate(90 ${medianWidthLabelX} ${plotMin + 3})`}
          >
            Median (width)
          </text>

          <text x={tinyLabelX} y={sizeLabelY} fill="#c4b5fd" fontSize={2.8} textAnchor="start">tiny</text>
          <text x={smallLabelX} y={sizeLabelY} fill="#7dd3fc" fontSize={2.8} textAnchor="start">small</text>
          <text x={mediumLabelX} y={sizeLabelY} fill="#86efac" fontSize={2.8} textAnchor="start">medium</text>
          <text x={largeLabelX} y={sizeLabelY} fill="#fdba74" fontSize={2.8} textAnchor="start">large</text>
        </svg>

        <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-gray-400">
          <span>Filter: {selectedClass === '__all__' ? 'All classes' : selectedClass}</span>
          <span>
            Median image size:{' '}
            <span className="tabular-nums">{fmtFloat(analytics.summary.median_image_mp, 2)} mp</span>
          </span>
          {sizeBands.map((band) => (
            <span key={band.key} className="inline-flex items-center gap-1.5">
              <span className={`h-2 w-2 rounded-full ${band.swatchClass}`} />
              {band.label} {fmtNumber(band.count)} ({pct(band.ratio)})
            </span>
          ))}
        </div>
      </div>
    </div>
  )
}

function heatColor(value: number, max: number): string {
  const t = max > 0 ? Math.max(0, Math.min(1, value / max)) : 0
  const c1 = [228, 238, 246] // cold
  const c2 = [59, 130, 246]  // mid
  const c3 = [249, 115, 22]  // warm
  let r = 0
  let g = 0
  let b = 0
  if (t < 0.6) {
    const k = t / 0.6
    r = Math.round(c1[0] * (1 - k) + c2[0] * k)
    g = Math.round(c1[1] * (1 - k) + c2[1] * k)
    b = Math.round(c1[2] * (1 - k) + c2[2] * k)
  } else {
    const k = (t - 0.6) / 0.4
    r = Math.round(c2[0] * (1 - k) + c3[0] * k)
    g = Math.round(c2[1] * (1 - k) + c3[1] * k)
    b = Math.round(c2[2] * (1 - k) + c3[2] * k)
  }
  return `rgb(${r}, ${g}, ${b})`
}

function HeatmapCanvas({
  cells,
  boxes,
  showBoxes,
}: {
  cells: number[][]
  boxes?: AnalyticsHeatmapBox[]
  showBoxes: boolean
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !cells.length || !cells[0].length) return

    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const rows = cells.length
    const cols = cells[0].length
    const max = Math.max(0, ...cells.flat())

    const w = canvas.width
    const h = canvas.height
    const cw = w / cols
    const ch = h / rows

    ctx.clearRect(0, 0, w, h)
    ctx.fillStyle = 'rgb(3, 7, 18)'
    ctx.fillRect(0, 0, w, h)

    for (let y = 0; y < rows; y += 1) {
      for (let x = 0; x < cols; x += 1) {
        ctx.fillStyle = heatColor(cells[y][x], max)
        ctx.fillRect(x * cw, y * ch, Math.ceil(cw), Math.ceil(ch))
      }
    }

    const overlayBoxes = Array.isArray(boxes) ? boxes : []

    if (showBoxes) {
      // Match the reference behavior: show the heatmap cell grid and then subtle annotation boxes.
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.18)'
      ctx.lineWidth = 0.5

      for (let x = 0; x <= cols; x += 1) {
        const px = x * cw
        ctx.beginPath()
        ctx.moveTo(px, 0)
        ctx.lineTo(px, h)
        ctx.stroke()
      }

      for (let y = 0; y <= rows; y += 1) {
        const py = y * ch
        ctx.beginPath()
        ctx.moveTo(0, py)
        ctx.lineTo(w, py)
        ctx.stroke()
      }

      ctx.strokeStyle = 'rgba(71, 85, 105, 0.22)'
      ctx.lineWidth = 0.9

      for (const box of overlayBoxes) {
        if (!Number.isFinite(box.x) || !Number.isFinite(box.y) || !Number.isFinite(box.w) || !Number.isFinite(box.h)) {
          continue
        }
        const x = Math.max(0, Math.min(w, box.x * w))
        const y = Math.max(0, Math.min(h, box.y * h))
        const bw = Math.max(1, Math.min(w - x, box.w * w))
        const bh = Math.max(1, Math.min(h - y, box.h * h))
        ctx.strokeRect(x, y, bw, bh)
      }
    }

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)'
    ctx.lineWidth = 1
    ctx.strokeRect(0.5, 0.5, w - 1, h - 1)
  }, [boxes, cells, showBoxes])

  return (
    <canvas
      ref={canvasRef}
      width={500}
      height={500}
      className="mx-auto w-full max-w-[760px] aspect-square rounded border border-gray-700 bg-gray-950/70"
      aria-label="Annotation heat map"
    />
  )
}

function SummaryCards({ analytics }: { analytics: DatasetAnalyticsResponse }) {
  const s = analytics.summary
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
      <div className="panel p-4">
        <p className="text-xs text-gray-500">Number of Images</p>
        <p className="text-4xl font-semibold text-gray-100 mt-1 tabular-nums">{fmtNumber(s.total_images)}</p>
        <p className="text-sm text-gray-400 mt-3">{fmtNumber(s.missing_annotations)} missing annotations</p>
        <p className="text-sm text-blue-300">{fmtNumber(s.null_examples)} null examples</p>
      </div>

      <div className="panel p-4">
        <p className="text-xs text-gray-500">Number of Annotations</p>
        <p className="text-4xl font-semibold text-gray-100 mt-1 tabular-nums">{fmtNumber(s.total_annotations)}</p>
        <p className="text-sm text-gray-400 mt-3">{fmtFloat(s.avg_annotations_per_image, 1)} per image (average)</p>
        <p className="text-sm text-gray-300">Across {fmtNumber(s.total_classes)} classes</p>
      </div>

      <div className="panel p-4">
        <p className="text-xs text-gray-500">Average Image Size</p>
        <p className="text-4xl font-semibold text-gray-100 mt-1 tabular-nums">{fmtFloat(s.avg_image_mp)} mp</p>
        <p className="text-sm text-gray-400 mt-3">from {fmtFloat(s.min_image_mp)} mp</p>
        <p className="text-sm text-blue-300">to {fmtFloat(s.max_image_mp)} mp</p>
      </div>

      <div className="panel p-4">
        <p className="text-xs text-gray-500">Median Image Ratio</p>
        <p className="text-4xl font-semibold text-gray-100 mt-1 tabular-nums">
          {s.median_width}x{s.median_height}
        </p>
        <p className="text-sm text-gray-400 mt-3">{s.median_ratio_label}</p>
      </div>
    </div>
  )
}

function ClassRow({ item, maxCount, hasSplits }: { item: AnalyticsClassItem; maxCount: number; hasSplits: boolean }) {
  const [hoveredSplit, setHoveredSplit] = useState<SplitHoverState | null>(null)
  const popupRef = useRef<HTMLDivElement | null>(null)
  const hoverFrameRef = useRef<number | null>(null)
  const pointerPosRef = useRef({ x: 0, y: 0 })
  const total = Math.max(1, item.total)
  const trainW = (item.splits.train / total) * 100
  const valW = (item.splits.val / total) * 100
  const testW = (item.splits.test / total) * 100

  const splitBars = [
    { ...SPLIT_META[0], count: item.splits.train, width: trainW },
    { ...SPLIT_META[1], count: item.splits.val, width: valW },
    { ...SPLIT_META[2], count: item.splits.test, width: testW },
  ]

  useEffect(() => {
    return () => {
      if (hoverFrameRef.current !== null) {
        cancelAnimationFrame(hoverFrameRef.current)
      }
    }
  }, [])

  const setPopupPosition = (x: number, y: number) => {
    const node = popupRef.current
    if (!node) return

    const offsetX = 16
    const offsetY = 16
    const tooltipW = node.offsetWidth || 120
    const tooltipH = node.offsetHeight || 36

    let left = x + offsetX
    let top = y + offsetY

    if (left + tooltipW > window.innerWidth - 8) {
      left = x - tooltipW - offsetX
    }
    if (top + tooltipH > window.innerHeight - 8) {
      top = y - tooltipH - offsetY
    }

    node.style.left = `${left}px`
    node.style.top = `${top}px`
  }

  const openHover = (split: (typeof splitBars)[number], x: number, y: number) => {
    pointerPosRef.current = { x, y }

    setHoveredSplit({
      key: split.key,
      label: split.label,
      count: split.count,
    })

    setPopupPosition(x, y)
  }

  const scheduleHoverPosition = (x: number, y: number) => {
    pointerPosRef.current = { x, y }

    if (hoverFrameRef.current !== null) {
      cancelAnimationFrame(hoverFrameRef.current)
    }

    hoverFrameRef.current = requestAnimationFrame(() => {
      hoverFrameRef.current = null
      setPopupPosition(pointerPosRef.current.x, pointerPosRef.current.y)
    })
  }

  useLayoutEffect(() => {
    if (!hoveredSplit) return
    setPopupPosition(pointerPosRef.current.x, pointerPosRef.current.y)
  }, [hoveredSplit])

  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline gap-2 text-sm min-w-0">
        <span className="text-gray-100 font-medium truncate">{item.label}</span>
        <span className="text-gray-400 tabular-nums shrink-0">{fmtNumber(item.total)}</span>
      </div>

      <div className="relative h-2 overflow-visible">
        {hasSplits ? (
          <div className="flex h-full rounded-full bg-gray-800 border border-gray-700 overflow-visible">
            {splitBars.map((split, index) => {
              const isFirst = index === 0
              const isLast = index === splitBars.length - 1
              const isHovered = hoveredSplit?.key === split.key

              return (
                <button
                  key={split.key}
                  type="button"
                  className={[
                    'relative h-full transition-all duration-150 ease-out focus:outline-none',
                    split.colorClass,
                    isFirst ? 'rounded-l-full' : '',
                    isLast ? 'rounded-r-full' : '',
                    split.width > 0 ? 'hover:brightness-110' : '',
                    isHovered ? 'brightness-110 scale-y-[1.15]' : '',
                  ].join(' ')}
                  style={{ width: `${split.width}%` }}
                  aria-label={`${split.label} ${fmtNumber(split.count)}`}
                  onMouseEnter={(event) => openHover(split, event.clientX, event.clientY)}
                  onMouseMove={(event) => scheduleHoverPosition(event.clientX, event.clientY)}
                  onMouseLeave={() => setHoveredSplit(null)}
                  onFocus={(event) => {
                    const rect = event.currentTarget.getBoundingClientRect()
                    openHover(split, rect.left + rect.width / 2, rect.top + rect.height / 2)
                  }}
                  onBlur={() => setHoveredSplit(null)}
                >
                </button>
              )
            })}
          </div>
        ) : (
          <div
            className="h-full rounded-full bg-violet-500 border border-violet-400/60"
            style={{ width: `${(item.total / Math.max(1, maxCount)) * 100}%` }}
          />
        )}

        {hoveredSplit && (
          <div
            ref={popupRef}
            className={[
              'pointer-events-none fixed z-50 rounded-md bg-gray-950 px-2 py-1 text-xs font-semibold text-gray-100',
              'shadow-lg border border-gray-700 whitespace-nowrap',
            ].join(' ')}
            style={{ left: 0, top: 0 }}
            role="status"
            aria-live="polite"
          >
            <span className={`inline-block h-2 w-2 rounded-full ${SPLIT_META.find((split) => split.key === hoveredSplit.key)?.colorClass ?? 'bg-gray-500'} mr-1.5 align-middle`} />
            {hoveredSplit.label} - {fmtNumber(hoveredSplit.count)}
          </div>
        )}
      </div>
    </div>
  )
}

function Histogram({
  bins,
  selectedLabel,
  onSelect,
}: {
  bins: AnalyticsHistogramBin[]
  selectedLabel: string | null
  onSelect: (label: string) => void
}) {
  const maxCount = Math.max(1, ...bins.map((b) => b.count))
  const chartTop = 24
  const chartBottom = 250
  const chartHeight = chartBottom - chartTop
  const axisLeft = 54
  const axisRight = 638
  const barW = 66
  const gap = 18
  const startX = 66
  const ticks = 5
  const axisCenterX = (axisLeft + axisRight) / 2
  const axisCenterY = (chartTop + chartBottom) / 2
  const yAxisTitleX = 10

  return (
    <svg viewBox="0 0 640 320" className="w-full h-full" role="img" aria-label="Histogram of object count by image">
      {Array.from({ length: ticks + 1 }).map((_, i) => {
        const ratio = i / ticks
        const y = chartBottom - ratio * chartHeight
        const value = Math.round(ratio * maxCount)

        return (
          <g key={`tick-${i}`}>
            <line x1={axisLeft} y1={y} x2={axisRight} y2={y} stroke="rgba(148, 163, 184, 0.18)" strokeDasharray="2 2" />
            <text x={axisLeft - 12} y={y} dominantBaseline="central" textAnchor="end" fill="#6b7280" fontSize={11}>
              {fmtNumber(value)}
            </text>
          </g>
        )
      })}

      {bins.map((bin, i) => {
        const x = startX + i * (barW + gap)
        const rawHeight = (bin.count / maxCount) * chartHeight
        const h = bin.count > 0 ? Math.max(2, rawHeight) : 0
        const y = chartBottom - h
        const isSelected = selectedLabel === bin.label

        return (
          <g
            key={bin.label}
            role="button"
            tabIndex={0}
            aria-pressed={isSelected}
            aria-label={`Bucket ${bin.label} with ${fmtNumber(bin.count)} images`}
            className="cursor-pointer focus:outline-none"
            onClick={() => onSelect(bin.label)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault()
                onSelect(bin.label)
              }
            }}
          >
            <rect x={x} y={chartTop} width={barW} height={chartHeight + 44} fill="transparent" />
            <rect
              x={x}
              y={y}
              width={barW}
              height={h}
              rx={4}
              fill={isSelected ? 'rgba(229, 231, 235, 0.95)' : 'rgba(148, 163, 184, 0.25)'}
              stroke={isSelected ? 'rgba(229, 231, 235, 1)' : 'rgba(148, 163, 184, 0.55)'}
              strokeWidth={isSelected ? 2 : 1.25}
            />
            {bin.count > 0 && (
              <text x={x + barW / 2} y={Math.max(14, y - 9)} fill={isSelected ? '#f3f4f6' : '#94a3b8'} fontSize={11} textAnchor="middle">
                {fmtNumber(bin.count)}
              </text>
            )}
            <text x={x + barW / 2} y={282} fill={isSelected ? '#f3f4f6' : '#94a3b8'} fontSize={12} textAnchor="middle">
              {bin.label}
            </text>
          </g>
        )
      })}

      <line x1={axisLeft} y1={chartBottom} x2={axisRight} y2={chartBottom} stroke="rgba(107,114,128,0.65)" strokeWidth={1} />
      <text x={axisCenterX} y={306} fill="#6b7280" fontSize={12} textAnchor="middle">
        Annotation count bucket
      </text>
      <text transform={`translate(${yAxisTitleX}, ${axisCenterY}) rotate(-90)`} fill="#6b7280" fontSize={12} textAnchor="middle">
        Images
      </text>
    </svg>
  )
}

function HistogramImagePanel({
  selectedBucket,
  items,
  selectedClass,
  openingImageId,
  onOpenImage,
  onReset,
}: {
  selectedBucket: string | null
  items: HistogramImageItem[]
  selectedClass: string
  openingImageId: number | null
  onOpenImage: (imageId: number) => Promise<void>
  onReset: () => void
}) {
  return (
    <div className="panel p-3 bg-gray-900/40 h-[380px] min-h-0 flex flex-col">
      <div className="flex items-center justify-between gap-3">
        <h3 className="text-base font-semibold text-gray-100">Images</h3>
        {selectedBucket && (
          <button type="button" className="btn-ghost text-xs text-gray-400 py-1 px-2" onClick={onReset}>
            Reset
          </button>
        )}
      </div>

      {!selectedBucket ? (
        <div className="mt-3 flex min-h-[300px] flex-1 items-center justify-center rounded-lg border border-dashed border-gray-700 bg-gray-950/40 px-6">
          <p className="max-w-sm text-center text-sm text-gray-400">
            Click a bar on the histogram to view the corresponding image(s).
          </p>
        </div>
      ) : items.length === 0 ? (
        <div className="mt-3 flex min-h-[300px] flex-1 items-center justify-center rounded-lg border border-gray-700 bg-gray-950/40 px-6">
          <p className="max-w-sm text-center text-sm text-gray-400">
            No images were found in bucket <span className="text-gray-200">{selectedBucket}</span>
            {selectedClass !== '__all__' ? ` for class "${selectedClass}".` : '.'}
          </p>
        </div>
      ) : (
        <>
          <p className="mt-2 text-xs text-gray-400">
            {fmtNumber(items.length)} image(s) in bucket <span className="text-gray-200">{selectedBucket}</span>
            {selectedClass !== '__all__' ? ` for class "${selectedClass}".` : '.'}
          </p>

          <div className="mt-2 flex-1 min-h-0 overflow-y-auto pr-1">
            <div className="grid grid-cols-2 gap-3 2xl:grid-cols-3">
              {items.map((item) => (
                <button
                  key={item.imageId}
                  type="button"
                  title={item.relPath}
                  className="group overflow-hidden rounded-md border border-gray-700 bg-gray-950/70 text-left transition hover:border-gray-500 disabled:opacity-60"
                  onClick={() => {
                    void onOpenImage(item.imageId)
                  }}
                  disabled={openingImageId !== null}
                >
                  <div className="relative aspect-[4/3] bg-gray-950">
                    <img
                      src={api.getThumbnailUrl(item.imageId)}
                      alt={item.filename}
                      className="h-full w-full object-cover transition duration-200 group-hover:scale-[1.03]"
                      loading="lazy"
                    />
                    <span className="absolute right-1.5 top-1.5 rounded bg-black/65 px-1.5 py-0.5 text-[10px] font-semibold text-gray-100">
                      {fmtNumber(item.objectCount)}
                    </span>
                    <span
                      className={[
                        'absolute bottom-1.5 left-1.5 rounded border px-1.5 py-0.5 text-[10px] font-semibold',
                        splitBadgeTone(item.split),
                      ].join(' ')}
                    >
                      {splitBadgeText(item.split)}
                    </span>
                  </div>

                  <p className="truncate px-2 py-1.5 text-xs text-gray-200" title={item.relPath}>
                    {openingImageId === item.imageId ? 'Opening…' : item.filename}
                  </p>
                </button>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  )
}

export default function AnalyticsPage() {
  const datasetPath = useStore((s) => s.datasetPath)
  const labels = useStore((s) => s.labels)
  const images = useStore((s) => s.images)
  const navigateToImage = useStore((s) => s.navigateTo)
  const navigate = useNavigate()

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [analytics, setAnalytics] = useState<DatasetAnalyticsResponse | null>(null)
  const [search, setSearch] = useState('')
  const [selectedClass, setSelectedClass] = useState('__all__')
  const [selectedHistogramBucket, setSelectedHistogramBucket] = useState<string | null>(null)
  const [openingHistogramImageId, setOpeningHistogramImageId] = useState<number | null>(null)
  const [heatmapClass, setHeatmapClass] = useState('__all__')
  const [heatmapGridSize, setHeatmapGridSize] = useState(50)
  const [showHeatmapBoxes, setShowHeatmapBoxes] = useState(false)

  const fetchAnalytics = useCallback(async () => {
    if (!datasetPath) return
    setLoading(true)
    setError(null)
    try {
      const payload = await api.getDatasetAnalytics({
        gridSize: heatmapGridSize,
        maxPoints: 5000,
        className: heatmapClass === '__all__' ? undefined : heatmapClass,
      })
      setAnalytics(payload)
    } catch (err: unknown) {
      const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to load analytics'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }, [datasetPath, heatmapClass, heatmapGridSize])

  useEffect(() => {
    void fetchAnalytics()
  }, [fetchAnalytics])

  const classItems = useMemo(() => {
    const items = analytics?.classes.items ?? []
    const q = search.trim().toLowerCase()
    if (!q) return items
    return items.filter((item) => item.label.toLowerCase().includes(q))
  }, [analytics, search])

  const dimensionPoints = useMemo(() => analytics?.dimensions.points ?? [], [analytics])

  const filteredDimensionPoints = useMemo(() => {
    if (selectedClass === '__all__') return dimensionPoints
    return dimensionPoints.filter((p) => (p.class_counts[selectedClass] ?? 0) > 0)
  }, [dimensionPoints, selectedClass])

  const filteredHistogram = useMemo(() => {
    if (selectedClass === '__all__') {
      return analytics?.histogram.bins ?? HIST_LABELS.map((label) => ({
        label,
        count: 0,
        ratio: 0,
      }))
    }

    const bins = new Map<string, number>()
    for (const label of HIST_LABELS) bins.set(label, 0)

    for (const p of dimensionPoints) {
      const value = p.class_counts[selectedClass] ?? 0
      const b = bucketCount(value)
      bins.set(b, (bins.get(b) ?? 0) + 1)
    }

    return HIST_LABELS.map((label) => ({
      label,
      count: bins.get(label) ?? 0,
      ratio: dimensionPoints.length > 0 ? (bins.get(label) ?? 0) / dimensionPoints.length : 0,
    }))
  }, [analytics?.histogram.bins, dimensionPoints, selectedClass])

  const imageInfoById = useMemo(() => {
    return new Map(images.map((image) => [image.id, image]))
  }, [images])

  const histogramImagesByBucket = useMemo(() => {
    const grouped = new Map<string, HistogramImageItem[]>()
    for (const label of HIST_LABELS) {
      grouped.set(label, [])
    }

    for (const point of dimensionPoints) {
      const image = imageInfoById.get(point.image_id)
      if (!image) continue

      const objectCount = selectedClass === '__all__'
        ? point.objects
        : (point.class_counts[selectedClass] ?? 0)

      const bucketLabel = bucketCount(objectCount)
      grouped.get(bucketLabel)?.push({
        imageId: point.image_id,
        filename: image.filename,
        relPath: image.rel_path,
        split: point.split,
        objectCount,
      })
    }

    return grouped
  }, [dimensionPoints, imageInfoById, selectedClass])

  const selectedHistogramImages = useMemo(() => {
    if (!selectedHistogramBucket) return []
    return histogramImagesByBucket.get(selectedHistogramBucket) ?? []
  }, [histogramImagesByBucket, selectedHistogramBucket])

  useEffect(() => {
    setSelectedHistogramBucket(null)
  }, [selectedClass, analytics?.generated_at])

  const openHistogramImage = useCallback(async (imageId: number) => {
    setOpeningHistogramImageId(imageId)
    try {
      await navigateToImage(imageId)
      navigate('/annotate')
    } finally {
      setOpeningHistogramImageId((current) => (current === imageId ? null : current))
    }
  }, [navigate, navigateToImage])

  const maxClassCount = useMemo(() => {
    return Math.max(1, ...classItems.map((item) => item.total))
  }, [classItems])

  const heatmapClassOptions = useMemo(() => {
    const seen = new Set<string>()
    const merged: string[] = []

    for (const label of labels) {
      const value = String(label || '').trim()
      if (!value || seen.has(value)) continue
      seen.add(value)
      merged.push(value)
    }

    for (const item of analytics?.classes.items ?? []) {
      const value = String(item.label || '').trim()
      if (!value || seen.has(value)) continue
      seen.add(value)
      merged.push(value)
    }

    merged.sort((a, b) => a.localeCompare(b))
    return ['__all__', ...merged]
  }, [analytics?.classes.items, labels])

  useEffect(() => {
    if (heatmapClass !== '__all__' && !heatmapClassOptions.includes(heatmapClass)) {
      setHeatmapClass('__all__')
    }
  }, [heatmapClass, heatmapClassOptions])

  if (!datasetPath) {
    return (
      <div className="h-[100dvh] overflow-y-auto bg-gray-900 text-gray-200 px-4 py-10">
        <div className="max-w-3xl mx-auto space-y-4">
          <div className="flex items-center gap-3">
            <Link to="/annotate" className="btn-secondary text-sm py-1.5 px-3">← Annotator</Link>
            <Link to="/setup" className="btn-ghost text-sm text-gray-500 py-1.5 px-2">Setup</Link>
            <Link to="/collector" className="btn-ghost text-sm text-gray-500 py-1.5 px-2">Collector</Link>
          </div>
          <div className="panel p-5">
            <h1 className="text-2xl font-semibold text-gray-100">Dataset Analytics</h1>
            <p className="text-sm text-gray-400 mt-2">Load a dataset first from Setup to generate analytics.</p>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="h-[100dvh] overflow-y-auto bg-gray-900 text-gray-200 px-4 py-6">
      <div className="max-w-[1400px] mx-auto space-y-5 pb-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <Link to="/annotate" className="btn-secondary text-sm py-1.5 px-3">← Annotator</Link>
            <Link to="/collector" className="btn-ghost text-sm text-gray-500 py-1.5 px-2">Collector</Link>
            <Link to="/setup" className="btn-ghost text-sm text-gray-500 py-1.5 px-2">Setup</Link>
          </div>

          <button
            type="button"
            className="btn-primary"
            onClick={() => { void fetchAnalytics() }}
            disabled={loading}
          >
            {loading ? 'Regenerating…' : 'Regenerate'}
          </button>
        </div>

        <div className="panel p-4">
          <h1 className="text-3xl font-semibold text-gray-100">Dataset Analytics</h1>
          <p className="text-sm text-gray-400 mt-2">
            Generated on {analytics ? fmtDateLocal(analytics.generated_at) : '—'}
          </p>
          <p className="text-xs text-gray-500 mt-1">Source: saved annotations only</p>
        </div>

        {error && (
          <div className="rounded border border-red-700/60 bg-red-900/20 px-3 py-2 text-sm text-red-200">
            {error}
          </div>
        )}

        {loading && !analytics && (
          <div className="panel p-4 text-sm text-gray-300">Generating analytics…</div>
        )}

        {analytics && (
          <>
            <SummaryCards analytics={analytics} />

            <section className="panel p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-xl font-semibold text-gray-100">Classes</h2>
                  <p className="text-sm text-gray-400">Overview of the number of annotations for each class.</p>
                </div>

                <input
                  className="input w-[280px]"
                  placeholder="Search by class name"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
              </div>

              {analytics.classes.has_splits && (
                <div className="flex items-center gap-4 text-xs text-gray-400">
                  <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-violet-500" />Train</span>
                  <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-sky-500" />Val</span>
                  <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-orange-500" />Test</span>
                </div>
              )}

              <div className="space-y-4">
                {classItems.map((item) => (
                  <ClassRow
                    key={item.label}
                    item={item}
                    maxCount={maxClassCount}
                    hasSplits={analytics.classes.has_splits}
                  />
                ))}
              </div>
            </section>

            <section className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <div className="panel p-4 space-y-3">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h2 className="text-xl font-semibold text-gray-100">Dimension Insights</h2>
                    <p className="text-sm text-gray-400">Overview of image sizes and aspect ratios across the dataset.</p>
                  </div>
                  <select
                    className="select w-[180px] self-start"
                    value={selectedClass}
                    onChange={(e) => setSelectedClass(e.target.value)}
                  >
                    <option value="__all__">All classes</option>
                    {labels.map((label) => (
                      <option key={label} value={label}>{label}</option>
                    ))}
                  </select>
                </div>

                <DimensionMap
                  analytics={analytics}
                  points={filteredDimensionPoints}
                  selectedClass={selectedClass}
                  hasSplits={analytics.classes.has_splits}
                />

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div className="panel p-3 bg-gray-900/40 h-full">
                    <p className="text-sm font-semibold text-gray-100">Sizes</p>
                    <div className="space-y-2 mt-3">
                      {analytics.dimensions.size_bins.map((bin) => (
                        <div key={bin.name}>
                          <div className="flex justify-between text-xs text-gray-400">
                            <span>{bin.name}</span>
                            <span>{fmtNumber(bin.count)}</span>
                          </div>
                          <div className="progress-track mt-1">
                            <div className="progress-fill" style={{ width: pct(bin.ratio) }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="panel p-3 bg-gray-900/40 h-full">
                    <p className="text-sm font-semibold text-gray-100">Aspect Ratios</p>
                    <div className="space-y-2 mt-3">
                      {analytics.dimensions.aspect_bins.map((bin) => (
                        <div key={bin.name}>
                          <div className="flex justify-between text-xs text-gray-400">
                            <span>{bin.name}</span>
                            <span>{fmtNumber(bin.count)}</span>
                          </div>
                          <div className="progress-track mt-1">
                            <div className="progress-fill" style={{ width: pct(bin.ratio) }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              <div className="panel p-4 space-y-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h2 className="text-xl font-semibold text-gray-100">Annotation Heat Map</h2>
                    <p className="text-sm text-gray-400">Shows where annotations are concentrated. Color gradients reflect annotations per grid cell.</p>
                  </div>

                  <select
                    className="select w-[180px] self-start"
                    value={heatmapClass}
                    onChange={(e) => setHeatmapClass(e.target.value)}
                  >
                    <option value="__all__">All classes</option>
                    {heatmapClassOptions
                      .filter((label) => label !== '__all__')
                      .map((label) => (
                        <option key={label} value={label}>{label}</option>
                      ))}
                  </select>
                </div>

                <div className="rounded-lg border border-gray-700 bg-[#0b1020]/90 p-2.5 shadow-inner">
                  <div className="flex justify-center">
                    <HeatmapCanvas
                      cells={analytics.heatmap.cells}
                      boxes={analytics.heatmap.boxes ?? []}
                      showBoxes={showHeatmapBoxes}
                    />
                  </div>
                </div>

                <div className="rounded-lg border border-gray-700 bg-gray-900/30 p-3 space-y-3">
                  <p className="text-center text-sm font-semibold text-gray-200">Legend (# of annotations per grid)</p>

                  <div className="grid grid-cols-5 gap-2 text-[11px] text-gray-400">
                    <div>Min ({analytics.heatmap.stats.min})</div>
                    <div className="text-center">Q1 ({analytics.heatmap.stats.q1})</div>
                    <div className="text-center">Median ({analytics.heatmap.stats.median})</div>
                    <div className="text-center">Q3 ({analytics.heatmap.stats.q3})</div>
                    <div className="text-right">Max ({analytics.heatmap.stats.max})</div>
                  </div>

                  <div
                    className="h-4 w-full rounded-full border border-gray-700"
                    style={{
                      background:
                        'linear-gradient(90deg, rgb(255,255,255) 0%, rgb(173,216,230) 25%, rgb(48,132,206) 50%, rgb(255,127,14) 75%, rgb(214,39,40) 100%)',
                    }}
                  />

                  <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                    <label className="inline-flex items-center gap-2 text-xs text-gray-300">
                      <span className="text-gray-400">Grid Size</span>
                      <select
                        className="select w-[132px]"
                        value={heatmapGridSize}
                        onChange={(e) => setHeatmapGridSize(Number(e.target.value))}
                      >
                        {HEATMAP_GRID_OPTIONS.map((size) => (
                          <option key={size} value={size}>{size} x {size}</option>
                        ))}
                      </select>
                    </label>

                    <label className="inline-flex items-center gap-2 text-xs text-gray-300 select-none">
                      <button
                        type="button"
                        role="switch"
                        aria-checked={showHeatmapBoxes}
                        onClick={() => setShowHeatmapBoxes((v) => !v)}
                        className={[
                          'relative inline-flex h-6 w-11 items-center rounded-full border transition-colors',
                          showHeatmapBoxes
                            ? 'bg-sky-600/70 border-sky-400/70'
                            : 'bg-gray-800 border-gray-600',
                        ].join(' ')}
                      >
                        <span
                          className={[
                            'inline-block h-4 w-4 transform rounded-full bg-white transition-transform',
                            showHeatmapBoxes ? 'translate-x-6' : 'translate-x-1',
                          ].join(' ')}
                        />
                      </button>
                      Show Boxes
                    </label>
                  </div>
                </div>
              </div>
            </section>

            <section className="panel p-4 space-y-3">
              <h2 className="text-xl font-semibold text-gray-100">Histogram of Object Count by Image</h2>
              <p className="text-sm text-gray-400">
                Distribution of object counts per image{selectedClass !== '__all__' ? ` for ${selectedClass}` : ''}. Click a bar to inspect the corresponding images.
              </p>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
                <div className="panel p-2 bg-gray-900/40 h-[380px] min-h-0">
                  <div className="h-full w-full flex items-center justify-center">
                    <div className="h-full w-full max-w-[680px] translate-y-2">
                      <Histogram
                        bins={filteredHistogram}
                        selectedLabel={selectedHistogramBucket}
                        onSelect={(label) => {
                          setSelectedHistogramBucket((current) => (current === label ? null : label))
                        }}
                      />
                    </div>
                  </div>
                </div>

                <HistogramImagePanel
                  selectedBucket={selectedHistogramBucket}
                  items={selectedHistogramImages}
                  selectedClass={selectedClass}
                  openingImageId={openingHistogramImageId}
                  onOpenImage={openHistogramImage}
                  onReset={() => setSelectedHistogramBucket(null)}
                />
              </div>
            </section>

            <section className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <div className="panel p-4">
                <h2 className="text-xl font-semibold text-gray-100">Quality Checks</h2>
                <div className="mt-3 space-y-2 text-sm">
                  <div className="flex justify-between text-gray-300"><span>Missing annotation images</span><span className="tabular-nums">{fmtNumber(analytics.quality_checks.missing_annotation_images)}</span></div>
                  <div className="flex justify-between text-gray-300"><span>Null examples</span><span className="tabular-nums">{fmtNumber(analytics.quality_checks.null_examples)}</span></div>
                  <div className="flex justify-between text-gray-300"><span>Empty label annotations</span><span className="tabular-nums">{fmtNumber(analytics.quality_checks.null_label_annotations)}</span></div>
                  <div className="flex justify-between text-gray-300"><span>Unknown label annotations</span><span className="tabular-nums">{fmtNumber(analytics.quality_checks.unknown_label_annotations)}</span></div>
                  <div className="flex justify-between text-gray-300"><span>Tiny boxes</span><span className="tabular-nums">{fmtNumber(analytics.quality_checks.tiny_boxes)}</span></div>
                  <div className="flex justify-between text-gray-300"><span>Unreadable image sizes</span><span className="tabular-nums">{fmtNumber(analytics.quality_checks.invalid_size_images)}</span></div>
                </div>
              </div>

              <div className="panel p-4">
                <h2 className="text-xl font-semibold text-gray-100">Export Readiness</h2>
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {analytics.export_readiness.detected_formats.length > 0 ? (
                    analytics.export_readiness.detected_formats.map((fmt) => (
                      <span key={fmt} className="badge-blue">{formatExportLabel(fmt)}</span>
                    ))
                  ) : (
                    <span className="text-sm text-gray-500">No detected export formats.</span>
                  )}
                </div>

                <p className="text-sm text-gray-400 mt-3">Recommended formats</p>
                <div className="mt-1 flex flex-wrap gap-1.5">
                  {analytics.export_readiness.recommended_formats.map((fmt) => (
                    <span key={fmt} className="badge-gray">{formatExportLabel(fmt)}</span>
                  ))}
                </div>

                {analytics.export_readiness.warnings.length > 0 && (
                  <div className="mt-3 rounded border border-amber-700/60 bg-amber-900/20 p-2 space-y-1">
                    {analytics.export_readiness.warnings.map((w) => (
                      <p key={w} className="text-xs text-amber-200">{w}</p>
                    ))}
                  </div>
                )}
              </div>
            </section>


          </>
        )}
      </div>
    </div>
  )
}
