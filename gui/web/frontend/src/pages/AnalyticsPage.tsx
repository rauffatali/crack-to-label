import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api/client'
import { formatExportLabel } from '../lib/exportFormatLabels'
import { useStore } from '../store'
import type {
  AnalyticsClassBalanceItem,
  AnalyticsClassItem,
  AnalyticsClassSizeItem,
  AnalyticsCooccurrence,
  AnalyticsDendrogramMerge,
  AnalyticsHeatmapBox,
  AnalyticsHistogramBin,
  AnalyticsObjectDistributionClass,
  AnalyticsPoint,
  AnalyticsSizeInstance,
  DatasetAnalyticsResponse,
} from '../types'

const HIST_LABELS = ['0', '1', '2-4', '5-7', '8-10', '11-13', '14+']
const HEATMAP_GRID_OPTIONS = [10, 20, 30, 40, 50, 60, 80, 100]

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
  // 4-stop density gradient: white -> blue -> orange -> red.
  // Stops are evenly spaced at t = 0, 1/3, 2/3, 1 so cell colours match the
  // legend strip shown below the heatmap canvas.
  const stops: Array<[number, number, number]> = [
    [255, 255, 255], // 0.00 - white  (no / very few annotations)
    [48, 132, 206],  // 0.33 - blue   (low density)
    [255, 127, 14],  // 0.67 - orange (high density)
    [214, 39, 40],   // 1.00 - red    (max density)
  ]

  const segments = stops.length - 1
  const scaled = t * segments
  const i = Math.min(segments - 1, Math.max(0, Math.floor(scaled)))
  const k = scaled - i
  const [r1, g1, b1] = stops[i]
  const [r2, g2, b2] = stops[i + 1]
  const r = Math.round(r1 * (1 - k) + r2 * k)
  const g = Math.round(g1 * (1 - k) + g2 * k)
  const b = Math.round(b1 * (1 - k) + b2 * k)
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
    ctx.fillStyle = 'rgb(255, 255, 255)'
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

// ────────────────────────────────────────────────────────────────────────────
// Enriched analytics visualizations (between Heat Map and Histogram)
// Four high-density, relationship-first charts:
//   1. ClassBubbleQuadrant  — class balance (frequency × density × size plane)
//   2. LiftDendrogramMatrix — class co-occurrence (lift + hierarchical cluster)
//   3. ObjectDistributionCdf — per-class CDF + tail fingerprints
//   4. SizeEllipseOverlay   — per-class 1σ ellipses in area × height space
// ────────────────────────────────────────────────────────────────────────────

// Deterministic, colorblind-friendly class palette (categorical).
const CLASS_PALETTE = [
  '#60a5fa', '#f97316', '#34d399', '#f472b6', '#fbbf24',
  '#a78bfa', '#22d3ee', '#fb7185', '#4ade80', '#c084fc',
  '#38bdf8', '#facc15', '#fb923c', '#818cf8', '#2dd4bf',
  '#e879f9', '#f87171', '#84cc16', '#06b6d4', '#eab308',
]

function classColor(label: string, index: number): string {
  if (index >= 0 && index < CLASS_PALETTE.length) return CLASS_PALETTE[index]
  let hash = 0
  for (let i = 0; i < label.length; i += 1) {
    hash = (hash * 31 + label.charCodeAt(i)) | 0
  }
  return CLASS_PALETTE[Math.abs(hash) % CLASS_PALETTE.length]
}

function shortLabel(label: string, max = 14): string {
  if (label.length <= max) return label
  return label.slice(0, Math.max(1, max - 1)) + '…'
}

// ── Section 1: Class Bubble Quadrant ─────────────────────────────────────────

function ClassBubbleQuadrant({ items }: { items: AnalyticsClassBalanceItem[] }) {
  const data = items.filter((it) => it.images_with_class > 0)

  // Legend lives in a separate strip below the chart, so the plot area gets
  // the full SVG width (no squeezed right gutter competing with right-edge
  // bubbles and their labels).
  const W = 940
  const H = 460
  const M = { top: 30, right: 24, bottom: 54, left: 68 }
  const plotW = W - M.left - M.right
  const plotH = H - M.top - M.bottom

  const log10 = (v: number) => Math.log(Math.max(1e-6, v)) / Math.LN10

  if (data.length === 0) {
    return (
      <div className="text-sm text-gray-500 text-center py-10">
        No class data to display.
      </div>
    )
  }

  const xs = data.map((d) => d.images_with_class)
  const ys = data.map((d) => Math.max(0.001, d.area_pct_avg))
  const xMin = Math.max(1, Math.min(...xs))
  const xMax = Math.max(xMin * 1.2, Math.max(...xs))
  const yMin = Math.max(0.001, Math.min(...ys))
  const yMax = Math.max(yMin * 1.2, Math.max(...ys))

  const lxMin = log10(xMin)
  const lxMax = log10(xMax)
  const lyMin = log10(yMin)
  const lyMax = log10(yMax)
  const lxSpan = Math.max(1e-6, lxMax - lxMin)
  const lySpan = Math.max(1e-6, lyMax - lyMin)
  // Inner plot inset keeps bubbles/labels away from corner quadrant legends.
  const plotInset = { left: 24, right: 24, top: 22, bottom: 18 }
  const plotInnerW = Math.max(40, plotW - plotInset.left - plotInset.right)
  const plotInnerH = Math.max(40, plotH - plotInset.top - plotInset.bottom)
  const fx = (v: number) =>
    M.left + plotInset.left + ((log10(v) - lxMin) / lxSpan) * plotInnerW
  const fy = (v: number) =>
    M.top + plotInset.top + plotInnerH - ((log10(v) - lyMin) / lySpan) * plotInnerH

  // Bubble radius from total object count (sqrt area scaling).
  const objMax = Math.max(1, ...data.map((d) => d.objects))
  const rMin = 6
  const rMax = 23
  const radius = (n: number) => {
    const t = Math.sqrt(n) / Math.sqrt(objMax)
    return rMin + t * (rMax - rMin)
  }

  // Color from count-per-image (sequential cyan → amber).
  const cpiMax = Math.max(1, ...data.map((d) => d.count_per_image_avg))
  const bubbleFill = (v: number) => {
    const t = Math.max(0, Math.min(1, v / cpiMax))
    const stops: Array<[number, number, number]> = [
      [96, 165, 250],   // sky-400
      [251, 191, 36],   // amber-400
      [239, 68, 68],    // red-500
    ]
    const segs = stops.length - 1
    const s = t * segs
    const i = Math.min(segs - 1, Math.max(0, Math.floor(s)))
    const k = s - i
    const a = stops[i]
    const b = stops[i + 1]
    return `rgb(${Math.round(a[0] * (1 - k) + b[0] * k)}, ${Math.round(a[1] * (1 - k) + b[1] * k)}, ${Math.round(a[2] * (1 - k) + b[2] * k)})`
  }

  // Quadrant dividers at log-medians.
  const medX = data.map((d) => d.images_with_class).sort((a, b) => a - b)[Math.floor(data.length / 2)]
  const medY = data.map((d) => Math.max(0.001, d.area_pct_avg)).sort((a, b) => a - b)[Math.floor(data.length / 2)]

  // Tick helpers: powers of 10 within range.
  const xTicks: number[] = []
  for (let p = Math.floor(lxMin); p <= Math.ceil(lxMax); p += 1) xTicks.push(10 ** p)
  const yTicks: number[] = []
  for (let p = Math.floor(lyMin); p <= Math.ceil(lyMax); p += 1) yTicks.push(10 ** p)

  return (
    <div className="w-full">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
        <defs>
          <linearGradient id="quadBgV" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="rgba(15,23,42,0.0)" />
            <stop offset="100%" stopColor="rgba(15,23,42,0.35)" />
          </linearGradient>
        </defs>

        <rect x={M.left} y={M.top} width={plotW} height={plotH} fill="rgba(15,23,42,0.5)" stroke="rgba(71,85,105,0.7)" />
        <rect x={M.left} y={M.top} width={plotW} height={plotH} fill="url(#quadBgV)" />

        {yTicks.map((t) => (
          <g key={`gy${t}`}>
            <line x1={M.left} x2={M.left + plotW} y1={fy(t)} y2={fy(t)} stroke="rgba(71,85,105,0.3)" strokeDasharray="2 3" />
            <text x={M.left - 8} y={fy(t) + 3.5} fontSize={10} fill="#94a3b8" textAnchor="end">{t >= 1 ? t : t.toFixed(2)}%</text>
          </g>
        ))}
        {xTicks.map((t) => (
          <g key={`gx${t}`}>
            <line x1={fx(t)} x2={fx(t)} y1={M.top} y2={M.top + plotH} stroke="rgba(71,85,105,0.3)" strokeDasharray="2 3" />
            <text x={fx(t)} y={M.top + plotH + 14} fontSize={10} fill="#94a3b8" textAnchor="middle">{t.toLocaleString()}</text>
          </g>
        ))}

        {medX > xMin && medX < xMax && (
          <line x1={fx(medX)} x2={fx(medX)} y1={M.top} y2={M.top + plotH} stroke="rgba(148,163,184,0.5)" strokeDasharray="4 3" />
        )}
        {medY > yMin && medY < yMax && (
          <line x1={M.left} x2={M.left + plotW} y1={fy(medY)} y2={fy(medY)} stroke="rgba(148,163,184,0.5)" strokeDasharray="4 3" />
        )}

        {/* Quadrant annotations — lifted away from plot borders so they
            don't compete with right-edge bubbles or axis ticks. */}
        {[
          { anchor: 'start' as const, x: M.left + 14, y: M.top + 18, label: 'rare & big' },
          { anchor: 'end' as const, x: M.left + plotW - 14, y: M.top + 18, label: 'common & big' },
          { anchor: 'start' as const, x: M.left + 14, y: M.top + plotH - 10, label: 'rare & small' },
          { anchor: 'end' as const, x: M.left + plotW - 14, y: M.top + plotH - 10, label: 'common & small' },
        ].map((q) => (
          <g key={`q-${q.label}`}>
            <rect
              x={q.anchor === 'start' ? q.x - 4 : q.x - 6 - q.label.length * 5.6}
              y={q.y - 11}
              width={q.label.length * 5.6 + 10}
              height={15}
              rx={3}
              fill="rgba(15,23,42,0.65)"
              stroke="rgba(71,85,105,0.6)"
            />
            <text x={q.x} y={q.y} fontSize={10} fill="#cbd5e1" textAnchor={q.anchor} fontWeight={500}>{q.label}</text>
          </g>
        ))}

        <text x={M.left + plotW / 2} y={H - 14} fontSize={11} fill="#cbd5e1" textAnchor="middle">Images containing class (log)</text>
        <text x={16} y={M.top + plotH / 2} fontSize={11} fill="#cbd5e1" textAnchor="middle" transform={`rotate(-90 16 ${M.top + plotH / 2})`}>Avg area on image (%, log)</text>

        {data.map((d) => {
          const cx = fx(Math.max(xMin, d.images_with_class))
          const cy = fy(Math.max(yMin, d.area_pct_avg))
          const r = radius(d.objects)
          // Flip label to the bubble's left when it would spill past the
          // right edge of the plot (no legend column to hide behind now).
          const flip = cx > M.left + plotW * 0.88
          const labelX = flip ? cx - r - 4 : cx + r + 4
          const labelY = cy + 3.5
          const anchor = flip ? 'end' : 'start'
          return (
            <g key={`bubble-${d.label}`}>
              <circle cx={cx} cy={cy} r={r} fill={bubbleFill(d.count_per_image_avg)} fillOpacity={0.55} stroke={bubbleFill(d.count_per_image_avg)} strokeOpacity={0.95} strokeWidth={1.25}>
                <title>{`${d.label}\nImages: ${d.images_with_class.toLocaleString()}\nObjects: ${d.objects.toLocaleString()}\nCount / image: ${d.count_per_image_avg.toFixed(2)}\nAvg area %: ${d.area_pct_avg.toFixed(2)}`}</title>
              </circle>
              <text x={labelX} y={labelY} fontSize={10.5} fill="#e2e8f0" textAnchor={anchor} style={{ pointerEvents: 'none', paintOrder: 'stroke' }} stroke="rgba(15,23,42,0.85)" strokeWidth={2.5} strokeLinejoin="round">
                {shortLabel(d.label, 18)}
              </text>
            </g>
          )
        })}

      </svg>

      <BubbleChartLegend
        rMin={rMin}
        rMax={rMax}
        objMax={objMax}
      />
    </div>
  )
}

function BubbleChartLegend({
  rMin,
  rMax,
  objMax,
}: {
  rMin: number
  rMax: number
  objMax: number
}) {
  // Three reference bubbles with their values rendered INSIDE each circle.
  // No more "1 · 1,213 · 2,425" separate number line — the eye can match
  // diameter to value in a single glance.
  const mid = Math.round(objMax / 2)
  const rMid = (rMin + rMax) / 2
  const pad = 8
  const gap = 10
  const xSmall = rMin + pad
  const xMid = xSmall + rMin + rMid + gap
  const xLarge = xMid + rMid + rMax + gap
  const stripW = xLarge + rMax + pad
  const stripH = rMax * 2 + 8
  return (
    <div className="mt-3 flex flex-wrap items-center gap-x-8 gap-y-3 rounded border border-gray-700/80 bg-gray-900/40 px-4 py-3 text-xs text-gray-300">
      <div className="flex items-center gap-3">
        <div>
          <div className="font-semibold text-gray-200 leading-tight">Bubble area</div>
          <div className="text-[11px] text-gray-400">∝ total objects</div>
        </div>
        <svg width={stripW} height={stripH} viewBox={`0 0 ${stripW} ${stripH}`} className="shrink-0">
          <g transform={`translate(0, ${stripH / 2})`}>
            <circle cx={xSmall} cy={0} r={rMin} fill="rgba(148,163,184,0.30)" stroke="#94a3b8" />
            <text x={xSmall} y={3.5} fontSize={10.5} fill="#f8fafc" textAnchor="middle" className="tabular-nums" fontWeight={600}>1</text>

            <circle cx={xMid} cy={0} r={rMid} fill="rgba(148,163,184,0.30)" stroke="#94a3b8" />
            <text x={xMid} y={3.5} fontSize={11} fill="#f8fafc" textAnchor="middle" className="tabular-nums" fontWeight={600}>
              {mid.toLocaleString()}
            </text>

            <circle cx={xLarge} cy={0} r={rMax} fill="rgba(148,163,184,0.30)" stroke="#94a3b8" />
            <text x={xLarge} y={3.5} fontSize={11} fill="#f8fafc" textAnchor="middle" className="tabular-nums" fontWeight={600}>
              {objMax.toLocaleString()}
            </text>
          </g>
        </svg>
      </div>
      <div className="flex items-center gap-3">
        <div>
          <div className="font-semibold text-gray-200 leading-tight">Fill color</div>
          <div className="text-[11px] text-gray-400">count / image (avg)</div>
        </div>
        <div className="flex flex-col gap-1">
          <svg width={180} height={14} viewBox="0 0 180 14" className="shrink-0">
            <defs>
              <linearGradient id="cpiGradStrip" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stopColor="rgb(96,165,250)" />
                <stop offset="50%" stopColor="rgb(251,191,36)" />
                <stop offset="100%" stopColor="rgb(239,68,68)" />
              </linearGradient>
            </defs>
            <rect x={0} y={3} width={180} height={8} rx={2} fill="url(#cpiGradStrip)" />
          </svg>
          <div className="flex justify-between text-[10px] text-gray-400">
            <span>low</span>
            <span>high</span>
          </div>
        </div>
      </div>
    </div>
  )
}

// ── Section 2: Lift + Dendrogram Matrix ──────────────────────────────────────

function computeDendrogramCoords(
  leafOrder: number[],
  merges: AnalyticsDendrogramMerge[],
  n: number,
): { nodeX: number[]; nodeY: Map<number, number>; maxDist: number } {
  // Leaves get y = 0..n-1 in leafOrder. Internal nodes (id >= n) are mid-y
  // of their two children; x = merge distance.
  const nodeX: number[] = new Array(n + merges.length).fill(0)
  const nodeY = new Map<number, number>()
  leafOrder.forEach((leaf, idx) => nodeY.set(leaf, idx))
  merges.forEach((m, i) => {
    const id = n + i
    const yL = nodeY.get(m.left) ?? 0
    const yR = nodeY.get(m.right) ?? 0
    nodeY.set(id, (yL + yR) / 2)
    nodeX[id] = m.distance
  })
  const maxDist = merges.reduce((a, m) => Math.max(a, m.distance), 0)
  return { nodeX, nodeY, maxDist: Math.max(1e-6, maxDist) }
}

function LiftDendrogramMatrix({ cooc }: { cooc: AnalyticsCooccurrence }) {
  const { labels, counts, lift, dendrogram_leaves: leaves, dendrogram_merges: merges } = cooc
  const n = labels.length

  if (n < 2) {
    return (
      <div className="text-sm text-gray-500 text-center py-10">
        Co-occurrence needs at least 2 classes.
      </div>
    )
  }

  // Order labels by dendrogram leaf order so clusters sit adjacent.
  const order = leaves && leaves.length === n ? leaves : labels.map((_, i) => i)
  const orderedLabels = order.map((i) => labels[i])

  // Layout is laid out left-to-right with no filler gaps:
  //   [ dendroW ][ tickW ][ rowLabelW ][ gap ][ matrix ]
  //   └─ column header height above matrix reserved for rotated class names.
  const longestLabelChars = Math.min(
    14,
    Math.max(3, ...orderedLabels.map((l) => shortLabel(l, 18).length)),
  )
  const dendroW = Math.max(60, Math.min(90, 10 * n))
  const tickW = 8
  const rowLabelW = Math.max(30, longestLabelChars * 5.8 + 6)
  const colGap = 6
  const cell = Math.max(28, Math.min(62, Math.floor(440 / n)))
  const labelAngleRad = (50 * Math.PI) / 180
  const colHeaderH = Math.max(
    56,
    Math.min(96, Math.ceil(longestLabelChars * 6.2 * Math.sin(labelAngleRad)) + 18),
  )
  const matrixSize = cell * n
  const matrixX = dendroW + tickW + rowLabelW + colGap
  const W = matrixX + matrixSize + 15
  const H = colHeaderH + matrixSize + 20

  const { nodeX, nodeY, maxDist } = computeDendrogramCoords(order, merges, n)

  const dendroCurveK = 2
  const dendroX = (d: number) => {
    const t = Math.min(1, Math.max(0, d / maxDist))
    return dendroW - Math.pow(t, dendroCurveK) * (dendroW - 4)
  }
  const leafY = (i: number) => colHeaderH + i * cell + cell / 2

  // Diverging color ramp for lift (1 = neutral white; >1 blue, <1 amber).
  const liftColor = (v: number): string => {
    if (!Number.isFinite(v) || v <= 0) return 'rgba(75,85,99,0.25)'
    const logV = Math.log(v)
    const t = Math.max(-1, Math.min(1, logV / Math.log(3)))
    if (t >= 0) {
      const k = t
      return `rgb(${Math.round(248 * (1 - k) + 59 * k)}, ${Math.round(250 * (1 - k) + 130 * k)}, ${Math.round(252 * (1 - k) + 246 * k)})`
    }
    const k = -t
    return `rgb(${Math.round(248 * (1 - k) + 251 * k)}, ${Math.round(250 * (1 - k) + 146 * k)}, ${Math.round(252 * (1 - k) + 60 * k)})`
  }

  const textOnFill = (v: number): string => {
    if (!Number.isFinite(v) || v <= 0) return '#cbd5e1'
    const t = Math.max(-1, Math.min(1, Math.log(v) / Math.log(3)))
    return Math.abs(t) > 0.55 ? '#f8fafc' : '#0f172a'
  }

  return (
    <div className="w-full min-w-0 flex justify-center">
      {/* Cap slightly above natural size so the SVG stays dense and doesn't
          over-stretch to the full column width (which would inflate the top
          header into a visible gap between the subtitle and the matrix). */}
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="h-auto"
        style={{ width: '100%', maxWidth: `${Math.min(650, W * 1.15)}px` }}
      >
        {/* Dendrogram (left) + tick connectors flush to row labels */}
        <g>
          {order.map((leaf, i) => {
            const y = leafY(i)
            return (
              <g key={`leaf-${leaf}`}>
                <circle cx={dendroW} cy={y} r={2.4} fill="#94a3b8" />
                <line x1={dendroW} y1={y} x2={dendroW + tickW} y2={y} stroke="rgba(148,163,184,0.55)" strokeWidth={1} />
              </g>
            )
          })}
          {merges.map((m, i) => {
            const id = n + i
            const x = dendroX(nodeX[id] || 0)
            const yL = colHeaderH + (nodeY.get(m.left) ?? 0) * cell + cell / 2
            const yR = colHeaderH + (nodeY.get(m.right) ?? 0) * cell + cell / 2
            const xL = m.left < n ? dendroW : dendroX(nodeX[m.left] || 0)
            const xR = m.right < n ? dendroW : dendroX(nodeX[m.right] || 0)
            return (
              <g key={`merge-${i}`} stroke="#94a3b8" strokeWidth={1.2} fill="none">
                <path d={`M ${xL} ${yL} L ${x} ${yL} L ${x} ${yR} L ${xR} ${yR}`} />
              </g>
            )
          })}
          <text x={4} y={colHeaderH - 10} fontSize={10} fill="#94a3b8">hierarchical cluster</text>
          <text x={4} y={colHeaderH} fontSize={10} fill="#94a3b8">(1 - Jaccard)</text>
        </g>

        {/* Column labels — rotated so each label's END sits right at the top
            centre of its column. Using text-anchor="end" + rotate(-50) makes
            the label lean into the column from the upper-left, so the visual
            anchor unambiguously aligns with the column below. */}
        <g transform={`translate(${matrixX}, 0)`}>
          {orderedLabels.map((lbl, j) => {
            const x = j * cell + cell / 2
            return (
              <g key={`col-${lbl}`} transform={`translate(${x}, ${colHeaderH - 10})`}>
                <text x={0} y={0} fontSize={10.5} fill="#e2e8f0" textAnchor="start" dominantBaseline="middle">
                  {shortLabel(lbl, 18)}
                </text>
              </g>
            )
          })}
        </g>

        {/* Row labels — right-anchored and vertically centred on row mid-line
            via dominantBaseline so the label's visual centre lines up with
            the matching matrix row instead of drifting off by a baseline. */}
        <g transform={`translate(${dendroW + tickW}, 0)`}>
          {orderedLabels.map((lbl, i) => (
            <text
              key={`row-${lbl}`}
              x={rowLabelW - 2}
              y={leafY(i)}
              fontSize={11}
              fill="#e2e8f0"
              textAnchor="end"
              dominantBaseline="middle"
            >
              {shortLabel(lbl, 18)}
            </text>
          ))}
        </g>

        {/* Matrix */}
        <g transform={`translate(${matrixX}, ${colHeaderH})`}>
          {order.map((oi, i) => (
            <g key={`row-m-${i}`}>
              {order.map((oj, j) => {
                const liftV = lift[oi][oj]
                const countV = counts[oi][oj]
                const isDiag = oi === oj
                const fill = isDiag ? 'rgba(59,130,246,0.22)' : liftColor(liftV)
                const stroke = isDiag ? 'rgba(59,130,246,0.55)' : 'rgba(15,23,42,0.6)'
                return (
                  <g key={`cell-${i}-${j}`}>
                    <rect x={j * cell} y={i * cell} width={cell} height={cell} fill={fill} stroke={stroke} strokeWidth={0.7}>
                      <title>{isDiag ? `${labels[oi]}\nImages with class: ${countV.toLocaleString()}` : `${labels[oi]} ∩ ${labels[oj]}\nImages: ${countV.toLocaleString()}\nLift: ${Number.isFinite(liftV) ? liftV.toFixed(2) : '—'}`}</title>
                    </rect>
                    <text x={j * cell + cell / 2} y={i * cell + cell / 2 - 2} fontSize={Math.min(11, cell / 4)} fill={isDiag ? '#bfdbfe' : textOnFill(liftV)} textAnchor="middle" dominantBaseline="middle">
                      {countV >= 1000 ? `${(countV / 1000).toFixed(countV >= 10000 ? 0 : 1)}k` : countV.toLocaleString()}
                    </text>
                    {!isDiag && (
                      <text x={j * cell + cell / 2} y={i * cell + cell / 2 + Math.min(11, cell / 4) + 1} fontSize={Math.min(9.5, cell / 5)} fill={textOnFill(liftV)} textAnchor="middle" dominantBaseline="middle" fillOpacity={0.85}>
                        {Number.isFinite(liftV) && liftV > 0 ? `×${liftV >= 10 ? liftV.toFixed(0) : liftV.toFixed(2)}` : '—'}
                      </text>
                    )}
                  </g>
                )
              })}
            </g>
          ))}
        </g>
      </svg>
    </div>
  )
}

function CooccurrencePairStrips({ cooc }: { cooc: AnalyticsCooccurrence }) {
  const { top_pairs: topPairs, avoid_pairs: avoidPairs } = cooc
  if (topPairs.length === 0 && avoidPairs.length === 0) return null
  // flex-1 on each strip distributes any extra vertical space so the right
  // column fills the same height as the matrix on the left — no more
  // "strips hug the top, empty gap below" imbalance.
  return (
    <div className="flex flex-col gap-3 min-w-0 xl:self-stretch h-full">
      <PairStrip title="Avoid each other" tone="amber" pairs={avoidPairs} className="flex-1" />
      <PairStrip title="Appear together more than chance" tone="blue" pairs={topPairs} className="flex-1" />
    </div>
  )
}

function PairStrip({
  title,
  pairs,
  tone,
  className = '',
}: {
  title: string
  pairs: Array<{ a: string; b: string; count: number; lift: number }>
  tone: 'blue' | 'amber'
  className?: string
}) {
  if (!pairs || pairs.length === 0) {
    return (
      <div className={`rounded border border-gray-700 bg-gray-900/40 p-3 ${className}`}>
        <p className="text-xs text-gray-400 font-semibold">{title}</p>
        <p className="text-xs text-gray-500 mt-1">Not enough co-occurring pairs to report.</p>
      </div>
    )
  }
  const maxLift = Math.max(1, ...pairs.map((p) => Math.abs(Math.log(Math.max(1e-6, p.lift)))))
  const barColor = tone === 'blue' ? 'bg-sky-500/70' : 'bg-amber-500/70'
  return (
    <div className={`rounded border border-gray-700 bg-gray-900/40 p-3 flex flex-col ${className}`}>
      <p className="text-xs text-gray-400 font-semibold">{title}</p>
      {/* flex + justify-center centres the list of pairs vertically within
          whatever height flex-1 grants this strip, so the rows sit in the
          middle of the panel instead of hugging the top. */}
      <ul className="mt-2 flex-1 flex flex-col justify-center gap-1.5">
        {pairs.map((p) => {
          const mag = Math.abs(Math.log(Math.max(1e-6, p.lift))) / maxLift
          return (
            <li key={`${p.a}-${p.b}`} className="grid grid-cols-[1fr_auto] gap-2 items-center">
              <div>
                <div className="text-[12px] text-gray-200 truncate">
                  <span className="text-gray-400">{shortLabel(p.a, 18)}</span>
                  <span className="text-gray-500"> × </span>
                  <span className="text-gray-400">{shortLabel(p.b, 18)}</span>
                </div>
                <div className="progress-track mt-1 h-1.5">
                  <div className={`h-full rounded ${barColor}`} style={{ width: `${Math.max(4, mag * 100)}%` }} />
                </div>
              </div>
              <div className="text-[11px] tabular-nums text-gray-300 text-right">
                ×{Number.isFinite(p.lift) ? p.lift.toFixed(2) : '—'}
                <div className="text-[10px] text-gray-500">{p.count.toLocaleString()}</div>
              </div>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

// ── Section 3: Object Distribution CDF + Fingerprints ────────────────────────

function ObjectDistributionCdf({
  payload,
  datasetP90,
}: {
  payload: { classes: AnalyticsObjectDistributionClass[]; total_images: number }
  datasetP90: number
}) {
  const classes = payload.classes
  if (classes.length === 0) {
    return (
      <div className="text-sm text-gray-500 text-center py-10">
        No per-class object distribution to show.
      </div>
    )
  }

  const W = 700
  const H = 360
  const M = { top: 18, right: 20, bottom: 42, left: 52 }
  const plotW = W - M.left - M.right
  const plotH = H - M.top - M.bottom

  const maxK = Math.max(1, ...classes.map((c) => Math.max(1, c.max_k)))
  const fx = (k: number) => M.left + (k / maxK) * plotW
  const fy = (p: number) => M.top + plotH - p * plotH

  // Build CDF values.
  const cdfs = classes.map((c, idx) => {
    const total = c.histogram.reduce((a, b) => a + b, 0)
    const cum: number[] = []
    let acc = 0
    c.histogram.forEach((v) => {
      acc += v
      cum.push(total > 0 ? acc / total : 0)
    })
    // Extend to maxK with final value.
    while (cum.length <= maxK) cum.push(cum[cum.length - 1] ?? 1)
    return { ...c, cdf: cum, color: classColor(c.label, idx) }
  })

  const xTickStep = maxK <= 10 ? 1 : maxK <= 20 ? 2 : maxK <= 50 ? 5 : 10
  const xTicks: number[] = []
  for (let k = 0; k <= maxK; k += xTickStep) xTicks.push(k)

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[1fr_280px] gap-4">
      <div className="panel p-3 bg-gray-900/40">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          <rect x={M.left} y={M.top} width={plotW} height={plotH} fill="rgba(15,23,42,0.5)" stroke="rgba(71,85,105,0.7)" />

          {[0, 0.25, 0.5, 0.75, 1].map((p) => (
            <g key={`yg${p}`}>
              <line x1={M.left} x2={M.left + plotW} y1={fy(p)} y2={fy(p)} stroke={p === 0.5 || p === 0.9 ? 'rgba(148,163,184,0.35)' : 'rgba(71,85,105,0.25)'} strokeDasharray={p === 0.5 ? '4 3' : '2 3'} />
              <text x={M.left - 6} y={fy(p) + 3.5} fontSize={10} fill="#94a3b8" textAnchor="end">{(p * 100).toFixed(0)}%</text>
            </g>
          ))}
          <line x1={M.left} x2={M.left + plotW} y1={fy(0.9)} y2={fy(0.9)} stroke="rgba(251,191,36,0.45)" strokeDasharray="3 3" />
          <text x={M.left + plotW - 4} y={fy(0.9) - 3} fontSize={9.5} fill="rgba(251,191,36,0.9)" textAnchor="end">P90</text>

          {datasetP90 > 0 && datasetP90 <= maxK && (
            <>
              <line x1={fx(datasetP90)} x2={fx(datasetP90)} y1={M.top} y2={M.top + plotH} stroke="rgba(251,191,36,0.35)" strokeDasharray="3 3" />
              <text x={fx(datasetP90) + 4} y={M.top + 12} fontSize={9.5} fill="rgba(251,191,36,0.9)">dataset P90: {datasetP90.toFixed(1)}</text>
            </>
          )}

          {xTicks.map((k) => (
            <g key={`xt${k}`}>
              <line x1={fx(k)} x2={fx(k)} y1={M.top + plotH} y2={M.top + plotH + 3} stroke="#94a3b8" />
              <text x={fx(k)} y={M.top + plotH + 14} fontSize={10} fill="#94a3b8" textAnchor="middle">{k}</text>
            </g>
          ))}
          <text x={M.left + plotW / 2} y={H - 6} fontSize={11} fill="#cbd5e1" textAnchor="middle">objects per image (k)</text>
          <text x={14} y={M.top + plotH / 2} fontSize={11} fill="#cbd5e1" textAnchor="middle" transform={`rotate(-90 14 ${M.top + plotH / 2})`}>% of images with ≤ k</text>

          {cdfs.map((c) => {
            const path = c.cdf
              .map((p, k) => `${k === 0 ? 'M' : 'L'} ${fx(k)} ${fy(p)}`)
              .join(' ')
            return (
              <g key={`cdf-${c.label}`}>
                <path d={path} fill="none" stroke={c.color} strokeWidth={2} strokeOpacity={0.9}>
                  <title>{`${c.label}\nmedian k = ${c.median.toFixed(1)}\nP90 k = ${c.p90.toFixed(1)}\nmax k = ${c.max_k}`}</title>
                </path>
              </g>
            )
          })}
        </svg>
      </div>

      <div className="rounded-l border border-gray-800 space-y-2 overflow-auto pr-1 xl:max-h-[580px] xl:self-stretch">
        <p className="pl-2 text-xs text-gray-400 font-semibold sticky top-0 bg-gray-900/60 backdrop-blur-sm py-1 z-10">Per-class fingerprints</p>
        {cdfs.map((c) => (
          <Fingerprint key={c.label} item={c} datasetP90={datasetP90} color={c.color} />
        ))}
      </div>
    </div>
  )
}

function Fingerprint({
  item,
  datasetP90,
  color,
}: {
  item: AnalyticsObjectDistributionClass
  datasetP90: number
  color: string
}) {
  const hist = item.histogram
  const total = hist.reduce((a, b) => a + b, 0)
  const nonZeroMax = Math.max(1, ...hist.slice(1))
  const anomaly = item.p90 > datasetP90 && datasetP90 > 0
  const W = 240
  const H = 28
  const plotH = H - 2
  const stepX = hist.length > 1 ? W / (hist.length - 1) : W

  return (
    <div className={`rounded border p-2 ${anomaly ? 'border-amber-500/60 bg-amber-500/5' : 'border-gray-700 bg-gray-900/40'}`}>
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 min-w-0">
          <span className="inline-block h-2 w-2 rounded-full flex-shrink-0" style={{ backgroundColor: color }} />
          <span className="text-[12px] text-gray-200 truncate">{item.label}</span>
        </div>
        {anomaly && <span className="badge-gray bg-amber-500/15 text-amber-200 border border-amber-500/40 text-[10px]">long tail</span>}
      </div>
      <div className="mt-1.5 grid grid-cols-3 gap-1 text-[10px] text-gray-400 tabular-nums">
        <span>med {item.median.toFixed(1)}</span>
        <span className="text-center">P90 {item.p90.toFixed(1)}</span>
        <span className="text-right">max {item.max_k}</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-4 mt-1">
        <rect x={0} y={0} width={W} height={H} fill="rgba(15,23,42,0.5)" />
        {hist.map((v, k) => {
          if (k === 0) return null
          const h = (v / nonZeroMax) * plotH
          const x = k * stepX - stepX * 0.45
          return <rect key={`bar-${k}`} x={x} y={H - h - 1} width={Math.max(0.75, stepX * 0.9)} height={h} fill={color} fillOpacity={0.7} />
        })}
      </svg>
      <div className="text-[10px] text-gray-500 mt-0.5">
        {item.images_with_class.toLocaleString()} imgs · 0-bucket {total > 0 ? `${Math.round((hist[0] / total) * 100)}%` : '—'}
      </div>
    </div>
  )
}

// ── Section 4: Size Ellipse Overlay ──────────────────────────────────────────

type Ellipse = { cx: number; cy: number; rx: number; ry: number; theta: number; sx: number; sy: number }

function fitEllipseFromPoints(pts: Array<{ x: number; y: number }>): Ellipse | null {
  const n = pts.length
  if (n < 3) return null
  const mx = pts.reduce((a, p) => a + p.x, 0) / n
  const my = pts.reduce((a, p) => a + p.y, 0) / n
  let sxx = 0, syy = 0, sxy = 0
  for (const p of pts) {
    const dx = p.x - mx
    const dy = p.y - my
    sxx += dx * dx
    syy += dy * dy
    sxy += dx * dy
  }
  sxx /= n; syy /= n; sxy /= n
  // Eigendecomposition of 2x2 covariance.
  const t = (sxx + syy) / 2
  const d = Math.sqrt(Math.max(0, ((sxx - syy) / 2) ** 2 + sxy * sxy))
  const l1 = t + d
  const l2 = Math.max(0, t - d)
  const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy)
  return {
    cx: mx,
    cy: my,
    rx: Math.sqrt(Math.max(1e-6, l1)),
    ry: Math.sqrt(Math.max(1e-6, l2)),
    theta,
    sx: Math.sqrt(Math.max(1e-6, sxx)),
    sy: Math.sqrt(Math.max(1e-6, syy)),
  }
}

function SizeEllipseOverlay({
  payload,
}: {
  payload: { classes: AnalyticsClassSizeItem[]; instances: AnalyticsSizeInstance[] }
}) {
  const classes = payload.classes
  const instances = payload.instances
  if (classes.length === 0) {
    return (
      <div className="text-sm text-gray-500 text-center py-10">
        No class size statistics available.
      </div>
    )
  }

  const W = 640
  const H = 440
  const M = { top: 22, right: 16, bottom: 46, left: 56 }
  const plotW = W - M.left - M.right
  const plotH = H - M.top - M.bottom

  const log10 = (v: number) => Math.log(Math.max(0.01, v)) / Math.LN10

  // X axis: height_pct linear 0..100. Y axis: area_pct log 0.01..100.
  const yMin = 0.01
  const yMax = 100
  const lyMin = log10(yMin)
  const lyMax = log10(yMax)
  const lySpan = lyMax - lyMin
  const fx = (hpct: number) => M.left + (Math.max(0, Math.min(100, hpct)) / 100) * plotW
  const fy = (apct: number) => M.top + plotH - ((log10(apct) - lyMin) / lySpan) * plotH

  // Group instances by class.
  const byClass = new Map<string, Array<{ x: number; y: number }>>()
  instances.forEach((p) => {
    if (!Number.isFinite(p.area_pct) || !Number.isFinite(p.height_pct)) return
    const arr = byClass.get(p.label) ?? []
    arr.push({ x: fx(p.height_pct), y: fy(Math.max(yMin, p.area_pct)) })
    byClass.set(p.label, arr)
  })

  const colorMap = new Map<string, string>()
  classes.forEach((c, idx) => colorMap.set(c.label, classColor(c.label, idx)))

  const xTicks = [0, 20, 40, 60, 80, 100]
  const yTicks: number[] = []
  for (let p = Math.floor(lyMin); p <= Math.ceil(lyMax); p += 1) yTicks.push(10 ** p)

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[1fr_320px] gap-4">
      <div className="panel p-3 bg-gray-900/40">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          <rect x={M.left} y={M.top} width={plotW} height={plotH} fill="rgba(15,23,42,0.5)" stroke="rgba(71,85,105,0.7)" />
          {yTicks.map((t) => (
            <g key={`yt${t}`}>
              <line x1={M.left} x2={M.left + plotW} y1={fy(t)} y2={fy(t)} stroke="rgba(71,85,105,0.3)" strokeDasharray="2 3" />
              <text x={M.left - 8} y={fy(t) + 3.5} fontSize={10} fill="#94a3b8" textAnchor="end">{t < 1 ? t.toString() : t.toLocaleString()}%</text>
            </g>
          ))}
          {xTicks.map((t) => (
            <g key={`xt${t}`}>
              <line x1={fx(t)} x2={fx(t)} y1={M.top} y2={M.top + plotH} stroke="rgba(71,85,105,0.3)" strokeDasharray="2 3" />
              <text x={fx(t)} y={M.top + plotH + 14} fontSize={10} fill="#94a3b8" textAnchor="middle">{t}%</text>
            </g>
          ))}

          <text x={M.left + plotW / 2} y={H - 10} fontSize={11} fill="#cbd5e1" textAnchor="middle">height of object (% of image)</text>
          <text x={14} y={M.top + plotH / 2} fontSize={11} fill="#cbd5e1" textAnchor="middle" transform={`rotate(-90 14 ${M.top + plotH / 2})`}>area of object (% of image, log)</text>

          {/* Points (behind ellipses) */}
          {instances.map((p, i) => {
            if (!Number.isFinite(p.area_pct) || !Number.isFinite(p.height_pct)) return null
            return (
              <circle
                key={`pt-${i}`}
                cx={fx(p.height_pct)}
                cy={fy(Math.max(yMin, p.area_pct))}
                r={1.6}
                fill={colorMap.get(p.label) || '#94a3b8'}
                fillOpacity={0.35}
              />
            )
          })}

          {/* Ellipses (1σ covariance) per class */}
          {classes.map((c) => {
            const pts = byClass.get(c.label)
            if (!pts || pts.length < 3) return null
            const e = fitEllipseFromPoints(pts)
            if (!e) return null
            const color = colorMap.get(c.label) || '#94a3b8'
            return (
              <g key={`ell-${c.label}`}>
                <ellipse
                  cx={e.cx}
                  cy={e.cy}
                  rx={Math.max(6, e.rx)}
                  ry={Math.max(6, e.ry)}
                  transform={`rotate(${(e.theta * 180) / Math.PI} ${e.cx} ${e.cy})`}
                  fill={color}
                  fillOpacity={0.12}
                  stroke={color}
                  strokeOpacity={0.9}
                  strokeWidth={1.5}
                />
                <circle cx={e.cx} cy={e.cy} r={3} fill={color} stroke="#0f172a" strokeWidth={0.7} />
                <text x={e.cx + 5} y={e.cy - 5} fontSize={10.5} fill={color} fontWeight={600} style={{ pointerEvents: 'none' }}>
                  {shortLabel(c.label, 16)}
                </text>
              </g>
            )
          })}
        </svg>
      </div>

      <div className="rounded-l border border-gray-800 space-y-2 overflow-auto pr-1 xl:max-h-[730px] xl:self-stretch">
        <p className="pl-2 text-xs text-gray-400 font-semibold sticky top-0 bg-gray-900/60 backdrop-blur-sm py-1 z-10">Size signatures</p>
        <SizeSignatureRows classes={classes} colorMap={colorMap} />
      </div>
    </div>
  )
}

function SizeSignatureRows({
  classes,
  colorMap,
}: {
  classes: AnalyticsClassSizeItem[]
  colorMap: Map<string, string>
}) {
  const areaMax = Math.max(0.1, ...classes.map((c) => c.area_pct.max))
  const heightMax = Math.max(0.1, ...classes.map((c) => c.height_pct.max))
  const sorted = [...classes].sort((a, b) => b.area_pct.avg - a.area_pct.avg)

  return (
    <div className="space-y-2">
      {sorted.map((c) => (
        <div key={c.label} className="rounded border border-gray-700 bg-gray-900/40 p-2">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 min-w-0">
              <span className="inline-block h-2 w-2 rounded-full flex-shrink-0" style={{ backgroundColor: colorMap.get(c.label) || '#94a3b8' }} />
              <span className="text-[12px] text-gray-200 truncate">{c.label}</span>
            </div>
            <span className="text-[10px] text-gray-500 tabular-nums">n = {c.object_count.toLocaleString()}</span>
          </div>
          <RangeBar label="area %" triplet={c.area_pct} axisMax={areaMax} color={colorMap.get(c.label) || '#94a3b8'} unit="%" />
          <RangeBar label="height %" triplet={c.height_pct} axisMax={heightMax} color={colorMap.get(c.label) || '#94a3b8'} unit="%" />
        </div>
      ))}
    </div>
  )
}

function RangeBar({
  label,
  triplet,
  axisMax,
  color,
  unit,
}: {
  label: string
  triplet: { avg: number; min: number; max: number }
  axisMax: number
  color: string
  unit: string
}) {
  const pctOf = (v: number) => Math.max(0, Math.min(100, (v / Math.max(0.0001, axisMax)) * 100))
  const a = pctOf(triplet.min)
  const b = pctOf(triplet.max)
  const avg = pctOf(triplet.avg)
  return (
    <div className="mt-1.5">
      <div className="flex justify-between text-[10px] text-gray-400">
        <span>{label}</span>
        <span className="tabular-nums">
          {triplet.min.toFixed(triplet.min < 1 ? 2 : 1)}{unit} · <span className="text-gray-200">{triplet.avg.toFixed(triplet.avg < 1 ? 2 : 1)}{unit}</span> · {triplet.max.toFixed(triplet.max < 1 ? 2 : 1)}{unit}
        </span>
      </div>
      <div className="relative h-2 mt-1 rounded bg-gray-800">
        <div
          className="absolute top-0 h-full rounded"
          style={{
            left: `${a}%`,
            width: `${Math.max(0.8, b - a)}%`,
            backgroundColor: color,
            opacity: 0.55,
          }}
        />
        <div
          className="absolute top-[-2px] h-[12px] w-[2px] rounded"
          style={{ left: `calc(${avg}% - 1px)`, backgroundColor: color }}
          aria-label={`avg ${label}`}
        />
      </div>
    </div>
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
    <div className="panel p-3 bg-gray-900/40 h-[500px] min-h-0 flex flex-col">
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

  const fetchAnalytics = useCallback(async (options?: { force?: boolean }) => {
    if (!datasetPath) return
    setLoading(true)
    setError(null)
    try {
      const payload = await api.getDatasetAnalytics({
        gridSize: heatmapGridSize,
        maxPoints: 5000,
        className: heatmapClass === '__all__' ? undefined : heatmapClass,
        force: options?.force,
        includeBoxes: showHeatmapBoxes,
        timeoutMs: 10 * 60 * 1000,
      })
      setAnalytics(payload)
    } catch (err: unknown) {
      const raw = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to load analytics'
      const msg = /timeout/i.test(raw)
        ? 'Analytics generation is taking longer than expected. For very large datasets, keep heatmap box overlay off and try Regenerate again.'
        : raw
      setError(msg)
    } finally {
      setLoading(false)
    }
  }, [datasetPath, heatmapClass, heatmapGridSize, showHeatmapBoxes])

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

  const classFilterOptions = useMemo(() => {
    const seen = new Set<string>()
    const out: string[] = ['__all__']
    for (const item of analytics?.classes.items ?? []) {
      const value = String(item.label || '').trim()
      if (!value || seen.has(value)) continue
      seen.add(value)
      out.push(value)
    }
    return out
  }, [analytics?.classes.items])

  useEffect(() => {
    if (selectedClass !== '__all__' && !classFilterOptions.includes(selectedClass)) {
      setSelectedClass('__all__')
    }
  }, [selectedClass, classFilterOptions])

  const heatmapClassOptions = useMemo(() => {
    const seen = new Set<string>()
    const observed: string[] = []
    for (const item of analytics?.classes.items ?? []) {
      const value = String(item.label || '').trim()
      if (!value || seen.has(value)) continue
      seen.add(value)
      observed.push(value)
    }
    observed.sort((a, b) => a.localeCompare(b))
    return ['__all__', ...observed]
  }, [analytics?.classes.items])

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
            onClick={() => { void fetchAnalytics({ force: true }) }}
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
                    {classFilterOptions
                      .filter((label) => label !== '__all__')
                      .map((label) => (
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
                    <p className="text-sm text-gray-400">Spatial density of annotations in normalised image space. Each cell is coloured by how many annotations overlap it (coverage count).</p>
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
                  <p className="text-center text-sm font-semibold text-gray-200">Legend (overlapping annotations per cell)</p>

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
                        'linear-gradient(90deg, rgb(255,255,255) 0%, rgb(48,132,206) 33%, rgb(255,127,14) 67%, rgb(214,39,40) 100%)',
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

            <section className="space-y-4">
              <div className="panel p-4 space-y-3">
                <div>
                  <h2 className="text-xl font-semibold text-gray-100">Class Balance</h2>
                  <p className="text-sm text-gray-400">
                    Every class plotted by how often it appears versus how big it is when it does.
                    Bubble size = total objects; fill = objects per image. Quadrants divide at the median class.
                  </p>
                </div>
                <ClassBubbleQuadrant items={analytics.class_balance.items} />
              </div>

              <div className="panel p-4 space-y-3">
                <div>
                  <h2 className="text-xl font-semibold text-gray-100">Class Co-occurrence</h2>
                  <p className="text-sm text-gray-400">
                    Upper-triangle lift matrix (×{'>'}1 = appear together more than chance, ×{'<'}1 = avoid).
                    Rows ordered by hierarchical clustering on Jaccard distance so related classes sit adjacent.
                  </p>
                </div>
                <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_320px] gap-4">
                  <LiftDendrogramMatrix cooc={analytics.cooccurrence} />
                  <CooccurrencePairStrips cooc={analytics.cooccurrence} />
                </div>
              </div>

              <div className="panel p-4 space-y-3">
                <div>
                  <h2 className="text-xl font-semibold text-gray-100">Object Distribution</h2>
                  <p className="text-sm text-gray-400">
                    Per-class CDFs of objects per image on a shared axis. Classes whose P90 exceeds the dataset P90 are flagged as long-tail.
                  </p>
                </div>
                <ObjectDistributionCdf
                  payload={analytics.object_distribution}
                  datasetP90={analytics.object_distribution.dataset_p90}
                />
              </div>

              <div className="panel p-4 space-y-3">
                <div>
                  <h2 className="text-xl font-semibold text-gray-100">Class Size Statistics</h2>
                  <p className="text-sm text-gray-400">
                    Each class drawn as a 1σ covariance ellipse in (height%, area%) space — overlapping ellipses indicate classes a size-only model would confuse.
                    Signatures on the right show min · avg · max ranges per class.
                  </p>
                </div>
                <SizeEllipseOverlay payload={analytics.class_size} />
              </div>
            </section>

            <section className="panel p-4 space-y-3">
              <h2 className="text-xl font-semibold text-gray-100">Histogram of Object Count by Image</h2>
              <p className="text-sm text-gray-400">
                Distribution of object counts per image{selectedClass !== '__all__' ? ` for ${selectedClass}` : ''}. Click a bar to inspect the corresponding images.
              </p>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
                <div className="panel p-2 bg-gray-900/40 h-[500px] min-h-0">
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
