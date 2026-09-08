import { useEffect, useMemo, useState } from 'react'

import { formatTimestamp } from '../lib/timePresentation'

type ResultTab = 'overview' | 'trends' | 'evaluation' | 'checkpoints' | 'configuration'
type MetricGroup = { precision: number | null; recall: number | null; map50: number | null; map50_95: number | null }
type TrendRow = Record<string, number | null | undefined>
type ResultPlot = { name: string; label: string; category: string; url: string }
type TrainingResults = {
  run_id: string
  attempt_id: string
  display_name: string
  status: string
  model_family_id: string
  model_size: string | null
  task: string
  started_at: string | null
  completed_at: string | null
  duration_seconds: number | null
  completed_epochs: number | null
  total_epochs: number | null
  best_epoch: number | null
  best_metric: number | null
  train_count: number | null
  validation_count: number | null
  model_registered: boolean
  model_activated: boolean
  evaluation: { box: MetricGroup; mask: MetricGroup | null; class_metrics: unknown[]; source: string }
  trends: TrendRow[]
  checkpoints: Array<{
    kind: string
    filename: string
    byte_size: number
    modified_at: string
    verification_status: string
    recommended: boolean
    recommendation_reason: string
    registration_status: string
    activation_status: string
  }>
  configuration: Record<string, string | number | boolean | null>
  framework_args: Record<string, string | number | boolean | null>
  plots: ResultPlot[]
  optional_artifacts: { results_csv: boolean; args_yaml: boolean; plot_count: number }
}

function apiBase(): string {
  const injected = (globalThis as unknown as { window?: { ctl?: { apiBase?: unknown } } })?.window?.ctl?.apiBase
  if (typeof injected === 'string' && injected.trim()) return injected.trim().replace(/\/$/, '')
  const configured = (import.meta as unknown as { env?: { VITE_API_BASE?: unknown } }).env?.VITE_API_BASE
  if (typeof configured === 'string' && configured.trim()) return configured.trim().replace(/\/$/, '')
  return '/api'
}

function plotUrl(url: string): string {
  const base = apiBase()
  if (url.startsWith('/api/') && base !== '/api') return `${base}${url.slice(4)}`
  return url
}

function friendlyError(value: unknown): string {
  if (value instanceof Error) return value.message
  return 'Training results could not be loaded.'
}

function humanizeKey(value: string): string {
  return value.split('_').join(' ')
}

function formatMetric(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? '—' : value.toFixed(4)
}

function formatTrendAxisValue(value: number): string {
  const magnitude = Math.abs(value)
  if (magnitude === 0) return '0'
  if (magnitude >= 1000 || magnitude < 0.001) return value.toExponential(2)
  if (magnitude >= 100) return value.toFixed(0)
  if (magnitude >= 10) return value.toFixed(1)
  if (magnitude >= 1) return value.toFixed(2)
  return value.toFixed(4)
}

function formatBytes(value: number): string {
  if (!Number.isFinite(value) || value < 0) return '—'
  const mb = value / (1024 * 1024)
  return mb >= 1 ? `${mb.toFixed(1)} MB` : `${Math.max(1, Math.round(value / 1024))} KB`
}

function formatDuration(value: number | null): string {
  if (value == null || !Number.isFinite(value)) return '—'
  const seconds = Math.max(0, Math.round(value))
  const hours = Math.floor(seconds / 3600)
  const minutes = Math.floor((seconds % 3600) / 60)
  const rest = seconds % 60
  return hours ? `${hours}h ${minutes}m ${rest}s` : minutes ? `${minutes}m ${rest}s` : `${rest}s`
}

function MetricCards({ title, metrics }: { title: string; metrics: MetricGroup | null }) {
  if (!metrics) return null
  return (
    <section>
      <h4 className="text-sm font-semibold text-gray-200">{title}</h4>
      <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
        {([
          ['Precision', metrics.precision],
          ['Recall', metrics.recall],
          ['mAP50', metrics.map50],
          ['mAP50–95', metrics.map50_95],
        ] as const).map(([name, value]) => (
          <div key={name} className="rounded-xl border border-gray-700 bg-gray-900/45 p-3">
            <div className="text-[11px] uppercase tracking-wide text-gray-500">{name}</div>
            <div className="mt-1 text-lg font-semibold text-gray-100">{formatMetric(value)}</div>
          </div>
        ))}
      </div>
    </section>
  )
}

function TrendChart({ rows, keys, title }: { rows: TrendRow[]; keys: string[]; title: string }) {
  const series = useMemo(() => keys.map((key) => ({
    key,
    points: rows
      .map((row, index) => ({ x: Number(row.epoch ?? index + 1), y: Number(row[key]) }))
      .filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y)),
  })).filter((item) => item.points.length > 1), [keys, rows])
  if (!series.length) return null
  const all = series.flatMap((item) => item.points)
  const minX = Math.min(...all.map((point) => point.x))
  const maxX = Math.max(...all.map((point) => point.x))
  const rawMinY = Math.min(...all.map((point) => point.y))
  const rawMaxY = Math.max(...all.map((point) => point.y))
  const xRange = Math.max(1, maxX - minX)
  const rawYRange = Math.max(1e-9, rawMaxY - rawMinY)
  const yPadding = rawYRange * 0.08
  const minY = rawMinY - yPadding
  const maxY = rawMaxY + yPadding
  const yRange = Math.max(1e-9, maxY - minY)
  const yTicks = Array.from({ length: 5 }, (_, index) => maxY - (index / 4) * yRange)
  const palette = ['currentColor', '#60a5fa', '#34d399', '#fbbf24']
  const plotLeft = 86
  const plotRight = 742
  const plotTop = 18
  const plotBottom = 214
  return (
    <div className="rounded-xl border border-gray-700 bg-gray-900/45 p-3 sm:p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-sm font-semibold text-gray-200">{title}</h4>
        <div className="flex flex-wrap gap-2 text-[10px] text-gray-400">
          {series.map((item) => <span key={item.key}>{humanizeKey(item.key)}</span>)}
        </div>
      </div>
      <svg viewBox="0 0 780 252" role="img" aria-label={`${title} by epoch`} className="mt-3 h-auto w-full text-violet-300">
        {yTicks.map((tick, index) => {
          const y = plotTop + (index / 4) * (plotBottom - plotTop)
          return (
            <g key={`${title}-y-${index}`}>
              <line x1={plotLeft} y1={y} x2={plotRight} y2={y} stroke="currentColor" opacity={index === 4 ? 0.22 : 0.1} />
              <text x={plotLeft - 10} y={y + 4} textAnchor="end" fontSize="11" fill="currentColor" opacity="0.78">
                {formatTrendAxisValue(tick)}
              </text>
            </g>
          )
        })}
        <line x1={plotLeft} y1={plotTop} x2={plotLeft} y2={plotBottom} stroke="currentColor" opacity="0.22" />
        {series.map((item, seriesIndex) => {
          const points = item.points.map((point) => {
            const x = plotLeft + ((point.x - minX) / xRange) * (plotRight - plotLeft)
            const y = plotBottom - ((point.y - minY) / yRange) * (plotBottom - plotTop)
            return `${x.toFixed(1)},${y.toFixed(1)}`
          }).join(' ')
          return <polyline key={item.key} points={points} fill="none" stroke={palette[seriesIndex % palette.length]} strokeWidth="2.2" vectorEffect="non-scaling-stroke" />
        })}
        <text x={plotLeft} y="241" fontSize="11" fill="currentColor" opacity="0.72">Epoch {minX}</text>
        <text x={plotRight} y="241" textAnchor="end" fontSize="11" fill="currentColor" opacity="0.72">Epoch {maxX}</text>
      </svg>
    </div>
  )
}

function PlotGallery({ plots, category }: { plots: ResultPlot[]; category?: string }) {
  const visible = category ? plots.filter((plot) => plot.category === category) : plots
  if (!visible.length) return <p className="rounded-xl border border-dashed border-gray-700 p-4 text-sm text-gray-500">No optional plots were produced for this run.</p>
  return (
    <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
      {visible.map((plot) => (
        <figure key={plot.name} className="min-w-0 rounded-xl border border-gray-700 bg-gray-950/35 p-3">
          <figcaption className="mb-2 text-sm font-medium text-gray-200">{plot.label}</figcaption>
          <img loading="lazy" decoding="async" src={plotUrl(plot.url)} alt={plot.label} className="h-auto w-full rounded-lg bg-white/95 object-contain" />
        </figure>
      ))}
    </div>
  )
}

export default function TrainingResultsWorkspace({ runId, onClose }: { runId: string; onClose: () => void }) {
  const [results, setResults] = useState<TrainingResults | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [tab, setTab] = useState<ResultTab>('overview')

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setError(null)
    fetch(`${apiBase()}/trainer/runs/${encodeURIComponent(runId)}/results`, { headers: { Accept: 'application/json' } })
      .then(async (response) => {
        if (!response.ok) {
          const payload = await response.json().catch(() => null) as { detail?: { message?: string } | string } | null
          const message = typeof payload?.detail === 'string' ? payload.detail : payload?.detail?.message
          throw new Error(message || `Training results request failed (${response.status}).`)
        }
        return response.json() as Promise<TrainingResults>
      })
      .then((value) => { if (!cancelled) setResults(value) })
      .catch((caught) => { if (!cancelled) setError(friendlyError(caught)) })
      .finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [runId])

  const tabs: Array<[ResultTab, string]> = [
    ['overview', 'Overview'],
    ['trends', 'Training trends'],
    ['evaluation', 'Evaluation'],
    ['checkpoints', 'Checkpoints'],
    ['configuration', 'Configuration'],
  ]

  return (
    <section className="rounded-2xl border border-blue-800/60 bg-gray-800/80 p-3 shadow-xl sm:p-5" aria-label="Training results workspace">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="min-w-0">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-blue-300">Training results</p>
          <h2 className="mt-1 break-words text-xl font-semibold text-gray-100 sm:text-2xl">{results?.display_name ?? 'Completed model'}</h2>
          {results && <p className="mt-1 text-xs text-gray-500">{results.model_family_id} · {results.model_size ?? 'model'} · completed {formatTimestamp(results.completed_at)}</p>}
        </div>
        <button type="button" className="btn-secondary min-h-10 shrink-0 px-3 text-sm" onClick={onClose}>← Back to models</button>
      </div>

      <div className="mt-4 flex gap-1 overflow-x-auto border-b border-gray-700 pb-2" role="tablist" aria-label="Training result sections">
        {tabs.map(([id, text]) => (
          <button key={id} type="button" role="tab" aria-selected={tab === id} onClick={() => setTab(id)} className={['min-h-10 whitespace-nowrap rounded-lg px-3 text-sm font-medium', tab === id ? 'bg-blue-600 text-white' : 'text-gray-300 hover:bg-gray-700'].join(' ')}>{text}</button>
        ))}
      </div>

      {loading && <p className="py-8 text-sm text-gray-400" role="status">Loading existing training artifacts…</p>}
      {error && <div className="mt-4 rounded-xl border border-red-800/60 bg-red-950/20 p-4 text-sm text-red-200" role="alert">{error}</div>}
      {results && !loading && (
        <div className="mt-5 space-y-5">
          {tab === 'overview' && <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              {[
                ['Best metric', formatMetric(results.best_metric)],
                ['Best epoch', results.best_epoch ?? '—'],
                ['Final epoch', `${results.completed_epochs ?? '—'} / ${results.total_epochs ?? '—'}`],
                ['Duration', formatDuration(results.duration_seconds)],
                ['Training images', results.train_count ?? '—'],
                ['Validation images', results.validation_count ?? '—'],
              ].map(([name, value]) => <div key={name} className="rounded-xl border border-gray-700 bg-gray-900/45 p-3"><div className="text-[11px] text-gray-500">{name}</div><div className="mt-1 font-semibold text-gray-100">{String(value)}</div></div>)}
            </div>
            {results.evaluation.mask && <MetricCards title="Mask performance" metrics={results.evaluation.mask} />}
            <MetricCards title={results.evaluation.mask ? 'Box performance' : 'Model performance'} metrics={results.evaluation.box} />
            <div className="rounded-xl border border-amber-800/50 bg-amber-950/15 p-4 text-sm leading-6 text-amber-100">
              <strong>Training is complete, but lifecycle ownership is unchanged.</strong> This checkpoint is {results.model_registered ? 'registered' : 'not registered'} and {results.model_activated ? 'active' : 'not activated'}. Registration or activation must happen through the appropriate model/Human Loop lifecycle, never automatically from Trainer completion.
            </div>
            <PlotGallery plots={results.plots} category="training" />
          </>}

          {tab === 'trends' && <>
            <div className="rounded-xl border border-gray-700 bg-gray-900/35 p-4 text-sm text-gray-400">Best epoch: <strong className="text-gray-200">{results.best_epoch ?? '—'}</strong> · Final epoch: <strong className="text-gray-200">{results.completed_epochs ?? '—'}</strong>. Curves below are parsed from the existing results CSV/normalized epoch history; no evaluation is rerun.</div>
            <TrendChart rows={results.trends} title="Training losses" keys={['train_box_loss', 'train_seg_loss', 'train_cls_loss', 'train_dfl_loss']} />
            <TrendChart rows={results.trends} title="Validation losses" keys={['val_box_loss', 'val_seg_loss', 'val_cls_loss', 'val_dfl_loss']} />
            <TrendChart rows={results.trends} title="Mask quality" keys={['mask_precision', 'mask_recall', 'mask_map50', 'mask_map50_95']} />
            <TrendChart rows={results.trends} title="Box quality" keys={['box_precision', 'box_recall', 'box_map50', 'box_map50_95']} />
            <TrendChart rows={results.trends} title="Learning rate" keys={['lr_pg0', 'lr_pg1', 'lr_pg2']} />
            <TrendChart rows={results.trends} title="Epoch duration" keys={['epoch_duration_seconds']} />
            {!results.trends.length && <p className="rounded-xl border border-dashed border-gray-700 p-4 text-sm text-gray-500">No per-epoch trend artifact is available for this completed run.</p>}
          </>}

          {tab === 'evaluation' && <>
            {results.evaluation.mask && <MetricCards title="Segmentation / mask metrics" metrics={results.evaluation.mask} />}
            <MetricCards title="Bounding-box metrics" metrics={results.evaluation.box} />
            <PlotGallery plots={results.plots} category="evaluation" />
            {!results.evaluation.class_metrics.length && <p className="text-xs text-gray-500">Class-level metrics were not persisted as a separate artifact for this run, so Trainer does not invent or recompute them.</p>}
          </>}

          {tab === 'checkpoints' && <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            {results.checkpoints.map((checkpoint) => <article key={checkpoint.kind} className={['rounded-xl border p-4', checkpoint.recommended ? 'border-emerald-700/60 bg-emerald-950/15' : 'border-gray-700 bg-gray-900/45'].join(' ')}><div className="flex items-start justify-between gap-3"><div><h4 className="font-semibold text-gray-100">{checkpoint.filename}</h4><p className="mt-1 text-xs text-gray-500">{formatBytes(checkpoint.byte_size)} · {formatTimestamp(checkpoint.modified_at)}</p></div>{checkpoint.recommended && <span className="rounded-full border border-emerald-700/60 px-2 py-1 text-[10px] font-semibold text-emerald-200">Recommended</span>}</div><dl className="mt-4 grid grid-cols-2 gap-3 text-xs"><div><dt className="text-gray-500">Verification</dt><dd className="mt-1 text-gray-200">{checkpoint.verification_status}</dd></div><div><dt className="text-gray-500">Lifecycle</dt><dd className="mt-1 text-gray-200">Not registered / not active</dd></div></dl><p className="mt-4 text-sm leading-6 text-gray-400">{checkpoint.recommendation_reason}</p></article>)}
            {!results.checkpoints.length && <p className="text-sm text-gray-500">No verified checkpoint metadata is available.</p>}
          </div>}

          {tab === 'configuration' && <>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {Object.entries(results.configuration).map(([key, value]) => <div key={key} className="rounded-xl border border-gray-700 bg-gray-900/45 p-3"><div className="text-[11px] text-gray-500">{humanizeKey(key)}</div><div className="mt-1 break-words text-sm text-gray-200">{String(value ?? '—')}</div></div>)}
            </div>
            {Object.keys(results.framework_args).length > 0 && <details className="rounded-xl border border-gray-700 bg-gray-900/35 p-4"><summary className="cursor-pointer text-sm font-medium text-gray-200">Framework args.yaml details</summary><div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">{Object.entries(results.framework_args).map(([key, value]) => <div key={key} className="rounded-lg bg-gray-950/40 p-2 text-xs"><span className="text-gray-500">{key}: </span><span className="break-words text-gray-300">{String(value ?? '—')}</span></div>)}</div></details>}
          </>}
        </div>
      )}
    </section>
  )
}
