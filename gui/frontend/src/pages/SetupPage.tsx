import React, { useState, useCallback, useEffect, useMemo, useRef } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import {
  api,
  isDatasetValidationJobNotFoundError,
  isTransientBackendConnectionError,
} from '../api/client'
import { useStore } from '../store'
import type { DatasetStats } from '../types'
import { loadWebSession } from '../lib/sessionPersistence'

// ─── Small reusable pieces ────────────────────────────────────────────────────

function Spinner({ size = 'sm' }: { size?: 'sm' | 'md' }) {
  return (
    <span
      className={size === 'sm' ? 'spinner-sm' : 'spinner-md'}
      role="status"
      aria-label="Loading"
    />
  )
}

function StatusBanner({
  type,
  message,
}: {
  type: 'idle' | 'success' | 'error' | 'warning'
  message: string
}) {
  if (type === 'idle' || !message) return null

  const styles = {
    success: 'bg-green-900/50 border-green-700 text-green-200',
    error: 'bg-red-900/50 border-red-700 text-red-200',
    warning: 'bg-amber-900/50 border-amber-700 text-amber-200',
  } as const

  const icons = { success: '✓', error: '✕', warning: '⚠' } as const

  return (
    <div
      className={`flex items-start gap-2 rounded-md border px-3 py-2 text-sm
                  ${styles[type as keyof typeof styles]}`}
    >
      <span className="mt-0.5 flex-shrink-0 font-bold">
        {icons[type as keyof typeof icons]}
      </span>
      <span className="leading-snug">{message}</span>
    </div>
  )
}

function ProgressBanner({ progress, message }: { progress: number | null; message: string }) {
  if (progress === null) return null
  return (
    <div className="rounded-md border border-gray-700 bg-gray-900/60 px-3 py-2 text-sm">
      <div className="flex items-center justify-between text-[10px] text-gray-500 mb-1">
        <span>Validating…</span>
        <span>{Math.max(0, Math.min(100, progress))}%</span>
      </div>
      <div className="w-full h-2 bg-gray-800 rounded overflow-hidden">
        <div className="h-full bg-blue-600 transition-[width] duration-200" style={{ width: `${progress}%` }} />
      </div>
      {message && <p className="text-xs text-gray-400 mt-1">{message}</p>}
    </div>
  )
}

function StatCard({
  label,
  value,
}: {
  label: string
  value: string | number
}) {
  return (
    <div className="flex flex-col items-center rounded-md bg-gray-900/60 px-4 py-3">
      <span className="text-xl font-bold text-blue-400">{value}</span>
      <span className="mt-0.5 text-xs text-gray-400">{label}</span>
    </div>
  )
}

// ─── Tooltip wrapper ──────────────────────────────────────────────────────────

function Tooltip({ children, text }: { children: React.ReactNode; text: string }) {
  const [visible, setVisible] = useState(false)

  return (
    <span
      className="relative inline-block"
      onMouseEnter={() => setVisible(true)}
      onMouseLeave={() => setVisible(false)}
    >
      {children}
      {visible && (
        <span
          className="tooltip-text bottom-full left-0 mb-1.5"
          style={{ position: 'absolute', bottom: '100%', left: 0, marginBottom: 6 }}
        >
          {text}
        </span>
      )}
    </span>
  )
}

// ─── Section card ─────────────────────────────────────────────────────────────

function Card({
  title,
  children,
  className = '',
}: {
  title: string
  children: React.ReactNode
  className?: string
}) {
  return (
    <div className={`rounded-lg bg-gray-800 border border-gray-700 overflow-hidden ${className}`}>
      <div className="px-5 py-3 border-b border-gray-700 bg-gray-800/80">
        <h3 className="text-sm font-semibold text-gray-200">{title}</h3>
      </div>
      <div className="px-5 py-4">{children}</div>
    </div>
  )
}

// ─── Dataset stats display ────────────────────────────────────────────────────

function FormatSummary({
  formats,
  breakdown,
  maskFiles,
  detectedLabel,
  breakdownLabel,
}: {
  formats: string[]
  breakdown: Record<string, Record<string, number>>
  maskFiles: number
  detectedLabel: string
  breakdownLabel: string
}) {
  const fmt = breakdown ?? {}
  const safe = (n: unknown) => (Number.isFinite(Number(n)) ? Number(n) : 0)

  const rows: { k: string; label: string; count: number; detail?: string }[] = [
    {
      k: 'YOLO_BBOX',
      label: 'YOLO (bbox)',
      count: safe(fmt.YOLO_BBOX?.count),
      detail: `${safe(fmt.YOLO_BBOX?.boxes)} box(es)`,
    },
    {
      k: 'YOLO_SEG',
      label: 'YOLO (seg)',
      count: safe(fmt.YOLO_SEG?.count),
      detail: `${safe(fmt.YOLO_SEG?.polygons)} polygon(s)`,
    },
    {
      k: 'VOC',
      label: 'VOC',
      count: safe(fmt.VOC?.count),
      detail: `${safe(fmt.VOC?.boxes)} box(es), ${safe(fmt.VOC?.polygons)} polygon(s)`,
    },
    {
      k: 'COCO',
      label: 'COCO',
      count: safe(fmt.COCO?.count),
      detail: `${safe(fmt.COCO?.boxes)} box(es), ${safe(fmt.COCO?.polygons)} polygon(s)`,
    },
    {
      k: 'IMAGE_MASK',
      label: 'Masks',
      count: safe(fmt.IMAGE_MASK?.count),
      detail: `${safe(maskFiles)} mask file(s)`,
    },
  ]

  const hasAnyBreakdown = rows.some((r) => r.count > 0)

  return (
    <>
      <div>
        <p className="mb-1.5 text-xs text-gray-400">{detectedLabel}</p>
        {formats.length > 0 ? (
          <div className="flex flex-wrap gap-1.5">
            {formats.map((format) => (
              <span key={format} className="badge-blue">
                {format}
              </span>
            ))}
          </div>
        ) : (
          <p className="text-xs text-gray-500">None detected</p>
        )}
      </div>

      {hasAnyBreakdown && (
        <div className="pt-1">
          <p className="mb-1.5 text-xs text-gray-400">{breakdownLabel}</p>
          <div className="space-y-1">
            {rows
              .filter((r) => r.count > 0)
              .map((r) => (
                <div
                  key={r.k}
                  className="flex items-center justify-between rounded border border-gray-700 bg-gray-900/40 px-2 py-1"
                >
                  <div className="min-w-0">
                    <p className="text-xs text-gray-200">{r.label}</p>
                    {r.detail && <p className="text-[10px] text-gray-500">{r.detail}</p>}
                  </div>
                  <span className="badge-blue">{r.count}</span>
                </div>
              ))}
          </div>
        </div>
      )}
    </>
  )
}

function SourceDatasetStats({ stats }: { stats: DatasetStats }) {
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-3">
        <StatCard label="Total Images" value={stats.total_images} />
        <StatCard label="Annotated" value={stats.annotated_images} />
      </div>

      <div className="grid grid-cols-2 gap-3">
        <StatCard label="Box files" value={stats.bbox_files} />
        <StatCard label="Polygon files" value={stats.polygon_files} />
      </div>

      <div className="grid grid-cols-2 gap-3">
        <StatCard label="Total boxes" value={stats.total_boxes} />
        <StatCard label="Total polygons" value={stats.total_polygons} />
      </div>

      <FormatSummary
        formats={stats.formats ?? []}
        breakdown={stats.formats_breakdown ?? {}}
        maskFiles={stats.mask_files}
        detectedLabel="Detected formats"
        breakdownLabel="Format breakdown"
      />
    </div>
  )
}

function AppProgressStatsView({ stats }: { stats: DatasetStats }) {
  const app = stats.app_progress ?? {
    processed_images: stats.app_annotated_images ?? 0,
    remaining_images: Math.max(0, stats.total_images - (stats.app_annotated_images ?? 0)),
    progress_percent:
      stats.total_images > 0
        ? ((stats.app_annotated_images ?? 0) / stats.total_images) * 100
        : 0,
    formats: [],
    bbox_files: 0,
    polygon_files: 0,
    mask_files: 0,
    total_boxes: 0,
    total_polygons: 0,
    formats_breakdown: {},
  }

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-3">
        <StatCard label="Total Images" value={stats.total_images} />
        <StatCard label="Processed in App" value={app.processed_images} />
      </div>

      <div className="grid grid-cols-2 gap-3">
        <StatCard label="Remaining" value={Math.max(0, app.remaining_images)} />
        <StatCard label="Progress" value={`${Number(app.progress_percent).toFixed(1)}%`} />
      </div>

      <div className="grid grid-cols-2 gap-3">
        <StatCard label="Box files" value={app.bbox_files} />
        <StatCard label="Polygon files" value={app.polygon_files} />
      </div>

      <div className="grid grid-cols-2 gap-3">
        <StatCard label="Total boxes" value={app.total_boxes} />
        <StatCard label="Total polygons" value={app.total_polygons} />
      </div>

      <FormatSummary
        formats={app.formats ?? []}
        breakdown={app.formats_breakdown ?? {}}
        maskFiles={app.mask_files}
        detectedLabel="Detected output formats"
        breakdownLabel="Output format breakdown"
      />
    </div>
  )
}

function DatasetStatsPanel({ stats }: { stats: DatasetStats }) {
  const [activeTab, setActiveTab] = useState<'source' | 'app'>('source')
  const sourceTabRef = useRef<HTMLButtonElement>(null)
  const appTabRef = useRef<HTMLButtonElement>(null)
  const idPrefix = React.useId()

  useEffect(() => {
    setActiveTab('source')
  }, [stats])

  const selectTab = (tab: 'source' | 'app', focus = false) => {
    setActiveTab(tab)
    if (focus) {
      window.requestAnimationFrame(() => {
        ;(tab === 'source' ? sourceTabRef.current : appTabRef.current)?.focus()
      })
    }
  }

  const handleTabKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>) => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault()
      selectTab(activeTab === 'source' ? 'app' : 'source', true)
    } else if (event.key === 'Home') {
      event.preventDefault()
      selectTab('source', true)
    } else if (event.key === 'End') {
      event.preventDefault()
      selectTab('app', true)
    }
  }

  if (!stats.has_app_output) {
    return <SourceDatasetStats stats={stats} />
  }

  const sourceTabId = `${idPrefix}-source-tab`
  const appTabId = `${idPrefix}-app-tab`
  const panelId = `${idPrefix}-panel`

  return (
    <div className="space-y-3">
      <div
        role="tablist"
        aria-label="Dataset information view"
        className="grid w-full grid-cols-2 gap-1 rounded-md border border-gray-700 bg-gray-900/70 p-1"
      >
        <button
          ref={sourceTabRef}
          id={sourceTabId}
          type="button"
          role="tab"
          aria-selected={activeTab === 'source'}
          aria-controls={panelId}
          tabIndex={activeTab === 'source' ? 0 : -1}
          onClick={() => selectTab('source')}
          onKeyDown={handleTabKeyDown}
          className={`min-w-0 rounded px-2 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
            activeTab === 'source'
              ? 'bg-blue-600 text-white'
              : 'text-gray-400 hover:bg-gray-800 hover:text-gray-200'
          }`}
        >
          Source Dataset
        </button>
        <button
          ref={appTabRef}
          id={appTabId}
          type="button"
          role="tab"
          aria-selected={activeTab === 'app'}
          aria-controls={panelId}
          tabIndex={activeTab === 'app' ? 0 : -1}
          onClick={() => selectTab('app')}
          onKeyDown={handleTabKeyDown}
          className={`min-w-0 rounded px-2 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
            activeTab === 'app'
              ? 'bg-blue-600 text-white'
              : 'text-gray-400 hover:bg-gray-800 hover:text-gray-200'
          }`}
        >
          App Progress
        </button>
      </div>

      <div
        id={panelId}
        role="tabpanel"
        aria-labelledby={activeTab === 'source' ? sourceTabId : appTabId}
      >
        {activeTab === 'source' ? (
          <SourceDatasetStats stats={stats} />
        ) : (
          <AppProgressStatsView stats={stats} />
        )}
      </div>
    </div>
  )
}

// ─── Main page ────────────────────────────────────────────────────────────────

type BusyOp = 'validate' | 'load' | 'extract' | 'defaults' | null

export default function SetupPage({
  backendReady = true,
  backendInstanceId = null,
}: {
  backendReady?: boolean
  backendInstanceId?: string | null
}) {
  const navigate = useNavigate()
  const handoff = useLocation().state
  const setDataset = useStore((s) => s.setDataset)

  // ── Local state ──
  const [datasetPath, setDatasetPath] = useState(() => typeof handoff?.datasetPath === 'string'
    ? handoff.datasetPath : loadWebSession()?.datasetPath ?? '')
  const [labelsInput, setLabelsInput] = useState('')
  const [validatedStats, setValidatedStats] = useState<DatasetStats | null>(null)
  const [busyOp, setBusyOp] = useState<BusyOp>(null)
  const [statusType, setStatusType] = useState<'idle' | 'success' | 'error' | 'warning'>('idle')
  const [statusMessage, setStatusMessage] = useState('')
  const [validationPassed, setValidationPassed] = useState(false)
  const [validateProgress, setValidateProgress] = useState<number | null>(null)
  const [validateJobId, setValidateJobId] = useState<string | null>(null)
  const validationRunRef = useRef(0)

  const busy = busyOp !== null

  // Dataset validation jobs are process-local. A backend restart preserves the
  // user's dataset path but invalidates any job ID held by this mounted page.
  useEffect(() => {
    validationRunRef.current += 1
    setValidateJobId(null)
    setValidateProgress(null)
    if (!backendReady) {
      setBusyOp((current) => current === 'validate' ? null : current)
      setStatusType('idle')
      setStatusMessage('')
    }
  }, [backendInstanceId, backendReady])

  // Desktop wrapper (Electron) integration: detect native browse capability.
  const browseDatasetPath = useMemo(
    () => (typeof window !== 'undefined' ? window.ctl?.browseDatasetPath : undefined),
    [],
  )
  const canBrowse = !!browseDatasetPath && !busy

  // ── Helpers ──

  function setStatus(type: typeof statusType, msg: string) {
    setStatusType(type)
    setStatusMessage(msg)
  }

  const parseLabels = (raw: string): string[] =>
    raw
      .split(',')
      .map((l) => l.trim())
      .filter(Boolean)

  // ── Actions ──

  const handleValidate = useCallback(async () => {
    if (!backendReady) {
      setStatus('warning', 'Wait for the backend to finish starting.')
      return
    }
    if (!datasetPath.trim()) {
      setStatus('warning', 'Please enter a dataset path first.')
      return
    }
    setBusyOp('validate')
    setValidatedStats(null)
    setValidationPassed(false)
    setValidateProgress(0)
    setStatus('idle', '')
    const validationRun = ++validationRunRef.current
    try {
      // Async validate (shows progress for large datasets)
      let jobId = validateJobId
      if (!jobId) {
        const { job_id } = await api.startValidateDataset(datasetPath.trim())
        jobId = job_id
        setValidateJobId(job_id)
      }
      const startedAt = Date.now()
      const deadline = startedAt + 30 * 60 * 1000
      let completed = false
      let staleJobRecoveries = 0
      let transientPollErrors = 0
      while (
        validationRunRef.current === validationRun &&
        Date.now() < deadline
      ) {
        let st
        try {
          st = await api.getValidateDatasetStatus(jobId)
          transientPollErrors = 0
        } catch (err: unknown) {
          if (isDatasetValidationJobNotFoundError(err) && staleJobRecoveries < 1) {
            staleJobRecoveries += 1
            setValidateJobId(null)
            setStatus('idle', 'Backend restarted; restarting dataset validation…')
            const { job_id } = await api.startValidateDataset(datasetPath.trim())
            jobId = job_id
            setValidateJobId(job_id)
            continue
          }
          if (isTransientBackendConnectionError(err) && transientPollErrors < 6) {
            transientPollErrors += 1
            setStatus('idle', 'Waiting for the backend to reconnect…')
            await new Promise((r) =>
              setTimeout(r, Math.min(5_000, 500 * 2 ** (transientPollErrors - 1))),
            )
            continue
          }
          throw err
        }
        setValidateProgress(Math.round((st.progress ?? 0) * 100))
        if (st.message) setStatus('idle', st.message)
        if (st.done) {
          completed = true
          setValidateJobId(null)
          if (st.error) {
            setStatus('error', st.message || String(st.error))
            setValidateProgress(null)
            break
          }
          setValidationPassed(true)
          setValidatedStats(st.stats ?? null)
          setStatus('success', st.message || 'Dataset is valid.')
          setValidateProgress(null)
          break
        }
        await new Promise((r) => setTimeout(r, 500))
      }
      if (validationRunRef.current !== validationRun) return
      if (!completed) {
        setStatus(
          'warning',
          'Validation is taking too long (>30 min). The background job may still be running; press Validate Path again to resume polling.',
        )
        setValidateProgress(null)
      }
    } catch (err: unknown) {
      const msg =
        (err as { friendlyMessage?: string })?.friendlyMessage ??
        'Failed to validate dataset.'
      if (isDatasetValidationJobNotFoundError(err)) setValidateJobId(null)
      setStatus('error', msg)
      setValidateProgress(null)
    } finally {
      if (validationRunRef.current === validationRun) setBusyOp(null)
    }
  }, [backendReady, datasetPath, validateJobId])

  const handleExtractLabels = useCallback(async () => {
    if (!datasetPath.trim()) {
      setStatus('warning', 'Please enter a dataset path first.')
      return
    }
    if (!validationPassed) {
      setStatus('warning', 'Validate the dataset path first (same as Load).')
      return
    }
    setBusyOp('extract')
    try {
      const res = await api.extractLabelsFromPath(datasetPath.trim())
      if (res.labels.length > 0) {
        setLabelsInput(res.labels.join(', '))
      }
      if (res.ok && res.labels.length > 0) {
        setStatus('success', res.message ?? `Extracted ${res.labels.length} label(s) from dataset.`)
      } else {
        setStatus(
          res.labels.length > 0 ? 'success' : 'warning',
          res.message ?? 'No labels found in annotation files.',
        )
      }
    } catch (err: unknown) {
      const msg =
        (err as { friendlyMessage?: string })?.friendlyMessage ??
        'Failed to extract labels.'
      setStatus('error', msg)
    } finally {
      setBusyOp(null)
    }
  }, [datasetPath, validationPassed])

  const handleUseDefaults = useCallback(async () => {
    setBusyOp('defaults')
    try {
      const labels = await api.getDefaultLabels()
      setLabelsInput(labels.join(', '))
      setStatus('success', `Loaded ${labels.length} default label(s).`)
    } catch (err: unknown) {
      const msg =
        (err as { friendlyMessage?: string })?.friendlyMessage ??
        'Failed to load default labels.'
      setStatus('error', msg)
    } finally {
      setBusyOp(null)
    }
  }, [])

  const handleLoad = useCallback(async () => {
    if (!datasetPath.trim()) {
      setStatus('warning', 'Please enter a dataset path first.')
      return
    }
    setBusyOp('load')
    setStatus('idle', '')
    try {
      const inputLabels = parseLabels(labelsInput)
      const result = await api.loadDataset(datasetPath.trim(), {
        // Path has already been validated on this screen; avoid rescanning.
        skipValidation: validationPassed,
        // Large datasets can exceed the default client timeout.
        timeoutMs: 30 * 60 * 1000,
        // Explicitly pass [] when blank: tells backend to reset to dataset labels.
        labels: inputLabels,
        // Setup load should behave as a fresh start for the current dataset.
        resetAnnotations: true,
      })
      if (result.success) {
        const finalLabels =
          inputLabels.length > 0 ? inputLabels : result.labels
        // Do not block route transition on a second full annotation scan.
        // LeftPanel refreshes observed class counts after the annotator opens.
        const initialSourceLabels = result.source_labels ?? []
        const stats = result.stats ?? (validationPassed ? validatedStats : null)
        setDataset(datasetPath.trim(), result.images, finalLabels, initialSourceLabels, stats, result.review_generation)
        setStatus('success', result.message || 'Dataset loaded successfully.')
        const destination = datasetPath.trim() === handoff?.datasetPath
        const cycle = destination && typeof handoff?.humanLoopCycle === 'string' &&
          /^[a-f0-9]{32}$/.test(handoff.humanLoopCycle) ? handoff.humanLoopCycle : null
        const annotationModel = destination ? handoff?.annotationModel : undefined
        setTimeout(() => {
          if (cycle) navigate('/human-loop?' + new URLSearchParams({cycle}))
          else navigate('/annotate', {state: annotationModel ? {annotationModel} : null})
        }, 400)
      } else {
        setStatus('error', result.message || 'Failed to load dataset.')
      }
    } catch (err: unknown) {
      const msg =
        (err as { friendlyMessage?: string })?.friendlyMessage ??
        'Failed to load dataset.'
      setStatus('error', msg)
    } finally {
      setBusyOp(null)
    }
  }, [datasetPath, labelsInput, navigate, setDataset, validationPassed, validatedStats])

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      void handleValidate()
    }
  }

  const handleBrowseClick = useCallback(async () => {
    if (!browseDatasetPath) return
    try {
      const picked = await browseDatasetPath()
      if (!picked) return
      setDatasetPath(picked)
      setValidationPassed(false)
      setValidatedStats(null)
      setValidateJobId(null)
    } catch {
      // best-effort; errors surface in Electron logs
    }
  }, [browseDatasetPath])

  // ── Render ──

  return (
    <div className="h-full flex flex-col items-center justify-start bg-gray-900 px-4 py-10 overflow-y-auto">
      {/* ── Page header ── */}
      <div className="mb-8 text-center">
        <div className="inline-flex items-center justify-center h-14 w-14 rounded-2xl bg-blue-600/20 border border-blue-500/30 mb-4">
          <span className="text-3xl" aria-hidden="true">🔍</span>
        </div>
        <h1 className="text-2xl font-bold text-gray-50 tracking-tight">
          Crack&nbsp;to&nbsp;Label
        </h1>
        <p className="mt-1.5 text-sm text-gray-400">
          Configure your dataset and labels to start annotating
        </p>
        <Link to="/human-loop" className="btn-ghost mt-2 text-sm">Human Loop</Link>
      </div>

      {/* ── Main card column ── */}
      <div className="w-full max-w-xl space-y-4">

        {/* ── Dataset path ── */}
        <Card title="Dataset Path">
          <div className="space-y-3">
            <p className="text-xs text-gray-400 leading-relaxed">
              Enter the absolute path to the folder containing your images.
              The backend will read this path directly from the filesystem.
            </p>

            <div>
              <label htmlFor="dataset-path" className="label-text">
                Folder path
              </label>
              <div className="flex gap-2">
                <input
                  id="dataset-path"
                  type="text"
                  className="input flex-1 font-mono text-xs"
                  placeholder="e.g. C:\data\crack_images or /home/user/dataset"
                  value={datasetPath}
                  onChange={(e) => {
                    setDatasetPath(e.target.value)
                    setValidationPassed(false)
                    setValidatedStats(null)
                    setValidateJobId(null)
                  }}
                  onKeyDown={handleKeyDown}
                  disabled={busy}
                  spellCheck={false}
                  autoComplete="off"
                />

                {canBrowse ? (
                  <Tooltip text="Open a native folder picker (desktop mode).">
                    <button
                      className="btn-secondary flex-shrink-0"
                      type="button"
                      onClick={() => void handleBrowseClick()}
                      aria-label="Browse for dataset folder"
                    >
                      📁 Browse
                    </button>
                  </Tooltip>
                ) : (
                  <Tooltip text="Browser can't open a file picker for server-side paths. Type the path manually.">
                    <button
                      className="btn-secondary flex-shrink-0 cursor-not-allowed opacity-50"
                      disabled
                      aria-label="Browse (not available in browser)"
                      title="File browser unavailable — type the path manually"
                    >
                      📁 Browse
                    </button>
                  </Tooltip>
                )}
              </div>
              {!canBrowse && (
                <p className="mt-1 text-xs text-gray-500">
                  ℹ The Browse button is unavailable in a normal browser — type the path above. Use the desktop
                  launcher for native browsing.
                </p>
              )}
            </div>

            <div className="flex gap-2">
              <button
                className="btn-primary flex-1"
                onClick={handleValidate}
                disabled={busy || !backendReady || !datasetPath.trim()}
              >
                {busyOp === 'validate' ? (
                  <>
                    <Spinner /> Validating…
                  </>
                ) : (
                  '✓ Validate Path'
                )}
              </button>
            </div>
          </div>
        </Card>

        {/* ── Stats (shown after validation) ── */}
        {validationPassed && validatedStats && (
          <Card title="Dataset Info">
            <DatasetStatsPanel stats={validatedStats} />
          </Card>
        )}

        {/* ── Labels ── */}
        <Card title="Labels">
          <div className="space-y-3">
            <div>
              <label htmlFor="labels-input" className="label-text">
                Labels (comma-separated)
              </label>
              <textarea
                id="labels-input"
                rows={3}
                className="input resize-none font-mono text-xs"
                placeholder="crack.fatigue, crack.block, crack.longitudinal, pothole"
                value={labelsInput}
                onChange={(e) => setLabelsInput(e.target.value)}
                disabled={busy}
                spellCheck={false}
              />
            </div>

            <div className="flex gap-2">
              <button
                className="btn-secondary flex-1 text-xs"
                onClick={handleUseDefaults}
                disabled={busy}
                title="Load the protocol core target labels"
              >
                {busyOp === 'defaults' ? (
                  <>
                    <Spinner /> Loading…
                  </>
                ) : (
                  '⬇ Use Defaults'
                )}
              </button>

              <button
                className="btn-secondary flex-1 text-xs"
                onClick={handleExtractLabels}
                disabled={busy || !datasetPath.trim() || !validationPassed}
                title="Extract labels from annotation files (validate path first)"
              >
                {busyOp === 'extract' ? (
                  <>
                    <Spinner /> Extracting…
                  </>
                ) : (
                  '⤴ Extract from Dataset'
                )}
              </button>
            </div>

            {parseLabels(labelsInput).length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {parseLabels(labelsInput).map((lbl, i) => {
                  const hue = (i * 137.5) % 360
                  return (
                    <span
                      key={lbl}
                      className="badge text-xs"
                      style={{
                        backgroundColor: `hsla(${hue},60%,35%,0.5)`,
                        color: `hsl(${hue},80%,80%)`,
                        borderColor: `hsla(${hue},60%,50%,0.4)`,
                        border: '1px solid',
                      }}
                    >
                      {lbl}
                    </span>
                  )
                })}
              </div>
            )}
          </div>
        </Card>

        {/* ── Status banner ── */}
        <ProgressBanner progress={busyOp === 'validate' ? validateProgress : null} message={statusType === 'idle' ? statusMessage : ''} />
        <StatusBanner type={statusType} message={statusMessage} />

        {/* ── Load button (CTk parity: validate path before starting) ── */}
        <button
          className="btn-primary w-full py-2.5 text-base font-semibold"
          onClick={handleLoad}
          disabled={busy || !datasetPath.trim() || !validationPassed}
          title={
            !validationPassed && datasetPath.trim()
              ? 'Validate the dataset path first'
              : undefined
          }
        >
          {busyOp === 'load' ? (
            <span className="flex items-center justify-center gap-2">
              <Spinner size="md" />
              Loading Dataset…
            </span>
          ) : (
            '→ Load Dataset & Start Annotating'
          )}
        </button>

        {/* ── Footer note ── */}
        <p className="text-center text-xs text-gray-600">
          You can reload or switch datasets at any time by returning to this page.
        </p>
        <p className="text-center text-xs text-gray-600">
          <Link to="/collector" className="text-blue-400 hover:text-blue-300 underline">
            Street-view collector (desktop)
          </Link>
        </p>
      </div>
    </div>
  )
}
