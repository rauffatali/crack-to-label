import { useEffect, useLayoutEffect, useRef, useState, useCallback } from 'react'
import { Routes, Route, Navigate, useLocation } from 'react-router-dom'
import ComparePage from './pages/ComparePage'
import { comparisonBlocker, selectHasUnsavedChanges, useStore } from './store'
import { api } from './api/client'
import SetupPage from './pages/SetupPage'
import AnnotatorPage from './pages/AnnotatorPage'
import CollectorPage from './pages/CollectorPage'
import AnalyticsPage from './pages/AnalyticsPage'
import TrainingRunsPage from './pages/TrainingRunsPage'
import HumanLoopPage from './pages/HumanLoopPage'
import { tryRestoreWebSession } from './lib/sessionRestore'
import { formatShortcutLabel } from './lib/platform'
import type { Toast } from './types'
import shortcutsData from './shortcuts.json'

// ─── Connection status indicator ─────────────────────────────────────────────

type ConnectionState = 'connected' | 'disconnected' | 'checking'
const STARTUP_READINESS_DEADLINE_MS = 90_000
const STARTUP_HEALTH_POLL_MS = 500
const STEADY_HEALTH_POLL_MS = 5_000

function ConnectionBadge({ state }: { state: ConnectionState }) {
  if (state === 'connected') return null

  const label = state === 'checking' ? 'Connecting…' : 'Backend offline'
  const cls =
    state === 'checking'
      ? 'bg-amber-900/80 border-amber-700 text-amber-200'
      : 'bg-red-900/80 border-red-700 text-red-200'

  return (
    <div
      className={`fixed top-2 left-1/2 -translate-x-1/2 z-[200] flex items-center gap-1.5
                  px-3 py-1 rounded-full border text-xs font-medium shadow-panel ${cls}`}
    >
      <span
        className={`inline-block h-2 w-2 rounded-full ${
          state === 'checking'
            ? 'bg-amber-400 animate-pulse'
            : 'bg-red-500'
        }`}
      />
      {label}
    </div>
  )
}

// ─── Single toast item ────────────────────────────────────────────────────────

function ToastItem({ toast, onDismiss }: { toast: Toast; onDismiss: (id: string) => void }) {
  const iconMap: Record<Toast['severity'], string> = {
    info:    'ℹ',
    success: '✓',
    warning: '⚠',
    error:   '✕',
  }

  const colorMap: Record<Toast['severity'], string> = {
    info:    'toast-info',
    success: 'toast-success',
    warning: 'toast-warning',
    error:   'toast-error',
  }

  return (
    <div className={colorMap[toast.severity]}>
      <span className="mt-0.5 flex-shrink-0 text-sm leading-none">
        {iconMap[toast.severity]}
      </span>
      <span className="flex-1 leading-snug">{toast.message}</span>
      <button
        onClick={() => onDismiss(toast.id)}
        className="flex-shrink-0 opacity-60 hover:opacity-100 transition-opacity text-base leading-none ml-1"
        aria-label="Dismiss"
      >
        ×
      </button>
    </div>
  )
}

// ─── Toast container ─────────────────────────────────────────────────────────

function ToastContainer() {
  const toasts = useStore((s) => s.toasts)
  const removeToast = useStore((s) => s.removeToast)

  if (!toasts.length) return null

  return (
    <div
      className="fixed bottom-8 right-4 z-[300] flex flex-col gap-2 items-end"
      aria-live="polite"
      aria-label="Notifications"
    >
      {toasts.map((t) => (
        <ToastItem key={t.id} toast={t} onDismiss={removeToast} />
      ))}
    </div>
  )
}

// ─── Shortcuts help overlay ───────────────────────────────────────────────────

/** Mirrors `SegmentationAnnotator.SHORTCUT_BINDINGS` in `gui/ctk/annotation_window.py` + web nav. */
type ShortcutRow = { group: string; keys: string; description: string; source?: string }
const SHORTCUTS = shortcutsData.map((row) => ({
  ...row,
  keys: formatShortcutLabel(row.keys),
})) as ShortcutRow[]

function ShortcutsHelp() {
  const show = useStore((s) => s.showShortcutsHelp)
  const setShow = useStore((s) => s.setShowShortcutsHelp)

  if (!show) return null

  // Group rows
  const groups = Array.from(new Set(SHORTCUTS.map((s) => s.group)))

  return (
    <div className="modal-backdrop" onClick={() => setShow(false)}>
      <div
        className="modal-box w-[min(720px,95vw)] max-h-[85vh] flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-3 border-b border-gray-700">
          <h2 className="text-base font-semibold text-gray-100">Keyboard Shortcuts</h2>
          <button
            onClick={() => setShow(false)}
            className="btn-ghost btn-icon text-gray-400 hover:text-gray-100"
            aria-label="Close"
          >
            ✕
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5">
          <table className="w-full text-sm border-collapse">
            <thead>
              <tr className="text-xs text-gray-500 uppercase">
                <th className="text-left pb-2 w-24">Group</th>
                <th className="text-left pb-2 w-48">Keys</th>
                <th className="text-left pb-2">Description</th>
              </tr>
            </thead>
            <tbody>
              {groups.map((group) =>
                SHORTCUTS.filter((s) => s.group === group).map((row, i) => (
                  <tr
                    key={`${group}-${i}`}
                    className="border-t border-gray-700/50 hover:bg-gray-700/20"
                  >
                    <td className="py-1.5 text-gray-500 text-xs">
                      {i === 0 ? group : ''}
                    </td>
                    <td className="py-1.5">
                      <kbd className="px-1.5 py-0.5 rounded bg-gray-700 text-gray-200
                                      text-xs font-mono border border-gray-600">
                        {row.keys}
                      </kbd>
                    </td>
                    <td className="py-1.5 text-gray-300">{row.description}</td>
                  </tr>
                )),
              )}
            </tbody>
          </table>
        </div>

        {/* Footer */}
        <div className="px-5 py-3 border-t border-gray-700 flex justify-end">
          <button className="btn-secondary" onClick={() => setShow(false)}>
            Close
          </button>
        </div>
      </div>
    </div>
  )
}

// ─── Root redirect ────────────────────────────────────────────────────────────

function RootRedirect() {
  const images = useStore((s) => s.images)
  return <Navigate to={images.length > 0 ? '/annotate' : '/setup'} replace />
}

// ─── App ──────────────────────────────────────────────────────────────────────

// Keep the same editor mounted when history would bypass Save & Compare.
function ReviewRoute() {
  const comparing = useLocation().pathname === '/compare'
  const dirty = useStore(selectHasUnsavedChanges)
  const blocker = useStore(comparisonBlocker)
  const version = useStore(s => s.datasetVersion)
  const rescanning = useStore(s => s.rescanInProgress)
  // Loading the restored editor in the background is safe once already in Compare.
  const inGallery = useRef(false)
  const showGallery = !rescanning && comparing && !dirty && (!blocker || inGallery.current)
  useLayoutEffect(() => { inGallery.current = showGallery }, [showGallery])
  if (rescanning) return <main role="status" className="min-h-screen bg-gray-900 flex items-center justify-center text-gray-300 text-sm">Refreshing dataset...</main>
  if (showGallery) return <ComparePage key={version} />
  return <>
    <AnnotatorPage />
    {comparing && <Navigate to="/annotate" replace />}
  </>
}

function LegacyModelLakeLink() {
  const { search } = useLocation()
  const query = new URLSearchParams(search)
  query.set('view', 'models')
  return <Navigate to={`/trainer?${query}`} replace />
}

export default function App() {
  const [connection, setConnection] = useState<ConnectionState>('checking')
  const [sessionReady, setSessionReady] = useState(false)
  const [startupTimedOut, setStartupTimedOut] = useState(false)
  const [backendInstanceId, setBackendInstanceId] = useState<string | null>(null)
  const [fatalErr, setFatalErr] = useState<string | null>(null)
  const addToast = useStore((s) => s.addToast)
  const setSettings = useStore((s) => s.setSettings)
  const settings = useStore((s) => s.settings)

  // Load settings on mount
  const loadSettings = useCallback(async () => {
    try {
      const s = await api.getSettings()
      // Use setSettings but bypass the API call – directly set in store
      // We call the store setter with the fetched value; since it calls saveSettings
      // internally we just set the state directly via a local approach.
      // Actually we want to just hydrate the store without re-saving.
      // We'll set it through the store action which saves it – that's fine on first load.
      void setSettings(s)
    } catch {
      // Backend not ready yet – will retry via health poll
    }
  }, [setSettings])

  // Health polling + process-aware session restore (dataset path + last image).
  // User intent persists, while backend job/session state is process-local.
  useEffect(() => {
    let stopped = false
    let timer: ReturnType<typeof setTimeout> | null = null
    let checking = false
    let routesExposed = false
    let wasConnected = false
    let observedInstanceId: string | null = null
    let outageStartedAt = Date.now()

    const check = async () => {
      if (stopped || checking) return
      checking = true
      let nextDelay = routesExposed ? STEADY_HEALTH_POLL_MS : STARTUP_HEALTH_POLL_MS
      try {
        const health = await api.health()
        if (stopped) return
        // Production always supplies the process ID. The fallback keeps local
        // frontend mocks compatible without weakening production detection.
        const instanceId = health.backend_instance_id || `legacy:${health.version}`
        const firstReady = observedInstanceId === null
        const processChanged = !firstReady && observedInstanceId !== instanceId

        setConnection('connected')
        setStartupTimedOut(false)
        setBackendInstanceId(instanceId)
        outageStartedAt = 0

        if (firstReady || processChanged) {
          observedInstanceId = instanceId
          if (processChanged) useStore.getState().invalidateReviewSession()
          await loadSettings()
          const restore = await tryRestoreWebSession({ force: processChanged })
          if (restore.status === 'failed') {
            addToast(
              'The previous dataset could not be restored. Validate the saved dataset path.',
              'error',
              0,
            )
          }
          if (!stopped && !routesExposed) {
            routesExposed = true
            setSessionReady(true)
          }
        } else if (!wasConnected) {
          addToast('Backend reconnected', 'success', 2500)
          void loadSettings()
        }
        wasConnected = true
        nextDelay = STEADY_HEALTH_POLL_MS
      } catch {
        if (stopped) return
        if (!outageStartedAt) outageStartedAt = Date.now()
        const timedOut = Date.now() - outageStartedAt >= STARTUP_READINESS_DEADLINE_MS
        setConnection(timedOut ? 'disconnected' : 'checking')
        setStartupTimedOut(timedOut)
        if (wasConnected) {
          addToast('Lost connection to backend', 'warning', 0)
        }
        wasConnected = false
        nextDelay = timedOut ? STEADY_HEALTH_POLL_MS : STARTUP_HEALTH_POLL_MS
      } finally {
        checking = false
        if (!stopped) {
          timer = setTimeout(() => void check(), nextDelay)
        }
      }
    }

    void check()
    return () => {
      stopped = true
      if (timer) clearTimeout(timer)
    }
  }, [addToast, loadSettings])

  // Surface renderer crashes as an on-screen overlay (helps debug "blue screen").
  useEffect(() => {
    const onError = (e: ErrorEvent) => {
      const msg = e?.error?.stack || e?.message || 'Unknown error'
      setFatalErr(String(msg))
    }
    const onRejection = (e: PromiseRejectionEvent) => {
      const msg = (e?.reason?.stack || e?.reason?.message || e?.reason || 'Unhandled rejection') as unknown
      setFatalErr(String(msg))
    }
    window.addEventListener('error', onError)
    window.addEventListener('unhandledrejection', onRejection)
    return () => {
      window.removeEventListener('error', onError)
      window.removeEventListener('unhandledrejection', onRejection)
    }
  }, [])

  // Suppress unused settings warning – settings is read by child components via store
  void settings

  if (!sessionReady || startupTimedOut) {
    return (
      <div className="min-h-screen bg-gray-900 flex items-center justify-center text-gray-400 text-sm">
        {startupTimedOut ? 'Backend startup failed. Retrying…' : 'Connecting…'}
      </div>
    )
  }

  return (
    <>
      <ConnectionBadge state={connection} />
      {fatalErr && (
        <div className="fixed inset-0 z-[99999] bg-gray-950/95 text-red-200 p-4 overflow-auto">
          <div className="max-w-4xl mx-auto">
            <div className="flex items-center justify-between gap-3">
              <h2 className="text-base font-semibold">UI Error</h2>
              <button
                type="button"
                className="btn-secondary text-xs"
                onClick={() => setFatalErr(null)}
              >
                Dismiss
              </button>
            </div>
            <pre className="mt-3 whitespace-pre-wrap break-words text-xs font-mono text-red-200/90">
              {fatalErr}
            </pre>
          </div>
        </div>
      )}

      <Routes>
        <Route path="/" element={<RootRedirect />} />
        <Route
          path="/setup"
          element={
            <SetupPage
              backendReady={connection === 'connected'}
              backendInstanceId={backendInstanceId}
            />
          }
        />
        <Route path="/annotate" element={<ReviewRoute />} />
        <Route path="/compare" element={<ReviewRoute />} />
        <Route path="/collector" element={<CollectorPage />} />
        <Route path="/analytics" element={<AnalyticsPage />} />
        <Route path="/trainer" element={<TrainingRunsPage />} />
        <Route path="/human-loop" element={<HumanLoopPage />} />
        <Route path="/model-lake" element={<LegacyModelLakeLink />} />
        {/* Catch-all */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>

      <ToastContainer />
      <ShortcutsHelp />
    </>
  )
}
