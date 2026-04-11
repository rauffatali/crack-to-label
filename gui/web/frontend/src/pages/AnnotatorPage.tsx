import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useStore, selectCurrentIndex, selectCanUndo, selectCanRedo } from '../store'
import { api } from '../api/client'
import TopToolbar from '../components/panels/TopToolbar'
import LeftPanel from '../components/panels/LeftPanel'
import RightPanel from '../components/panels/RightPanel'
import ViewportCanvas from '../components/canvas/ViewportCanvas'

// ─── Status bar ───────────────────────────────────────────────────────────────

interface StatusBarProps {
  cursorX: number | null
  cursorY: number | null
}

function StatusBar({ cursorX, cursorY }: StatusBarProps) {
  const currentImageDetail = useStore((s) => s.currentImageDetail)
  const zoom = useStore((s) => s.zoom)
  const dirtyAnnotations = useStore((s) => s.dirtyAnnotations)
  const savingAnnotations = useStore((s) => s.savingAnnotations)

  return (
    <div
      className="flex items-center gap-4 px-3 border-t border-gray-700 bg-gray-800/80
                 text-xs text-gray-400 flex-shrink-0 no-select"
      style={{ height: 'var(--statusbar-h, 28px)' }}
    >
      {/* Image path */}
      <span className="flex-1 truncate font-mono">
        {currentImageDetail ? currentImageDetail.rel_path : '—'}
      </span>

      {/* Image dimensions */}
      {currentImageDetail && (
        <span className="flex-shrink-0 text-gray-500">
          {currentImageDetail.width} × {currentImageDetail.height}
        </span>
      )}

      {/* Cursor position */}
      <span className="flex-shrink-0 w-28 text-right font-mono">
        {cursorX !== null && cursorY !== null
          ? `x: ${Math.round(cursorX)}  y: ${Math.round(cursorY)}`
          : 'x: —  y: —'}
      </span>

      {/* Zoom */}
      <span className="flex-shrink-0 w-16 text-right">
        {Math.round(zoom * 100)}%
      </span>

      {/* Dirty / saving indicator */}
      <span className="flex-shrink-0 w-16 text-right">
        {savingAnnotations ? (
          <span className="text-blue-400 animate-pulse">saving…</span>
        ) : dirtyAnnotations ? (
          <span className="text-amber-400">● unsaved</span>
        ) : (
          <span className="text-gray-600">saved</span>
        )}
      </span>
    </div>
  )
}

// ─── AI Predict button (lives in toolbar area but logic here) ─────────────────

// ─── Main page ────────────────────────────────────────────────────────────────

export default function AnnotatorPage() {
  const navigate = useNavigate()

  // Store selectors
  const images = useStore((s) => s.images)
  const currentImageId = useStore((s) => s.currentImageId)
  const loadingImage = useStore((s) => s.loadingImage)
  const navigateTo = useStore((s) => s.navigateTo)
  const navigatePrev = useStore((s) => s.navigatePrev)
  const navigateNext = useStore((s) => s.navigateNext)
  const saveCurrentAnnotations = useStore((s) => s.saveCurrentAnnotations)
  const deleteSelected = useStore((s) => s.deleteSelected)
  const deletePolygonVertex = useStore((s) => s.deletePolygonVertex)
  const selectAllAnnotations = useStore((s) => s.selectAllAnnotations)
  const confirmPendingPolygonMerge = useStore((s) => s.confirmPendingPolygonMerge)
  const toggleMaskOverlay = useStore((s) => s.toggleMaskOverlay)
  const setZoom = useStore((s) => s.setZoom)
  const zoom = useStore((s) => s.zoom)
  const activeTool = useStore((s) => s.activeTool)
  const setActiveTool = useStore((s) => s.setActiveTool)
  const undo = useStore((s) => s.undo)
  const redo = useStore((s) => s.redo)
  const canUndo = useStore(selectCanUndo)
  const canRedo = useStore(selectCanRedo)
  const currentIndex = useStore(selectCurrentIndex)
  const setShowShortcutsHelp = useStore((s) => s.setShowShortcutsHelp)
  const loadAIStatus = useStore((s) => s.loadAIStatus)
  const addToast = useStore((s) => s.addToast)
  const popLastSamPromptPoint = useStore((s) => s.popLastSamPromptPoint)
  const currentImageDetail = useStore((s) => s.currentImageDetail)
  const hasMask = useStore((s) => s.currentImageDetail?.has_mask ?? false)

  // Canvas container ref for fitToWindow
  const canvasContainerRef = useRef<HTMLDivElement>(null)
  const fitToWindow = useStore((s) => s.fitToWindow)

  // Local UI state
  const [cursorPos, setCursorPos] = useState<{ x: number | null; y: number | null }>({
    x: null,
    y: null,
  })
  const [canvasImageSettled, setCanvasImageSettled] = useState(false)

  // ── Redirect if no dataset ──────────────────────────────────────────────────
  useEffect(() => {
    if (images.length === 0) {
      navigate('/setup', { replace: true })
    }
  }, [images, navigate])

  // ── Navigate to first image on mount ───────────────────────────────────────
  useEffect(() => {
    if (images.length > 0 && currentImageId === null) {
      void navigateTo(images[0].id)
    }
  }, [images, currentImageId, navigateTo])

  // ── Poll AI status + hydrate saved AI config from backend ───────────────────
  useEffect(() => {
    void loadAIStatus()
    void api.getAIConfig().then((cfg) => {
      if (cfg) useStore.getState().setAIConfig(cfg)
    })
    const t = setInterval(() => { void loadAIStatus() }, 10_000)
    return () => clearInterval(t)
  }, [loadAIStatus])

  // Drop Points tool when model is not SAM (supports_prompt false)
  const aiStatus = useStore((s) => s.aiStatus)
  useEffect(() => {
    if (activeTool === 'points' && aiStatus && !aiStatus.supports_prompt) {
      setActiveTool('select')
    }
  }, [activeTool, aiStatus, setActiveTool])

  // ── Fit to window when image changes and when container resizes ───────────
  useEffect(() => {
    const el = canvasContainerRef.current
    if (!currentImageDetail || !el) return

    let rafId: number | null = null

    const doFit = () => {
      const w = el.clientWidth
      const h = el.clientHeight
      if (w > 0 && h > 0) {
        fitToWindow(w, h)
      }
    }

    const scheduleFit = () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId)
      rafId = window.requestAnimationFrame(() => {
        rafId = null
        doFit()
      })
    }

    scheduleFit()
    const ro = new ResizeObserver(() => {
      scheduleFit()
    })
    ro.observe(el)

    return () => {
      ro.disconnect()
      if (rafId !== null) window.cancelAnimationFrame(rafId)
    }
  }, [currentImageDetail?.id, currentImageDetail?.width, currentImageDetail?.height, fitToWindow])

  useEffect(() => {
    setCanvasImageSettled(false)
  }, [currentImageId])

  // NOTE: AI predict results are now applied from the RightPanel (AI Model section).

  // ── Keyboard shortcuts ─────────────────────────────────────────────────────
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      // Don't trigger shortcuts when typing in an input/textarea
      const tag = (e.target as HTMLElement).tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return

      const ctrl = e.ctrlKey || e.metaKey
      const shift = e.shiftKey

      switch (true) {
        // Navigation
        case e.key === 'ArrowLeft' || (e.key === 'a' && !ctrl):
          e.preventDefault()
          void navigatePrev()
          break
        case e.key === 'ArrowRight' || (e.key === 'd' && !ctrl):
          e.preventDefault()
          void navigateNext()
          break

        // Save
        case e.key.toLowerCase() === 's':
          e.preventDefault()
          if (e.repeat) break
          void saveCurrentAnnotations()
          addToast('Annotations saved', 'success', 1500)
          break

        // Undo / redo
        case ctrl && e.key === 'z' && !shift:
          e.preventDefault()
          {
            const req = { handled: false }
            window.dispatchEvent(new CustomEvent('polygon-draft-undo-request', { detail: req }))
            if (req.handled) break
          }
          if (canUndo) undo()
          break
        case (ctrl && e.key === 'y') || (ctrl && shift && e.key === 'z'):
          e.preventDefault()
          {
            const req = { handled: false }
            window.dispatchEvent(new CustomEvent('polygon-draft-redo-request', { detail: req }))
            if (req.handled) break
          }
          if (canRedo) redo()
          break

        // Delete selected (Points tool: Backspace pops last SAM click first)
        case e.key === 'Delete' || e.key === 'Backspace':
          e.preventDefault()
          if (e.key === 'Backspace' && activeTool === 'points') {
            const st = useStore.getState()
            if (st.samPromptStack.length > 0) {
              popLastSamPromptPoint()
              break
            }
          }
          {
            const st = useStore.getState()
            const f = st.polygonVertexFocus
            if (f && activeTool === 'select') {
              const p = st.polygons.find((x) => x.id === f.id)
              if (p && p.selected && p.points.length > 3) {
                deletePolygonVertex(f.id, f.vi)
                break
              }
            }
          }
          deleteSelected()
          break

        case e.key === 'i' || e.key === 'I':
          e.preventDefault()
          {
            const st = useStore.getState()
            if (!st.aiStatus?.loaded || !st.aiStatus?.supports_prompt) {
              addToast('Points tool requires a loaded SAM model.', 'warning', 2500)
              break
            }
            setActiveTool('points')
          }
          break

        // Select all annotations (CTk parity)
        case ctrl && e.key === 'a':
          e.preventDefault()
          selectAllAnnotations()
          break

        // Confirm pending polygon merge
        case (e.key === 'm' || e.key === 'M') && !ctrl:
          e.preventDefault()
          if (confirmPendingPolygonMerge()) {
            addToast('Merged polygons', 'success', 1800)
          }
          break

        // Finish in-progress polygon draft
        case e.key === 'Enter' && !ctrl:
          if (activeTool !== 'polygon') break
          e.preventDefault()
          {
            const req = { handled: false }
            window.dispatchEvent(new CustomEvent('polygon-draft-finish-request', { detail: req }))
          }
          break

        // Mask overlay (disabled while manual session is active — mask is forced off)
        case ctrl && e.key === 'm':
          e.preventDefault()
          if (!hasMask) break
          toggleMaskOverlay()
          break

        // Zoom in
        case ctrl && (e.key === '+' || e.key === '='):
          e.preventDefault()
          setZoom(zoom * 1.25)
          break

        // Zoom out
        case ctrl && e.key === '-':
          e.preventDefault()
          setZoom(zoom / 1.25)
          break

        // Fit to window
        case ctrl && e.key === '0': {
          e.preventDefault()
          const el = canvasContainerRef.current
          if (el) fitToWindow(el.clientWidth, el.clientHeight)
          break
        }

        // Tool shortcuts
        case e.key === 'b':
          e.preventDefault()
          setActiveTool('box')
          break
        case e.key === 'p':
          e.preventDefault()
          setActiveTool('polygon')
          break
        case e.key === 'v' || e.key === 'Escape':
          e.preventDefault()
          setActiveTool('select')
          break

        // Help
        case e.key === '?':
          e.preventDefault()
          setShowShortcutsHelp(true)
          break

        default:
          break
      }
    }

    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [
    navigatePrev,
    navigateNext,
    saveCurrentAnnotations,
    undo,
    redo,
    canUndo,
    canRedo,
    deleteSelected,
    deletePolygonVertex,
    selectAllAnnotations,
    confirmPendingPolygonMerge,
    toggleMaskOverlay,
    setZoom,
    zoom,
    fitToWindow,
    setActiveTool,
    activeTool,
    setShowShortcutsHelp,
    addToast,
    popLastSamPromptPoint,
    hasMask,
  ])

  // ── Loading overlay (full-page, first navigation) ───────────────────────────
  if (images.length === 0) return null // will redirect

  const noImage = currentImageId === null && !loadingImage
  const showLoadingOverlay = !noImage && (loadingImage || !canvasImageSettled)

  return (
    <div className="flex flex-col w-full h-full overflow-hidden bg-gray-900">
      {/* ── Top toolbar ── */}
      <TopToolbar
        onFitToWindow={() => {
          const el = canvasContainerRef.current
          if (el) fitToWindow(el.clientWidth, el.clientHeight)
        }}
      />

      {/* ── Main content row ── */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        {/* Left panel */}
        <LeftPanel currentIndex={currentIndex} />

        {/* Canvas area */}
        <div
          ref={canvasContainerRef}
          className={`canvas-container flex-1 relative overflow-hidden bg-gray-950
                      tool-${activeTool}`}
        >
          {/* Loading overlay */}
          {showLoadingOverlay && (
            <div className="fill-parent flex items-center justify-center bg-gray-950/80 z-10">
              <div className="flex flex-col items-center gap-3">
                <span className="spinner-lg" />
                <span className="text-sm text-gray-400">Loading image…</span>
              </div>
            </div>
          )}

          {/* No-image placeholder */}
          {noImage && (
            <div className="fill-parent flex items-center justify-center">
              <div className="text-center space-y-2">
                <div className="text-4xl opacity-20">🖼</div>
                <p className="text-sm text-gray-600">No image selected</p>
              </div>
            </div>
          )}

          {/* Actual canvas */}
          {!noImage && (
            <>
              <ViewportCanvas
                containerRef={canvasContainerRef}
                onCursorMove={(x, y) => setCursorPos({ x, y })}
                onImageSettledChange={setCanvasImageSettled}
              />
            </>
          )}
        </div>

        {/* Right panel */}
        <RightPanel />
      </div>

      {/* ── Status bar ── */}
      <StatusBar cursorX={cursorPos.x} cursorY={cursorPos.y} />
    </div>
  )
}
