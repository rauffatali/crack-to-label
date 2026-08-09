import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useStore, selectCurrentIndex, selectCanUndo, selectCanRedo, selectHasUnsavedChanges } from '../store'
import { api } from '../api/client'
import { ensureActiveMiiragModelLoaded, miiragErrorMessage } from '../api/miirag'
import TopToolbar from '../components/panels/TopToolbar'
import LeftPanel from '../components/panels/LeftPanel'
import RightPanel from '../components/panels/RightPanel'
import ViewportCanvas from '../components/canvas/ViewportCanvas'
import { IS_MACOS, isPrimaryModifierActive } from '../lib/platform'

// ─── Status bar ───────────────────────────────────────────────────────────────

interface StatusBarProps {
  cursorX: number | null
  cursorY: number | null
}

function StatusBar({ cursorX, cursorY }: StatusBarProps) {
  const currentImageDetail = useStore((s) => s.currentImageDetail)
  const zoom = useStore((s) => s.zoom)
  const hasUnsavedChanges = useStore(selectHasUnsavedChanges)
  const savingAnnotations = useStore((s) => s.savingAnnotations)

  return (
    <div
      className="flex items-center gap-4 px-3 border-t border-gray-700 bg-gray-800/80
                 text-xs text-gray-400 flex-shrink-0 no-select"
      style={{ height: 'var(--statusbar-h, 28px)' }}
    >
      <span className="flex-1 truncate font-mono">
        {currentImageDetail ? currentImageDetail.rel_path : '—'}
      </span>

      {currentImageDetail && (
        <span className="flex-shrink-0 text-gray-500">
          {currentImageDetail.width} × {currentImageDetail.height}
        </span>
      )}

      <span className="flex-shrink-0 w-28 text-right font-mono">
        {cursorX !== null && cursorY !== null
          ? `x: ${Math.round(cursorX)}  y: ${Math.round(cursorY)}`
          : 'x: —  y: —'}
      </span>

      <span className="flex-shrink-0 w-16 text-right">
        {Math.round(zoom * 100)}%
      </span>

      <span className="flex-shrink-0 w-16 text-right">
        {savingAnnotations ? (
          <span className="text-blue-400 animate-pulse">saving…</span>
        ) : hasUnsavedChanges ? (
          <span className="text-amber-400">● unsaved</span>
        ) : (
          <span className="text-gray-600">saved</span>
        )}
      </span>
    </div>
  )
}

// ─── Main page ────────────────────────────────────────────────────────────────

export default function AnnotatorPage() {
  const navigate = useNavigate()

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
  const persistentTool = useStore((s) => s.persistentTool)
  const setActiveTool = useStore((s) => s.setActiveTool)
  const enterTemporarySelect = useStore((s) => s.enterTemporarySelect)
  const exitTemporarySelect = useStore((s) => s.exitTemporarySelect)
  // Stable tool identity across temporary Ctrl-hold Select.
  const userSelectedTool = persistentTool ?? activeTool
  const undo = useStore((s) => s.undo)
  const redo = useStore((s) => s.redo)
  const canUndo = useStore(selectCanUndo)
  const canRedo = useStore(selectCanRedo)
  const currentIndex = useStore(selectCurrentIndex)
  const setShowShortcutsHelp = useStore((s) => s.setShowShortcutsHelp)
  const loadAIStatus = useStore((s) => s.loadAIStatus)
  const addToast = useStore((s) => s.addToast)
  const popLastSamPromptPoint = useStore((s) => s.popLastSamPromptPoint)
  const clearSamPromptPoints = useStore((s) => s.clearSamPromptPoints)
  const clearSamPreview = useStore((s) => s.clearSamPreview)
  const commitSamPreview = useStore((s) => s.commitSamPreview)
  const currentImageDetail = useStore((s) => s.currentImageDetail)
  const hasMask = useStore((s) => s.currentImageDetail?.has_mask ?? false)
  const hasPolygonMask = useStore((s) => s.currentImageDetail?.has_polygon_source ?? false)
  const hasMaskOverlaySource = hasMask || hasPolygonMask

  const canvasContainerRef = useRef<HTMLDivElement>(null)
  const fitToWindow = useStore((s) => s.fitToWindow)

  const [cursorPos, setCursorPos] = useState<{ x: number | null; y: number | null }>({
    x: null,
    y: null,
  })
  const [canvasImageSettled, setCanvasImageSettled] = useState(false)

  useEffect(() => {
    if (images.length === 0) {
      navigate('/setup', { replace: true })
    }
  }, [images, navigate])

  useEffect(() => {
    if (images.length > 0 && currentImageId === null) {
      void navigateTo(images[0].id)
    }
  }, [images, currentImageId, navigateTo])

  useEffect(() => {
    let cancelled = false

    const restoreRuntime = async () => {
      if (images.length === 0) return
      try {
        const restored = await ensureActiveMiiragModelLoaded()
        if (cancelled) return

        await loadAIStatus()
        const cfg = await api.getAIConfig()
        if (cancelled) return
        if (cfg) useStore.getState().setAIConfig(cfg)

        if (restored.restored && restored.active_version) {
          addToast(
            `Active MIIRAG model ${restored.active_version} restored and ready.`,
            'success',
            3000,
          )
        }
      } catch (err) {
        if (cancelled) return
        void loadAIStatus()
        addToast(
          `Active MIIRAG model could not be restored: ${miiragErrorMessage(err)}`,
          'error',
          7000,
        )
      }
    }

    void restoreRuntime()
    const t = setInterval(() => { void loadAIStatus() }, 10_000)
    return () => {
      cancelled = true
      clearInterval(t)
    }
  }, [images.length, loadAIStatus, addToast])

  const aiStatus = useStore((s) => s.aiStatus)
  const supportsPointPrompt =
    aiStatus?.supports_point_prompt ?? aiStatus?.supports_prompt ?? false
  const supportsInteractivePrompt =
    aiStatus?.supports_interactive_prompt ?? aiStatus?.supports_prompt ?? false
  const supportsSmartPrompt = supportsInteractivePrompt || supportsPointPrompt
  useEffect(() => {
    const pointsUnavailable = userSelectedTool === 'points' && !!aiStatus && !supportsPointPrompt
    const smartUnavailable = userSelectedTool === 'smart' && !!aiStatus && !supportsSmartPrompt
    if (pointsUnavailable || smartUnavailable) {
      setActiveTool('select')
    }
  }, [userSelectedTool, aiStatus, supportsPointPrompt, supportsSmartPrompt, setActiveTool])

  // Manage SAM preview/prompt stack when the user-selected tool changes.
  useEffect(() => {
    const st = useStore.getState()
    const hasCommittablePreview =
      !!st.samPreview
      && st.samPreview.points.length >= 3
      && st.samPreview.imageId === st.currentImageId

    if (userSelectedTool !== 'points' && userSelectedTool !== 'smart') {
      if (hasCommittablePreview) {
        if (st.commitSamPreview()) {
          addToast('Mask committed', 'success', 1500)
        }
      } else if (st.samPreview) {
        clearSamPreview()
      }
      if (useStore.getState().samPromptStack.length > 0) {
        clearSamPromptPoints()
      }
      return
    }

    if (userSelectedTool === 'smart') {
      if (st.samPromptStack.length > 0 && !st.samPreview) {
        void st.runSamPreview()
      }
      return
    }

    // Points tool: keep clicks for manual refinement; auto-commit any carried preview.
    if (hasCommittablePreview) {
      if (st.commitSamPreview()) {
        addToast('Mask committed', 'success', 1500)
      }
    } else if (st.samPreview) {
      clearSamPreview()
    }
  }, [userSelectedTool, clearSamPreview, clearSamPromptPoints, addToast])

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

  // Primary modifier hold: temporarily switch to Select.
  useEffect(() => {
    const isEditable = (el: EventTarget | null): boolean => {
      if (!(el instanceof HTMLElement)) return false
      const tag = el.tagName
      return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== (IS_MACOS ? 'Meta' : 'Control')) return
      if (e.repeat) return
      if (isEditable(e.target)) return
      enterTemporarySelect()
    }

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key !== (IS_MACOS ? 'Meta' : 'Control')) return
      // If the *other* modifier is still held, stay in temp-select.
      if (e.key === 'Control' && e.metaKey) return
      if (e.key === 'Meta' && e.ctrlKey) return
      exitTemporarySelect()
    }

    const onBlur = () => exitTemporarySelect()

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    window.addEventListener('blur', onBlur)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
      window.removeEventListener('blur', onBlur)
    }
  }, [enterTemporarySelect, exitTemporarySelect])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return

      const primary = isPrimaryModifierActive(e)
      const shift = e.shiftKey
      const key = e.key.toLowerCase()

      switch (true) {
        case e.key === 'ArrowLeft' || (e.key === 'a' && !primary):
          e.preventDefault()
          void navigatePrev()
          break
        case e.key === 'ArrowRight' || (e.key === 'd' && !primary):
          e.preventDefault()
          void navigateNext()
          break

        case e.key.toLowerCase() === 's':
          e.preventDefault()
          if (e.repeat) break
          void (async () => {
            const saved = await saveCurrentAnnotations()
            if (saved) {
              addToast('Annotations saved', 'success', 1500)
            }
          })()
          break

        case primary && key === 'z' && !shift:
          e.preventDefault()
          if (e.repeat) break
          {
            const req = { handled: false }
            window.dispatchEvent(new CustomEvent('polygon-draft-undo-request', { detail: req }))
            if (req.handled) break
          }
          if (canUndo) undo()
          break
        case (primary && key === 'y') || (primary && shift && key === 'z'):
          e.preventDefault()
          if (e.repeat) break
          {
            const req = { handled: false }
            window.dispatchEvent(new CustomEvent('polygon-draft-redo-request', { detail: req }))
            if (req.handled) break
          }
          if (canRedo) redo()
          break

        // Delete selected (Backspace pops last prompt click in prompt tools).
        case e.key === 'Delete' || e.key === 'Backspace':
          e.preventDefault()
          if (
            e.key === 'Backspace'
            && (userSelectedTool === 'points' || userSelectedTool === 'smart')
          ) {
            const st = useStore.getState()
            if (st.samPromptStack.length > 0) {
              popLastSamPromptPoint()
              // Refresh Smart preview after popping a click.
              if (userSelectedTool === 'smart') {
                void useStore.getState().runSamPreview()
              }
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
            const pointsOk =
              st.aiStatus?.supports_point_prompt ?? st.aiStatus?.supports_prompt ?? false
            const smartOk =
              (st.aiStatus?.supports_interactive_prompt ?? st.aiStatus?.supports_prompt ?? false)
              || (st.aiStatus?.supports_point_prompt ?? st.aiStatus?.supports_prompt ?? false)
            const requiresSmart = shift
            const toolOk = requiresSmart ? smartOk : pointsOk
            if (!st.aiStatus?.loaded || !toolOk) {
              addToast(
                `${shift ? 'Smart' : 'Points'} tool is unavailable for the loaded model.`,
                'warning',
                2500,
              )
              break
            }
            // Shift+I → Smart tool (magic wand), plain I → Points tool (manual).
            setActiveTool(shift ? 'smart' : 'points')
          }
          break

        case primary && e.key === 'a':
          e.preventDefault()
          selectAllAnnotations()
          break

        case (e.key === 'm' || e.key === 'M') && !primary:
          e.preventDefault()
          if (confirmPendingPolygonMerge()) {
            addToast('Merged polygons', 'success', 1800)
          }
          break

        // Finish polygon draft or commit Smart preview.
        case e.key === 'Enter' && !primary:
          if (userSelectedTool === 'smart') {
            const st = useStore.getState()
            if (st.samPreview && st.samPreview.imageId === st.currentImageId) {
              e.preventDefault()
              if (commitSamPreview()) {
                addToast('Mask committed', 'success', 1500)
              }
              break
            }
          }
          if (userSelectedTool !== 'polygon') break
          e.preventDefault()
          {
            const req = { handled: false }
            window.dispatchEvent(new CustomEvent('polygon-draft-finish-request', { detail: req }))
          }
          break

        case primary && e.key === 'm':
          e.preventDefault()
          if (!hasMaskOverlaySource) break
          toggleMaskOverlay()
          break

        case primary && (e.key === '+' || e.key === '='):
          e.preventDefault()
          setZoom(zoom * 1.25)
          break

        case primary && e.key === '-':
          e.preventDefault()
          setZoom(zoom / 1.25)
          break

        case primary && e.key === '0': {
          e.preventDefault()
          const el = canvasContainerRef.current
          if (el) fitToWindow(el.clientWidth, el.clientHeight)
          break
        }

        case e.key === 'b':
          e.preventDefault()
          setActiveTool('box')
          break
        case e.key === 'p':
          e.preventDefault()
          setActiveTool('polygon')
          break
        case e.key === 'v' || e.key === 'Escape': {
          e.preventDefault()
          const st = useStore.getState()
          // In prompt tools, Escape clears preview/clicks without leaving tool.
          if (
            e.key === 'Escape'
            && (userSelectedTool === 'points' || userSelectedTool === 'smart')
            && (st.samPreview || st.samPromptStack.length > 0)
          ) {
            clearSamPreview()
            clearSamPromptPoints()
            break
          }
          setActiveTool('select')
          break
        }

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
    userSelectedTool,
    setShowShortcutsHelp,
    addToast,
    popLastSamPromptPoint,
    clearSamPromptPoints,
    clearSamPreview,
    commitSamPreview,
    hasMaskOverlaySource,
  ])

  if (images.length === 0) return null // will redirect

  const noImage = currentImageId === null && !loadingImage
  const showLoadingOverlay = !noImage && (loadingImage || !canvasImageSettled)

  return (
    <div className="flex flex-col w-full h-full overflow-hidden bg-gray-900">
      <TopToolbar
        onFitToWindow={() => {
          const el = canvasContainerRef.current
          if (el) fitToWindow(el.clientWidth, el.clientHeight)
        }}
      />

      <div className="flex flex-1 min-h-0 overflow-hidden">
        <LeftPanel currentIndex={currentIndex} />

        <div
          ref={canvasContainerRef}
          className={`canvas-container flex-1 relative overflow-hidden bg-gray-950
                      tool-${activeTool}`}
        >
          {showLoadingOverlay && (
            <div className="fill-parent flex items-center justify-center bg-gray-950/80 z-10">
              <div className="flex flex-col items-center gap-3">
                <span className="spinner-lg" />
                <span className="text-sm text-gray-400">Loading image…</span>
              </div>
            </div>
          )}

          {noImage && (
            <div className="fill-parent flex items-center justify-center">
              <div className="text-center space-y-2">
                <div className="text-4xl opacity-20">🖼</div>
                <p className="text-sm text-gray-600">No image selected</p>
              </div>
            </div>
          )}

          {!noImage && (
            <>
              <ViewportCanvas
                containerRef={canvasContainerRef}
                onCursorMove={(x, y) => setCursorPos({ x, y })}
                onImageSettledChange={setCanvasImageSettled}
              />
              <SmartToolHint />
            </>
          )}
        </div>

        <RightPanel />
      </div>

      <StatusBar cursorX={cursorPos.x} cursorY={cursorPos.y} />
    </div>
  )
}

// Floating hint while Smart tool has a live preview.
function SmartToolHint() {
  const activeTool = useStore((s) => s.activeTool)
  const samPreview = useStore((s) => s.samPreview)
  const samPreviewPending = useStore((s) => s.samPreviewPending)
  const samPromptStack = useStore((s) => s.samPromptStack)
  const currentImageId = useStore((s) => s.currentImageId)

  if (activeTool !== 'smart') return null
  if (currentImageId === null) return null

  const hasClicks = samPromptStack.length > 0
  const hasPreview =
    !!samPreview
    && samPreview.imageId === currentImageId
    && samPreview.points.length >= 3

  if (!hasClicks && !hasPreview) return null

  let message: string
  if (samPreviewPending) {
    message = 'Predicting… add more clicks to refine'
  } else if (hasPreview) {
    message = 'Enter to accept  •  Left-click to extend  •  Right-click to refine  •  Esc to cancel'
  } else {
    message = 'Add more clicks to refine the mask'
  }

  return (
    <div
      className="pointer-events-none absolute left-1/2 bottom-4 -translate-x-1/2 z-20
                 px-3 py-1.5 rounded-md bg-gray-900/90 border border-gray-700
                 text-xs text-gray-200 shadow-lg whitespace-nowrap no-select"
      role="status"
      aria-live="polite"
    >
      {message}
    </div>
  )
}
