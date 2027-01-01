import React, { useState, useCallback } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { useStore, selectCanUndo, selectCanRedo, selectHasUnsavedChanges } from '../../store'
import SettingsDialog from '../dialogs/SettingsDialog'
import AIModelDialog from '../dialogs/AIModelDialog'
import LabelDialog from '../dialogs/LabelDialog'
import FilterDialog from '../dialogs/FilterDialog'
import { formatShortcutLabel } from '../../lib/platform'
import {
  IcoBack,
  IcoBox,
  IcoCursor,
  IcoFit,
  IcoHelp,
  IcoMap,
  IcoMask,
  IcoMinus,
  IcoPlus,
  IcoPoints,
  IcoPolygon,
  IcoChartBars,
  IcoRedo,
  IcoSettings,
  IcoTag,
  IcoTrash,
  IcoUndo,
  IcoRobot,
  IcoFilter,
  IcoSave,
  IcoWand,
} from '../icons/Icons'

// ─── Separator ────────────────────────────────────────────────────────────────

function Sep() {
  return <span className="toolbar-sep" aria-hidden="true" />
}

// ─── Tool button ─────────────────────────────────────────────────────────────

interface ToolBtnProps {
  label: string
  shortcut?: string
  active?: boolean
  disabled?: boolean
  onClick: (e: React.MouseEvent<HTMLButtonElement>) => void
  children: React.ReactNode
  variant?: 'normal' | 'danger'
}

function ToolBtn({
  label,
  shortcut,
  active = false,
  disabled = false,
  onClick,
  children,
  variant = 'normal',
}: ToolBtnProps) {
  const cls =
    variant === 'danger'
      ? `toolbar-btn text-red-400 hover:text-red-300 hover:bg-red-900/30
         ${disabled ? 'opacity-40 cursor-not-allowed' : ''}`
      : `toolbar-btn ${active ? 'active' : ''}
         ${disabled ? 'opacity-40 cursor-not-allowed' : ''}`

  return (
    <button
      className={cls}
      onClick={onClick}
      disabled={disabled}
      aria-pressed={active}
      aria-label={label}
      title={shortcut ? `${label}  [${formatShortcutLabel(shortcut)}]` : label}
      type="button"
    >
      {children}
    </button>
  )
}

// ─── Zoom display ─────────────────────────────────────────────────────────────

function ZoomDisplay() {
  const zoom = useStore((s) => s.zoom)
  return (
    <span className="text-xs text-gray-400 w-12 text-center tabular-nums select-none">
      {Math.round(zoom * 100)}%
    </span>
  )
}

// ─── Props ────────────────────────────────────────────────────────────────────

interface TopToolbarProps {
  onFitToWindow: () => void
  predictPanel?: React.ReactNode
}

// ─── TopToolbar ───────────────────────────────────────────────────────────────

export default function TopToolbar({ onFitToWindow, predictPanel }: TopToolbarProps) {
  const navigate = useNavigate()
  const aiPredictSepRef = React.useRef<HTMLSpanElement | null>(null)

  // Store state
  const activeTool         = useStore((s) => s.activeTool)
  const showMaskOverlay    = useStore((s) => s.showMaskOverlay)
  const showBoxOverlay     = useStore((s) => s.showBoxOverlay)
  const hasMask            = useStore((s) => s.currentImageDetail?.has_mask ?? false)
  const hasBoxSource       = useStore((s) => s.currentImageDetail?.has_box_source ?? false)
  const hasPolygonMask     = useStore((s) => s.currentImageDetail?.has_polygon_source ?? false)
  const canUndo            = useStore(selectCanUndo)
  const canRedo            = useStore(selectCanRedo)
  const zoom               = useStore((s) => s.zoom)
  const currentImageId     = useStore((s) => s.currentImageId)
  const hasUnsavedChanges  = useStore(selectHasUnsavedChanges)
  const aiStatus           = useStore((s) => s.aiStatus)
  const supportsPointPrompt =
    aiStatus?.supports_point_prompt ?? aiStatus?.supports_prompt ?? false
  const supportsInteractivePrompt =
    aiStatus?.supports_interactive_prompt ?? aiStatus?.supports_prompt ?? false
  const supportsSmartPrompt = supportsInteractivePrompt || supportsPointPrompt
  const hasMaskOverlaySource = hasMask || hasPolygonMask
  const hasBoxOverlaySource = hasBoxSource

  // Store actions
  const setActiveTool      = useStore((s) => s.setActiveTool)
  const toggleMaskOverlay  = useStore((s) => s.toggleMaskOverlay)
  const toggleBoxOverlay   = useStore((s) => s.toggleBoxOverlay)
  const undo               = useStore((s) => s.undo)
  const redo               = useStore((s) => s.redo)
  const setZoom            = useStore((s) => s.setZoom)
  const deleteSelected     = useStore((s) => s.deleteSelected)
  const saveCurrentAnnotations = useStore((s) => s.saveCurrentAnnotations)
  const setShowShortcutsHelp   = useStore((s) => s.setShowShortcutsHelp)
  const addToast           = useStore((s) => s.addToast)

  // Dialog open state
  const [showSettings,  setShowSettings]  = useState(false)
  const location = useLocation()
  const [initialModel, setInitialModel] = useState<string | undefined>(() => {
    const ref = location.state?.annotationModel
    return typeof ref === 'string' && /^[a-f0-9]{64}:[a-f0-9]{64}$/.test(ref) ? ref : undefined
  })
  const [showAIModel, setShowAIModel] = useState(Boolean(initialModel))
  React.useEffect(() => {
    if (initialModel) navigate('/annotate', { replace: true, state: null })
  }, [initialModel, navigate])
  const [showLabelDlg,  setShowLabelDlg]  = useState(false)
  const [showFilterDlg, setShowFilterDlg] = useState(false)
  const [dlgAnchor, setDlgAnchor] = useState<{ left: number; top: number; width: number; height: number } | null>(null)

  // ── Handlers ──

  const handleSave = useCallback(async () => {
    const saved = await saveCurrentAnnotations()
    if (saved) {
      addToast('Annotations saved', 'success', 1500)
    }
  }, [saveCurrentAnnotations, addToast])

  const handleBackToSetup = useCallback(async () => {
    if (hasUnsavedChanges) {
      await saveCurrentAnnotations()
    }
    navigate('/setup')
  }, [hasUnsavedChanges, saveCurrentAnnotations, navigate])

  const handleZoomIn  = useCallback(() => setZoom(zoom * 1.25), [zoom, setZoom])
  const handleZoomOut = useCallback(() => setZoom(zoom / 1.25), [zoom, setZoom])

  // ── Render ──

  return (
    <>
      <div
        className="flex items-center gap-0.5 px-2 bg-gray-800 border-b border-gray-700
                   shadow-toolbar flex-shrink-0 no-select overflow-x-auto"
        style={{ height: 44, minHeight: 44 }}
        role="toolbar"
        aria-label="Top menu"
      >
        <ToolBtn label="Back to Setup" onClick={() => handleBackToSetup()}>
          <IcoBack />
          <span className="hidden sm:inline">Setup</span>
        </ToolBtn>

        <ToolBtn label="Collector" onClick={() => navigate('/collector')}>
          <IcoMap />
          <span className="hidden sm:inline">Collector</span>
        </ToolBtn>

        <ToolBtn label="Analytics" onClick={() => navigate('/analytics')}>
          <IcoChartBars />
          <span className="hidden sm:inline">Analytics</span>
        </ToolBtn>

        <ToolBtn label="Trainer" onClick={() => navigate('/trainer')}>
          <IcoRobot />
          <span className="hidden sm:inline">Trainer</span>
        </ToolBtn>
        <ToolBtn label="Human Loop" onClick={async () => {
          if (!hasUnsavedChanges || await saveCurrentAnnotations()) navigate('/human-loop')
        }}>
          <IcoChartBars />
          <span className="hidden sm:inline">Human Loop</span>
        </ToolBtn>

        <span className="flex-1" />

        <span className="ml-1 mr-1 text-sm font-semibold text-gray-200 select-none">
          Crack&nbsp;to&nbsp;Label
        </span>

        <Sep />

        <ToolBtn label="Keyboard shortcuts" shortcut="?" onClick={() => setShowShortcutsHelp(true)}>
          <IcoHelp />
        </ToolBtn>
      </div>

      <div
        className="flex items-center gap-0.5 px-2 bg-gray-800 border-b border-gray-700
                   shadow-toolbar flex-shrink-0 no-select overflow-x-auto"
        style={{ height: 'var(--toolbar-h, 48px)', minHeight: 'var(--toolbar-h, 48px)' }}
        role="toolbar"
        aria-label="Tools menu"
      >

        <ToolBtn
          label="Select tool"
          shortcut="V / Esc"
          active={activeTool === 'select'}
          onClick={() => setActiveTool('select')}
        >
          <IcoCursor />
          <span className="hidden sm:inline">Select</span>
        </ToolBtn>

        <ToolBtn
          label="Box draw tool"
          shortcut="B"
          active={activeTool === 'box'}
          disabled={currentImageId === null}
          onClick={() => setActiveTool('box')}
        >
          <IcoBox />
          <span className="hidden sm:inline">Box</span>
        </ToolBtn>

        <ToolBtn
          label="Polygon draw tool"
          shortcut="P"
          active={activeTool === 'polygon'}
          disabled={currentImageId === null}
          onClick={() => setActiveTool('polygon')}
        >
          <IcoPolygon />
          <span className="hidden sm:inline">Polygon</span>
        </ToolBtn>

        <ToolBtn
          label="Points tool — manual prompt points (left = positive, right = negative). Run AI Predict from the right panel to apply them."
          shortcut="I"
          active={activeTool === 'points'}
          disabled={currentImageId === null || !aiStatus?.loaded || !supportsPointPrompt}
          onClick={() => setActiveTool('points')}
        >
          <IcoPoints />
          <span className="hidden sm:inline">Points</span>
        </ToolBtn>

        <ToolBtn
          label="Smart tool — click to segment automatically. Add left-clicks to extend, right-clicks to refine, then press Enter to accept."
          shortcut="Shift+I"
          active={activeTool === 'smart'}
          disabled={
            currentImageId === null
            || !aiStatus?.loaded
            || !supportsSmartPrompt
          }
          onClick={() => setActiveTool('smart')}
        >
          <IcoWand />
          <span className="hidden sm:inline">Smart</span>
        </ToolBtn>

        <Sep />

        <ToolBtn label="Zoom out" shortcut="Ctrl+–" onClick={() => handleZoomOut()} disabled={zoom <= 0.1}>
          <IcoMinus />
        </ToolBtn>

        <ZoomDisplay />

        <ToolBtn label="Zoom in" shortcut="Ctrl++" onClick={() => handleZoomIn()} disabled={zoom >= 20}>
          <IcoPlus />
        </ToolBtn>

        <ToolBtn label="Fit to window" shortcut="Ctrl+0" onClick={onFitToWindow} disabled={currentImageId === null}>
          <IcoFit />
          <span className="hidden sm:inline">Fit</span>
        </ToolBtn>

        <Sep />

        <ToolBtn
          label="Toggle mask overlay"
          shortcut="Ctrl+M"
          active={showMaskOverlay && hasMaskOverlaySource}
          disabled={currentImageId === null || !hasMaskOverlaySource}
          onClick={() => toggleMaskOverlay()}
        >
          <IcoMask />
          <span className="hidden sm:inline">Mask</span>
        </ToolBtn>

        <ToolBtn
          label="Toggle box overlay"
          active={showBoxOverlay && hasBoxOverlaySource}
          disabled={currentImageId === null || !hasBoxOverlaySource}
          onClick={() => toggleBoxOverlay()}
        >
          <IcoBox />
          <span className="hidden sm:inline">Box</span>
        </ToolBtn>

        <Sep />

        <ToolBtn
          label="Undo"
          shortcut="Ctrl+Z"
          disabled={!canUndo}
          onClick={() => undo()}
        >
          <IcoUndo />
          <span className="hidden sm:inline">Undo</span>
        </ToolBtn>

        <ToolBtn
          label="Redo"
          shortcut="Ctrl+Y"
          disabled={!canRedo}
          onClick={() => redo()}
        >
          <IcoRedo />
          <span className="hidden sm:inline">Redo</span>
        </ToolBtn>

        <ToolBtn
          label="Delete selected"
          shortcut="Del"
          onClick={() => deleteSelected()}
          variant="danger"
          disabled={currentImageId === null}
        >
          <IcoTrash />
          <span className="hidden sm:inline">Delete</span>
        </ToolBtn>

        <ToolBtn
          label="Save annotations"
          shortcut="S"
          disabled={currentImageId === null}
          onClick={() => { void handleSave() }}
        >
          <IcoSave />
          <span className="hidden sm:inline">Save</span>
        </ToolBtn>

        <Sep />

        <ToolBtn label="Manage labels" onClick={() => setShowLabelDlg(true)} disabled={currentImageId === null}>
          <IcoTag />
          <span className="hidden sm:inline">Labels</span>
        </ToolBtn>

        <ToolBtn label="Filter images" onClick={() => setShowFilterDlg(true)} disabled={currentImageId === null}>
          <IcoFilter />
          <span className="hidden sm:inline">Filter</span>
        </ToolBtn>

        <ToolBtn
          label="Settings"
          onClick={(e: React.MouseEvent<HTMLButtonElement>) => {
            const r = (e.currentTarget as HTMLElement).getBoundingClientRect()
            setDlgAnchor({ left: r.left, top: r.top, width: r.width, height: r.height })
            setShowSettings(true)
          }}
        >
          <IcoSettings />
          <span className="hidden sm:inline">Settings</span>
        </ToolBtn>

        <ToolBtn
          label="AI Model configuration"
          onClick={(e: React.MouseEvent<HTMLButtonElement>) => {
            const r = (e.currentTarget as HTMLElement).getBoundingClientRect()
            setDlgAnchor({ left: r.left, top: r.top, width: r.width, height: r.height })
            setShowAIModel(true)
          }}
        >
          <IcoRobot />
          <span className="hidden sm:inline">AI&nbsp;Model</span>
          {aiStatus?.loaded_model?.display_name && <span className="hidden max-w-32 truncate text-blue-200 lg:inline"
            title={aiStatus.loaded_model.display_name}>{aiStatus.loaded_model.preview ? 'Preview · ' : ''}{aiStatus.loaded_model.display_name}</span>}
        </ToolBtn>

        {predictPanel && (
          <>
            <span ref={aiPredictSepRef} className="toolbar-sep" aria-hidden="true" />
            {predictPanel}
          </>
        )}

        <span className="flex-1" />
      </div>

      {showSettings && (
        <SettingsDialog
          onClose={() => setShowSettings(false)}
          anchorRect={dlgAnchor}
          anchorAlign="right"
        />
      )}

      {showAIModel && (
        <AIModelDialog initialModel={initialModel} onClose={() => { setInitialModel(undefined); setShowAIModel(false) }} />
      )}

      {showLabelDlg && (
        <LabelDialog onClose={() => setShowLabelDlg(false)} />
      )}

      {showFilterDlg && (
        <FilterDialog onClose={() => setShowFilterDlg(false)} />
      )}
    </>
  )
}
