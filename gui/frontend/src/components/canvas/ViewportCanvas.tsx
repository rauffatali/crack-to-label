import {
  useRef,
  useEffect,
  useState,
  useCallback,
  type RefObject,
} from 'react'
import {
  Stage,
  Layer,
  Group,
  Image as KonvaImage,
  Rect,
  Line,
  Circle,
} from 'react-konva'
import useImage from 'use-image'
import type { KonvaEventObject } from 'konva/lib/Node'
import type Konva from 'konva'
import { useStore } from '../../store'
import BoxLayer from './BoxLayer'
import PolygonLayer from './PolygonLayer'
import { BoxLabelLayer } from './BoxLayer'
import { PolygonLabelLayer } from './PolygonLayer'
import type { DrawingBox, DrawingPolygon } from '../../types'
import { api } from '../../api/client'
import ModalShell from '../dialogs/ModalShell'
import {
  clampPoint,
  findClosestEdge,
  insertVertexOnEdgeCopy,
  polygonNearestVertex,
  polygonVertexDistance,
} from '../../lib/polygonGeometry'

// ─── Constants ─────────────────────────────────────────────────────────────────

const MIN_BOX_PX    = 10   // minimum committed box dimension in image pixels
const ZOOM_MIN      = 0.1
const ZOOM_MAX      = 20
const CLOSE_PX      = 12   // image-space pixels to snap-close polygon to first vertex
const CLOSE_DBLCLICK_PX = 50   // slightly more forgiving than snap-close for intentional finish
const PAN_THRESHOLD = 3    // screen pixels before a select-drag becomes a pan

function screenPx(px: number, zoom: number): number {
  return px / Math.max(zoom, 0.001)
}

// ─── Background image ──────────────────────────────────────────────────────────

interface BgImageProps {
  id: number
  width: number
  height: number
  cacheKey?: string | number
  onLoadStateChange?: (state: 'loading' | 'loaded' | 'failed') => void
}

function BgImage({ id, width, height, cacheKey, onLoadStateChange }: BgImageProps) {
  const [img, status] = useImage(api.getImageUrl(id, cacheKey), 'anonymous')
  useEffect(() => {
    if (!onLoadStateChange) return
    if (status === 'failed') {
      onLoadStateChange('failed')
      return
    }
    if (img) {
      onLoadStateChange('loaded')
      return
    }
    onLoadStateChange('loading')
  }, [img, status, onLoadStateChange])

  if (status === 'failed') {
    return (
      <Rect
        x={0} y={0}
        width={width || 800} height={height || 600}
        fill="#0d1117" stroke="#ef4444" strokeWidth={2}
        listening={false}
      />
    )
  }
  if (!img) return null
  return (
    <KonvaImage
      image={img} x={0} y={0}
      listening={false} perfectDrawEnabled={false}
    />
  )
}

// ─── Mask overlay ──────────────────────────────────────────────────────────────

function MaskImg({ id, cacheKey, showLabels = false }: { id: number; cacheKey?: string | number; showLabels?: boolean }) {
  const [img] = useImage(api.getMaskUrl(id, cacheKey, showLabels), 'anonymous')
  if (!img) return null
  return (
    <KonvaImage
      image={img} x={0} y={0} opacity={showLabels ? 0.75 : 0.5}
      listening={false} perfectDrawEnabled={false}
    />
  )
}

function BoxImg({ id, cacheKey, showLabels = false }: { id: number; cacheKey?: string | number; showLabels?: boolean }) {
  const [img] = useImage(api.getBoxUrl(id, cacheKey, showLabels), 'anonymous')
  if (!img) return null
  return (
    <KonvaImage
      image={img} x={0} y={0} opacity={showLabels ? 0.9 : 0.85}
      listening={false} perfectDrawEnabled={false}
    />
  )
}

// ─── In-progress box preview ───────────────────────────────────────────────────

function DrawBoxPreview({ d, zoom }: { d: DrawingBox; zoom: number }) {
  const x = Math.min(d.startX, d.endX)
  const y = Math.min(d.startY, d.endY)
  const w = Math.abs(d.endX - d.startX)
  const h = Math.abs(d.endY - d.startY)
  if (w < 0.5 || h < 0.5) return null
  const sw = 1.5 / zoom
  return (
    <Rect
      x={x} y={y} width={w} height={h}
      stroke="#3b82f6" strokeWidth={sw}
      fill="rgba(59,130,246,0.08)"
      dash={[6 / zoom, 4 / zoom]}
      listening={false} perfectDrawEnabled={false}
    />
  )
}

// ─── In-progress polygon preview ───────────────────────────────────────────────

function DrawPolyPreview({ d, zoom }: { d: DrawingPolygon; zoom: number }) {
  const { points, cursorX, cursorY } = d

  const canClose = points.length >= 3
  const first = points[0]
  const nearFirst =
    canClose &&
    !!first &&
    Math.hypot(cursorX - first[0], cursorY - first[1]) <= CLOSE_PX / zoom

  // Pulse first-vertex indicator when hover-close is available.
  const [pulse, setPulse] = useState(0)
  useEffect(() => {
    if (!nearFirst) {
      setPulse(0)
      return
    }
    let raf = 0
    const start = performance.now()
    const tick = (t: number) => {
      const elapsed = (t - start) / 1000
      setPulse((Math.sin(elapsed * Math.PI * 2) + 1) / 2)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [nearFirst])

  if (points.length === 0) return null

  const sw   = 1.5 / zoom
  const vr   = screenPx(4, zoom)
  const cr   = screenPx(10, zoom)
  const flat = points.flatMap(([x, y]) => [x, y])
  const last = points[points.length - 1]

  const firstVertexRadius = nearFirst ? vr * (1.5 + pulse * 0.5) : vr
  const haloRadius = nearFirst ? cr * (1.0 + pulse * 0.25) : cr
  const haloFill = nearFirst
    ? `rgba(16,185,129,${0.2 + pulse * 0.25})`
    : 'rgba(16,185,129,0.15)'

  return (
    <>
      {points.length > 1 && (
        <Line
          points={flat}
          stroke="#3b82f6" strokeWidth={sw}
          lineCap="round" lineJoin="round"
          listening={false} perfectDrawEnabled={false}
        />
      )}

      {!nearFirst && (
        <Line
          points={[last[0], last[1], cursorX, cursorY]}
          stroke="rgba(59,130,246,0.6)" strokeWidth={sw}
          dash={[5 / zoom, 3 / zoom]}
          listening={false} perfectDrawEnabled={false}
        />
      )}

      {nearFirst && points.length > 1 && (
        <Line
          points={[last[0], last[1], first[0], first[1]]}
          stroke="rgba(16,185,129,0.75)" strokeWidth={sw}
          dash={[5 / zoom, 3 / zoom]}
          listening={false} perfectDrawEnabled={false}
        />
      )}

      {points.map(([x, y], i) =>
        i === 0 ? null : (
          <Circle
            key={i} x={x} y={y} radius={vr}
            fill="#3b82f6" stroke="#fff" strokeWidth={1 / zoom}
            listening={false} perfectDrawEnabled={false}
          />
        ),
      )}

      {canClose && (
        <Circle
          x={first[0]} y={first[1]} radius={haloRadius}
          fill={haloFill}
          stroke="#10b981" strokeWidth={(nearFirst ? 2 : 1.5) / zoom}
          dash={nearFirst ? undefined : [4 / zoom, 3 / zoom]}
          listening={false} perfectDrawEnabled={false}
        />
      )}

      <Circle
        x={points[0][0]} y={points[0][1]} radius={firstVertexRadius}
        fill={nearFirst ? '#10b981' : '#3b82f6'}
        stroke="#fff" strokeWidth={(nearFirst ? 1.5 : 1) / zoom}
        listening={false} perfectDrawEnabled={false}
      />
    </>
  )
}

// ─── Props ─────────────────────────────────────────────────────────────────────

interface ViewportCanvasProps {
  containerRef: RefObject<HTMLDivElement>
  onCursorMove: (x: number | null, y: number | null) => void
  onImageSettledChange?: (settled: boolean) => void
}

function cloneDrawingPolygon(poly: DrawingPolygon | null): DrawingPolygon | null {
  if (!poly) return null
  return {
    points: poly.points.map(([x, y]) => [x, y] as [number, number]),
    cursorX: poly.cursorX,
    cursorY: poly.cursorY,
  }
}

// ─── ViewportCanvas ────────────────────────────────────────────────────────────

export default function ViewportCanvas({
  containerRef,
  onCursorMove,
  onImageSettledChange,
}: ViewportCanvasProps) {
  const stageRef = useRef<Konva.Stage>(null)
  const [stageW, setStageW] = useState(800)
  const [stageH, setStageH] = useState(600)
  const [loadedBgKey, setLoadedBgKey] = useState<string | null>(null)
  const [failedBgKey, setFailedBgKey] = useState<string | null>(null)
  const [boxLabelEditor, setBoxLabelEditor] = useState<{ id: string; value: string } | null>(null)
  const boxLabelInputRef = useRef<HTMLInputElement>(null)

  // Drawing state (React state + ref for sync handler access).
  const [drawingBox,     setDrawingBoxState]  = useState<DrawingBox | null>(null)
  const [drawingPolygon, setDrawingPolyState] = useState<DrawingPolygon | null>(null)
  const dbRef = useRef<DrawingBox | null>(null)
  const dpRef = useRef<DrawingPolygon | null>(null)
  const draftPolyUndoRef = useRef<(DrawingPolygon | null)[]>([])
  const draftPolyRedoRef = useRef<(DrawingPolygon | null)[]>([])

  const setDB = useCallback((v: DrawingBox | null) => {
    dbRef.current = v
    setDrawingBoxState(v)
  }, [])

  const setDP = useCallback((v: DrawingPolygon | null) => {
    if (Boolean(v) !== Boolean(dpRef.current)) useStore.setState({ polygonDraft: Boolean(v) })
    dpRef.current = v
    setDrawingPolyState(v)
  }, [])

  useEffect(() => () => { useStore.setState({ polygonDraft: false }) }, [])

  const clearDraftPolygonHistory = useCallback(() => {
    draftPolyUndoRef.current = []
    draftPolyRedoRef.current = []
  }, [])

  const commitDraftPolygonStep = useCallback((next: DrawingPolygon | null) => {
    draftPolyUndoRef.current.push(cloneDrawingPolygon(dpRef.current))
    if (draftPolyUndoRef.current.length > 200) draftPolyUndoRef.current.shift()
    draftPolyRedoRef.current = []
    setDP(next)
  }, [setDP])

  const midPan  = useRef<{ mx: number; my: number; px: number; py: number } | null>(null)
  const selPan  = useRef<{ mx: number; my: number; px: number; py: number } | null>(null)
  const selDrag = useRef(false)

  // Smart tool: debounce timer for preview calls.
  const samPreviewTimer = useRef<number | null>(null)

  const scheduleSamPreview = useCallback(
    (delayMs = 60) => {
      if (samPreviewTimer.current !== null) {
        window.clearTimeout(samPreviewTimer.current)
      }
      samPreviewTimer.current = window.setTimeout(() => {
        samPreviewTimer.current = null
        void useStore.getState().runSamPreview()
      }, delayMs)
    },
    [],
  )

  useEffect(() => {
    return () => {
      if (samPreviewTimer.current !== null) {
        window.clearTimeout(samPreviewTimer.current)
        samPreviewTimer.current = null
      }
    }
  }, [])

  const currentImageId     = useStore(s => s.currentImageId)
  const currentImageDetail = useStore(s => s.currentImageDetail)
  const datasetVersion     = useStore(s => s.datasetVersion)
  const boxes              = useStore(s => s.boxes)
  const polygons           = useStore(s => s.polygons)
  const activeTool         = useStore(s => s.activeTool)
  const persistentTool     = useStore(s => s.persistentTool)
  const showMaskOverlay    = useStore(s => s.showMaskOverlay)
  const showBoxOverlay     = useStore(s => s.showBoxOverlay)
  const zoom               = useStore(s => s.zoom)
  const panX               = useStore(s => s.panX)
  const panY               = useStore(s => s.panY)
  const labels             = useStore(s => s.labels)
  const hasMaskOverlaySource =
    !!currentImageDetail
    && (
      currentImageDetail.has_mask
      || currentImageDetail.has_polygon_source
    )
  const hasBoxOverlaySource =
    !!currentImageDetail
    && currentImageDetail.has_box_source

  const setZoomStore   = useStore(s => s.setZoom)
  const setPan         = useStore(s => s.setPan)
  const addBox         = useStore(s => s.addBox)
  const addPolygon     = useStore(s => s.addPolygon)
  const updateBox      = useStore(s => s.updateBox)
  const updatePolygon  = useStore(s => s.updatePolygon)
  const selectBox      = useStore(s => s.selectBox)
  const selectPolygon  = useStore(s => s.selectPolygon)
  const clearSelection = useStore(s => s.clearSelection)
  const pushHistory    = useStore(s => s.pushHistory)
  const setPolygonVertexFocus = useStore(s => s.setPolygonVertexFocus)
  const splitPolygonAtVertices = useStore(s => s.splitPolygonAtVertices)
  const setPendingPolygonMerge = useStore(s => s.setPendingPolygonMerge)
  const addToast = useStore(s => s.addToast)
  const samPromptStack      = useStore(s => s.samPromptStack)
  const addSamPromptPoint   = useStore(s => s.addSamPromptPoint)
  const samPreview          = useStore(s => s.samPreview)
  const samPreviewPending   = useStore(s => s.samPreviewPending)

  const imgW = currentImageDetail?.width  ?? 0
  const imgH = currentImageDetail?.height ?? 0
  const bgImageKey =
    currentImageId !== null && currentImageDetail && currentImageDetail.id === currentImageId
      ? `bg-${datasetVersion}-${currentImageId}-${currentImageDetail.rel_path}`
      : null
  const imageReady = bgImageKey !== null && loadedBgKey === bgImageKey
  const imageFailed = bgImageKey !== null && failedBgKey === bgImageKey
  const imageSettled = imageReady || imageFailed
  const imageInteractionReady = imageReady && imgW > 0 && imgH > 0

  const onBgLoadStateChange = useCallback(
    (state: 'loading' | 'loaded' | 'failed') => {
      if (!bgImageKey) return

      if (state === 'loaded') {
        setLoadedBgKey(bgImageKey)
        setFailedBgKey(prev => (prev === bgImageKey ? null : prev))
        return
      }

      if (state === 'failed') {
        setFailedBgKey(bgImageKey)
        setLoadedBgKey(prev => (prev === bgImageKey ? null : prev))
        return
      }

      setLoadedBgKey(prev => (prev === bgImageKey ? null : prev))
      setFailedBgKey(prev => (prev === bgImageKey ? null : prev))
    },
    [bgImageKey],
  )

  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const sync = () => {
      setStageW(el.clientWidth)
      setStageH(el.clientHeight)
    }
    sync()
    const ro = new ResizeObserver(sync)
    ro.observe(el)
    return () => ro.disconnect()
  }, [containerRef])

  useEffect(() => {
    if (!bgImageKey) {
      setLoadedBgKey(null)
      setFailedBgKey(null)
    }
  }, [bgImageKey])

  useEffect(() => {
    onImageSettledChange?.(imageSettled)
  }, [imageSettled, onImageSettledChange])

  // Reset drafts on user-selected tool / image change (stable across temp-select).
  const userSelectedTool = persistentTool ?? activeTool
  useEffect(() => {
    setDB(null)
    setDP(null)
    clearDraftPolygonHistory()
    setBoxLabelEditor(null)
  }, [userSelectedTool, currentImageId, setDB, setDP, clearDraftPolygonHistory])

  useEffect(() => {
    if (!boxLabelEditor) return
    const t = window.setTimeout(() => {
      boxLabelInputRef.current?.focus()
      boxLabelInputRef.current?.select()
    }, 0)
    return () => window.clearTimeout(t)
  }, [boxLabelEditor])

  useEffect(() => {
    const onDraftUndo = (ev: Event) => {
      const e = ev as CustomEvent<{ handled: boolean }>
      if (userSelectedTool !== 'polygon') return
      if (draftPolyUndoRef.current.length === 0) return

      const prev = draftPolyUndoRef.current.pop()
      if (prev === undefined) return
      draftPolyRedoRef.current.push(cloneDrawingPolygon(dpRef.current))
      setDP(cloneDrawingPolygon(prev))
      if (e.detail) e.detail.handled = true
    }

    const onDraftRedo = (ev: Event) => {
      const e = ev as CustomEvent<{ handled: boolean }>
      if (userSelectedTool !== 'polygon') return
      if (draftPolyRedoRef.current.length === 0) return

      const next = draftPolyRedoRef.current.pop()
      if (next === undefined) return
      draftPolyUndoRef.current.push(cloneDrawingPolygon(dpRef.current))
      setDP(cloneDrawingPolygon(next))
      if (e.detail) e.detail.handled = true
    }

    window.addEventListener('polygon-draft-undo-request', onDraftUndo)
    window.addEventListener('polygon-draft-redo-request', onDraftRedo)
    return () => {
      window.removeEventListener('polygon-draft-undo-request', onDraftUndo)
      window.removeEventListener('polygon-draft-redo-request', onDraftRedo)
    }
  }, [userSelectedTool, setDP])

  useEffect(() => {
    const onDraftFinish = (ev: Event) => {
      const e = ev as CustomEvent<{ handled: boolean }>
      if (userSelectedTool !== 'polygon') return

      const poly = dpRef.current
      if (!poly || poly.points.length < 3) return

      const label = useStore.getState().defaultDrawLabel ?? ''
      addPolygon({ points: poly.points, label, feedbackDrawn: true })
      pushHistory()
      setDP(null)
      clearDraftPolygonHistory()
      if (e.detail) e.detail.handled = true
    }

    window.addEventListener('polygon-draft-finish-request', onDraftFinish)
    return () => {
      window.removeEventListener('polygon-draft-finish-request', onDraftFinish)
    }
  }, [userSelectedTool, pushHistory, addPolygon, setDP, clearDraftPolygonHistory])

  // Convert stage (screen) coords → image coords.
  const toImg = useCallback(
    (sx: number, sy: number) => ({
      x: (sx - panX) / zoom,
      y: (sy - panY) / zoom,
    }),
    [panX, panY, zoom],
  )

  // Get current pointer position from stage.
  const ptr = useCallback(
    () => stageRef.current?.getPointerPosition() ?? null,
    [],
  )

  // Set CSS cursor on the Konva canvas container.
  const setCursor = useCallback((c: string) => {
    const s = stageRef.current
    if (s) s.container().style.cursor = c
  }, [])

  // Wheel: Ctrl/Meta zoom; Shift pan X; otherwise pan Y.
  const onWheel = useCallback(
    (e: KonvaEventObject<WheelEvent>) => {
      if (!imageInteractionReady) return
      e.evt.preventDefault()
      const p = ptr()
      if (!p) return

      const zoomGesture = e.evt.ctrlKey || e.evt.metaKey

      if (zoomGesture) {
        const factor = e.evt.deltaY < 0 ? 1.12 : 1 / 1.12
        const newZ = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, zoom * factor))
        setZoomStore(newZ, p.x, p.y)
        return
      }

      if (e.evt.shiftKey) {
        setPan(panX - e.evt.deltaY, panY)
        return
      }

      setPan(panX, panY - e.evt.deltaY)
    },
    [imageInteractionReady, zoom, setZoomStore, setPan, panX, panY, ptr],
  )

  const onMouseDown = useCallback(
    (e: KonvaEventObject<MouseEvent>) => {
      if (!imageInteractionReady) return
      const p = ptr()
      if (!p) return

      if (e.evt.button === 1) {
        e.evt.preventDefault()
        midPan.current = { mx: p.x, my: p.y, px: panX, py: panY }
        setCursor('grabbing')
        return
      }

      // SAM points: left=positive, right=negative (image space).
      if (activeTool === 'points' || activeTool === 'smart') {
        if (e.evt.button === 2) {
          e.evt.preventDefault()
          const ip = toImg(p.x, p.y)
          const [cx, cy] = clampPoint(ip.x, ip.y, imgW, imgH)
          addSamPromptPoint(0, cx, cy)
          if (activeTool === 'smart') scheduleSamPreview()
          return
        }
        if (e.evt.button === 0) {
          const ip = toImg(p.x, p.y)
          const [cx, cy] = clampPoint(ip.x, ip.y, imgW, imgH)
          addSamPromptPoint(1, cx, cy)
          if (activeTool === 'smart') scheduleSamPreview()
          return
        }
        return
      }

      if (e.evt.button !== 0) return
      const ip = toImg(p.x, p.y)

      if (activeTool === 'box') {
        // Box tool: plain click starts draw; modifiers are reserved for edit/select.
        if (e.evt.ctrlKey || e.evt.metaKey || e.evt.shiftKey) return
        const [cx, cy] = clampPoint(ip.x, ip.y, imgW, imgH)
        setDB({ startX: cx, startY: cy, endX: cx, endY: cy })
        return
      }

      if (e.target !== stageRef.current) return

      if (activeTool === 'select') {
        selPan.current = { mx: p.x, my: p.y, px: panX, py: panY }
        selDrag.current = false
      }
    },
    [imageInteractionReady, activeTool, panX, panY, toImg, ptr, setDB, setCursor, addSamPromptPoint, scheduleSamPreview],
  )

  const onMouseMove = useCallback(
    (_e: KonvaEventObject<MouseEvent>) => {
      const p = ptr()
      if (!p) return

      if (!imageInteractionReady) {
        onCursorMove(null, null)
        return
      }

      const ip = toImg(p.x, p.y)
      onCursorMove(ip.x, ip.y)

      if (midPan.current) {
        const { mx, my, px, py } = midPan.current
        setPan(px + (p.x - mx), py + (p.y - my))
        return
      }

      if (selPan.current) {
        const { mx, my, px, py } = selPan.current
        const dx = p.x - mx
        const dy = p.y - my
        if (!selDrag.current && Math.hypot(dx, dy) > PAN_THRESHOLD) {
          selDrag.current = true
          setCursor('grabbing')
        }
        if (selDrag.current) setPan(px + dx, py + dy)
        return
      }

      const db = dbRef.current
      if (db) {
        const [cx, cy] = clampPoint(ip.x, ip.y, imgW, imgH)
        setDB({ ...db, endX: cx, endY: cy })
        return
      }

      const dp = dpRef.current
      if (dp) {
        const [cx, cy] = clampPoint(ip.x, ip.y, imgW, imgH)
        setDP({ ...dp, cursorX: cx, cursorY: cy })
        // Show pointer when hover-close is available.
        if (dp.points.length >= 3) {
          const [fx, fy] = dp.points[0]
          const near = Math.hypot(cx - fx, cy - fy) <= CLOSE_PX / zoom
          setCursor(near ? 'pointer' : '')
        }
      }
    },
    [imageInteractionReady, toImg, onCursorMove, setPan, ptr, setDB, setDP, setCursor],
  )

  const onMouseUp = useCallback(
    (e: KonvaEventObject<MouseEvent>) => {
      if (midPan.current) {
        midPan.current = null
        setCursor('')
        return
      }

      if (selPan.current) {
        const wasDrag = selDrag.current
        selPan.current  = null
        selDrag.current = false
        setCursor('')
        if (!wasDrag) clearSelection()
        return
      }

      if (e.evt.button !== 0) return

      const db = dbRef.current
      if (db) {
        const [sx, sy] = clampPoint(db.startX, db.startY, imgW, imgH)
        const [ex, ey] = clampPoint(db.endX, db.endY, imgW, imgH)
        const w = Math.abs(ex - sx)
        const h = Math.abs(ey - sy)
        if (w >= MIN_BOX_PX && h >= MIN_BOX_PX) {
          addBox({
            feedbackDrawn: true,
            x1: Math.min(sx, ex),
            y1: Math.min(sy, ey),
            x2: Math.max(sx, ex),
            y2: Math.max(sy, ey),
            // Pick up the current default from the dropdown. Empty string
            // means "(No label)" and the shape stays raw.
            label: useStore.getState().defaultDrawLabel ?? '',
          })
          pushHistory()
        }
        setDB(null)
      }
    },
    [addBox, clearSelection, imgH, imgW, pushHistory, setDB, setCursor],
  )

  const onClick = useCallback(
    (e: KonvaEventObject<MouseEvent>) => {
      if (!imageInteractionReady) return
      if (e.evt.button !== 0 || activeTool !== 'polygon') return
      // Polygon tool: plain clicks add vertices; modifiers are reserved for edit/select.
      if (e.evt.ctrlKey || e.evt.metaKey || e.evt.shiftKey) return

      const targetName = e.target.getAttr('name') as string | undefined
      if (targetName === 'polygon-vertex' || targetName === 'polygon-midpoint') return

      const p = ptr()
      if (!p) return
      const ip = toImg(p.x, p.y)
      const [cx, cy] = clampPoint(ip.x, ip.y, imgW, imgH)
      const newPt: [number, number] = [cx, cy]

      const poly = dpRef.current

      // Ignore 2nd click of a double-click to avoid duplicate vertices.
      if (e.evt.detail >= 2) return

      // Near the first vertex: single click closes the polygon.
      if (poly && poly.points.length >= 3) {
        const [fx, fy] = poly.points[0]
        if (Math.hypot(ip.x - fx, ip.y - fy) <= CLOSE_PX / zoom) {
          addPolygon({
            feedbackDrawn: true,
            points: poly.points,
            label: useStore.getState().defaultDrawLabel ?? '',
          })
          pushHistory()
          setDP(null)
          clearDraftPolygonHistory()
          return
        }
      }

      if (poly) {
        commitDraftPolygonStep({
          ...poly,
          points: [...poly.points, newPt],
          cursorX: cx,
          cursorY: cy,
        })
      } else {
        commitDraftPolygonStep({ points: [newPt], cursorX: cx, cursorY: cy })
      }
    },
    [
      imageInteractionReady,
      activeTool,
      zoom,
      toImg,
      ptr,
      addPolygon,
      pushHistory,
      setDP,
      clearDraftPolygonHistory,
      commitDraftPolygonStep,
      imgW,
      imgH,
    ],
  )

  const onDblClick = useCallback(
    (e: KonvaEventObject<MouseEvent>) => {
      if (!imageInteractionReady) return
      if (e.evt.button !== 0 || activeTool !== 'polygon') return

      const poly = dpRef.current
      if (!poly || poly.points.length < 3) return

      const p = ptr()
      if (!p) return
      const ip = toImg(p.x, p.y)
      const [cx, cy] = clampPoint(ip.x, ip.y, imgW, imgH)
      const [fx, fy] = poly.points[0]

      // Only close when the user double-clicks near the first vertex.
      if (Math.hypot(cx - fx, cy - fy) > CLOSE_DBLCLICK_PX / zoom) return

      addPolygon({
        feedbackDrawn: true,
        points: poly.points,
        label: useStore.getState().defaultDrawLabel ?? '',
      })
      pushHistory()
      setDP(null)
      clearDraftPolygonHistory()
    },
    [imageInteractionReady, activeTool, zoom, ptr, toImg, addPolygon, pushHistory, setDP, clearDraftPolygonHistory],
  )

  const onContextMenu = useCallback(
    (e: KonvaEventObject<PointerEvent>) => {
      e.evt.preventDefault()
      if (activeTool === 'polygon') {
        setDP(null)
        clearDraftPolygonHistory()
      }
    },
    [activeTool, setDP, clearDraftPolygonHistory],
  )

  const onMouseLeave = useCallback(() => {
    onCursorMove(null, null)
    midPan.current  = null
    selPan.current  = null
    selDrag.current = false
    setCursor('')
  }, [onCursorMove, setCursor])

  const onBoxUpdate = useCallback(
    (id: string, x1: number, y1: number, x2: number, y2: number) =>
      updateBox(id, { x1, y1, x2, y2 }),
    [updateBox],
  )

  const onPolyVertex = useCallback(
    (id: string, vi: number, x: number, y: number) => {
      const poly = useStore.getState().polygons.find(p => p.id === id)
      if (!poly) return
      const [cx, cy] = clampPoint(x, y, imgW, imgH)
      const pts = poly.points.map((pt, i): [number, number] =>
        i === vi ? [cx, cy] : pt,
      )
      updatePolygon(id, { points: pts })
    },
    [updatePolygon, imgW, imgH],
  )

  const onSetPolyPoints = useCallback(
    (id: string, pts: [number, number][]) => {
      updatePolygon(id, { points: pts })
    },
    [updatePolygon],
  )

  const onEditBoxLabel = useCallback(
    (id: string) => {
      const st = useStore.getState()
      const box = st.boxes.find((b) => b.id === id)
      if (!box) return
      setBoxLabelEditor({
        id,
        value: box.label || st.defaultDrawLabel || st.labels[0] || '',
      })
    },
    [],
  )

  const closeBoxLabelEditor = useCallback(() => {
    setBoxLabelEditor(null)
  }, [])

  const commitBoxLabelEditor = useCallback(() => {
    const edit = boxLabelEditor
    if (!edit) return
    const st = useStore.getState()
    const box = st.boxes.find((b) => b.id === edit.id)
    if (!box) {
      setBoxLabelEditor(null)
      return
    }
    const next = edit.value.trim()
    if (next !== box.label) {
      pushHistory()
      updateBox(edit.id, { label: next })
    }
    setBoxLabelEditor(null)
  }, [boxLabelEditor, pushHistory, updateBox])

  const onSplitPolygon = useCallback(
    (id: string, firstVertex: number, secondVertex: number) => {
      const ok = splitPolygonAtVertices(id, firstVertex, secondVertex)
      if (!ok) {
        addToast('Could not split polygon from the selected vertices.', 'warning', 1800)
      }
      return ok
    },
    [splitPolygonAtVertices, addToast],
  )

  const onPendingMergeChange = useCallback(
    (candidate: { sourceId: string; sourceVertexIndex: number; targetId: string; targetVertexIndex: number } | null) => {
      setPendingPolygonMerge(candidate)
      if (candidate) {
        addToast('Merge ready: press M to confirm.', 'info', 1800)
      }
    },
    [setPendingPolygonMerge, addToast],
  )

  const onPolyDblClickImage = useCallback(
    (id: string, ix: number, iy: number) => {
      if (activeTool !== 'select' || imgW <= 0 || imgH <= 0) return
      const poly = useStore.getState().polygons.find((p) => p.id === id)
      if (!poly) return
      const [cx, cy] = clampPoint(ix, iy, imgW, imgH)
      const vertTol = 10
      const edgeTol = 14
      const nv = polygonNearestVertex(poly.points, ix, iy)
      if (polygonVertexDistance(poly.points, nv, ix, iy) <= vertTol) {
        pushHistory()
        const pts = poly.points.map((pt, i) =>
          i === nv ? ([cx, cy] as [number, number]) : pt,
        )
        updatePolygon(id, { points: pts })
        return
      }
      const edge = findClosestEdge(poly.points, ix, iy, edgeTol)
      if (edge) {
        const [ei] = edge
        pushHistory()
        const { points } = insertVertexOnEdgeCopy(poly.points, ei, [cx, cy])
        updatePolygon(id, { points })
      }
    },
    [activeTool, imgW, imgH, pushHistory, updatePolygon],
  )

  const onInsertEdgeMidpoint = useCallback(
    (id: string, edgeIdx: number) => {
      if (activeTool !== 'select' || imgW <= 0 || imgH <= 0) return
      const poly = useStore.getState().polygons.find((p) => p.id === id)
      if (!poly) return
      const a = poly.points[edgeIdx]
      const b = poly.points[(edgeIdx + 1) % poly.points.length]
      const [cx, cy] = clampPoint((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, imgW, imgH)
      pushHistory()
      const { points } = insertVertexOnEdgeCopy(poly.points, edgeIdx, [cx, cy])
      updatePolygon(id, { points })
    },
    [activeTool, imgW, imgH, pushHistory, updatePolygon],
  )

  return (
    <>
      <Stage
        ref={stageRef}
        width={stageW}
        height={stageH}
        onWheel={onWheel}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onClick={onClick}
        onDblClick={onDblClick}
        onContextMenu={onContextMenu}
        onMouseLeave={onMouseLeave}
        style={{ display: 'block' }}
      >
        <Layer>
          <Group x={panX} y={panY} scaleX={zoom} scaleY={zoom}>
          {currentImageId !== null && currentImageDetail && currentImageDetail.id === currentImageId && (
            <BgImage
              key={bgImageKey ?? 'bg-none'}
              id={currentImageId}
              width={imgW}
              height={imgH}
              cacheKey={datasetVersion}
              onLoadStateChange={onBgLoadStateChange}
            />
          )}

          {imageReady && imgW > 0 && imgH > 0 && (
            <Rect
              x={0} y={0} width={imgW} height={imgH}
              stroke="rgba(255,255,255,0.12)"
              strokeWidth={1 / zoom}
              fill="transparent"
              listening={false}
              perfectDrawEnabled={false}
            />
          )}

          {/* Smart tool preview polygon (gated on user-selected tool). */}
          {imageReady
            && userSelectedTool === 'smart'
            && samPreview
            && samPreview.imageId === currentImageId
            && samPreview.points.length >= 3 && (
              <>
                {(samPreview.extras ?? []).map((pts, i) => (
                  <Line
                    key={`sam-preview-extra-${i}-${pts.length}`}
                    points={pts.flatMap(([x, y]) => [x, y])}
                    closed
                    stroke="rgba(16,185,129,0.35)"
                    strokeWidth={1 / zoom}
                    fill="rgba(16,185,129,0.04)"
                    dash={[4 / zoom, 3 / zoom]}
                    listening={false}
                    perfectDrawEnabled={false}
                  />
                ))}
                <Line
                  points={samPreview.points.flatMap(([x, y]) => [x, y])}
                  closed
                  stroke="#10b981"
                  strokeWidth={(samPreviewPending ? 2.5 : 2) / zoom}
                  dash={samPreviewPending ? [6 / zoom, 4 / zoom] : undefined}
                  fill="rgba(16,185,129,0.18)"
                  listening={false}
                  perfectDrawEnabled={false}
                />
              </>
            )}

          {imageReady && samPromptStack.length > 0 &&
            samPromptStack.map((pt, i) => {
              const vr = screenPx(5, zoom)
              return (
                <Circle
                  key={`sam-${i}-${pt.x}-${pt.y}-${pt.sign}`}
                  x={pt.x}
                  y={pt.y}
                  radius={vr}
                  fill={pt.sign === 1 ? '#22c55e' : '#ef4444'}
                  stroke="#fff"
                  strokeWidth={1 / zoom}
                  listening={false}
                  perfectDrawEnabled={false}
                />
              )
            })}

          {imageReady && (
            <>
              {imageReady && currentImageId !== null && hasMaskOverlaySource && showMaskOverlay && (
                <MaskImg
                  key={`mask-${datasetVersion}-${currentImageId}`}
                  id={currentImageId}
                  cacheKey={datasetVersion}
                  showLabels={!showBoxOverlay}
                />
              )}
              {imageReady && currentImageId !== null && hasBoxOverlaySource && showBoxOverlay && (
                <BoxImg
                  key={`box-${datasetVersion}-${currentImageId}`}
                  id={currentImageId}
                  cacheKey={datasetVersion}
                  showLabels
                />
              )}
              <BoxLayer
                boxes={boxes}
                zoom={zoom}
                imageWidth={imgW}
                imageHeight={imgH}
                activeTool={activeTool}
                labels={labels}
                showLabels={false}
                onSelect={selectBox}
                onUpdate={onBoxUpdate}
                onEditLabel={onEditBoxLabel}
                pushHistory={pushHistory}
              />
              <PolygonLayer
                polygons={polygons}
                boxes={boxes}
                zoom={zoom}
                panX={panX}
                panY={panY}
                imageWidth={imgW}
                imageHeight={imgH}
                labels={labels}
                activeTool={activeTool}
                showLabels={false}
                onSelect={selectPolygon}
                pushHistory={pushHistory}
                onUpdateVertex={onPolyVertex}
                onSetPolygonPoints={onSetPolyPoints}
                setPolygonVertexFocus={setPolygonVertexFocus}
                onSplitPolygon={onSplitPolygon}
                onPendingMergeChange={onPendingMergeChange}
                onPolygonDblClickImage={onPolyDblClickImage}
                onInsertEdgeMidpoint={onInsertEdgeMidpoint}
              />
            </>
          )}

            {imageReady && drawingBox     && <DrawBoxPreview  d={drawingBox}     zoom={zoom} />}
            {imageReady && drawingPolygon && <DrawPolyPreview d={drawingPolygon} zoom={zoom} />}
          </Group>
        </Layer>
        {imageReady && (
          <Layer listening={false}>
            <Group x={panX} y={panY} scaleX={zoom} scaleY={zoom}>
              <BoxLabelLayer boxes={boxes} zoom={zoom} labels={labels} />
              <PolygonLabelLayer
                polygons={polygons}
                boxes={boxes}
                zoom={zoom}
                labels={labels}
              />
            </Group>
          </Layer>
        )}
      </Stage>

      {boxLabelEditor && (
        <ModalShell
          title="Edit box label"
          onClose={closeBoxLabelEditor}
          widthClass="max-w-sm"
          footer={
            <>
              <button type="button" className="btn-secondary" onClick={closeBoxLabelEditor}>
                Cancel
              </button>
              <button type="button" className="btn-primary" onClick={commitBoxLabelEditor}>
                Apply
              </button>
            </>
          }
        >
          <label className="label-text block" htmlFor="box-label-input">
            Label
          </label>
          <input
            ref={boxLabelInputRef}
            id="box-label-input"
            type="text"
            className="input mt-1 font-mono text-xs"
            value={boxLabelEditor.value}
            onChange={(e) =>
              setBoxLabelEditor((prev) =>
                prev ? { ...prev, value: e.target.value } : prev,
              )
            }
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault()
                commitBoxLabelEditor()
              } else if (e.key === 'Escape') {
                e.preventDefault()
                closeBoxLabelEditor()
              }
            }}
            spellCheck={false}
            placeholder="Class label"
          />
        </ModalShell>
      )}
    </>
  )
}
