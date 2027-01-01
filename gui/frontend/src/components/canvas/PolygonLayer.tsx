import React, { useCallback, useEffect, useRef } from 'react'
import { Group, Line, Circle, Text, Rect } from 'react-konva'
import type { KonvaEventObject } from 'konva/lib/Node'
import type { BoxAnnotation, PolygonAnnotation, Tool, PolygonMergeCandidate } from '../../types'
import { clampPoint, translatePolygonPoints } from '../../lib/polygonGeometry'
import { labelToFill, labelToStroke } from '../../lib/labelColors'
import { isPrimaryModifierActive } from '../../lib/platform'
import { useStore } from '../../store'

// ─── Colour helpers ───────────────────────────────────────────────────────────

function centroid(points: [number, number][]): { x: number; y: number } {
  if (points.length === 0) return { x: 0, y: 0 }
  let sx = 0
  let sy = 0
  for (const [px, py] of points) {
    sx += px
    sy += py
  }
  return { x: sx / points.length, y: sy / points.length }
}

function flattenPoints(points: [number, number][]): number[] {
  return points.flatMap(([x, y]) => [x, y])
}

function reviewBadgeColor(polygon: PolygonAnnotation): string | null {
  if (polygon.needs_review) return '#ef4444'
  const confidence = String(polygon.confidence ?? 'unknown').trim().toLowerCase()
  if (confidence === 'low') return '#ef4444'
  if (confidence === 'medium') return '#eab308'
  return null
}

const VERTEX_RADIUS_PX = 7
const VERTEX_HIT_RADIUS_PX = 14
const MIDPOINT_RADIUS_PX = 5
const MIDPOINT_HIT_RADIUS_PX = 11
const MERGE_SNAP_RADIUS_PX = 16

function screenPx(px: number, zoom: number): number {
  return px / Math.max(zoom, 0.001)
}

function hitStrokeForRadius(hitRadiusPx: number, visualRadiusPx: number, zoom: number): number {
  return screenPx(Math.max(0, (hitRadiusPx - visualRadiusPx) * 2), zoom)
}

interface PolygonLayerProps {
  polygons: PolygonAnnotation[]
  boxes: BoxAnnotation[]
  zoom: number
  panX: number
  panY: number
  imageWidth: number
  imageHeight: number
  labels: string[]
  activeTool: Tool
  showLabels?: boolean
  onSelect: (id: string, additive: boolean) => void
  pushHistory: () => void
  onUpdateVertex: (id: string, vertexIndex: number, x: number, y: number) => void
  onSetPolygonPoints: (id: string, points: [number, number][]) => void
  setPolygonVertexFocus: (focus: { id: string; vi: number } | null) => void
  onSplitPolygon: (id: string, firstVertex: number, secondVertex: number) => boolean
  onPendingMergeChange: (candidate: PolygonMergeCandidate | null) => void
  onPolygonDblClickImage: (id: string, ix: number, iy: number) => void
  onInsertEdgeMidpoint: (id: string, edgeIdx: number) => void
}

interface SinglePolygonProps {
  polygon: PolygonAnnotation
  boxes: BoxAnnotation[]
  zoom: number
  panX: number
  panY: number
  imageWidth: number
  imageHeight: number
  strokeColor: string
  fillColor: string
  showLabel: boolean
  activeTool: Tool
  onSelect: (id: string, additive: boolean) => void
  pushHistory: () => void
  onUpdateVertex: (id: string, vertexIndex: number, x: number, y: number) => void
  onSetPolygonPoints: (id: string, points: [number, number][]) => void
  setPolygonVertexFocus: (focus: { id: string; vi: number } | null) => void
  onSplitPolygon: (id: string, firstVertex: number, secondVertex: number) => boolean
  onPendingMergeChange: (candidate: PolygonMergeCandidate | null) => void
  onPolygonDblClickImage: (id: string, ix: number, iy: number) => void
  onInsertEdgeMidpoint: (id: string, edgeIdx: number) => void
}

const SinglePolygon = React.memo(function SinglePolygon({
  polygon,
  boxes,
  zoom,
  panX,
  panY,
  imageWidth,
  imageHeight,
  strokeColor,
  fillColor,
  showLabel,
  activeTool,
  onSelect,
  pushHistory,
  onUpdateVertex,
  onSetPolygonPoints,
  setPolygonVertexFocus,
  onSplitPolygon,
  onPendingMergeChange,
  onPolygonDblClickImage,
  onInsertEdgeMidpoint,
}: SinglePolygonProps) {
  const { id, points, label, score, selected } = polygon

  const pointsRef = useRef(points)
  useEffect(() => {
    pointsRef.current = points
  }, [points])

  const vertexDragRef = useRef<{
    mouseX: number
    mouseY: number
    vi: number
    origX: number
    origY: number
  } | null>(null)

  const bodyDragRef = useRef<{
    mouseX: number
    mouseY: number
    orig: [number, number][]
  } | null>(null)
  const pendingMergeRef = useRef<PolygonMergeCandidate | null>(null)

  const strokeWidth = (selected ? 2 : 1.5) / zoom
  const flatPts = flattenPoints(points)
  const center = centroid(points)
  const maxX = points.length ? Math.max(...points.map((p) => p[0])) : 0
  const minY = points.length ? Math.min(...points.map((p) => p[1])) : 0
  const badgeColor = reviewBadgeColor(polygon)
  const badgeRadius = Math.max(6, 8 / zoom)
  const badgeX = maxX - badgeRadius - 1 / zoom
  const badgeY = minY + badgeRadius + 1 / zoom

  const labelText =
    score !== undefined ? `${label} ${Math.round(score * 100)}%` : label

  const fontSize = Math.max(10, Math.min(14, 12 / zoom))
  const padH = 4 / zoom
  const padV = 2 / zoom
  const textW = labelText.length * fontSize * 0.6 + padH * 2
  const textH = fontSize + padV * 2
  const polygonLabelVisible = (() => {
    if (labelText.length === 0 || points.length < 2) return false
    if (boxes.length === 0) return true

    const px1 = Math.min(...points.map((p) => p[0]))
    const py1 = Math.min(...points.map((p) => p[1]))
    const px2 = Math.max(...points.map((p) => p[0]))
    const py2 = Math.max(...points.map((p) => p[1]))
    const polyArea = Math.max(0, px2 - px1) * Math.max(0, py2 - py1)
    if (polyArea <= 0) return true

    for (const box of boxes) {
      if (
        box.instance_id !== undefined
        && polygon.instance_id !== undefined
        && box.instance_id === polygon.instance_id
      ) {
        return false
      }

      const bx1 = Math.min(box.x1, box.x2)
      const by1 = Math.min(box.y1, box.y2)
      const bx2 = Math.max(box.x1, box.x2)
      const by2 = Math.max(box.y1, box.y2)
      const ix1 = Math.max(px1, bx1)
      const iy1 = Math.max(py1, by1)
      const ix2 = Math.min(px2, bx2)
      const iy2 = Math.min(py2, by2)
      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1)
      if (inter <= 0) continue
      const boxArea = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1)
      const union = polyArea + boxArea - inter
      if (union > 0 && inter / union >= 0.85) return false
    }

    return true
  })()

  const toImage = useCallback(
    (sx: number, sy: number) => ({
      x: (sx - panX) / zoom,
      y: (sy - panY) / zoom,
    }),
    [panX, panY, zoom],
  )

  // Editing affordances surface when selected in Select (or temp-select via Ctrl/Meta).
  const editModeActive = selected && activeTool === 'select'

  const onVertexMouseDown = useCallback(
    (vi: number, e: KonvaEventObject<MouseEvent>) => {
      if (e.evt.button !== 0) return

      if (editModeActive && e.evt.shiftKey) {
        e.cancelBubble = true
        onPendingMergeChange(null)
        pendingMergeRef.current = null

        const focused = useStore.getState().polygonVertexFocus
        if (focused && focused.id === id && focused.vi !== vi) {
          const didSplit = onSplitPolygon(id, focused.vi, vi)
          if (didSplit) {
            setPolygonVertexFocus(null)
            return
          }
        }

        onSelect(id, false)
        setPolygonVertexFocus({ id, vi })
        return
      }

      if (!editModeActive) return
      e.cancelBubble = true
      const stage = e.target.getStage()
      if (!stage) return
      const pos = stage.getPointerPosition()
      if (!pos) return
      const [px, py] = pointsRef.current[vi]
      setPolygonVertexFocus({ id, vi })
      onPendingMergeChange(null)
      pendingMergeRef.current = null
      pushHistory()
      vertexDragRef.current = {
        mouseX: pos.x,
        mouseY: pos.y,
        vi,
        origX: px,
        origY: py,
      }

      const onMove = () => {
        if (!vertexDragRef.current) return
        const p = stage.getPointerPosition()
        if (!p) return
        const d = vertexDragRef.current
        const dx = (p.x - d.mouseX) / zoom
        const dy = (p.y - d.mouseY) / zoom
        let [nx, ny] = clampPoint(d.origX + dx, d.origY + dy, imageWidth, imageHeight)

        const snapRadius = screenPx(MERGE_SNAP_RADIUS_PX, zoom)
        let bestTarget: { targetId: string; targetVertexIndex: number; x: number; y: number; dist: number } | null = null
        const allPolygons = useStore.getState().polygons
        for (const poly of allPolygons) {
          for (let i = 0; i < poly.points.length; i++) {
            if (poly.id === id && i === d.vi) continue
            const [vx, vy] = poly.points[i]
            const dist = Math.hypot(nx - vx, ny - vy)
            if (dist > snapRadius) continue
            if (!bestTarget || dist < bestTarget.dist) {
              bestTarget = { targetId: poly.id, targetVertexIndex: i, x: vx, y: vy, dist }
            }
          }
        }

        if (bestTarget) {
          nx = bestTarget.x
          ny = bestTarget.y
          pendingMergeRef.current = {
            sourceId: id,
            sourceVertexIndex: d.vi,
            targetId: bestTarget.targetId,
            targetVertexIndex: bestTarget.targetVertexIndex,
          }
        } else {
          pendingMergeRef.current = null
        }

        onUpdateVertex(id, d.vi, nx, ny)
      }

      const onUp = () => {
        onPendingMergeChange(pendingMergeRef.current)
        pendingMergeRef.current = null
        vertexDragRef.current = null
        stage.off('mousemove', onMove)
        stage.off('mouseup', onUp)
      }

      stage.on('mousemove', onMove)
      stage.on('mouseup', onUp)
    },
    [
      editModeActive,
      id,
      zoom,
      imageWidth,
      imageHeight,
      onUpdateVertex,
      pushHistory,
      onSplitPolygon,
      onPendingMergeChange,
      setPolygonVertexFocus,
      onSelect,
    ],
  )

  const onLineMouseDown = useCallback(
    (e: KonvaEventObject<MouseEvent>) => {
      if (e.evt.button !== 0) return
      const additive = isPrimaryModifierActive(e.evt) || e.evt.shiftKey

      // Editing only runs in Select (temp-select via the primary modifier).
      if (activeTool !== 'select') return

      e.cancelBubble = true
      onPendingMergeChange(null)
      pendingMergeRef.current = null
      onSelect(id, additive)

      const stage = e.target.getStage()
      if (!stage) return
      const pos = stage.getPointerPosition()
      if (!pos) return

      pushHistory()
      const orig = pointsRef.current.map((p) => [...p] as [number, number])
      bodyDragRef.current = {
        mouseX: pos.x,
        mouseY: pos.y,
        orig,
      }

      const onMove = () => {
        if (!bodyDragRef.current) return
        const p = stage.getPointerPosition()
        if (!p) return
        const d = bodyDragRef.current
        const dx = (p.x - d.mouseX) / zoom
        const dy = (p.y - d.mouseY) / zoom
        const translated = translatePolygonPoints(d.orig, dx, dy, imageWidth, imageHeight)
        onSetPolygonPoints(id, translated)
      }

      const onUp = () => {
        bodyDragRef.current = null
        stage.off('mousemove', onMove)
        stage.off('mouseup', onUp)
      }

      stage.on('mousemove', onMove)
      stage.on('mouseup', onUp)
    },
    [id, activeTool, zoom, imageWidth, imageHeight, onSelect, onSetPolygonPoints, pushHistory, onPendingMergeChange],
  )

  const onLineDblClick = useCallback(
    (e: KonvaEventObject<MouseEvent>) => {
      e.cancelBubble = true
      if (!editModeActive) return
      const stage = e.target.getStage()
      const pos = stage?.getPointerPosition()
      if (!pos) return
      const { x, y } = toImage(pos.x, pos.y)
      onPolygonDblClickImage(id, x, y)
    },
    [editModeActive, id, toImage, onPolygonDblClickImage],
  )

  const onMidpointDblClick = useCallback(
    (edgeIdx: number, e: KonvaEventObject<MouseEvent>) => {
      e.cancelBubble = true
      if (!editModeActive) return
      onInsertEdgeMidpoint(id, edgeIdx)
    },
    [editModeActive, id, onInsertEdgeMidpoint],
  )

  const vertexRadius = screenPx(VERTEX_RADIUS_PX, zoom)
  const vertexHitStrokeWidth = hitStrokeForRadius(VERTEX_HIT_RADIUS_PX, VERTEX_RADIUS_PX, zoom)
  const midpointRadius = screenPx(MIDPOINT_RADIUS_PX, zoom)
  const midpointHitStrokeWidth = hitStrokeForRadius(MIDPOINT_HIT_RADIUS_PX, MIDPOINT_RADIUS_PX, zoom)
  const hitExpand = 8 / zoom
  const editVertices = editModeActive

  return (
    <Group>
      <Line
        name="polygon-body"
        points={flatPts}
        closed
        fill={fillColor}
        stroke={strokeColor}
        strokeWidth={strokeWidth}
        hitStrokeWidth={hitExpand}
        onMouseDown={onLineMouseDown}
        onDblClick={onLineDblClick}
        onMouseEnter={(ev) => {
          const stage = ev.target.getStage()
          if (!stage) return
          if (activeTool !== 'select') {
            stage.container().style.cursor = ''
            return
          }
          stage.container().style.cursor = selected ? 'move' : 'pointer'
        }}
        onMouseLeave={(ev) => {
          const stage = ev.target.getStage()
          if (stage) stage.container().style.cursor = ''
        }}
        perfectDrawEnabled={false}
        shadowForStrokeEnabled={false}
        lineCap="round"
        lineJoin="round"
      />

      {selected && (
        <Line
          points={flatPts}
          closed
          fill="transparent"
          stroke="rgba(59,130,246,0.5)"
          strokeWidth={strokeWidth * 0.7}
          dash={[5 / zoom, 4 / zoom]}
          listening={false}
          perfectDrawEnabled={false}
        />
      )}

      {showLabel && polygonLabelVisible && (
        <Group
          x={center.x - textW / 2}
          y={center.y - textH / 2}
          listening={false}
        >
          <Rect
            x={0}
            y={0}
            width={textW}
            height={textH}
            fill={strokeColor}
            opacity={0.85}
            cornerRadius={2 / zoom}
            perfectDrawEnabled={false}
          />
          <Text
            x={padH}
            y={padV}
            text={labelText}
            fontSize={fontSize}
            fill="#ffffff"
            fontFamily="ui-sans-serif, system-ui, sans-serif"
            fontStyle="600"
            perfectDrawEnabled={false}
          />
        </Group>
      )}

      {editVertices &&
        points.map(([vx, vy], vi) => (
          <Circle
            key={vi}
            name="polygon-vertex"
            x={vx}
            y={vy}
            radius={vertexRadius}
            fill="#ffffff"
            stroke="#3b82f6"
            strokeWidth={1.5 / zoom}
            hitStrokeWidth={vertexHitStrokeWidth}
            onMouseDown={(ev) => onVertexMouseDown(vi, ev)}
            onDblClick={(ev) => {
              ev.cancelBubble = true
            }}
            onMouseEnter={(ev) => {
              ev.cancelBubble = true
              const stage = ev.target.getStage()
              if (stage) stage.container().style.cursor = 'crosshair'
            }}
            onMouseLeave={(ev) => {
              const stage = ev.target.getStage()
              if (stage) stage.container().style.cursor = ''
            }}
            perfectDrawEnabled={false}
            shadowForStrokeEnabled={false}
          />
        ))}

      {editVertices &&
        points.map(([vx, vy], vi) => {
          const next = points[(vi + 1) % points.length]
          const mx = (vx + next[0]) / 2
          const my = (vy + next[1]) / 2
          return (
            <Circle
              key={`mid-${vi}`}
              name="polygon-midpoint"
              x={mx}
              y={my}
              radius={midpointRadius}
              fill="rgba(59,130,246,0.5)"
              stroke="rgba(255,255,255,0.3)"
              strokeWidth={0.8 / zoom}
              hitStrokeWidth={midpointHitStrokeWidth}
              onDblClick={(ev) => onMidpointDblClick(vi, ev)}
              onMouseEnter={(ev) => {
                ev.cancelBubble = true
                const stage = ev.target.getStage()
                if (stage) stage.container().style.cursor = 'cell'
              }}
              onMouseLeave={(ev) => {
                const stage = ev.target.getStage()
                if (stage) stage.container().style.cursor = ''
              }}
              perfectDrawEnabled={false}
            />
          )
        })}

      {badgeColor && (
        <Group listening={false}>
          <Circle
            x={badgeX}
            y={badgeY}
            radius={badgeRadius}
            fill={badgeColor}
            stroke="rgba(255,255,255,0.9)"
            strokeWidth={1 / zoom}
            perfectDrawEnabled={false}
          />
          <Text
            x={badgeX - badgeRadius * 0.25}
            y={badgeY - badgeRadius * 0.55}
            text="!"
            fill="#ffffff"
            fontSize={Math.max(9, 11 / zoom)}
            fontStyle="700"
            fontFamily="ui-sans-serif, system-ui, sans-serif"
            listening={false}
            perfectDrawEnabled={false}
          />
        </Group>
      )}
    </Group>
  )
})

function PolygonLayer({
  polygons,
  boxes,
  zoom,
  panX,
  panY,
  imageWidth,
  imageHeight,
  labels,
  activeTool,
  showLabels = true,
  onSelect,
  pushHistory,
  onUpdateVertex,
  onSetPolygonPoints,
  setPolygonVertexFocus,
  onSplitPolygon,
  onPendingMergeChange,
  onPolygonDblClickImage,
  onInsertEdgeMidpoint,
}: PolygonLayerProps) {
  return (
    <>
      {polygons.map((polygon) => (
        <SinglePolygon
          key={polygon.id}
          polygon={polygon}
          boxes={boxes}
          zoom={zoom}
          panX={panX}
          panY={panY}
          imageWidth={imageWidth}
          imageHeight={imageHeight}
          strokeColor={labelToStroke(polygon.label, labels)}
          fillColor={labelToFill(polygon.label, labels, 0.15)}
          showLabel={showLabels}
          activeTool={activeTool}
          onSelect={onSelect}
          pushHistory={pushHistory}
          onUpdateVertex={onUpdateVertex}
          onSetPolygonPoints={onSetPolygonPoints}
          setPolygonVertexFocus={setPolygonVertexFocus}
          onSplitPolygon={onSplitPolygon}
          onPendingMergeChange={onPendingMergeChange}
          onPolygonDblClickImage={onPolygonDblClickImage}
          onInsertEdgeMidpoint={onInsertEdgeMidpoint}
        />
      ))}
    </>
  )
}

interface PolygonLabelLayerProps {
  polygons: PolygonAnnotation[]
  boxes: BoxAnnotation[]
  zoom: number
  labels: string[]
}

export function PolygonLabelLayer({ polygons, boxes, zoom, labels }: PolygonLabelLayerProps) {
  return (
    <>
      {polygons.map((polygon) => {
        const points = polygon.points
        const score = polygon.score
        const label = polygon.label
        const labelText =
          score !== undefined ? `${label} ${Math.round(score * 100)}%` : label
        if (labelText.length === 0 || points.length < 2) return null
        if (polygon.selected) return null
        const px1 = Math.min(...points.map((p) => p[0]))
        const py1 = Math.min(...points.map((p) => p[1]))
        const px2 = Math.max(...points.map((p) => p[0]))
        const py2 = Math.max(...points.map((p) => p[1]))
        const polyArea = Math.max(0, px2 - px1) * Math.max(0, py2 - py1)
        if (polyArea <= 0) return null
        const polyLabel = String(label ?? '').trim()

        const hasMatchingBox = boxes.some((box) => {
          if (
            box.instance_id !== undefined
            && polygon.instance_id !== undefined
            && box.instance_id === polygon.instance_id
          ) {
            return true
          }

          const boxLabel = String(box.label ?? '').trim()
          if (polyLabel && boxLabel && polyLabel !== boxLabel) {
            return false
          }

          const bx1 = Math.min(box.x1, box.x2)
          const by1 = Math.min(box.y1, box.y2)
          const bx2 = Math.max(box.x1, box.x2)
          const by2 = Math.max(box.y1, box.y2)
          const ix1 = Math.max(px1, bx1)
          const iy1 = Math.max(py1, by1)
          const ix2 = Math.min(px2, bx2)
          const iy2 = Math.min(py2, by2)
          const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1)
          if (inter <= 0) return false
          const boxArea = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1)
          const coverage = Math.max(inter / Math.max(boxArea, 1), inter / Math.max(polyArea, 1))
          return coverage >= 0.8
        })
        if (boxes.length > 0 && hasMatchingBox) return null

        const fontSize = Math.max(10, Math.min(14, 12 / zoom))
        const padH = 4 / zoom
        const padV = 2 / zoom
        const textW = labelText.length * fontSize * 0.6 + padH * 2
        const textH = fontSize + padV * 2
        const centerX = (px1 + px2) / 2
        const centerY = (py1 + py2) / 2

        return (
          <Group
            key={`poly-label-${polygon.id}`}
            x={centerX - textW / 2}
            y={centerY - textH / 2}
            listening={false}
          >
            <Rect
              x={0}
              y={0}
              width={textW}
              height={textH}
              fill={labelToStroke(label, labels)}
              opacity={0.92}
              cornerRadius={2 / zoom}
              perfectDrawEnabled={false}
            />
            <Text
              x={padH}
              y={padV}
              text={labelText}
              fontSize={fontSize}
              fill="#ffffff"
              fontFamily="ui-sans-serif, system-ui, sans-serif"
              fontStyle="600"
              perfectDrawEnabled={false}
            />
          </Group>
        )
      })}
    </>
  )
}

export default React.memo(PolygonLayer)
