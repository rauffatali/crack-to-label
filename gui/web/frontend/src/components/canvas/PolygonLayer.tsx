import React, { useCallback, useEffect, useRef } from 'react'
import { Group, Line, Circle, Text, Rect } from 'react-konva'
import type { KonvaEventObject } from 'konva/lib/Node'
import type { PolygonAnnotation, Tool, PolygonMergeCandidate } from '../../types'
import { clampPoint, findClosestEdge, translatePolygonPoints } from '../../lib/polygonGeometry'
import { labelToFill, labelToStroke } from '../../lib/labelColors'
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

// â”€â”€â”€ Props â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

interface PolygonLayerProps {
  polygons: PolygonAnnotation[]
  zoom: number
  panX: number
  panY: number
  imageWidth: number
  imageHeight: number
  labels: string[]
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

interface SinglePolygonProps {
  polygon: PolygonAnnotation
  zoom: number
  panX: number
  panY: number
  imageWidth: number
  imageHeight: number
  strokeColor: string
  fillColor: string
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
  zoom,
  panX,
  panY,
  imageWidth,
  imageHeight,
  strokeColor,
  fillColor,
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

  const labelText =
    score !== undefined ? `${label} ${Math.round(score * 100)}%` : label

  const fontSize = Math.max(10, Math.min(14, 12 / zoom))
  const padH = 4 / zoom
  const padV = 2 / zoom
  const textW = labelText.length * fontSize * 0.6 + padH * 2
  const textH = fontSize + padV * 2

  const toImage = useCallback(
    (sx: number, sy: number) => ({
      x: (sx - panX) / zoom,
      y: (sy - panY) / zoom,
    }),
    [panX, panY, zoom],
  )

  const editModeActive = selected && (activeTool === 'select' || activeTool === 'polygon')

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

        const snapRadius = 6
        let bestTarget: { targetId: string; targetVertexIndex: number; x: number; y: number; dist: number } | null = null
        const allPolygons = useStore.getState().polygons
        for (const poly of allPolygons) {
          if (poly.id === id) continue
          for (let i = 0; i < poly.points.length; i++) {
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
      const additive = e.evt.ctrlKey || e.evt.metaKey || e.evt.shiftKey
      const canEdit = activeTool === 'select' || (activeTool === 'polygon' && additive)

      // CTk parity in Polygon tool: plain clicks should pass through to stage drawing,
      // including clicks inside existing polygons.
      if (!canEdit) return

      // Polygon tool + Ctrl/Meta-click on an edge of a (now-selected) polygon inserts
      // a new vertex at that point instead of starting a body drag. This is the
      // "add points to an already-drawn polygon" gesture without switching to Select.
      const ctrlLike = (e.evt.ctrlKey || e.evt.metaKey) && !e.evt.shiftKey
      if (activeTool === 'polygon' && ctrlLike) {
        const stage = e.target.getStage()
        const pos = stage?.getPointerPosition()
        if (stage && pos) {
          const { x: ix, y: iy } = toImage(pos.x, pos.y)
          const edgeTol = 12
          const edge = findClosestEdge(pointsRef.current, ix, iy, edgeTol)
          if (edge) {
            e.cancelBubble = true
            onPendingMergeChange(null)
            pendingMergeRef.current = null
            if (!selected) onSelect(id, true)
            onPolygonDblClickImage(id, ix, iy)
            return
          }
        }
      }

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
    [
      id,
      activeTool,
      selected,
      zoom,
      imageWidth,
      imageHeight,
      onSelect,
      onSetPolygonPoints,
      pushHistory,
      onPendingMergeChange,
      onPolygonDblClickImage,
      toImage,
    ],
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

  const vertexRadius = Math.max(3, 5 / zoom)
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
          const additive = ev.evt.ctrlKey || ev.evt.metaKey || ev.evt.shiftKey
          const canEdit = activeTool === 'select' || (activeTool === 'polygon' && additive)
          if (!canEdit) {
            stage.container().style.cursor = ''
            return
          }
          const canMove =
            selected && (activeTool === 'select' || (activeTool === 'polygon' && additive))
          stage.container().style.cursor = canMove ? 'move' : 'pointer'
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

      {labelText.length > 0 && points.length >= 2 && (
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
              radius={Math.max(2, 3 / zoom)}
              fill="rgba(59,130,246,0.5)"
              stroke="rgba(255,255,255,0.3)"
              strokeWidth={0.8 / zoom}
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
    </Group>
  )
})

function PolygonLayer({
  polygons,
  zoom,
  panX,
  panY,
  imageWidth,
  imageHeight,
  labels,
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
}: PolygonLayerProps) {
  return (
    <>
      {polygons.map((polygon) => (
        <SinglePolygon
          key={polygon.id}
          polygon={polygon}
          zoom={zoom}
          panX={panX}
          panY={panY}
          imageWidth={imageWidth}
          imageHeight={imageHeight}
          strokeColor={labelToStroke(polygon.label, labels)}
          fillColor={labelToFill(polygon.label, labels, 0.15)}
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

export default React.memo(PolygonLayer)
