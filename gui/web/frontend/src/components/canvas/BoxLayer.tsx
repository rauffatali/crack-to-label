import React, { useCallback } from 'react'
import { Group, Rect, Text, Circle, Line } from 'react-konva'
import type { KonvaEventObject } from 'konva/lib/Node'
import type { BoxAnnotation, Tool } from '../../types'
import { labelToStroke } from '../../lib/labelColors'
import { isPrimaryModifierActive } from '../../lib/platform'

// ─── Colour helpers ───────────────────────────────────────────────────────────

function labelColor(label: string, labels: string[]): string {
  return labelToStroke(label, labels)
}

function reviewBadgeColor(box: BoxAnnotation): string | null {
  if (box.needs_review) return '#ef4444'
  const confidence = String(box.confidence ?? 'unknown').trim().toLowerCase()
  if (confidence === 'low') return '#ef4444'
  if (confidence === 'medium') return '#eab308'
  return null
}

// ─── Handle positions ─────────────────────────────────────────────────────────

type HandleId =
  | 'tl' | 'tc' | 'tr'
  | 'ml' |        'mr'
  | 'bl' | 'bc' | 'br'

interface Handle {
  id: HandleId
  x: number
  y: number
}

function getHandles(x1: number, y1: number, x2: number, y2: number): Handle[] {
  const mx = (x1 + x2) / 2
  const my = (y1 + y2) / 2
  return [
    { id: 'tl', x: x1, y: y1 },
    { id: 'tc', x: mx, y: y1 },
    { id: 'tr', x: x2, y: y1 },
    { id: 'ml', x: x1, y: my },
    { id: 'mr', x: x2, y: my },
    { id: 'bl', x: x1, y: y2 },
    { id: 'bc', x: mx, y: y2 },
    { id: 'br', x: x2, y: y2 },
  ]
}

function cursorForHandle(id: HandleId): string {
  switch (id) {
    case 'tl': case 'br': return 'nwse-resize'
    case 'tr': case 'bl': return 'nesw-resize'
    case 'tc': case 'bc': return 'ns-resize'
    case 'ml': case 'mr': return 'ew-resize'
  }
}

// ─── Props ────────────────────────────────────────────────────────────────────

interface BoxLayerProps {
  boxes: BoxAnnotation[]
  zoom: number
  imageWidth: number
  imageHeight: number
  activeTool: Tool
  labels: string[]
  showLabels?: boolean
  onSelect: (id: string, additive: boolean) => void
  onUpdate: (id: string, x1: number, y1: number, x2: number, y2: number) => void
  onEditLabel: (id: string) => void
  pushHistory?: () => void
}

// ─── Single box ───────────────────────────────────────────────────────────────

interface SingleBoxProps {
  box: BoxAnnotation
  zoom: number
  imageWidth: number
  imageHeight: number
  activeTool: Tool
  color: string
  showLabels: boolean
  onSelect: (id: string, additive: boolean) => void
  onUpdate: (id: string, x1: number, y1: number, x2: number, y2: number) => void
  onEditLabel: (id: string) => void
  pushHistory?: () => void
}

const MIN_SIZE = 4

function clampBoxToImage(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  imageWidth: number,
  imageHeight: number,
): [number, number, number, number] {
  let left = Math.min(x1, x2)
  let top = Math.min(y1, y2)
  let right = Math.max(x1, x2)
  let bottom = Math.max(y1, y2)

  if (imageWidth > 0) {
    const width = right - left
    if (width >= imageWidth) {
      left = 0
      right = imageWidth
    } else {
      left = Math.min(Math.max(left, 0), imageWidth - width)
      right = left + width
    }
  }

  if (imageHeight > 0) {
    const height = bottom - top
    if (height >= imageHeight) {
      top = 0
      bottom = imageHeight
    } else {
      top = Math.min(Math.max(top, 0), imageHeight - height)
      bottom = top + height
    }
  }

  return [left, top, right, bottom]
}

// Measure text width in *stage units* (accounts for stage zoom).
let _measureCanvas: HTMLCanvasElement | null = null
let _measureCtx: CanvasRenderingContext2D | null = null
const _measureCache = new Map<string, number>()

function measureTextWidthStage(text: string, fontSizeStage: number, zoom: number): number {
  const z = zoom || 1
  const px = Math.max(1, Math.round(fontSizeStage * z))
  const key = `${px}|${text}`
  const cached = _measureCache.get(key)
  if (cached !== undefined) return cached / z
  if (!_measureCanvas) _measureCanvas = document.createElement('canvas')
  if (!_measureCtx) _measureCtx = _measureCanvas.getContext('2d')
  if (!_measureCtx) return (text.length * fontSizeStage * 0.62) // fallback
  _measureCtx.font = `600 ${px}px ui-sans-serif, system-ui, sans-serif`
  const wpx = _measureCtx.measureText(text).width
  _measureCache.set(key, wpx)
  // Keep cache bounded
  if (_measureCache.size > 1000) {
    const first = _measureCache.keys().next().value as string | undefined
    if (first) _measureCache.delete(first)
  }
  return wpx / z
}

function SingleBox({
  box,
  zoom,
  imageWidth,
  imageHeight,
  activeTool,
  color,
  showLabels,
  onSelect,
  onUpdate,
  onEditLabel,
  pushHistory,
}: SingleBoxProps) {
  const { id, x1, y1, x2, y2, label, score, selected } = box

  const strokeColor = selected ? '#3b82f6' : color
  const strokeWidth = (selected ? 2 : 1.5) / zoom
  const fillColor = selected ? 'rgba(59,130,246,0.08)' : 'rgba(255,255,255,0.03)'

  const w = x2 - x1
  const h = y2 - y1

  const labelText = score !== undefined
    ? `${label} ${Math.round(score * 100)}%`
    : label
  // Match PolygonLayer label sizing semantics for consistent UX.
  const fontSize = Math.max(10, Math.min(14, 12 / zoom))
  const padH = 4 / zoom
  const padV = 2 / zoom
  const textY = y1 - fontSize - padV * 2 - strokeWidth

  // Handle drag state (refs; no re-render).
  const dragStartRef = React.useRef<{
    handle: HandleId
    mouseX: number
    mouseY: number
    origX1: number
    origY1: number
    origX2: number
    origY2: number
  } | null>(null)

  // Box drag (move).
  const boxDragStartRef = React.useRef<{
    mouseX: number
    mouseY: number
    origX1: number
    origY1: number
    origX2: number
    origY2: number
  } | null>(null)

  // Editing (move/resize) only runs in Select (temp-select via Ctrl/Meta).
  const onHandleMouseDown = useCallback(
    (handleId: HandleId, e: KonvaEventObject<MouseEvent>) => {
      if (activeTool !== 'select') return

      e.cancelBubble = true
      const stage = e.target.getStage()
      if (!stage) return
      const pos = stage.getPointerPosition()
      if (!pos) return

      // One undo snapshot per resize gesture (not per mousemove).
      pushHistory?.()
      dragStartRef.current = {
        handle: handleId,
        mouseX: pos.x,
        mouseY: pos.y,
        origX1: x1,
        origY1: y1,
        origX2: x2,
        origY2: y2,
      }

      // Use stage-level mousemove/mouseup to avoid losing events.
      const onMove = () => {
        if (!dragStartRef.current) return
        const p = stage.getPointerPosition()
        if (!p) return
        const dx = (p.x - dragStartRef.current.mouseX) / zoom
        const dy = (p.y - dragStartRef.current.mouseY) / zoom
        const { handle, origX1, origY1, origX2, origY2 } = dragStartRef.current

        let nx1 = origX1, ny1 = origY1, nx2 = origX2, ny2 = origY2

        if (handle === 'tl' || handle === 'ml' || handle === 'bl') nx1 = origX1 + dx
        if (handle === 'tr' || handle === 'mr' || handle === 'br') nx2 = origX2 + dx
        if (handle === 'tl' || handle === 'tc' || handle === 'tr') ny1 = origY1 + dy
        if (handle === 'bl' || handle === 'bc' || handle === 'br') ny2 = origY2 + dy

        // Enforce minimum size
        if (nx2 - nx1 < MIN_SIZE) {
          if (handle.includes('l')) nx1 = nx2 - MIN_SIZE
          else nx2 = nx1 + MIN_SIZE
        }
        if (ny2 - ny1 < MIN_SIZE) {
          if (handle.includes('t')) ny1 = ny2 - MIN_SIZE
          else ny2 = ny1 + MIN_SIZE
        }

        const [cx1, cy1, cx2, cy2] = clampBoxToImage(nx1, ny1, nx2, ny2, imageWidth, imageHeight)
        onUpdate(id, cx1, cy1, cx2, cy2)
      }

      const onUp = () => {
        dragStartRef.current = null
        stage.off('mousemove', onMove)
        stage.off('mouseup', onUp)
      }

      stage.on('mousemove', onMove)
      stage.on('mouseup', onUp)
    },
    [activeTool, id, x1, y1, x2, y2, zoom, onUpdate, pushHistory, imageWidth, imageHeight],
  )

  const onBoxMouseDown = useCallback(
    (e: KonvaEventObject<MouseEvent>) => {
      if (e.evt.button !== 0) return
      const additive = isPrimaryModifierActive(e.evt) || e.evt.shiftKey

      // Non-select tools reserve click-drag for drawing; edit via Select/temp-select.
      if (activeTool !== 'select') return

      e.cancelBubble = true

      onSelect(id, additive)

      const stage = e.target.getStage()
      if (!stage) return
      const pos = stage.getPointerPosition()
      if (!pos) return

      // One undo snapshot per move gesture (not per mousemove).
      pushHistory?.()
      boxDragStartRef.current = {
        mouseX: pos.x,
        mouseY: pos.y,
        origX1: x1,
        origY1: y1,
        origX2: x2,
        origY2: y2,
      }

      const onMove = () => {
        if (!boxDragStartRef.current) return
        const p = stage.getPointerPosition()
        if (!p) return
        const dx = (p.x - boxDragStartRef.current.mouseX) / zoom
        const dy = (p.y - boxDragStartRef.current.mouseY) / zoom
        const { origX1, origY1, origX2, origY2 } = boxDragStartRef.current
        const [cx1, cy1, cx2, cy2] = clampBoxToImage(
          origX1 + dx,
          origY1 + dy,
          origX2 + dx,
          origY2 + dy,
          imageWidth,
          imageHeight,
        )
        onUpdate(id, cx1, cy1, cx2, cy2)
      }

      const onUp = () => {
        boxDragStartRef.current = null
        stage.off('mousemove', onMove)
        stage.off('mouseup', onUp)
      }

      stage.on('mousemove', onMove)
      stage.on('mouseup', onUp)
    },
    [activeTool, id, x1, y1, x2, y2, zoom, onSelect, onUpdate, pushHistory, imageWidth, imageHeight],
  )

  const handles = selected ? getHandles(x1, y1, x2, y2) : []
  const handleRadius = Math.max(3, 5 / zoom)
  const hitExpand = 6 / zoom
  const badgeColor = reviewBadgeColor(box)
  const badgeRadius = Math.max(6, 8 / zoom)
  const badgeX = x2 - badgeRadius - 1 / zoom
  const badgeY = y1 + badgeRadius + 1 / zoom

  return (
    <Group>
      <Rect
        name="box-body"
        x={x1}
        y={y1}
        width={w}
        height={h}
        stroke={strokeColor}
        strokeWidth={strokeWidth}
        fill={fillColor}
        hitStrokeWidth={hitExpand}
        onMouseDown={onBoxMouseDown}
        onDblClick={(e) => {
          e.cancelBubble = true
          onSelect(id, false)
          onEditLabel(id)
        }}
        onMouseEnter={(e) => {
          const stage = e.target.getStage()
          if (!stage) return
          stage.container().style.cursor = activeTool === 'select' ? 'move' : ''
        }}
        onMouseLeave={(e) => {
          const stage = e.target.getStage()
          if (stage) stage.container().style.cursor = ''
        }}
        perfectDrawEnabled={false}
        shadowForStrokeEnabled={false}
      />

      {showLabels && labelText.length > 0 && (
        <Group>
          {(() => {
            // Compact label badge sized to text.
            const textW =
              typeof document !== 'undefined'
                ? measureTextWidthStage(labelText, fontSize, zoom)
                : labelText.length * fontSize * 0.6
            const badgeW = textW + padH * 2
            return (
              <Rect
                x={x1}
                y={textY - padV}
                width={badgeW}
                height={fontSize + padV * 2}
                fill={strokeColor}
                opacity={0.85}
                cornerRadius={2 / zoom}
                perfectDrawEnabled={false}
                listening={false}
              />
            )
          })()}
          <Text
            x={x1 + padH}
            y={textY}
            text={labelText}
            fontSize={fontSize}
            fill="#ffffff"
            fontFamily="ui-sans-serif, system-ui, sans-serif"
            fontStyle="600"
            listening={false}
            perfectDrawEnabled={false}
          />
        </Group>
      )}

      {selected && (
        <Rect
          x={x1 - strokeWidth}
          y={y1 - strokeWidth}
          width={w + strokeWidth * 2}
          height={h + strokeWidth * 2}
          stroke="rgba(59,130,246,0.4)"
          strokeWidth={strokeWidth * 0.6}
          dash={[4 / zoom, 3 / zoom]}
          fill="transparent"
          listening={false}
          perfectDrawEnabled={false}
        />
      )}

      {handles.map((handle) => (
        <Circle
          key={handle.id}
          name="box-handle"
          x={handle.x}
          y={handle.y}
          radius={handleRadius}
          fill="#ffffff"
          stroke="#3b82f6"
          strokeWidth={1.5 / zoom}
          onMouseDown={(e) => onHandleMouseDown(handle.id, e)}
          onMouseEnter={(e) => {
            const stage = e.target.getStage()
            if (!stage) return
            stage.container().style.cursor =
              activeTool === 'select' ? cursorForHandle(handle.id) : ''
          }}
          onMouseLeave={(e) => {
            const stage = e.target.getStage()
            if (!stage) return
            stage.container().style.cursor = activeTool === 'select' && selected ? 'move' : ''
          }}
          perfectDrawEnabled={false}
          shadowForStrokeEnabled={false}
        />
      ))}

      {selected && zoom < 0.5 && (
        <>
          <Line points={[x1, y1, x1 + 6 / zoom, y1]} stroke="#3b82f6" strokeWidth={1 / zoom} listening={false} />
          <Line points={[x1, y1, x1, y1 + 6 / zoom]} stroke="#3b82f6" strokeWidth={1 / zoom} listening={false} />
          <Line points={[x2, y2, x2 - 6 / zoom, y2]} stroke="#3b82f6" strokeWidth={1 / zoom} listening={false} />
          <Line points={[x2, y2, x2, y2 - 6 / zoom]} stroke="#3b82f6" strokeWidth={1 / zoom} listening={false} />
        </>
      )}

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
}

const SingleBoxMemo = React.memo(SingleBox)

// ─── BoxLayer ─────────────────────────────────────────────────────────────────

function BoxLayer({
  boxes,
  zoom,
  imageWidth,
  imageHeight,
  activeTool,
  labels,
  showLabels = true,
  onSelect,
  onUpdate,
  onEditLabel,
  pushHistory,
}: BoxLayerProps) {
  // Draw larger boxes first to improve hit-testing for nested boxes.
  const orderedBoxes = [...boxes].sort((a, b) => {
    const aArea = Math.abs((a.x2 - a.x1) * (a.y2 - a.y1))
    const bArea = Math.abs((b.x2 - b.x1) * (b.y2 - b.y1))
    if (aArea !== bArea) return bArea - aArea
    // Keep selected boxes on top when areas are equal.
    if (a.selected !== b.selected) return Number(a.selected) - Number(b.selected)
    return 0
  })

  return (
    <>
      {orderedBoxes.map((box) => (
        <SingleBoxMemo
          key={box.id}
          box={box}
          zoom={zoom}
          imageWidth={imageWidth}
          imageHeight={imageHeight}
          activeTool={activeTool}
          color={labelColor(box.label, labels)}
          showLabels={showLabels}
          onSelect={onSelect}
          onUpdate={onUpdate}
          onEditLabel={onEditLabel}
          pushHistory={pushHistory}
        />
      ))}
    </>
  )
}

interface BoxLabelLayerProps {
  boxes: BoxAnnotation[]
  zoom: number
  labels: string[]
}

export function BoxLabelLayer({ boxes, zoom, labels }: BoxLabelLayerProps) {
  const orderedBoxes = [...boxes].sort((a, b) => {
    const aArea = Math.abs((a.x2 - a.x1) * (a.y2 - a.y1))
    const bArea = Math.abs((b.x2 - b.x1) * (b.y2 - b.y1))
    if (aArea !== bArea) return bArea - aArea
    if (a.selected !== b.selected) return Number(a.selected) - Number(b.selected)
    return 0
  })

  return (
    <>
      {orderedBoxes.map((box) => {
        const { x1, y1, label, score } = box
        const labelText = score !== undefined
          ? `${label} ${Math.round(score * 100)}%`
          : label
        if (labelText.length === 0) return null
        const fontSize = Math.max(10, Math.min(14, 12 / zoom))
        const padH = 4 / zoom
        const padV = 2 / zoom
        const textY = y1 - fontSize - padV * 2 - (1.5 / zoom)
        const textW =
          typeof document !== 'undefined'
            ? measureTextWidthStage(labelText, fontSize, zoom)
            : labelText.length * fontSize * 0.6
        const badgeW = textW + padH * 2
        return (
          <Group key={`box-label-${box.id}`} listening={false}>
            <Rect
              x={x1}
              y={textY - padV}
              width={badgeW}
              height={fontSize + padV * 2}
              fill={labelColor(label, labels)}
              opacity={0.92}
              cornerRadius={2 / zoom}
              perfectDrawEnabled={false}
              listening={false}
            />
            <Text
              x={x1 + padH}
              y={textY}
              text={labelText}
              fontSize={fontSize}
              fill="#ffffff"
              fontFamily="ui-sans-serif, system-ui, sans-serif"
              fontStyle="600"
              listening={false}
              perfectDrawEnabled={false}
            />
          </Group>
        )
      })}
    </>
  )
}

export default React.memo(BoxLayer)
