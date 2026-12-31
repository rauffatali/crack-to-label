/**
 * Pure helpers mirroring `core/services/polygon.py` for web polygon editing.
 */

export type Pt = readonly [number, number]

export function clampPoint(x: number, y: number, w: number, h: number): [number, number] {
  if (w <= 0 || h <= 0) return [x, y]
  return [Math.min(Math.max(0, x), w), Math.min(Math.max(0, y), h)]
}

export function polygonNearestVertex(vertices: Pt[], px: number, py: number): number {
  let best = 0
  let bestD = Infinity
  for (let i = 0; i < vertices.length; i++) {
    const [vx, vy] = vertices[i]
    const d = Math.hypot(px - vx, py - vy)
    if (d < bestD) {
      bestD = d
      best = i
    }
  }
  return best
}

export function polygonVertexDistance(vertices: Pt[], idx: number, px: number, py: number): number {
  if (idx < 0 || idx >= vertices.length) return Infinity
  const [vx, vy] = vertices[idx]
  return Math.hypot(px - vx, py - vy)
}

export function distancePointToSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax
  const dy = by - ay
  if (dx === 0 && dy === 0) return Math.hypot(px - ax, py - ay)
  let t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
  t = Math.max(0, Math.min(1, t))
  const qx = ax + t * dx
  const qy = ay + t * dy
  return Math.hypot(px - qx, py - qy)
}

/** Returns [edgeStartIndex, distance] or null if none within maxDistance. */
export function findClosestEdge(
  vertices: Pt[],
  px: number,
  py: number,
  maxDistance: number,
): [number, number] | null {
  const n = vertices.length
  if (n < 2) return null
  let bestI: number | null = null
  let bestD = Infinity
  for (let i = 0; i < n; i++) {
    const [x1, y1] = vertices[i]
    const [x2, y2] = vertices[(i + 1) % n]
    const d = distancePointToSegment(px, py, x1, y1, x2, y2)
    if (d < bestD && d <= maxDistance) {
      bestD = d
      bestI = i
    }
  }
  return bestI !== null ? [bestI, bestD] : null
}

/** Insert after edge `edgeIdx` (edge from vertex edgeIdx → edgeIdx+1). Returns `{ points, newIndex }`. */
export function insertVertexOnEdgeCopy(
  vertices: Pt[],
  edgeIdx: number,
  point: [number, number],
): { points: [number, number][]; newIndex: number } {
  const insertIdx = edgeIdx + 1
  const copy = vertices.map((p) => [p[0], p[1]] as [number, number])
  copy.splice(insertIdx, 0, point)
  return { points: copy, newIndex: insertIdx }
}

/** Mutates `out` to translated clamped points. */
export function translatePolygonPoints(
  points: Pt[],
  dx: number,
  dy: number,
  w: number,
  h: number,
): [number, number][] {
  if (w <= 0 || h <= 0 || points.length === 0) {
    return points.map(([x, y]) => [x + dx, y + dy] as [number, number])
  }

  const xs = points.map(([x]) => x)
  const ys = points.map(([, y]) => y)
  const minX = Math.min(...xs)
  const maxX = Math.max(...xs)
  const minY = Math.min(...ys)
  const maxY = Math.max(...ys)

  const clampedDx = Math.min(Math.max(dx, -minX), w - maxX)
  const clampedDy = Math.min(Math.max(dy, -minY), h - maxY)

  return points.map(([x, y]) => [x + clampedDx, y + clampedDy] as [number, number])
}
