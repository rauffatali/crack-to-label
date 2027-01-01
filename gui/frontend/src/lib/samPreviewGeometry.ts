export type ImagePoint = [number, number]

function polygonArea(points: ImagePoint[]): number {
  if (points.length < 3) return 0
  let area = 0
  for (let i = 0; i < points.length; i += 1) {
    const [x1, y1] = points[i]
    const [x2, y2] = points[(i + 1) % points.length]
    area += x1 * y2 - x2 * y1
  }
  return Math.abs(area) * 0.5
}

function pointOnSegment(point: ImagePoint, start: ImagePoint, end: ImagePoint): boolean {
  const [px, py] = point
  const [x1, y1] = start
  const [x2, y2] = end
  const cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
  if (Math.abs(cross) > 1e-6) return false
  return (
    px >= Math.min(x1, x2) - 1e-6
    && px <= Math.max(x1, x2) + 1e-6
    && py >= Math.min(y1, y2) - 1e-6
    && py <= Math.max(y1, y2) + 1e-6
  )
}

export function polygonContainsPoint(points: ImagePoint[], point: ImagePoint): boolean {
  if (points.length < 3) return false
  let inside = false
  for (let i = 0, j = points.length - 1; i < points.length; j = i, i += 1) {
    const current = points[i]
    const previous = points[j]
    if (pointOnSegment(point, previous, current)) return true
    const [xi, yi] = current
    const [xj, yj] = previous
    const [px, py] = point
    const crosses = (yi > py) !== (yj > py)
    if (crosses && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

/**
 * Put the component most consistent with the user's positive prompts first.
 * Area remains the deterministic fallback for model outputs that do not cover
 * a positive point after contour simplification.
 */
export function orderSamPreviewPolygons(
  polygons: ImagePoint[][],
  positivePoints: ImagePoint[],
): ImagePoint[][] {
  return [...polygons].sort((a, b) => {
    const matchesA = positivePoints.reduce(
      (count, point) => count + (polygonContainsPoint(a, point) ? 1 : 0),
      0,
    )
    const matchesB = positivePoints.reduce(
      (count, point) => count + (polygonContainsPoint(b, point) ? 1 : 0),
      0,
    )
    if (matchesA !== matchesB) return matchesB - matchesA
    return polygonArea(b) - polygonArea(a)
  })
}
