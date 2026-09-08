type AnnotationGeometry = {
  boxes?: unknown
  polygons?: unknown
}

/**
 * Converts a numeric-like value to a finite number.
 *
 * @param value - The value to convert
 * @returns The finite numeric value, or `null` if conversion produces a non-finite result
 */
function finiteCoordinate(value: unknown): number | null {
  const number = typeof value === 'number' ? value : Number(value)
  return Number.isFinite(number) ? number : null
}

/**
 * Validates annotation geometry before a save request.
 *
 * @param annotation - The annotation geometry to validate
 * @throws Error if a box or polygon contains invalid geometry
 */
export function validateAnnotationGeometryForSave(annotation: AnnotationGeometry): void {
  const boxes = Array.isArray(annotation.boxes) ? annotation.boxes : []
  boxes.forEach((box, index) => {
    if (!Array.isArray(box) || box.length !== 4) {
      throw new Error(`Box ${index + 1} must contain four coordinates.`)
    }
    const values = box.map(finiteCoordinate)
    if (values.some((value) => value === null)) {
      throw new Error(`Box ${index + 1} contains a non-finite coordinate.`)
    }
    const [x1, y1, x2, y2] = values as number[]
    if (Math.max(x1, x2) <= Math.min(x1, x2) || Math.max(y1, y2) <= Math.min(y1, y2)) {
      throw new Error(`Box ${index + 1} has invalid bounds.`)
    }
  })

  const polygons = Array.isArray(annotation.polygons) ? annotation.polygons : []
  polygons.forEach((polygon, index) => {
    if (!Array.isArray(polygon) || polygon.length < 3) {
      throw new Error(`Polygon ${index + 1} must contain at least three points.`)
    }
    const points: [number, number][] = polygon.map((point) => {
      if (!Array.isArray(point) || point.length !== 2) {
        throw new Error(`Polygon ${index + 1} contains an invalid point.`)
      }
      const x = finiteCoordinate(point[0])
      const y = finiteCoordinate(point[1])
      if (x === null || y === null) {
        throw new Error(`Polygon ${index + 1} contains a non-finite coordinate.`)
      }
      return [x, y]
    })

    const distinct = new Set(points.map(([x, y]) => `${x}\u0000${y}`))
    if (distinct.size < 3) {
      throw new Error(`Polygon ${index + 1} has fewer than three distinct points.`)
    }

    let twiceArea = 0
    for (let i = 0; i < points.length; i += 1) {
      const [x1, y1] = points[i]
      const [x2, y2] = points[(i + 1) % points.length]
      twiceArea += x1 * y2 - x2 * y1
    }
    if (Math.abs(twiceArea) <= 1e-12) {
      throw new Error(`Polygon ${index + 1} has zero area.`)
    }
  })
}
