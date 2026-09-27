import { expect, test } from '@playwright/test'

import { validateAnnotationGeometryForSave } from '../src/lib/annotationGeometryValidation'

test.describe('annotation save geometry preflight', () => {
  test('rejects a zero-area polygon before an HTTP save can start', () => {
    expect(() => validateAnnotationGeometryForSave({
      boxes: [],
      polygons: [[[10, 10], [20, 20], [30, 30], [40, 40]]],
    })).toThrow('Polygon 1 has zero area.')
  })

  test('rejects repeated-point degenerate polygons', () => {
    expect(() => validateAnnotationGeometryForSave({
      boxes: [],
      polygons: [[[10, 10], [20, 20], [10, 10], [20, 20]]],
    })).toThrow('Polygon 1 has fewer than three distinct points.')
  })

  test('accepts valid polygon geometry', () => {
    expect(() => validateAnnotationGeometryForSave({
      boxes: [],
      polygons: [[[10, 10], [30, 10], [30, 25], [10, 25]]],
    })).not.toThrow()
  })
})
