const BASE_COLORS: [number, number, number][] = [
  [255, 0, 0], // Red (binary/default)
  [31, 119, 180],
  [255, 127, 14],
  [44, 160, 44],
  [148, 103, 189],
  [214, 39, 40],
  [140, 86, 75],
  [227, 119, 194],
  [127, 127, 127],
  [188, 189, 34],
  [23, 190, 207],
]

function hsvToRgb(h: number, s: number, v: number): [number, number, number] {
  const i = Math.floor(h * 6)
  const f = h * 6 - i
  const p = v * (1 - s)
  const q = v * (1 - f * s)
  const t = v * (1 - (1 - f) * s)
  const m = i % 6
  const [r, g, b] =
    m === 0 ? [v, t, p] :
    m === 1 ? [q, v, p] :
    m === 2 ? [p, v, t] :
    m === 3 ? [p, q, v] :
    m === 4 ? [t, p, v] :
    [v, p, q]
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)]
}

function hashStr(s: string): number {
  let h = 0
  for (let i = 0; i < s.length; i++) {
    h = (Math.imul(31, h) + s.charCodeAt(i)) | 0
  }
  return h
}

function idToRgb(classId1Based: number): [number, number, number] {
  if (classId1Based <= 0) return [0, 0, 0]
  const idx0 = classId1Based - 1
  if (idx0 < BASE_COLORS.length) return BASE_COLORS[idx0]
  // Golden-ratio hue stepping (matches core.services.mask intent)
  const phi = 0.61803398875
  const h = (classId1Based * phi) % 1.0
  return hsvToRgb(h, 0.65, 0.95)
}

/**
 * Deterministic label → RGBA based on label index (1-based) to match
 * backend mask overlay palette (`core.services.mask.build_label_color_map`).
 */
export function labelToRgba(
  label: string,
  labels: string[],
  alpha = 1.0,
): { r: number; g: number; b: number; a: number } {
  const clean = (label ?? '').toString()
  const n = labels?.length ?? 0
  if (n <= 1) {
    // Binary/single-class: force red foreground
    return { r: 255, g: 0, b: 0, a: alpha }
  }
  const index = labels.indexOf(clean)
  const classId = index >= 0 ? index + 1 : BASE_COLORS.length + 1 + (Math.abs(hashStr(clean)) % 1024)
  const [r, g, b] = idToRgb(classId)
  return { r, g, b, a: alpha }
}

export function labelToStroke(label: string, labels: string[]): string {
  const c = labelToRgba(label, labels, 1.0)
  return `rgb(${c.r}, ${c.g}, ${c.b})`
}

export function labelToFill(label: string, labels: string[], alpha = 0.15): string {
  const c = labelToRgba(label, labels, alpha)
  return `rgba(${c.r}, ${c.g}, ${c.b}, ${c.a})`
}

