// Display terminology only: the framework, export and policy identifiers stay unchanged.
const names: Record<string, string> = {
  precision: 'Precision', recall: 'Recall', mAP50: 'AP50', 'mAP50-95': 'AP',
  map50: 'AP50', map50_95: 'AP',
}
export function epochMetricLabel(key:string):string {
  const match = /^metrics\/(precision|recall|mAP50(?:-95)?)\(([BM])\)$/.exec(key)
  return match ? (match[2] === 'B' ? 'Box ' : 'Mask ') + names[match[1]] : names[key] ?? key
}

export function comparisonMetricLabel(key: string, catalogLabel?: string): string {
  const match = /^(box|mask)\.(map50|map50_95|precision|recall)$/.exec(key)
  if (match) return (match[1] === 'box' ? 'Box ' : 'Mask ') + names[match[2]]
  return catalogLabel ?? key
}

export const AP_DEFINITION='AP is average precision across IoU thresholds 0.50 to 0.95 (step 0.05); AP50 is average precision at IoU 0.50.'
