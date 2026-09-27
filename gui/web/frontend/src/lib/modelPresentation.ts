const BACKEND_LABELS: Readonly<Record<string, string>> = {
  native: 'Source',
  meta: 'Meta',
  hf: 'Hugging Face Transformers',
  'huggingface-transformers': 'Hugging Face Transformers',
  ultralytics: 'Ultralytics',
  torchvision: 'Torchvision',
  roboflow: 'Roboflow',
}

const BACKEND_ORDER = [
  'native',
  'meta',
  'hf',
  'huggingface-transformers',
  'ultralytics',
  'torchvision',
  'roboflow',
] as const

export const AI_BACKEND_FILTERS: ReadonlyArray<{ value: string; label: string }> = [
  { value: 'all', label: 'All' },
  { value: 'native', label: 'Source' },
  { value: 'hf', label: 'Hugging Face' },
  { value: 'ultralytics', label: 'Ultralytics' },
  { value: 'torchvision', label: 'Torchvision' },
  { value: 'roboflow', label: 'Roboflow' },
]

const TASK_LABELS: Readonly<Record<string, string>> = {
  semantic_segmentation: 'Semantic Segmentation',
  instance_segmentation: 'Instance Segmentation',
  object_detection: 'Object Detection',
  prompted_segmentation: 'Prompted Segmentation',
  panoptic_segmentation: 'Panoptic Segmentation',
}

const TASK_ORDER = [
  'semantic_segmentation',
  'instance_segmentation',
  'object_detection',
  'prompted_segmentation',
  'panoptic_segmentation',
] as const

function normalizedIdentifier(value?: string): string {
  return String(value || '').trim().toLowerCase()
}

export function formatBackend(backend?: string): string {
  const value = normalizedIdentifier(backend) || 'native'
  return BACKEND_LABELS[value] ?? value
}

export function compareBackendIds(left: string, right: string): number {
  const leftIndex = BACKEND_ORDER.indexOf(normalizedIdentifier(left) as typeof BACKEND_ORDER[number])
  const rightIndex = BACKEND_ORDER.indexOf(normalizedIdentifier(right) as typeof BACKEND_ORDER[number])
  const safeLeft = leftIndex < 0 ? Number.MAX_SAFE_INTEGER : leftIndex
  const safeRight = rightIndex < 0 ? Number.MAX_SAFE_INTEGER : rightIndex
  return safeLeft - safeRight
}

export function formatTask(task: string): string {
  const value = normalizedIdentifier(task)
  return TASK_LABELS[value]
    ?? value
      .split(/[-_]/)
      .filter(Boolean)
      .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
      .join(' ')
}

export function compareTaskIds(left: string, right: string): number {
  const leftIndex = TASK_ORDER.indexOf(normalizedIdentifier(left) as typeof TASK_ORDER[number])
  const rightIndex = TASK_ORDER.indexOf(normalizedIdentifier(right) as typeof TASK_ORDER[number])
  const safeLeft = leftIndex < 0 ? Number.MAX_SAFE_INTEGER : leftIndex
  const safeRight = rightIndex < 0 ? Number.MAX_SAFE_INTEGER : rightIndex
  return safeLeft - safeRight
}
