import { loadWebSession } from './sessionPersistence'
import { tryRestoreWebSession } from './sessionRestore'
import { useStore } from '../store'

type WorkflowDatasetState = {
  dataset_loaded: boolean
  dataset_path: string | null
}

function apiBase(): string {
  const injected = (globalThis as unknown as { window?: { ctl?: { apiBase?: unknown } } })?.window?.ctl?.apiBase
  if (typeof injected === 'string' && injected.trim()) return injected.trim()
  const envBase = (import.meta as unknown as { env?: { VITE_API_BASE?: unknown } })?.env?.VITE_API_BASE
  if (typeof envBase === 'string' && envBase.trim()) return envBase.trim()
  return '/api'
}

export function comparableDatasetPath(value: string | null | undefined): string {
  const normalized = String(value ?? '').trim().replace(/\\/g, '/').replace(/\/+$/, '')
  return /^[A-Za-z]:\//.test(normalized) ? normalized.toLowerCase() : normalized
}

async function workflowDatasetState(): Promise<WorkflowDatasetState> {
  const response = await fetch(`${apiBase()}/miirag/workflow-state`, {
    headers: { Accept: 'application/json' },
  })
  if (!response.ok) {
    throw new Error(`Dataset session check failed (${response.status}).`)
  }
  return await response.json() as WorkflowDatasetState
}

/**
 * Reconcile the browser's Setup-owned dataset with the process-local backend
 * session before Annotator is entered or a Human Loop review is resumed.
 *
 * This repairs the specific split-brain state where the browser still carries
 * Dataset A while the backend was restarted or was left on a transient Trainer
 * dataset. It never chooses a different dataset: only the exact dataset saved
 * by Setup may be restored. Unsaved annotation work blocks an automatic reload.
 */
export async function ensureAnnotatorResumeAlignment(): Promise<string | null> {
  const saved = loadWebSession()
  if (!saved) return useStore.getState().datasetPath

  let backend = await workflowDatasetState()
  const expected = comparableDatasetPath(saved.datasetPath)
  const actual = comparableDatasetPath(backend.dataset_path)
  const mismatch = !backend.dataset_loaded || !actual || actual !== expected

  if (mismatch) {
    const beforeRestore = useStore.getState()
    if (
      beforeRestore.dirtyAnnotations
      || beforeRestore.savingAnnotations
      || beforeRestore.samPreview
    ) {
      throw new Error(
        'The backend dataset session changed while annotations are still unsaved. '
        + 'Save or discard the pending annotation work before resuming.',
      )
    }
    const restored = await tryRestoreWebSession({ force: true })
    if (restored.status !== 'restored') {
      throw new Error('The Setup dataset could not be restored before resuming Annotator.')
    }
    backend = await workflowDatasetState()
    if (
      !backend.dataset_loaded
      || comparableDatasetPath(backend.dataset_path) !== expected
    ) {
      throw new Error('The backend did not restore the exact dataset selected in Setup.')
    }
  }

  // A remembered numeric image id is only meaningful inside the current image
  // index. Never let a stale id reach /api/images/{id}, where it would produce
  // the black-canvas "Image id ... is out of range" failure. Prefer the exact
  // remembered id when it is still valid; otherwise fall back to the first
  // current image rather than guessing across datasets.
  const current = useStore.getState()
  const images = current.images
  if (images.length > 0) {
    const currentValid = current.currentImageId != null
      && images.some((image) => image.id === current.currentImageId)
    if (!currentValid) {
      const latest = loadWebSession()
      const remembered = latest?.lastImageId
      const target = remembered != null && images.some((image) => image.id === remembered)
        ? remembered
        : images[0].id
      await current.navigateTo(target)
    }
  }

  return useStore.getState().datasetPath ?? saved.datasetPath
}
