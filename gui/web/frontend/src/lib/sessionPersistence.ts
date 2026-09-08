/**
 * Persist last dataset path + image id so refresh/reopen can reload the session (CTk-style).
 * Server session is ephemeral; client triggers POST /dataset/load again on bootstrap.
 */

const STORAGE_KEY = 'crackToLabel.web.session.v1'

export interface WebSessionSnapshot {
  datasetPath: string
  lastImageId: number | null
  labels?: string[]
}

export function loadWebSession(): WebSessionSnapshot | null {
  if (typeof localStorage === 'undefined') return null
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const p = JSON.parse(raw) as Partial<WebSessionSnapshot>
    if (!p || typeof p.datasetPath !== 'string' || !p.datasetPath.trim()) return null
    const lastImageId =
      typeof p.lastImageId === 'number' && Number.isFinite(p.lastImageId) ? p.lastImageId : null
    const labels = Array.isArray(p.labels)
      ? p.labels.map((x) => String(x ?? '').trim()).filter(Boolean)
      : undefined
    return { datasetPath: p.datasetPath.trim(), lastImageId, labels }
  } catch {
    return null
  }
}

/** Call after a successful dataset load (resets remembered image index). */
export function persistDatasetLoaded(path: string, labels?: string[]): void {
  if (typeof localStorage === 'undefined' || !path.trim()) return
  try {
    const cleanLabels = Array.isArray(labels)
      ? labels.map((x) => String(x ?? '').trim()).filter(Boolean)
      : undefined
    const next: WebSessionSnapshot = {
      datasetPath: path.trim(),
      lastImageId: null,
      labels: cleanLabels && cleanLabels.length > 0 ? cleanLabels : undefined,
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
  } catch {
    /* quota / private mode */
  }
}

/** Call after navigating to an image (while datasetPath matches store). */
export function persistCurrentImage(datasetPath: string | null, imageId: number): void {
  if (typeof localStorage === 'undefined' || !datasetPath?.trim()) return
  try {
    const prev = loadWebSession()
    const next: WebSessionSnapshot = {
      datasetPath: datasetPath.trim(),
      lastImageId: imageId,
      labels: prev?.datasetPath?.trim() === datasetPath.trim() ? prev?.labels : undefined,
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
  } catch {
    /* ignore */
  }
}

/** Explicitly forget the browser-side dataset binding after a user detach action. */
export function clearWebSession(): void {
  if (typeof localStorage === 'undefined') return
  try {
    localStorage.removeItem(STORAGE_KEY)
  } catch {
    /* ignore */
  }
}
