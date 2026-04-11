/**
 * Persist last dataset path + image id so refresh/reopen can reload the session (CTk-style).
 * Server session is ephemeral; client triggers POST /dataset/load again on bootstrap.
 */

const STORAGE_KEY = 'crackToLabel.web.session.v1'

export interface WebSessionSnapshot {
  datasetPath: string
  lastImageId: number | null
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
    return { datasetPath: p.datasetPath.trim(), lastImageId }
  } catch {
    return null
  }
}

/** Call after a successful dataset load (resets remembered image index). */
export function persistDatasetLoaded(path: string): void {
  if (typeof localStorage === 'undefined' || !path.trim()) return
  try {
    const next: WebSessionSnapshot = { datasetPath: path.trim(), lastImageId: null }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
  } catch {
    /* quota / private mode */
  }
}

/** Call after navigating to an image (while datasetPath matches store). */
export function persistCurrentImage(datasetPath: string | null, imageId: number): void {
  if (typeof localStorage === 'undefined' || !datasetPath?.trim()) return
  try {
    const next: WebSessionSnapshot = {
      datasetPath: datasetPath.trim(),
      lastImageId: imageId,
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
  } catch {
    /* ignore */
  }
}
