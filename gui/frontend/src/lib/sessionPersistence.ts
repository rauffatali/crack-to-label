/**
 * Persist last dataset path + image id so refresh/reopen can reload the session (CTk-style).
 * Server session is ephemeral; client triggers POST /dataset/load again on bootstrap.
 */

import type { InferenceDevice } from '../types'

const DEVICE_KEY = 'crackToLabel.web.inferenceDevice.v1'

export function devicePreference(): InferenceDevice {
  try {
    const value = localStorage.getItem(DEVICE_KEY)
    if (value === 'cpu' || value === 'cuda' || value === 'mps') return value
  } catch { /* Storage may be disabled. */ }
  return 'auto'
}

export function rememberDevice(value: InferenceDevice) {
  try { localStorage.setItem(DEVICE_KEY, value) } catch { /* Preferences are optional. */ }
}

const STORAGE_KEY = 'crackToLabel.web.session.v1'

const MODEL_KEY = 'crackToLabel.web.model.v1'

export type ModelSource = 'pretrained' | 'registered' | 'custom'

export function modelPreference(): { source: ModelSource; reference?: string } {
  try {
    const value = JSON.parse(localStorage.getItem(MODEL_KEY) || 'null')
    if (value?.source === 'registered' && /^[0-9a-f]{64}:[0-9a-f]{64}$/.test(value.reference))
      return { source: 'registered', reference: value.reference }
    if (value?.source === 'custom') return { source: 'custom' }
  } catch { /* Storage may be disabled. */ }
  return { source: 'pretrained' }
}

export function rememberModel(source: ModelSource, reference?: string) {
  try {
    localStorage.setItem(MODEL_KEY, JSON.stringify({ source, reference }))
  } catch { /* Preferences are optional. */ }
}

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
