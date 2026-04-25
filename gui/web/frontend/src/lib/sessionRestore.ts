import { api } from '../api/client'
import { useStore } from '../store'
import { loadWebSession } from './sessionPersistence'

/**
 * Reload the last dataset from disk into the backend session and client store.
 * No-op if nothing persisted or dataset load fails.
 */
export async function tryRestoreWebSession(): Promise<void> {
  const snap = loadWebSession()
  if (!snap) return
  if (useStore.getState().images.length > 0) return

  try {
    const r = await api.loadDataset(snap.datasetPath, {
      skipValidation: true,
      timeoutMs: 10 * 60 * 1000,
    })
    if (!r.success) return

    useStore.getState().setDataset(snap.datasetPath, r.images, r.labels, r.stats ?? null)

    const id = snap.lastImageId
    const valid = id != null && r.images.some((i) => i.id === id)
    const targetId = valid ? id! : r.images[0].id
    await useStore.getState().navigateTo(targetId)
  } catch {
    /* path moved, backend down, etc. */
  }
}
