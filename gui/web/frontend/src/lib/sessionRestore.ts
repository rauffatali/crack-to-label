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
      timeoutMs: 30 * 60 * 1000,
      labels: snap.labels,
    })
    if (!r.success) return
    let initialSourceLabels = r.source_labels ?? []
    try {
      const counts = await api.getClassCounts()
      const observed = (counts.counts || [])
        .filter((item) => Number(item.count ?? 0) > 0)
        .map((item) => String(item.label ?? '').trim())
        .filter(Boolean)
      if (observed.length > 0) {
        const seen = new Set<string>()
        const merged: string[] = []
        for (const lbl of [...initialSourceLabels, ...observed]) {
          const clean = String(lbl ?? '').trim()
          if (!clean || seen.has(clean)) continue
          seen.add(clean)
          merged.push(clean)
        }
        initialSourceLabels = merged
      }
    } catch {
      // Best effort during restore.
    }

    useStore.getState().setDataset(
      snap.datasetPath,
      r.images,
      r.labels,
      initialSourceLabels,
      r.stats ?? null,
    )

    const id = snap.lastImageId
    const valid = id != null && r.images.some((i) => i.id === id)
    const targetId = valid ? id! : r.images[0].id
    await useStore.getState().navigateTo(targetId)
  } catch {
    /* path moved, backend down, etc. */
  }
}
