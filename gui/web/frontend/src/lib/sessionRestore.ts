import { api } from '../api/client'
import { useStore } from '../store'
import { loadWebSession } from './sessionPersistence'

/**
 * Reload the last dataset from disk into the backend session and client store.
 * A forced restore is used whenever the caller cannot prove that the current
 * browser dataset belongs to the current backend process (initial handshake or
 * a detected backend restart). The dataset API has a same-session fast path, so
 * replaying the saved dataset is safe even when the backend already has it.
 */
export type SessionRestoreResult =
  | { status: 'restored' }
  | { status: 'no-session' | 'already-loaded' | 'failed' }

export async function tryRestoreWebSession(
  options: { force?: boolean } = {},
): Promise<SessionRestoreResult> {
  const snap = loadWebSession()
  if (!snap) return { status: 'no-session' }
  if (!options.force && useStore.getState().images.length > 0) {
    return { status: 'already-loaded' }
  }

  try {
    const r = await api.loadDataset(snap.datasetPath, {
      skipValidation: true,
      timeoutMs: 30 * 60 * 1000,
      labels: snap.labels,
    })
    if (!r.success || r.images.length === 0) return { status: 'failed' }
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
    return { status: 'restored' }
  } catch {
    /* path moved, backend down, etc. */
    return { status: 'failed' }
  }
}
