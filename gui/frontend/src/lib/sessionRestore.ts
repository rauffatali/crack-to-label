import { api } from '../api/client'
import { comparisonBlocker, selectHasUnsavedChanges, useStore } from '../store'
import { loadWebSession } from './sessionPersistence'

/**
 * Reload the last dataset from disk into the backend session and client store.
 * A forced restore is used only after the backend process identity changes:
 * the browser store may still contain images, but the new backend has no
 * corresponding in-memory dataset session.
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

    const state = useStore.getState()
    if (options.force && (selectHasUnsavedChanges(state) || comparisonBlocker(state))) {
      // A new process has no knowledge of pending browser edits. Keep the editor
      // mounted and require an explicit index retry before comparing again.
      const sameDataset = state.datasetPath === snap.datasetPath
        && state.images.length === r.images.length
        && state.images.every((image, i) => image.id === r.images[i].id && image.rel_path === r.images[i].rel_path)
        && state.labels.length === r.labels.length && state.labels.every((label, i) => label === r.labels[i])
      if (!sameDataset) return { status: 'failed' }
      useStore.setState({ reviewGeneration: r.review_generation })
      state.addToast('Backend restarted. Local edits were kept. Check the image and retry the review index before comparing.', 'warning', 0)
      return { status: 'already-loaded' }
    }
    state.setDataset(
      snap.datasetPath,
      r.images,
      r.labels,
      initialSourceLabels,
      r.stats ?? null,
      r.review_generation,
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
