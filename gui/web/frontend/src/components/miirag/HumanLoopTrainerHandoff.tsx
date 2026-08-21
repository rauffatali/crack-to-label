import { useEffect, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'

import { api } from '../../api/client'
import type { MiiragAdaptationHandoff } from '../../types/miirag'

const STORAGE_KEY = 'miiragTrainerHandoff'

function readHandoff(): MiiragAdaptationHandoff | null {
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as MiiragAdaptationHandoff
    return parsed?.handoff_id ? parsed : null
  } catch {
    return null
  }
}

function samePath(left: string | null | undefined, right: string | null | undefined): boolean {
  const normalise = (value: string | null | undefined) => String(value || '').replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase()
  return Boolean(normalise(left) && normalise(left) === normalise(right))
}

/**
 * Cross-page assistant for the MIIRAG -> Trainer boundary.
 *
 * It does not implement training or duplicate Trainer controls. It only makes
 * the prepared feedback dataset active and explains the lineage constraint in
 * ordinary language while the standard Trainer UI remains authoritative.
 */
export default function HumanLoopTrainerHandoff() {
  const location = useLocation()
  const navigate = useNavigate()
  const [handoff, setHandoff] = useState<MiiragAdaptationHandoff | null>(() => readHandoff())
  const [loadingDataset, setLoadingDataset] = useState(false)
  const [ready, setReady] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [collapsed, setCollapsed] = useState(false)

  useEffect(() => {
    setHandoff(readHandoff())
  }, [location.pathname, location.search])

  useEffect(() => {
    if (!handoff || location.pathname !== '/trainer') return
    let active = true
    void (async () => {
      setLoadingDataset(true)
      setError(null)
      try {
        const info = await api.getDatasetInfo().catch(() => null)
        const currentPath = info && 'path' in info ? String((info as { path?: unknown }).path || '') : ''
        if (!samePath(currentPath, handoff.training_dataset_path)) {
          await api.loadDataset(handoff.training_dataset_path, { skipValidation: true })
        }
        if (active) setReady(true)
      } catch (caught: unknown) {
        if (!active) return
        setError(
          (caught as { friendlyMessage?: string })?.friendlyMessage
          ?? 'The prepared Human Loop feedback dataset could not be loaded into Trainer.',
        )
      } finally {
        if (active) setLoadingDataset(false)
      }
    })()
    return () => { active = false }
  }, [handoff?.handoff_id, location.pathname])

  if (!handoff || location.pathname !== '/trainer') return null

  return (
    <aside className="fixed bottom-4 right-4 z-[80] w-[min(31rem,calc(100vw-2rem))] rounded-xl border border-blue-600/70 bg-gray-950/95 shadow-2xl backdrop-blur" aria-live="polite">
      <div className="flex items-start justify-between gap-3 border-b border-gray-800 px-4 py-3">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-blue-300">Human Loop adaptation</div>
          <div className="mt-0.5 text-sm font-semibold text-gray-100">Train {handoff.candidate_version} from {handoff.parent_version}</div>
        </div>
        <button className="btn-ghost px-2 py-1 text-xs" onClick={() => setCollapsed((value) => !value)}>{collapsed ? 'Show' : 'Hide'}</button>
      </div>
      {!collapsed && (
        <div className="space-y-3 px-4 py-3 text-sm">
          {loadingDataset && <div className="rounded border border-blue-800 bg-blue-950/30 p-2 text-blue-200">Loading the frozen feedback dataset into Trainer…</div>}
          {error && <div className="rounded border border-red-800 bg-red-950/30 p-2 text-red-200">{error}</div>}
          {ready && !error && <div className="rounded border border-emerald-800 bg-emerald-950/25 p-2 text-emerald-200">✓ Feedback dataset loaded. {handoff.train_count} train / {handoff.validation_count} validation records are frozen.</div>}
          <ol className="list-decimal space-y-1.5 pl-5 text-gray-300">
            <li>Select <strong>YOLO11 Segmentation</strong>.</li>
            <li>Use <strong>Source dataset</strong> and select all prepared feedback images.</li>
            <li>In the checkpoint step choose the entry labelled <strong>MIIRAG parent</strong>. It is the integrity-checked copy of {handoff.parent_version}.</li>
            <li>Review Trainer's machine recommendation and choose your epochs. Then continue through snapshot, dry run and real training normally.</li>
            <li>When training is completed, return to Human Loop and attach the completed run as V1.</li>
          </ol>
          <div className="rounded bg-gray-900 p-2 text-xs text-gray-400">
            Training controls stay in Trainer. Human Loop has frozen only the feedback membership and exact parent model lineage.
          </div>
          <div className="flex flex-wrap gap-2">
            <button className="btn-secondary text-xs" onClick={() => navigate('/miirag')}>Return to Human Loop</button>
          </div>
        </div>
      )}
    </aside>
  )
}
