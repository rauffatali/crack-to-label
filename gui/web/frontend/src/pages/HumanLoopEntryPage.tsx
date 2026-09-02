import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { getMiiragDashboard, miiragErrorMessage, updateMiiragProjectConfig } from '../api/miirag'
import { loadWebSession } from '../lib/sessionPersistence'
import { tryRestoreWebSession } from '../lib/sessionRestore'
import type { MiiragAdaptationHandoff } from '../types/miirag'
import HumanLoopWorkspacePage from './HumanLoopWorkspacePage'

const HANDOFF_STORAGE_KEY = 'miiragTrainerHandoff'

type WorkflowResponse = {
  state: string
  dataset_available: boolean
  dataset_loaded: boolean
  dataset_path: string | null
  human_loop_enabled: boolean
  pending_handoff?: MiiragAdaptationHandoff | null
}

function apiBase(): string {
  const injected = (globalThis as unknown as { window?: { ctl?: { apiBase?: unknown } } })?.window?.ctl?.apiBase
  if (typeof injected === 'string' && injected.trim()) return injected.trim()
  const envBase = (import.meta as unknown as { env?: { VITE_API_BASE?: unknown } })?.env?.VITE_API_BASE
  if (typeof envBase === 'string' && envBase.trim()) return envBase.trim()
  return '/api'
}

function comparableDatasetPath(value: string | null | undefined): string {
  const normalized = String(value ?? '').trim().replace(/\\/g, '/').replace(/\/+$/, '')
  return /^[A-Za-z]:\//.test(normalized) ? normalized.toLowerCase() : normalized
}

async function fetchWorkflowState(): Promise<WorkflowResponse> {
  const response = await fetch(`${apiBase()}/miirag/workflow-state`, { headers: { Accept: 'application/json' } })
  if (!response.ok) throw new Error(`Workflow request failed (${response.status})`)
  return await response.json() as WorkflowResponse
}

function synchronizeDurableHandoff(workflow: WorkflowResponse): void {
  const handoff = workflow.pending_handoff
  if (handoff?.handoff_id) {
    window.sessionStorage.setItem(HANDOFF_STORAGE_KEY, JSON.stringify(handoff))
    return
  }
  // Browser storage is a compatibility cache only. The persisted workflow
  // endpoint is authoritative and clears stale cache after the lifecycle moves on.
  if (workflow.state !== 'TRAINING_IN_PROGRESS') {
    window.sessionStorage.removeItem(HANDOFF_STORAGE_KEY)
  }
}

export default function HumanLoopEntryPage() {
  const navigate = useNavigate()
  const [workflow, setWorkflow] = useState<WorkflowResponse | null>(null)
  const [threshold, setThreshold] = useState(50)
  const [startMode, setStartMode] = useState<'existing' | 'train'>('existing')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const refresh = async () => {
    let next = await fetchWorkflowState()

    // Setup owns the dataset, while the backend dataset session itself is
    // process-local. A backend restart can therefore leave the browser showing
    // the already-loaded Setup workspace while workflow-state correctly reports
    // dataset_loaded=false. Repair that split-brain state only when the persisted
    // Setup dataset is exactly the same dataset the workflow expects; never load
    // a stale configured path silently.
    if (!next.dataset_loaded && next.dataset_available && next.dataset_path) {
      const saved = loadWebSession()
      if (
        saved
        && comparableDatasetPath(saved.datasetPath)
          === comparableDatasetPath(next.dataset_path)
      ) {
        const restore = await tryRestoreWebSession({ force: true })
        if (restore.status === 'restored') {
          next = await fetchWorkflowState()
        }
      }
    }

    synchronizeDurableHandoff(next)
    setWorkflow(next)
    if (next.dataset_loaded) {
      const dashboard = await getMiiragDashboard()
      const policy = dashboard.human_loop ?? dashboard.project.resolved.human_loop
      setThreshold(policy.threshold || 50)
    }
  }

  useEffect(() => {
    let mounted = true
    void (async () => {
      try {
        await refresh()
      } catch (caught) {
        if (mounted) setError(miiragErrorMessage(caught))
      } finally {
        if (mounted) setLoading(false)
      }
    })()
    return () => { mounted = false }
  }, [])

  if (loading) return <div className="flex h-full items-center justify-center bg-gray-900 text-sm text-gray-400">Loading Human Loop…</div>
  if (!workflow?.dataset_loaded) {
    return (
      <div className="flex h-full items-center justify-center bg-gray-900 p-6 text-gray-100">
        <section className="w-full max-w-xl rounded-2xl border border-gray-700 bg-gray-800/70 p-7">
          <div className="text-xs font-semibold uppercase tracking-[0.15em] text-blue-300">Human Loop</div>
          <h1 className="mt-2 text-2xl font-bold">Start from Setup</h1>
          <p className="mt-3 text-sm leading-6 text-gray-400">Human Loop never owns a second dataset selector. Load and validate the project dataset in Setup first, even if an older configured path still exists.</p>
          <button className="btn-primary mt-5 min-h-11" onClick={() => navigate('/setup')}>Open Setup →</button>
        </section>
      </div>
    )
  }

  if (workflow.human_loop_enabled) return <HumanLoopWorkspacePage />

  const thresholdValid = Number.isFinite(threshold) && threshold >= 1

  const enable = async () => {
    if (!thresholdValid) {
      setError('Feedback target must be at least 1 review.')
      return
    }
    setBusy(true)
    setError(null)
    try {
      await updateMiiragProjectConfig({
        enabled: true,
        threshold: Math.trunc(threshold),
        eligible_outcomes: ['accepted', 'corrected', 'redrawn', 'rejected'],
        manual_promotion: true,
      })
      await refresh()
      if (startMode === 'train') navigate('/trainer?purpose=baseline')
    } catch (caught) {
      setError(miiragErrorMessage(caught))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="h-full min-h-0 overflow-y-auto bg-gray-900 text-gray-100">
      <main className="mx-auto max-w-4xl space-y-5 px-4 py-8 sm:px-6">
        <header>
          <div className="text-xs font-semibold uppercase tracking-[0.16em] text-blue-300">Human Loop setup</div>
          <h1 className="mt-2 text-2xl font-bold">Configure the improvement cycle</h1>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-gray-400">Keep this simple: choose the starting point and how much reviewed feedback should trigger the next recommended adaptation. Training details stay in Trainer.</p>
        </header>

        <section className="rounded-xl border border-gray-700 bg-gray-800/65 p-5">
          <div className="text-sm font-semibold">Review dataset</div>
          <p className="mt-1 text-xs text-gray-500">Inherited from Setup. Human Loop cannot silently switch it.</p>
          <div className="mt-3 break-all rounded-lg border border-gray-700 bg-gray-900/60 px-3 py-2 text-sm text-gray-300">{workflow.dataset_path}</div>
        </section>

        <section className="rounded-xl border border-gray-700 bg-gray-800/65 p-5">
          <div className="text-sm font-semibold">Starting point</div>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <button type="button" disabled={busy} onClick={() => setStartMode('existing')} className={`rounded-xl border p-4 text-left transition ${startMode === 'existing' ? 'border-blue-500 bg-blue-950/25 ring-1 ring-blue-500/30' : 'border-gray-700 bg-gray-900/40 hover:border-gray-600'} disabled:cursor-not-allowed disabled:opacity-60`}>
              <div className="font-medium">Use an existing trained model</div>
              <p className="mt-1 text-xs leading-5 text-gray-400">After setup, Human Loop will offer completed verified segmentation runs that can become V0.</p>
            </button>
            <button type="button" disabled={busy} onClick={() => setStartMode('train')} className={`rounded-xl border p-4 text-left transition ${startMode === 'train' ? 'border-blue-500 bg-blue-950/25 ring-1 ring-blue-500/30' : 'border-gray-700 bg-gray-900/40 hover:border-gray-600'} disabled:cursor-not-allowed disabled:opacity-60`}>
              <div className="font-medium">Train a new baseline first</div>
              <p className="mt-1 text-xs leading-5 text-gray-400">Continue directly to Trainer. Human Loop will adopt the verified run only after you explicitly choose it as the baseline.</p>
            </button>
          </div>
        </section>

        <section className="rounded-xl border border-gray-700 bg-gray-800/65 p-5">
          <label className="block text-sm font-semibold" htmlFor="feedback-target">Feedback target</label>
          <p className="mt-1 text-xs text-gray-500">The loop recommends preparing the next model after this many eligible reviews. It never starts training automatically.</p>
          <div className="mt-3 flex max-w-sm items-center gap-3">
            <input id="feedback-target" type="number" min={1} className="input w-32" value={threshold} disabled={busy} onChange={(event) => setThreshold(Number(event.target.value))} />
            <span className="text-sm text-gray-400">reviewed images</span>
          </div>
          {!thresholdValid && <p className="mt-2 text-xs text-amber-300">Enter a feedback target of at least 1 review.</p>}
        </section>

        <section className="rounded-xl border border-emerald-900/60 bg-emerald-950/15 p-4 text-sm text-gray-300">
          <strong className="text-emerald-200">Safe defaults:</strong> Accepted, Corrected and Redrawn contribute human-validated positive targets. Rejected proposals contribute negative evidence from the exact pre-prediction human state, so false positives can teach V1 what not to segment. Promotion always requires a human decision.
        </section>

        {error && <div className="rounded-lg border border-red-800 bg-red-950/25 p-3 text-sm text-red-200">{error}</div>}

        <div className="flex flex-col-reverse gap-2 sm:flex-row sm:justify-between">
          <button type="button" className="btn-secondary min-h-11" disabled={busy} onClick={() => navigate('/setup')}>← Back to Setup</button>
          <button type="button" className="btn-primary min-h-11 px-5" disabled={busy || !thresholdValid} onClick={() => void enable()}>{busy ? 'Saving…' : startMode === 'train' ? 'Enable Human Loop & open Trainer →' : 'Enable Human Loop →'}</button>
        </div>
      </main>
    </div>
  )
}
